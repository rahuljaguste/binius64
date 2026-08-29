// Copyright 2026 The Binius Developers

//! Proving a batched discharge of delegated monster claims.
//!
//! The counterpart of `binius_verifier::delegated_batch`; see that module for the protocol and
//! the decomposition it runs over. This side's work is the sumcheck prover: for each (group, live
//! operation) pair, one degree-2 sumcheck over the axes
//! `(operand slot | constraint | word+segment | inner amount | inner variant | outer amount |
//! outer variant)`, whose two factors are the
//! operation's claim-independent term basis and the claims' combined weight tensor. Claims arrive
//! in the batch's own vocabulary ([`BasisClaim`]), so fresh monster claims and inherited
//! collapsed claims ride the same machinery once their lowerings said which groups they speak
//! for.
//!
//! Neither factor is ever materialised over the full space — at transaction scale it has ~50
//! variables. Instead the prover works in three phases, in the rounds' own binding order, each
//! phase holding only the marginal the current rounds need:
//!
//! 1. **Both slots' variant and amount** (`2 * LOG_SHIFT_COUNT` rounds). Per claim, the other axes
//!    contract to a joint `SHIFT_COUNT^2`-entry table over the two slots: each shift key
//!    contributes its constraint-and-operand accumulation
//!    ([`Key::accumulate`](crate::protocols::shift::KeySegment)) times its word's
//!    equality-indicator weight, into its `(variant, amount)` cell. The weight side is the claim's
//!    own `eq(v) (x) eq(s)` table.
//! 2. **Word and segment**. With the variant and amount bound, the basis contraction *is* the
//!    decoupled monster: [`MonsterMultilinear::build`] at the bound challenges, isolated to this
//!    operation by zero operand weights on the others, scaled by the claim's folded coefficient.
//!    The weight side is the claim's `eq(w)` expansion.
//! 3. **Constraint and operand slot**. The claim coefficients collapse: the basis folds to one
//!    dense `(slot, constraint)` table (a walk over the operation's keys), the weights sum into the
//!    single combined table `W_op`, and the shared bivariate-product prover runs the remaining
//!    rounds.
//!
//! Each transition re-derives the next phase's tables from scratch and `debug_assert`s them
//! against the running claim, so a marginal that does not match its predecessor fails loudly in
//! tests rather than as a verifier rejection.
//!
//! ## Peak memory, and where it stops scaling
//!
//! Phase 1 holds a `[marginal, weight]` pair per claim, each `SHIFT_COUNT^2` field elements — 4 MiB
//! per buffer, 8 MiB per claim — and **every (group, operation) pair's tables are alive at once**.
//! They have to be: the protocol sends all claimed sums before the first sumcheck, so every pair's
//! phase 1 must run before any pair's rounds do. With four live operations:
//!
//! ```text
//!    claims      peak
//!         2    64 MiB
//!         8   256 MiB
//!        32     1 GiB
//!       128     4 GiB
//!       512    16 GiB
//! ```
//!
//! Nothing above 32 claims has been run. If a deployment needs to go there, the fix is available
//! and costs time rather than correctness: only the *sums* must survive phase 1, so each pair's
//! tables could be dropped once its sum is known and rebuilt when its sumcheck starts. That caps
//! peak at one pair — 8 MiB per claim instead of `4 x` that — for one extra table build per pair.

use binius_compute::GlobalAllocator;
use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment},
	word::Word,
};
use binius_field::{BinaryField, Field, WideMul, util::powers};
use binius_ip::sumcheck::RoundCoeffs;
use binius_ip_prover::{
	channel::IPProverChannel,
	sumcheck::{
		bivariate_product_evaluator::BivariateProductEvaluator, bivariate_product_prover,
		common::SumcheckProver, prove_single, round_evals::RoundEvals,
		round_evaluator::SharedSumcheckProver,
	},
};
use binius_math::{
	FieldBuffer, FieldVec,
	inner_product::inner_product_buffers,
	multilinear::{
		eq::{eq_ind, eq_ind_partial_eval_scalars},
		fold::fold_highest_var_inplace,
	},
};
use binius_verifier::{
	delegated_batch::{
		BasisClaim, ClaimsBound, DelegatedClaim, OperationSlot, OperationWeight, live_operations,
		validate_basis_claims,
	},
	monster_eval::MonsterEvalLayout,
	protocols::shift::LOG_SHIFT_VARIANT_COUNT,
};

use crate::{
	monster_multilinear::{MonsterMultilinear, MonsterOperatorWeights, MonsterWeights},
	protocols::shift::{KeyCollection, KeySegment, Operation, ShiftChallenge},
};

/// The allocator every internal buffer of this prover uses.
///
/// The buffers are per-phase marginals — none spans more than the word-index axis — so nothing
/// here justifies threading a caller's allocator through the stage machinery.
static GLOBAL: GlobalAllocator = GlobalAllocator;

/// A phase buffer: a scalar-packed multilinear over the phase's own axes.
type Buffer<F> = FieldVec<F, GlobalAllocator>;

/// The operation at each [`OperationSlot::index`], in the order claims index their sections.
const OPERATIONS: [Operation; 4] = [
	Operation::Zero,
	Operation::BitwiseAnd,
	Operation::IntegerMul,
	Operation::BinMul,
];

/// The variables one shift slot contributes: its variant above its amount.
const SLOT_ROUNDS: usize = LOG_SHIFT_VARIANT_COUNT + Word::LOG_BITS;

/// The number of variables the first phase binds: both slots' variant-and-amount runs, the outer
/// slot's above the inner's, so the rounds bind the outer variant first and the inner amount last.
const VS_ROUNDS: usize = 2 * SLOT_ROUNDS;

/// One claim's expansions for one operation of one group.
struct PreparedWeight<F: Field> {
	/// The scalar in front of the whole rank-1 tensor.
	coefficient: F,
	/// One weight per operand slot, as the claim gave them.
	operand_scalars: Vec<F>,
	/// The constraint-point tensor, over the padded constraint count.
	eq_x: Vec<F>,
	/// The word-and-segment tensor: public words addressed at the base of the low half, hidden at
	/// the base of the high half.
	eq_w: Vec<F>,
	/// The inner slot's shift-amount tensor.
	eq_s: Vec<F>,
	/// The inner slot's shift-variant tensor.
	eq_v: Vec<F>,
	/// The outer slot's shift-amount tensor.
	eq_s_outer: Vec<F>,
	/// The outer slot's shift-variant tensor.
	eq_v_outer: Vec<F>,
	/// The unexpanded points, for the transitions' equality-indicator evaluations at the bound
	/// challenges.
	s: Vec<F>,
	v: Vec<F>,
	s_outer: Vec<F>,
	v_outer: Vec<F>,
	w: Vec<F>,
}

impl<F: BinaryField> PreparedWeight<F> {
	fn new(weight: &OperationWeight<F>) -> Self {
		Self {
			coefficient: weight.coefficient,
			operand_scalars: weight.operand_scalars.clone(),
			eq_x: eq_ind_partial_eval_scalars(&weight.x),
			eq_w: eq_ind_partial_eval_scalars(&weight.w),
			eq_s: eq_ind_partial_eval_scalars(&weight.s),
			eq_v: eq_ind_partial_eval_scalars(&weight.v),
			eq_s_outer: eq_ind_partial_eval_scalars(&weight.s_outer),
			eq_v_outer: eq_ind_partial_eval_scalars(&weight.v_outer),
			s: weight.s.clone(),
			v: weight.v.clone(),
			s_outer: weight.s_outer.clone(),
			v_outer: weight.v_outer.clone(),
			w: weight.w.clone(),
		}
	}
}

/// One claim's expansions for one group: a [`PreparedWeight`] per live operation.
struct PreparedGroup<F: Field> {
	weights: Vec<PreparedWeight<F>>,
}

/// Proves a batched discharge of monster `claims` against one constraint system.
///
/// The single-group form of [`prove_batched_basis_discharge`], with the claims lowered from the
/// monster's own vocabulary. The claims must already be bound to the channel's Fiat-Shamir state,
/// exactly as on the verifier's side.
pub fn prove_batched_discharge<F, Channel>(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	key_collection: &KeyCollection,
	claims: &[DelegatedClaim<F>],
	channel: &mut Channel,
	bound: ClaimsBound,
) where
	F: BinaryField,
	Channel: IPProverChannel<F>,
{
	let lowered = claims
		.iter()
		.map(|claim| claim.to_basis_claim(0, 1, constraint_system, inout))
		.collect::<Vec<_>>();
	prove_batched_basis_discharge(
		&[(constraint_system, inout, key_collection)],
		&lowered,
		channel,
		bound,
	);
}

/// Proves one batched discharge across constraint-system groups.
///
/// Mirrors `verify_batched_basis_discharge` round for round; the module docs describe the phases.
/// Every claim must already be bound to the channel's Fiat-Shamir state.
///
/// # Panics
///
/// Panics if a claim's weights do not fit the groups' layouts, or if `claims` or `groups` is
/// empty — caller bugs on this side, not adversarial inputs.
pub fn prove_batched_basis_discharge<F, Channel>(
	groups: &[(&ConstraintSystem, InoutSegment, &KeyCollection)],
	claims: &[BasisClaim<F>],
	channel: &mut Channel,
	bound: ClaimsBound,
) where
	F: BinaryField,
	Channel: IPProverChannel<F>,
{
	assert!(!claims.is_empty() && !groups.is_empty(), "a batched discharge needs claims");
	let shapes = groups
		.iter()
		.map(|&(constraint_system, inout, _)| {
			let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
			(layout, live_operations(constraint_system, &layout))
		})
		.collect::<Vec<_>>();
	validate_basis_claims(
		&groups
			.iter()
			.map(|&(constraint_system, inout, _)| (constraint_system, inout))
			.collect::<Vec<_>>(),
		claims,
	)
	.expect("the claims fit the groups' layouts");

	// Consumed at the draw it is evidence about; see [`ClaimsBound`]. Its field is private to
	// the verifier crate, so this cannot be pattern-matched apart here — which is the point: the
	// only way to hold one is to have called `after_absorbing`.
	drop(bound);
	let alpha = channel.sample();
	let alpha_powers = powers(alpha).take(claims.len()).collect::<Vec<F>>();

	// Per claim, per group it speaks for, the expansions every phase reads.
	let prepared = claims
		.iter()
		.map(|claim| {
			claim
				.groups
				.iter()
				.map(|weights| {
					(!weights.is_empty()).then(|| PreparedGroup {
						weights: weights.iter().map(PreparedWeight::new).collect(),
					})
				})
				.collect::<Vec<_>>()
		})
		.collect::<Vec<_>>();

	// Every pair's first-phase tables, before anything reaches the channel: the claimed sums all
	// precede the first sumcheck.
	let mut states = Vec::new();
	for (group, (&(_, _, key_collection), (layout, live))) in
		std::iter::zip(groups, &shapes).enumerate()
	{
		for (position, &slot) in live.iter().enumerate() {
			let included = prepared
				.iter()
				.enumerate()
				.filter_map(|(i, claim_groups)| {
					claim_groups[group]
						.as_ref()
						.map(|prepared_group| (prepared_group, alpha_powers[i]))
				})
				.collect::<Vec<_>>();
			let pairs = included
				.iter()
				.map(|&(prepared_group, alpha_power)| {
					variant_amount_pair(
						key_collection,
						layout,
						slot,
						&prepared_group.weights[position],
						alpha_power,
					)
				})
				.collect::<Vec<_>>();
			let sum = pairs
				.iter()
				.map(|[marginal, weight]| inner_product_buffers(marginal, weight))
				.sum::<F>();
			states.push((group, position, slot, included, pairs, sum));
		}
	}

	let sums = states.iter().map(|(.., sum)| *sum).collect::<Vec<_>>();
	channel.send_many(&sums);

	for (group, position, slot, included, pairs, sum) in states {
		let (layout, live) = &shapes[group];
		let prover = OpBatchProver {
			operation: OPERATIONS[slot.index],
			slot,
			position,
			live: live.clone(),
			layout: *layout,
			key_collection: groups[group].2,
			included,
			n_total: slot.n_vars(layout),
			challenges: Vec::new(),
			stage: Some(Stage::Pairs {
				pairs,
				rounds_left: VS_ROUNDS,
				claim: sum,
				coeffs: None,
			}),
		};
		prove_single(prover, channel);
	}

	// The verifier draws a challenge combining the per-pair terminal checks after every sumcheck;
	// the prover has nothing to send at the terminal — the verifier evaluates both factors itself
	// — but must draw the same challenge to keep the Fiat-Shamir state in step.
	let _rho = channel.sample();
}

/// One claim's first-phase pair for one pair: the `(variant, amount)` marginal of the basis
/// against the claim's weights, and the claim's own `(variant, amount)` weight table.
///
/// The marginal's cell for a shift key is the key's constraint-and-operand accumulation times the
/// key's word weight — everything of the claim except its `eq(v)` and `eq(s)` factors, which form
/// the pair's other half. The batching power and the claim's own coefficient are folded into the
/// marginal here, so the pairs sum directly.
fn variant_amount_pair<F: BinaryField>(
	key_collection: &KeyCollection,
	layout: &MonsterEvalLayout,
	slot: OperationSlot,
	weight: &PreparedWeight<F>,
	alpha_power: F,
) -> [Buffer<F>; 2] {
	let operation = OPERATIONS[slot.index];
	let scale = alpha_power * weight.coefficient;

	/// One slot's cell index: the amount in the low six variables, the variant above, matching
	/// the shift reduction's own shift-scalar indexing.
	const fn slot_cell(variant: usize, amount: usize) -> usize {
		variant * Word::BITS + amount
	}

	// The joint table over both slots, the outer slot's run above the inner's. A term's basis is
	// NOT rank-one across the slots — each key lands in one `(inner, outer)` cell and different
	// keys land in different ones — so unlike the weight side this cannot be kept as two tables.
	// That is the whole price of the second axis: `SHIFT_COUNT^2` cells instead of `SHIFT_COUNT`.
	let mut marginal = vec![F::ZERO; 1 << VS_ROUNDS];
	for (segment, base) in segments_with_bases(key_collection, layout) {
		for (word, range) in segment.key_ranges.iter().enumerate() {
			for key in &segment.keys[range.start as usize..range.end as usize] {
				if key.operation != operation {
					continue;
				}
				// Every key is read, doubly shifted or not. This used to drop the ones whose outer
				// slot was not the identity, which is what confined the argument to one axis.
				let [inner, outer] = segment.dense_shift_enc.decode(key.dense_shift_idx as usize);
				let acc = key.accumulate(
					&segment.constraint_indices,
					&weight.eq_x,
					&weight.operand_scalars,
				);
				let cell = slot_cell(outer.variant as usize, outer.amount as usize)
					* (1 << SLOT_ROUNDS)
					+ slot_cell(inner.variant as usize, inner.amount as usize);
				marginal[cell] += weight.eq_w[base + word] * acc;
			}
		}
	}
	for cell in &mut marginal {
		*cell *= scale;
	}

	// The weight side shares the marginal's layout. It *is* rank-one across the slots — a key's
	// sequence weight factorizes — so this is the outer product of the four runs, in the same
	// order the cells are indexed.
	let slot_table = |eq_v: &[F], eq_s: &[F]| {
		eq_v.iter()
			.flat_map(|&v| eq_s.iter().map(move |&s| v * s))
			.collect::<Vec<_>>()
	};
	let inner_table = slot_table(&weight.eq_v, &weight.eq_s);
	let outer_table = slot_table(&weight.eq_v_outer, &weight.eq_s_outer);
	let weights = outer_table
		.iter()
		.flat_map(|&outer| inner_table.iter().map(move |&inner| outer * inner))
		.collect::<Vec<_>>();

	[
		FieldBuffer::from_values_in(&GLOBAL, &marginal),
		FieldBuffer::from_values_in(&GLOBAL, &weights),
	]
}

/// The two key segments with the base each occupies on the word-and-segment axis: public words at
/// the bottom of the low half-cube, hidden at the bottom of the high one.
const fn segments_with_bases<'c>(
	key_collection: &'c KeyCollection,
	layout: &MonsterEvalLayout,
) -> [(&'c KeySegment, usize); 2] {
	[
		(&key_collection.public, 0),
		(&key_collection.hidden, 1 << layout.r_y_len),
	]
}

/// The batched-discharge sumcheck prover for one (group, operation) pair, over
/// `(operand slot | constraint | word+segment | inner amount | inner variant | outer amount |
/// outer variant)`, highest axis bound first — so the outer variant goes first, the operand slot
/// last.
struct OpBatchProver<'a, F: BinaryField> {
	operation: Operation,
	slot: OperationSlot,
	/// The slot's position within its group's live list, which is how a claim's weights index it.
	position: usize,
	/// The group's live operations, for mapping weights back to operations by statement rather
	/// than by shape.
	live: Vec<OperationSlot>,
	layout: MonsterEvalLayout,
	key_collection: &'a KeyCollection,
	/// The claims speaking for this pair's group, with their batching powers.
	included: Vec<(&'a PreparedGroup<F>, F)>,
	/// The full variable count, of which `challenges` are bound.
	n_total: usize,
	/// The bound challenges, in binding order.
	challenges: Vec<F>,
	/// Always `Some` between calls; taken out while a fold moves buffers between stages.
	stage: Option<Stage<F>>,
}

/// The first phase's bound challenges, split into the four runs the later phases evaluate at.
struct ShiftPoint<F> {
	/// The inner slot's amount run.
	s: Vec<F>,
	/// The inner slot's variant run.
	v: Vec<F>,
	/// The outer slot's amount run.
	s_outer: Vec<F>,
	/// The outer slot's variant run.
	v_outer: Vec<F>,
}

/// Which phase the prover is in.
enum Stage<F: BinaryField> {
	/// Phases 1 and 2: one `(marginal, weight)` pair per claim, round messages summed.
	Pairs {
		pairs: Vec<[Buffer<F>; 2]>,
		/// Rounds left before this phase's buffers are exhausted.
		rounds_left: usize,
		/// This round's sum claim.
		claim: F,
		/// The round polynomial, between `execute` and the `fold` that consumes it.
		coeffs: Option<RoundCoeffs<F>>,
	},
	/// Phase 3: the claim coefficients collapsed, one dense product for the shared prover.
	Final(SharedSumcheckProver<'static, GlobalAllocator, F, BivariateProductEvaluator>),
}

impl<F: BinaryField> OpBatchProver<'_, F> {
	/// The first-phase challenges, as the `(s, v)` point the next phases evaluate at.
	///
	/// The rounds bound the variant first, so reversing each run turns binding order into
	/// coordinate order.
	fn vs_point(&self) -> ShiftPoint<F> {
		// Binding order is highest variable first, and the cells run
		// `[outer variant | outer amount | inner variant | inner amount]` from the top, so the
		// challenges arrive in exactly that order. Reversing each run turns it into coordinate
		// order.
		let run = |range: std::ops::Range<usize>| {
			self.challenges[range]
				.iter()
				.rev()
				.copied()
				.collect::<Vec<_>>()
		};
		let v_len = LOG_SHIFT_VARIANT_COUNT;
		ShiftPoint {
			v_outer: run(0..v_len),
			s_outer: run(v_len..SLOT_ROUNDS),
			v: run(SLOT_ROUNDS..SLOT_ROUNDS + v_len),
			s: run(SLOT_ROUNDS + v_len..VS_ROUNDS),
		}
	}

	/// Enters phase 2: the word-and-segment rounds, over per-claim monster multilinears.
	fn word_stage(&self, claim: F) -> Stage<F> {
		let ShiftPoint {
			s: s_star,
			v: v_star,
			s_outer: s_outer_star,
			v_outer: v_outer_star,
		} = self.vs_point();
		let zero_scalars = OPERATIONS.map(|operation| vec![F::ZERO; operation_arity(operation)]);
		let one = [F::ONE];

		let pairs = self
			.included
			.iter()
			.map(|&(prepared_group, alpha_power)| {
				let weight = &prepared_group.weights[self.position];
				// The claim's folded coefficient: its batching power, its own coefficient, and its
				// weight tables' evaluations at the bound challenges.
				let scale = alpha_power
					* weight.coefficient
					* eq_ind(&weight.s, &s_star)
					* eq_ind(&weight.v, &v_star)
					* eq_ind(&weight.s_outer, &s_outer_star)
					* eq_ind(&weight.v_outer, &v_outer_star);
				// The decoupled monster, isolated to this pair's operation by zero operand weights
				// on the others. The group's other live operations lend their constraint tensors —
				// a key of another operation reads its tensor before its zero weight annihilates
				// it — and operations with no constraints have no keys, so a single one serves.
				// Which weight belongs to which operation is the live list's say, stated, not
				// inferred from shapes.
				let by_operation: [(&[F], &[F]); 4] = std::array::from_fn(|op| {
					if op == self.slot.index {
						(weight.eq_x.as_slice(), weight.operand_scalars.as_slice())
					} else if let Some(position) =
						self.live.iter().position(|slot| slot.index == op)
					{
						(
							prepared_group.weights[position].eq_x.as_slice(),
							zero_scalars[op].as_slice(),
						)
					} else {
						(one.as_slice(), zero_scalars[op].as_slice())
					}
				});
				let operator = |op: usize| MonsterOperatorWeights {
					r_x_prime_tensor: by_operation[op].0,
					operand_scalars: by_operation[op].1,
				};
				let weights = MonsterWeights {
					zero: operator(0),
					bitand: operator(1),
					intmul: operator(2),
					binmul: operator(3),
				};
				let monster = MonsterMultilinear::<F, GlobalAllocator>::build(
					&GLOBAL,
					self.key_collection,
					&weights,
					scale,
					&ShiftChallenge::new(s_star.clone(), v_star.clone()),
					&ShiftChallenge::new(s_outer_star.clone(), v_outer_star.clone()),
				)
				.into_combined(&GLOBAL);
				let eq_w = FieldBuffer::from_values_in(&GLOBAL, &weight.eq_w);
				[monster, eq_w]
			})
			.collect::<Vec<_>>();

		// The phase's own sum must be the claim the previous rounds reduced to.
		debug_assert_eq!(
			pairs
				.iter()
				.map(|[monster, eq_w]| inner_product_buffers(monster, eq_w))
				.sum::<F>(),
			claim,
			"the word-phase marginal does not continue the variant-and-amount rounds"
		);

		Stage::Pairs {
			pairs,
			rounds_left: self.layout.r_y_len + 1,
			claim,
			coeffs: None,
		}
	}

	/// Enters phase 3: the basis folded to a dense `(slot, constraint)` table, the claim weights
	/// collapsed into the one combined table, and the shared prover over their product.
	fn final_stage(&self, claim: F) -> Stage<F> {
		let ShiftPoint {
			s: s_star,
			v: v_star,
			s_outer: s_outer_star,
			v_outer: v_outer_star,
		} = self.vs_point();
		let w_star = self.challenges[VS_ROUNDS..VS_ROUNDS + self.layout.r_y_len + 1]
			.iter()
			.rev()
			.copied()
			.collect::<Vec<_>>();

		let eq_s_star = eq_ind_partial_eval_scalars(&s_star);
		let eq_v_star = eq_ind_partial_eval_scalars(&v_star);
		let eq_s_outer_star = eq_ind_partial_eval_scalars(&s_outer_star);
		let eq_v_outer_star = eq_ind_partial_eval_scalars(&v_outer_star);
		let eq_w_star = eq_ind_partial_eval_scalars(&w_star);

		// The basis, folded at every bound axis: each key scatters its challenge weight over its
		// `(operand, constraint)` pairs. Claim-independent — the weights below carry the claims.
		let log_arity = self.slot.log_arity;
		let mut basis = vec![F::ZERO; 1 << (log_arity + self.slot.r_x_prime_len)];
		for (segment, base) in segments_with_bases(self.key_collection, &self.layout) {
			for (word, range) in segment.key_ranges.iter().enumerate() {
				for key in &segment.keys[range.start as usize..range.end as usize] {
					if key.operation != self.operation {
						continue;
					}
					// Both slots weigh the key, so a doubly-shifted one is folded rather than
					// dropped. The sequence weight factorizes across the slots, which is why two
					// tables suffice here even though the phase-1 marginal needed their product.
					let [inner, outer] =
						segment.dense_shift_enc.decode(key.dense_shift_idx as usize);
					let key_weight = eq_v_star[inner.variant as usize]
						* eq_s_star[inner.amount as usize]
						* eq_v_outer_star[outer.variant as usize]
						* eq_s_outer_star[outer.amount as usize]
						* eq_w_star[base + word];
					for entry in &segment.constraint_indices
						[key.range.start as usize..key.range.end as usize]
					{
						basis[(entry.constraint_index() << log_arity) | entry.operand_index()] +=
							key_weight;
					}
				}
			}
		}

		// The combined weight table: each claim's remaining rank-1 factors, scaled by its bound
		// ones. This is the `W_op` of the design — the point where N claims become one table.
		let mut weight_table = vec![F::ZERO; basis.len()];
		for &(prepared_group, alpha_power) in &self.included {
			let weight = &prepared_group.weights[self.position];
			let coefficient = alpha_power
				* weight.coefficient
				* eq_ind(&weight.s, &s_star)
				* eq_ind(&weight.v, &v_star)
				* eq_ind(&weight.s_outer, &s_outer_star)
				* eq_ind(&weight.v_outer, &v_outer_star)
				* eq_ind(&weight.w, &w_star);
			for (x, &eq_x_entry) in weight.eq_x.iter().enumerate() {
				let row = coefficient * eq_x_entry;
				for (k, &operand_scalar) in weight.operand_scalars.iter().enumerate() {
					weight_table[(x << log_arity) | k] += row * operand_scalar;
				}
			}
		}

		let basis = FieldBuffer::from_values_in(&GLOBAL, &basis);
		let weight_table = FieldBuffer::from_values_in(&GLOBAL, &weight_table);
		debug_assert_eq!(
			inner_product_buffers(&basis, &weight_table),
			claim,
			"the collapsed product does not continue the word rounds"
		);

		Stage::Final(bivariate_product_prover(&GLOBAL, [basis, weight_table], claim))
	}
}

/// The arity the shift reduction fixes for an operation.
const fn operation_arity(operation: Operation) -> usize {
	use binius_verifier::protocols::shift::{BINMUL_ARITY, BITAND_ARITY, INTMUL_ARITY, ZERO_ARITY};
	match operation {
		Operation::Zero => ZERO_ARITY,
		Operation::BitwiseAnd => BITAND_ARITY,
		Operation::IntegerMul => INTMUL_ARITY,
		Operation::BinMul => BINMUL_ARITY,
	}
}

impl<F: BinaryField> SumcheckProver<F> for OpBatchProver<'_, F> {
	fn n_vars(&self) -> usize {
		self.n_total - self.challenges.len()
	}

	fn execute(&mut self) -> Vec<RoundCoeffs<F>> {
		match self.stage.as_mut().expect("the stage is set between calls") {
			Stage::Pairs {
				pairs,
				claim,
				coeffs,
				..
			} => {
				let round_coeffs = pairs_round_coeffs(pairs, *claim);
				*coeffs = Some(round_coeffs.clone());
				vec![round_coeffs]
			}
			Stage::Final(prover) => prover.execute(),
		}
	}

	fn fold(&mut self, challenge: F) {
		// Taken out so a finished phase's buffers can move into the next stage.
		let stage = self.stage.take().expect("the stage is set between calls");
		self.challenges.push(challenge);
		self.stage = Some(match stage {
			Stage::Pairs {
				mut pairs,
				rounds_left,
				coeffs,
				..
			} => {
				let claim = coeffs
					.expect("execute is called before fold")
					.evaluate(&challenge);
				for [marginal, weight] in &mut pairs {
					fold_highest_var_inplace(marginal, challenge);
					fold_highest_var_inplace(weight, challenge);
				}
				match rounds_left - 1 {
					0 if self.challenges.len() == VS_ROUNDS => self.word_stage(claim),
					0 => self.final_stage(claim),
					rounds_left => Stage::Pairs {
						pairs,
						rounds_left,
						claim,
						coeffs: None,
					},
				}
			}
			Stage::Final(mut prover) => {
				prover.fold(challenge);
				Stage::Final(prover)
			}
		});
	}

	fn finish(self) -> Vec<F> {
		match self.stage.expect("the stage is set between calls") {
			Stage::Pairs { .. } => panic!("finish called before the final stage"),
			Stage::Final(prover) => prover.finish(),
		}
	}
}

/// One round message for a sum of per-claim products.
///
/// The round polynomial is sampled at 1 and at infinity, as [`RoundEvals`] documents; the claim
/// supplies its value at 0. Each pair contributes independently, so the evaluations sum across
/// claims. The per-point products accumulate in unreduced (wide) form and reduce once at the end.
fn pairs_round_coeffs<F: BinaryField>(pairs: &[[Buffer<F>; 2]], claim: F) -> RoundCoeffs<F> {
	let mut y_1 = <F as WideMul>::Output::default();
	let mut y_inf = <F as WideMul>::Output::default();
	for [marginal, weight] in pairs {
		let half = marginal.as_ref().len() / 2;
		let (marginal_low, marginal_high) = marginal.as_ref().split_at(half);
		let (weight_low, weight_high) = weight.as_ref().split_at(half);
		for j in 0..half {
			y_1 += F::wide_mul(marginal_high[j], weight_high[j]);
			y_inf +=
				F::wide_mul(marginal_low[j] + marginal_high[j], weight_low[j] + weight_high[j]);
		}
	}
	RoundEvals([F::reduce(y_1), F::reduce(y_inf)]).interpolate(claim)
}
