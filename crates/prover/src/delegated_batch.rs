// Copyright 2026 The Binius Developers

//! Proving a batched discharge of delegated monster claims.
//!
//! The counterpart of `binius_verifier::delegated_batch`; see that module for the protocol and
//! the decomposition it runs over. This side's work is the sumcheck prover: for each live
//! operation, one degree-2 sumcheck over the axes
//! `(operand slot | constraint | word+segment | amount | variant)`, whose two factors are the
//! operation's claim-independent term basis and the claims' combined weight tensor.
//!
//! Neither factor is ever materialised over the full space — at transaction scale it has ~50
//! variables. Instead the prover works in three phases, in the rounds' own binding order, each
//! phase holding only the marginal the current rounds need:
//!
//! 1. **Variant and amount** (9 rounds). Per claim, the other axes contract to a 512-entry table:
//!    each shift key contributes its constraint-and-operand accumulation
//!    ([`Key::accumulate`](crate::protocols::shift::KeySegment)) times its word's
//!    equality-indicator weight, into its `(variant, amount)` cell. The weight side is the
//!    claim's own `eq(r_v) (x) eq(r_s)` table.
//! 2. **Word and segment**. With the variant and amount bound, the basis contraction *is* the
//!    decoupled monster: [`MonsterMultilinear::build`] at the bound challenges, isolated to this
//!    operation by zero operand weights on the others, scaled by the claim's folded coefficient.
//!    The weight side is the claim's `eq(r_w)` expansion.
//! 3. **Constraint and operand slot**. The claim coefficients collapse: the basis folds to one
//!    dense `(slot, constraint)` table (a walk over the operation's keys), the weights sum into
//!    the single combined table `W_op`, and the shared bivariate-product prover runs the
//!    remaining rounds.
//!
//! Each transition re-derives the next phase's tables from scratch and `debug_assert`s them
//! against the running claim, so a marginal that does not match its predecessor fails loudly in
//! tests rather than as a verifier rejection.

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
	delegated_batch::{DelegatedClaim, OperationSlot, live_operations},
	protocols::shift::{LOG_SHIFT_VARIANT_COUNT, MonsterEvalLayout},
};

use crate::protocols::shift::{
	KeyCollection, KeySegment, MonsterMultilinear, MonsterOperatorWeights, MonsterWeights,
	Operation,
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

/// The number of variables the first phase binds: the shift variant, then the shift amount.
const VS_ROUNDS: usize = LOG_SHIFT_VARIANT_COUNT + Word::LOG_BITS;

/// One claim's reusable expansions, shared by every operation's phases.
struct PreparedClaim<F: Field> {
	/// Each operation's constraint-point tensor, over the padded constraint count.
	eq_x: [Vec<F>; 4],
	/// Each operation's operand weights: the claim's lambda fanned into one power per slot.
	lambda_powers: [Vec<F>; 4],
	/// The word-index tensor of `r_w`, public words addressed at the base of the low half and
	/// hidden words at the base of the high half.
	eq_w: Vec<F>,
	/// The shift-amount tensor of `r_s`.
	eq_s: Vec<F>,
	/// The shift-variant tensor of `r_v`.
	eq_v: Vec<F>,
}

impl<F: BinaryField> PreparedClaim<F> {
	fn new(claim: &DelegatedClaim<F>) -> Self {
		let arities = OPERATIONS.map(operation_arity);
		Self {
			eq_x: std::array::from_fn(|op| eq_ind_partial_eval_scalars(&claim.r_x_primes[op])),
			lambda_powers: std::array::from_fn(|op| {
				powers(claim.lambdas[op])
					.skip(1)
					.take(arities[op])
					.collect()
			}),
			eq_w: eq_ind_partial_eval_scalars(&claim.r_w),
			eq_s: eq_ind_partial_eval_scalars(&claim.r_s),
			eq_v: eq_ind_partial_eval_scalars(&claim.r_v),
		}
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

/// Proves a batched discharge of `claims` against one constraint system.
///
/// Mirrors `verify_batched_discharge` round for round; the module docs describe the phases. The
/// claims must already be bound to the channel's Fiat-Shamir state, exactly as on the verifier's
/// side.
///
/// # Panics
///
/// Panics if a claim's sections do not match the constraint system's layout, or if `claims` is
/// empty — both are caller bugs on this side, not adversarial inputs.
pub fn prove_batched_discharge<F, Channel>(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	key_collection: &KeyCollection,
	claims: &[DelegatedClaim<F>],
	channel: &mut Channel,
) where
	F: BinaryField,
	Channel: IPProverChannel<F>,
{
	let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
	assert!(!claims.is_empty(), "a batched discharge needs at least one claim");
	for claim in claims {
		assert_eq!(claim.r_w.len(), layout.r_y_len + 1, "claim does not match the layout");
	}

	let alpha = channel.sample();
	let alpha_powers = powers(alpha).take(claims.len()).collect::<Vec<F>>();
	let prepared = claims.iter().map(PreparedClaim::new).collect::<Vec<_>>();

	// Every live operation's first-phase tables, before anything reaches the channel: the claimed
	// sums all precede the first sumcheck.
	let live = live_operations(constraint_system, &layout);
	let states = live
		.iter()
		.map(|&slot| {
			let pairs = std::iter::zip(&prepared, &alpha_powers)
				.map(|(prep, &alpha_power)| {
					variant_amount_pair(key_collection, &layout, slot, prep, alpha_power)
				})
				.collect::<Vec<_>>();
			let sum = pairs
				.iter()
				.map(|[g, h]| inner_product_buffers(g, h))
				.sum::<F>();
			(slot, pairs, sum)
		})
		.collect::<Vec<_>>();

	let sums = states.iter().map(|(_, _, sum)| *sum).collect::<Vec<_>>();
	channel.send_many(&sums);

	for (slot, pairs, sum) in states {
		let prover = OpBatchProver {
			operation: OPERATIONS[slot.index],
			slot,
			layout,
			key_collection,
			claims,
			prepared: &prepared,
			alpha_powers: &alpha_powers,
			n_total: slot.n_vars(&layout),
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

	// The verifier draws a challenge combining the per-operation terminal checks after every
	// sumcheck; the prover has nothing to send at the terminal — the verifier evaluates both
	// factors itself — but must draw the same challenge to keep the Fiat-Shamir state in step.
	let _rho = channel.sample();
}

/// One claim's first-phase pair for one operation: the `(variant, amount)` marginal of the basis
/// against the claim's weights, and the claim's own `(variant, amount)` weight table.
///
/// The marginal's cell for a shift key is the key's constraint-and-operand accumulation times the
/// key's word weight — everything of the claim except its `eq(r_v)` and `eq(r_s)` factors, which
/// form the pair's other half. The batching coefficient is folded into the marginal here, so the
/// pairs sum directly.
fn variant_amount_pair<F: BinaryField>(
	key_collection: &KeyCollection,
	layout: &MonsterEvalLayout,
	slot: OperationSlot,
	prep: &PreparedClaim<F>,
	alpha_power: F,
) -> [Buffer<F>; 2] {
	let operation = OPERATIONS[slot.index];
	let mut marginal = vec![F::ZERO; 1 << VS_ROUNDS];
	for (segment, base) in segments_with_bases(key_collection, layout) {
		for (word, range) in segment.key_ranges.iter().enumerate() {
			for key in &segment.keys[range.start as usize..range.end as usize] {
				if key.operation != operation {
					continue;
				}
				let [inner, outer] = segment.dense_shift_enc.decode(key.dense_shift_idx as usize);
				// The reduction reads only the inner shift; a doubly-shifted key's outer weight
				// is zero in the monster, so it contributes nothing here either.
				if !outer.is_identity() {
					continue;
				}
				let acc = key.accumulate(
					&segment.constraint_indices,
					&prep.eq_x[slot.index],
					&prep.lambda_powers[slot.index],
				);
				marginal[(inner.variant as usize) * Word::BITS + inner.amount as usize] +=
					prep.eq_w[base + word] * acc;
			}
		}
	}
	for cell in &mut marginal {
		*cell *= alpha_power;
	}

	// The weight table shares the marginal's layout: the amount in the low six variables, the
	// variant above, matching the shift reduction's own shift-scalar indexing.
	let weights = prep
		.eq_v
		.iter()
		.flat_map(|&eq_v| prep.eq_s.iter().map(move |&eq_s| eq_v * eq_s))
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

/// The batched-discharge sumcheck prover for one operation, over
/// `(operand slot | constraint | word+segment | amount | variant)`, highest axis bound first.
struct OpBatchProver<'a, F: BinaryField> {
	operation: Operation,
	slot: OperationSlot,
	layout: MonsterEvalLayout,
	key_collection: &'a KeyCollection,
	claims: &'a [DelegatedClaim<F>],
	prepared: &'a [PreparedClaim<F>],
	alpha_powers: &'a [F],
	/// The full variable count, of which `challenges` are bound.
	n_total: usize,
	/// The bound challenges, in binding order.
	challenges: Vec<F>,
	/// Always `Some` between calls; taken out while a fold moves buffers between stages.
	stage: Option<Stage<F>>,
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
	/// The first-phase challenges, as the `(r_s, r_v)` point the next phases evaluate at.
	///
	/// The rounds bound the variant first, so reversing each run turns binding order into
	/// coordinate order.
	fn vs_point(&self) -> (Vec<F>, Vec<F>) {
		let v_star = self.challenges[..LOG_SHIFT_VARIANT_COUNT]
			.iter()
			.rev()
			.copied()
			.collect::<Vec<_>>();
		let s_star = self.challenges[LOG_SHIFT_VARIANT_COUNT..VS_ROUNDS]
			.iter()
			.rev()
			.copied()
			.collect::<Vec<_>>();
		(s_star, v_star)
	}

	/// Enters phase 2: the word-and-segment rounds, over per-claim monster multilinears.
	fn word_stage(&self, claim: F) -> Stage<F> {
		let (s_star, v_star) = self.vs_point();
		let zero_scalars = OPERATIONS.map(|operation| vec![F::ZERO; operation_arity(operation)]);

		let pairs = std::iter::zip(self.prepared, self.alpha_powers)
			.enumerate()
			.map(|(i, (prep, &alpha_power))| {
				// The claim's folded coefficient: its batching power times its own weight tables'
				// evaluations at the bound challenges.
				let scale = alpha_power
					* eq_ind(&self.claims[i].r_s, &s_star)
					* eq_ind(&self.claims[i].r_v, &v_star);
				// The decoupled monster, isolated to this operation by zero operand weights on
				// the others. Their constraint tensors still ride along: a key of another
				// operation reads its tensor before its zero weight annihilates it.
				let operator = |op: usize| MonsterOperatorWeights {
					r_x_prime_tensor: &prep.eq_x[op],
					operand_scalars: if op == self.slot.index {
						&prep.lambda_powers[op]
					} else {
						&zero_scalars[op]
					},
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
					&s_star,
					&v_star,
				)
				.into_combined(&GLOBAL);
				let eq_w = FieldBuffer::from_values_in(&GLOBAL, &prep.eq_w);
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
		let (s_star, v_star) = self.vs_point();
		let w_star = self.challenges[VS_ROUNDS..VS_ROUNDS + self.layout.r_y_len + 1]
			.iter()
			.rev()
			.copied()
			.collect::<Vec<_>>();

		let eq_s_star = eq_ind_partial_eval_scalars(&s_star);
		let eq_v_star = eq_ind_partial_eval_scalars(&v_star);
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
					let [inner, outer] =
						segment.dense_shift_enc.decode(key.dense_shift_idx as usize);
					if !outer.is_identity() {
						continue;
					}
					let key_weight = eq_v_star[inner.variant as usize]
						* eq_s_star[inner.amount as usize]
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
		let mut weight = vec![F::ZERO; basis.len()];
		for (i, (prep, &alpha_power)) in
			std::iter::zip(self.prepared, self.alpha_powers).enumerate()
		{
			let coefficient = alpha_power
				* eq_ind(&self.claims[i].r_s, &s_star)
				* eq_ind(&self.claims[i].r_v, &v_star)
				* eq_ind(&self.claims[i].r_w, &w_star);
			let eq_x = &prep.eq_x[self.slot.index];
			let lambda_powers = &prep.lambda_powers[self.slot.index];
			for (x, &eq_x_entry) in eq_x.iter().enumerate() {
				let row = coefficient * eq_x_entry;
				for (k, &lambda_power) in lambda_powers.iter().enumerate() {
					weight[(x << log_arity) | k] += row * lambda_power;
				}
			}
		}

		let basis = FieldBuffer::from_values_in(&GLOBAL, &basis);
		let weight = FieldBuffer::from_values_in(&GLOBAL, &weight);
		debug_assert_eq!(
			inner_product_buffers(&basis, &weight),
			claim,
			"the collapsed product does not continue the word rounds"
		);

		Stage::Final(bivariate_product_prover(&GLOBAL, [basis, weight], claim))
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
