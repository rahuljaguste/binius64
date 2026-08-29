// Copyright 2026 The Binius Developers

//! Discharging every delegated monster claim of an aggregate with one batched argument.
//!
//! [`crate::delegated_claim::discharge_all`] evaluates the monster once per claim, `O(N x CS)`
//! work at the root. The claims are all evaluations of the same function, so they batch: a random
//! coefficient collapses N claims into one sum, a sumcheck reduces that sum to a single point,
//! and the root pays a monster-shaped evaluation per live operation — four at most, however many
//! claims — plus `O(N log CS)` of equality-indicator arithmetic. At transaction scale that turns
//! seconds of validator work into the cost of one discharge.
//!
//! ## The decomposition the argument runs over
//!
//! The monster is not linear in the challenges that batch its operations and operand slots, but it
//! is linear in a claim-weight tensor that factors per axis. Writing `basis_op` for the operation's
//! 0/1 term indicator over the axes
//! `(operand slot | constraint | word+segment | shift amount | shift variant)`:
//!
//! ```text
//!   M(p) = sum_op w_op * <basis_op, eq(r_k) (x) eq(r_x'_op) (x) eq(r_w) (x) eq(r_s) (x) eq(r_v)>
//! ```
//!
//! where `w_op` is the operation axis's equality weight, `eq(r_k)` the operand axis's, and `r_w` is
//! the claim's word-index point `r_y ++ r_segment`. `basis_op` depends only on the constraint
//! system, so with a batching challenge `alpha` the N claims' weight tensors sum into one weight
//! per operation, and the whole batch is `sum_op <basis_op, W_op>`.
//!
//! The two batching axes used to be four coefficients `lambda_op`, with operand slot `k` carrying
//! `lambda^(k+1)`. Upstream replaced that with the pair of equality indicators above, which is why
//! nothing here raises a challenge to a power any more.
//!
//! The widened reduction gives a term two shift slots, and a claim's point carries an eq run per
//! slot. **Both are axes here.** The argument used to sumcheck the inner slot alone and read the
//! outer at its identity: the outer factor was then the same for every term — the outer runs' eq
//! weight at the identity, `eq_0(r_s_outer) * eq_0(r_v_outer)` — so it could ride each claim's
//! weight as a scalar, and the terminal's basis pass could fix the outer runs at zero, whose eq
//! tensor selects that one entry with weight one.
//!
//! That factoring holds only when every term sits at the identity, and upstream's compiler emits
//! `sar(shl(x, 63), 63)` as a single doubly-shifted term rather than materialising the
//! intermediate. Measured, that is 30% of a plain CRC-64's terms and 15% of a BLAKE3 Merkle
//! opening's, the latter across twelve distinct outer shifts — so the restriction excluded the
//! circuits this exists to aggregate, and running the one-axis argument once per distinct outer
//! shift would not have scaled either.
//!
//! So each operation's sumcheck runs `2 * LOG_SHIFT_COUNT` shift rounds instead of one slot's,
//! binding the outer variant and amount before the inner ones. The prover's first phase pays for
//! it in one place: its `(variant, amount)` marginal becomes a joint table over both slots,
//! `SHIFT_COUNT^2` entries rather than `SHIFT_COUNT`, since a term's basis is not rank-one across
//! the slots even though its *weight* is.
//!
//! ## The protocol
//!
//! 1. The verifier samples `alpha`. **The claims must already be bound to the channel's Fiat-Shamir
//!    state** — they are part of the public statement, which whoever runs this has absorbed — or
//!    the prover could pick claims after seeing `alpha`.
//! 2. The prover sends one claimed sum per live operation; their total must equal `sum_i alpha^i
//!    value_i`.
//! 3. Each live operation runs a degree-2 sumcheck over its own axes, binding the variant, the
//!    amount, the word index, the constraint index and the operand slot, in that order.
//! 4. At each operation's terminal point the verifier evaluates both factors itself: `W_op` from
//!    the claims (N equality-indicator products), and `basis_op` with **one** monster-shaped pass
//!    ([`evaluate_monster_basis`]), and checks their product against the sumcheck's final claim.
//!
//! Corrupting any one claim moves `sum_i alpha^i value_i` (with probability `1 - (N-1)/|F|` over
//! `alpha`), and the sums the prover can actually prove are fixed by the basis, so some
//! operation's sumcheck or terminal check must fail.
//!
//! ## Groups, and claims of more than one kind
//!
//! A nesting level holds claims about several constraint systems at once — fresh monster claims
//! about the system it verifies, inherited collapsed claims about the systems below — and claims
//! about different systems can never share a sumcheck, because they weight different bases. So
//! the full form, [`verify_batched_basis_discharge`], runs over a chain of **groups**, one per
//! system: one global batching challenge over every claim, one claimed sum per (group, live
//! operation) pair with the claim-sum gate global across them — which is what lets a claim
//! spanning several groups count its value once — one sumcheck per pair, and ONE combined
//! terminal across all of them, published as a single collapsed claim spanning the chain.
//!
//! Both claim kinds enter through explicit lowerings into [`BasisClaim`] — a value plus per-group
//! rank-1 weight tensors — so the batch itself never infers a claim's kind from its shape or
//! position. A monster claim's operand weights are the operand axis's equality tensor and its
//! coefficient the operation axis's weight; a collapsed claim's operand weights are likewise an
//! equality tensor, with `rho^pos * W` on the coefficient. Closure is what makes the tree
//! bottom out: a collapsed claim is again a [`BasisClaim`] over the same bases, so each level
//! re-batches everything below it and the root discharges one claim per chain.

use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment},
	word::Word,
};
use binius_field::{
	BinaryField, Ghash128b as B128,
	field::FieldOps,
	util::{FieldFn, powers},
};
use binius_ip::{
	channel::IPVerifierChannel,
	sumcheck::{SumcheckOutput, verify as verify_sumcheck},
};
use binius_math::multilinear::eq::{eq_ind, eq_ind_partial_eval_scalars};
use binius_utils::checked_arithmetics::log2_ceil_usize;

use crate::{
	deployment::PinnedConstraintSystem,
	monster_eval::{
		BasisSelector, MonsterEvalLayout, evaluate_monster_basis, evaluate_monster_basis_in,
	},
	protocols::shift::{
		BINMUL_ARITY, BITAND_ARITY, INTMUL_ARITY, LOG_MAX_ARITY, LOG_OPERATION_COUNT, ZERO_ARITY,
	},
};

/// Evidence that every claim was bound to the channel's Fiat-Shamir state before the batching
/// challenge was drawn.
///
/// The batch's soundness rests on the prover not being able to choose claims after seeing `alpha`.
/// Nothing inside [`verify_batched_basis_discharge`] can arrange that: the absorb is
/// channel-specific — a recording binds claim *wires*, a replay advances the native state without
/// filling any, a native prover writes the flat elements to its transcript — so the function has to
/// take it on trust from its caller.
///
/// It used to take it on trust silently, as a sentence in the doc comment. Every in-tree caller
/// honoured it, but a new one could skip the absorb and get an argument that is vacuous against
/// adaptive claim choice, with nothing to say so. The failure is quiet in the worst way: if only
/// ONE side skips it the two challengers diverge and the proof fails loudly, so the case that
/// survives testing is the one where prover and verifier both skip it and agree with each other.
///
/// Requiring this value makes the obligation impossible to forget. It does not make it impossible
/// to lie about — minting one is an explicit, greppable act, not a proof that the right claims were
/// absorbed. That is the honest limit of a token: it converts a silent omission into a deliberate
/// misstatement.
#[must_use = "the batch must not be run without binding its claims first"]
#[derive(Debug)]
pub struct ClaimsBound(());

impl ClaimsBound {
	/// Mints the evidence. Call this ONLY from a channel-specific absorb that has just bound every
	/// claim of the batch, in [`crate::delegated_batch`]'s flat order, to the channel.
	pub const fn after_absorbing() -> Self {
		Self(())
	}
}

/// Why a batched discharge was rejected, or could not run.
#[derive(Debug, thiserror::Error)]
pub enum Error {
	/// There is nothing to batch.
	#[error("a batched discharge needs at least one claim")]
	NoClaims,
	/// A claim's sections do not match the constraint system's layout.
	#[error("claim {index} does not match this constraint system's point layout")]
	MalformedClaim { index: usize },
	/// The per-operation sums do not add up to the batched claim values.
	#[error("the per-operation sums do not equal the batched claim values")]
	ClaimSumMismatch,
	/// The final sumcheck claims are not what the basis evaluations say they should be.
	#[error("the terminal check failed: the batch proves different claims")]
	TerminalMismatch,
	/// A sumcheck round was malformed.
	#[error("sumcheck verification failed: {0}")]
	Sumcheck(#[from] binius_ip::sumcheck::Error),
	/// The channel ran dry or rejected an assertion outside the two named checks.
	#[error("channel error: {0}")]
	Channel(#[from] binius_ip::channel::Error),
	/// A collapsed claim is not the length this constraint system's terminal layout calls for.
	#[error("the collapsed claim does not fit this constraint system's terminal layout")]
	MalformedCollapsedClaim,
	/// A collapsed claim's value is not the evaluation its published inputs fix.
	#[error("the collapsed claim's value is not the batched basis evaluation at its inputs")]
	CollapsedMismatch,
	/// The statement is too short to hold a run of statement-plus-collapsed-claim.
	#[error("public statement holds {got} words, too few for a run needing {needed}")]
	CollapsedTooShort { got: usize, needed: usize },
	/// The statement does not divide into whole runs.
	#[error("public statement holds {got} words, not a multiple of the {stride}-word run")]
	CollapsedRagged { got: usize, stride: usize },
}

/// One delegated monster claim, parsed into the sections its published point concatenates.
///
/// The flat layout is the one [`MonsterEvalLayout`] fixes:
///
/// ```text
///   op_batch[2] | operand_batch[3] | r_x' per operation.. | r_s | r_v | r_s_outer | r_v_outer | r_y | r_segment  ||  value
/// ```
///
/// `r_w` keeps `r_y` and the trailing segment selector together, since every use here treats the
/// word index and the segment as one axis.
#[derive(Clone, Debug)]
pub struct DelegatedClaim<F> {
	/// The operation axis's batching challenges, whose equality indicator weights the four
	/// operations in `[Zero, BitAnd, IntMul, BinMul]` order.
	///
	/// This used to be four coefficients, one per operation, with the operand slots carrying that
	/// coefficient's powers. Upstream now batches both axes with equality indicators instead, so
	/// the head is two runs of challenges rather than four coefficients, and a claim's weights are
	/// two tensor expansions rather than a power map.
	pub operation_batch: [F; LOG_OPERATION_COUNT],
	/// The operand axis's batching challenges, shared by all four operations.
	pub operand_batch: [F; LOG_MAX_ARITY],
	/// Each operation's constraint point, same order.
	pub r_x_primes: [Vec<F>; 4],
	/// The inner shift slot's amount challenges — the slot the batch sumchecks over.
	pub r_s: Vec<F>,
	/// The inner shift slot's variant challenges.
	pub r_v: Vec<F>,
	/// The outer shift slot's amount challenges — an axis of the batch's sumcheck, like `r_s`.
	pub r_s_outer: Vec<F>,
	/// The outer shift slot's variant challenges.
	pub r_v_outer: Vec<F>,
	/// The word-index challenges with the segment selector on top: `r_y ++ [r_segment]`.
	pub r_w: Vec<F>,
	/// The claimed evaluation.
	pub value: F,
}

impl<F: Clone> DelegatedClaim<F> {
	/// Parses one claim from its flat `[point.. | value]` elements, as
	/// [`crate::delegated_claim::claims`] yields them.
	///
	/// Returns `None` unless the elements are exactly the layout's point plus one value.
	pub fn parse(layout: &MonsterEvalLayout, elems: &[F]) -> Option<Self> {
		if elems.len() != layout.point_len() + 1 {
			return None;
		}
		let mut off = 0;
		let mut take = |len: usize| {
			let section = elems[off..off + len].to_vec();
			off += len;
			section
		};
		let operation_batch: [F; LOG_OPERATION_COUNT] =
			take(LOG_OPERATION_COUNT).try_into().ok()?;
		let operand_batch: [F; LOG_MAX_ARITY] = take(LOG_MAX_ARITY).try_into().ok()?;
		let r_x_primes = [
			take(layout.zero_r_x_prime_len),
			take(layout.bitand_r_x_prime_len),
			take(layout.intmul_r_x_prime_len),
			take(layout.binmul_r_x_prime_len),
		];
		let r_s = take(layout.r_s_len);
		let r_v = take(layout.r_v_len);
		let r_s_outer = take(layout.r_s_len);
		let r_v_outer = take(layout.r_v_len);
		// `r_y` and the segment selector travel as one axis.
		let r_w = take(layout.r_y_len + 1);
		let value = take(1).pop()?;
		debug_assert_eq!(off, elems.len());
		Some(Self {
			operation_batch,
			operand_batch,
			r_x_primes,
			r_s,
			r_v,
			r_s_outer,
			r_v_outer,
			r_w,
			value,
		})
	}
}

/// One operation's place in the batched argument.
///
/// Both sides derive the same slots from the constraint system, so which operations run — and in
/// which order — is never negotiated over the channel.
#[derive(Clone, Copy, Debug)]
pub struct OperationSlot {
	/// The operation's index in `[Zero, BitAnd, IntMul, BinMul]` order, which is how a claim's
	/// operation weights and `r_x_primes` are indexed.
	pub index: usize,
	/// How many operand slots the operation has.
	pub arity: usize,
	/// The operand axis's variable count: the arity rounded up to a power of two.
	pub log_arity: usize,
	/// The constraint axis's variable count, from the layout's `r_x'` section.
	pub r_x_prime_len: usize,
}

impl OperationSlot {
	/// The slot's total sumcheck variable count.
	///
	/// The axes are, from the low index positions up: the operand slot, the constraint index, the
	/// word index with its segment selector, then a shift run per slot — the inner amount and
	/// variant, then the outer amount and variant. The rounds bind them in the opposite order, so
	/// the outer variant goes first and the operand slot last.
	///
	/// Both shift slots are axes; the module doc says why that has to be so.
	pub const fn n_vars(&self, layout: &MonsterEvalLayout) -> usize {
		self.log_arity
			+ self.r_x_prime_len
			+ (layout.r_y_len + 1)
			+ 2 * (layout.r_s_len + layout.r_v_len)
	}
}

/// The operations a batched discharge runs over, in protocol order.
///
/// An operation with no constraints has an identically zero basis, so both sides skip it rather
/// than prove that zero sums to zero.
pub fn live_operations(
	constraint_system: &ConstraintSystem,
	layout: &MonsterEvalLayout,
) -> Vec<OperationSlot> {
	let arities = [ZERO_ARITY, BITAND_ARITY, INTMUL_ARITY, BINMUL_ARITY];
	let counts = [
		constraint_system.n_zero_constraints(),
		constraint_system.n_and_constraints(),
		constraint_system.n_imul_constraints(),
		constraint_system.n_bmul_constraints(),
	];
	let sections = [
		layout.zero_r_x_prime_len,
		layout.bitand_r_x_prime_len,
		layout.intmul_r_x_prime_len,
		layout.binmul_r_x_prime_len,
	];
	(0..4)
		.filter(|&index| counts[index] > 0)
		.map(|index| OperationSlot {
			index,
			arity: arities[index],
			log_arity: log2_ceil_usize(arities[index]),
			r_x_prime_len: sections[index],
		})
		.collect()
}

/// One operation's share of a basis claim's weight tensor: a scalar coefficient, one weight per
/// operand slot, and an equality-indicator point per remaining axis group.
///
/// The claim asserts its value equals `sum coefficient * <basis_op, operand_scalars (x) eq(x) (x)
/// eq(w) (x) eq(s) (x) eq(v)>` over its operations. A monster claim's operand scalars are the
/// operand axis's equality tensor and its coefficient the operation axis's weight; an inherited
/// collapsed claim's operand scalars are
/// an equality tensor over its terminal's operand axis and its coefficient carries `rho^pos *
/// W_op`. The batch never needs to know which it was given: the kinds are distinguished where
/// they are parsed and lowered, by type, not here by position.
#[derive(Clone, Debug)]
pub struct OperationWeight<E> {
	/// The scalar in front of the whole rank-1 tensor.
	pub coefficient: E,
	/// One weight per operand slot — exactly the operation's arity of them.
	pub operand_scalars: Vec<E>,
	/// The constraint-axis point.
	pub x: Vec<E>,
	/// The word-and-segment-axis point.
	pub w: Vec<E>,
	/// The inner slot's shift-amount-axis point.
	pub s: Vec<E>,
	/// The inner slot's shift-variant-axis point.
	pub v: Vec<E>,
	/// The outer slot's shift-amount-axis point.
	pub s_outer: Vec<E>,
	/// The outer slot's shift-variant-axis point.
	pub v_outer: Vec<E>,
}

impl<E: FieldOps> OperationWeight<E> {
	/// The weight tensor's evaluation at one terminal point, split into its axis sections.
	///
	/// `eq_kk` is the expansion of the terminal's operand-axis section; the operand scalars dot
	/// against it, which is the small vector's multilinear extension there — for an equality
	/// tensor, that tensor's own MLE, which is where the monster's non-linearity in the batching
	/// challenges lives.
	#[allow(clippy::too_many_arguments)]
	fn eval_at(
		&self,
		eq_kk: &[E],
		x_star: &[E],
		w_star: &[E],
		s_star: &[E],
		v_star: &[E],
		s_outer_star: &[E],
		v_outer_star: &[E],
	) -> E {
		let operand_mle = self
			.operand_scalars
			.iter()
			.zip(eq_kk)
			.map(|(scalar, eq)| scalar.clone() * eq)
			.sum::<E>();
		self.coefficient.clone()
			* operand_mle
			* eq_ind(&self.x, x_star)
			* eq_ind(&self.s, s_star)
			* eq_ind(&self.v, v_star)
			* eq_ind(&self.s_outer, s_outer_star)
			* eq_ind(&self.v_outer, v_outer_star)
			* eq_ind(&self.w, w_star)
	}
}

/// One claim in the batch's own vocabulary: a value asserted to equal a known-coefficient
/// combination of basis evaluations across the batch's constraint-system groups.
///
/// `groups` runs parallel to the protocol's group list; entry `g` is either empty — the claim
/// says nothing about that system — or holds one [`OperationWeight`] per live operation of that
/// system, in [`live_operations`] order. A fresh monster claim occupies one group; an inherited
/// collapsed claim occupies the groups of the chain it was published over.
#[derive(Clone, Debug)]
pub struct BasisClaim<E> {
	/// The claimed value, counted once however many groups the claim spans.
	pub value: E,
	/// Per group, this claim's weights over that group's bases, or empty.
	pub groups: Vec<Vec<OperationWeight<E>>>,
}

impl<E: FieldOps> DelegatedClaim<E> {
	/// Lowers a monster claim into the batch's vocabulary, occupying `group` of `n_groups`.
	///
	/// Per live operation: the operation axis's equality weight as the coefficient, the operand
	/// axis's equality expansion on the operand slots, and the claim's own sections on the other
	/// axes — `r_s`, `r_v` and `r_w` shared across operations, as the monster draws them.
	///
	/// The two expansions factor the monster's own batching weight, which is what makes a claim
	/// linear in them: upstream evaluates `<operation_weights,
	/// [op.batched_eval(operand_weights)]>`, and this is that inner product written per operation.
	pub fn to_basis_claim(
		&self,
		group: usize,
		n_groups: usize,
		constraint_system: &ConstraintSystem,
		inout: InoutSegment,
	) -> BasisClaim<E> {
		let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
		// Both shift slots are axes, so the claim's outer runs are equality points like its inner
		// ones and the coefficient carries nothing. This used to be the other way round: the outer
		// runs collapsed to the scalar `eq_0(r_s_outer) * eq_0(r_v_outer)`, which is the identity
		// entry's weight and is correct only when every term sits at that entry.
		let operation_weights = eq_ind_partial_eval_scalars(&self.operation_batch);
		let operand_weights = eq_ind_partial_eval_scalars(&self.operand_batch);
		let weights = live_operations(constraint_system, &layout)
			.iter()
			.map(|slot| OperationWeight {
				coefficient: operation_weights[slot.index].clone(),
				operand_scalars: operand_weights[..slot.arity].to_vec(),
				x: self.r_x_primes[slot.index].clone(),
				w: self.r_w.clone(),
				s: self.r_s.clone(),
				v: self.r_v.clone(),
				s_outer: self.r_s_outer.clone(),
				v_outer: self.r_v_outer.clone(),
			})
			.collect();
		let mut groups = vec![Vec::new(); n_groups];
		groups[group] = weights;
		BasisClaim {
			value: self.value.clone(),
			groups,
		}
	}
}

/// A collapsed claim, parsed into its terminals: what a level's batched discharge published.
///
/// The flat layout over the chain of groups it was published for is
///
/// ```text
///   rho | per (group, live operation), flat in chain order:  W  |  terminal point  ||  value
/// ```
///
/// and the value it asserts is `sum over pairs of rho^pos * W * basis(terminal point)`, which
/// [`discharge_collapsed`] checks directly and [`Self::to_basis_claim`] hands to the next level's
/// batch.
#[derive(Clone, Debug)]
pub struct CollapsedClaim<E> {
	/// The combining challenge the publishing level drew.
	pub rho: E,
	/// Per (group, live operation) pair of the claim's own chain: the weight evaluation the
	/// publishing level computed, and the terminal point its sumcheck bound.
	pub terminals: Vec<(E, Vec<E>)>,
	/// The claimed combined basis evaluation.
	pub value: E,
}

impl<E: Clone> CollapsedClaim<E> {
	/// Parses one collapsed claim from its flat `[inputs.. | value]` elements, against the chain
	/// of groups it was published over.
	///
	/// Returns `None` unless the elements are exactly the chain's terminal layout plus one value.
	pub fn parse(groups: &[(&ConstraintSystem, InoutSegment)], elems: &[E]) -> Option<Self> {
		if elems.len() != collapsed_input_len(groups) + 1 {
			return None;
		}
		let rho = elems[0].clone();
		let mut off = 1;
		let mut terminals = Vec::new();
		for &(constraint_system, inout) in groups {
			let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
			for slot in live_operations(constraint_system, &layout) {
				let weight_eval = elems[off].clone();
				off += 1;
				let point = elems[off..off + slot.n_vars(&layout)].to_vec();
				off += slot.n_vars(&layout);
				terminals.push((weight_eval, point));
			}
		}
		let value = elems[off].clone();
		Some(Self {
			rho,
			terminals,
			value,
		})
	}
}

impl<E: FieldOps> CollapsedClaim<E> {
	/// Lowers a collapsed claim into the batch's vocabulary.
	///
	/// `own_groups` is the chain the claim was published over; `group_map[g]` names the target
	/// batch's group holding the same constraint system as the claim's own group `g` — the
	/// caller's correspondence, stated rather than inferred. Each terminal becomes one
	/// [`OperationWeight`]: coefficient `rho^pos * W`, the terminal's operand-axis section
	/// expanded into per-slot weights, and its other sections as the equality points.
	pub fn to_basis_claim(
		&self,
		own_groups: &[(&ConstraintSystem, InoutSegment)],
		group_map: &[usize],
		n_groups: usize,
	) -> BasisClaim<E> {
		assert_eq!(own_groups.len(), group_map.len(), "one target per own group");
		let mut groups = vec![Vec::new(); n_groups];
		let mut terminals = self.terminals.iter();
		let mut rho_powers = powers(self.rho.clone());
		for (&(constraint_system, inout), &target) in own_groups.iter().zip(group_map) {
			let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
			let weights = live_operations(constraint_system, &layout)
				.iter()
				.map(|slot| {
					let (weight_eval, point) =
						terminals.next().expect("parse checked the terminal count");
					let rho_power = rho_powers.next().expect("powers are unbounded");
					let (kk, rest) = point.split_at(slot.log_arity);
					let (x, rest) = rest.split_at(slot.r_x_prime_len);
					let (w, rest) = rest.split_at(layout.r_y_len + 1);
					let (s, rest) = rest.split_at(layout.r_s_len);
					let (v, rest) = rest.split_at(layout.r_v_len);
					let (s_outer, v_outer) = rest.split_at(layout.r_s_len);
					OperationWeight {
						coefficient: rho_power * weight_eval,
						operand_scalars: eq_ind_partial_eval_scalars(kk)[..slot.arity].to_vec(),
						x: x.to_vec(),
						w: w.to_vec(),
						s: s.to_vec(),
						v: v.to_vec(),
						s_outer: s_outer.to_vec(),
						v_outer: v_outer.to_vec(),
					}
				})
				.collect();
			groups[target] = weights;
		}
		BasisClaim {
			value: self.value.clone(),
			groups,
		}
	}
}

/// Checks that every claim's weights fit the groups' layouts: per group, empty or one
/// correctly-sized weight per live operation.
///
/// Public because the prover asserts the same shapes before building tables over them.
pub fn validate_basis_claims<E>(
	groups: &[(&ConstraintSystem, InoutSegment)],
	claims: &[BasisClaim<E>],
) -> Result<(), Error> {
	let shapes = groups
		.iter()
		.map(|&(constraint_system, inout)| {
			let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
			(layout, live_operations(constraint_system, &layout))
		})
		.collect::<Vec<_>>();
	for (index, claim) in claims.iter().enumerate() {
		if claim.groups.len() != groups.len() {
			return Err(Error::MalformedClaim { index });
		}
		for ((layout, live), weights) in shapes.iter().zip(&claim.groups) {
			if weights.is_empty() {
				continue;
			}
			if weights.len() != live.len() {
				return Err(Error::MalformedClaim { index });
			}
			for (slot, weight) in live.iter().zip(weights) {
				let sections_match = weight.operand_scalars.len() == slot.arity
					&& weight.x.len() == slot.r_x_prime_len
					&& weight.w.len() == layout.r_y_len + 1
					&& weight.s.len() == layout.r_s_len
					&& weight.v.len() == layout.r_v_len
					&& weight.s_outer.len() == layout.r_s_len
					&& weight.v_outer.len() == layout.r_v_len;
				if !sections_match {
					return Err(Error::MalformedClaim { index });
				}
			}
		}
	}
	Ok(())
}

/// Verifies a batched discharge of monster `claims` against one constraint system.
///
/// The single-group form of [`verify_batched_basis_discharge`], with the claims lowered from the
/// monster's own vocabulary. On success every claim's value is the monster's evaluation at its
/// published point, up to the argument's soundness error.
///
/// ## Preconditions
///
/// * The claims are bound to the channel's Fiat-Shamir state (they are part of a public statement
///   the caller absorbed) **before** this call samples the batching challenge.
/// * `claims` is the full set for this constraint system at this level, in slot order — the same
///   order [`crate::delegated_claim::claims`] yields.
pub fn verify_batched_discharge<'a, F, C>(
	constraint_system: &'a ConstraintSystem,
	inout: InoutSegment,
	claims: &[DelegatedClaim<C::Elem>],
	channel: &mut C,
	bound: ClaimsBound,
) -> Result<CollapsedEvalClaim<'a, C::Elem>, Error>
where
	F: BinaryField,
	C: IPVerifierChannel<F>,
	C::Elem: FieldOps<Scalar = F> + From<F>,
{
	let lowered = claims
		.iter()
		.map(|claim| claim.to_basis_claim(0, 1, constraint_system, inout))
		.collect::<Vec<_>>();
	verify_batched_basis_discharge(&[(constraint_system, inout)], &lowered, channel, bound)
}

/// Verifies one batched discharge across constraint-system groups.
///
/// This is the whole argument: one batching challenge over every claim, one claimed sum per
/// (group, live operation) pair whose total must equal the batched claim values, one degree-2
/// sumcheck per pair, and one combined terminal covering every pair's basis evaluation. The
/// terminal is not checked here: it comes back as a [`CollapsedEvalClaim`] — the transcript's
/// combined value with the function and inputs that recompute it — for the caller to discharge,
/// or to publish as the level's own collapsed claim. Claims of different kinds and about different
/// systems ride together; their lowerings ([`DelegatedClaim::to_basis_claim`],
/// [`CollapsedClaim::to_basis_claim`]) said which groups each speaks for.
///
/// ## Preconditions
///
/// * Every claim is bound to the channel's Fiat-Shamir state before this call — fresh claims by the
///   caller's absorb, inherited ones by the observed statements that carry them, all before the
///   batching challenge is drawn.
/// * `claims[i].groups` runs parallel to `groups`.
// `bound` is taken by value on purpose and clippy cannot see why: giving it up is the whole
// mechanism, so one token authorises one batch. Its suggestion to derive `Copy` would let a single
// absorb stand for any number of discharges, which is the property being bought.
#[allow(clippy::needless_pass_by_value)]
pub fn verify_batched_basis_discharge<'a, F, C>(
	groups: &[(&'a ConstraintSystem, InoutSegment)],
	claims: &[BasisClaim<C::Elem>],
	channel: &mut C,
	bound: ClaimsBound,
) -> Result<CollapsedEvalClaim<'a, C::Elem>, Error>
where
	F: BinaryField,
	C: IPVerifierChannel<F>,
	C::Elem: FieldOps<Scalar = F> + From<F>,
{
	if claims.is_empty() || groups.is_empty() {
		return Err(Error::NoClaims);
	}
	validate_basis_claims(groups, claims)?;

	// The batching challenge, and the value the claimed sums must explain. A claim's value counts
	// once however many groups it spans; the sums it must match are spread over those groups'
	// sumchecks, which is what lets one collapsed claim ride into several batches.
	//
	// The caller's evidence is consumed exactly here, at the draw it is evidence about.
	let ClaimsBound(()) = bound;
	let alpha = channel.sample();
	let alpha_powers = powers(alpha).take(claims.len()).collect::<Vec<_>>();
	let batched_value = std::iter::zip(claims, &alpha_powers)
		.map(|(claim, alpha_power)| claim.value.clone() * alpha_power)
		.sum::<C::Elem>();

	let shapes = groups
		.iter()
		.map(|&(constraint_system, inout)| {
			let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
			(layout, live_operations(constraint_system, &layout))
		})
		.collect::<Vec<_>>();
	let n_pairs = shapes.iter().map(|(_, live)| live.len()).sum::<usize>();
	let sums = channel.recv_many(n_pairs)?;
	channel
		.assert_zero(batched_value - sums.iter().cloned().sum::<C::Elem>())
		.map_err(|_| Error::ClaimSumMismatch)?;

	// Each pair's sumcheck, reduced to its final claim and the claims' weight evaluation at its
	// terminal point; the basis side waits for the combining challenge below.
	let mut terminals = Vec::with_capacity(n_pairs);
	let mut sums = sums.into_iter();
	for (group, (layout, live)) in shapes.iter().enumerate() {
		for (position, slot) in live.iter().enumerate() {
			let sum = sums.next().expect("one sum per pair was received");
			let SumcheckOutput {
				eval,
				mut challenges,
			} = verify_sumcheck(slot.n_vars(layout), 2, sum, channel)?;

			// Reverse the challenges into the evaluation point, whose axes then run lowest first.
			challenges.reverse();
			let point = challenges;
			let weight_eval = {
				let (kk_star, rest) = point.split_at(slot.log_arity);
				let (x_star, rest) = rest.split_at(slot.r_x_prime_len);
				let (w_star, rest) = rest.split_at(layout.r_y_len + 1);
				let (s_star, rest) = rest.split_at(layout.r_s_len);
				let (v_star, rest) = rest.split_at(layout.r_v_len);
				let (s_outer_star, v_outer_star) = rest.split_at(layout.r_s_len);

				// The claims' side: one equality-indicator product per claim speaking for this
				// group, silence contributing zero.
				let eq_kk = eq_ind_partial_eval_scalars(kk_star);
				std::iter::zip(claims, &alpha_powers)
					.filter(|(claim, _)| !claim.groups[group].is_empty())
					.map(|(claim, alpha_power)| {
						claim.groups[group][position].eval_at(
							&eq_kk,
							x_star,
							w_star,
							s_star,
							v_star,
							s_outer_star,
							v_outer_star,
						) * alpha_power
					})
					.sum::<C::Elem>()
			};
			terminals.push((eval, weight_eval, point));
		}
	}

	// The basis side, as ONE claim: a fresh challenge combines the per-pair checks into a single
	// value the transcript fixes, and tying that value to the groups' constraint systems — a
	// monster-shaped pass per pair — is left to the holder. A native verifier checks it in the
	// field; a recording either constrains it or publishes the pair as this level's own collapsed
	// claim, spanning every group.
	//
	// The combining challenge must come AFTER every sumcheck: the per-pair terminal errors are
	// fixed by then, so a random combination of them vanishing means each vanished. Summing the
	// checks without it would be unsound in characteristic two — a prover can move an error from
	// one pair's terminal into another's last round polynomial, because the round sum check picks
	// up the error twice and 2x = 0.
	let rho = channel.sample();
	let mut combined_eval = C::Elem::zero();
	let mut inputs = Vec::with_capacity(collapsed_input_len(groups));
	inputs.push(rho.clone());
	for ((eval, weight_eval, point), rho_power) in
		std::iter::zip(terminals, powers(rho).take(n_pairs))
	{
		combined_eval += eval * &rho_power;
		inputs.push(weight_eval);
		inputs.extend(point);
	}
	Ok(CollapsedEvalClaim {
		eval_fn: BatchedBasisEvalFn::new(groups.to_vec()),
		inputs,
		claimed: combined_eval,
	})
}

/// The batched terminal, still to be tied to the constraint systems.
///
/// [`verify_batched_basis_discharge`] closes every pair's sumcheck and leaves this behind: the
/// combined terminal value its transcript fixed, with the function and inputs that recompute it
/// from the groups' constraint systems. The sumchecks tie the claims to this one value;
/// discharging this ties the value to the systems, so an undischarged claim leaves the whole
/// batch unproven.
///
/// No prover message backs the value — it is the sumchecks' own combined terminal — so
/// discharging is the check the old inline `assert_zero` performed, moved to where the holder
/// can choose how to perform it: [`Self::check_native`] in the field, [`Self::check_symbolic`]
/// in constraints, or publishing `inputs` and `claimed` as the level's own collapsed claim for
/// [`discharge_collapsed`] to check one level up.
///
/// Dropping a claim drops a check, so it is `#[must_use]`.
#[must_use]
#[derive(Debug)]
pub struct CollapsedEvalClaim<'a, E> {
	/// Evaluates the combined basis from `inputs`.
	pub eval_fn: BatchedBasisEvalFn<'a>,
	/// The flat input `eval_fn` reads: the combining challenge, then each pair's weight
	/// evaluation and terminal point — [`collapsed_input_len`] elements.
	pub inputs: Vec<E>,
	/// The combined terminal the sumchecks produced, which `eval_fn` must return.
	pub claimed: E,
}

impl<F: BinaryField> CollapsedEvalClaim<'_, F> {
	/// Discharges the claim in the field: evaluates the combined basis and compares.
	pub fn check_native(self) -> Result<(), Error> {
		if self.eval_fn.call_native(&self.inputs) == self.claimed {
			Ok(())
		} else {
			Err(Error::TerminalMismatch)
		}
	}
}

impl<E> CollapsedEvalClaim<'_, E> {
	/// Discharges the claim over `channel`'s elements: evaluates the combined basis there and
	/// asserts it equals the claimed value — the discharge for a channel carrying elements as
	/// wires, where the evaluation becomes a sub-circuit.
	pub fn check_symbolic<F, C>(self, channel: &mut C) -> Result<(), Error>
	where
		F: BinaryField,
		C: IPVerifierChannel<F, Elem = E>,
		E: FieldOps<Scalar = F> + From<F>,
	{
		let Self {
			eval_fn,
			inputs,
			claimed,
		} = self;
		let combined_basis = FieldFn::<F>::call::<E>(&eval_fn, &inputs);
		channel
			.assert_zero(combined_basis - claimed)
			.map_err(|_| Error::TerminalMismatch)?;
		Ok(())
	}
}

/// The number of field elements the batched terminal's public-value input holds, over a chain of
/// groups.
///
/// The combining challenge, then per (group, live operation) pair — flat in chain order — its
/// weight evaluation followed by its terminal point. A discharger needs this to find where a
/// published collapsed claim begins; everything in it is fixed by the constraint systems. A
/// single-group chain reproduces the layout a one-system batch publishes.
pub fn collapsed_input_len(groups: &[(&ConstraintSystem, InoutSegment)]) -> usize {
	1 + groups
		.iter()
		.map(|&(constraint_system, inout)| {
			let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
			live_operations(constraint_system, &layout)
				.iter()
				.map(|slot| 1 + slot.n_vars(&layout))
				.sum::<usize>()
		})
		.sum::<usize>()
}

/// How many words a collapsed claim occupies at the end of a public statement.
///
/// Two per field element: the terminal inputs, then the one combined value — the same convention
/// as [`crate::delegated_claim::claim_words`] for a monster claim.
pub fn collapsed_claim_words(groups: &[(&ConstraintSystem, InoutSegment)]) -> usize {
	(collapsed_input_len(groups) + 1) * 2
}

/// Checks a collapsed claim: that its value is the batched basis evaluation at its published
/// inputs, over the chain of groups the publishing level batched.
///
/// This checks ONE claim, already sliced out of the statement. For a circuit that aggregates
/// several proofs, use [`discharge_collapsed_all`], which owns the stride arithmetic — reading one
/// claim off the end of a multi-proof statement checks the last and silently passes over the rest,
/// which is a bug this codebase has shipped twice.
///
/// [`crate::delegated_claim::discharge_all`] is the same thing for a delegating level. A circuit
/// that verifies a batched discharge in-circuit under the delegating policy leaves exactly one
/// value unconstrained — the combined basis evaluation — and publishes it with its inputs as its
/// own claim. Everything else in that claim (the combining challenge, the weight evaluations, the
/// terminal points) is constrained by the circuit to be derived from its children's claims and
/// transcript, so checking this one equation closes the loop.
///
/// `elems` is the flat `[inputs.. | value]` run, as the claim is published.
pub fn discharge_collapsed(
	pinned: &[(PinnedConstraintSystem<'_>, InoutSegment)],
	elems: &[B128],
) -> Result<(), Error> {
	let groups = pinned
		.iter()
		.map(|(system, inout)| (system.get(), *inout))
		.collect::<Vec<_>>();
	let groups = groups.as_slice();
	if elems.len() != collapsed_input_len(groups) + 1 {
		return Err(Error::MalformedCollapsedClaim);
	}
	let (inputs, value) = elems.split_at(elems.len() - 1);
	let evaluated = BatchedBasisEvalFn::new(groups.to_vec()).call_native(inputs);
	if evaluated != value[0] {
		return Err(Error::CollapsedMismatch);
	}
	Ok(())
}

/// Checks every collapsed claim in an aggregating circuit's public statement.
///
/// [`discharge_collapsed`] takes one claim, already sliced out. That is the shape that produced a
/// bug twice on the monster-claim side: a caller re-derived the stride by hand, read one claim off
/// the end, and returned success over the rest. [`crate::delegated_claim::discharge_all`] exists so
/// the arithmetic lives in one place, and its docstring says as much — but the collapsed path had
/// no equivalent, so the analogy it drew was false in precisely the respect that mattered.
///
/// A circuit aggregating several proofs lays its public segment down per proof, so the claims are
/// interleaved rather than gathered at the end:
///
/// ```text
///   [ statement | collapsed claim ][ statement | collapsed claim ] ...
/// ```
///
/// Returns how many claims were checked. Like [`crate::delegated_claim::discharge_all`], that is a
/// **shape** quantity — `public.len()` divided by the stride — so comparing it against the number
/// of proofs expected catches a deployment mismatch. It does not certify that many *distinct*
/// proofs: the slots are independent sub-statements by construction, so a prover may put one valid
/// proof in every slot. Distinctness is the application's business.
pub fn discharge_collapsed_all(
	pinned: &[(PinnedConstraintSystem<'_>, InoutSegment)],
	public: &[Word],
	statement_words: usize,
) -> Result<usize, Error> {
	let groups = pinned
		.iter()
		.map(|(system, inout)| (system.get(), *inout))
		.collect::<Vec<_>>();
	let groups = groups.as_slice();
	let claim = collapsed_claim_words(groups);
	let stride = statement_words + claim;
	if stride == 0 || public.len() < stride {
		return Err(Error::CollapsedTooShort {
			got: public.len(),
			needed: stride,
		});
	}
	if !public.len().is_multiple_of(stride) {
		return Err(Error::CollapsedRagged {
			got: public.len(),
			stride,
		});
	}

	let mut checked = 0;
	for run in public.chunks_exact(stride) {
		discharge_collapsed(pinned, &words_to_elems(&run[stride - claim..]))?;
		checked += 1;
	}
	Ok(checked)
}

/// Reassembles field elements from the word pairs a witness filler writes, low half first.
///
/// The same convention [`crate::delegated_claim`] reads monster claims with; the two must agree
/// because a statement can carry both kinds.
fn words_to_elems(words: &[Word]) -> Vec<B128> {
	words
		.chunks_exact(2)
		.map(|pair| B128::from(u128::from(pair[0].0) | (u128::from(pair[1].0) << 64)))
		.collect()
}

/// The batched terminal's basis side, as a [`FieldFn`] over public-channel-derived inputs.
///
/// The inputs are the flat concatenation
///
/// ```text
///   rho | per (group, live operation) pair:  W  |  its terminal point (kk* | x* | w* | s* | v*)
/// ```
///
/// and the value is `sum over pairs of rho^pos * W * basis(terminal point)`, each pair's basis
/// evaluated over its own group's system with the operand axis carrying `eq(kk*)` weights and the
/// group's other operations zeroed — one monster-shaped pass per pair, sharing nothing across
/// them because each sumcheck drew its own challenges.
///
/// The weight evaluations ride as inputs rather than being recomputed so that the value is a
/// function of this flat vector alone: a collapsed claim publishes exactly these inputs, and
/// [`discharge_collapsed`] re-evaluates this function over them without needing the child claims.
#[derive(Debug)]
pub struct BatchedBasisEvalFn<'a> {
	groups: Vec<(&'a ConstraintSystem, InoutSegment)>,
}

impl<'a> BatchedBasisEvalFn<'a> {
	/// Wraps a chain of constraint-system groups for the batched terminal evaluation.
	pub const fn new(groups: Vec<(&'a ConstraintSystem, InoutSegment)>) -> Self {
		Self { groups }
	}

	/// Splits the flat input and evaluates, with the per-pair basis evaluation supplied by the
	/// caller — the generic and native paths differ only there.
	fn evaluate<E: FieldOps>(
		&self,
		vals: &[E],
		mut basis: impl FnMut(
			&ConstraintSystem,
			InoutSegment,
			&OperationSlot,
			&[E],   /* flat point */
			Vec<E>, /* the operand axis's equality point */
		) -> E,
	) -> E {
		assert_eq!(
			vals.len(),
			collapsed_input_len(&self.groups),
			"the input is the terminal layout's flat vector"
		);

		let rho = vals[0].clone();
		let mut rho_powers = powers(rho);
		let mut off = 1;
		let mut acc = E::zero();
		for &(constraint_system, inout) in &self.groups {
			let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
			let section_offsets = {
				// The point opens with the operation- and operand-batching runs, so the first
				// operator section starts past both. It used to be four lambdas, one per
				// operation; upstream's eq-indicator batching made it two runs of a different
				// total length, which is why this is the constants rather than a literal.
				let zero = LOG_OPERATION_COUNT + LOG_MAX_ARITY;
				let bitand = zero + layout.zero_r_x_prime_len;
				let intmul = bitand + layout.bitand_r_x_prime_len;
				let binmul = intmul + layout.intmul_r_x_prime_len;
				[zero, bitand, intmul, binmul]
			};
			let off_s = section_offsets[3] + layout.binmul_r_x_prime_len;
			let off_v = off_s + layout.r_s_len;
			// The outer slot's runs are filled from the terminal like the inner ones. They used to
			// stay at zero, whose eq tensor selects the identity entry with weight one — right
			// only for a system with no doubly-shifted term in it.
			let off_s_outer = off_v + layout.r_v_len;
			let off_v_outer = off_s_outer + layout.r_s_len;
			let off_w = off_v_outer + layout.r_v_len;

			for slot in live_operations(constraint_system, &layout) {
				let rho_power = rho_powers.next().expect("powers are unbounded");
				let weight_eval = vals[off].clone();
				off += 1;
				let point = &vals[off..off + slot.n_vars(&layout)];
				off += slot.n_vars(&layout);

				let (kk_star, rest) = point.split_at(slot.log_arity);
				let (x_star, rest) = rest.split_at(slot.r_x_prime_len);
				let (w_star, rest) = rest.split_at(layout.r_y_len + 1);
				let (s_star, rest) = rest.split_at(layout.r_s_len);
				let (v_star, rest) = rest.split_at(layout.r_v_len);
				let (s_outer_star, v_outer_star) = rest.split_at(layout.r_s_len);

				// The pair's basis at its terminal point: the monster point from the operator
				// sections onward, with this operation's filled and the group's others read but
				// weighted to nothing by the selector. The batching head is the selector's, so it
				// is not part of this vector.
				let head = LOG_OPERATION_COUNT + LOG_MAX_ARITY;
				let mut flat = vec![E::zero(); layout.point_len() - head];
				flat[section_offsets[slot.index] - head
					..section_offsets[slot.index] - head + slot.r_x_prime_len]
					.clone_from_slice(x_star);
				flat[off_s - head..off_s - head + layout.r_s_len].clone_from_slice(s_star);
				flat[off_v - head..off_v - head + layout.r_v_len].clone_from_slice(v_star);
				flat[off_s_outer - head..off_s_outer - head + layout.r_s_len]
					.clone_from_slice(s_outer_star);
				flat[off_v_outer - head..off_v_outer - head + layout.r_v_len]
					.clone_from_slice(v_outer_star);
				flat[off_w - head..off_w - head + layout.r_y_len + 1].clone_from_slice(w_star);
				acc += basis(constraint_system, inout, &slot, &flat, kk_star.to_vec())
					* weight_eval * rho_power;
			}
		}
		debug_assert_eq!(off, vals.len());
		acc
	}
}

impl<F: BinaryField> FieldFn<F> for BatchedBasisEvalFn<'_> {
	fn call<E: FieldOps<Scalar = F> + From<F>>(&self, vals: &[E]) -> E {
		self.evaluate(vals, |constraint_system, inout, slot, flat, operand_point| {
			let selector = BasisSelector {
				operation: slot.index,
				operand_point,
			};
			evaluate_monster_basis_in(constraint_system, inout, flat, &selector)
				.expect("the flat point was built to the layout's length")
		})
	}

	fn call_native(&self, vals: &[F]) -> F {
		self.evaluate(vals, |constraint_system, inout, slot, flat, operand_point| {
			let selector = BasisSelector {
				operation: slot.index,
				operand_point,
			};
			evaluate_monster_basis(constraint_system, inout, flat, &selector)
				.expect("the flat point was built to the layout's length")
		})
	}
}

#[cfg(test)]
mod tests {
	use binius_core::{
		constraint_system::{AndConstraint, Shift, ShiftedValueIndex, ValueIndex},
		word::Word,
	};
	use binius_transcript::VerifierTranscript;

	use super::*;
	use crate::{
		config::{B128, StdChallenger},
		delegated_claim::{Error as DischargeError, Level, discharge_tree},
	};

	/// A system carrying a genuine shift pair, which the terminal basis evaluation asserts on.
	fn doubly_shifted_system() -> ConstraintSystem {
		ConstraintSystem {
			constants: vec![Word::ZERO; 2],
			n_inout: 0,
			n_private: 2,
			zero_constraints: Vec::new(),
			and_constraints: vec![AndConstraint([
				vec![ShiftedValueIndex::new(
					ValueIndex::private(0),
					[Shift::srl(3), Shift::sll(3)],
				)],
				vec![ShiftedValueIndex::plain(ValueIndex::private(1))],
				vec![ShiftedValueIndex::plain(ValueIndex::private(1))],
			])],
			imul_constraints: Vec::new(),
			bmul_constraints: Vec::new(),
		}
	}

	/// A genuine shift pair is read by BOTH dischargers, not refused by either.
	///
	/// It used to be refused by both, then — once the per-claim walk's guard came off — by the
	/// batch alone. Neither is true now: the batch sumchecks the outer slot as an axis, so a
	/// doubly-shifted system is inside what it proves and it runs on into its shape checks.
	///
	/// What those checks then say is all this can assert from the verifier crate, which has no
	/// prover: an empty claim set is `NoClaims`, and a walk with an empty statement is `TooShort`.
	/// Both are the *shape* refusals, reached only by getting past a guard that is no longer
	/// there. The load-bearing evidence is `batched_discharge.rs`, which proves and discharges a
	/// real CRC-64 aggregate whose terms are 30% `Sll(63) then Sar(63)`.
	#[test]
	fn a_shift_pair_is_read_by_both_dischargers() {
		let cs = doubly_shifted_system();
		cs.validate()
			.expect("a genuine shift pair is a well-formed system");
		assert!(
			cs.and_constraints[0].0[0][0].is_doubly_shifted(),
			"the fixture must carry a pair, or neither half below says anything"
		);

		// The batched discharge reaches its own shape check rather than refusing on the pair.
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), Vec::new());
		let claims: [DelegatedClaim<B128>; 0] = [];
		assert!(matches!(
			verify_batched_discharge(
				&cs,
				InoutSegment::Public,
				&claims,
				&mut transcript,
				ClaimsBound::after_absorbing(),
			),
			Err(Error::NoClaims)
		));

		// The one-by-one walk likewise: an empty statement cannot hold the claim this system
		// calls for, which is what a walk that got past a guard reports.
		assert!(matches!(
			discharge_tree(
				&[Level {
					constraint_system: &cs,
					arity: 1,
				}],
				InoutSegment::Public,
				&[],
				0,
			),
			Err(DischargeError::TooShort { .. })
		));
	}
}
