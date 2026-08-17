// Copyright 2026 The Binius Developers

//! Discharging every delegated monster claim of an aggregate with one batched argument.
//!
//! [`crate::delegated_claim::discharge_all`] evaluates the monster once per claim, `O(N x CS)`
//! work at the root. The claims are all evaluations of the same function, so they batch: a random
//! coefficient collapses N claims into one sum, a sumcheck reduces that sum to a single point,
//! and the root pays one monster-shaped evaluation plus `O(N log CS)` of equality-indicator
//! arithmetic. At transaction scale that turns seconds of validator work into the cost of one
//! discharge.
//!
//! ## The decomposition the argument runs over
//!
//! The monster is not linear in its lambdas — operand slot `k` of an operation carries
//! `lambda^(k+1)` — but it is linear in a claim-weight tensor that factors per axis. Writing
//! `basis_op` for the operation's 0/1 term indicator over the axes
//! `(operand slot | constraint | shift amount | shift variant | word+segment)`:
//!
//! ```text
//!   M(p) = sum_op <basis_op, pow(lambda_op) (x) eq(r_x'_op) (x) eq(r_s) (x) eq(r_v) (x) eq(r_w)>
//! ```
//!
//! where `pow(lambda)` is `(lambda, lambda^2, ..)` on the operand axis and `r_w` is the claim's
//! word-index point `r_y ++ r_segment`. `basis_op` depends only on the constraint system, so with
//! a batching challenge `alpha` the N claims' weight tensors sum into one weight per operation,
//! and the whole batch is `sum_op <basis_op, W_op>`.
//!
//! ## The protocol
//!
//! 1. The verifier samples `alpha`. **The claims must already be bound to the channel's
//!    Fiat-Shamir state** — they are part of the public statement, which whoever runs this has
//!    absorbed — or the prover could pick claims after seeing `alpha`.
//! 2. The prover sends one claimed sum per live operation; their total must equal
//!    `sum_i alpha^i value_i`.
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
//! This handles the claims of **one aggregation level against one constraint system**. A nested
//! tree runs one batched discharge per level, grouping each level's claims exactly as
//! [`crate::delegated_claim::discharge_tree`] walks them; claims against different constraint
//! systems never share a basis and cannot share a batch.

use binius_core::constraint_system::{ConstraintSystem, InoutSegment};
use binius_field::{BinaryField, Field, util::powers};
use binius_ip::{
	channel::IPVerifierChannel,
	sumcheck::{SumcheckOutput, verify as verify_sumcheck},
};
use binius_math::multilinear::eq::{eq_ind, eq_ind_partial_eval_scalars};
use binius_utils::checked_arithmetics::log2_ceil_usize;

use crate::delegated_claim::is_dischargeable;
use crate::protocols::shift::{
	BINMUL_ARITY, BITAND_ARITY, INTMUL_ARITY, MonsterEvalLayout, MonsterOperandScalars, ZERO_ARITY,
	evaluate_monster_basis,
};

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
	/// An operation's final sumcheck claim is not the product of its two factors.
	#[error("operation {operation}'s terminal check failed: the batch proves different claims")]
	TerminalMismatch { operation: usize },
	/// A sumcheck round was malformed.
	#[error("sumcheck verification failed: {0}")]
	Sumcheck(#[from] binius_ip::sumcheck::Error),
	/// The channel ran dry or rejected an assertion outside the two named checks.
	#[error("channel error: {0}")]
	Channel(#[from] binius_ip::channel::Error),
	/// The constraint system carries a term the terminal basis evaluation cannot read.
	#[error("the constraint system holds a doubly-shifted term, which discharging cannot evaluate")]
	Unsupported,
}

/// One delegated monster claim, parsed into the sections its published point concatenates.
///
/// The flat layout is the one [`MonsterEvalLayout`] fixes:
///
/// ```text
///   lambdas[4] | r_x' per operation.. | r_s | r_v | r_y | r_segment  ||  value
/// ```
///
/// `r_w` keeps `r_y` and the trailing segment selector together, since every use here treats the
/// word index and the segment as one axis.
#[derive(Clone, Debug)]
pub struct DelegatedClaim<F> {
	/// The four batching coefficients, in `[Zero, BitAnd, IntMul, BinMul]` order.
	pub lambdas: [F; 4],
	/// Each operation's constraint point, same order.
	pub r_x_primes: [Vec<F>; 4],
	/// The shift-amount challenges.
	pub r_s: Vec<F>,
	/// The shift-variant challenges.
	pub r_v: Vec<F>,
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
		let lambdas: [F; 4] = take(4).try_into().ok()?;
		let r_x_primes = [
			take(layout.zero_r_x_prime_len),
			take(layout.bitand_r_x_prime_len),
			take(layout.intmul_r_x_prime_len),
			take(layout.binmul_r_x_prime_len),
		];
		let r_s = take(layout.r_s_len);
		let r_v = take(layout.r_v_len);
		// `r_y` and the segment selector travel as one axis.
		let r_w = take(layout.r_y_len + 1);
		let value = take(1).pop()?;
		debug_assert_eq!(off, elems.len());
		Some(Self {
			lambdas,
			r_x_primes,
			r_s,
			r_v,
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
	/// `lambdas` and `r_x_primes` are indexed.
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
	/// word index with its segment selector, the shift amount, and the shift variant. The rounds
	/// bind them in the opposite order.
	pub const fn n_vars(&self, layout: &MonsterEvalLayout) -> usize {
		self.log_arity + self.r_x_prime_len + (layout.r_y_len + 1) + layout.r_s_len + layout.r_v_len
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

/// Checks that every claim's sections match the layout.
fn validate_claims<F>(
	layout: &MonsterEvalLayout,
	claims: &[DelegatedClaim<F>],
) -> Result<(), Error> {
	for (index, claim) in claims.iter().enumerate() {
		let sections_match = claim.r_x_primes[0].len() == layout.zero_r_x_prime_len
			&& claim.r_x_primes[1].len() == layout.bitand_r_x_prime_len
			&& claim.r_x_primes[2].len() == layout.intmul_r_x_prime_len
			&& claim.r_x_primes[3].len() == layout.binmul_r_x_prime_len
			&& claim.r_s.len() == layout.r_s_len
			&& claim.r_v.len() == layout.r_v_len
			&& claim.r_w.len() == layout.r_y_len + 1;
		if !sections_match {
			return Err(Error::MalformedClaim { index });
		}
	}
	Ok(())
}

/// `W_op` at one claim and one terminal point: the claim's weight tensor evaluated coordinate by
/// coordinate.
///
/// The operand-axis factor is the power map's multilinear extension,
/// `sum_k lambda^(k+1) eq(kk; k)`, which is where the monster's lambda powers live in the batch.
fn claim_weight_eval<F: Field>(
	claim: &DelegatedClaim<F>,
	slot: &OperationSlot,
	eq_kk: &[F],
	x_star: &[F],
	w_star: &[F],
	s_star: &[F],
	v_star: &[F],
) -> F {
	let pow_mle = powers(claim.lambdas[slot.index])
		.skip(1)
		.take(slot.arity)
		.zip(eq_kk)
		.map(|(lambda_power, &eq)| lambda_power * eq)
		.sum::<F>();
	pow_mle
		* eq_ind(&claim.r_x_primes[slot.index], x_star)
		* eq_ind(&claim.r_s, s_star)
		* eq_ind(&claim.r_v, v_star)
		* eq_ind(&claim.r_w, w_star)
}

/// Verifies a batched discharge of `claims` against one constraint system.
///
/// The counterpart of `binius_prover`'s `prove_batched_discharge`; see the module docs for the
/// protocol. On success every claim's value is the monster's evaluation at its published point,
/// up to the argument's soundness error.
///
/// ## Preconditions
///
/// * The claims are bound to the channel's Fiat-Shamir state (they are part of a public statement
///   the caller absorbed) **before** this call samples the batching challenge.
/// * `claims` is the full set for this constraint system at this level, in slot order — the same
///   order [`crate::delegated_claim::claims`] yields.
pub fn verify_batched_discharge<F, C>(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	claims: &[DelegatedClaim<F>],
	channel: &mut C,
) -> Result<(), Error>
where
	F: BinaryField,
	C: IPVerifierChannel<F, Elem = F>,
{
	// The same guard the one-by-one discharge applies, for the same reason: the terminal basis
	// evaluation asserts on a doubly-shifted term, and a library entry point taking the
	// constraint system as a parameter must error rather than abort. Checked before anything
	// touches the channel.
	if !is_dischargeable(constraint_system) {
		return Err(Error::Unsupported);
	}

	let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
	if claims.is_empty() {
		return Err(Error::NoClaims);
	}
	validate_claims(&layout, claims)?;

	// The batching challenge, and the value the per-operation sums must explain.
	let alpha = channel.sample();
	let alpha_powers = powers(alpha).take(claims.len()).collect::<Vec<_>>();
	let batched_value = std::iter::zip(claims, &alpha_powers)
		.map(|(claim, &alpha_power)| claim.value * alpha_power)
		.sum::<F>();

	let live = live_operations(constraint_system, &layout);
	let per_operation_sums = channel.recv_many(live.len())?;
	channel
		.assert_zero(batched_value - per_operation_sums.iter().copied().sum::<F>())
		.map_err(|_| Error::ClaimSumMismatch)?;

	for (slot, &sum) in std::iter::zip(&live, &per_operation_sums) {
		let SumcheckOutput {
			eval,
			mut challenges,
		} = verify_sumcheck(slot.n_vars(&layout), 2, sum, channel)?;

		// Reverse the challenges into the evaluation point, then split it into the axes the
		// rounds bound, lowest first.
		challenges.reverse();
		let point = challenges;
		let (kk_star, rest) = point.split_at(slot.log_arity);
		let (x_star, rest) = rest.split_at(slot.r_x_prime_len);
		let (w_star, rest) = rest.split_at(layout.r_y_len + 1);
		let (s_star, v_star) = rest.split_at(layout.r_s_len);

		// The claims' side: N equality-indicator products against the terminal point.
		let eq_kk = eq_ind_partial_eval_scalars(kk_star);
		let weight_eval = std::iter::zip(claims, &alpha_powers)
			.map(|(claim, &alpha_power)| {
				alpha_power * claim_weight_eval(claim, slot, &eq_kk, x_star, w_star, s_star, v_star)
			})
			.sum::<F>();

		// The basis side: one monster-shaped pass, isolated to this operation by zero weights on
		// the others. The flat point's lambda slots are dead, and the other operations' `r_x'`
		// sections are read but weighted by zero, so zeros serve for all of them.
		let mut flat = vec![F::ZERO; layout.point_len()];
		let section_offsets = {
			let zero = 4;
			let bitand = zero + layout.zero_r_x_prime_len;
			let intmul = bitand + layout.bitand_r_x_prime_len;
			let binmul = intmul + layout.intmul_r_x_prime_len;
			[zero, bitand, intmul, binmul]
		};
		let off_s = section_offsets[3] + layout.binmul_r_x_prime_len;
		let off_v = off_s + layout.r_s_len;
		let off_w = off_v + layout.r_v_len;
		flat[section_offsets[slot.index]..section_offsets[slot.index] + slot.r_x_prime_len]
			.clone_from_slice(x_star);
		flat[off_s..off_s + layout.r_s_len].clone_from_slice(s_star);
		flat[off_v..off_v + layout.r_v_len].clone_from_slice(v_star);
		flat[off_w..off_w + layout.r_y_len + 1].clone_from_slice(w_star);

		let scalars = operand_scalars_for(slot.index, eq_kk[..slot.arity].to_vec());
		let basis = evaluate_monster_basis(constraint_system, inout, &flat, &scalars)
			.expect("the flat point was built to the layout's length");

		channel
			.assert_zero(eval - basis * weight_eval)
			.map_err(|_| Error::TerminalMismatch {
				operation: slot.index,
			})?;
	}

	Ok(())
}

/// Slot weights isolating one operation: the given weights there, zeros everywhere else.
fn operand_scalars_for<F: Field>(index: usize, weights: Vec<F>) -> MonsterOperandScalars<F> {
	let mut scalars = MonsterOperandScalars {
		zero: vec![F::ZERO; ZERO_ARITY],
		bitand: vec![F::ZERO; BITAND_ARITY],
		intmul: vec![F::ZERO; INTMUL_ARITY],
		binmul: vec![F::ZERO; BINMUL_ARITY],
	};
	match index {
		0 => scalars.zero = weights,
		1 => scalars.bitand = weights,
		2 => scalars.intmul = weights,
		3 => scalars.binmul = weights,
		_ => panic!("four operations"),
	}
	scalars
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

	/// A system discharging cannot read is refused with an error, never an abort — by the batched
	/// check here, and by the one-by-one walk whose guard this also pins (it landed untested).
	///
	/// Such a system is not malformed: the shift prover weights a pair's outer slot to zero. It is
	/// simply outside what the monster evaluation can read, and both dischargers take it as a
	/// deployment parameter, where a wrong one must return rather than kill the process.
	#[test]
	fn an_undischargeable_system_is_refused_not_aborted() {
		let cs = doubly_shifted_system();
		cs.validate()
			.expect("a genuine shift pair is a well-formed system");

		// The batched discharge refuses before touching the channel, so an empty transcript and an
		// empty claim set suffice.
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), Vec::new());
		let claims: [DelegatedClaim<B128>; 0] = [];
		assert!(matches!(
			verify_batched_discharge(&cs, InoutSegment::Public, &claims, &mut transcript),
			Err(Error::Unsupported)
		));

		// The one-by-one walk refuses the same way, before its shape checks.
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
			Err(DischargeError::Unsupported)
		));
	}
}
