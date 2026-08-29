// Copyright 2026 The Binius Developers

//! The batched discharge over a constraint system carrying **all four operations**.
//!
//! Every other test of this argument runs on the CRC-64 fixture, whose shape is
//!
//! ```text
//!     n_and=256  n_zero=508  n_imul=0  n_bmul=0
//! ```
//!
//! and `live_operations` filters on a non-zero constraint count, so those runs only ever occupy
//! the Zero and BitAnd slots. Half the per-operation paths through the argument — the claim's
//! lowering, the basis selector that isolates one operation at a sumcheck's terminal, and the
//! prover's marginal — have never been exercised at all.
//!
//! BinMul is the slot that most wants covering. Its arity is six, so its `log_arity` is three,
//! which is exactly [`LOG_MAX_ARITY`]: its operand point fills the selector's head with nothing
//! left to zero-extend, the one case where the padding argument the other slots rest on does no
//! work. IntMul's arity of four is the case where the padding is exact.
//!
//! # Why no proof is needed
//!
//! The argument's contract is a statement about published numbers: *the claimed value is the
//! wiring multilinear's value at the claimed point*. A claim is honest exactly when
//! [`evaluate_monster`] returns its value at its point, so honest claims can be minted directly
//! rather than harvested from a verification run. That is not a weakening — it is the same
//! predicate the discharge checks — and it buys a fixture whose operator mix is chosen rather
//! than inherited from whatever circuit happened to be proved.

use binius_core::{
	ShiftVariant,
	constraint_system::{
		AndConstraint, BmulConstraint, Composition, ConstraintSystem, ImulConstraint, InoutSegment,
		Operand, Shift, ShiftedValueIndex, ValueIndex, ZeroConstraint,
	},
	word::Word,
};
use binius_field::{Field, Random};
use binius_prover::{delegated_batch::prove_batched_discharge, protocols::shift::KeyCollection};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
	config::{B128, StdChallenger},
	delegated_batch::{
		ClaimsBound, DelegatedClaim, Error as BatchError, live_operations, verify_batched_discharge,
	},
	monster_eval::{MonsterEvalLayout, evaluate_monster},
	protocols::shift::{BINMUL_ARITY, BITAND_ARITY, INTMUL_ARITY, LOG_MAX_ARITY, ZERO_ARITY},
};
use rand::{RngExt, SeedableRng, rngs::StdRng};

/// The segment the claims are about. One choice throughout, since the point of this file is the
/// operator mix and not the word-index cut.
const INOUT: InoutSegment = InoutSegment::Public;

/// A constraint system holding constraints of every operation, with genuine shift pairs.
///
/// Mirrors the generator `binius_prover`'s monster-multilinear cross-check uses, which is not
/// exported; the counts differ only in being small enough to prove quickly here.
fn all_operations_system(rng: &mut StdRng) -> ConstraintSystem {
	let n_const = 3usize;
	let n_inout = 2usize;
	let n_private = 5usize;

	let random_value = |rng: &mut StdRng| match rng.random_range(0..3) {
		0 => ValueIndex::constant(rng.random_range(0..n_const) as u32),
		1 => ValueIndex::inout(rng.random_range(0..n_inout) as u32),
		_ => ValueIndex::private(rng.random_range(0..n_private) as u32),
	};
	let random_operand = |rng: &mut StdRng| -> Operand {
		(0..rng.random_range(0..=2))
			.map(|_| {
				let value = random_value(rng);
				if rng.random_range(0..4) == 0 {
					// A plain term, whose canonical spelling is the identity shift.
					return ShiftedValueIndex::plain(value);
				}
				// A genuine shift: the amount starts at one, since a zero amount spells the
				// identity and only `plain` is its canonical form.
				let shift = |rng: &mut StdRng| {
					let variant = ShiftVariant::ALL[rng.random_range(0..ShiftVariant::ALL.len())];
					let amount = rng.random_range(1..variant.max_amount()) as u8;
					Shift { variant, amount }
				};
				let inner = shift(rng);
				if rng.random_range(0..3) == 0 {
					// A genuine pair, the shape the compiler emits for `sar(shl(x, 63), 63)`.
					// Without these the outer shift slot is only ever read at its identity entry.
					// `compose` is the validator's own predicate, so ask it rather than guess.
					for _ in 0..16 {
						let outer = shift(rng);
						if Shift::compose(inner, outer) == Composition::Pair {
							return ShiftedValueIndex::new(value, [inner, outer]);
						}
					}
				}
				ShiftedValueIndex::single(value, inner)
			})
			.collect()
	};
	let constraints = |rng: &mut StdRng, count: usize, arity: usize| {
		(0..count)
			.map(|_| (0..arity).map(|_| random_operand(rng)).collect::<Vec<_>>())
			.collect::<Vec<_>>()
	};

	ConstraintSystem {
		constants: vec![Word::ZERO; n_const],
		n_inout,
		n_private,
		zero_constraints: constraints(rng, 3, ZERO_ARITY)
			.into_iter()
			.map(|operands| ZeroConstraint(operands.try_into().unwrap()))
			.collect(),
		and_constraints: constraints(rng, 5, BITAND_ARITY)
			.into_iter()
			.map(|operands| AndConstraint(operands.try_into().unwrap()))
			.collect(),
		imul_constraints: constraints(rng, 2, INTMUL_ARITY)
			.into_iter()
			.map(|operands| ImulConstraint(operands.try_into().unwrap()))
			.collect(),
		bmul_constraints: constraints(rng, 3, BINMUL_ARITY)
			.into_iter()
			.map(|operands| BmulConstraint(operands.try_into().unwrap()))
			.collect(),
	}
}

/// An honest claim over `cs`, as `[point.. | value]`: a random point, and the wiring multilinear
/// evaluated there.
fn honest_claim(cs: &ConstraintSystem, rng: &mut StdRng) -> Vec<B128> {
	let layout = MonsterEvalLayout::for_constraint_system(cs, INOUT);
	let point = (0..layout.point_len())
		.map(|_| B128::random(&mut *rng))
		.collect::<Vec<_>>();
	let value = evaluate_monster(cs, INOUT, &point).expect("the point was built to the layout");
	[point, vec![value]].concat()
}

/// Proves and verifies a batched discharge over `claim_elems`, reporting the verifier's verdict.
///
/// The prover is always given the same elements the verifier is, so a rejection is the argument
/// refusing an unsupported statement rather than the two sides reading different tapes.
fn round_trip(cs: &ConstraintSystem, claim_elems: &[Vec<B128>]) -> Result<(), BatchError> {
	let layout = MonsterEvalLayout::for_constraint_system(cs, INOUT);
	let parse = || {
		claim_elems
			.iter()
			.map(|elems| DelegatedClaim::parse(&layout, elems).expect("the layout's own length"))
			.collect::<Vec<_>>()
	};

	let key_collection = KeyCollection::build(cs, INOUT);
	let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
	for elems in claim_elems {
		prover_transcript.observe().write_scalar_slice(elems);
	}
	prove_batched_discharge(
		cs,
		INOUT,
		&key_collection,
		&parse(),
		&mut prover_transcript,
		ClaimsBound::after_absorbing(),
	);
	let proof = prover_transcript.finalize();

	let mut verifier_transcript = VerifierTranscript::new(StdChallenger::default(), proof);
	for elems in claim_elems {
		verifier_transcript.observe().write_scalar_slice(elems);
	}
	verify_batched_discharge(
		cs,
		INOUT,
		&parse(),
		&mut verifier_transcript,
		ClaimsBound::after_absorbing(),
	)?
	.check_native()
}

/// Where each operation's constraint-point section begins in a claim's flat point.
///
/// Corrupting inside one of these is what points a negative control at a chosen operation.
fn section_offsets(layout: &MonsterEvalLayout) -> [(usize, usize); 4] {
	let head = binius_verifier::protocols::shift::LOG_OPERATION_COUNT + LOG_MAX_ARITY;
	let lens = [
		layout.zero_r_x_prime_len,
		layout.bitand_r_x_prime_len,
		layout.intmul_r_x_prime_len,
		layout.binmul_r_x_prime_len,
	];
	let mut offsets = [(0usize, 0usize); 4];
	let mut at = head;
	for (slot, len) in lens.into_iter().enumerate() {
		offsets[slot] = (at, len);
		at += len;
	}
	offsets
}

#[test]
fn the_batch_settles_claims_over_every_operation() {
	let mut rng = StdRng::seed_from_u64(7);
	let cs = all_operations_system(&mut rng);
	cs.validate()
		.expect("the generator emits canonical constraints");
	let layout = MonsterEvalLayout::for_constraint_system(&cs, INOUT);

	// Non-vacuity, and the whole reason this file exists: every operation must reach the argument.
	// A fixture that quietly lost its multiplication constraints would leave this test passing
	// while covering exactly what the CRC-64 one already covers.
	let live = live_operations(&cs, &layout);
	assert_eq!(
		live.iter().map(|slot| slot.index).collect::<Vec<_>>(),
		vec![0, 1, 2, 3],
		"all four operations must be live, or this is the CRC-64 coverage again"
	);
	assert_eq!(
		live.iter().map(|slot| slot.arity).collect::<Vec<_>>(),
		vec![ZERO_ARITY, BITAND_ARITY, INTMUL_ARITY, BINMUL_ARITY]
	);
	// BinMul's operand axis spans the full width, so its selector head has nothing to zero-extend.
	assert_eq!(
		live[3].log_arity, LOG_MAX_ARITY,
		"BinMul must exercise the full-width operand point"
	);

	// The honest set is accepted.
	let claims = (0..3)
		.map(|_| honest_claim(&cs, &mut rng))
		.collect::<Vec<_>>();
	round_trip(&cs, &claims).expect("honest claims must be settled");

	// A corrupted VALUE is rejected. This is past the length gate: the claim still parses, and
	// nothing but the argument's own arithmetic can object to it.
	for index in 0..claims.len() {
		let mut corrupted = claims.clone();
		let last = corrupted[index].len() - 1;
		corrupted[index][last] += B128::ONE;
		round_trip(&cs, &corrupted)
			.expect_err("a claim whose value is not the multilinear's must be rejected");
	}

	// A corrupted POINT is rejected, one operation's constraint section at a time. IntMul and
	// BinMul are the two this file adds: a lowering that mishandled either would either fail the
	// honest case above or accept one of these.
	let offsets = section_offsets(&layout);
	for (slot, (at, len)) in offsets.into_iter().enumerate() {
		assert!(len > 0, "operation {slot} must own a non-empty constraint section");
		let mut corrupted = claims.clone();
		corrupted[0][at] += B128::ONE;
		round_trip(&cs, &corrupted).unwrap_err();
	}

	// And the operand-batch run itself, which is what re-weights every operation at once.
	let mut corrupted = claims.clone();
	corrupted[0][binius_verifier::protocols::shift::LOG_OPERATION_COUNT] += B128::ONE;
	round_trip(&cs, &corrupted)
		.expect_err("moving the operand-batch point must move the value it weights");
}
