// Copyright 2026 The Binius Developers

//! The ZK wrapper's outer constraint system must not depend on the statement.
//!
//! `ZKVerifier::setup` builds the outer constraint system once, from the inner constraint system
//! alone, and it becomes a verifying-key-like parameter reused for every proof. The statement is
//! per-instance data: it belongs on wires the prover fills, not baked into the circuit.
//!
//! It was baked. `IronSpartanBuilderChannel` carried words concretely
//! (`observe_words` handed them straight back), so symbolically executing the inner verifier with
//! `setup`'s dummy all-zero statement recorded a circuit specific to that statement. The prover's
//! replay then filled the outer witness from the real one, and the two disagreed: measured on a
//! 2,912-AND SHA-256 circuit, 1,276-1,294 of 524,288 outer multiplication constraints came out
//! unsatisfied, and the outer verification rejected — correctly, since the witness really did not
//! satisfy the recorded circuit.
//!
//! Whether that mattered depended on whether the baked difference reached a live constraint, so
//! small circuits passed and larger ones did not, with no clean threshold. That is why this checks
//! the invariant rather than sampling prove-and-verify at a few sizes: the property is
//! "independent of the statement", and a test that proves one statement cannot see it.

use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment},
	word::Word,
};
use binius_field::BinaryField128bGhash as B128;
use binius_frontend::CircuitBuilder;
use binius_ip::channel::WordIPVerifierChannel;
use binius_spartan_frontend::{compiler::compile, constraint_system::MulConstraint};
use binius_spartan_verifier::wrapper::IronSpartanBuilderChannel;
use binius_verifier::IOPVerifier;

/// A circuit with `n` public output words, each an AND of two witnesses.
///
/// Two is the smallest that shows the defect: one public word leaves the packed public segment
/// degenerate enough that the statement cannot reach a constant, and the recorded circuit comes out
/// the same either way. It is also why the SHA-256 tests missed this — not because they were small,
/// but because nothing checked the invariant directly.
fn circuit_with_inout(n: usize) -> ConstraintSystem {
	let builder = CircuitBuilder::new();
	for _ in 0..n {
		let a = builder.add_witness();
		let b = builder.add_witness();
		let out = builder.add_inout();
		builder.assert_eq("and", builder.band(a, b), out);
	}
	builder.build().constraint_system().clone()
}

/// Everything about the compiled outer system that a statement could influence.
///
/// Sizes alone are not enough: a baked statement changes the constants and the operand contents
/// while leaving every count identical, which is exactly how this survived. So the wiring itself is
/// folded in, coefficients included.
fn fingerprint(cs: &ConstraintSystem, statement: Word) -> (usize, usize, usize, usize, u64) {
	let log_public_words = cs.log_public_words(InoutSegment::Public);
	let verifier = IOPVerifier::new(cs.clone(), log_public_words);
	let inout = vec![statement; verifier.constraint_system().n_inout];

	let mut channel = IronSpartanBuilderChannel::<B128>::new();
	let observed = channel.observe_words(&inout);
	verifier
		.verify(&observed, &mut channel)
		.expect("a symbolic run records rather than checks, so it cannot fail");
	let (outer, layout) = compile(channel.finish());

	let mut wiring = 0u64;
	for MulConstraint { a, b, c } in outer.mul_constraints() {
		for operand in [a, b, c] {
			for (coefficient, index) in operand.terms() {
				wiring = wiring
					.wrapping_mul(1_000_003)
					.wrapping_add(u128::from(*coefficient) as u64)
					.wrapping_add(u64::from(index.index));
			}
		}
	}
	(
		outer.mul_constraints().len(),
		outer.n_public() as usize,
		outer.n_private() as usize,
		layout.n_constants(),
		wiring,
	)
}

#[test]
fn the_outer_constraint_system_does_not_depend_on_the_statement() {
	// Several widths, because the defect reaches a live constraint or not depending on the
	// circuit: pinning one width would let it come back at another.
	for n in [2usize, 4, 16, 64] {
		let cs = circuit_with_inout(n);

		let zero = fingerprint(&cs, Word::ZERO);
		let other = fingerprint(&cs, Word::from_u64(0xdead_beef_dead_beef));
		let one = fingerprint(&cs, Word::from_u64(1));

		assert_eq!(
			zero, other,
			"n_inout={n}: the outer constraint system is a per-circuit parameter, so every \
			 statement must record the same circuit. Differing here means the statement was baked \
			 in, and the prover's replay of a real statement will not satisfy the recorded circuit."
		);
		assert_eq!(zero, one, "n_inout={n}: and that must hold for every statement, not one pair");
	}
}
