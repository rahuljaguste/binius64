// Copyright 2026 The Binius Developers

//! The ZK wrapper's outer constraint system must not depend on the statement.
//!
//! `ZKVerifier::setup` builds the outer constraint system once, from the inner constraint system
//! alone, and it becomes a verifying-key-like parameter reused for every proof. The statement is
//! per-instance data: it belongs on wires the prover fills, not baked into the circuit.
//!
//! It was baked. `IronSpartanBuilderChannel` carried words concretely (`observe_words` handed them
//! straight back), so symbolically executing the inner verifier with `setup`'s placeholder
//! statement recorded a circuit specific to that placeholder. The prover's replay then filled the
//! outer witness from the real one, and the two disagreed: measured on a 2,912-AND SHA-256 circuit,
//! 1,276-1,294 of 524,288 outer multiplication constraints came out unsatisfied, and the outer
//! verification rejected — correctly, since the witness really did not satisfy the recorded
//! circuit.
//!
//! Two tests, because the invariant has two ends and each misses what the other catches.
//! [`the_outer_constraint_system_does_not_depend_on_the_statement`] drives the builder channel
//! directly, which is precise about *what* must not vary but re-implements the symbolic run, so a
//! regression in `setup` itself slips past it. [`one_setup_serves_every_statement`] closes that by
//! going through the real API in the pattern production uses — set up once, prove many — which is
//! exactly the pattern the defect broke and the one no existing test exercised.

use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment, ValueVec},
	word::Word,
};
use binius_field::{BinaryField128bGhash as B128, arch::OptimalPackedB128};
use binius_frontend::{Circuit, CircuitBuilder, Wire};
use binius_hash::StdHashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::zk_config::ZKProver;
use binius_spartan_frontend::{compiler::compile, constraint_system::MulConstraint};
use binius_spartan_verifier::wrapper::IronSpartanBuilderChannel;
use binius_transcript::ProverTranscript;
use binius_verifier::{IOPVerifier, config::StdChallenger, zk_config::ZKVerifier};
use rand::{SeedableRng, rngs::StdRng};

const LOG_INV_RATE: usize = 1;

/// A circuit with `n` public output words, each an AND of two witnesses.
///
/// Choosing `b = !0` makes the statement whatever `a` is set to, so a caller can drive the public
/// segment to any value it likes without changing the circuit.
fn circuit_with_inout(n: usize) -> (Circuit, Vec<[Wire; 3]>) {
	let builder = CircuitBuilder::new();
	let wires = (0..n)
		.map(|_| {
			let a = builder.add_witness();
			let b = builder.add_witness();
			let out = builder.add_inout();
			builder.assert_eq("and", builder.band(a, b), out);
			[a, b, out]
		})
		.collect();
	(builder.build(), wires)
}

/// A witness whose statement is `word` repeated across all public words.
///
/// `out` is an inout, so it is an input the caller supplies rather than a value the circuit
/// computes; with `b` all ones the constraint holds for whatever `word` the caller picks.
fn witness_for(circuit: &Circuit, wires: &[[Wire; 3]], word: Word) -> ValueVec {
	let mut filler = circuit.new_witness_filler();
	for &[a, b, out] in wires {
		filler[a] = word;
		filler[b] = Word::ALL_ONE;
		filler[out] = word;
	}
	circuit.populate_wire_witness(&mut filler).unwrap();
	filler.into_value_vec()
}

/// Everything about the compiled outer system that a statement could influence.
///
/// Sizes alone are not enough, and neither are wire indices: a baked statement can change nothing
/// but the *values* in the constant table, which is how it hid at one public word. So the constants
/// go in, and both halves of every coefficient — an earlier version of this folded in only
/// `coefficient as u64`, and a difference confined to the high half would have passed.
fn fingerprint(cs: &ConstraintSystem, statement: Word) -> (usize, usize, usize, usize, u64) {
	let log_public_words = cs.log_public_words(InoutSegment::Public);
	let verifier = IOPVerifier::new(cs.clone(), log_public_words);
	let inout = vec![statement; verifier.constraint_system().n_inout];

	let mut channel = IronSpartanBuilderChannel::<B128>::new();
	let observed = channel.observe_words(&inout);
	// The wiring claim is dropped: this fingerprints the recorded system, and the claim's check
	// lives outside the circuit, so it contributes nothing to what is fingerprinted.
	let _ = verifier
		.verify(&observed, &mut channel)
		.expect("a symbolic run records rather than checks, so it cannot fail");
	let (outer, _layout) = compile(channel.finish());

	let mut hash = 0u64;
	let mut mix = |value: u64| hash = hash.wrapping_mul(1_000_003).wrapping_add(value);
	for constant in outer.constants() {
		let bits = u128::from(*constant);
		mix(bits as u64);
		mix((bits >> 64) as u64);
	}
	for MulConstraint { a, b, c } in outer.mul_constraints() {
		for operand in [a, b, c] {
			for (coefficient, index) in operand.terms() {
				let bits = u128::from(*coefficient);
				mix(bits as u64);
				mix((bits >> 64) as u64);
				mix(u64::from(index.index));
			}
		}
	}
	(
		outer.mul_constraints().len(),
		outer.n_public() as usize,
		outer.n_private() as usize,
		outer.constants().len(),
		hash,
	)
}

#[test]
fn the_outer_constraint_system_does_not_depend_on_the_statement() {
	// One public word included deliberately. It reaches a constant like any other width — an
	// earlier version of this test claimed one word was too degenerate to show the defect, but
	// that was the fingerprint being blind to constant values, not the circuit being immune.
	for n in [1usize, 2, 4, 16, 64] {
		let cs = circuit_with_inout(n).0.constraint_system().clone();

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

/// One setup, many statements — the pattern production uses, and the one the defect broke.
///
/// The sibling test above drives the builder channel itself, so it cannot see a regression in
/// `ZKVerifier::setup`: handing the placeholder statement straight to `verify` there, without going
/// through `observe_words`, leaves it green while every real proof panics filling wires the
/// recorded layout lacks. This goes through the real API instead, and reuses one verifier and one
/// prover across several statements, which is the only way to catch a setup that is specific to
/// whichever statement it happened to see.
#[test]
fn one_setup_serves_every_statement() {
	for n in [1usize, 2, 3] {
		let (circuit, wires) = circuit_with_inout(n);
		let cs = circuit.constraint_system().clone();

		// Set up ONCE, as a deployment would.
		let zk_verifier = ZKVerifier::<StdHashSuite>::setup(cs, LOG_INV_RATE).unwrap();
		let zk_prover = ZKProver::<OptimalPackedB128, StdHashSuite>::setup(&zk_verifier).unwrap();

		for raw in [0u64, 1, 0xdead_beef_dead_beef, u64::MAX] {
			let witness = witness_for(&circuit, &wires, Word::from_u64(raw));

			let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
			zk_prover
				.prove(&witness, &mut StdRng::seed_from_u64(0), &mut prover_transcript)
				.unwrap_or_else(|e| panic!("n={n} statement {raw:#x}: proving failed: {e}"));

			let mut verifier_transcript = prover_transcript.into_verifier();
			zk_verifier
				.verify(witness.inout(), &mut verifier_transcript)
				.unwrap_or_else(|e| panic!("n={n} statement {raw:#x}: verification failed: {e}"));
			verifier_transcript.finalize().unwrap();
		}
	}
}
