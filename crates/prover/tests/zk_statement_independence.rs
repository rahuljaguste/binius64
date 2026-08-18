// Copyright 2026 The Binius Developers

//! One ZK setup must serve every statement.
//!
//! `ZKVerifier::setup` builds the outer constraint system once, from the inner constraint system
//! alone, and it becomes a verifying-key-like parameter reused for every proof of that circuit. The
//! statement is per-instance data: it belongs on wires the prover fills, not baked into the circuit.
//!
//! It was baked. `IronSpartanBuilderChannel` carried words concretely — `observe_words` handed them
//! straight back — so symbolically executing the inner verifier with `setup`'s placeholder
//! statement recorded a circuit specific to that placeholder. The prover's replay then filled the
//! outer witness from the real statement, and the two disagreed. Measured on a 2,912-AND SHA-256
//! circuit: 1,276-1,294 of 524,288 outer multiplication constraints unsatisfied, and the outer
//! verification rejected — correctly, since the witness really did not satisfy the recorded circuit.
//!
//! Whether the baked difference reached a live constraint depended on the circuit, so small ones
//! passed and larger ones did not, with no clean threshold. `cargo run -p binius-examples --example
//! sha256 -- prove --message-len 512 --random-message --zk` failed while `--message-len 384` passed.
//!
//! This test sets up once and proves several statements, which is what deployment does and what the
//! defect broke. The existing ZK tests could not see it: the only two that prove *and* verify use a
//! single SHA-256 compression, and one statement cannot reveal statement-dependence.

use binius_core::{constraint_system::ValueVec, word::Word};
use binius_field::arch::OptimalPackedB128;
use binius_frontend::{Circuit, CircuitBuilder, Wire};
use binius_hash::StdHashSuite;
use binius_prover::zk_config::ZKProver;
use binius_transcript::ProverTranscript;
use binius_verifier::{config::StdChallenger, zk_config::ZKVerifier};
use rand::{SeedableRng, rngs::StdRng};

const LOG_INV_RATE: usize = 1;

/// A circuit with `n` public output words, each an AND of two witnesses.
///
/// `b` is all ones, so the statement is whatever `a` is set to and a caller can drive the public
/// segment to any value without changing the circuit.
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
/// computes; with `b` all ones the constraint holds for whatever `word` is chosen.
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
