// Copyright 2026 The Binius Developers

//! The ZK-wrapped recursion pipeline, end to end.
//!
//! ```text
//!   build inner cs -> ZK prove it (inner proof wrapped in Iron Spartan) -> transcript
//!         |                                                                   |
//!         |  whole stack run symbolically                                     |  run for real
//!         v                                                                   v
//!   recorded circuit  <-------------------------------------------------  its witness
//! ```
//!
//! The recording side is [`ZKWrappedBuilderChannel`] over a [`Binius64BuilderChannel`]; the
//! replay side is the *native* [`ZKWrappedVerifierChannel`] over a [`WitnessFillerChannel`], so
//! the values that fill the circuit come from a run that actually verified the proof, and the
//! public vector the outer verification consumed is the one the outer proof was made against.
//!
//! The outer public wiring evaluation runs in recorded gates by construction — the Spartan
//! verifier evaluates it inline over channel elements — and the inner wiring claim is discharged
//! in gates too (`check_claim_in_gates`). Both read every element of the outer public vector in
//! recorded arithmetic, which is what makes a public vector assembled into the wrong slots fail
//! populate rather than pass silently. These tests are therefore sensitive to the exact
//! misalignment failure the generators' silent-write behavior would otherwise hide.

use binius_core::{constraint_system::ValueVec, word::Word};
use binius_field::arch::OptimalPackedB128;
use binius_frontend::{Circuit, CircuitBuilder, CircuitStat, Wire, WitnessFiller};
use binius_hash::Blake3HashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::zk_config::ZKProver;
use binius_recursion::{
	Binius64BuilderChannel, Recorded, WitnessFillerChannel, ZKWrappedBuilderChannel,
	merkle_gadget::Blake3Merkle,
};
use binius_spartan_verifier::wrapper::ZKWrappedVerifierChannel;
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{config::StdChallenger, zk_config::ZKVerifier};
use rand::{SeedableRng, rngs::StdRng};

/// Rate 2, not 1: measured 1.37x fewer constraints in the recorded leaf (9,820,589 -> 7,155,330),
/// a 22% smaller leaf proof, and half the recording time, for 26% more client proving. Security is
/// unchanged — `calculate_n_test_queries` trades redundancy against query count to hold 96 bits.
/// See `rate_probe.rs`.
const LOG_INV_RATE: usize = 2;
const N_INOUT: usize = 4;

/// A circuit with `N_INOUT` public output words, each an AND of two witnesses.
///
/// The same fixture `zk_statement_independence` uses: with `b = !0` the statement is whatever `a`
/// is set to, so several distinct statements can be proved against one circuit — which is what
/// lets these tests pin that the recorded circuit is statement-generic.
fn inner_circuit() -> (Circuit, Vec<[Wire; 3]>) {
	let builder = CircuitBuilder::new();
	let wires = (0..N_INOUT)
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

/// One ZK setup, shared by every proof in a test.
struct ZkFixture {
	zk: ZKVerifier<Blake3HashSuite>,
	prover: ZKProver<OptimalPackedB128, Blake3HashSuite>,
	circuit: Circuit,
	wires: Vec<[Wire; 3]>,
}

fn zk_fixture() -> ZkFixture {
	let (circuit, wires) = inner_circuit();
	let zk =
		ZKVerifier::<Blake3HashSuite>::setup(circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	let prover = ZKProver::<OptimalPackedB128, Blake3HashSuite>::setup(&zk).unwrap();
	ZkFixture {
		zk,
		prover,
		circuit,
		wires,
	}
}

/// Proves one statement and checks it verifies natively.
///
/// A proof that fails natively would make every recursion failure below ambiguous.
fn prove_statement(fx: &ZkFixture, word: Word, seed: u64) -> (ValueVec, Vec<u8>) {
	let witness = witness_for(&fx.circuit, &fx.wires, word);

	let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
	fx.prover
		.prove(&witness, StdRng::seed_from_u64(seed), &mut prover_transcript)
		.unwrap();
	let proof = prover_transcript.finalize();

	let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof.clone());
	fx.zk.verify(witness.inout(), &mut transcript).unwrap();
	transcript.finalize().unwrap();

	(witness, proof)
}

/// Records the whole ZK-wrapped verification as a circuit.
fn record(fx: &ZkFixture, statement: &[Word]) -> Recorded {
	let builder_channel = Binius64BuilderChannel::new();
	let basefold = fx.zk.basefold_compiler().create_channel(builder_channel);
	let mut wrapped = ZKWrappedBuilderChannel::new(
		basefold,
		fx.zk.outer_iop_verifier(),
		fx.zk.outer_layout_arc(),
	)
	.expect("the channel specs straddle exactly as the ZK verifier laid them out");
	let inout = wrapped.observe_words(statement);
	let claim = fx
		.zk
		.inner_iop_verifier()
		.verify(&inout, &mut wrapped)
		.expect("the symbolic run records rather than checks, so it cannot fail");
	// The inner wiring claim, discharged in recorded gates — the constrained baseline this
	// end-to-end pins.
	wrapped.check_claim_in_gates(claim);
	wrapped
		.finish()
		.expect("recording the outer verification cannot fail either")
		.build()
}

/// Replays the whole ZK-wrapped verification for real, filling every recorded wire.
///
/// This is the native verify — [`ZKWrappedVerifierChannel`] over a [`WitnessFillerChannel`] —
/// so the replay both checks the proof and writes the witness. The two `finish()` calls at the
/// end are the alignment checks: the wrapper's returns the filler channel, and the filler's
/// asserts every recorded wire was consumed.
fn replay(
	fx: &ZkFixture,
	statement: &[Word],
	proof: &[u8],
	recorded: &Recorded,
	filler: &mut WitnessFiller<'_>,
) {
	let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof.to_vec());
	let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
		&mut transcript,
		filler,
		recorded.inputs.clone(),
	);
	let basefold = fx.zk.basefold_compiler().create_channel(filler_channel);
	let mut wrapped = ZKWrappedVerifierChannel::new(
		basefold,
		fx.zk.outer_iop_verifier(),
		fx.zk.outer_layout_arc(),
	)
	.unwrap();
	let inout = wrapped.observe_words(statement);
	let claim = fx
		.zk
		.inner_iop_verifier()
		.verify(&inout, &mut wrapped)
		.unwrap();
	// The native discharge, exactly as `ZKVerifier::verify` performs it: the claim and its
	// inputs are public wires, so the equality is between values this replay already holds.
	let public_value = |elem| {
		wrapped
			.public_value(elem)
			.expect("a public claim and its inputs are public wires")
	};
	binius_verifier::protocols::shift::WiringEvalClaim {
		inputs: claim.inputs.iter().map(public_value).collect(),
		claimed: public_value(&claim.claimed),
		eval_fn: claim.eval_fn,
	}
	.check_native()
	.unwrap();
	wrapped.finish().unwrap().finish();
	transcript.finalize().unwrap();
}

/// How many recorded input wires carry each kind.
fn census(recorded: &Recorded, kind: &str) -> usize {
	recorded
		.inputs
		.iter()
		.filter(|input| input.kind == kind)
		.count()
}

#[test]
fn zk_wrapped_circuit_is_satisfied_by_a_real_proof() {
	let fx = zk_fixture();
	let (witness, proof) = prove_statement(&fx, Word::from_u64(0x0123_4567_89ab_cdef), 7);
	let recorded = record(&fx, witness.inout());

	let stat = CircuitStat::collect(&recorded.circuit);
	println!(
		"recorded ZK leaf: {} gates, {} AND, {} BMUL, {} ZERO, {} recorded inputs",
		stat.n_gates,
		stat.n_and_constraints,
		stat.n_bmul_constraints,
		stat.n_zero_constraints,
		recorded.inputs.len(),
	);

	// Vacuity guards: the fixture must actually contain the things under test.
	assert!(stat.n_bmul_constraints > 0, "field arithmetic must be recorded");
	assert_eq!(
		census(&recorded, "observe_words"),
		witness.inout().len(),
		"the statement must enter on one inout wire per word"
	);
	assert!(census(&recorded, "recv_one") > 0, "received elements must be recorded");
	assert!(census(&recorded, "merkle_layer") > 0, "the combined opening must be recorded");
	// The wrapped path must never allocate a free public hint: nothing on it constrains one, and
	// the native replay would not fill it. Zero is load-bearing — see the channel's module docs.
	assert_eq!(
		census(&recorded, "spartan_hint"),
		0,
		"a spartan_hint wire on the wrapped path is a free public value"
	);
	// Under the Constrain policy nothing is delegated, so no claim wires may appear either.
	assert_eq!(census(&recorded, "public_value"), 0);
	assert_eq!(census(&recorded, "public_value_input"), 0);

	let mut filler = recorded.circuit.new_witness_filler();
	replay(&fx, witness.inout(), &proof, &recorded, &mut filler);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the recorded ZK-wrapped circuit is satisfied by the replayed witness");
}

/// The recorded circuit is a circuit for the *statement shape*, not for one statement.
///
/// This is the defect class the ZK wrapper historically had (a circuit recorded against a
/// placeholder statement verified only that placeholder). Recording once and satisfying the
/// recording with a different statement's proof is the positive form of that regression test.
#[test]
fn one_recording_serves_a_different_statement() {
	let fx = zk_fixture();
	let (witness_a, _) = prove_statement(&fx, Word::from_u64(0x1111_2222_3333_4444), 11);
	let recorded = record(&fx, witness_a.inout());

	let (witness_b, proof_b) = prove_statement(&fx, Word::from_u64(0xdead_beef_0bad_f00d), 13);
	assert_ne!(witness_a.inout(), witness_b.inout(), "the two statements must differ");

	let mut filler = recorded.circuit.new_witness_filler();
	replay(&fx, witness_b.inout(), &proof_b, &recorded, &mut filler);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("a recording made against one statement must be satisfiable by another's proof");
}

/// Corrupts one recorded wire after an honest replay and expects the circuit to refuse.
///
/// The corruption happens *past the native checks*: the replay verified the real proof in full,
/// and only the circuit's witness is tampered afterward. The native path accepts; the recorded
/// circuit must not.
#[test]
fn tampered_witnesses_leave_the_circuit_unsatisfied() {
	let fx = zk_fixture();
	let (witness, proof) = prove_statement(&fx, Word::from_u64(0x0f0f_0f0f_0f0f_0f0f), 17);
	let recorded = record(&fx, witness.inout());

	for kind in ["recv_one", "merkle_layer", "observe_words"] {
		let mut filler = recorded.circuit.new_witness_filler();
		replay(&fx, witness.inout(), &proof, &recorded, &mut filler);

		let input = recorded
			.inputs
			.iter()
			.find(|input| input.kind == kind)
			.unwrap_or_else(|| panic!("the recording must hold at least one {kind} wire"));
		filler[input.wire] = Word(filler[input.wire].0 ^ 1);

		recorded
			.circuit
			.populate_wire_witness(&mut filler)
			.expect_err(&format!("a tampered {kind} wire must leave the circuit unsatisfied"));
	}
}
