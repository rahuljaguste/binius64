// Copyright 2026 The Binius Developers

//! Aggregating ZK leaves from DIFFERENT inner circuits into one proof.
//!
//! Every other aggregation test batches proofs of the same circuit, which leaves the engine's most
//! consequential question unanswered: can it batch proofs of different *programs*? An aggregator
//! that can only combine identical circuits is a materially different product — a chain built on it
//! would need one circuit for every transaction type, or a separate aggregation tree per type.
//!
//! Structurally there is reason to expect it works: `ZKWrappedBuilderChannel` takes its
//! `outer_layout` per channel rather than per recorder, so each leaf can carry its own ZK
//! verifier's layout while emitting into the shared circuit. This test is whether that holds in
//! practice.
//!
//! The vacuity risk here is the whole point: two circuits that happen to compile to the same shape
//! would make this test pass while proving nothing. So the fixtures are asserted to differ — in
//! statement length, in constraint count, and in the outer layout the ZK wrapper derives — before
//! anything is recorded.

use binius_core::{constraint_system::ValueVec, word::Word};
use binius_field::arch::OptimalPackedB128;
use binius_frontend::{Circuit, CircuitBuilder, CircuitStat, Wire};
use binius_hash::Blake3HashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::zk_config::ZKProver;
use binius_recursion::{
	AggregationRecorder, Recorded, WitnessFillerChannel, ZKWrappedBuilderChannel,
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

/// Circuit A: `n` public words, each the AND of two witnesses.
fn circuit_and(n: usize) -> (Circuit, Vec<[Wire; 3]>) {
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

/// Circuit B: a different program — more public words, and each is a *chain* of ANDs rather than
/// one, so the constraint system differs in count and shape, not just in size.
fn circuit_and_chain(n: usize, depth: usize) -> (Circuit, Vec<[Wire; 3]>) {
	let builder = CircuitBuilder::new();
	let wires = (0..n)
		.map(|_| {
			let a = builder.add_witness();
			let b = builder.add_witness();
			let mut acc = builder.band(a, b);
			for _ in 1..depth {
				acc = builder.band(acc, b);
			}
			let out = builder.add_inout();
			builder.assert_eq("and_chain", acc, out);
			[a, b, out]
		})
		.collect();
	(builder.build(), wires)
}

struct Fixture {
	zk: ZKVerifier<Blake3HashSuite>,
	prover: ZKProver<OptimalPackedB128, Blake3HashSuite>,
	circuit: Circuit,
	wires: Vec<[Wire; 3]>,
}

fn fixture(circuit: Circuit, wires: Vec<[Wire; 3]>) -> Fixture {
	let zk =
		ZKVerifier::<Blake3HashSuite>::setup(circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	let prover = ZKProver::setup(&zk).unwrap();
	Fixture {
		zk,
		prover,
		circuit,
		wires,
	}
}

struct Leaf {
	witness: ValueVec,
	proof: Vec<u8>,
}

fn prove_leaf(fx: &Fixture, word: Word, seed: u64) -> Leaf {
	let witness = {
		let mut filler = fx.circuit.new_witness_filler();
		for &[a, b, out] in &fx.wires {
			filler[a] = word;
			filler[b] = Word::ALL_ONE;
			filler[out] = word;
		}
		fx.circuit.populate_wire_witness(&mut filler).unwrap();
		filler.into_value_vec()
	};
	let mut transcript = ProverTranscript::new(StdChallenger::default());
	fx.prover
		.prove(&witness, StdRng::seed_from_u64(seed), &mut transcript)
		.unwrap();
	let proof = transcript.finalize();
	let mut check = VerifierTranscript::new(StdChallenger::default(), proof.clone());
	fx.zk.verify(witness.inout(), &mut check).unwrap();
	check.finalize().unwrap();
	Leaf { witness, proof }
}

fn record_leaf(fx: &Fixture, recorder: &AggregationRecorder, statement: &[Word]) {
	let channel = recorder.channel();
	let basefold = fx.zk.basefold_compiler().create_channel(channel);
	let mut wrapped = ZKWrappedBuilderChannel::new(
		basefold,
		fx.zk.outer_iop_verifier(),
		fx.zk.outer_layout_arc(),
	)
	.expect("the channel specs must straddle as this leaf's ZK verifier laid them out");
	let inout = wrapped.observe_words(statement);
	let claim = fx
		.zk
		.inner_iop_verifier()
		.verify(&inout, &mut wrapped)
		.expect("the symbolic run records rather than checks");
	wrapped.check_claim_in_gates(claim);
	drop(inout);
	let _ = wrapped.finish().expect("recording cannot fail");
}

/// Replays one leaf against its OWN fixture, chaining the input cursor across leaves.
///
/// A macro rather than a function because the recorded-input type is not publicly nameable, so the
/// cursor's type has to stay inferred.
macro_rules! replay_leaf {
	($fx:expr, $leaf:expr, $filler:expr, $remaining:expr) => {{
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), $leaf.proof.clone());
		let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
			&mut transcript,
			$filler,
			$remaining,
		);
		let basefold = $fx.zk.basefold_compiler().create_channel(filler_channel);
		let mut wrapped = ZKWrappedVerifierChannel::new(
			basefold,
			$fx.zk.outer_iop_verifier(),
			$fx.zk.outer_layout_arc(),
		)
		.unwrap();
		let inout = wrapped.observe_words($leaf.witness.inout());
		let claim = $fx
			.zk
			.inner_iop_verifier()
			.verify(&inout, &mut wrapped)
			.unwrap();
		// The native discharge, as `ZKVerifier::verify` performs it.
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
		let filler_channel = wrapped.finish().unwrap();
		let rest = filler_channel.into_remaining();
		transcript.finalize().unwrap();
		rest
	}};
}

fn census(recorded: &Recorded, kind: &str) -> usize {
	recorded.inputs.iter().filter(|i| i.kind == kind).count()
}

/// Two leaves from genuinely different circuits, aggregated into one satisfied proof.
#[test]
fn leaves_from_different_circuits_aggregate() {
	let fx_a = fixture_a();
	let fx_b = fixture_b();

	// Vacuity: the two programs must actually differ, or this test proves nothing. Statement
	// length, constraint count, and the outer layout the wrapper derives are all checked — the
	// last is what the aggregation actually depends on.
	let cs_a = fx_a.circuit.constraint_system();
	let cs_b = fx_b.circuit.constraint_system();
	assert_ne!(cs_a.n_inout, cs_b.n_inout, "the statements must differ");
	assert_ne!(
		cs_a.and_constraints.len(),
		cs_b.and_constraints.len(),
		"the constraint systems must differ in shape, not just in labels"
	);
	let layout_a = fx_a.zk.outer_layout();
	let layout_b = fx_b.zk.outer_layout();
	assert_ne!(
		(layout_a.n_inout(), layout_a.n_precommit(), layout_a.public_size()),
		(layout_b.n_inout(), layout_b.n_precommit(), layout_b.public_size()),
		"the OUTER layouts must differ, or the leaves are heterogeneous in name only"
	);
	println!(
		"circuit A: {} inout, {} AND -> outer inout {}, public {}",
		cs_a.n_inout,
		cs_a.and_constraints.len(),
		layout_a.n_inout(),
		layout_a.public_size(),
	);
	println!(
		"circuit B: {} inout, {} AND -> outer inout {}, public {}",
		cs_b.n_inout,
		cs_b.and_constraints.len(),
		layout_b.n_inout(),
		layout_b.public_size(),
	);

	let leaf_a = prove_leaf(&fx_a, Word::from_u64(0x1111_2222_3333_4444), 41);
	let leaf_b = prove_leaf(&fx_b, Word::from_u64(0xaaaa_bbbb_cccc_dddd), 42);

	// One recorder, two different programs.
	let recorder = AggregationRecorder::new();
	record_leaf(&fx_a, &recorder, leaf_a.witness.inout());
	record_leaf(&fx_b, &recorder, leaf_b.witness.inout());
	let recorded = recorder.build();

	let stat = CircuitStat::collect(&recorded.circuit);
	println!(
		"heterogeneous aggregate: {} gates, {} AND, {} BMUL, {} ZERO (sum {}), {} inputs",
		stat.n_gates,
		stat.n_and_constraints,
		stat.n_bmul_constraints,
		stat.n_zero_constraints,
		stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints,
		recorded.inputs.len(),
	);

	// Both statements reach the circuit, and — unlike the homogeneous case, where identical leaves
	// lay down identical halves — the halves here must differ.
	assert_eq!(
		census(&recorded, "observe_words"),
		cs_a.n_inout + cs_b.n_inout,
		"each leaf's own statement length must reach the circuit"
	);
	assert_eq!(census(&recorded, "spartan_hint"), 0);

	let mut filler = recorded.circuit.new_witness_filler();
	let mut remaining = recorded.inputs.clone();
	remaining = replay_leaf!(&fx_a, &leaf_a, &mut filler, remaining);
	remaining = replay_leaf!(&fx_b, &leaf_b, &mut filler, remaining);
	assert!(
		remaining.is_empty(),
		"the replays must consume exactly the wires the recordings laid down"
	);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("an aggregate of two different circuits' leaves must be satisfiable");
	println!("HETEROGENEOUS AGGREGATE SATISFIED");
}

fn fixture_a() -> Fixture {
	let (circuit, wires) = circuit_and(4);
	fixture(circuit, wires)
}

fn fixture_b() -> Fixture {
	let (circuit, wires) = circuit_and_chain(6, 3);
	fixture(circuit, wires)
}
