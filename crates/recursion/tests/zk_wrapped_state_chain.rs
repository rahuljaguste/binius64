// Copyright 2026 The Binius Developers

//! Binding aggregated ZK leaves into an ordered chain of state transitions.
//!
//! Aggregating k leaves proves each verifies. It does not say they belong together: two leaves may
//! describe incompatible histories and the aggregate is still satisfied. [`bind_state_chain`]
//! supplies the missing part — each leaf's statement carries the root it starts from and the root
//! it ends at, and consecutive leaves must meet.
//!
//! The negative control here is the reason to trust the positive one. Both leaves verify honestly
//! in either order; recording them in the wrong order leaves every proof valid and only the chain
//! objecting. That is a forgery the native path accepts, so it reaches past the first gate rather
//! than dying at it.
//!
//! [`bind_state_chain`]: binius_recursion::AggregationRecorder::bind_state_chain

use binius_core::{constraint_system::ValueVec, word::Word};
use binius_frontend::{Circuit, CircuitBuilder, CircuitStat, Wire, WitnessFiller};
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
/// A 256-bit state root, the shape Blake3 produces.
const ROOT_WORDS: usize = 4;
/// The statement layout this file uses: `[prior_root | new_root]`, nothing else.
const N_INOUT: usize = 2 * ROOT_WORDS;

/// A circuit whose statement is two state roots.
///
/// It computes nothing about them: structural binding does not care what a leaf did, only that its
/// endpoints line up with its neighbours'. Each statement word is the AND of a witness with all
/// ones, so a prover may put any roots it likes in the statement — which is exactly the freedom
/// the chain assertion has to take away.
fn inner_circuit() -> (Circuit, Vec<[Wire; 3]>) {
	let builder = CircuitBuilder::new();
	let wires = (0..N_INOUT)
		.map(|_| {
			let a = builder.add_witness();
			let b = builder.add_witness();
			let out = builder.add_inout();
			builder.assert_eq("carry", builder.band(a, b), out);
			[a, b, out]
		})
		.collect();
	(builder.build(), wires)
}

/// A distinct 256-bit root, deterministic in `tag` so chains are readable in a failure.
fn root(tag: u64) -> [Word; ROOT_WORDS] {
	std::array::from_fn(|i| Word::from_u64(tag.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (i as u64)))
}

fn witness_for(
	circuit: &Circuit,
	wires: &[[Wire; 3]],
	prior: [Word; ROOT_WORDS],
	new: [Word; ROOT_WORDS],
) -> ValueVec {
	let statement: Vec<Word> = prior.into_iter().chain(new).collect();
	let mut filler = circuit.new_witness_filler();
	for (&[a, b, out], word) in wires.iter().zip(statement) {
		filler[a] = word;
		filler[b] = Word::ALL_ONE;
		filler[out] = word;
	}
	circuit.populate_wire_witness(&mut filler).unwrap();
	filler.into_value_vec()
}

struct ZkFixture {
	zk: ZKVerifier<Blake3HashSuite>,
	prover: ZKProver<binius_field::arch::OptimalPackedB128, Blake3HashSuite>,
	circuit: Circuit,
	wires: Vec<[Wire; 3]>,
}

fn zk_fixture() -> ZkFixture {
	let (circuit, wires) = inner_circuit();
	let zk =
		ZKVerifier::<Blake3HashSuite>::setup(circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	let prover = ZKProver::setup(&zk).unwrap();
	ZkFixture {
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

/// One honestly proved leaf carrying `prior -> new`.
fn prove_leaf(
	fx: &ZkFixture,
	prior: [Word; ROOT_WORDS],
	new: [Word; ROOT_WORDS],
	seed: u64,
) -> Leaf {
	let witness = witness_for(&fx.circuit, &fx.wires, prior, new);
	let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
	fx.prover
		.prove(&witness, StdRng::seed_from_u64(seed), &mut prover_transcript)
		.unwrap();
	let proof = prover_transcript.finalize();

	// Every leaf verifies natively, in isolation, whatever order it is later recorded in. That is
	// what makes the negative control below a forgery past the first gate rather than a broken
	// proof.
	let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof.clone());
	fx.zk.verify(witness.inout(), &mut transcript).unwrap();
	transcript.finalize().unwrap();
	Leaf { witness, proof }
}

fn record_leaf(
	zk: &ZKVerifier<Blake3HashSuite>,
	recorder: &AggregationRecorder,
	statement: &[Word],
) {
	let channel = recorder.channel();
	let basefold = zk.basefold_compiler().create_channel(channel);
	let mut wrapped =
		ZKWrappedBuilderChannel::new(basefold, zk.outer_iop_verifier(), zk.outer_layout_arc())
			.expect("the channel specs straddle as the ZK verifier laid them out");
	let inout = wrapped.observe_words(statement);
	let claim = zk
		.inner_iop_verifier()
		.verify(&inout, &mut wrapped)
		.expect("the symbolic run records rather than checks");
	// The inner wiring claim, discharged in recorded gates: the chain binding under test sits on
	// sound leaves.
	wrapped.check_claim_in_gates(claim);
	drop(inout);
	let _ = wrapped.finish().expect("recording cannot fail");
}

fn replay_leaves(
	fx: &ZkFixture,
	leaves: &[&Leaf],
	recorded: &Recorded,
	filler: &mut WitnessFiller<'_>,
) {
	let mut remaining = recorded.inputs.clone();
	for leaf in leaves {
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), leaf.proof.clone());
		let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
			&mut transcript,
			filler,
			remaining,
		);
		let basefold = fx.zk.basefold_compiler().create_channel(filler_channel);
		let mut wrapped = ZKWrappedVerifierChannel::new(
			basefold,
			fx.zk.outer_iop_verifier(),
			fx.zk.outer_layout_arc(),
		)
		.unwrap();
		let inout = wrapped.observe_words(leaf.witness.inout());
		let claim = fx
			.zk
			.inner_iop_verifier()
			.verify(&inout, &mut wrapped)
			.unwrap();
		// The native discharge, exactly as `ZKVerifier::verify` performs it: the claim and its
		// inputs are public wires, so the equality is between values the replay already holds.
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
		remaining = filler_channel.into_remaining();
		transcript.finalize().unwrap();
	}
	assert!(
		remaining.is_empty(),
		"the replays must consume exactly the wires the recordings laid down"
	);
}

fn census(recorded: &Recorded, kind: &str) -> usize {
	recorded
		.inputs
		.iter()
		.filter(|input| input.kind == kind)
		.count()
}

/// Records `leaves` in the order given, binds the chain, and returns the circuit and link count.
fn record_chain(fx: &ZkFixture, leaves: &[&Leaf]) -> (Recorded, usize) {
	let recorder = AggregationRecorder::new();
	for leaf in leaves {
		record_leaf(&fx.zk, &recorder, leaf.witness.inout());
	}
	let links = recorder.bind_state_chain(N_INOUT, ROOT_WORDS);
	(recorder.build(), links)
}

/// Two leaves whose roots meet: the aggregate is satisfied, and it now says the batch advanced
/// the state from the first leaf's prior root to the second's new root.
#[test]
fn a_bound_chain_of_two_leaves_is_satisfied() {
	let fx = zk_fixture();
	let (a, b, c) = (root(1), root(2), root(3));
	let leaves = [
		prove_leaf(&fx, a, b, 31), // a -> b
		prove_leaf(&fx, b, c, 32), // b -> c
	];

	// Vacuity: the chain must have something to say. Equal roots would chain trivially, and a
	// single leaf has no link at all — either would let a deleted assertion pass unnoticed.
	assert_ne!(a, b, "distinct roots, or the chain assertion is vacuous");
	assert_ne!(b, c, "distinct roots, or the chain assertion is vacuous");
	assert_eq!(
		&leaves[0].witness.inout()[ROOT_WORDS..],
		&leaves[1].witness.inout()[..ROOT_WORDS],
		"the fixture itself must chain, or the positive case proves nothing"
	);

	let (recorded, links) = record_chain(&fx, &[&leaves[0], &leaves[1]]);
	assert_eq!(links, 1, "two leaves make exactly one link");
	assert_eq!(
		census(&recorded, "observe_words"),
		2 * N_INOUT,
		"both statements must reach the circuit on inout wires"
	);

	let stat = CircuitStat::collect(&recorded.circuit);
	println!(
		"chained 2 ZK leaves: {} gates, {} AND, {} BMUL, {} ZERO (sum {})",
		stat.n_gates,
		stat.n_and_constraints,
		stat.n_bmul_constraints,
		stat.n_zero_constraints,
		stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints,
	);

	let mut filler = recorded.circuit.new_witness_filler();
	replay_leaves(&fx, &[&leaves[0], &leaves[1]], &recorded, &mut filler);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("a chain whose roots meet must be satisfiable");
}

/// The same two leaves, recorded in the wrong order.
///
/// Nothing about either proof changes and both still verify natively; only their endpoints no
/// longer meet. So this is exactly the case the chain assertion exists for, and the only thing
/// that can reject it.
#[test]
fn a_chain_whose_roots_do_not_meet_is_unsatisfiable() {
	let fx = zk_fixture();
	let (a, b, c) = (root(1), root(2), root(3));
	let leaves = [
		prove_leaf(&fx, a, b, 31), // a -> b
		prove_leaf(&fx, b, c, 32), // b -> c
	];

	// Reversed: the first recorded leaf ends at `c`, the second starts at `a`.
	assert_ne!(c, a, "the reversal must actually break the chain");

	let (recorded, links) = record_chain(&fx, &[&leaves[1], &leaves[0]]);
	assert_eq!(links, 1);

	let mut filler = recorded.circuit.new_witness_filler();
	// The replay itself succeeds — every wire is filled from an honest verification. The circuit
	// is where the mismatch surfaces.
	replay_leaves(&fx, &[&leaves[1], &leaves[0]], &recorded, &mut filler);
	let result = recorded.circuit.populate_wire_witness(&mut filler);
	assert!(result.is_err(), "leaves whose roots do not meet must not satisfy a bound chain");
}
