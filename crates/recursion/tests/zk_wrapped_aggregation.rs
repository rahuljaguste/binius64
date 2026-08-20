// Copyright 2026 The Binius Developers

//! Aggregating several ZK-wrapped verifications into one recorded circuit.
//!
//! Each leaf is a full ZK-wrapped verification — its own inner statement, its own outer public
//! vector, its own Fiat-Shamir state — recorded through its own [`ZKWrappedBuilderChannel`] over
//! a channel from one shared [`AggregationRecorder`]. The replays run leaf by leaf over the same
//! recorded input list, each starting where the last stopped, exactly as the plain path chains
//! them.
//!
//! Two policies are exercised for the *outer-level* `compute_public_value` (the public wiring
//! evaluation, the one that reaches the [`Binius64BuilderChannel`] underneath):
//!
//! - `Constrain`: the wiring evaluation is recorded in gates over each leaf's assembled public
//!   vector, so the aggregate is sound on its own. This is the baseline that isolates "does
//!   aggregation work" from "does delegation work".
//! - `Delegate`: each leaf publishes its wiring evaluation as a claim — the point on pinned inout
//!   copies, the value on inout wires — and the aggregate is sound only once every claim is
//!   discharged. The discharge check itself (`eval(point) == value`) runs natively in the test;
//!   see the test's own comments for what the production discharge machinery can and cannot do
//!   with these claims.
//!
//! The inner-level `compute_public_value` (the inner monster) is evaluated in gates under both:
//! the wrapped channel does not plumb a policy for it, deliberately, and the outer policy does
//! not require one — the two paths are independent.

use binius_core::{constraint_system::ValueVec, word::Word};
use binius_field::{BinaryField128bGhash as B128, Field, util::FieldFn};
use binius_frontend::{Circuit, CircuitBuilder, CircuitStat, Wire, WitnessFiller};
use binius_hash::Blake3HashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::zk_config::ZKProver;
use binius_core::constraint_system::InoutSegment;
use binius_prover::{delegated_batch::prove_batched_discharge, protocols::shift::build_key_collection};
use binius_recursion::{
	AggregationRecorder, PublicValuePolicy, Recorded, WitnessFillerChannel,
	ZKWrappedBuilderChannel,
	batch::{claim_elems_flat, record_batched_discharge, replay_batched_discharge},
};
use binius_spartan_verifier::{wiring::PublicWiringEvalFn, wrapper::ZKWrappedVerifierChannel};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
	config::StdChallenger,
	delegated_batch::{DelegatedClaim, collapsed_claim_words, discharge_collapsed},
	protocols::shift::MonsterEvalLayout,
	zk_config::ZKVerifier,
};
use rand::{SeedableRng, rngs::StdRng};

/// Rate 2, not 1: measured 1.37x fewer constraints in the recorded leaf (9,820,589 -> 7,155,330),
/// a 22% smaller leaf proof, and half the recording time, for 26% more client proving. Security is
/// unchanged — `calculate_n_test_queries` trades redundancy against query count to hold 96 bits.
/// See `rate_probe.rs`.
const LOG_INV_RATE: usize = 2;
const N_INOUT: usize = 4;

/// A circuit with `N_INOUT` public output words, each an AND of two witnesses — the same fixture
/// as the single-leaf end-to-end tests, so counts are comparable.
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

/// One proved leaf: a statement and the proof the aggregate must be satisfied by.
struct Leaf {
	witness: ValueVec,
	proof: Vec<u8>,
}

fn prove_leaf(fx: &ZkFixture, word: Word, seed: u64) -> Leaf {
	let witness = witness_for(&fx.circuit, &fx.wires, word);
	let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
	fx.prover
		.prove(&witness, StdRng::seed_from_u64(seed), &mut prover_transcript)
		.unwrap();
	let proof = prover_transcript.finalize();

	let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof.clone());
	fx.zk.verify(witness.inout(), &mut transcript).unwrap();
	transcript.finalize().unwrap();
	Leaf { witness, proof }
}

/// Records one leaf's whole ZK-wrapped verification onto a channel from the recorder.
///
/// Returns the leaf's delegated claims (empty under `Constrain`): the claim wires must be taken
/// off the builder channel before it is dropped, and parsed to plain sizes before the recorder is
/// built — the elements hold weak handles.
fn record_leaf(
	zk: &ZKVerifier<Blake3HashSuite>,
	recorder: &AggregationRecorder,
	statement: &[Word],
) -> Vec<(usize, [binius_frontend::Wire; 4])> {
	record_leaf_with_inner_policy(zk, recorder, statement, PublicValuePolicy::Constrain).1
}

/// As [`record_leaf`], choosing the INNER monster's policy; returns the wrapped channel's own
/// collected claims (inner monster, under `Collect`) alongside the builder channel's (outer
/// wiring, under a collecting recorder). Collected claim wires are parsed to sizes and dropped —
/// callers that record to measure discard them deliberately.
fn record_leaf_with_inner_policy(
	zk: &ZKVerifier<Blake3HashSuite>,
	recorder: &AggregationRecorder,
	statement: &[Word],
	inner_policy: PublicValuePolicy,
) -> (usize, Vec<(usize, [binius_frontend::Wire; 4])>) {
	let channel = recorder.channel();
	let basefold = zk.basefold_compiler().create_channel(channel);
	let mut wrapped = match inner_policy {
		PublicValuePolicy::Constrain => {
			ZKWrappedBuilderChannel::new(basefold, zk.outer_iop_verifier(), zk.outer_layout_arc())
		}
		PublicValuePolicy::Collect => ZKWrappedBuilderChannel::with_collected_public_values(
			basefold,
			zk.outer_iop_verifier(),
			zk.outer_layout_arc(),
		),
		PublicValuePolicy::Delegate => unimplemented!("no Delegate arm on the wrapped channel"),
	}
	.expect("the channel specs straddle exactly as the ZK verifier laid them out");
	let inout = wrapped.observe_words(statement);
	zk.inner_iop_verifier()
		.verify(&inout, &mut wrapped)
		.expect("the symbolic run records rather than checks, so it cannot fail");
	drop(inout);
	let n_inner_claims = wrapped.take_delegated_claims().len();
	let mut channel = wrapped
		.finish()
		.expect("recording the outer verification cannot fail either");
	// Parse each claim down to its point length and the wires of its first point coordinate and
	// its value — everything the tests need — so the symbolic elements drop before the build.
	// `to_wires` takes a builder only to materialize constants; claim elements are always wires,
	// so a throwaway builder suffices and touches nothing.
	let throwaway = CircuitBuilder::new();
	let outer_claims = channel
		.take_delegated_claims()
		.into_iter()
		.map(|claim| {
			let point_len = claim.inputs.len();
			let (c0_lo, c0_hi) = claim.inputs[0].to_wires(&throwaway);
			let (v_lo, v_hi) = claim.value.to_wires(&throwaway);
			(point_len, [c0_lo, c0_hi, v_lo, v_hi])
		})
		.collect();
	(n_inner_claims, outer_claims)
}

/// Replays every leaf in recording order, chaining the input cursor, and hands back the claims
/// each leaf's replay produced (empty under `Constrain`).
fn replay_leaves(
	fx: &ZkFixture,
	leaves: &[Leaf],
	recorded: &Recorded,
	filler: &mut WitnessFiller,
	policy: PublicValuePolicy,
) -> Vec<Vec<(Vec<B128>, B128)>> {
	let mut remaining = recorded.inputs.clone();
	let mut claims = Vec::new();
	for leaf in leaves {
		let mut transcript =
			VerifierTranscript::new(StdChallenger::default(), leaf.proof.clone());
		let filler_channel = match policy {
			PublicValuePolicy::Constrain => {
				WitnessFillerChannel::<_, StdChallenger, Blake3HashSuite>::new(
					&mut transcript,
					filler,
					remaining,
				)
			}
			PublicValuePolicy::Delegate => {
				WitnessFillerChannel::with_delegated_public_values(
					&mut transcript,
					filler,
					remaining,
				)
			}
			PublicValuePolicy::Collect => {
				WitnessFillerChannel::with_collected_public_values(
					&mut transcript,
					filler,
					remaining,
				)
			}
		};
		let basefold = fx.zk.basefold_compiler().create_channel(filler_channel);
		let mut wrapped = ZKWrappedVerifierChannel::new(
			basefold,
			fx.zk.outer_iop_verifier(),
			fx.zk.outer_layout_arc(),
		)
		.unwrap();
		let inout = wrapped.observe_words(leaf.witness.inout());
		fx.zk.inner_iop_verifier().verify(&inout, &mut wrapped).unwrap();
		let mut filler_channel = wrapped.finish().unwrap();
		claims.push(filler_channel.take_delegated_claims());
		remaining = filler_channel.into_remaining();
		transcript.finalize().unwrap();
	}
	assert!(
		remaining.is_empty(),
		"the replays must consume exactly the wires the recordings laid down"
	);
	claims
}

fn census(recorded: &Recorded, kind: &str) -> usize {
	recorded
		.inputs
		.iter()
		.filter(|input| input.kind == kind)
		.count()
}

/// Step 1: two ZK leaves under `Constrain` — aggregation isolated from delegation.
#[test]
fn two_zk_leaves_aggregate_under_constrain() {
	let fx = zk_fixture();
	let leaves = [
		prove_leaf(&fx, Word::from_u64(0x1111_2222_3333_4444), 21),
		prove_leaf(&fx, Word::from_u64(0xaaaa_bbbb_cccc_dddd), 22),
	];
	assert_ne!(
		leaves[0].witness.inout(),
		leaves[1].witness.inout(),
		"two distinct statements, or the aggregate proves less than it appears to"
	);

	let recorder = AggregationRecorder::new();
	for leaf in &leaves {
		let claims = record_leaf(&fx.zk, &recorder, leaf.witness.inout());
		assert!(claims.is_empty(), "Constrain must publish no claims");
	}
	let recorded = recorder.build();

	let stat = CircuitStat::collect(&recorded.circuit);
	println!(
		"aggregated 2 ZK leaves (Constrain): {} gates, {} AND, {} BMUL, {} ZERO (sum {}), {} inputs",
		stat.n_gates,
		stat.n_and_constraints,
		stat.n_bmul_constraints,
		stat.n_zero_constraints,
		stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints,
		recorded.inputs.len(),
	);

	// Vacuity guards: two full leaves are really in there, in equal shares.
	let statement_wires = census(&recorded, "observe_words");
	assert_eq!(statement_wires, 2 * leaves[0].witness.inout().len());
	let recv_wires = census(&recorded, "recv_one");
	assert!(recv_wires > 0 && recv_wires % 2 == 0, "two identical leaf shapes");
	assert_eq!(census(&recorded, "spartan_hint"), 0);
	assert_eq!(census(&recorded, "public_value"), 0);
	assert_eq!(
		recorded.inputs.len() % 2,
		0,
		"identical leaves must lay down identical halves"
	);

	let mut filler = recorded.circuit.new_witness_filler();
	let claims = replay_leaves(&fx, &leaves, &recorded, &mut filler, PublicValuePolicy::Constrain);
	assert!(claims.iter().all(Vec::is_empty));
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the aggregate is satisfied by both replays' witnesses");

	// Negative control, past the native checks: corrupt one wire in the SECOND leaf's half after
	// an honest replay of both. The native path accepted both proofs; the aggregate must still
	// reject, which is what shows leaf 2's section is live rather than riding leaf 1's.
	let mut filler = recorded.circuit.new_witness_filler();
	let _ = replay_leaves(&fx, &leaves, &recorded, &mut filler, PublicValuePolicy::Constrain);
	let second_half = &recorded.inputs[recorded.inputs.len() / 2..];
	let input = second_half
		.iter()
		.find(|input| input.kind == "recv_one")
		.expect("the second leaf must hold received elements");
	filler[input.wire] = Word(filler[input.wire].0 ^ 1);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect_err("a corrupted wire in the second leaf must leave the aggregate unsatisfied");
}

/// Step 2: two ZK leaves under `Delegate` — each leaf publishes its outer wiring evaluation as a
/// claim, and the aggregate is sound only relative to those claims being discharged.
///
/// What "discharged" means here: the check a discharger performs — evaluate the public wiring
/// function at the published point and compare with the published value — is run NATIVELY IN THE
/// TEST against the replay's concrete claims. The production discharge machinery
/// (`binius_verifier::delegated_claim`) cannot consume these claims at all: it parses
/// monster-shaped runs (a `MonsterEvalLayout` point, tens of coordinates) and evaluates the INNER
/// system's monster, where this claim's function is the OUTER system's wiring evaluation and its
/// point is the entire outer public vector plus the eq tensor. That incompatibility, and the
/// point's size, are reported by the test's prints rather than papered over.
#[test]
fn two_zk_leaves_aggregate_under_delegate_and_the_claims_check_out() {
	let fx = zk_fixture();
	let leaves = [
		prove_leaf(&fx, Word::from_u64(0x5555_6666_7777_8888), 31),
		prove_leaf(&fx, Word::from_u64(0x9999_0000_eeee_ffff), 32),
	];

	let recorder = AggregationRecorder::with_delegated_public_values();
	let mut record_claims = Vec::new();
	for leaf in &leaves {
		record_claims.push(record_leaf(&fx.zk, &recorder, leaf.witness.inout()));
	}
	let recorded = recorder.build();

	let outer_cs = fx.zk.outer_iop_verifier().constraint_system();
	let public_len = 1usize << outer_cs.log_public();

	// The claim's shape, reported: one claim per leaf, whose point is the whole outer public
	// vector, then lambda, then the eq tensor over r_x.
	assert_eq!(record_claims.iter().map(Vec::len).sum::<usize>(), 2, "one claim per leaf");
	let point_len = record_claims[0][0].0;
	println!(
		"delegated claim per leaf: point = {} elements (outer public {} + lambda 1 + r_x tensor \
		 {}), published as {} inout wire pairs + 1 value pair",
		point_len,
		public_len,
		point_len - public_len - 1,
		point_len,
	);
	let stat = CircuitStat::collect(&recorded.circuit);
	println!(
		"aggregated 2 ZK leaves (Delegate): {} gates, {} AND, {} BMUL, {} ZERO (sum {}), {} inputs",
		stat.n_gates,
		stat.n_and_constraints,
		stat.n_bmul_constraints,
		stat.n_zero_constraints,
		stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints,
		recorded.inputs.len(),
	);

	// Vacuity guards: the claims really are published — point copies and values on inout wires.
	assert_eq!(census(&recorded, "public_value"), 2 * 2, "one value wire pair per leaf");
	assert_eq!(
		census(&recorded, "public_value_input"),
		2 * 2 * point_len,
		"every point coordinate is published as a pinned inout copy"
	);
	assert_eq!(census(&recorded, "spartan_hint"), 0);

	// Both replays, collecting each leaf's concrete claim.
	let mut filler = recorded.circuit.new_witness_filler();
	let replay_claims = replay_leaves(&fx, &leaves, &recorded, &mut filler, PublicValuePolicy::Delegate);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the aggregate is satisfied by both replays' witnesses");

	// The discharge check, natively: each claim's value is the wiring evaluation at its point.
	// This is the exact check a production discharger owes; without it (or with the claims
	// dropped) the aggregate proves nothing about either wiring evaluation.
	let eval_fn = PublicWiringEvalFn::new(outer_cs.mul_constraints(), public_len);
	let mut checked = 0;
	for leaf_claims in &replay_claims {
		for (point, value) in leaf_claims {
			assert_eq!(point.len(), point_len);
			assert_eq!(
				eval_fn.call_native(point),
				*value,
				"a replayed claim must be the wiring evaluation at its published point"
			);
			checked += 1;
		}
	}
	assert_eq!(checked, 2, "one discharged claim per leaf");

	// The forgery the pinning exists for, past the native check: move one published point
	// coordinate and publish the value the wiring evaluation really takes at the moved point.
	// A discharger checking eval(point) == value accepts this pair; the circuit must refuse it,
	// because the published copy no longer equals the coordinate the circuit derived.
	let mut filler = recorded.circuit.new_witness_filler();
	let _ = replay_leaves(&fx, &leaves, &recorded, &mut filler, PublicValuePolicy::Delegate);

	let (_, [c0_lo, _c0_hi, v_lo, v_hi]) = record_claims[0][0];
	let mut forged_point = replay_claims[0][0].0.clone();
	forged_point[0] += B128::ONE;
	let forged_value = eval_fn.call_native(&forged_point);
	filler[c0_lo] = Word(filler[c0_lo].0 ^ 1);
	let forged = u128::from(forged_value);
	filler[v_lo] = Word::from_u64(forged as u64);
	filler[v_hi] = Word::from_u64((forged >> 64) as u64);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect_err(
			"a self-consistent claim at a moved point must leave the circuit unsatisfied",
		);

	// And the pin in isolation: move the published copy alone, honest value untouched. The copy
	// feeds nothing downstream — the verifier's own elements flow onward, the copies exist only
	// to be published — so the `public_value_input` pin is the one constraint that can catch
	// this. (The control above cannot isolate it: a moved value also breaks the transcript
	// chain, so it fails with or without the pin.)
	let mut filler = recorded.circuit.new_witness_filler();
	let _ = replay_leaves(&fx, &leaves, &recorded, &mut filler, PublicValuePolicy::Delegate);
	filler[c0_lo] = Word(filler[c0_lo].0 ^ 1);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect_err("a moved point copy alone must fail the pin, and nothing else catches it");
}

/// Step 2b: two ZK leaves under `Collect`, the policy the batched discharge is built for.
///
/// What this test establishes, and what it deliberately does not:
///
/// - The Collect plumbing works mechanically for wrapped leaves: each leaf's wiring-eval claim
///   lands on internal wires, the replays produce the concrete claims, the aggregate is
///   populated, and every claim's value is the wiring evaluation at its point (checked natively).
/// - The existing batched discharge CANNOT consume these claims, and the test pins the rejection:
///   `DelegatedClaim::parse` reads a claim against the INNER system's `MonsterEvalLayout` — a
///   point of a few dozen challenge coordinates about a `binius_core` constraint system — where a
///   wrapped leaf's claim is the OUTER Spartan system's wiring evaluation at a point holding the
///   entire outer public vector plus the eq tensor. Neither the shape nor the constraint-system
///   type fits, so `Collect` for wrapped leaves is measurement-only until a wiring-shaped
///   discharge exists.
/// - Because the claims are NOT discharged, this aggregate is unsound exactly as
///   `PublicValuePolicy::Collect` documents, and populate succeeding here is a statement about
///   mechanics and cost, not soundness. No corruption control is included on purpose: the claim
///   value is transcript-chained through the outer relations, so a single-wire corruption fails
///   populate for reasons that have nothing to do with the (absent) discharge, and passing such a
///   test would dress the soundness hole up as covered.
#[test]
fn two_zk_leaves_under_collect_check_out_but_the_discharge_has_no_vocabulary_for_them() {
	let fx = zk_fixture();
	let leaves = [
		prove_leaf(&fx, Word::from_u64(0x0102_0304_0506_0708), 41),
		prove_leaf(&fx, Word::from_u64(0x9f9f_8e8e_7d7d_6c6c), 42),
	];

	let recorder = AggregationRecorder::with_collected_public_values();
	let mut record_claims = Vec::new();
	for leaf in &leaves {
		record_claims.push(record_leaf(&fx.zk, &recorder, leaf.witness.inout()));
	}
	let recorded = recorder.build();

	let stat = CircuitStat::collect(&recorded.circuit);
	println!(
		"aggregated 2 ZK leaves (Collect): {} gates, {} AND, {} BMUL, {} ZERO (sum {}), {} inputs",
		stat.n_gates,
		stat.n_and_constraints,
		stat.n_bmul_constraints,
		stat.n_zero_constraints,
		stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints,
		recorded.inputs.len(),
	);

	// Vacuity guards: one internal claim per leaf — a free value wire pair, no published copies.
	assert_eq!(record_claims.iter().map(Vec::len).sum::<usize>(), 2, "one claim per leaf");
	let point_len = record_claims[0][0].0;
	assert_eq!(census(&recorded, "public_value"), 2 * 2, "one free value pair per leaf");
	assert_eq!(census(&recorded, "public_value_input"), 0, "Collect publishes no point copies");
	assert_eq!(census(&recorded, "spartan_hint"), 0);

	// The blocker, pinned rather than narrated: the batched discharge parses claims against the
	// inner system's monster layout, and a wrapped leaf's claim does not parse. (Absorbing the
	// claims and calling `record_batched_discharge` would hit the same `MalformedClaim`, after
	// first recording several million gates of claim hashing; the parse is the cheap fact.)
	let layout =
		MonsterEvalLayout::for_constraint_system(fx.circuit.constraint_system(), InoutSegment::Public);
	let mut filler = recorded.circuit.new_witness_filler();
	let replay_claims =
		replay_leaves(&fx, &leaves, &recorded, &mut filler, PublicValuePolicy::Collect);
	let (point, value) = &replay_claims[0][0];
	assert_eq!(point.len(), point_len);
	let flat: Vec<B128> = point.iter().copied().chain([*value]).collect();
	assert!(
		DelegatedClaim::parse(&layout, &flat).is_none(),
		"a wrapped leaf's wiring-eval claim must not silently parse as a monster claim"
	);

	// The mechanics and the semantics that DO hold today: the aggregate is satisfied, and each
	// collected claim is the wiring evaluation at its point — the check a wiring-shaped
	// discharge would owe.
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the aggregate is satisfied by both replays' witnesses");
	let outer_cs = fx.zk.outer_iop_verifier().constraint_system();
	let public_len = 1usize << outer_cs.log_public();
	let eval_fn = PublicWiringEvalFn::new(outer_cs.mul_constraints(), public_len);
	let mut checked = 0;
	for leaf_claims in &replay_claims {
		for (point, value) in leaf_claims {
			assert_eq!(
				eval_fn.call_native(point),
				*value,
				"a collected claim must be the wiring evaluation at its point"
			);
			checked += 1;
		}
	}
	assert_eq!(checked, 2, "one checked claim per leaf");
}

/// The missing table cells: a SINGLE leaf recorded under `Delegate` and `Collect`.
///
/// Recording needs no proof and no real statement — the builder channel ignores statement
/// values — so this is pure measurement. The two-leaf numbers come from the tests above and the
/// one-leaf `Constrain` number from the single-leaf end-to-end test; together they say whether
/// anything amortises across leaves (measured for `Constrain`: nothing — exactly 2x).
#[test]
fn single_leaf_policy_census() {
	let (circuit, _) = inner_circuit();
	let zk =
		ZKVerifier::<Blake3HashSuite>::setup(circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	let statement = vec![Word::ZERO; N_INOUT];

	type MakeRecorder = fn() -> AggregationRecorder;
	let configs: [(&str, MakeRecorder); 2] = [
		("Delegate", AggregationRecorder::with_delegated_public_values),
		("Collect", AggregationRecorder::with_collected_public_values),
	];
	for (name, make) in configs {
		let recorder = make();
		let claims = record_leaf(&zk, &recorder, &statement);
		// Vacuity guard: the leaf really left its one claim; the wires are dropped on purpose —
		// this records to measure, not to prove.
		assert_eq!(claims.len(), 1, "{name}: one wiring-eval claim per leaf");
		let recorded = recorder.build();
		let stat = CircuitStat::collect(&recorded.circuit);
		println!(
			"single ZK leaf ({name}): {} gates, {} AND, {} BMUL, {} ZERO (sum {}), {} inputs",
			stat.n_gates,
			stat.n_and_constraints,
			stat.n_bmul_constraints,
			stat.n_zero_constraints,
			stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints,
			recorded.inputs.len(),
		);
		assert_eq!(census(&recorded, "observe_words"), N_INOUT);
	}
}

/// The pivot's deliverable: k = 2 ZK leaves with the INNER monster collected and discharged.
///
/// Each leaf's wrapped recording runs with
/// [`ZKWrappedBuilderChannel::with_collected_public_values`]: the inner monster evaluation — the
/// one term linear in the inner circuit — lands on a free witness wire pair and leaves a
/// `MonsterEvalLayout`-shaped claim about the INNER system, which the existing
/// `record_batched_discharge` consumes unchanged. The outer-level policy stays `Constrain` (the
/// wiring evaluation is not dischargeable; see question zero). The in-circuit batched sumcheck
/// ties both free wires to the terminal's one collapsed claim, published on the aggregate's
/// statement and discharged natively here — plus tampered-claim rejections, and the control that
/// shows the free wire is no longer free once discharged.
#[test]
fn two_zk_leaves_with_the_inner_monster_collected_and_discharged() {
	let fx = zk_fixture();
	let leaves = [
		prove_leaf(&fx, Word::from_u64(0x2468_ace0_1357_9bdf), 51),
		prove_leaf(&fx, Word::from_u64(0xfdb9_7531_0eca_8642), 52),
	];
	let inner_cs = fx.circuit.constraint_system();

	// --- record: outer policy Constrain (the recorder's), inner policy Collect (the wrapped
	// channel's), then the level's own batched discharge over the collected claims ---
	let recorder = AggregationRecorder::new();
	let mut claim_wires = Vec::new();
	for leaf in &leaves {
		let channel = recorder.channel();
		let basefold = fx.zk.basefold_compiler().create_channel(channel);
		let mut wrapped = ZKWrappedBuilderChannel::with_collected_public_values(
			basefold,
			fx.zk.outer_iop_verifier(),
			fx.zk.outer_layout_arc(),
		)
		.unwrap();
		let inout = wrapped.observe_words(leaf.witness.inout());
		fx.zk.inner_iop_verifier().verify(&inout, &mut wrapped).unwrap();
		claim_wires.extend(wrapped.take_delegated_claims());
		drop(wrapped.finish().unwrap());
	}
	assert_eq!(claim_wires.len(), 2, "one inner-monster claim per leaf");
	{
		let mut discharge = recorder.discharge_channel();
		record_batched_discharge(&mut discharge, inner_cs, InoutSegment::Public, &claim_wires)
			.unwrap();
	}
	drop(claim_wires);
	let recorded = recorder.build();

	let stat = CircuitStat::collect(&recorded.circuit);
	println!(
		"aggregated 2 ZK leaves (inner Collect + discharge): {} gates, {} AND, {} BMUL, {} ZERO \
		 (sum {}), {} inputs",
		stat.n_gates,
		stat.n_and_constraints,
		stat.n_bmul_constraints,
		stat.n_zero_constraints,
		stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints,
		recorded.inputs.len(),
	);

	// Census. The forbidden shape stays forbidden: zero spartan_hint wires, always. The
	// public_value wires now have two legitimate sources — each leaf's free monster value pair
	// (witness), and the discharge's published collapsed claim (inout: its point copies as
	// public_value_input, its value as one more public_value pair) — counted exactly.
	assert_eq!(census(&recorded, "spartan_hint"), 0);
	let groups = [(inner_cs, InoutSegment::Public)];
	let collapsed_words = collapsed_claim_words(&groups);
	assert_eq!(
		census(&recorded, "public_value"),
		2 * 2 + 2,
		"one free value pair per leaf plus the collapsed claim's value pair"
	);
	assert_eq!(
		census(&recorded, "public_value_input"),
		collapsed_words - 2,
		"the collapsed claim's point copies, and nothing else"
	);

	// --- replay: each leaf with a collecting filler, then the discharge's own proof ---
	let mut filler = recorded.circuit.new_witness_filler();
	let mut remaining = recorded.inputs.clone();
	let mut claims: Vec<(Vec<B128>, B128)> = Vec::new();
	for leaf in &leaves {
		let mut transcript =
			VerifierTranscript::new(StdChallenger::default(), leaf.proof.clone());
		// Two knobs, matching the recording's two: the filler's policy pairs with the OUTER
		// recording (Constrain here), the wrapper's mode with the INNER one (Collect). The
		// wrapper hands each computed inner value to the filler's collect hook, which fills the
		// free wires and keeps the claim.
		let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3HashSuite>::new(
			&mut transcript,
			&mut filler,
			remaining,
		);
		let basefold = fx.zk.basefold_compiler().create_channel(filler_channel);
		let mut wrapped = ZKWrappedVerifierChannel::with_collected_public_values(
			basefold,
			fx.zk.outer_iop_verifier(),
			fx.zk.outer_layout_arc(),
		)
		.unwrap();
		let inout = wrapped.observe_words(leaf.witness.inout());
		fx.zk.inner_iop_verifier().verify(&inout, &mut wrapped).unwrap();
		let mut filler_channel = wrapped.finish().unwrap();
		claims.extend(filler_channel.take_delegated_claims());
		remaining = filler_channel.into_remaining();
		transcript.finalize().unwrap();
	}
	assert_eq!(claims.len(), 2, "the replays must hand back one concrete claim per leaf");

	// The native prover of the batched discharge, over the same claims in the same flat order.
	let layout = MonsterEvalLayout::for_constraint_system(inner_cs, InoutSegment::Public);
	let parsed: Vec<DelegatedClaim<B128>> = claims
		.iter()
		.map(|(inputs, value)| {
			let mut elems = inputs.clone();
			elems.push(*value);
			DelegatedClaim::parse(&layout, &elems)
				.expect("a collected inner-monster claim must parse against the inner layout")
		})
		.collect();
	let key_collection = build_key_collection(inner_cs, InoutSegment::Public);
	let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
	prover_transcript
		.observe()
		.write_scalar_slice(&claim_elems_flat(&claims));
	prove_batched_discharge(
		inner_cs,
		InoutSegment::Public,
		&key_collection,
		&parsed,
		&mut prover_transcript,
	);
	let batch_proof = prover_transcript.finalize();

	let mut transcript = VerifierTranscript::new(StdChallenger::default(), batch_proof);
	let filler_channel =
		WitnessFillerChannel::<_, StdChallenger, Blake3HashSuite>::with_delegated_public_values(
			&mut transcript,
			&mut filler,
			remaining,
		);
	let channel =
		replay_batched_discharge(filler_channel, inner_cs, InoutSegment::Public, &claims).unwrap();
	assert!(channel.into_remaining().is_empty(), "every recorded wire consumed");

	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the aggregate with the discharged monster is satisfied by honest replays");
	let witness = filler.into_value_vec();

	// The statement carries the two leaf statements and ONE collapsed claim, which discharges
	// natively — and only honestly.
	let public = witness.inout();
	let n_statements = 2 * leaves[0].witness.inout().len();
	assert_eq!(public.len(), n_statements + collapsed_words);
	let collapsed_elems: Vec<B128> = public[n_statements..]
		.chunks_exact(2)
		.map(|pair| B128::new(u128::from(pair[0].0) | (u128::from(pair[1].0) << 64)))
		.collect();
	discharge_collapsed(&groups, &collapsed_elems)
		.expect("an honest collapsed claim must discharge");
	let mut tampered = collapsed_elems.clone();
	let last = tampered.len() - 1;
	tampered[last] += B128::ONE;
	assert!(
		discharge_collapsed(&groups, &tampered).is_err(),
		"a corrupted collapsed value must be rejected natively"
	);

	// The control the whole policy hangs on: once discharged, the leaf's free monster wire is no
	// longer free. Corrupt it after the honest replays — the native path accepted everything —
	// and the in-circuit batched sumcheck must leave the aggregate unsatisfied. Without the
	// recorded discharge this wire is constrained by nothing and the corruption would populate.
	let mut filler = recorded.circuit.new_witness_filler();
	{
		let mut remaining = recorded.inputs.clone();
		for leaf in &leaves {
			let mut transcript =
				VerifierTranscript::new(StdChallenger::default(), leaf.proof.clone());
			let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3HashSuite>::new(
				&mut transcript,
				&mut filler,
				remaining,
			);
			let basefold = fx.zk.basefold_compiler().create_channel(filler_channel);
			let mut wrapped = ZKWrappedVerifierChannel::with_collected_public_values(
				basefold,
				fx.zk.outer_iop_verifier(),
				fx.zk.outer_layout_arc(),
			)
			.unwrap();
			let inout = wrapped.observe_words(leaf.witness.inout());
			fx.zk.inner_iop_verifier().verify(&inout, &mut wrapped).unwrap();
			let mut filler_channel = wrapped.finish().unwrap();
			let _ = filler_channel.take_delegated_claims();
			remaining = filler_channel.into_remaining();
			transcript.finalize().unwrap();
		}
		let mut transcript2 = VerifierTranscript::new(
			StdChallenger::default(),
			{
				let mut pt = ProverTranscript::new(StdChallenger::default());
				pt.observe().write_scalar_slice(&claim_elems_flat(&claims));
				prove_batched_discharge(
					inner_cs,
					InoutSegment::Public,
					&key_collection,
					&parsed,
					&mut pt,
				);
				pt.finalize()
			},
		);
		let filler_channel =
			WitnessFillerChannel::<_, StdChallenger, Blake3HashSuite>::with_delegated_public_values(
				&mut transcript2,
				&mut filler,
				remaining,
			);
		let channel =
			replay_batched_discharge(filler_channel, inner_cs, InoutSegment::Public, &claims)
				.unwrap();
		assert!(channel.into_remaining().is_empty());
	}
	let free_wire = recorded
		.inputs
		.iter()
		.find(|input| input.kind == "public_value")
		.expect("the first public_value wire is the first leaf's monster value");
	filler[free_wire.wire] = Word(filler[free_wire.wire].0 ^ 1);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect_err("a corrupted collected monster value must fail the recorded discharge");
}

/// The slope table: the inner monster is the wrapped recording's linear term, and `Collect`
/// removes it.
///
/// Records one leaf under inner-`Constrain` and inner-`Collect` at three inner circuit sizes.
/// The whole claim of the delegation is about the SLOPE — Constrain's cost grows linearly in
/// inner constraints (the spec's ~6-10 BMUL each) while Collect's stays flat — so one size would
/// be a vacuous demonstration. Recording needs no proof; the Collect recordings' claims are
/// discarded deliberately (measurement, not proving), and the circuits are never populated.
#[test]
fn inner_monster_slope_census() {
	fn inner_with_n_ands(n: usize) -> Circuit {
		let builder = CircuitBuilder::new();
		for _ in 0..N_INOUT {
			let a = builder.add_witness();
			let b = builder.add_witness();
			let out = builder.add_inout();
			builder.assert_eq("and", builder.band(a, b), out);
		}
		for _ in 0..n {
			let a = builder.add_witness();
			let b = builder.add_witness();
			let c = builder.add_witness();
			builder.assert_eq("pad", builder.band(a, b), c);
		}
		builder.build()
	}

	let mut rows = Vec::new();
	for n in [1024usize, 4096, 16384] {
		let circuit = inner_with_n_ands(n);
		let cs = circuit.constraint_system().clone();
		let n_constraints = cs.and_constraints.len();
		let zk = ZKVerifier::<Blake3HashSuite>::setup(cs, LOG_INV_RATE).unwrap();
		let statement = vec![Word::ZERO; N_INOUT];

		let mut stats: [Option<CircuitStat>; 2] = [None, None];
		for (slot, policy) in
			[PublicValuePolicy::Constrain, PublicValuePolicy::Collect].into_iter().enumerate()
		{
			let recorder = AggregationRecorder::new();
			let (n_inner_claims, _) =
				record_leaf_with_inner_policy(&zk, &recorder, &statement, policy);
			// Vacuity guard: under Collect the monster claim must really have been collected —
			// a fixture that never reached the collection would measure nothing.
			match policy {
				PublicValuePolicy::Collect => assert_eq!(n_inner_claims, 1),
				_ => assert_eq!(n_inner_claims, 0),
			}
			let recorded = recorder.build();
			let stat = CircuitStat::collect(&recorded.circuit);
			println!(
				"inner n_and={n_constraints} {policy:?}: sum {} (AND {}, BMUL {}, ZERO {})",
				stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints,
				stat.n_and_constraints,
				stat.n_bmul_constraints,
				stat.n_zero_constraints,
			);
			stats[slot] = Some(stat);
		}
		let [constrain, collect] = stats;
		rows.push((n_constraints, [constrain.unwrap(), collect.unwrap()]));
	}

	// The property is the SLOPE of the linear term, which lives in the BMUL column — the totals
	// are dominated by challenger/Merkle AND constraints, a logarithmic term that grows the same
	// under both policies and swamps the linear one at small inner sizes. An earlier version of
	// this assertion compared total growth and failed on exactly that: at 16k inner constraints
	// the delegation had removed 99.6% of the linear BMUL term and the totals barely moved.
	let bmul_slope = |i: usize, j: usize, which: usize| -> f64 {
		let dy = rows[j].1[which].n_bmul_constraints as f64
			- rows[i].1[which].n_bmul_constraints as f64;
		let dx = rows[j].0 as f64 - rows[i].0 as f64;
		dy / dx
	};

	// Vacuity guard on the fixture's range: Constrain's BMUL growth must itself be linear over
	// the sizes used (the two step slopes agree within 20%), or the range is too small for the
	// linear term to be the thing measured.
	let s01 = bmul_slope(0, 1, 0);
	let s12 = bmul_slope(1, 2, 0);
	assert!(
		(s01 - s12).abs() < 0.2 * s12.max(s01),
		"Constrain's BMUL growth is not linear over these sizes (step slopes {s01:.2} vs \
		 {s12:.2}); widen the fixture range"
	);

	// The claim the delegation rests on: Collect's BMUL slope is under 5% of Constrain's.
	let constrain_slope = bmul_slope(0, 2, 0);
	let collect_slope = bmul_slope(0, 2, 1);
	println!(
		"BMUL slope per inner constraint: Constrain {constrain_slope:.2}, Collect \
		 {collect_slope:.4}"
	);
	assert!(
		collect_slope < 0.05 * constrain_slope,
		"Collect's BMUL slope must be under 5% of Constrain's: {collect_slope:.4} vs \
		 {constrain_slope:.2}"
	);

	// The honest headline, so a reader does not mistake this for a win at toy scale: against the
	// recording's fixed cost, a ~17 BMUL/constraint linear term only MATCHES that cost near the
	// crossover below; well under it the delegation buys almost nothing, and at transaction
	// scale (millions of inner constraints) it is roughly an order of magnitude.
	let fixed = rows[0].1[1].n_and_constraints
		+ rows[0].1[1].n_bmul_constraints
		+ rows[0].1[1].n_zero_constraints;
	println!(
		"crossover: linear term ({constrain_slope:.1}/constraint) matches the ~{fixed} fixed \
		 cost near {} inner constraints",
		(fixed as f64 / constrain_slope) as usize
	);
}

/// Forgetting the claims is loud: a collecting wrapped channel dropped without
/// `take_delegated_claims` panics, because an untaken claim's value wire is constrained by
/// nothing and no downstream artifact can tell.
#[test]
#[should_panic(expected = "undischarged")]
fn dropping_collected_inner_claims_untaken_is_loud() {
	let (circuit, _) = inner_circuit();
	let zk =
		ZKVerifier::<Blake3HashSuite>::setup(circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	let statement = vec![Word::ZERO; N_INOUT];
	let recorder = AggregationRecorder::new();
	let channel = recorder.channel();
	let basefold = zk.basefold_compiler().create_channel(channel);
	let mut wrapped = ZKWrappedBuilderChannel::with_collected_public_values(
		basefold,
		zk.outer_iop_verifier(),
		zk.outer_layout_arc(),
	)
	.unwrap();
	let inout = wrapped.observe_words(&statement);
	zk.inner_iop_verifier().verify(&inout, &mut wrapped).unwrap();
	// The claims exist and nobody takes them; the drop must complain.
	drop(wrapped);
}
