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
use binius_hash::StdHashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::zk_config::ZKProver;
use binius_core::constraint_system::InoutSegment;
use binius_recursion::{
	AggregationRecorder, PublicValuePolicy, Recorded, WitnessFillerChannel,
	ZKWrappedBuilderChannel,
};
use binius_spartan_verifier::{wiring::PublicWiringEvalFn, wrapper::ZKWrappedVerifierChannel};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
	config::StdChallenger, delegated_batch::DelegatedClaim, protocols::shift::MonsterEvalLayout,
	zk_config::ZKVerifier,
};
use rand::{SeedableRng, rngs::StdRng};

const LOG_INV_RATE: usize = 1;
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
	zk: ZKVerifier<StdHashSuite>,
	prover: ZKProver<binius_field::arch::OptimalPackedB128, StdHashSuite>,
	circuit: Circuit,
	wires: Vec<[Wire; 3]>,
}

fn zk_fixture() -> ZkFixture {
	let (circuit, wires) = inner_circuit();
	let zk =
		ZKVerifier::<StdHashSuite>::setup(circuit.constraint_system().clone(), LOG_INV_RATE)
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
	zk: &ZKVerifier<StdHashSuite>,
	recorder: &AggregationRecorder,
	statement: &[Word],
) -> Vec<(usize, [binius_frontend::Wire; 4])> {
	let channel = recorder.channel();
	let basefold = zk.basefold_compiler().create_channel(channel);
	let mut wrapped =
		ZKWrappedBuilderChannel::new(basefold, zk.outer_iop_verifier(), zk.outer_layout_arc())
			.expect("the channel specs straddle exactly as the ZK verifier laid them out");
	let inout = wrapped.observe_words(statement);
	zk.inner_iop_verifier()
		.verify(&inout, &mut wrapped)
		.expect("the symbolic run records rather than checks, so it cannot fail");
	drop(inout);
	let mut channel = wrapped
		.finish()
		.expect("recording the outer verification cannot fail either");
	// Parse each claim down to its point length and the wires of its first point coordinate and
	// its value — everything the tests need — so the symbolic elements drop before the build.
	// `to_wires` takes a builder only to materialize constants; claim elements are always wires,
	// so a throwaway builder suffices and touches nothing.
	let throwaway = CircuitBuilder::new();
	channel
		.take_delegated_claims()
		.into_iter()
		.map(|claim| {
			let point_len = claim.inputs.len();
			let (c0_lo, c0_hi) = claim.inputs[0].to_wires(&throwaway);
			let (v_lo, v_hi) = claim.value.to_wires(&throwaway);
			(point_len, [c0_lo, c0_hi, v_lo, v_hi])
		})
		.collect()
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
				WitnessFillerChannel::<_, StdChallenger, StdHashSuite>::new(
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
		ZKVerifier::<StdHashSuite>::setup(circuit.constraint_system().clone(), LOG_INV_RATE)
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
