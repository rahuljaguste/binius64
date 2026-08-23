// Copyright 2026 The Binius Developers

//! Aggregating several ZK-wrapped verifications into one recorded circuit.
//!
//! Each leaf is a full ZK-wrapped verification — its own inner statement, its own outer public
//! vector, its own Fiat-Shamir state — recorded through its own [`ZKWrappedBuilderChannel`] over
//! a channel from one shared [`AggregationRecorder`]. The replays run leaf by leaf over the same
//! recorded input list, each starting where the last stopped, exactly as the plain path chains
//! them.
//!
//! The policies concern the INNER wiring claim — the `WiringEvalClaim` each leaf's recorded
//! verify hands back, about the leaf's inner constraint system:
//!
//! - `Constrain`: the claim is discharged in recorded gates (`check_claim_in_gates`), so the
//!   aggregate is sound on its own. This is the baseline that isolates "does aggregation work" from
//!   "does delegation work".
//! - `Delegate`: each leaf publishes its claim — the point on pinned inout copies, the value on a
//!   pinned inout pair — and the aggregate is sound only once every claim is discharged. The claims
//!   are `MonsterEvalLayout`-shaped about the inner system, so `evaluate_monster` (and the
//!   production dischargers built on it) consume them directly.
//! - `Collect`: each leaf's claim stays on internal wires for the level's own batched discharge,
//!   which the last test runs end to end.
//!
//! The OUTER Spartan wiring evaluation, which used to ride a channel seam with its own policy,
//! has no seam any more: the Spartan verifier evaluates it inline over channel elements, so on a
//! recording it is always in gates. The old `Delegate`/`Collect` flavors of that evaluation —
//! and the pin that its claims had no discharge vocabulary — retired with the seam.

use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment, ValueVec},
	word::Word,
};
use binius_field::{BinaryField128bGhash as B128, Field};
use binius_frontend::{
	Circuit, CircuitBuilder, CircuitStat, Wire, Wire as CircuitWire, WitnessFiller,
};
use binius_hash::Blake3HashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::{
	delegated_batch::prove_batched_discharge, protocols::shift::build_key_collection,
	zk_config::ZKProver,
};
use binius_recursion::{
	AggregationRecorder, DelegatedClaimWires, PublicValuePolicy, Recorded, WitnessFillerChannel,
	ZKWrappedBuilderChannel,
	batch::{claim_elems_flat, record_batched_discharge, replay_batched_discharge},
	merkle_gadget::Blake3Merkle,
};
use binius_spartan_verifier::wrapper::ZKWrappedVerifierChannel;
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
	config::StdChallenger,
	delegated_batch::ClaimsBound,
	delegated_batch::{DelegatedClaim, collapsed_claim_words, discharge_collapsed},
	deployment::PinnedConstraintSystem,
	protocols::shift::{MonsterEvalLayout, WiringEvalClaim, evaluate_monster},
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

/// What a leaf's recording did with its inner wiring claim, for the tests that need to reach it.
struct LeafClaim {
	/// The claim's point length, so tests size their expectations from the run itself.
	point_len: usize,
	/// Under `Delegate`: the published wires of the first point coordinate and of the value —
	/// the exact wires a forgery control must move.
	published: Option<[CircuitWire; 4]>,
	/// Under `Collect`: the claim, as the batched discharge consumes it.
	collected: Option<DelegatedClaimWires>,
}

/// Records one leaf's whole ZK-wrapped verification onto a channel from the recorder, handling
/// the inner wiring claim per `policy`. Returns `None` under `Constrain` (nothing to hand over:
/// the claim was discharged in gates).
fn record_leaf(
	zk: &ZKVerifier<Blake3HashSuite>,
	recorder: &AggregationRecorder,
	statement: &[Word],
	policy: PublicValuePolicy,
) -> Option<LeafClaim> {
	let channel = recorder.channel();
	let basefold = zk.basefold_compiler().create_channel(channel);
	let mut wrapped =
		ZKWrappedBuilderChannel::new(basefold, zk.outer_iop_verifier(), zk.outer_layout_arc())
			.expect("the channel specs straddle exactly as the ZK verifier laid them out");
	let inout = wrapped.observe_words(statement);
	let claim = zk
		.inner_iop_verifier()
		.verify(&inout, &mut wrapped)
		.expect("the symbolic run records rather than checks, so it cannot fail");
	drop(inout);
	match policy {
		PublicValuePolicy::Constrain => {
			wrapped.check_claim_in_gates(claim);
			let _ = wrapped
				.finish()
				.expect("recording the outer verification cannot fail either");
			None
		}
		PublicValuePolicy::Delegate => {
			// Lower the claim onto the recording's own wires while the wrapper is alive, publish
			// it once the builder channel is back.
			let lowered = wrapped.claim_wires(&claim);
			drop(claim);
			let mut channel = wrapped
				.finish()
				.expect("recording the outer verification cannot fail either");
			let published = channel.publish_claim(&lowered.inputs, &lowered.value);
			let point_len = lowered.inputs.len();
			let [c0_lo, c0_hi] = published[0];
			let [v_lo, v_hi] = published[point_len];
			Some(LeafClaim {
				point_len,
				published: Some([c0_lo, c0_hi, v_lo, v_hi]),
				collected: None,
			})
		}
		PublicValuePolicy::Collect => {
			let lowered = wrapped.claim_wires(&claim);
			drop(claim);
			let _ = wrapped
				.finish()
				.expect("recording the outer verification cannot fail either");
			Some(LeafClaim {
				point_len: lowered.inputs.len(),
				published: None,
				collected: Some(lowered),
			})
		}
	}
}

/// Replays every leaf in recording order, chaining the input cursor, and hands back each leaf's
/// concrete inner wiring claim as a `(point, value)` pair (empty under `Constrain`, where the
/// replay discharges it natively instead, as `ZKVerifier::verify` does).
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
		// The claim's concrete form: every element is a public wire the replay holds a value for.
		let public_value = |elem| {
			wrapped
				.public_value(elem)
				.expect("a public claim and its inputs are public wires")
		};
		let concrete: (Vec<B128>, B128) =
			(claim.inputs.iter().map(public_value).collect(), public_value(&claim.claimed));
		match policy {
			PublicValuePolicy::Constrain => {
				// Discharged in gates by the recording; the native replay checks it too, exactly
				// as `ZKVerifier::verify` does.
				WiringEvalClaim {
					inputs: concrete.0.clone(),
					claimed: concrete.1,
					eval_fn: claim.eval_fn,
				}
				.check_native()
				.unwrap();
				claims.push(Vec::new());
			}
			PublicValuePolicy::Delegate | PublicValuePolicy::Collect => {
				claims.push(vec![concrete.clone()]);
			}
		}
		let mut filler_channel = wrapped.finish().unwrap();
		if policy == PublicValuePolicy::Delegate {
			// Fill the inout wires the recording published for this leaf's claim.
			let (point, value) = claims.last().unwrap().last().unwrap();
			filler_channel.fill_published_claim(point, *value);
		}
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
		let claims =
			record_leaf(&fx.zk, &recorder, leaf.witness.inout(), PublicValuePolicy::Constrain);
		assert!(claims.is_none(), "Constrain must publish no claims");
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
	assert!(recv_wires > 0 && recv_wires.is_multiple_of(2), "two identical leaf shapes");
	assert_eq!(census(&recorded, "spartan_hint"), 0);
	assert_eq!(census(&recorded, "public_value"), 0);
	assert_eq!(recorded.inputs.len() % 2, 0, "identical leaves must lay down identical halves");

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

/// Step 2: two ZK leaves under `Delegate` — each leaf publishes its inner wiring claim, and the
/// aggregate is sound only relative to those claims being discharged.
///
/// What "discharged" means here: the check a discharger performs — evaluate the inner system's
/// wiring multilinear at the published point and compare with the published value — is run
/// natively in the test via `evaluate_monster`, the same function the production dischargers
/// (`binius_verifier::delegated_claim`) are built on: a wrapped leaf's claim is
/// `MonsterEvalLayout`-shaped about the inner system, exactly like a plain leaf's.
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
		record_claims.push(
			record_leaf(&fx.zk, &recorder, leaf.witness.inout(), PublicValuePolicy::Delegate)
				.expect("Delegate hands the published claim back"),
		);
	}
	let recorded = recorder.build();

	// The claim's shape, reported: one claim per leaf, `MonsterEvalLayout`-shaped about the
	// inner system.
	assert_eq!(record_claims.len(), 2, "one claim per leaf");
	let point_len = record_claims[0].point_len;
	let inner_cs = fx.circuit.constraint_system();
	assert_eq!(
		point_len,
		MonsterEvalLayout::for_constraint_system(inner_cs, InoutSegment::Public).point_len(),
		"a wrapped leaf's claim is the inner system's wiring claim"
	);
	println!(
		"delegated claim per leaf: point = {point_len} elements, published as {point_len} inout \
		 wire pairs + 1 value pair",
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
	let replay_claims =
		replay_leaves(&fx, &leaves, &recorded, &mut filler, PublicValuePolicy::Delegate);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the aggregate is satisfied by both replays' witnesses");

	// The discharge check, natively: each claim's value is the wiring evaluation at its point.
	// This is the exact check a production discharger owes; without it (or with the claims
	// dropped) the aggregate proves nothing about either wiring evaluation.
	let mut checked = 0;
	for leaf_claims in &replay_claims {
		for (point, value) in leaf_claims {
			assert_eq!(point.len(), point_len);
			assert_eq!(
				evaluate_monster::<B128>(inner_cs, InoutSegment::Public, point)
					.expect("the point matches the inner layout"),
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

	let [c0_lo, _c0_hi, v_lo, v_hi] = record_claims[0].published.expect("Delegate publishes");
	let mut forged_point = replay_claims[0][0].0.clone();
	forged_point[0] += B128::ONE;
	let forged_value = evaluate_monster::<B128>(inner_cs, InoutSegment::Public, &forged_point)
		.expect("moving a coordinate keeps the point's length");
	filler[c0_lo] = Word(filler[c0_lo].0 ^ 1);
	let forged = u128::from(forged_value);
	filler[v_lo] = Word::from_u64(forged as u64);
	filler[v_hi] = Word::from_u64((forged >> 64) as u64);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect_err("a self-consistent claim at a moved point must leave the circuit unsatisfied");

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
	let configs: [(&str, MakeRecorder, PublicValuePolicy); 2] = [
		(
			"Delegate",
			AggregationRecorder::with_delegated_public_values,
			PublicValuePolicy::Delegate,
		),
		("Collect", AggregationRecorder::with_collected_public_values, PublicValuePolicy::Collect),
	];
	for (name, make, policy) in configs {
		let recorder = make();
		let claim = record_leaf(&zk, &recorder, &statement, policy);
		// Vacuity guard: the leaf really left its one claim; the wires are dropped on purpose —
		// this records to measure, not to prove.
		assert!(claim.is_some(), "{name}: one wiring claim per leaf");
		drop(claim);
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
/// Each leaf's recorded verify hands back its wiring claim; keeping it
/// ([`ZKWrappedBuilderChannel::claim_wires`]) instead of discharging it in gates removes the one
/// term linear in the inner circuit, and leaves a `MonsterEvalLayout`-shaped claim about the
/// INNER system, which the existing `record_batched_discharge` consumes unchanged. The in-circuit
/// batched sumcheck ties the claims' wires to the terminal's one collapsed claim, published on
/// the aggregate's statement and discharged natively here — plus tampered-claim rejections, and
/// a control on the published pins.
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
		let mut wrapped = ZKWrappedBuilderChannel::new(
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
		// Collect: the claim's wires feed this level's own batched discharge below.
		claim_wires.push(wrapped.claim_wires(&claim));
		drop(claim);
		drop(wrapped.finish().unwrap());
	}
	assert_eq!(claim_wires.len(), 2, "one inner-monster claim per leaf");
	{
		let mut discharge = recorder.discharge_channel(claim_wires.len());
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

	// Census. The forbidden shape stays forbidden: zero spartan_hint wires, always. The one
	// legitimate public_value source is the discharge's published collapsed claim (inout: its
	// point copies as public_value_input, its value as one public_value pair) — counted exactly.
	assert_eq!(census(&recorded, "spartan_hint"), 0);
	let groups = [(inner_cs, InoutSegment::Public)];
	let collapsed_words = collapsed_claim_words(&groups);
	// The leaves' claim values ride the wires `recv_public_claim` read them onto ("recv_one"
	// kind); the only published pair is the discharge's collapsed claim.
	assert_eq!(census(&recorded, "public_value"), 2, "exactly the collapsed claim's value pair");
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
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), leaf.proof.clone());
		let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
			&mut transcript,
			&mut filler,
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
		// The concrete claim, for the level's own batch prover below.
		let public_value = |elem| {
			wrapped
				.public_value(elem)
				.expect("a public claim and its inputs are public wires")
		};
		claims.push((
			claim.inputs.iter().map(public_value).collect::<Vec<_>>(),
			public_value(&claim.claimed),
		));
		let filler_channel = wrapped.finish().unwrap();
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
		ClaimsBound::after_absorbing(),
	);
	let batch_proof = prover_transcript.finalize();

	let mut transcript = VerifierTranscript::new(StdChallenger::default(), batch_proof);
	let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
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
	discharge_collapsed(&pin(&groups), &collapsed_elems)
		.expect("an honest collapsed claim must discharge");
	let mut tampered = collapsed_elems;
	let last = tampered.len() - 1;
	tampered[last] += B128::ONE;
	assert!(
		discharge_collapsed(&pin(&groups), &tampered).is_err(),
		"a corrupted collapsed value must be rejected natively"
	);

	// A wire-level control past the native checks: the collapsed claim's published value is
	// pinned to the in-circuit batch's own terminal. Corrupt it after the honest replays — the
	// native path accepted everything — and the pin must leave the aggregate unsatisfied. (The
	// leaves' claim values themselves now arrive as transcript messages on Fiat-Shamir-bound
	// wires, so corrupting one of those trips the challenger chain before the discharge could
	// even be interrogated.)
	let mut filler = recorded.circuit.new_witness_filler();
	{
		let mut remaining = recorded.inputs.clone();
		for leaf in &leaves {
			let mut transcript =
				VerifierTranscript::new(StdChallenger::default(), leaf.proof.clone());
			let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
				&mut transcript,
				&mut filler,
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
			// The claim is dropped: this control corrupts the published side below.
			let _ = fx
				.zk
				.inner_iop_verifier()
				.verify(&inout, &mut wrapped)
				.unwrap();
			let filler_channel = wrapped.finish().unwrap();
			remaining = filler_channel.into_remaining();
			transcript.finalize().unwrap();
		}
		let mut transcript2 = VerifierTranscript::new(StdChallenger::default(), {
			let mut pt = ProverTranscript::new(StdChallenger::default());
			pt.observe().write_scalar_slice(&claim_elems_flat(&claims));
			prove_batched_discharge(
				inner_cs,
				InoutSegment::Public,
				&key_collection,
				&parsed,
				&mut pt,
				ClaimsBound::after_absorbing(),
			);
			pt.finalize()
		});
		let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
			&mut transcript2,
			&mut filler,
			remaining,
		);
		let channel =
			replay_batched_discharge(filler_channel, inner_cs, InoutSegment::Public, &claims)
				.unwrap();
		assert!(channel.into_remaining().is_empty());
	}
	let published_value = recorded
		.inputs
		.iter()
		.find(|input| input.kind == "public_value")
		.expect("the collapsed claim's value pair is published");
	filler[published_value.wire] = Word(filler[published_value.wire].0 ^ 1);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect_err("a corrupted published collapsed value must fail its pin");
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
		for (slot, policy) in [PublicValuePolicy::Constrain, PublicValuePolicy::Collect]
			.into_iter()
			.enumerate()
		{
			let recorder = AggregationRecorder::new();
			let claim = record_leaf(&zk, &recorder, &statement, policy);
			// Vacuity guard: under Collect the wiring claim must really have been kept —
			// a fixture that never reached the collection would measure nothing.
			match policy {
				PublicValuePolicy::Collect => {
					assert!(claim.as_ref().is_some_and(|c| c.collected.is_some()))
				}
				_ => assert!(claim.is_none()),
			}
			drop(claim);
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
		let dy =
			rows[j].1[which].n_bmul_constraints as f64 - rows[i].1[which].n_bmul_constraints as f64;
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

/// The deployment-facing dischargers take pinned systems; these were built in this process.
fn pin<'a>(
	groups: &[(&'a ConstraintSystem, InoutSegment)],
) -> Vec<(PinnedConstraintSystem<'a>, InoutSegment)> {
	groups
		.iter()
		.map(|&(cs, inout)| (PinnedConstraintSystem::in_process(cs), inout))
		.collect()
}
