// Copyright 2026 The Binius Developers

//! Feasibility spike: can a level-1 circuit that verifies a ZK leaf be PROVED?
//!
//! `two_level_chain` already builds a real two-level chain, but with a plain CRC-64 leaf at the
//! bottom. Putting a ZK-wrapped leaf there instead makes level 1 an order of magnitude larger —
//! roughly ten million constraints rather than the tens of thousands a CRC-64 recursion circuit
//! needs — because verifying a ZK leaf means verifying a whole Iron Spartan proof in circuit.
//!
//! Level 2 is only interesting if level 1 can be proved at all. That is what this measures: record
//! a ZK leaf's verification, fill its witness, then set up a prover over the recorded circuit and
//! prove it. Nothing here is a soundness claim; it is a cost and feasibility probe, and the
//! numbers it prints are what decide whether ZK leaves can sit under a recursion chain on this
//! hardware.

use binius_core::{
	constraint_system::{InoutSegment, ValueVec},
	word::Word,
};
use binius_field::arch::OptimalPackedB128;
use binius_frontend::{Circuit, CircuitBuilder, CircuitStat, Wire};
use binius_hash::Blake3HashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::{Prover, zk_config::ZKProver};
use binius_recursion::{
	AggregationRecorder, Binius64BuilderChannel, Recorded, WitnessFillerChannel,
	ZKWrappedBuilderChannel, merkle_gadget::Blake3Merkle,
};
use binius_spartan_verifier::wrapper::ZKWrappedVerifierChannel;
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
	Verifier,
	config::StdChallenger,
	delegated_claim::{Error as DischargeError, claim_words, discharge_all},
	deployment::PinnedConstraintSystem,
	zk_config::ZKVerifier,
};
use rand::{SeedableRng, rngs::StdRng};

/// Rate 2, not 1: measured 1.37x fewer constraints in the recorded leaf (9,820,589 -> 7,155,330),
/// a 22% smaller leaf proof, and half the recording time, for 26% more client proving. Security is
/// unchanged — `calculate_n_test_queries` trades redundancy against query count to hold 96 bits.
/// See `rate_probe.rs`.
const LOG_INV_RATE: usize = 2;
const N_INOUT: usize = 4;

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

#[test]
fn level_one_over_a_zk_leaf_can_be_proved() {
	// --- level 0: a ZK leaf ---
	let (circuit, wires) = inner_circuit();
	let zk =
		ZKVerifier::<Blake3HashSuite>::setup(circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	let zk_prover = ZKProver::<OptimalPackedB128, Blake3HashSuite>::setup(&zk).unwrap();

	let witness = {
		let mut filler = circuit.new_witness_filler();
		for &[a, b, out] in &wires {
			filler[a] = Word::from_u64(0x0f0f_0f0f_0f0f_0f0f);
			filler[b] = Word::ALL_ONE;
			filler[out] = Word::from_u64(0x0f0f_0f0f_0f0f_0f0f);
		}
		circuit.populate_wire_witness(&mut filler).unwrap();
		filler.into_value_vec()
	};

	let mut transcript = ProverTranscript::new(StdChallenger::default());
	zk_prover
		.prove(&witness, StdRng::seed_from_u64(7), &mut transcript)
		.unwrap();
	let leaf_proof = transcript.finalize();
	{
		let mut check = VerifierTranscript::new(StdChallenger::default(), leaf_proof.clone());
		zk.verify(witness.inout(), &mut check).unwrap();
		check.finalize().unwrap();
	}

	// --- level 1: record that ZK verification as a circuit ---
	let recorder = AggregationRecorder::new();
	{
		let channel = recorder.channel();
		let basefold = zk.basefold_compiler().create_channel(channel);
		let mut wrapped =
			ZKWrappedBuilderChannel::new(basefold, zk.outer_iop_verifier(), zk.outer_layout_arc())
				.unwrap();
		let inout = wrapped.observe_words(witness.inout());
		let claim = zk
			.inner_iop_verifier()
			.verify(&inout, &mut wrapped)
			.unwrap();
		// Discharged in recorded gates: level 1 is the sound-but-inner-proportional shape whose
		// cost this spike measures.
		wrapped.check_claim_in_gates(claim);
		drop(inout);
		let _ = wrapped.finish().unwrap();
	}
	let recorded: Recorded = recorder.build();
	let stat = CircuitStat::collect(&recorded.circuit);
	let constraints = stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints;
	println!(
		"LEVEL 1 (verifies a ZK leaf): {} gates, {} AND, {} BMUL, {} ZERO (sum {}), {} inout",
		stat.n_gates,
		stat.n_and_constraints,
		stat.n_bmul_constraints,
		stat.n_zero_constraints,
		constraints,
		recorded.circuit.constraint_system().n_inout,
	);

	// Fill it by replaying the same verification over the real transcript.
	let mut filler = recorded.circuit.new_witness_filler();
	{
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), leaf_proof);
		let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
			&mut transcript,
			&mut filler,
			recorded.inputs.clone(),
		);
		let basefold = zk.basefold_compiler().create_channel(filler_channel);
		let mut wrapped =
			ZKWrappedVerifierChannel::new(basefold, zk.outer_iop_verifier(), zk.outer_layout_arc())
				.unwrap();
		let inout = wrapped.observe_words(witness.inout());
		let claim = zk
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
		assert!(
			filler_channel.into_remaining().is_empty(),
			"the replay must consume exactly what the recording laid down"
		);
		transcript.finalize().unwrap();
	}
	let level_1_witness: ValueVec = {
		recorded.circuit.populate_wire_witness(&mut filler).unwrap();
		filler.into_value_vec()
	};
	println!("LEVEL 1 witness populated");

	// --- the question: can that circuit be proved? ---
	let verifier_1 = Verifier::<Blake3HashSuite>::setup(
		recorded.circuit.constraint_system().clone(),
		LOG_INV_RATE,
	)
	.unwrap();
	println!("LEVEL 1 verifier set up");
	let prover_1 = Prover::<OptimalPackedB128, Blake3HashSuite>::setup(verifier_1.clone()).unwrap();
	println!("LEVEL 1 prover set up");

	let mut transcript_1 = ProverTranscript::new(StdChallenger::default());
	prover_1.prove(&level_1_witness, &mut transcript_1).unwrap();
	let proof_1 = transcript_1.finalize();
	println!("LEVEL 1 PROVED: {} proof bytes", proof_1.len());

	let t_v1 = std::time::Instant::now();
	let mut check = VerifierTranscript::new(StdChallenger::default(), proof_1.clone());
	verifier_1
		.verify(level_1_witness.inout(), &mut check)
		.unwrap();
	check.finalize().unwrap();
	let verify_1 = t_v1.elapsed();
	println!(
		"LEVEL 1 VERIFY: {:.1} ms ({} inout)",
		verify_1.as_secs_f64() * 1000.0,
		level_1_witness.inout().len()
	);

	// --- level 2: verify the level-1 proof in circuit ---
	//
	// Level 1's proof is a plain Binius64 proof, so this is the ordinary recursion path — the same
	// one `recursion_end_to_end` exercises — not the wrapped channel. Only the leaves are ZK.
	//
	// It must DELEGATE. Constraining the monster here would evaluate it over the level-1 system,
	// which is linear in that system's 9.8M constraints at roughly 7.7 BMUL each: some 76M BMUL
	// for the monster alone. Delegation is what makes a second level possible at all, which is the
	// property this half of the spike is really testing.
	let builder_channel = Binius64BuilderChannel::<Blake3Merkle>::new();
	let mut channel_2 = verifier_1
		.iop_compiler()
		.as_basefold()
		.expect("the recursion path opens with BaseFold")
		.create_channel(builder_channel);
	let inout_2 = channel_2.observe_words(level_1_witness.inout());
	let claim_2 = verifier_1
		.iop_verifier()
		.verify(&inout_2, &mut channel_2)
		.expect("the symbolic run records rather than checks");
	let recorded_2: Recorded = {
		let mut inner = channel_2.finish().unwrap();
		inner.publish_claim(&claim_2.inputs, &claim_2.claimed);
		drop(claim_2);
		inner.build()
	};

	let stat_2 = CircuitStat::collect(&recorded_2.circuit);
	let constraints_2 =
		stat_2.n_and_constraints + stat_2.n_bmul_constraints + stat_2.n_zero_constraints;
	println!(
		"LEVEL 2 (verifies the level-1 proof): {} gates, {} AND, {} BMUL, {} ZERO (sum {}), {} inout",
		stat_2.n_gates,
		stat_2.n_and_constraints,
		stat_2.n_bmul_constraints,
		stat_2.n_zero_constraints,
		constraints_2,
		recorded_2.circuit.constraint_system().n_inout,
	);

	// Delegation is what keeps level 2 from growing with level 1's size. If the claim were
	// constrained instead, the monster alone would dominate everything measured above.
	let claim_wires = recorded_2
		.inputs
		.iter()
		.filter(|i| i.kind == "public_value" || i.kind == "public_value_input")
		.count();
	assert!(
		claim_wires > 0,
		"level 2 must delegate: a constrained monster over a 9.8M-constraint system is the \
		 blow-up this level exists to avoid"
	);

	let mut filler_2 = recorded_2.circuit.new_witness_filler();
	{
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof_1);
		let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
			&mut transcript,
			&mut filler_2,
			recorded_2.inputs.clone(),
		);
		let mut channel = verifier_1
			.iop_compiler()
			.as_basefold()
			.expect("the recursion path opens with BaseFold")
			.create_channel(filler_channel);
		let inout = channel.observe_words(level_1_witness.inout());
		let claim = verifier_1
			.iop_verifier()
			.verify(&inout, &mut channel)
			.unwrap();
		let mut filler_channel = channel.finish().unwrap();
		filler_channel.fill_published_claim(&claim.inputs, claim.claimed);
		assert!(
			filler_channel.into_remaining().is_empty(),
			"the level-2 replay must consume exactly what the level-2 recording laid down"
		);
		transcript.finalize().unwrap();
	}
	recorded_2
		.circuit
		.populate_wire_witness(&mut filler_2)
		.expect("the level-2 circuit must be satisfied by the level-1 proof's replay");
	println!(
		"LEVEL 2 SATISFIED: a circuit verifying a proof that verifies a ZK leaf. \
		 level 1 {constraints} constraints -> level 2 {constraints_2} constraints"
	);

	// --- close the loop: prove level 2, then discharge what it delegated ---
	let level_2_witness: ValueVec = filler_2.into_value_vec();
	let verifier_2 = Verifier::<Blake3HashSuite>::setup(
		recorded_2.circuit.constraint_system().clone(),
		LOG_INV_RATE,
	)
	.unwrap();
	let prover_2 = Prover::<OptimalPackedB128, Blake3HashSuite>::setup(verifier_2.clone()).unwrap();
	let mut transcript_2 = ProverTranscript::new(StdChallenger::default());
	prover_2.prove(&level_2_witness, &mut transcript_2).unwrap();
	let proof_2 = transcript_2.finalize();
	let t_v2 = std::time::Instant::now();
	let mut check_2 = VerifierTranscript::new(StdChallenger::default(), proof_2.clone());
	verifier_2
		.verify(level_2_witness.inout(), &mut check_2)
		.unwrap();
	check_2.finalize().unwrap();
	let verify_2 = t_v2.elapsed();
	println!("LEVEL 2 PROVED: {} proof bytes", proof_2.len());
	// The question piece 3 turns on: does verification stay flat with DEPTH, the way proof size
	// does? Width is already known to cost — verify went 1,228 ms at k=1 to 4,051 ms at k=2.
	println!(
		"LEVEL 2 VERIFY: {:.1} ms ({} inout) vs level 1 {:.1} ms ({} inout)",
		verify_2.as_secs_f64() * 1000.0,
		level_2_witness.inout().len(),
		verify_1.as_secs_f64() * 1000.0,
		level_1_witness.inout().len(),
	);

	// A satisfied delegating circuit is not yet a sound one: level 2 took the monster as a free
	// wire and published a claim instead of constraining it. Nothing above has checked that claim
	// yet, so until this discharge runs, level 2 proves only that SOME value sat on that wire.
	let level_1_cs = verifier_1.constraint_system();
	let public_2 = level_2_witness.inout();
	let n_statement_2 = level_1_witness.inout().len();
	assert_eq!(
		discharge_all(
			PinnedConstraintSystem::in_process(level_1_cs),
			InoutSegment::Public,
			public_2,
			n_statement_2
		),
		Ok(1),
		"the claim level 2 published must be the evaluation it says it is"
	);

	// Two forgeries the discharge must refuse. Both are past the first gate by construction: the
	// level-2 proof itself is untouched and still verifies: only the claim is wrong.
	let mut tampered = public_2.to_vec();
	let value_lo = tampered.len() - 2;
	tampered[value_lo] = Word(tampered[value_lo].0 ^ 1);
	assert_eq!(
		discharge_all(
			PinnedConstraintSystem::in_process(level_1_cs),
			InoutSegment::Public,
			&tampered,
			n_statement_2
		),
		Err(DischargeError::Mismatch),
		"a claimed value that is not the evaluation must be rejected"
	);

	let mut moved = public_2.to_vec();
	let point_start = moved.len() - claim_words(level_1_cs, InoutSegment::Public);
	moved[point_start] = Word(moved[point_start].0 ^ 1);
	assert_eq!(
		discharge_all(
			PinnedConstraintSystem::in_process(level_1_cs),
			InoutSegment::Public,
			&moved,
			n_statement_2
		),
		Err(DischargeError::Mismatch),
		"an honest value claimed at a point it was not evaluated at must be rejected"
	);

	println!(
		"LEVEL 2 CLOSED: proved, and its delegated claim discharges natively \
		 (tampered value and moved point both refused)"
	);
}
