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

use binius_core::{constraint_system::ValueVec, word::Word};
use binius_field::arch::OptimalPackedB128;
use binius_frontend::{Circuit, CircuitBuilder, CircuitStat, Wire};
use binius_hash::StdHashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::{Prover, zk_config::ZKProver};
use binius_recursion::{
	AggregationRecorder, Recorded, WitnessFillerChannel, ZKWrappedBuilderChannel,
};
use binius_spartan_verifier::wrapper::ZKWrappedVerifierChannel;
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{Verifier, config::StdChallenger, zk_config::ZKVerifier};
use rand::{SeedableRng, rngs::StdRng};

const LOG_INV_RATE: usize = 1;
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
	let zk = ZKVerifier::<StdHashSuite>::setup(circuit.constraint_system().clone(), LOG_INV_RATE)
		.unwrap();
	let zk_prover = ZKProver::<OptimalPackedB128, StdHashSuite>::setup(&zk).unwrap();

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
		zk.inner_iop_verifier().verify(&inout, &mut wrapped).unwrap();
		drop(inout);
		let mut channel = wrapped.finish().unwrap();
		channel.discard_delegated_claims();
	}
	let recorded: Recorded = recorder.build();
	let stat = CircuitStat::collect(&recorded.circuit);
	let constraints =
		stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints;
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
		let mut transcript =
			VerifierTranscript::new(StdChallenger::default(), leaf_proof.clone());
		let filler_channel = WitnessFillerChannel::<_, StdChallenger, StdHashSuite>::new(
			&mut transcript,
			&mut filler,
			recorded.inputs.clone(),
		);
		let basefold = zk.basefold_compiler().create_channel(filler_channel);
		let mut wrapped =
			ZKWrappedVerifierChannel::new(basefold, zk.outer_iop_verifier(), zk.outer_layout_arc())
				.unwrap();
		let inout = wrapped.observe_words(witness.inout());
		zk.inner_iop_verifier().verify(&inout, &mut wrapped).unwrap();
		let mut filler_channel = wrapped.finish().unwrap();
		filler_channel.take_delegated_claims();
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
	let verifier_1 =
		Verifier::<StdHashSuite>::setup(recorded.circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	println!("LEVEL 1 verifier set up");
	let prover_1 = Prover::<OptimalPackedB128, StdHashSuite>::setup(verifier_1.clone()).unwrap();
	println!("LEVEL 1 prover set up");

	let mut transcript_1 = ProverTranscript::new(StdChallenger::default());
	prover_1.prove(&level_1_witness, &mut transcript_1).unwrap();
	let proof_1 = transcript_1.finalize();
	println!("LEVEL 1 PROVED: {} proof bytes", proof_1.len());

	let mut check = VerifierTranscript::new(StdChallenger::default(), proof_1.clone());
	verifier_1.verify(level_1_witness.inout(), &mut check).unwrap();
	check.finalize().unwrap();
	println!("LEVEL 1 proof verifies natively — a ZK leaf can sit under a recursion chain");
}
