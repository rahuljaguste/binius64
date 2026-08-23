// Copyright 2026 The Binius Developers

//! A real post-quantum transaction, proved and aggregated end to end.
//!
//! Every other measurement in this crate runs on a placeholder inner circuit — four AND gates,
//! three orders of magnitude below the point where the aggregation policies cross. This runs the
//! whole pipeline on a transaction a post-quantum chain would actually carry: an XMSS signature
//! verified against a message and epoch, with signatures generated for real rather than stubbed.
//!
//! Client proves and ZK-wraps each transaction, the aggregator records the verification of both,
//! replays them against the real proof bytes, batches the two inner-monster claims into one
//! collapsed claim, proves the aggregate, and verifies it. Nothing is skipped and nothing stands
//! in: if this passes, the deployable configuration works on a real workload.
//!
//! `Collect` is the policy, measured: on this circuit it saves 10% of the aggregate against
//! `Constrain`, and the margin grows with transaction complexity (`real_circuit_policy.rs`).
//!
//! Run with `--release --nocapture`.

use std::time::Instant;

use binius_circuits::hash_based_sig::{
	MESSAGE_LEN, Message,
	aggregate::{MultiSigWires, circuit_xmss_multisig},
	xmss::{XmssPublicKey, XmssSignature, generate_signature},
};
use binius_core::{
	constraint_system::{InoutSegment, ValueVec},
	word::Word,
};
use binius_field::arch::OptimalPackedB128;
use binius_frontend::{CircuitBuilder, CircuitStat};
use binius_hash::Blake3HashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::{
	Prover, delegated_batch::prove_batched_discharge, protocols::shift::build_key_collection,
	zk_config::ZKProver,
};
use binius_recursion::{
	AggregationRecorder, Recorded, WitnessFillerChannel, ZKWrappedBuilderChannel,
	batch::{claim_elems_flat, record_batched_discharge, replay_batched_discharge},
	merkle_gadget::Blake3Merkle,
};
use binius_spartan_verifier::wrapper::ZKWrappedVerifierChannel;
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
	Verifier,
	config::{B128, StdChallenger},
	delegated_batch::{ClaimsBound, DelegatedClaim},
	protocols::shift::MonsterEvalLayout,
	zk_config::ZKVerifier,
};
use rand::{Rng, SeedableRng, rngs::StdRng};

const LOG_INV_RATE: usize = 2;
const EPOCH: u32 = 42;
/// Transactions in the block. Two is enough to exercise batching; the aggregate is ~10M
/// constraints at this size, so more is a longer test rather than a different one.
const K: usize = 2;

struct Leaf {
	witness: ValueVec,
	proof: Vec<u8>,
}

fn ms(d: std::time::Duration) -> f64 {
	d.as_secs_f64() * 1000.0
}

#[test]
fn a_real_xmss_transaction_aggregates_and_verifies() {
	println!("\nXMSS transaction, {K} per block, end to end\n");

	// One circuit shape for the block; each transaction is a different message and key.
	let builder = CircuitBuilder::new();
	let wires = MultiSigWires::new(&builder, 1);
	circuit_xmss_multisig(&builder, &wires);
	let circuit = builder.build();
	let stat = CircuitStat::collect(&circuit);
	println!(
		"  transaction circuit: {} AND, {} BMUL, {} ZERO (sum {})",
		stat.n_and_constraints,
		stat.n_bmul_constraints,
		stat.n_zero_constraints,
		stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints,
	);

	let inner_cs = circuit.constraint_system().clone();
	let zk = ZKVerifier::<Blake3HashSuite>::setup(inner_cs.clone(), LOG_INV_RATE).unwrap();
	let zk_prover = ZKProver::<OptimalPackedB128, Blake3HashSuite>::setup(&zk).unwrap();

	// --- client: a real signature per transaction, proved and ZK-wrapped ---
	let t = Instant::now();
	let mut leaves = Vec::with_capacity(K);
	for i in 0..K {
		let mut rng = StdRng::seed_from_u64(1000 + i as u64);
		let mut message: Message = [0u8; MESSAGE_LEN];
		rng.fill_bytes(&mut message);
		let signature: (XmssPublicKey, XmssSignature) =
			generate_signature(&mut rng, &message, EPOCH);

		let mut filler = circuit.new_witness_filler();
		wires.populate(&mut filler, &message, EPOCH, std::slice::from_ref(&signature));
		circuit
			.populate_wire_witness(&mut filler)
			.expect("an honest signature must satisfy the circuit");
		let witness = filler.into_value_vec();

		let mut transcript = ProverTranscript::new(StdChallenger::default());
		zk_prover
			.prove(&witness, StdRng::seed_from_u64(2000 + i as u64), &mut transcript)
			.unwrap();
		let proof = transcript.finalize();

		// Each leaf verifies on its own, or the aggregate below proves nothing about it.
		let mut check = VerifierTranscript::new(StdChallenger::default(), proof.clone());
		zk.verify(witness.inout(), &mut check).unwrap();
		check.finalize().unwrap();

		leaves.push(Leaf { witness, proof });
	}
	let client = t.elapsed();
	println!(
		"  client   sign+prove+wrap {K} tx: {:>8.0} ms  ({:.0} ms/tx, {} proof bytes each)",
		ms(client),
		ms(client) / K as f64,
		leaves[0].proof.len(),
	);

	// --- aggregator: record the block's verifications under Collect ---
	let t = Instant::now();
	let recorder = AggregationRecorder::new();
	let mut claim_wires = Vec::new();
	for leaf in &leaves {
		let channel = recorder.channel();
		let basefold = zk.basefold_compiler().create_channel(channel);
		let mut wrapped =
			ZKWrappedBuilderChannel::new(basefold, zk.outer_iop_verifier(), zk.outer_layout_arc())
				.unwrap();
		let inout = wrapped.observe_words(leaf.witness.inout());
		let claim = zk
			.inner_iop_verifier()
			.verify(&inout, &mut wrapped)
			.unwrap();
		claim_wires.push(wrapped.claim_wires(&claim));
		drop(claim);
		drop(inout);
		let _ = wrapped.finish().unwrap();
	}
	{
		let mut discharge = recorder.discharge_channel(claim_wires.len());
		record_batched_discharge(&mut discharge, &inner_cs, InoutSegment::Public, &claim_wires)
			.unwrap();
	}
	drop(claim_wires);
	let recorded: Recorded = recorder.build();
	let record = t.elapsed();
	let agg_stat = CircuitStat::collect(&recorded.circuit);
	let agg_constraints =
		agg_stat.n_and_constraints + agg_stat.n_bmul_constraints + agg_stat.n_zero_constraints;
	println!("  record   {:>8.0} ms   -> {agg_constraints} constraints", ms(record));

	// --- replay the real proofs, then the block's own batch proof ---
	let t = Instant::now();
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
		let basefold = zk.basefold_compiler().create_channel(filler_channel);
		let mut wrapped =
			ZKWrappedVerifierChannel::new(basefold, zk.outer_iop_verifier(), zk.outer_layout_arc())
				.unwrap();
		let inout = wrapped.observe_words(leaf.witness.inout());
		let claim = zk
			.inner_iop_verifier()
			.verify(&inout, &mut wrapped)
			.unwrap();
		let public_value = |elem| {
			wrapped
				.public_value(elem)
				.expect("a public claim and its inputs are public wires")
		};
		claims.push((
			claim.inputs.iter().map(public_value).collect::<Vec<_>>(),
			public_value(&claim.claimed),
		));
		let fc = wrapped.finish().unwrap();
		remaining = fc.into_remaining();
		transcript.finalize().unwrap();
	}
	{
		let layout = MonsterEvalLayout::for_constraint_system(&inner_cs, InoutSegment::Public);
		let parsed: Vec<DelegatedClaim<B128>> = claims
			.iter()
			.map(|(inputs, value)| {
				let mut elems = inputs.clone();
				elems.push(*value);
				DelegatedClaim::parse(&layout, &elems).expect("a collected claim fits its layout")
			})
			.collect();
		let key_collection = build_key_collection(&inner_cs, InoutSegment::Public);
		let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
		prover_transcript
			.observe()
			.write_scalar_slice(&claim_elems_flat(&claims));
		prove_batched_discharge(
			&inner_cs,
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
			replay_batched_discharge(filler_channel, &inner_cs, InoutSegment::Public, &claims)
				.unwrap();
		remaining = channel.into_remaining();
	}
	assert!(remaining.is_empty(), "{} recorded wires went unfilled", remaining.len());
	let replay = t.elapsed();
	println!("  replay   {:>8.0} ms", ms(replay));

	let t = Instant::now();
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("honest transactions must satisfy the block circuit");
	let agg_witness = filler.into_value_vec();
	let populate = t.elapsed();
	println!("  populate {:>8.0} ms", ms(populate));

	// --- prove the block, and verify it as a chain would ---
	let t = Instant::now();
	let verifier = Verifier::<Blake3HashSuite>::setup(
		recorded.circuit.constraint_system().clone(),
		LOG_INV_RATE,
	)
	.unwrap();
	let prover = Prover::<OptimalPackedB128, Blake3HashSuite>::setup(verifier.clone()).unwrap();
	let setup = t.elapsed();
	println!("  setup    {:>8.0} ms", ms(setup));

	let t = Instant::now();
	let mut transcript = ProverTranscript::new(StdChallenger::default());
	prover.prove(&agg_witness, &mut transcript).unwrap();
	let block_proof = transcript.finalize();
	let prove = t.elapsed();
	println!("  PROVE    {:>8.0} ms   -> {} block proof bytes", ms(prove), block_proof.len());

	let t = Instant::now();
	let mut check = VerifierTranscript::new(StdChallenger::default(), block_proof.clone());
	verifier
		.verify(agg_witness.inout(), &mut check)
		.expect("the block proof must verify");
	check.finalize().unwrap();
	let verify = t.elapsed();
	println!("  verify   {:>8.2} ms", ms(verify));

	// A block proof that verifies for a statement it does not describe would be the whole point
	// missed, so move one word of it.
	let mut tampered = agg_witness.inout().to_vec();
	tampered[0] = Word(tampered[0].0 ^ 1);
	let mut check = VerifierTranscript::new(StdChallenger::default(), block_proof);
	assert!(
		verifier.verify(&tampered, &mut check).is_err(),
		"the block proof must not verify against a statement it was not proved for"
	);

	let total = record + replay + populate + setup + prove;
	println!(
		"\n  aggregator {:.0} ms for {K} tx = {:.0} ms/tx; record+setup {:.0} ms of it is cacheable",
		ms(total),
		ms(total) / K as f64,
		ms(record + setup),
	);
	println!(
		"  steady state, template cached: {:.0} ms/tx",
		ms(replay + populate + prove) / K as f64
	);
}
