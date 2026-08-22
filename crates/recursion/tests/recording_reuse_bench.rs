// Copyright 2026 The Binius Developers

//! Recording reuse: the 16x that costs no cryptography.
//!
//! The phase benchmark showed 94% of the aggregator's wall clock goes to `record` and `setup`, both
//! of which depend on the circuit SHAPE rather than on any leaf's values. That is the same property
//! `one_recording_serves_a_different_statement` pins for soundness — the recorded circuit verifies
//! a *statement shape*, not one statement — and it means a production aggregator records once per
//! batch template and reuses it for every batch thereafter.
//!
//! This measures the steady state that follows: one recording, one prover setup, then several
//! batches of fresh leaves pushed through it. The first batch pays for the template; the rest pay
//! only replay + populate + prove.
//!
//! Run with `--release --nocapture`.

use std::time::Instant;

use binius_core::{constraint_system::ValueVec, word::Word};
use binius_field::arch::OptimalPackedB128;
use binius_frontend::{Circuit, CircuitBuilder, CircuitStat, Wire};
use binius_hash::Blake3HashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::{Prover, zk_config::ZKProver};
use binius_recursion::{
	AggregationRecorder, Recorded, WitnessFillerChannel, ZKWrappedBuilderChannel,
	merkle_gadget::Blake3Merkle,
};
use binius_spartan_verifier::wrapper::ZKWrappedVerifierChannel;
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{Verifier, config::StdChallenger, zk_config::ZKVerifier};
use rand::{SeedableRng, rngs::StdRng};

/// Rate 2, not 1: measured 1.37x fewer constraints in the recorded leaf (9,820,589 -> 7,155,330),
/// a 22% smaller leaf proof, and half the recording time, for 26% more client proving. Security is
/// unchanged — `calculate_n_test_queries` trades redundancy against query count to hold 96 bits.
/// See `rate_probe.rs`.
const LOG_INV_RATE: usize = 2;
const N_INOUT: usize = 4;
/// How many batches to push through the one recording.
const N_BATCHES: usize = 4;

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

struct Leaf {
	witness: ValueVec,
	proof: Vec<u8>,
}

fn ms(d: std::time::Duration) -> f64 {
	d.as_secs_f64() * 1000.0
}

/// What profile this binary was built with.
///
/// The header used to say "release profile" as a constant string, which is a lie whenever someone
/// runs the bench without `--release` — and the numbers differ by about sevenfold, so it is the
/// kind of lie that gets quoted. `debug_assertions` is off in release and on otherwise.
const fn profile() -> &'static str {
	if cfg!(debug_assertions) {
		"DEBUG profile — NOT a throughput figure, rebuild with --release"
	} else {
		"release profile"
	}
}

#[test]
fn one_recording_serves_many_batches() {
	println!("\nRecording reuse — {}\n", profile());
	let (circuit, wires) = inner_circuit();
	let zk =
		ZKVerifier::<Blake3HashSuite>::setup(circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	let zk_prover = ZKProver::<OptimalPackedB128, Blake3HashSuite>::setup(&zk).unwrap();

	// --- one-time: the template. Paid once per batch shape, not per batch. ---
	let t = Instant::now();
	let recorder = AggregationRecorder::new();
	{
		// A placeholder statement: the recording must not depend on it, which is the whole premise.
		let channel = recorder.channel();
		let basefold = zk.basefold_compiler().create_channel(channel);
		let mut wrapped =
			ZKWrappedBuilderChannel::new(basefold, zk.outer_iop_verifier(), zk.outer_layout_arc())
				.unwrap();
		let inout = wrapped.observe_words(&[Word::ZERO; N_INOUT]);
		let claim = zk
			.inner_iop_verifier()
			.verify(&inout, &mut wrapped)
			.unwrap();
		wrapped.check_claim_in_gates(claim);
		drop(inout);
		let _ = wrapped.finish().unwrap();
	}
	let recorded: Recorded = recorder.build();
	let record = t.elapsed();

	let t = Instant::now();
	let verifier = Verifier::<Blake3HashSuite>::setup(
		recorded.circuit.constraint_system().clone(),
		LOG_INV_RATE,
	)
	.unwrap();
	let prover = Prover::<OptimalPackedB128, Blake3HashSuite>::setup(verifier.clone()).unwrap();
	let setup = t.elapsed();

	let stat = CircuitStat::collect(&recorded.circuit);
	let constraints = stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints;
	println!(
		"ONE-TIME (per batch template): record {:.0} ms + setup {:.0} ms = {:.0} ms, {constraints} constraints",
		ms(record),
		ms(setup),
		ms(record + setup),
	);
	println!("  recorded against an all-zero placeholder — no real statement was involved\n");

	// --- steady state: fresh leaves through the same recording ---
	let mut steady = std::time::Duration::ZERO;
	for batch in 0..N_BATCHES {
		// A genuinely different leaf each time: different statement, different proof.
		let word = Word::from_u64(0xa5a5_0000_0000_0000 ^ (batch as u64 + 1));
		let witness = {
			let mut filler = circuit.new_witness_filler();
			for &[a, b, out] in &wires {
				filler[a] = word;
				filler[b] = Word::ALL_ONE;
				filler[out] = word;
			}
			circuit.populate_wire_witness(&mut filler).unwrap();
			filler.into_value_vec()
		};
		let mut pt = ProverTranscript::new(StdChallenger::default());
		zk_prover
			.prove(&witness, StdRng::seed_from_u64(200 + batch as u64), &mut pt)
			.unwrap();
		let leaf = Leaf {
			witness,
			proof: pt.finalize(),
		};

		let t = Instant::now();
		let mut filler = recorded.circuit.new_witness_filler();
		{
			let mut transcript =
				VerifierTranscript::new(StdChallenger::default(), leaf.proof.clone());
			let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
				&mut transcript,
				&mut filler,
				recorded.inputs.clone(),
			);
			let basefold = zk.basefold_compiler().create_channel(filler_channel);
			let mut wrapped = ZKWrappedVerifierChannel::new(
				basefold,
				zk.outer_iop_verifier(),
				zk.outer_layout_arc(),
			)
			.unwrap();
			let inout = wrapped.observe_words(leaf.witness.inout());
			let claim = zk
				.inner_iop_verifier()
				.verify(&inout, &mut wrapped)
				.unwrap();
			// The native discharge, exactly as `ZKVerifier::verify` performs it.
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
			let fc = wrapped.finish().unwrap();
			assert!(fc.into_remaining().is_empty());
			transcript.finalize().unwrap();
		}
		let replay = t.elapsed();

		let t = Instant::now();
		recorded
			.circuit
			.populate_wire_witness(&mut filler)
			.expect("the cached recording must be satisfied by a statement it never saw");
		let agg_witness = filler.into_value_vec();
		let populate = t.elapsed();

		let t = Instant::now();
		let mut pt = ProverTranscript::new(StdChallenger::default());
		prover.prove(&agg_witness, &mut pt).unwrap();
		let proof = pt.finalize();
		let prove = t.elapsed();

		// It must actually verify, or the reuse is meaningless.
		let mut check = VerifierTranscript::new(StdChallenger::default(), proof.clone());
		verifier.verify(agg_witness.inout(), &mut check).unwrap();
		check.finalize().unwrap();

		let per_tx = replay + populate + prove;
		steady += per_tx;
		println!(
			"batch {batch}: replay {:>6.0} ms  populate {:>6.0} ms  prove {:>7.0} ms  = {:>7.0} ms/tx",
			ms(replay),
			ms(populate),
			ms(prove),
			ms(per_tx),
		);
	}

	let mean = ms(steady) / N_BATCHES as f64;
	println!("\nSTEADY STATE: {:.0} ms/tx over {N_BATCHES} batches", mean);
	println!(
		"  first batch including the template would be {:.0} ms; amortised over N batches -> {:.0} ms",
		ms(record + setup) + mean,
		mean,
	);
	println!(
		"  speedup vs paying the template every time: {:.1}x",
		(ms(record + setup) + mean) / mean,
	);
}
