// Copyright 2026 The Binius Developers

//! Cost of `log_inv_rate` — a parameter change, not a port.
//!
//! FRI's query count falls as the rate does: 232 queries at rate 1, 142 at rate 2, 116 at rate 3
//! for the same security level. Every query is a Merkle opening the recursion circuit has to verify
//! in-circuit, and Merkle openings are ~71% of a recorded leaf — so fewer queries is a direct
//! reduction in the aggregator's dominant cost, obtained by changing a number.
//!
//! It is a trade, not a free win. A lower rate means a longer codeword, so the LEAF's own prover
//! commits to more data and its proof carries more of it. This measures both sides: what the
//! aggregator saves, and what the client and the proof pay.
//!
//! Run with `--release --nocapture`.

use std::time::Instant;

use binius_core::word::Word;
use binius_field::arch::OptimalPackedB128;
use binius_frontend::{Circuit, CircuitBuilder, CircuitStat, Wire};
use binius_hash::Blake3HashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::zk_config::ZKProver;
use binius_recursion::{AggregationRecorder, Recorded, ZKWrappedBuilderChannel};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{config::StdChallenger, zk_config::ZKVerifier};
use rand::{SeedableRng, rngs::StdRng};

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
fn recorded_leaf_cost_by_rate() {
	println!("\nlog_inv_rate: what the aggregator saves vs what the client pays\n");
	let (circuit, wires) = inner_circuit();

	let mut baseline = 0usize;
	for rate in [1usize, 2, 3] {
		let zk =
			match ZKVerifier::<Blake3HashSuite>::setup(circuit.constraint_system().clone(), rate) {
				Ok(zk) => zk,
				Err(e) => {
					println!("rate {rate}: setup refused — {e:?}");
					continue;
				}
			};
		let prover = ZKProver::<OptimalPackedB128, Blake3HashSuite>::setup(&zk).unwrap();

		// Client side: prove and ZK-wrap one leaf.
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
		let t = Instant::now();
		let mut pt = ProverTranscript::new(StdChallenger::default());
		prover
			.prove(&witness, StdRng::seed_from_u64(9), &mut pt)
			.unwrap();
		let proof = pt.finalize();
		let client = t.elapsed();
		{
			let mut check = VerifierTranscript::new(StdChallenger::default(), proof.clone());
			zk.verify(witness.inout(), &mut check).unwrap();
			check.finalize().unwrap();
		}

		// Aggregator side: record that verification. Recording alone needs no proof, but we have
		// one, and its size is half the trade being measured.
		let t = Instant::now();
		let recorder = AggregationRecorder::new();
		{
			let channel = recorder.channel();
			let basefold = zk.basefold_compiler().create_channel(channel);
			let mut wrapped = ZKWrappedBuilderChannel::new(
				basefold,
				zk.outer_iop_verifier(),
				zk.outer_layout_arc(),
			)
			.unwrap();
			let inout = wrapped.observe_words(witness.inout());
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

		let stat = CircuitStat::collect(&recorded.circuit);
		let constraints =
			stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints;
		if rate == 1 {
			baseline = constraints;
		}
		println!(
			"rate {rate}: leaf {constraints:>9} constraints ({:>9} AND)   client {:>6.0} ms   \
			 proof {:>7} B   record {:>6.0} s{}",
			stat.n_and_constraints,
			client.as_secs_f64() * 1000.0,
			proof.len(),
			record.as_secs_f64(),
			if baseline > 0 && rate > 1 {
				format!("   -> {:.2}x smaller", baseline as f64 / constraints as f64)
			} else {
				String::new()
			},
		);
	}
	println!(
		"\n  The aggregator's cost is the leaf constraint count; the client pays proving time and\n  \
		 the proof carries the bytes. Pick the rate where the aggregator's saving is worth both."
	);
}
