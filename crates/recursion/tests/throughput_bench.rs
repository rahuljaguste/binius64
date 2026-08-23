// Copyright 2026 The Binius Developers

//! Throughput benchmark: where the wall clock actually goes, phase by phase.
//!
//! Every timing quoted so far bundled recording, replay, populate and proving into one figure on a
//! contended machine, which is useless for reasoning about transactions per second. This separates
//! them and scales the batch, so the numbers can be held against a target.
//!
//! Run with `--release --nocapture`. Numbers from a debug build are meaningless here.
//!
//! What this measures, and what it does not: the AGGREGATOR's pipeline, which is the throughput
//! bound, plus a client-side floor. It does not model parallelism across machines, and the
//! client-side figure is for a small inner circuit — a real transaction's proving time scales with
//! ITS circuit, whereas the aggregator's per-leaf cost does not.

use std::time::Instant;

use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment, ValueVec},
	word::Word,
};
use binius_field::arch::OptimalPackedB128;
use binius_frontend::{Circuit, CircuitBuilder, CircuitStat, Wire};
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

struct Leaf {
	witness: ValueVec,
	proof: Vec<u8>,
}

fn ms(d: std::time::Duration) -> f64 {
	d.as_secs_f64() * 1000.0
}

/// Which policy the inner monster claim is settled under.
///
/// This is the difference between measuring the path that exists to be cheap and the path that
/// exists to be simple, and every number this bench produced before today was the latter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Policy {
	/// The claim is evaluated in gates. Sound alone, and the reason the circuit does not nest.
	Constrain,
	/// The claim is kept and settled by the level's own batched discharge, which publishes one
	/// collapsed claim however many leaves went in. The deployable path.
	Collect,
}

/// One batch of `k` leaves, timed phase by phase.
fn bench_k(k: usize, policy: Policy) {
	println!("\n=== k = {k}, {policy:?} ===");
	let (circuit, wires) = inner_circuit();
	let zk =
		ZKVerifier::<Blake3HashSuite>::setup(circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	let zk_prover = ZKProver::<OptimalPackedB128, Blake3HashSuite>::setup(&zk).unwrap();

	// --- client side: prove + ZK-wrap one transaction ---
	// A floor, not a forecast: this inner circuit is tiny, and a real transaction's client time
	// scales with its own circuit. The aggregator's per-leaf cost below does not.
	let mut leaves = Vec::with_capacity(k);
	let t = Instant::now();
	for i in 0..k {
		let witness = {
			let mut filler = circuit.new_witness_filler();
			for &[a, b, out] in &wires {
				let w = Word::from_u64(0x0f0f_0f0f_0f0f_0f0f ^ (i as u64));
				filler[a] = w;
				filler[b] = Word::ALL_ONE;
				filler[out] = w;
			}
			circuit.populate_wire_witness(&mut filler).unwrap();
			filler.into_value_vec()
		};
		let mut transcript = ProverTranscript::new(StdChallenger::default());
		zk_prover
			.prove(&witness, StdRng::seed_from_u64(100 + i as u64), &mut transcript)
			.unwrap();
		leaves.push(Leaf {
			witness,
			proof: transcript.finalize(),
		});
	}
	let client = t.elapsed();
	println!(
		"  client   prove+ZK-wrap {k} leaf(s): {:>9.0} ms  ({:.0} ms/leaf)",
		ms(client),
		ms(client) / k as f64
	);

	// --- aggregator phase 1: record ---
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
		match policy {
			Policy::Constrain => wrapped.check_claim_in_gates(claim),
			Policy::Collect => {
				claim_wires.push(wrapped.claim_wires(&claim));
				drop(claim);
			}
		}
		drop(inout);
		let _ = wrapped.finish().unwrap();
	}
	if policy == Policy::Collect {
		// The level's own batched discharge over every collected claim, which is what stops the
		// public statement growing by one claim per leaf.
		let mut discharge = recorder.discharge_channel(claim_wires.len());
		record_batched_discharge(
			&mut discharge,
			circuit.constraint_system(),
			InoutSegment::Public,
			&claim_wires,
		)
		.unwrap();
	}
	drop(claim_wires);
	let recorded: Recorded = recorder.build();
	let record = t.elapsed();

	let stat = CircuitStat::collect(&recorded.circuit);
	let constraints = stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints;
	println!("  record   {:>9.0} ms   -> {constraints} constraints", ms(record));

	// --- aggregator phase 2: replay (fill the witness from the real transcripts) ---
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
		// The claim and its inputs are public wires, so the replay already holds their values.
		let public_value = |elem| {
			wrapped
				.public_value(elem)
				.expect("a public claim and its inputs are public wires")
		};
		match policy {
			// The native discharge, exactly as `ZKVerifier::verify` performs it.
			Policy::Constrain => binius_verifier::protocols::shift::WiringEvalClaim {
				inputs: claim.inputs.iter().map(public_value).collect(),
				claimed: public_value(&claim.claimed),
				eval_fn: claim.eval_fn,
			}
			.check_native()
			.unwrap(),
			// Handed to the level's own batch prover below instead.
			Policy::Collect => claims.push((
				claim.inputs.iter().map(public_value).collect::<Vec<_>>(),
				public_value(&claim.claimed),
			)),
		}
		let fc = wrapped.finish().unwrap();
		remaining = fc.into_remaining();
		transcript.finalize().unwrap();
	}
	if policy == Policy::Collect {
		// The batch proof the recorded discharge replays against. This is the aggregator's own
		// native proving work, on top of the leaves' replays.
		let inner_cs = circuit.constraint_system();
		let layout = MonsterEvalLayout::for_constraint_system(inner_cs, InoutSegment::Public);
		let parsed: Vec<DelegatedClaim<B128>> = claims
			.iter()
			.map(|(inputs, value)| {
				let mut elems = inputs.clone();
				elems.push(*value);
				DelegatedClaim::parse(&layout, &elems).expect("a collected claim fits its layout")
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
			replay_batched_discharge(filler_channel, inner_cs, InoutSegment::Public, &claims)
				.unwrap();
		remaining = channel.into_remaining();
	}
	assert!(remaining.is_empty());
	let replay = t.elapsed();
	println!("  replay   {:>9.0} ms", ms(replay));

	// --- aggregator phase 3: populate ---
	let t = Instant::now();
	recorded.circuit.populate_wire_witness(&mut filler).unwrap();
	let agg_witness = filler.into_value_vec();
	let populate = t.elapsed();
	println!("  populate {:>9.0} ms", ms(populate));

	// --- aggregator phase 4: setup + prove the aggregate ---
	let t = Instant::now();
	let verifier = Verifier::<Blake3HashSuite>::setup(
		recorded.circuit.constraint_system().clone(),
		LOG_INV_RATE,
	)
	.unwrap();
	let prover = Prover::<OptimalPackedB128, Blake3HashSuite>::setup(verifier.clone()).unwrap();
	let setup = t.elapsed();
	println!("  setup    {:>9.0} ms", ms(setup));

	let t = Instant::now();
	let mut transcript = ProverTranscript::new(StdChallenger::default());
	prover.prove(&agg_witness, &mut transcript).unwrap();
	let proof = transcript.finalize();
	let prove = t.elapsed();
	println!(
		"  PROVE    {:>9.0} ms   -> {} proof bytes   ({:.0} constraints/sec)",
		ms(prove),
		proof.len(),
		constraints as f64 / prove.as_secs_f64(),
	);

	// --- verification, the thing the chain actually does ---
	let t = Instant::now();
	let mut check = VerifierTranscript::new(StdChallenger::default(), proof);
	verifier.verify(agg_witness.inout(), &mut check).unwrap();
	check.finalize().unwrap();
	let verify = t.elapsed();
	// NOT constant in k, measured: 1,228 ms at k=1 and 4,051 ms at k=2. The aggregate's public
	// statement grows with the batch, and verification grows with it. What IS flat is the proof at
	// a given recursion LEVEL — so depth, not width, is what keeps a verifier cheap.
	println!("  verify   {:>9.2} ms   <- grows with k; see the note above", ms(verify));

	let aggregator = record + replay + populate + setup + prove;
	println!(
		"  TOTAL aggregator {:.0} ms for {k} tx = {:.0} ms/tx  ({:.2} tx/sec)",
		ms(aggregator),
		ms(aggregator) / k as f64,
		k as f64 / aggregator.as_secs_f64(),
	);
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
fn throughput() {
	println!("\nBinius64 aggregation throughput — {}", profile());
	println!("The aggregator pipeline is the bound; client proving parallelises across users.");
	for k in [1usize, 2, 4] {
		for policy in [Policy::Constrain, Policy::Collect] {
			bench_k(k, policy);
		}
	}
}

/// An inner circuit with `n_extra` additional private AND constraints and the SAME statement.
///
/// The sweep below needs one variable moving, and the recorded leaf's cost moves with two things:
/// the inner constraint count, which is what `Constrain`'s monster evaluation is proportional to,
/// and the inner statement width, which the outer system's shape follows. Growing the existing
/// `inner_circuit` would move both at once and the crossover would mean nothing.
///
/// So the statement stays at `N_INOUT` triples and the extra constraints are a private chain,
/// anchored by an assertion so nothing eliminates it as dead, with witness masks rather than
/// constants so nothing folds it either.
fn inner_circuit_sized(n_extra: usize) -> Circuit {
	let builder = CircuitBuilder::new();
	for _ in 0..N_INOUT {
		let a = builder.add_witness();
		let b = builder.add_witness();
		let out = builder.add_inout();
		builder.assert_eq("and", builder.band(a, b), out);
	}
	let head = builder.add_witness();
	let mut acc = head;
	for _ in 0..n_extra {
		let mask = builder.add_witness();
		acc = builder.band(acc, mask);
	}
	// With every mask all-ones the chain is the identity, so this holds; its purpose is to keep
	// the chain reachable, not to say anything.
	builder.assert_eq("chain", acc, head);
	builder.build()
}

/// Records `k` leaves under `policy` and returns the recorded circuit's constraint count.
///
/// Recording needs no proof — it is symbolic, and `observe_words` reads only the length of what it
/// is handed — so the sweep costs no client proving.
fn record_only(
	zk: &ZKVerifier<Blake3HashSuite>,
	inner_cs: &ConstraintSystem,
	k: usize,
	policy: Policy,
) -> usize {
	let recorder = AggregationRecorder::new();
	let mut claim_wires = Vec::new();
	for _ in 0..k {
		let channel = recorder.channel();
		let basefold = zk.basefold_compiler().create_channel(channel);
		let mut wrapped =
			ZKWrappedBuilderChannel::new(basefold, zk.outer_iop_verifier(), zk.outer_layout_arc())
				.unwrap();
		let inout = wrapped.observe_words(&vec![Word::ZERO; inner_cs.n_inout]);
		let claim = zk
			.inner_iop_verifier()
			.verify(&inout, &mut wrapped)
			.unwrap();
		match policy {
			Policy::Constrain => wrapped.check_claim_in_gates(claim),
			Policy::Collect => {
				claim_wires.push(wrapped.claim_wires(&claim));
				drop(claim);
			}
		}
		drop(inout);
		let _ = wrapped.finish().unwrap();
	}
	if policy == Policy::Collect {
		let mut discharge = recorder.discharge_channel(claim_wires.len());
		record_batched_discharge(&mut discharge, inner_cs, InoutSegment::Public, &claim_wires)
			.unwrap();
	}
	drop(claim_wires);
	let recorded: Recorded = recorder.build();
	let stat = CircuitStat::collect(&recorded.circuit);
	stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints
}

/// Where `Collect` starts being worth its discharge.
///
/// `Constrain` evaluates the inner monster in gates, at a cost proportional to the INNER
/// constraint count. `Collect` replaces that with one batched discharge: a fixed circuit plus a
/// small per-leaf term, independent of the inner system. So one has a slope in `n_inner` and the
/// other essentially does not, and they cross somewhere.
///
/// Everything reported is a constraint count, which is deterministic. The timings in `throughput`
/// cannot resolve a difference this size on this machine.
///
/// `#[ignore]` because it is a measurement, not a regression test: it asserts nothing beyond the
/// recordings succeeding, and it records ten aggregates over inner circuits up to 32,768
/// constraints — 956 s in release and hours in debug, which is not something a default `cargo
/// test` should pay for. Run it deliberately:
///
/// ```text
/// cargo test --release -p binius-recursion --test throughput_bench policy_crossover -- --ignored --nocapture
/// ```
#[test]
#[ignore = "measurement, not a regression test: hours in debug — see the doc comment"]
fn policy_crossover() {
	println!("\nWhere Collect overtakes Constrain — {}", profile());
	println!(
		"Statement width is FIXED at {N_INOUT} words; only the inner constraint count moves.\n"
	);
	const K: usize = 2;
	println!("  {:>10}  {:>12}  {:>12}  {:>10}", "inner", "Constrain", "Collect", "delta");
	for n_extra in [0usize, 512, 2048, 8192, 32768] {
		let circuit = inner_circuit_sized(n_extra);
		let inner_cs = circuit.constraint_system().clone();
		let inner_stat = CircuitStat::collect(&circuit);
		let inner = inner_stat.n_and_constraints
			+ inner_stat.n_bmul_constraints
			+ inner_stat.n_zero_constraints;
		let zk = ZKVerifier::<Blake3HashSuite>::setup(inner_cs.clone(), LOG_INV_RATE).unwrap();
		let constrain = record_only(&zk, &inner_cs, K, Policy::Constrain);
		let collect = record_only(&zk, &inner_cs, K, Policy::Collect);
		println!(
			"  {inner:>10}  {constrain:>12}  {collect:>12}  {:>+10}",
			collect as i64 - constrain as i64
		);
	}
	println!("\n  delta < 0 is where Collect has paid for its discharge.");
}
