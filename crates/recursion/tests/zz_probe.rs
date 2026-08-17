// Copyright 2026 The Binius Developers
//! SCRATCH PROBE - untracked, deleted after the review. Not part of the suite.

use binius_core::{
	constraint_system::{InoutSegment, ValueVec},
	word::Word,
};
use binius_field::arch::OptimalPackedB128;
use binius_frontend::{Circuit, CircuitBuilder, CircuitStat, PopulateError, Wire, WitnessFiller};
use binius_hash::StdHashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::Prover;
use binius_recursion::{AggregationRecorder, Recorded, WitnessFillerChannel};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
	Verifier,
	config::StdChallenger,
	delegated_claim::{claim_words, discharge_all},
};

const LOG_INV_RATE: usize = 1;
const N_INPUT_WORDS: usize = 4;
const POLY_REFLECTED: u64 = 0xd800000000000000;
const INIT: u64 = 0xffffffffffffffff;
const XOR_OUT: u64 = 0xffffffffffffffff;

struct Crc64 {
	circuit: Circuit,
	input: Vec<Wire>,
}

fn crc64_circuit(n_words: usize) -> Crc64 {
	let builder = CircuitBuilder::new();
	let input: Vec<Wire> = (0..n_words).map(|_| builder.add_inout()).collect();
	let mut crc = builder.add_constant_64(INIT);
	let poly = builder.add_constant_64(POLY_REFLECTED);
	for &word in &input {
		for i in 0..64 {
			let bit = if i == 0 { word } else { builder.shr(word, i) };
			let mixed = builder.bxor(crc, bit);
			let to_msb = builder.shl(mixed, 63);
			let mask = builder.sar(to_msb, 63);
			let poly_term = builder.band(mask, poly);
			let shifted = builder.shr(crc, 1);
			crc = builder.bxor(shifted, poly_term);
		}
	}
	let xor_out = builder.add_constant_64(XOR_OUT);
	let output = builder.bxor(crc, xor_out);
	builder.mark_inout(output);
	Crc64 {
		circuit: builder.build(),
		input,
	}
}

fn crc64_witness(crc64: &Crc64, message: &[u64]) -> ValueVec {
	let mut filler = crc64.circuit.new_witness_filler();
	for (wire, &word) in crc64.input.iter().zip(message) {
		filler[*wire] = Word::from_u64(word);
	}
	crc64.circuit.populate_wire_witness(&mut filler).unwrap();
	filler.into_value_vec()
}

struct Proved {
	verifier: Verifier<StdHashSuite>,
	witness: ValueVec,
	proof: Vec<u8>,
}

fn prove_crc64_message(message: &[u64]) -> Proved {
	let crc64 = crc64_circuit(message.len());
	let witness = crc64_witness(&crc64, message);
	let verifier =
		Verifier::<StdHashSuite>::setup(crc64.circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	let prover = Prover::<OptimalPackedB128, StdHashSuite>::setup(verifier.clone()).unwrap();
	let mut pt = ProverTranscript::new(StdChallenger::default());
	prover.prove(&witness, &mut pt).unwrap();
	let proof = pt.finalize();
	let mut vt = VerifierTranscript::new(StdChallenger::default(), proof.clone());
	verifier.verify(witness.inout(), &mut vt).unwrap();
	vt.finalize().unwrap();
	Proved {
		verifier,
		witness,
		proof,
	}
}

fn proof_n(i: u64) -> Proved {
	prove_crc64_message(&[
		0x0123456789abcdef ^ i,
		0xfedcba9876543210,
		i + 1,
		u64::MAX - i,
	])
}

fn record_aggregate(proofs: &[&Proved], delegate: bool) -> Recorded {
	let recorder = if delegate {
		AggregationRecorder::with_delegated_public_values()
	} else {
		AggregationRecorder::new()
	};
	for proved in proofs {
		let mut channel = proved
			.verifier
			.iop_compiler()
			.create_channel(recorder.channel());
		let inout = channel.observe_words(proved.witness.inout());
		proved
			.verifier
			.iop_verifier()
			.verify(&inout, &mut channel)
			.expect("records rather than checks");
		let _ = channel.finish().unwrap();
	}
	recorder.build()
}

fn replay_aggregate(
	proofs: &[&Proved],
	recorded: &Recorded,
	filler: &mut WitnessFiller,
	delegate: bool,
) {
	let mut remaining = recorded.inputs.clone();
	for proved in proofs {
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), proved.proof.clone());
		let filler_channel = if delegate {
			WitnessFillerChannel::<_, StdChallenger, StdHashSuite>::with_delegated_public_values(
				&mut transcript,
				filler,
				remaining,
			)
		} else {
			WitnessFillerChannel::<_, StdChallenger, StdHashSuite>::new(
				&mut transcript,
				filler,
				remaining,
			)
		};
		let mut channel = proved
			.verifier
			.iop_compiler()
			.create_channel(filler_channel);
		let inout = channel.observe_words(proved.witness.inout());
		proved
			.verifier
			.iop_verifier()
			.verify(&inout, &mut channel)
			.unwrap();
		remaining = channel.finish().unwrap().into_remaining();
	}
	assert!(remaining.is_empty(), "{} wires unfilled", remaining.len());
}

/// Run boundaries: index of each `observe_words` block start in `recorded.inputs`.
fn run_starts(recorded: &Recorded) -> Vec<usize> {
	let mut starts = Vec::new();
	let mut prev = "";
	for (i, input) in recorded.inputs.iter().enumerate() {
		if input.kind == "observe_words" && prev != "observe_words" {
			starts.push(i);
		}
		prev = input.kind;
	}
	starts
}

// ---------------------------------------------------------------------------------------------
// PROBE A: the kind sequence at every run boundary, and the whole kind histogram.
// ---------------------------------------------------------------------------------------------
#[test]
fn probe_a_kind_boundaries() {
	for &delegate in &[false, true] {
		let p0 = proof_n(0);
		let p1 = proof_n(1);
		let recorded = record_aggregate(&[&p0, &p1], delegate);
		let starts = run_starts(&recorded);
		println!("\n=== delegate={delegate} n_inputs={} runs={starts:?}", recorded.inputs.len());
		for (r, &s) in starts.iter().enumerate() {
			let end = starts.get(r + 1).copied().unwrap_or(recorded.inputs.len());
			let kinds: Vec<&str> = recorded.inputs[s..end].iter().map(|i| i.kind).collect();
			println!(
				"  run {r}: [{s}..{end}) first5={:?} last5={:?}",
				&kinds[..5.min(kinds.len())],
				&kinds[kinds.len().saturating_sub(5)..],
			);
		}
		// The inout wires, in circuit order, and which kinds they are.
		let inout_kinds: Vec<&str> = recorded
			.inputs
			.iter()
			.filter(|i| {
				i.kind == "observe_words" || i.kind == "public_value" || i.kind == "public_value_input"
			})
			.map(|i| i.kind)
			.collect();
		let mut runs: Vec<(String, usize)> = Vec::new();
		for k in inout_kinds {
			match runs.last_mut() {
				Some((name, n)) if name == k => *n += 1,
				_ => runs.push((k.to_string(), 1)),
			}
		}
		println!(
			"  public-segment kind runs = {:?}  n_inout={}",
			runs,
			recorded.circuit.constraint_system().n_inout
		);
	}
}

// ---------------------------------------------------------------------------------------------
// PROBE B: tamper the SECOND proof's first merkle_layer wire; show the failure path is
// indistinguishable from the first proof's.
// ---------------------------------------------------------------------------------------------
#[test]
fn probe_b_duplicate_assertion_paths() {
	let p0 = proof_n(0);
	let p1 = proof_n(1);
	let proofs = [&p0, &p1];
	let recorded = record_aggregate(&proofs, false);
	let starts = run_starts(&recorded);
	assert_eq!(starts.len(), 2);

	for (r, &s) in starts.iter().enumerate() {
		let end = starts.get(r + 1).copied().unwrap_or(recorded.inputs.len());
		let idx = (s..end)
			.find(|&i| recorded.inputs[i].kind == "merkle_layer")
			.expect("each run records a layer");
		let mut filler = recorded.circuit.new_witness_filler();
		replay_aggregate(&proofs, &recorded, &mut filler, false);
		let wire = recorded.inputs[idx].wire;
		filler[wire] = Word(filler[wire].0 ^ 1);
		let err: PopulateError = recorded
			.circuit
			.populate_wire_witness(&mut filler)
			.expect_err("tampered layer must fail");
		let paths: Vec<String> = err.failures.into_iter().map(|f| f.path).collect();
		println!("run {r}: tampered inputs[{idx}] -> paths {:?}", &paths[..paths.len().min(4)]);
	}
}

// ---------------------------------------------------------------------------------------------
// PROBE E: tamper a wire that reaches `assert_zero` in run 0 vs run 1; are the paths distinct?
// ---------------------------------------------------------------------------------------------
#[test]
fn probe_e_assert_zero_paths() {
	let p0 = proof_n(0);
	let p1 = proof_n(1);
	let proofs = [&p0, &p1];
	let recorded = record_aggregate(&proofs, false);
	let starts = run_starts(&recorded);

	for (r, &s) in starts.iter().enumerate() {
		let end = starts.get(r + 1).copied().unwrap_or(recorded.inputs.len());
		// The LAST recv_one of the run: perturbs the final check without disturbing the
		// challenger-driven Merkle indices ahead of it.
		let idx = (s..end)
			.rev()
			.find(|&i| recorded.inputs[i].kind == "recv_one")
			.expect("each run reads scalars");
		let mut filler = recorded.circuit.new_witness_filler();
		replay_aggregate(&proofs, &recorded, &mut filler, false);
		let wire = recorded.inputs[idx].wire;
		filler[wire] = Word(filler[wire].0 ^ 1);
		let err = recorded
			.circuit
			.populate_wire_witness(&mut filler)
			.expect_err("tampered scalar must fail");
		let paths: Vec<String> = err.failures.into_iter().map(|f| f.path).collect();
		let asserts: Vec<&String> = paths.iter().filter(|p| p.contains("assert_zero")).collect();
		println!(
			"run {r}: tampered recv_one inputs[{idx}] -> {} failures; assert_zero paths {:?}",
			paths.len(),
			&asserts[..asserts.len().min(4)]
		);
		println!("   first 4 of all paths: {:?}", &paths[..paths.len().min(4)]);
	}
}

// ---------------------------------------------------------------------------------------------
// PROBE C: aggregate the SAME proof twice. Does it build, replay, satisfy, and discharge as 2?
// ---------------------------------------------------------------------------------------------
#[test]
fn probe_c_same_proof_twice() {
	let p0 = proof_n(0);
	let proofs = [&p0, &p0];
	let recorded = record_aggregate(&proofs, true);
	let mut filler = recorded.circuit.new_witness_filler();
	replay_aggregate(&proofs, &recorded, &mut filler, true);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("duplicate aggregate is satisfied");
	let witness = filler.into_value_vec();
	let inner_cs = p0.verifier.constraint_system();
	let n_statement = p0.witness.inout().len();
	let public = witness.inout();
	println!(
		"DUPLICATE: n_inout={} discharge_all={:?}",
		public.len(),
		discharge_all(inner_cs, InoutSegment::Public, public, n_statement)
	);
	// And the two halves of the public statement are byte-identical.
	let stride = n_statement + claim_words(inner_cs, InoutSegment::Public);
	println!(
		"DUPLICATE: run0 == run1 public bytes? {}",
		public[..stride] == public[stride..2 * stride]
	);
	// Prove and verify the aggregate for real, so this is not just a satisfaction check.
	let verifier =
		Verifier::<StdHashSuite>::setup(recorded.circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	let prover = Prover::<OptimalPackedB128, StdHashSuite>::setup(verifier.clone()).unwrap();
	let mut pt = ProverTranscript::new(StdChallenger::default());
	prover.prove(&witness, &mut pt).unwrap();
	let proof = pt.finalize();
	let mut vt = VerifierTranscript::new(StdChallenger::default(), proof);
	verifier.verify(witness.inout(), &mut vt).unwrap();
	vt.finalize().unwrap();
	println!("DUPLICATE: the aggregate of one proof used twice VERIFIES");
	println!("stat: {:?}", CircuitStat::collect(&recorded.circuit).n_gates);
}

// ---------------------------------------------------------------------------------------------
// PROBE H: does the DELEGATED recording depend on the inner constraint system's *content* at all,
// or only on its size profile? Record one proof against two systems that differ only in the order
// of two AND constraints - same counts, same constants, same everything a size profile sees.
// ---------------------------------------------------------------------------------------------
#[test]
fn probe_h_delegated_recording_ignores_cs_content() {
	let p0 = proof_n(0);
	let cs_a = p0.verifier.constraint_system().clone();
	let mut cs_b = cs_a.clone();
	assert!(cs_b.and_constraints.len() > 3);
	cs_b.and_constraints.swap(0, 1);
	assert_ne!(
		format!("{:?}", cs_a.and_constraints),
		format!("{:?}", cs_b.and_constraints),
		"the swap must change something"
	);
	assert_eq!(cs_a.and_constraints.len(), cs_b.and_constraints.len());
	assert_eq!(cs_a.constants, cs_b.constants);
	assert_eq!(cs_a.n_inout, cs_b.n_inout);
	assert_eq!(cs_a.n_private, cs_b.n_private);

	let v_b = Verifier::<StdHashSuite>::setup(cs_b, LOG_INV_RATE).unwrap();
	let proved_b = Proved {
		verifier: v_b,
		witness: p0.witness.clone(),
		proof: p0.proof.clone(),
	};

	for &delegate in &[true, false] {
		let ra = record_aggregate(&[&p0], delegate);
		let rb = record_aggregate(&[&proved_b], delegate);
		let sa = CircuitStat::collect(&ra.circuit);
		let sb = CircuitStat::collect(&rb.circuit);
		let csa = ra.circuit.constraint_system();
		let csb = rb.circuit.constraint_system();
		println!(
			"delegate={delegate}: gates {} vs {} | AND {} vs {} | BMUL {} vs {} | constants equal: {} | zero_cs equal: {} | and_cs equal: {}",
			sa.n_gates,
			sb.n_gates,
			sa.n_and_constraints,
			sb.n_and_constraints,
			sa.n_bmul_constraints,
			sb.n_bmul_constraints,
			csa.constants == csb.constants,
			format!("{:?}", csa.zero_constraints) == format!("{:?}", csb.zero_constraints),
			format!("{:?}", csa.and_constraints) == format!("{:?}", csb.and_constraints),
		);
		println!(
			"    -> the two recorded circuits are IDENTICAL: {}",
			format!("{csa:?}") == format!("{csb:?}")
		);
	}
}

// ---------------------------------------------------------------------------------------------
// PROBE F: is the inout SEGMENT order the same as the allocation order `discharge_all` assumes?
// ---------------------------------------------------------------------------------------------
#[test]
fn probe_f_inout_segment_order() {
	use binius_core::constraint_system::ValueSegment;
	let p0 = proof_n(0);
	let p1 = proof_n(1);
	let recorded = record_aggregate(&[&p0, &p1], true);
	let mut expected = 0u32;
	let mut ok = true;
	for input in &recorded.inputs {
		let idx = recorded.circuit.witness_index(input.wire);
		let is_public =
			input.kind == "observe_words" || input.kind.starts_with("public_value");
		if is_public {
			if idx.segment() != ValueSegment::InOut || idx.index() != expected {
				println!(
					"ORDER BREAK at {} ({:?}): expected InOut#{expected}",
					input.kind, idx
				);
				ok = false;
				break;
			}
			expected += 1;
		} else {
			assert_eq!(idx.segment(), ValueSegment::Private, "{} is not private", input.kind);
		}
	}
	println!(
		"SEGMENT ORDER: recorded inout allocation order == value-vector order: {ok} \
		 ({expected} of {} inout words accounted for)",
		recorded.circuit.constraint_system().n_inout
	);
	assert!(ok);
	assert_eq!(expected as usize, recorded.circuit.constraint_system().n_inout);
}

// ---------------------------------------------------------------------------------------------
// PROBE G: can the two policies be mixed between a build and its replay quietly?
// ---------------------------------------------------------------------------------------------
#[test]
fn probe_g_policy_mismatch_is_loud() {
	let p0 = proof_n(0);
	let p1 = proof_n(1);
	let proofs = [&p0, &p1];

	for &(built, replayed) in &[(true, false), (false, true)] {
		let recorded = record_aggregate(&proofs, built);
		let mut filler = recorded.circuit.new_witness_filler();
		let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
			replay_aggregate(&proofs, &recorded, &mut filler, replayed);
		}));
		println!(
			"MISMATCH build={built} replay={replayed}: panicked = {}",
			outcome.is_err()
		);
		assert!(outcome.is_err(), "a policy mismatch must not pass quietly");
	}
}

// ---------------------------------------------------------------------------------------------
// PROBE D: does `a_recursion_proof_rejects_a_different_statement` isolate statement binding?
// A public wire that participates in NO constraint at all still makes a flipped statement fail.
// ---------------------------------------------------------------------------------------------
#[test]
fn probe_d_dangling_inout_also_rejects() {
	let builder = CircuitBuilder::new();
	let dangling = builder.add_inout(); // reaches nothing
	let x = builder.add_witness();
	let y = builder.add_witness();
	let z = builder.bxor(x, y);
	builder.assert_zero("z", z);
	let circuit = builder.build();
	println!(
		"DANGLING: n_inout={} (the dangling wire survives compilation)",
		circuit.constraint_system().n_inout
	);

	let mut filler = circuit.new_witness_filler();
	filler[dangling] = Word::from_u64(0xdead_beef);
	filler[x] = Word::from_u64(7);
	filler[y] = Word::from_u64(7);
	circuit.populate_wire_witness(&mut filler).unwrap();
	let witness = filler.into_value_vec();

	let verifier =
		Verifier::<StdHashSuite>::setup(circuit.constraint_system().clone(), LOG_INV_RATE).unwrap();
	let prover = Prover::<OptimalPackedB128, StdHashSuite>::setup(verifier.clone()).unwrap();
	let mut pt = ProverTranscript::new(StdChallenger::default());
	prover.prove(&witness, &mut pt).unwrap();
	let proof = pt.finalize();

	let mut vt = VerifierTranscript::new(StdChallenger::default(), proof.clone());
	verifier.verify(witness.inout(), &mut vt).unwrap();
	vt.finalize().unwrap();
	println!("DANGLING: honest public statement verifies");

	let mut tampered = witness.inout().to_vec();
	tampered[0] = Word(tampered[0].0 ^ 1);
	let mut vt = VerifierTranscript::new(StdChallenger::default(), proof);
	let rejected = verifier.verify(&tampered, &mut vt).is_err();
	println!(
		"DANGLING: flipping a bit of a *totally unconstrained* public word rejects = {rejected}"
	);
	assert!(
		rejected,
		"if this holds, the recursion test's tamper check is satisfied by public-word binding \
		 alone and says nothing about the statement reaching the verification"
	);
}

// PROBE J: does the per-run namespace reach `assert_zero`? A delegated `public_value` wire is the
// only recorded wire that reaches the final check WITHOUT disturbing the challenger.
#[test]
fn probe_j_assert_zero_is_not_namespaced() {
	let p0 = proof_n(0);
	let p1 = proof_n(1);
	let proofs = [&p0, &p1];
	let recorded = record_aggregate(&proofs, true);
	let starts = run_starts(&recorded);

	for (r, &s) in starts.iter().enumerate() {
		let end = starts.get(r + 1).copied().unwrap_or(recorded.inputs.len());
		let idx = (s..end)
			.find(|&i| recorded.inputs[i].kind == "public_value")
			.expect("a delegated run records a claim value");
		let mut filler = recorded.circuit.new_witness_filler();
		replay_aggregate(&proofs, &recorded, &mut filler, true);
		let wire = recorded.inputs[idx].wire;
		filler[wire] = Word(filler[wire].0 ^ 1);
		let err = recorded
			.circuit
			.populate_wire_witness(&mut filler)
			.expect_err("a tampered claim must fail the final check");
		let paths: Vec<String> = err.failures.into_iter().map(|f| f.path).collect();
		println!("run {r}: tampered public_value -> {} failures: {:?}", paths.len(), paths);
		println!(
			"   any path names the proof it came from: {}",
			paths.iter().any(|p| p.contains(&format!("proof[{r}]")))
		);
	}
}

// PROBE I: NESTING. Level 2 carries level 1's claim inside what it calls "the statement".
// Does `discharge_all` at the root check it, or only the root's own claim?
#[test]
fn probe_i_nested_claim_is_not_discharged() {
	let p0 = proof_n(0);
	let n_statement0 = p0.witness.inout().len();

	let r1 = record_aggregate(&[&p0], true);
	let inout1 = r1.circuit.constraint_system().n_inout;
	let mut f1 = r1.circuit.new_witness_filler();
	replay_aggregate(&[&p0], &r1, &mut f1, true);
	r1.circuit.populate_wire_witness(&mut f1).unwrap();
	let w1 = f1.into_value_vec();

	let cs0 = p0.verifier.constraint_system();
	println!(
		"LEVEL 1: inout={inout1} statement={n_statement0} claim={} discharge={:?}",
		claim_words(cs0, InoutSegment::Public),
		discharge_all(cs0, InoutSegment::Public, w1.inout(), n_statement0)
	);

	let v1 = Verifier::<StdHashSuite>::setup(r1.circuit.constraint_system().clone(), LOG_INV_RATE)
		.unwrap();
	let pr1 = Prover::<OptimalPackedB128, StdHashSuite>::setup(v1.clone()).unwrap();
	let mut pt = ProverTranscript::new(StdChallenger::default());
	pr1.prove(&w1, &mut pt).unwrap();
	let proof1 = pt.finalize();
	let mut vt = VerifierTranscript::new(StdChallenger::default(), proof1.clone());
	v1.verify(w1.inout(), &mut vt).unwrap();
	vt.finalize().unwrap();
	let proved1 = Proved {
		verifier: v1,
		witness: w1,
		proof: proof1,
	};

	let r2 = record_aggregate(&[&proved1], true);
	let inout2 = r2.circuit.constraint_system().n_inout;
	let mut f2 = r2.circuit.new_witness_filler();
	replay_aggregate(&[&proved1], &r2, &mut f2, true);
	r2.circuit.populate_wire_witness(&mut f2).unwrap();
	let w2 = f2.into_value_vec();
	let public2 = w2.inout().to_vec();

	let cs1 = proved1.verifier.constraint_system();
	println!(
		"LEVEL 2: inout={inout2} = inout1({inout1}) + claim_words(cs1)={}",
		claim_words(cs1, InoutSegment::Public)
	);

	let root = discharge_all(cs1, InoutSegment::Public, &public2, inout1);
	println!("ROOT DISCHARGE (honest): {root:?}   <- claims checked");

	let l1_value_lo = n_statement0 + claim_words(cs0, InoutSegment::Public) - 2;
	assert!(l1_value_lo < inout1);
	let mut tampered = public2.clone();
	tampered[l1_value_lo] = Word(tampered[l1_value_lo].0 ^ 1);
	let after = discharge_all(cs1, InoutSegment::Public, &tampered, inout1);
	println!("ROOT DISCHARGE (level-1 claim corrupted at word {l1_value_lo}): {after:?}");
	println!("    -> the root check IGNORES the nested claim: {}", root == after);

	println!(
		"    the level-1 claim, checked directly against cs0: honest={:?} tampered={:?}",
		discharge_all(cs0, InoutSegment::Public, &public2[..inout1], n_statement0),
		discharge_all(cs0, InoutSegment::Public, &tampered[..inout1], n_statement0),
	);
}
