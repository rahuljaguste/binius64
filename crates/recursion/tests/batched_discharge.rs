// Copyright 2026 The Binius Developers

//! The batched discharge over real delegated claims, end to end.
//!
//! Three CRC-64 proofs are aggregated into one delegated recording circuit, whose public
//! statement then carries three monster claims. The batched argument must accept the honest set,
//! reject the set when **any one** claim is corrupted — in its value or in its point — and reject
//! a prover who lies about the per-operation sums in the one way that passes the sum check.
//!
//! The fixture (CRC-64 circuit, aggregate recording, replay) is the one
//! `recursion_end_to_end.rs` builds; see there for why each piece looks the way it does.

use std::time::Instant;

use binius_core::{
	constraint_system::{InoutSegment, ValueVec},
	word::Word,
};
use binius_field::{Field, Random, arch::OptimalPackedB128};
use binius_frontend::{Circuit, CircuitBuilder, Wire, WitnessFiller};
use binius_hash::StdHashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::{
	Prover, delegated_batch::prove_batched_discharge, protocols::shift::build_key_collection,
};
use binius_recursion::{AggregationRecorder, Recorded, WitnessFillerChannel};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
	Verifier,
	config::{B128, StdChallenger},
	delegated_batch::{DelegatedClaim, Error as BatchError, verify_batched_discharge},
	delegated_claim::{claims, discharge_all},
	protocols::shift::{MonsterEvalLayout, evaluate_monster},
};
use rand::{SeedableRng, rngs::StdRng};

const LOG_INV_RATE: usize = 1;
const N_INPUT_WORDS: usize = 4;

// CRC-64/GO-ISO, reflected.
const POLY_REFLECTED: u64 = 0xd800000000000000;
const INIT: u64 = 0xffffffffffffffff;
const XOR_OUT: u64 = 0xffffffffffffffff;

struct Crc64 {
	circuit: Circuit,
	input: [Wire; N_INPUT_WORDS],
}

fn crc64_circuit() -> Crc64 {
	let builder = CircuitBuilder::new();
	let input: [Wire; N_INPUT_WORDS] = std::array::from_fn(|_| builder.add_inout());

	let mut crc = builder.add_constant_64(INIT);
	let poly = builder.add_constant_64(POLY_REFLECTED);
	for word in input {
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

struct Proved {
	verifier: Verifier<StdHashSuite>,
	witness: ValueVec,
	proof: Vec<u8>,
}

fn prove_crc64_message(message: [u64; N_INPUT_WORDS]) -> Proved {
	let crc64 = crc64_circuit();
	let mut filler = crc64.circuit.new_witness_filler();
	for (wire, &word) in crc64.input.iter().zip(&message) {
		filler[*wire] = Word::from_u64(word);
	}
	crc64.circuit.populate_wire_witness(&mut filler).unwrap();
	let witness = filler.into_value_vec();

	let verifier =
		Verifier::<StdHashSuite>::setup(crc64.circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	let prover = Prover::<OptimalPackedB128, StdHashSuite>::setup(verifier.clone()).unwrap();

	let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
	prover.prove(&witness, &mut prover_transcript).unwrap();
	let proof = prover_transcript.finalize();

	let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof.clone());
	verifier.verify(witness.inout(), &mut transcript).unwrap();
	transcript.finalize().unwrap();

	Proved {
		verifier,
		witness,
		proof,
	}
}

/// Records several verifier runs into one delegated circuit.
fn record_aggregate(proofs: &[Proved]) -> Recorded {
	let recorder = AggregationRecorder::with_delegated_public_values();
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
			.expect("the symbolic run records rather than checks, so it cannot fail");
		let _ = channel.finish().unwrap();
	}
	recorder.build()
}

/// Replays every proof in turn, filling the recorded wires, claims included.
fn replay_aggregate(proofs: &[Proved], recorded: &Recorded, filler: &mut WitnessFiller) {
	let mut remaining = recorded.inputs.clone();
	for proved in proofs {
		let mut transcript =
			VerifierTranscript::new(StdChallenger::default(), proved.proof.clone());
		let filler_channel =
			WitnessFillerChannel::<_, StdChallenger, StdHashSuite>::with_delegated_public_values(
				&mut transcript,
				filler,
				remaining,
			);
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
	assert!(remaining.is_empty(), "{} recorded wires went unfilled", remaining.len());
}

/// Three distinct proofs, aggregated and replayed: the claims as flat elements, and the pieces a
/// discharge of either kind needs.
struct Fixture {
	inner: Proved,
	claim_elems: Vec<Vec<B128>>,
}

fn fixture() -> Fixture {
	let proofs: Vec<Proved> = (0..3u64)
		.map(|i| {
			prove_crc64_message([
				0x0123456789abcdef ^ i,
				0xfedcba9876543210,
				i + 1,
				u64::MAX - i,
			])
		})
		.collect();

	let recorded = record_aggregate(&proofs);
	let mut filler = recorded.circuit.new_witness_filler();
	replay_aggregate(&proofs, &recorded, &mut filler);
	recorded.circuit.populate_wire_witness(&mut filler).unwrap();
	let witness = filler.into_value_vec();

	let inner_cs = proofs[0].verifier.constraint_system();
	let n_statement = proofs[0].witness.inout().len();

	// The one-by-one discharge accepts, so the batched one is judged against honest claims.
	assert_eq!(
		discharge_all(inner_cs, InoutSegment::Public, witness.inout(), n_statement),
		Ok(proofs.len()),
	);

	let claim_elems = claims(inner_cs, InoutSegment::Public, witness.inout(), n_statement)
		.expect("a well-formed aggregate divides into runs")
		.collect::<Vec<_>>();
	assert_eq!(claim_elems.len(), proofs.len());

	let mut proofs = proofs;
	Fixture {
		inner: proofs.swap_remove(0),
		claim_elems,
	}
}

/// Parses flat claims against the inner system's layout.
fn parse(fixture: &Fixture, claim_elems: &[Vec<B128>]) -> Vec<DelegatedClaim<B128>> {
	let layout = MonsterEvalLayout::for_constraint_system(
		fixture.inner.verifier.constraint_system(),
		InoutSegment::Public,
	);
	claim_elems
		.iter()
		.map(|elems| DelegatedClaim::parse(&layout, elems).expect("the run matches the layout"))
		.collect()
}

/// Proves a batched discharge, binding the claims to the transcript first.
fn prove_batch(fixture: &Fixture, claim_elems: &[Vec<B128>]) -> Vec<u8> {
	let inner_cs = fixture.inner.verifier.constraint_system();
	let key_collection = build_key_collection(inner_cs, InoutSegment::Public);
	let claims = parse(fixture, claim_elems);

	let mut transcript = ProverTranscript::new(StdChallenger::default());
	for elems in claim_elems {
		transcript.observe().write_scalar_slice(elems);
	}
	prove_batched_discharge(
		inner_cs,
		InoutSegment::Public,
		&key_collection,
		&claims,
		&mut transcript,
	);
	transcript.finalize()
}

/// Verifies a batched discharge over the given claims and proof bytes.
fn verify_batch(
	fixture: &Fixture,
	claim_elems: &[Vec<B128>],
	proof: Vec<u8>,
) -> Result<(), BatchError> {
	let inner_cs = fixture.inner.verifier.constraint_system();
	let claims = parse(fixture, claim_elems);

	let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof);
	for elems in claim_elems {
		transcript.observe().write_scalar_slice(elems);
	}
	verify_batched_discharge(inner_cs, InoutSegment::Public, &claims, &mut transcript)
}

/// The batched discharge accepts three real claims, and rejects the set when any one of them is
/// corrupted — even when the prover proves *for* the corrupted set, which is the strongest
/// adversary short of forging a sumcheck.
#[test]
fn a_batched_discharge_accepts_honest_claims_and_rejects_any_corrupt_one() {
	let fixture = fixture();

	// Honest: prove and verify round-trip.
	let proof = prove_batch(&fixture, &fixture.claim_elems);
	verify_batch(&fixture, &fixture.claim_elems, proof.clone())
		.expect("three honest claims must discharge in one batch");

	// A single claim also batches: the edge the recursion base case hits.
	let single = fixture.claim_elems[..1].to_vec();
	let single_proof = prove_batch(&fixture, &single);
	verify_batch(&fixture, &single, single_proof).expect("a batch of one must discharge");

	// Fiat-Shamir binding: the honest proof does not verify against tampered claims.
	let mut swapped = fixture.claim_elems.clone();
	*swapped[0].last_mut().unwrap() += B128::ONE;
	assert!(
		verify_batch(&fixture, &swapped, proof.clone()).is_err(),
		"an honest proof must not verify claims it was not bound to"
	);

	// Corrupting ANY ONE claim's value, or its point, defeats even a prover that proves for the
	// corrupted set: the per-operation sums it can actually prove are fixed by the basis, and
	// their total no longer matches the claimed values.
	for i in 0..fixture.claim_elems.len() {
		let mut value_corrupt = fixture.claim_elems.clone();
		*value_corrupt[i].last_mut().unwrap() += B128::ONE;
		let dishonest = prove_batch(&fixture, &value_corrupt);
		assert!(
			matches!(
				verify_batch(&fixture, &value_corrupt, dishonest),
				Err(BatchError::ClaimSumMismatch)
			),
			"corrupting claim {i}'s value must be rejected"
		);

		// An honest value claimed at a point it was not evaluated at.
		let mut point_corrupt = fixture.claim_elems.clone();
		point_corrupt[i][0] += B128::ONE;
		let dishonest = prove_batch(&fixture, &point_corrupt);
		assert!(
			verify_batch(&fixture, &point_corrupt, dishonest).is_err(),
			"corrupting claim {i}'s point must be rejected"
		);
	}
}

/// A prover who lies about the per-operation sums in the one way that passes the sum check is
/// caught by the rounds it then cannot prove.
///
/// Every corruption in the sibling test funnels into the first gate — the per-operation sums
/// against the batched values — so alone it would pass even if the sumchecks checked nothing.
/// This control forges the sums past that gate: in characteristic two, adding the same element to
/// two of them preserves their total exactly, so the sum check passes by construction and only
/// the sumcheck machinery can object.
#[test]
fn a_forged_per_operation_sum_is_caught_past_the_sum_check() {
	let fixture = fixture();
	let proof = prove_batch(&fixture, &fixture.claim_elems);

	// The per-operation sums are the first prover message, so they open the proof stream: 16
	// bytes per scalar, one per live operation, and the CRC system has at least two live
	// operations (AND and ZERO). Confirm the layout by breaking one sum alone, which the first
	// gate must catch...
	let mut sum_broken = proof.clone();
	sum_broken[0] ^= 1;
	assert!(
		matches!(
			verify_batch(&fixture, &fixture.claim_elems, sum_broken),
			Err(BatchError::ClaimSumMismatch)
		),
		"breaking one per-operation sum must fail the sum check itself"
	);

	// ...then add the same element to two sums. Their total is unchanged — characteristic two —
	// so the first gate passes and the corruption must be caught later, by a sumcheck whose
	// claimed sum its rounds cannot explain.
	let mut forged = proof.clone();
	forged[0] ^= 1;
	forged[16] ^= 1;
	match verify_batch(&fixture, &fixture.claim_elems, forged) {
		Err(BatchError::ClaimSumMismatch) => {
			panic!("the forgery was built to pass the sum check; it failed the wrong gate")
		}
		Err(_) => {}
		Ok(()) => panic!("a forged per-operation sum must not verify"),
	}
}

/// Measures the root's cost: N one-by-one discharges against one batched verification.
///
/// The three real claims are extended with synthetic ones — honest evaluations at random points,
/// which cost `discharge_all` exactly what real ones cost — so the crossover is visible without
/// aggregating dozens of proofs. Run with `--nocapture` in release mode for the numbers.
#[test]
fn measure_batched_discharge_against_one_by_one() {
	let fixture = fixture();
	let inner_cs = fixture.inner.verifier.constraint_system();
	let layout = MonsterEvalLayout::for_constraint_system(inner_cs, InoutSegment::Public);
	let mut rng = StdRng::seed_from_u64(23);

	for n in [3usize, 32] {
		// Real claims first, synthetic honest ones after: a random point of the right layout,
		// with the value the monster actually takes there.
		let claim_elems = (0..n)
			.map(|i| {
				if let Some(real) = fixture.claim_elems.get(i) {
					return real.clone();
				}
				let point = (0..layout.point_len())
					.map(|_| B128::random(&mut rng))
					.collect::<Vec<_>>();
				let value = evaluate_monster(inner_cs, InoutSegment::Public, &point)
					.expect("the point was built to the layout's length");
				let mut elems = point;
				elems.push(value);
				elems
			})
			.collect::<Vec<_>>();

		// One-by-one: N monster evaluations, timed over the same parsed claims.
		let one_by_one = Instant::now();
		for elems in &claim_elems {
			let (point, value) = elems.split_at(elems.len() - 1);
			assert_eq!(
				evaluate_monster::<B128>(inner_cs, InoutSegment::Public, point),
				Some(value[0])
			);
		}
		let one_by_one = one_by_one.elapsed();

		let proof = prove_batch(&fixture, &claim_elems);
		let batched = Instant::now();
		verify_batch(&fixture, &claim_elems, proof).expect("the extended batch must discharge");
		let batched = batched.elapsed();

		println!(
			"MEASURE n={n}: one-by-one {one_by_one:?}  batched-verify {batched:?}  ratio {:.2}x",
			one_by_one.as_secs_f64() / batched.as_secs_f64()
		);
	}
}
