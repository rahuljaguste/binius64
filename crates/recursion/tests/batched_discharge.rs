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
	constraint_system::{ConstraintSystem, InoutSegment, ValueVec},
	word::Word,
};
use binius_field::{Field, Random, arch::OptimalPackedB128};
use binius_frontend::{Circuit, CircuitBuilder, Wire, WitnessFiller};
use binius_hash::Blake3HashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::{
	Prover, delegated_batch::prove_batched_discharge, protocols::shift::KeyCollection,
};
use binius_recursion::{
	AggregationRecorder, Recorded, WitnessFillerChannel, merkle_gadget::Blake3Merkle,
};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
	Verifier,
	config::{B128, StdChallenger},
	delegated_batch::{ClaimsBound, DelegatedClaim, Error as BatchError, verify_batched_discharge},
	delegated_claim::{claims, discharge_all},
	deployment::PinnedConstraintSystem,
	monster_eval::{MonsterEvalLayout, evaluate_monster},
	protocols::shift::{LOG_MAX_ARITY, LOG_OPERATION_COUNT},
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
	verifier: Verifier<Blake3HashSuite>,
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
		Verifier::<Blake3HashSuite>::setup(crc64.circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	let prover = Prover::<OptimalPackedB128, Blake3HashSuite>::setup(verifier.clone()).unwrap();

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
			.as_basefold()
			.expect("the recursion path opens with BaseFold")
			.create_channel(recorder.channel());
		let inout = channel.observe_words(proved.witness.inout());
		let claim = proved
			.verifier
			.iop_verifier()
			.verify(&inout, &mut channel)
			.expect("the symbolic run records rather than checks, so it cannot fail");
		// Delegate: the run's wiring claim goes into the public statement, `[point.. | value]`
		// after the run's own statement words, for a discharger outside the circuit.
		let mut inner = channel.finish().unwrap();
		inner.publish_claim(&claim.inputs, &claim.claimed);
	}
	recorder.build()
}

/// Replays every proof in turn, filling the recorded wires, claims included.
fn replay_aggregate(proofs: &[Proved], recorded: &Recorded, filler: &mut WitnessFiller<'_>) {
	let mut remaining = recorded.inputs.clone();
	for proved in proofs {
		let mut transcript =
			VerifierTranscript::new(StdChallenger::default(), proved.proof.clone());
		let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
			&mut transcript,
			filler,
			remaining,
		);
		let mut channel = proved
			.verifier
			.iop_compiler()
			.as_basefold()
			.expect("the recursion path opens with BaseFold")
			.create_channel(filler_channel);
		let inout = channel.observe_words(proved.witness.inout());
		let claim = proved
			.verifier
			.iop_verifier()
			.verify(&inout, &mut channel)
			.unwrap();
		let mut inner = channel.finish().unwrap();
		inner.fill_published_claim(&claim.inputs, claim.claimed);
		remaining = inner.into_remaining();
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
		discharge_all(
			PinnedConstraintSystem::in_process(inner_cs),
			InoutSegment::Public,
			witness.inout(),
			n_statement
		),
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
	let key_collection = KeyCollection::build(inner_cs, InoutSegment::Public);
	let claims = parse(fixture, claim_elems);

	let mut transcript = ProverTranscript::new(StdChallenger::default());
	for elems in claim_elems {
		transcript.observe().write_scalar_slice(elems);
	}
	// Minted right after the absorb it is evidence about, which is the only correct place.
	let bound = ClaimsBound::after_absorbing();
	prove_batched_discharge(
		inner_cs,
		InoutSegment::Public,
		&key_collection,
		&claims,
		&mut transcript,
		bound,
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
	let bound = ClaimsBound::after_absorbing();
	// The native root discharge: the terminal comes back as a claim, and checking it in the
	// field is what the old inline assertion did.
	verify_batched_discharge(inner_cs, InoutSegment::Public, &claims, &mut transcript, bound)?
		.check_native()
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
		verify_batch(&fixture, &swapped, proof).is_err(),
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
	let mut forged = proof;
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

		// Each side is timed as the best of several runs: single shots at this scale swing by 2x
		// on scheduler noise, and the minimum is the run the machine did not interrupt.
		let best_of = |mut run: Box<dyn FnMut()>| {
			(0..7)
				.map(|_| {
					let start = Instant::now();
					run();
					start.elapsed()
				})
				.min()
				.expect("seven runs")
		};

		// One-by-one: N monster evaluations, timed over the same parsed claims.
		let claim_elems_ref = &claim_elems;
		let one_by_one = best_of(Box::new(move || {
			for elems in claim_elems_ref {
				let (point, value) = elems.split_at(elems.len() - 1);
				assert_eq!(
					evaluate_monster::<B128>(inner_cs, InoutSegment::Public, point),
					Some(value[0])
				);
			}
		}));

		let proof = prove_batch(&fixture, &claim_elems);
		verify_batch(&fixture, &claim_elems, proof.clone())
			.expect("the extended batch must discharge");
		let fixture_ref = &fixture;
		let batched = best_of(Box::new(move || {
			verify_batch(fixture_ref, claim_elems_ref, proof.clone()).unwrap();
		}));

		println!(
			"MEASURE n={n}: one-by-one {one_by_one:?}  batched-verify {batched:?}  ratio {:.2}x",
			one_by_one.as_secs_f64() / batched.as_secs_f64()
		);
	}
}

/// A level batches its children's claims in-circuit and publishes ONE collapsed claim.
///
/// Three proofs are verified under the `Collect` policy — their monster claims stay on internal
/// wires — and the level's own batched discharge, recorded into the same circuit, constrains
/// those wires and delegates only its terminal's combined basis evaluation. The public statement
/// then carries the three child statements and one collapsed claim, which discharges at the level
/// above; without the collapse it carries one claim per child.
///
/// The rejections tell the story from three sides: a corrupted child claim leaves the circuit
/// unsatisfiable (the in-circuit checks own it), a corrupted batch message likewise (the
/// in-circuit sumcheck owns it), and a corrupted collapsed claim leaves the circuit satisfied —
/// delegation is precisely the removal of that constraint — and is caught by
/// `discharge_collapsed` one level up.
#[test]
fn a_level_collapses_its_childrens_claims_into_one() {
	use binius_frontend::CircuitStat;
	use binius_recursion::{
		AggregationRecorder, WitnessFillerChannel as Filler,
		batch::{claim_elems_flat, record_batched_discharge, replay_batched_discharge},
	};
	use binius_verifier::{
		delegated_batch::{
			Error as CollapsedError, collapsed_claim_words, discharge_collapsed,
			discharge_collapsed_all,
		},
		delegated_claim::claim_words,
	};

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
	let inner_cs = proofs[0].verifier.constraint_system().clone();

	// --- record: children under Collect, the discharge under Delegate ---
	let recorder = AggregationRecorder::with_collected_public_values();
	let mut claim_wires = Vec::new();
	for proved in &proofs {
		let mut channel = proved
			.verifier
			.iop_compiler()
			.as_basefold()
			.expect("the recursion path opens with BaseFold")
			.create_channel(recorder.channel());
		let inout = channel.observe_words(proved.witness.inout());
		let claim = proved
			.verifier
			.iop_verifier()
			.verify(&inout, &mut channel)
			.expect("the symbolic run records rather than checks");
		// Collect: nothing is published per proof; the claim's wires feed this level's own
		// batched discharge below.
		claim_wires.push(binius_recursion::DelegatedClaimWires::from(claim));
		let _ = channel.finish().unwrap();
	}
	assert_eq!(claim_wires.len(), proofs.len(), "one claim per child");
	{
		let mut discharge = recorder.discharge_channel(claim_wires.len());
		record_batched_discharge(&mut discharge, &inner_cs, InoutSegment::Public, &claim_wires)
			.expect("recording a batched discharge cannot fail on wires");
	}
	drop(claim_wires);
	let recorded = recorder.build();

	// --- replay: the three proofs, then the batch over its own native proof ---
	// Each child's slice of the recorded input list, as the replay consumes it. The corruption
	// cases below need to reach inside one child's run, and the list itself carries no boundary.
	let mut child_spans: Vec<std::ops::Range<usize>> = Vec::new();
	let replay_all = |tamper_batch_proof: bool,
	                  spans: Option<&mut Vec<std::ops::Range<usize>>>|
	 -> (binius_frontend::WitnessFiller<'_>, Vec<u8>) {
		let mut filler = recorded.circuit.new_witness_filler();
		let mut remaining = recorded.inputs.clone();
		let mut claims: Vec<(Vec<B128>, B128)> = Vec::new();
		let total = recorded.inputs.len();
		let mut spans = spans;
		let mut consumed = 0usize;
		for proved in &proofs {
			let mut transcript =
				VerifierTranscript::new(StdChallenger::default(), proved.proof.clone());
			let filler_channel = Filler::<_, StdChallenger, Blake3Merkle>::new(
				&mut transcript,
				&mut filler,
				remaining,
			);
			let mut channel = proved
				.verifier
				.iop_compiler()
				.as_basefold()
				.expect("the recursion path opens with BaseFold")
				.create_channel(filler_channel);
			let inout = channel.observe_words(proved.witness.inout());
			let claim = proved
				.verifier
				.iop_verifier()
				.verify(&inout, &mut channel)
				.unwrap();
			claims.push((claim.inputs, claim.claimed));
			remaining = channel.finish().unwrap().into_remaining();
			let now = total - remaining.len();
			if let Some(spans) = spans.as_deref_mut() {
				spans.push(consumed..now);
			}
			consumed = now;
		}
		assert_eq!(claims.len(), proofs.len());

		// The level's own batch proof, over the claims the replays produced, bound the same way.
		let key_collection = KeyCollection::build(&inner_cs, InoutSegment::Public);
		let layout = MonsterEvalLayout::for_constraint_system(&inner_cs, InoutSegment::Public);
		let parsed: Vec<DelegatedClaim<B128>> = claims
			.iter()
			.map(|(inputs, value)| {
				let mut elems = inputs.clone();
				elems.push(*value);
				DelegatedClaim::parse(&layout, &elems).expect("a collected claim fits its layout")
			})
			.collect();
		let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
		prover_transcript
			.observe()
			.write_scalar_slice(&claim_elems_flat(&claims));
		let bound = ClaimsBound::after_absorbing();
		prove_batched_discharge(
			&inner_cs,
			InoutSegment::Public,
			&key_collection,
			&parsed,
			&mut prover_transcript,
			bound,
		);
		let mut batch_proof = prover_transcript.finalize();
		if tamper_batch_proof {
			// The first per-operation sum, broken: the in-circuit sum gate must refuse it.
			batch_proof[0] ^= 1;
		}

		let mut transcript = VerifierTranscript::new(StdChallenger::default(), batch_proof.clone());
		let filler_channel =
			Filler::<_, StdChallenger, Blake3Merkle>::new(&mut transcript, &mut filler, remaining);
		match replay_batched_discharge(filler_channel, &inner_cs, InoutSegment::Public, &claims) {
			Ok(channel) => {
				let remaining = channel.into_remaining();
				assert!(remaining.is_empty(), "{} wires unfilled", remaining.len());
			}
			Err(error) => {
				assert!(tamper_batch_proof, "an honest batch replay must not fail: {error}");
			}
		}
		(filler, batch_proof)
	};

	let (mut filler, _batch_proof) = replay_all(false, Some(&mut child_spans));
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the collapsed level is satisfied by an honest replay");
	let witness = filler.into_value_vec();

	// --- THE COLLAPSE, measured ---
	let public = witness.inout();
	let n_statements: usize = proofs.iter().map(|p| p.witness.inout().len()).sum();
	let collapsed = collapsed_claim_words(&[(&inner_cs, InoutSegment::Public)]);
	assert_eq!(
		public.len(),
		n_statements + collapsed,
		"the statement must carry the child statements and ONE collapsed claim"
	);
	let per_child = claim_words(&inner_cs, InoutSegment::Public);
	let uncollapsed = n_statements + proofs.len() * per_child;
	println!(
		"COLLAPSE k={}: statement {} words (was {}), collapsed claim {} vs {} per-child claims of {}",
		proofs.len(),
		public.len(),
		uncollapsed,
		collapsed,
		proofs.len(),
		per_child,
	);

	// --- the collapsed claim discharges at the level above, and only honestly ---
	let to_elems = |words: &[Word]| -> Vec<B128> {
		words
			.chunks_exact(2)
			.map(|pair| B128::new(u128::from(pair[0].0) | (u128::from(pair[1].0) << 64)))
			.collect()
	};
	let collapsed_elems = to_elems(&public[n_statements..]);
	discharge_collapsed(&pin(&[(&inner_cs, InoutSegment::Public)]), &collapsed_elems)
		.expect("an honest collapsed claim must discharge");

	// A corrupted collapsed value, as the level above receives it. This tampers the published
	// elements, not the wire they came from, so it exercises the native discharge and nothing else.
	//
	// It does NOT show that the circuit would accept the corruption. An earlier version of this
	// comment claimed the circuit stays satisfied because the value is delegated; that is false.
	// The in-circuit terminal assert binds the collapsed value to the batch fold, so flipping the
	// wire leaves the circuit unsatisfiable — `two_level_chain.rs` records that. A lying prover's
	// remaining freedom is in the transcript streams, not this value.
	let mut tampered = collapsed_elems.clone();
	let last = tampered.len() - 1;
	tampered[last] += B128::ONE;
	assert!(matches!(
		discharge_collapsed(&pin(&[(&inner_cs, InoutSegment::Public)]), &tampered),
		Err(CollapsedError::CollapsedMismatch)
	));
	// A corrupted input in the collapsed claim's point likewise.
	let mut tampered = collapsed_elems;
	tampered[0] += B128::ONE;
	assert!(
		discharge_collapsed(&pin(&[(&inner_cs, InoutSegment::Public)]), &tampered).is_err(),
		"a moved collapsed point must be rejected"
	);

	// --- and every claim of an aggregate, not just the last ---
	//
	// A level that aggregates several proofs lays its segment down per proof, so the claims are
	// interleaved. Slicing the tail by hand checks the last one and passes silently over the rest;
	// that exact reading-off-the-end has shipped twice here, which is why the stride arithmetic
	// belongs to the library. The forgery below is in the FIRST slot, where a tail slice cannot see
	// it.
	let groups = [(&inner_cs, InoutSegment::Public)];
	// The deployment-facing discharger takes a pinned system; this one was built in this process.
	let pinned = [(PinnedConstraintSystem::in_process(&inner_cs), InoutSegment::Public)];
	let claim_words = collapsed_claim_words(&groups);
	let stride = n_statements + claim_words;
	assert_eq!(public.len(), stride, "one run, as this circuit aggregates one proof");

	let two_runs = [public, public].concat();
	assert_eq!(
		discharge_collapsed_all(&pinned, &two_runs, n_statements)
			.expect("two honest runs must both discharge"),
		2
	);

	let mut forged_first = two_runs.clone();
	let value_lo = stride - 2;
	forged_first[value_lo] = Word(forged_first[value_lo].0 ^ 1);
	assert!(
		discharge_collapsed_all(&pinned, &forged_first, n_statements).is_err(),
		"a forged claim in the first slot must be caught"
	);
	// The point of the helper: the hand-slice a caller would otherwise write sees nothing wrong,
	// because it only ever looks at the last run.
	let tail = to_elems(&forged_first[forged_first.len() - claim_words..]);
	assert!(
		discharge_collapsed(&pin(&groups), &tail).is_ok(),
		"the tail slice is honest, which is exactly why reading only it is not a check"
	);

	// Shape errors rather than a silent wrong answer.
	assert!(discharge_collapsed_all(&pinned, &two_runs[..stride - 1], n_statements).is_err());
	assert!(discharge_collapsed_all(&pinned, &[], n_statements).is_err());

	// --- corrupting any one CHILD's claim leaves the circuit unsatisfiable ---
	//
	// What this establishes, and what it does not. It flips a claim wire while reusing the honest
	// batch proof, and that wire is also absorbed before the batching challenge — so the in-circuit
	// challenger diverges from the proof's and the circuit fails. Measured: deleting the claim-sum
	// gate entirely (`delegated_batch.rs`'s `assert_zero(batched_value - sums)`) leaves this test
	// GREEN. So it pins that a corrupted child claim is rejected, which is worth pinning, but it
	// does not pin WHY, and in particular it does not defend the gate.
	//
	// Two tests do defend it, both by corrupting past the Fiat-Shamir divergence:
	// `a_batched_discharge_accepts_honest_claims_and_rejects_any_corrupt_one` regenerates a
	// dishonest proof for the corrupted set, and `two_level_chain.rs` fails under the same
	// gate-deletion. Both flip when the gate goes, so the coverage exists — it is just not here.
	//
	// Under `Collect` a child publishes NOTHING, so its claim value is not on a `public_value`
	// wire — there are exactly two of those, and they are this level's own collapsed value. This
	// block asserted otherwise for as long as it was unreachable, the batched discharge having
	// refused the constraint system before the test got here.
	//
	// What a child's claim value is, is the last element its run received: `recv_public_claim` is
	// the final read of a verify, so it is the last `recv_one` pair of that child's span. The
	// spans come from the replay, which consumes the recorded inputs child by child.
	let claim_value_wires: Vec<_> = recorded
		.inputs
		.iter()
		.filter(|input| input.kind == "public_value")
		.collect();
	assert_eq!(
		claim_value_wires.len(),
		2,
		"a Collect level publishes one claim: its own collapsed value"
	);

	// This level's own published claim, moved.
	{
		let (mut filler, _) = replay_all(false, None);
		let wire = claim_value_wires[0].wire;
		filler[wire] = Word(filler[wire].0 ^ 1);
		recorded
			.circuit
			.populate_wire_witness(&mut filler)
			.expect_err("a moved collapsed claim must leave the circuit unsatisfiable");
	}

	// And each child's own claim value, inside its span.
	assert_eq!(child_spans.len(), proofs.len(), "one span per child");
	for (child, span) in child_spans.iter().enumerate() {
		let claim = recorded.inputs[span.clone()]
			.iter()
			.rfind(|input| input.kind == "recv_one")
			.expect("a child's run receives its wiring claim last");
		let (mut filler, _) = replay_all(false, None);
		filler[claim.wire] = Word(filler[claim.wire].0 ^ 1);
		assert!(
			recorded.circuit.populate_wire_witness(&mut filler).is_err(),
			"child {child}'s corrupted claim must leave the circuit unsatisfiable"
		);
	}

	// --- and so does a corrupted batch message, past the claims themselves ---
	let (mut filler, _) = replay_all(true, None);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect_err("a corrupted per-operation sum must leave the circuit unsatisfiable");

	// --- the batch section's in-circuit cost, against the uncollapsed shape ---
	let uncollapsed_recorded = record_aggregate(&proofs);
	let collapsed_stat = CircuitStat::collect(&recorded.circuit);
	let uncollapsed_stat = CircuitStat::collect(&uncollapsed_recorded.circuit);
	println!(
		"COLLAPSE cost: gates {} (was {}), AND {} (was {}), BMUL {} (was {})",
		collapsed_stat.n_gates,
		uncollapsed_stat.n_gates,
		collapsed_stat.n_and_constraints,
		uncollapsed_stat.n_and_constraints,
		collapsed_stat.n_bmul_constraints,
		uncollapsed_stat.n_bmul_constraints,
	);
}

/// A build and a replay disagreeing about whether the wiring claim was published fail loudly.
///
/// The channel no longer carries a policy — publishing is the caller's explicit act on both
/// sides — so the divergence that used to be a policy mismatch is now a missing (or extra)
/// `publish_claim`/`fill_published_claim` pair. The wire cursor still catches both directions:
/// the published wires are recorded like any others, so a replay that skips the fill leaves them
/// over, and one that fills wires the build never published runs off the end of the recording.
#[test]
fn a_published_claim_missing_from_the_replay_is_loud() {
	let proved = prove_crc64_message([1, 2, 3, 4]);
	let builder_channel = binius_recursion::Binius64BuilderChannel::<Blake3Merkle>::new();
	let mut channel = proved
		.verifier
		.iop_compiler()
		.as_basefold()
		.expect("the recursion path opens with BaseFold")
		.create_channel(builder_channel);
	let inout = channel.observe_words(proved.witness.inout());
	let claim = proved
		.verifier
		.iop_verifier()
		.verify(&inout, &mut channel)
		.unwrap();
	let mut builder_channel = channel.finish().unwrap();
	builder_channel.publish_claim(&claim.inputs, &claim.claimed);
	let published_wires = 2 * (claim.inputs.len() + 1);
	drop(claim);
	let recorded = builder_channel.build();

	let mut filler = recorded.circuit.new_witness_filler();
	let mut transcript = VerifierTranscript::new(StdChallenger::default(), proved.proof.clone());
	let filler_channel =
		binius_recursion::WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
			&mut transcript,
			&mut filler,
			recorded.inputs.clone(),
		);
	let mut channel = proved
		.verifier
		.iop_compiler()
		.as_basefold()
		.expect("the recursion path opens with BaseFold")
		.create_channel(filler_channel);
	let inout = channel.observe_words(proved.witness.inout());
	let _ = proved
		.verifier
		.iop_verifier()
		.verify(&inout, &mut channel)
		.unwrap();
	// The replay "forgets" `fill_published_claim`: exactly the published wires are left over, so
	// the standard emptiness check every replay driver makes cannot miss it.
	let remaining = channel.finish().unwrap().into_remaining();
	assert_eq!(
		remaining.len(),
		published_wires,
		"the unfilled remainder must be exactly the published claim's wires"
	);
	assert!(
		remaining
			.iter()
			.all(|input| { input.kind == "public_value_input" || input.kind == "public_value" })
	);
}

#[test]
#[should_panic(expected = "the replay asked for more wires than the build recorded")]
fn a_replay_filling_an_unpublished_claim_is_loud() {
	let proved = prove_crc64_message([1, 2, 3, 4]);
	let builder_channel = binius_recursion::Binius64BuilderChannel::<Blake3Merkle>::new();
	let mut channel = proved
		.verifier
		.iop_compiler()
		.as_basefold()
		.expect("the recursion path opens with BaseFold")
		.create_channel(builder_channel);
	let inout = channel.observe_words(proved.witness.inout());
	// The build drops its claim without publishing — the unsound-recording shape the replay
	// below wrongly believes was published.
	let _ = proved
		.verifier
		.iop_verifier()
		.verify(&inout, &mut channel)
		.unwrap();
	let recorded = channel.finish().unwrap().build();

	let mut filler = recorded.circuit.new_witness_filler();
	let mut transcript = VerifierTranscript::new(StdChallenger::default(), proved.proof.clone());
	let filler_channel =
		binius_recursion::WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
			&mut transcript,
			&mut filler,
			recorded.inputs.clone(),
		);
	let mut channel = proved
		.verifier
		.iop_compiler()
		.as_basefold()
		.expect("the recursion path opens with BaseFold")
		.create_channel(filler_channel);
	let inout = channel.observe_words(proved.witness.inout());
	let claim = proved
		.verifier
		.iop_verifier()
		.verify(&inout, &mut channel)
		.unwrap();
	let mut inner = channel.finish().unwrap();
	inner.fill_published_claim(&claim.inputs, claim.claimed);
}

/// The claims reach the batching challenge, so a prover cannot pick them after seeing it.
///
/// [`ClaimsBound`] makes the absorb impossible to *forget* — the discharge will not compile
/// without one — but minting the token is an act of the caller's, not a proof that anything was
/// absorbed. This is the other half: that the in-tree path really does put the claims into the
/// Fiat-Shamir state, so `alpha` moves when they do.
///
/// Two claim sets differing in one element must produce different transcripts. If the absorb were
/// dropped from both sides the two would be byte-identical, and the batch would be proving a
/// statement the prover could choose after the fact.
#[test]
fn the_claims_reach_the_batching_challenge() {
	let fixture = fixture();
	let honest = fixture.claim_elems;

	// One element moved, in the claim's point rather than its value, so this cannot pass by
	// accident through the value gate alone.
	let mut moved = honest.clone();
	moved[0][0] += B128::ONE;
	assert_ne!(honest, moved, "the fixture must actually differ");

	// `observe` feeds the Fiat-Shamir state rather than the proof bytes, so the challenge itself
	// is the observable — which is the thing that matters anyway.
	let alpha_over = |claim_elems: &[Vec<B128>]| -> B128 {
		let mut transcript = ProverTranscript::new(StdChallenger::default());
		for elems in claim_elems {
			transcript.observe().write_scalar_slice(elems);
		}
		binius_ip_prover::channel::IPProverChannel::<B128>::sample(&mut transcript)
	};

	assert_ne!(
		alpha_over(&honest),
		alpha_over(&moved),
		"moving a claim must move the batching challenge drawn after it"
	);
	// And the same claims must give the same challenge, or the inequality above says nothing.
	assert_eq!(alpha_over(&honest), alpha_over(&honest));
}

/// Corrupting ANY section of a claim's point is rejected — named section by section.
///
/// The sweep above flips index 0, which is a batching challenge, so it says nothing about the
/// sections further
/// in. That matters most for the two the outer shift axis added: if `s_outer` or `v_outer` were
/// read at a fixed point rather than as axes — which is exactly what the argument used to do — a
/// claim could be moved there for free and every existing test would still pass.
///
/// Each corruption gets a proof generated FOR the corrupted set, so this is past the Fiat-Shamir
/// divergence: the prover is not fighting a transcript mismatch, it is being asked to prove a
/// statement the basis does not support.
#[test]
fn corrupting_any_section_of_a_claims_point_is_rejected() {
	let fixture = fixture();
	let inner_cs = fixture.inner.verifier.constraint_system();
	let layout = MonsterEvalLayout::for_constraint_system(inner_cs, InoutSegment::Public);

	// The flat layout `DelegatedClaim::parse` reads, section by section, as offsets.
	let mut sections: Vec<(&str, usize, usize)> = Vec::new();
	let mut off = 0usize;
	let mut push = |name, len, off: &mut usize| {
		sections.push((name, *off, len));
		*off += len;
	};
	push("operation_batch", LOG_OPERATION_COUNT, &mut off);
	push("operand_batch", LOG_MAX_ARITY, &mut off);
	push("r_x'[zero]", layout.zero_r_x_prime_len, &mut off);
	push("r_x'[bitand]", layout.bitand_r_x_prime_len, &mut off);
	push("r_x'[intmul]", layout.intmul_r_x_prime_len, &mut off);
	push("r_x'[binmul]", layout.binmul_r_x_prime_len, &mut off);
	push("r_s", layout.r_s_len, &mut off);
	push("r_v", layout.r_v_len, &mut off);
	push("r_s_outer", layout.r_s_len, &mut off);
	push("r_v_outer", layout.r_v_len, &mut off);
	push("r_y", layout.r_y_len, &mut off);
	push("r_segment", 1, &mut off);
	assert_eq!(off, layout.point_len(), "the sections must tile the point exactly");

	// The two the widening added must be present, or this sweep is the old one with more names.
	for name in ["r_s_outer", "r_v_outer"] {
		let (_, _, len) = sections
			.iter()
			.find(|(n, ..)| *n == name)
			.expect("section present");
		assert!(*len > 0, "{name} must be a real section, or the outer axis goes untested");
	}

	for (name, offset, len) in sections {
		if len == 0 {
			continue; // an operation with no constraints contributes no section
		}
		let mut corrupt = fixture.claim_elems.clone();
		corrupt[0][offset] += B128::ONE;
		let dishonest = prove_batch(&fixture, &corrupt);
		assert!(
			verify_batch(&fixture, &corrupt, dishonest).is_err(),
			"moving a claim in section {name} (point index {offset}) must be rejected"
		);
	}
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
