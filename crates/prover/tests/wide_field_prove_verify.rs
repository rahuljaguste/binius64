// Copyright 2026 The Binius Developers

//! End-to-end coverage for the wide configuration: `GF(2^256)` challenges, SHA-512 commitments,
//! a SHA-512 Fiat-Shamir challenger, and the wide FRI query budget.
//!
//! The generic paths this exercises have no other coverage: the ring-switch fold at the
//! 256-bit table count (derived from `RingSwitchWidth`), witness packing at four words per
//! element, and the `From<u128>` BinMul coercion into the extension field. A prover/verifier
//! disagreement in any of them would otherwise go unnoticed until the first real instantiation.

use binius_core::{
	constraint_system::{ConstraintSystem, ValueVec},
	word::Word,
};
use binius_field::{
	BinaryField128bGhash as B128, GhashSq256b, PackedGhashSq1x256b, arch::OptimalPackedB128,
};
use binius_frontend::CircuitBuilder;
use binius_hash::{Sha512HashSuite, StdHashSuite};
use binius_prover::{Prover, zk_config::ZKProver};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
	SECURITY_BITS, SECURITY_BITS_WIDE, Verifier,
	config::{StdChallenger, WideChallenger},
	zk_config::ZKVerifier,
};
use rand::{SeedableRng, rngs::StdRng};

const LOG_INV_RATE: usize = 1;

/// AND, IMUL and BMUL constraints, so all three reductions run. The public section is eight
/// words, which is the minimum that fills a whole number of 256-bit elements.
fn sample_circuit() -> (ConstraintSystem, ValueVec) {
	let circuit = CircuitBuilder::new();

	let inouts: Vec<_> = (0..8).map(|_| circuit.add_inout()).collect();

	let and_wires: Vec<_> = (0..8)
		.map(|i| {
			let (x, y, z) = (circuit.add_witness(), circuit.add_witness(), circuit.add_witness());
			circuit.assert_eq(format!("and_{i}"), circuit.band(x, y), z);
			(x, y, z)
		})
		.collect();

	let imul_wires: Vec<_> = (0..4)
		.map(|_| {
			let (a, b) = (circuit.add_witness(), circuit.add_witness());
			let (hi, lo) = circuit.imul(a, b);
			circuit.force_commit(hi);
			circuit.force_commit(lo);
			(a, b)
		})
		.collect();

	let bmul_wires: Vec<_> = (0..4)
		.map(|_| {
			let wires = [
				circuit.add_witness(),
				circuit.add_witness(),
				circuit.add_witness(),
				circuit.add_witness(),
			];
			let (c_lo, c_hi) = circuit.bmul(wires[0], wires[1], wires[2], wires[3]);
			circuit.force_commit(c_lo);
			circuit.force_commit(c_hi);
			wires
		})
		.collect();

	let circuit = circuit.build();
	let mut w = circuit.new_witness_filler();

	for (i, wire) in inouts.iter().enumerate() {
		w[*wire] = Word(i as u64);
	}
	for (i, &(x, y, z)) in and_wires.iter().enumerate() {
		let xv = Word(0x0123_4567_89AB_CDEFu64 ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
		let yv = Word(0xFEDC_BA98_7654_3210u64 ^ (i as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F));
		w[x] = xv;
		w[y] = yv;
		w[z] = xv & yv;
	}
	for (i, &(a, b)) in imul_wires.iter().enumerate() {
		w[a] = Word(0xDEAD_BEEF_0000_0001u64.wrapping_add(i as u64));
		w[b] = Word(0x1234_5678_9ABC_DEF0u64.wrapping_add(i as u64));
	}
	for (i, wires) in bmul_wires.iter().enumerate() {
		for (j, &wire) in wires.iter().enumerate() {
			w[wire] = Word(((i * 4 + j) as u64).wrapping_mul(0xA5A5_5A5A_1234_9876));
		}
	}

	circuit
		.populate_wire_witness(&mut w)
		.expect("witness generation");
	(circuit.constraint_system().clone(), w.into_value_vec())
}

/// The transparent path over `GF(2^256)` with SHA-512 commitments and the wide query budget.
#[test]
fn wide_field_prove_verify() {
	let (cs, witness) = sample_circuit();

	let verifier = Verifier::<GhashSq256b, Sha512HashSuite>::setup_with_security_bits(
		cs,
		LOG_INV_RATE,
		SECURITY_BITS_WIDE,
	)
	.expect("verifier setup");
	let prover = Prover::<PackedGhashSq1x256b, Sha512HashSuite>::setup(verifier.clone())
		.expect("prover setup");

	let mut transcript = ProverTranscript::new(WideChallenger::default());
	prover.prove(&witness, &mut transcript).expect("prove");

	let mut verifier_transcript = transcript.into_verifier();
	verifier
		.verify(witness.public(), &mut verifier_transcript)
		.expect("verify");
	// A verifier that accepts while leaving transcript bytes unread has skipped checks.
	verifier_transcript.finalize().expect("transcript consumed");
}

/// The same configuration must reject a public input the proof was not built from. Without this,
/// the acceptance test above could pass vacuously.
#[test]
fn wide_field_rejects_wrong_public_input() {
	let (cs, witness) = sample_circuit();

	let verifier = Verifier::<GhashSq256b, Sha512HashSuite>::setup_with_security_bits(
		cs,
		LOG_INV_RATE,
		SECURITY_BITS_WIDE,
	)
	.expect("verifier setup");
	let prover = Prover::<PackedGhashSq1x256b, Sha512HashSuite>::setup(verifier.clone())
		.expect("prover setup");

	let mut transcript = ProverTranscript::new(WideChallenger::default());
	prover.prove(&witness, &mut transcript).expect("prove");

	let mut public = witness.public().to_vec();
	public[0] = Word(public[0].as_u64() ^ 1);

	let mut verifier_transcript = transcript.into_verifier();
	assert!(
		verifier.verify(&public, &mut verifier_transcript).is_err(),
		"a corrupted public input must be rejected"
	);
}

/// The zero-knowledge path over `GF(2^256)`. The inner Binius64 oracles and the outer Spartan
/// oracles share one BaseFold commitment, so field, hash and query budget all move together.
#[test]
fn wide_field_zk_prove_verify() {
	let (cs, witness) = sample_circuit();

	let zk_verifier = ZKVerifier::<GhashSq256b, Sha512HashSuite>::setup_with_security_bits(
		cs,
		LOG_INV_RATE,
		SECURITY_BITS_WIDE,
	)
	.expect("zk verifier setup");
	let zk_prover = ZKProver::<PackedGhashSq1x256b, Sha512HashSuite>::setup(&zk_verifier)
		.expect("zk prover setup");

	let mut rng = StdRng::seed_from_u64(0);
	let mut transcript = ProverTranscript::new(WideChallenger::default());
	zk_prover
		.prove(&witness, &mut rng, &mut transcript)
		.expect("zk prove");

	let mut verifier_transcript = transcript.into_verifier();
	zk_verifier
		.verify(witness.public(), &mut verifier_transcript)
		.expect("zk verify");
}

/// The zero-knowledge path must also reject a wrong public input.
#[test]
fn wide_field_zk_rejects_wrong_public_input() {
	let (cs, witness) = sample_circuit();

	let zk_verifier = ZKVerifier::<GhashSq256b, Sha512HashSuite>::setup_with_security_bits(
		cs,
		LOG_INV_RATE,
		SECURITY_BITS_WIDE,
	)
	.expect("zk verifier setup");
	let zk_prover = ZKProver::<PackedGhashSq1x256b, Sha512HashSuite>::setup(&zk_verifier)
		.expect("zk prover setup");

	let mut rng = StdRng::seed_from_u64(0);
	let mut transcript = ProverTranscript::new(WideChallenger::default());
	zk_prover
		.prove(&witness, &mut rng, &mut transcript)
		.expect("zk prove");

	let mut public = witness.public().to_vec();
	public[0] = Word(public[0].as_u64() ^ 1);

	let mut verifier_transcript = transcript.into_verifier();
	assert!(
		zk_verifier
			.verify(&public, &mut verifier_transcript)
			.is_err(),
		"a corrupted public input must be rejected"
	);
}

/// The narrow configuration must keep working through the same generic code, so a regression in
/// the wide path cannot be mistaken for a change in shared machinery.
#[test]
fn narrow_field_control_still_verifies() {
	let (cs, witness) = sample_circuit();

	let verifier =
		Verifier::<B128, StdHashSuite>::setup_with_security_bits(cs, LOG_INV_RATE, SECURITY_BITS)
			.expect("verifier setup");
	let prover =
		Prover::<OptimalPackedB128, StdHashSuite>::setup(verifier.clone()).expect("prover setup");

	let mut transcript = ProverTranscript::new(StdChallenger::default());
	prover.prove(&witness, &mut transcript).expect("prove");

	let mut verifier_transcript = transcript.into_verifier();
	verifier
		.verify(witness.public(), &mut verifier_transcript)
		.expect("verify");
	verifier_transcript.finalize().expect("transcript consumed");
}

/// Malformed-proof rejection, at both configurations.
///
/// Appended garbage is the case that motivated `Verifier::verify`'s consumed-in-full check: the
/// trailing bytes are never read, so they never enter the Fiat-Shamir state, and without that
/// check two distinct byte strings verify against the same statement.
#[test]
fn malformed_proofs_are_rejected() {
	macro_rules! accepts {
		($field:ty, $packed:ty, $suite:ty, $challenger:ty, $damage:expr) => {{
			let (cs, witness) = sample_circuit();
			let verifier = Verifier::<$field, $suite>::setup(cs, LOG_INV_RATE).expect("setup");
			let prover = Prover::<$packed, $suite>::setup(verifier.clone()).expect("prover setup");

			let mut transcript = ProverTranscript::new(<$challenger>::default());
			prover.prove(&witness, &mut transcript).expect("prove");
			let mut bytes = transcript.finalize();
			($damage)(&mut bytes);

			let mut vt = VerifierTranscript::new(<$challenger>::default(), bytes);
			verifier.verify(witness.public(), &mut vt).is_ok()
		}};
	}

	let flip: fn(&mut Vec<u8>) = |b| {
		let mid = b.len() / 2;
		b[mid] ^= 1;
	};
	let truncate: fn(&mut Vec<u8>) = |b| {
		b.truncate(b.len() - 1);
	};
	let append: fn(&mut Vec<u8>) = |b| b.extend_from_slice(&[0xAA; 32]);

	for (name, damage) in [
		("flipped byte", flip),
		("truncated", truncate),
		("appended garbage", append),
	] {
		assert!(
			!accepts!(B128, OptimalPackedB128, StdHashSuite, StdChallenger, damage),
			"narrow: {name} proof must be rejected"
		);
		assert!(
			!accepts!(GhashSq256b, PackedGhashSq1x256b, Sha512HashSuite, WideChallenger, damage),
			"wide: {name} proof must be rejected"
		);
	}
}

/// The trace-length accessor must follow the challenge field, not `B128`.
///
/// `Verifier::log_witness_elems` forwards to the generic `log_witness_elems_for::<F>`. It once
/// forwarded to the `B128`-only accessor, which returned the narrow answer for every `F` — a
/// silent off-by-one at any field wider than 128 bits. Nothing in the repo calls it, so no
/// prove/verify test would have caught the regression: the internal path uses the generic form
/// directly and never goes through this accessor.
#[test]
fn log_witness_elems_follows_the_challenge_field() {
	let (narrow_cs, _) = sample_circuit();
	let (wide_cs, _) = sample_circuit();

	let narrow = Verifier::<B128, StdHashSuite>::setup_with_security_bits(
		narrow_cs,
		LOG_INV_RATE,
		SECURITY_BITS,
	)
	.expect("verifier setup");
	let wide = Verifier::<GhashSq256b, Sha512HashSuite>::setup_with_security_bits(
		wide_cs,
		LOG_INV_RATE,
		SECURITY_BITS_WIDE,
	)
	.expect("verifier setup");

	// The committed word count is a property of the constraint system, so it is identical. The
	// element count is not: 2 words fit in a 128-bit element, 4 in a 256-bit one.
	assert_eq!(narrow.log_witness_words(), wide.log_witness_words());
	assert_eq!(narrow.log_witness_elems(), narrow.log_witness_words() - 1);
	assert_eq!(wide.log_witness_elems(), wide.log_witness_words() - 2);
}

/// Serializing a ZK verifier must preserve the security level it was built with.
///
/// Version 1 of the format carried only the constraint system and the inverse rate, and
/// `deserialize` called the defaulting `setup`. A verifier built at `SECURITY_BITS_WIDE` came
/// back at `SECURITY_BITS`: a silent downgrade from 617 FRI queries to 232, with nothing in the
/// type or the API to signal it. The round-trip is the only place this shows up, so no
/// prove/verify test covered it.
#[test]
fn zk_verifier_serialization_preserves_the_security_level() {
	use binius_utils::{DeserializeBytes, SerializeBytes};

	let (cs, _) = sample_circuit();
	let wide = ZKVerifier::<GhashSq256b, Sha512HashSuite>::setup_with_security_bits(
		cs,
		LOG_INV_RATE,
		SECURITY_BITS_WIDE,
	)
	.expect("wide zk setup");

	let mut buf = Vec::new();
	wide.serialize(&mut buf).expect("serialize");
	let restored =
		ZKVerifier::<GhashSq256b, Sha512HashSuite>::deserialize(&buf[..]).expect("deserialize");

	assert_eq!(restored.security_bits(), SECURITY_BITS_WIDE);
	assert_eq!(restored.log_inv_rate(), wide.log_inv_rate());

	// The query count is what the level actually buys, so check the derived state too rather
	// than just the field that was round-tripped.
	let queries = |v: &ZKVerifier<GhashSq256b, Sha512HashSuite>| {
		v.basefold_compiler().fri_params().n_test_queries()
	};
	assert_eq!(queries(&restored), queries(&wide));

	// And confirm the wide budget is genuinely distinguishable from the narrow one, so the
	// assertions above could actually fail.
	let (cs2, _) = sample_circuit();
	let narrow = ZKVerifier::<GhashSq256b, Sha512HashSuite>::setup_with_security_bits(
		cs2,
		LOG_INV_RATE,
		SECURITY_BITS,
	)
	.expect("narrow-budget setup");
	assert_ne!(queries(&narrow), queries(&wide));
}
