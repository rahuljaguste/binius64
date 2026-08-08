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
	// The wide reject side, not just the accept side: 256 is admitted, 257 is not.
	let (over_cs, _) = sample_circuit();
	assert!(
		ZKVerifier::<GhashSq256b, Sha512HashSuite>::from_untrusted_parts(
			over_cs,
			LOG_INV_RATE,
			SECURITY_BITS_WIDE + 1,
		)
		.is_err(),
		"one past the wide ceiling must be rejected"
	);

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

/// A crafted verifier payload must be rejected, not panic.
///
/// `deserialize` reads `log_inv_rate` and `security_bits` off the wire and hands them to
/// `setup_with_security_bits`, which treats them as setup preconditions and asserts they are
/// non-zero — zero would otherwise yield a verifier with no FRI query phase at all. That makes
/// the deserialization path the trust boundary: without an explicit check, a payload with either
/// field zeroed turns into a panic rather than a `SerializationError`.
#[test]
fn crafted_verifier_payload_is_rejected_not_panicked() {
	use std::panic::AssertUnwindSafe;

	use binius_utils::{DeserializeBytes, SerializeBytes};

	let (cs, _) = sample_circuit();
	let verifier =
		ZKVerifier::<B128, StdHashSuite>::setup_with_security_bits(cs, LOG_INV_RATE, SECURITY_BITS)
			.expect("setup");
	let mut buf = Vec::new();
	verifier.serialize(&mut buf).expect("serialize");
	let n = buf.len();

	// `usize` serializes as four bytes, so the tail is [log_inv_rate: u32][security_bits: u32].
	for (field, range) in [("log_inv_rate", n - 8..n - 4), ("security_bits", n - 4..n)] {
		let mut crafted = buf.clone();
		crafted[range].fill(0);

		let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
			ZKVerifier::<B128, StdHashSuite>::deserialize(&crafted[..])
		}));
		match outcome {
			Ok(Ok(_)) => panic!("{field}=0 must not produce a verifier"),
			Ok(Err(_)) => {}
			Err(_) => panic!("{field}=0 panicked; it must return an error"),
		}
	}
}

/// A verifier payload written by one configuration must not panic when read as another.
///
/// The payload carries the constraint system, the inverse rate and the security level — but not
/// `F` or `H`, which are the reader's compile-time choice. So bytes written by the narrow
/// configuration can be handed to the wide one. `ConstraintSystem::validate` only guarantees a
/// public segment of `MIN_WORDS_PER_SEGMENT` (2) words, which is short of the four a 256-bit
/// element needs, so such a payload reaches the public-segment assert in setup.
#[test]
fn narrow_payload_read_as_wide_is_rejected_not_panicked() {
	use std::panic::AssertUnwindSafe;

	use binius_utils::{DeserializeBytes, SerializeBytes};

	// The smallest public segment `validate()` permits: two words.
	let circuit = CircuitBuilder::new();
	let a = circuit.add_inout();
	let b = circuit.add_witness();
	circuit.assert_eq("id", a, b);
	let built = circuit.build();
	let mut w = built.new_witness_filler();
	w[a] = Word(0x1234);
	w[b] = Word(0x1234);
	built.populate_wire_witness(&mut w).expect("populate");
	let tiny_cs = built.constraint_system().clone();
	assert_eq!(tiny_cs.log_public_words(), 1, "the premise: one below what 256-bit needs");

	let narrow = ZKVerifier::<B128, StdHashSuite>::setup_with_security_bits(
		tiny_cs,
		LOG_INV_RATE,
		SECURITY_BITS,
	)
	.expect("narrow setup accepts a two-word public segment");
	let mut buf = Vec::new();
	narrow.serialize(&mut buf).expect("serialize");

	let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
		ZKVerifier::<GhashSq256b, Sha512HashSuite>::deserialize(&buf[..])
	}));
	match outcome {
		Ok(Ok(_)) => panic!("a two-word public segment must not build a wide verifier"),
		Ok(Err(_)) => {}
		Err(_) => panic!("reading a narrow payload as wide panicked; it must return an error"),
	}
}

/// `ZKProver` has its own serialization, and it rebuilds a verifier from the payload.
///
/// It previously called the defaulting `ZKVerifier::setup`, so it carried none of the guards on
/// the verifier's own `deserialize` and silently restored the narrow security level — the same
/// two defects fixed there, still reachable through the prover. Both now route through
/// `ZKVerifier::from_untrusted_parts`, so the checks cannot drift apart.
#[test]
fn zk_prover_serialization_matches_the_verifier() {
	use std::panic::AssertUnwindSafe;

	use binius_utils::{DeserializeBytes, SerializeBytes};

	let (cs, _) = sample_circuit();
	let verifier = ZKVerifier::<GhashSq256b, Sha512HashSuite>::setup_with_security_bits(
		cs,
		LOG_INV_RATE,
		SECURITY_BITS_WIDE,
	)
	.expect("wide zk verifier");
	let prover =
		ZKProver::<PackedGhashSq1x256b, Sha512HashSuite>::setup(&verifier).expect("zk prover");

	let mut buf = Vec::new();
	prover.serialize(&mut buf).expect("serialize");

	// The level survives the round trip.
	let restored = ZKProver::<PackedGhashSq1x256b, Sha512HashSuite>::deserialize(&buf[..])
		.expect("deserialize");
	assert_eq!(restored.security_bits(), SECURITY_BITS_WIDE);

	// A crafted payload must error rather than panic.
	let mut crafted = buf.clone();
	let rate_at = find_rate_offset();
	crafted[rate_at..rate_at + 4].fill(0);
	let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
		ZKProver::<PackedGhashSq1x256b, Sha512HashSuite>::deserialize(&crafted[..])
	}));
	match outcome {
		Ok(Ok(_)) => panic!("log_inv_rate=0 must not produce a prover"),
		Ok(Err(_)) => {}
		Err(_) => panic!("log_inv_rate=0 panicked; it must return an error"),
	}
}

/// Locates the `log_inv_rate` field by re-serializing a verifier payload prefix.
fn find_rate_offset() -> usize {
	// The prover payload is [version: u32][constraint system][log_inv_rate: u32]
	// [security_bits: u32][key collection]. Rather than parse, rebuild the prefix and measure it.
	let (cs, _) = sample_circuit();
	let v = ZKVerifier::<GhashSq256b, Sha512HashSuite>::setup_with_security_bits(
		cs,
		LOG_INV_RATE,
		SECURITY_BITS_WIDE,
	)
	.expect("setup");
	let mut probe = Vec::new();
	use binius_utils::SerializeBytes;
	v.serialize(&mut probe).expect("serialize");
	// The verifier payload is the same prefix shape, so log_inv_rate sits 8 bytes from its end.
	probe.len() - 8
}

/// An out-of-range inverse rate must be rejected, not reach a release-mode assert.
///
/// `BaseFoldVerifierCompiler::new` adds `log_inv_rate` to the longest oracle message and hands
/// the total to `BinarySubspace::with_dim`, whose `assert!(dim <= F::DEGREE)` fires in release.
/// `usize` serializes as four bytes, so a payload can carry values far beyond any real rate.
#[test]
fn out_of_range_parameters_are_rejected() {
	use binius_core::constraint_system::ConstraintSystem;

	let (cs, _) = sample_circuit();

	// The band that matters. An earlier bound of `>= F::DEGREE` let all of these through, and
	// each fails a different way: 120/127 hit `BinarySubspace::with_dim`, 64 hits the Merkle
	// scheme's layer-depth assert, and 100 overflows a shift that release wraps -- building a
	// verifier whose FRI parameters do not match the security it reports. A test that only
	// covered values above the degree passed while the whole band was open.
	for rate in [
		17usize,
		32,
		64,
		100,
		120,
		127,
		200,
		1 << 31,
		u32::MAX as usize,
	] {
		let r = ZKVerifier::<B128, StdHashSuite>::from_untrusted_parts(
			ConstraintSystem::clone(&cs),
			rate,
			SECURITY_BITS,
		);
		assert!(r.is_err(), "log_inv_rate={rate} must be rejected");
	}
	// The ceiling itself is accepted, so the bound is inclusive as documented.
	assert!(
		ZKVerifier::<B128, StdHashSuite>::from_untrusted_parts(
			ConstraintSystem::clone(&cs),
			ZKVerifier::<B128, StdHashSuite>::MAX_UNTRUSTED_LOG_INV_RATE,
			SECURITY_BITS,
		)
		.is_ok(),
		"the documented ceiling must be admitted"
	);
	// `security_bits` is bounded above too: the query count scales with it, and the prover turns
	// each query into a blinding wire, so an unchecked four-byte field buys billions of them.
	for bits in [129usize, 100_000, u32::MAX as usize] {
		let r = ZKVerifier::<B128, StdHashSuite>::from_untrusted_parts(
			ConstraintSystem::clone(&cs),
			LOG_INV_RATE,
			bits,
		);
		assert!(r.is_err(), "security_bits={bits} must be rejected for B128 (degree 128)");
	}

	// Legitimate parameters still work, at the ceiling as well as below it.
	assert!(
		ZKVerifier::<B128, StdHashSuite>::from_untrusted_parts(
			ConstraintSystem::clone(&cs),
			LOG_INV_RATE,
			SECURITY_BITS
		)
		.is_ok()
	);
	let (wide_cs, _) = sample_circuit();
	assert!(
		ZKVerifier::<GhashSq256b, Sha512HashSuite>::from_untrusted_parts(
			wide_cs,
			LOG_INV_RATE,
			SECURITY_BITS_WIDE
		)
		.is_ok(),
		"the wide budget sits exactly at the ceiling and must be admitted"
	);
}
