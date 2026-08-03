// Copyright 2025 Irreducible Inc.
//! Specifies standard trait implementations and parameters.

use binius_core::word::Word;
use binius_field::{
	AESTowerField8b, BinaryField, BinaryField1b, BinaryField128bGhash, ExtensionField, Field,
};
use binius_hash::{StdDigest, WideDigest};
use binius_transcript::fiat_shamir::{Challenger, HasherChallenger};
use binius_utils::checked_arithmetics::checked_log_2;

// Exports the binary fields that this system uses
pub type B1 = BinaryField1b;
pub type B128 = BinaryField128bGhash;

/// The intention of this trait is to capture the moment when a StandardChallenger type is changed.
pub trait ChallengerWithName: Challenger {
	const NAME: &'static str;
}

impl ChallengerWithName for HasherChallenger<StdDigest> {
	const NAME: &'static str = "HasherChallenger<Sha256>";
}

impl ChallengerWithName for HasherChallenger<WideDigest> {
	const NAME: &'static str = "HasherChallenger<Sha512>";
}

/// The default [`binius_transcript::fiat_shamir::Challenger`] implementation.
pub type StdChallenger = HasherChallenger<StdDigest>;

/// Fiat-Shamir challenger over the wide digest.
///
/// The transcript chain bounds soundness the same way the Merkle commitment does — a collision
/// lets a prover equivocate on challenges — so a configuration using [`Sha512HashSuite`] for
/// commitments must use this challenger as well, or the narrow hash remains the binding term.
///
/// [`Sha512HashSuite`]: binius_hash::Sha512HashSuite
pub type WideChallenger = HasherChallenger<WideDigest>;

/// log2 of the number of [`Word`]s packed into one field element.
pub const LOG_WORDS_PER_ELEM: usize = checked_log_2(B128::N_BITS) - Word::LOG_BITS;

/// log2 of the number of [`Word`]s packed into one element of the challenge field `F`.
///
/// The prover's witness packing, the verifier's public-input encoding, and the committed trace
/// length all depend on this. They must agree exactly — a mismatch produces a malformed proof
/// rather than a failed check — so every site derives it from here rather than recomputing it.
#[inline]
pub const fn log_words_per_elem<F: BinaryField>() -> usize {
	// Guard the subtraction: a field narrower than one word would underflow into a huge value
	// rather than fail, and every packing site derives its chunk size from this.
	assert!(F::N_BITS >= 1 << Word::LOG_BITS, "the challenge field must be at least one word wide");
	checked_log_2(F::N_BITS) - Word::LOG_BITS
}

/// Packs `words` little-endian into one `F`: word `k` occupies bits `[64k, 64k+64)` of the
/// element's [`BinaryField1b`] basis expansion. A slice shorter than [`log_words_per_elem`] worth
/// of words zero-fills the remaining bases.
///
/// The verifier's public-input encoding and the prover's witness packing must agree on this bit
/// order exactly, so both call this rather than reimplementing it.
#[inline]
pub fn pack_words_into_elem<F>(words: &[Word]) -> F
where
	F: BinaryField + ExtensionField<BinaryField1b>,
{
	F::from_bases(words.iter().flat_map(|word| {
		let bits = word.as_u64();
		(0..1 << Word::LOG_BITS).map(move |i| {
			if (bits >> i) & 1 == 1 {
				BinaryField1b::ONE
			} else {
				BinaryField1b::ZERO
			}
		})
	}))
}

pub const PROVER_SMALL_FIELD_ZEROCHECK_CHALLENGES: [AESTowerField8b; 3] = [
	AESTowerField8b::new(0x2),
	AESTowerField8b::new(0x4),
	AESTowerField8b::new(0x10),
];
