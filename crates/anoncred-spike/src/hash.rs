//! The statement's hash, swappable between SHA-256 and BLAKE3.
//!
//! Both are used as a raw two-to-one compression over a 16-word block, which
//! is what a Merkle node needs and what `blake3::ref_compress` is documented
//! for ("callers that use a raw 2-to-1 compression as a tweakable hash").
//!
//! For BLAKE3 the tweak is fixed at `counter = 0`, `block_len = 64`,
//! `flags = PARENT` — the flag BLAKE3 itself uses for interior tree nodes.

use binius_circuits::{blake3, sha256};
use binius_core::word::Word;
use binius_frontend::{CircuitBuilder, Wire};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Hash {
    Sha256,
    Blake3,
}

/// BLAKE3 is the default, on measurement rather than taste: at depth 20 it
/// costs 7,884 AND constraints against SHA-256's 16,901 (2.14x fewer), builds
/// its witness 4x faster, proves 23% faster in-browser, and yields a slightly
/// smaller proof. See `RESULTS.md`.
///
/// Note what is being used: BLAKE3's COMPRESSION FUNCTION as a tweakable
/// two-to-one hash, not BLAKE3 the hash function. Any security argument must
/// be about the compression function.
impl Default for Hash {
    fn default() -> Self {
        Hash::Blake3
    }
}

impl Hash {
    pub fn name(self) -> &'static str {
        match self {
            Hash::Sha256 => "sha256",
            Hash::Blake3 => "blake3",
        }
    }

    pub fn iv(self) -> [u32; 8] {
        match self {
            Hash::Sha256 => [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            Hash::Blake3 => blake3::IV,
        }
    }

    pub fn iv_wires(self, b: &CircuitBuilder) -> [Wire; 8] {
        let iv = self.iv();
        std::array::from_fn(|i| b.add_constant(Word(iv[i] as u64)))
    }

    /// Off-circuit, for witness generation. Must agree with `compress` exactly.
    pub fn compress_native(self, cv: [u32; 8], m: [u32; 16]) -> [u32; 8] {
        match self {
            Hash::Sha256 => sha256::ref_compress(cv, m),
            Hash::Blake3 => blake3::ref_compress(&cv, &m, 0, 64, blake3::PARENT),
        }
    }

    /// In-circuit.
    pub fn compress(self, b: &CircuitBuilder, cv: [Wire; 8], m: [Wire; 16]) -> [Wire; 8] {
        match self {
            Hash::Sha256 => sha256::sha256_compress(b, sha256::State(cv), m).0,
            Hash::Blake3 => {
                let counter = b.add_constant(Word::ZERO);
                let block_len = b.add_constant(Word(64));
                let flags = b.add_constant(Word(blake3::PARENT as u64));
                blake3::blake3_compress(b, cv, m, counter, block_len, flags)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The off-circuit reference and the in-circuit compression must agree, or
    /// every witness this spike builds is silently wrong for one of them.
    #[test]
    fn native_and_circuit_agree() {
        for h in [Hash::Sha256, Hash::Blake3] {
            let m: [u32; 16] = std::array::from_fn(|i| (i as u32).wrapping_mul(0x9e3779b9) ^ 0x5a5a);
            let expected = h.compress_native(h.iv(), m);

            let b = CircuitBuilder::new();
            let cv = h.iv_wires(&b);
            let mw: [Wire; 16] = std::array::from_fn(|_| b.add_witness());
            let out = h.compress(&b, cv, mw);
            let pub_out: [Wire; 8] = std::array::from_fn(|_| b.add_inout());
            for i in 0..8 {
                b.assert_eq("agree", out[i], pub_out[i]);
            }
            let circuit = b.build();
            let mut w = circuit.new_witness_filler();
            for i in 0..16 {
                w[mw[i]] = Word(m[i] as u64);
            }
            for i in 0..8 {
                w[pub_out[i]] = Word(expected[i] as u64);
            }
            assert!(
                circuit.populate_wire_witness(&mut w).is_ok(),
                "{} native/circuit mismatch",
                h.name()
            );
        }
    }

    /// The two hashes must not coincide, or a "swap" would prove nothing.
    #[test]
    fn the_two_hashes_differ() {
        let m = [7u32; 16];
        assert_ne!(
            Hash::Sha256.compress_native(Hash::Sha256.iv(), m),
            Hash::Blake3.compress_native(Hash::Blake3.iv(), m)
        );
    }
}
