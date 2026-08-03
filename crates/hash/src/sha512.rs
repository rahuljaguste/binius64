// Copyright 2026 The Binius Developers

//! SHA-512 compression function for use in Merkle tree constructions.
//!
//! This is the wide counterpart of [`crate::sha256`], for configurations that need more than
//! 128-bit collision resistance from the commitment.
//!
//! A 64-byte digest gives 256-bit classical collision resistance by the birthday bound. The
//! quantum figure depends on which cost model is assumed and is not settled: the Brassard-Hoyer-
//! Tapp query metric gives 2^(n/3), so 2^128 here against 2^85 for SHA-256, while accountings
//! that charge for memory or circuit depth put both substantially higher. Sizing to the BHT
//! metric is the conservative choice, not the only defensible one.
//!
//! Two 64-byte digests are exactly one 128-byte SHA-512 block, so an inner node still costs a
//! single compression — the same as SHA-256, whose two 32-byte digests fill one 64-byte block.

use std::mem::MaybeUninit;

use binius_utils::rayon::iter::{
	IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator,
};
use bytemuck::{bytes_of_mut, must_cast};
use digest::Digest;
use sha2::{Sha512, block_api::compress512, digest::Output};

use super::{
	binary_merkle_tree::HashSuite, compress::CompressionFunction,
	parallel_compression::ParallelPseudoCompression, parallel_digest::ParallelDigestAdapter,
};

/// A two-to-one compression function for SHA-512 digests.
///
/// Mirrors [`crate::sha256::Sha256Compression`]: the initial state is derived from a domain
/// separation tag rather than the standard IV, and the two child digests are compressed as one
/// raw block. The advanced state is serialized in native word order, so this is a pseudo-
/// compression rather than a standard SHA-512 digest — prover and verifier only need to agree.
#[derive(Debug, Clone)]
pub struct Sha512Compression {
	initial_state: [u64; 8],
}

impl Default for Sha512Compression {
	fn default() -> Self {
		let initial_state_bytes = Sha512::digest(b"BINIUS SHA-512 COMPRESS");
		let mut initial_state = [0u64; 8];
		bytes_of_mut(&mut initial_state).copy_from_slice(&initial_state_bytes);
		Self { initial_state }
	}
}

impl CompressionFunction<Output<Sha512>, 2> for Sha512Compression {
	fn compress(&self, input: [Output<Sha512>; 2]) -> Output<Sha512> {
		let mut ret = self.initial_state;
		let mut block = [0u8; 128];
		block[..64].copy_from_slice(input[0].as_slice());
		block[64..].copy_from_slice(input[1].as_slice());
		compress512(&mut ret, &[block]);
		must_cast::<[u64; 8], [u8; 64]>(ret).into()
	}
}

/// SHA-512 [`HashSuite`]: SHA-512 leaves and a SHA-512 compression function for inner nodes.
#[derive(Debug, Clone, Default)]
pub struct Sha512HashSuite;

impl HashSuite for Sha512HashSuite {
	type LeafHash = Sha512;
	type Compression = Sha512Compression;
	type ParLeafHash = ParallelDigestAdapter<Sha512>;
	type ParCompression = ParallelSha512Compression;
}

/// Parallel SHA-512 two-to-one compression for the inner nodes of a Merkle tree.
///
/// Unlike SHA-256, which has an interleaved four-way block kernel here, this distributes the
/// scalar compression across rayon tasks. Aarch64 (ARMv8.2) and x86 both provide SHA-512
/// acceleration inside `compress512`, so the per-node cost is already close to one hardware
/// compression; an interleaved kernel would be the next optimization if this shows up in profiles.
#[derive(Debug, Clone, Default)]
pub struct ParallelSha512Compression {
	compression: Sha512Compression,
}

impl ParallelPseudoCompression<Output<Sha512>, 2> for ParallelSha512Compression {
	type Compression = Sha512Compression;

	fn compression(&self) -> &Self::Compression {
		&self.compression
	}

	fn parallel_compress(
		&self,
		inputs: &[Output<Sha512>],
		out: &mut [MaybeUninit<Output<Sha512>>],
	) {
		assert_eq!(inputs.len(), 2 * out.len(), "Input length must be N * output length");

		out.par_iter_mut().enumerate().for_each(|(i, slot)| {
			slot.write(
				self.compression
					.compress([inputs[2 * i], inputs[2 * i + 1]]),
			);
		});
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Distinct, deterministic digests. Content is irrelevant; only that no two are equal, so a
	/// mis-indexed parallel write cannot pass by coincidence.
	fn distinct_digests(n: usize) -> Vec<Output<Sha512>> {
		(0..n)
			.map(|i| Sha512::digest((i as u64).to_le_bytes()))
			.collect()
	}

	/// The parallel path must reproduce the scalar path byte for byte, or prover and verifier
	/// disagree on every inner node.
	#[test]
	fn parallel_compress_matches_scalar() {
		let par = ParallelSha512Compression::default();

		// Include a non-power-of-two count so any grouping logic has a partial tail.
		for n_out in [1usize, 2, 3, 7, 16] {
			let inputs = distinct_digests(2 * n_out);
			let mut out = vec![MaybeUninit::uninit(); n_out];
			par.parallel_compress(&inputs, &mut out);

			for (i, slot) in out.iter().enumerate() {
				let expected = par
					.compression()
					.compress([inputs[2 * i], inputs[2 * i + 1]]);
				// Safety: `parallel_compress` writes every slot in `0..out.len()`.
				let got = unsafe { slot.assume_init() };
				assert_eq!(got, expected, "n_out={n_out}, node {i}");
			}
		}
	}

	/// A 64-byte digest pair is exactly one SHA-512 block, and the tag-derived state must differ
	/// from the standard IV or the domain separation is doing nothing.
	#[test]
	fn compression_is_domain_separated() {
		let compression = Sha512Compression::default();
		const SHA512_IV: [u64; 8] = [
			0x6a09e667f3bcc908,
			0xbb67ae8584caa73b,
			0x3c6ef372fe94f82b,
			0xa54ff53a5f1d36f1,
			0x510e527fade682d1,
			0x9b05688c2b3e6c1f,
			0x1f83d9abfb41bd6b,
			0x5be0cd19137e2179,
		];
		assert_ne!(
			compression.initial_state, SHA512_IV,
			"compression must not start from the standard SHA-512 IV"
		);
	}
}
