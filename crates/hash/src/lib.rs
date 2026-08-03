// Copyright 2026 The Binius Developers

#![warn(rustdoc::missing_crate_level_docs)]

//! Cryptographic hash functions and compression functions for Binius.
//!
//! This crate provides hash function implementations used throughout the Binius proof system:
//! SHA-256, SHA-512 and Blake3, each packaged as a [`binary_merkle_tree::HashSuite`] pairing a
//! leaf hash with a two-to-one compression for Merkle inner nodes.
//!
//! Digest width bounds the commitment's collision resistance, so it bounds soundness: the 32-byte
//! suites give 128 bits classically and the 64-byte one 256. See `SOUNDNESS.md` in the repository
//! root for where that term sits relative to the others.

pub mod binary_merkle_tree;
pub mod blake3;
pub mod blake3_portable;
pub mod compress;
pub mod parallel_compression;
pub mod parallel_digest;
mod serialization;
pub mod sha256;
pub mod sha256_x4;
pub mod sha512;

pub use blake3::{Blake3Compression, Blake3HashSuite};
pub use compress::CompressionFunction;
pub use parallel_compression::{ParallelCompressionAdaptor, ParallelPseudoCompression};
pub use parallel_digest::{
	MultiDigest, ParallelDigest, ParallelDigestAdapter, ParallelMultidigestImpl,
};
pub use serialization::*;
pub use sha256::{ParallelSha256Compression, ParallelSha256Digest};
pub use sha512::{ParallelSha512Compression, Sha512Compression, Sha512HashSuite};

/// The standard digest is SHA-256.
pub type StdDigest = sha2::Sha256;

/// The wide digest is SHA-512, for configurations that need more than 128-bit collision
/// resistance from the commitment and the Fiat-Shamir chain.
///
/// Both must use it together: a collision in the transcript chain equivocates challenges, so
/// widening only the Merkle digest leaves the same floor in place. See [`Sha512HashSuite`] and
/// `binius_verifier::config::WideChallenger`.
pub type WideDigest = sha2::Sha512;
pub type StdCompression = sha256::Sha256Compression;
pub type StdHashSuite = sha256::Sha256HashSuite;
