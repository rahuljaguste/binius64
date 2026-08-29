// Copyright 2026 The Binius Developers

//! Which in-circuit Merkle gadget a channel verifies against.
//!
//! Two gadgets reproduce two different committing schemes: [`merkle`](crate::merkle) SHA-256's, and
//! [`merkle_blake3`](crate::merkle_blake3) BLAKE3's. A channel must use the one matching the suite
//! its proofs were committed with, and the two disagree in more than the hash — SHA-256 packs a
//! digest big-endian and so must reverse before the challenger absorbs it, BLAKE3 packs
//! little-endian and must not.
//!
//! Hard-wiring one gadget forces that choice on every caller, which stops working the moment two
//! callers want different suites — as they do here, with upstream's tests on SHA-256 and ours on
//! BLAKE3. This trait carries the choice in the type instead, and the channel defaults to BLAKE3 so
//! existing callers are unaffected.

use binius_frontend::{CircuitBuilder, Wire};
use binius_hash::{Blake3HashSuite, HashSuite, Sha256HashSuite as StdHashSuite};

use crate::merkle::{DIGEST_WORDS, Digest, Element};

/// One in-circuit Merkle gadget, paired with the native suite it reproduces.
pub trait MerkleGadget {
	/// The native committing scheme this gadget's constraints reproduce.
	type Suite: HashSuite;

	/// Whether a digest wire must be byte-reversed before the challenger absorbs it.
	///
	/// The challenger takes eight stream bytes held little-endian in a wire. SHA-256 packs a digest
	/// as two big-endian 32-bit words, so it must reverse to cancel the challenger's own reversal;
	/// BLAKE3 already packs little-endian. Getting this wrong is silent — a replay repeats the
	/// mistake, so the circuit stays satisfiable while committing to the wrong 32 bytes.
	const ABSORB_NEEDS_SWAP: bool;

	fn verify_layer(builder: &CircuitBuilder, root: Digest, layer_digests: &[Digest]);
	fn verify_vector(builder: &CircuitBuilder, root: Digest, data: &[Element], batch_size: usize);
	#[allow(clippy::too_many_arguments)]
	fn verify_opening(
		builder: &CircuitBuilder,
		index: Wire,
		leaf: &[Element],
		layer_depth: usize,
		tree_depth: usize,
		layer_digests: &[Digest],
		branch: &[Digest],
	);

	/// Two openings verified in the two lanes of shared cores.
	///
	/// A channel pairs its queries, so this is the form most openings take; routing the pair
	/// through one gadget's module while the rest of the channel uses another records constraints
	/// for the wrong hash, which surfaces only as a replay whose digests disagree.
	#[allow(clippy::too_many_arguments)]
	fn verify_opening_2x(
		builder: &CircuitBuilder,
		indices: [Wire; 2],
		leaves: [&[Element]; 2],
		layer_depth: usize,
		tree_depth: usize,
		layer_digests: &[Digest],
		branches: [&[Digest]; 2],
	);
	fn digest_words(bytes: &[u8; 32]) -> [u64; DIGEST_WORDS];
}

/// The SHA-256 gadget, reproducing [`StdHashSuite`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Sha256Merkle;

/// The BLAKE3 gadget, reproducing [`Blake3HashSuite`]. Cheaper: measured 192 AND per node against
/// SHA-256's 742, and a leaf digest that pays no length-padding block.
#[derive(Debug, Clone, Copy, Default)]
pub struct Blake3Merkle;

macro_rules! impl_gadget {
	($name:ty, $suite:ty, $module:ident, $swap:expr) => {
		impl MerkleGadget for $name {
			type Suite = $suite;
			const ABSORB_NEEDS_SWAP: bool = $swap;

			fn verify_layer(builder: &CircuitBuilder, root: Digest, layer_digests: &[Digest]) {
				crate::$module::verify_layer(builder, root, layer_digests)
			}
			fn verify_vector(
				builder: &CircuitBuilder,
				root: Digest,
				data: &[Element],
				batch_size: usize,
			) {
				crate::$module::verify_vector(builder, root, data, batch_size)
			}
			fn verify_opening(
				builder: &CircuitBuilder,
				index: Wire,
				leaf: &[Element],
				layer_depth: usize,
				tree_depth: usize,
				layer_digests: &[Digest],
				branch: &[Digest],
			) {
				crate::$module::verify_opening(
					builder,
					index,
					leaf,
					layer_depth,
					tree_depth,
					layer_digests,
					branch,
				)
			}
			fn verify_opening_2x(
				builder: &CircuitBuilder,
				indices: [Wire; 2],
				leaves: [&[Element]; 2],
				layer_depth: usize,
				tree_depth: usize,
				layer_digests: &[Digest],
				branches: [&[Digest]; 2],
			) {
				crate::$module::verify_opening_2x(
					builder,
					indices,
					leaves,
					layer_depth,
					tree_depth,
					layer_digests,
					branches,
				)
			}
			fn digest_words(bytes: &[u8; 32]) -> [u64; DIGEST_WORDS] {
				crate::$module::digest_words(bytes)
			}
		}
	};
}

impl_gadget!(Sha256Merkle, StdHashSuite, merkle, true);
impl_gadget!(Blake3Merkle, Blake3HashSuite, merkle_blake3, false);
