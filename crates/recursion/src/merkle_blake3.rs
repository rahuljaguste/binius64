// Copyright 2026 The Binius Developers

//! In-circuit verification of a BLAKE3 binary Merkle commitment over 128-bit field elements.
//!
//! The BLAKE3 sibling of [`merkle`](crate::merkle): the same gadgets with the same wire roles,
//! reproducing [`Blake3HashSuite`](binius_hash::Blake3HashSuite) instead of the SHA-256 suite.
//! Neither module calls the other, so both can be measured side by side and a caller switches
//! hashes by switching modules.
//!
//! The committing scheme's hash rules, reproduced exactly:
//!
//! - A leaf is hashed with a full BLAKE3 hash over its elements, sixteen bytes each.
//! - An inner node is a full BLAKE3 hash over the 64 bytes of its two child digests.
//! - 64 bytes are one whole block of one whole chunk, so that hash is a single compression:
//!   BLAKE3's own initial chaining value, counter zero, block length 64, and the flags `CHUNK_START
//!   | CHUNK_END | ROOT` of a single-block message.
//!
//! Two rules differ from the SHA-256 scheme, and both are the native scheme's choices:
//!
//! - There is no padding block: BLAKE3 zero-fills the last block and passes the byte count as a
//!   compression parameter, so a whole-block message hashes in fewer compressions.
//! - There is no domain separation between a node and a 64-byte leaf. The SHA-256 scheme folds
//!   nodes from a separator state; this scheme's node hash is plain BLAKE3, so a four-element leaf
//!   and an inner node hash the same bytes the same way.
//!
//! # Element convention
//!
//! An element rides on two wires, low half first.
//! The low wire carries its serialized bytes 0 to 7 and the high wire its bytes 8 to 15.
//! Each half is read little-endian, so the pair is the element's 128-bit value split in two.
//!
//! # Digest convention
//!
//! A digest rides on four wires, in the form a block compression consumes.
//! Wire `j` carries digest bytes `8j` to `8j + 8` read as one little-endian 64-bit value,
//! which is the two little-endian message words covering those bytes:
//!
//! ```text
//!     bits  0..32 :  little-endian u32 of digest bytes 8j     .. 8j + 4
//!     bits 32..64 :  little-endian u32 of digest bytes 8j + 4 .. 8j + 8
//! ```
//!
//! The [`merkle`](crate::merkle) module packs *big*-endian words, because SHA-256 consumes and
//! emits big-endian; only its element loading and node outputs pay a byte reversal. BLAKE3
//! consumes and emits *little*-endian, so here the same reasoning lands everything for free:
//!
//! - A node's 64-byte message block is pure rewiring off its children's wires.
//! - A leaf digest and a node digest are the compression's output words, already in wire order.
//! - An element's two wires are already four message words, since elements serialize little-endian.
//!
//! No gadget in this module reverses a byte. One consequence for a caller worth noting: a digest
//! wire already reads as its eight transcript-stream bytes little-endian, so the reversal the
//! SHA-256 channel performs before absorbing a digest would be dropped, not ported.
//!
//! # Cost
//!
//! Counts below are AND and BMUL constraints as the frontend compiles them.
//! Every one is pinned by this module's tests, with the SHA-256 module's figure alongside.
//!
//! One single-lane block compression is 336 AND constraints: seven rounds of eight G functions,
//! six 32-bit additions each, and additions are the only nonlinear gates. A gate costs one
//! constraint whatever its width, so two compressions still share one core wherever two hashes
//! are independent — folding a layer, and the leaves of a committed vector — at about 168 AND
//! each. A leaf's own blocks chain sequentially, but BLAKE3's chunk gadget pairs consecutive
//! blocks through one core anyway, with a hint carrying the first result into the second lane.
//!
//! A short leaf costs *less* than one full compression: its trailing message words are constant
//! zeros, and every addition of one folds away. A one-element leaf zero-fills twelve of its
//! sixteen words, folding 7 * 12 = 84 of the 336 adds. The zeros fold in a two-lane chain just
//! the same, which is why a pair of one-element leaves below costs exactly one leaf.
//!
//! | what is measured                        | AND          | BMUL | SHA-256 AND  |
//! | --------------------------------------- | ------------ | ---- | ------------ |
//! | a one-element leaf digest               | 252          | 0    | 697          |
//! | a sixteen-element leaf digest           | 672          | 0    | 2279         |
//! | two one-element leaves sharing a core   | 252 per pair | 0    | 707 per pair |
//! | one inner node on its own core          | 336          | 0    | 742          |
//! | one inner node sharing a core           | 168 per node | 0    | 380 per node |
//! | one node of a verified layer's fold     | 168 per node | 0    | 380 per node |
//! | one climbed level of an opening         | 340          | 0    | 746          |
//! | picking the layer entry of an opening   | 4 * 2^L      | 0    | 4 * 2^L      |
//!
//! The BMUL column is empty for the same reason as in the SHA-256 module: ordering a pair and
//! picking a layer entry are selects, a select lowers to a mask AND, and nothing else an opening
//! does multiplies. BLAKE3 does cost more ZERO constraints per compression than SHA-256 (its
//! XOR-heavy G function leaves more linear relations), so the AND ratio overstates the saving on
//! a budget that prices ZERO too; the tests print all three columns.
//!
//! Write `D` for the tree depth and `L` for the depth of the layer an opening climbs to.
//! One opening therefore costs
//!
//! ```text
//!     AND  = leaf digest + 340 * (D - L) + 4 * 2^L
//!     BMUL = 0
//! ```
//!
//! and the layer it lands on costs about `168 * (2^L - 1)` AND once, shared by every query.
//! The per-node figure is asymptotic: cores pair up, so a lone node pays the full 336.
//!
//! ## Choosing the layer depth
//!
//! Raising `L` by one level changes the bill per query, out of `n_q` queries, by
//!
//! ```text
//!     -340 + 4 * 2^L + 168 * 2^L / n_q
//! ```
//!
//! Break-even is at
//!
//! ```text
//!     2^L = 340 / (4 + 168 / n_q)
//! ```
//!
//! At `D = 20`, `n_q = 100` and one-element leaves, that puts the optimum at `L = 6`:
//!
//! ```text
//!     L = 5 :  5480 +  52 = 5532
//!     L = 6 :  5268 + 106 = 5374
//!     L = 7 :  5184 + 213 = 5397
//! ```
//!
//! That is one level *below* `ceil(log2(n_q))`, the rule the native verifier applies and the
//! depth the SHA-256 module found optimal: the climb a deeper layer saves got cheaper while the
//! entry selector did not. The gap is well under one percent of an opening, so a caller keeping
//! the native rule loses almost nothing; a caller free to choose should re-run the arithmetic
//! above with its own query count.

use std::array;

use binius_circuits::{
	blake3::{
		BLOCK_BYTES, CHUNK_BYTES, CHUNK_END, CHUNK_START, IV, ROOT, blake3_compress,
		blake3_compress_2x, blake3_fixed,
	},
	multiplexer::multi_wire_multiplex,
	util::clear_high_bits,
};
use binius_core::Word;
use binius_frontend::{CircuitBuilder, Wire, WitnessFiller};

#[cfg(test)]
mod tests;

/// Wires carrying one BLAKE3 digest.
pub const DIGEST_WORDS: usize = 4;

/// Wires carrying one field element.
pub const ELEMENT_WORDS: usize = 2;

/// Bytes one field element serializes to.
const ELEMENT_BYTES: usize = 16;

/// 32-bit words in one BLAKE3 digest, which is also half a message block.
const DIGEST_HALF_WORDS: usize = 8;

/// Flags of the one compression an inner node's hash is.
///
/// The scheme hashes a node's 64 bytes as a fresh BLAKE3 message. That message is one block,
/// which is both ends of its chunk and the root of its own hash tree, so the single compression
/// carries all three marks. In particular it is *not* BLAKE3's internal `PARENT` compression,
/// which is what BLAKE3 itself would use for an interior node of its own tree.
const NODE_FLAGS: u32 = CHUNK_START | CHUNK_END | ROOT;

/// A BLAKE3 digest in circuit form, in the byte order the [module docs](self) describe.
pub type Digest = [Wire; DIGEST_WORDS];

/// One field element in circuit form, as its low 64 bits then its high 64 bits.
pub type Element = [Wire; ELEMENT_WORDS];

/// The wire values a [`Digest`] carries for a given 32-byte digest.
pub fn digest_words(bytes: &[u8; 32]) -> [u64; DIGEST_WORDS] {
	// Eight digest bytes per wire, read little-endian, the order BLAKE3 serializes in.
	array::from_fn(|j| {
		u64::from_le_bytes(
			bytes[8 * j..8 * j + 8]
				.try_into()
				.expect("the slice spans exactly eight bytes"),
		)
	})
}

/// Writes a 32-byte digest into the wires that carry it.
pub fn populate_digest(w: &mut WitnessFiller<'_>, digest: &Digest, bytes: &[u8; 32]) {
	// One wire per eight digest bytes, in the packed order the digest convention fixes.
	for (wire, value) in digest.iter().zip(digest_words(bytes)) {
		w[*wire] = Word(value);
	}
}

/// The wire values an [`Element`] carries for a given field element.
///
/// The argument is the element's sixteen-byte little-endian serialization read as one integer.
pub const fn element_words(value: u128) -> [u64; ELEMENT_WORDS] {
	// Serialized bytes 0 to 7 in the low wire, bytes 8 to 15 in the high wire.
	[value as u64, (value >> 64) as u64]
}

/// Writes a field element into the wires that carry it.
pub fn populate_element(w: &mut WitnessFiller<'_>, element: &Element, value: u128) {
	// Two wires per element, low serialized half first.
	for (wire, word) in element.iter().zip(element_words(value)) {
		w[*wire] = Word(word);
	}
}

/// Verifies that a slice of digests is one Merkle layer beneath a claimed root.
///
/// The digests are folded pairwise until one is left, which must equal the claimed root.
/// The fold takes one round per level, so a layer only passes at the depth its width claims.
///
/// # Panics
///
/// Panics unless the number of layer digests is a non-zero power of two.
pub fn verify_layer(builder: &CircuitBuilder, root: Digest, layer_digests: &[Digest]) {
	assert!(
		layer_digests.len().is_power_of_two(),
		"precondition: the number of layer digests must be a non-zero power of two"
	);

	// Naming the gates makes a failing assertion point back at this gadget.
	let builder = builder.subcircuit("verify_layer");
	// Rebuild every node above the layer, up to the single digest at the top.
	let folded = fold_to_root(&builder, layer_digests);
	// Equality with the claimed root is the whole check.
	builder.assert_eq_v("root", folded, root);
}

/// Verifies a whole committed vector against a claimed root, by rebuilding the tree over it.
///
/// The values arrive in leaf order, with a fixed number of them under each leaf.
///
/// # Panics
///
/// Panics unless all of the following hold.
///
/// - The number of values under one leaf is non-zero.
/// - It divides the total number of values.
/// - The resulting leaf count is a power of two.
pub fn verify_vector(builder: &CircuitBuilder, root: Digest, data: &[Element], batch_size: usize) {
	assert_ne!(batch_size, 0, "precondition: batch_size must be non-zero");
	assert!(
		data.len().is_multiple_of(batch_size),
		"precondition: data length must be a multiple of batch_size"
	);
	let n_leaves = data.len() / batch_size;
	assert!(
		n_leaves.is_power_of_two(),
		"precondition: data.len() / batch_size must be a non-zero power of two"
	);

	let builder = builder.subcircuit("verify_vector");
	// The values under one leaf, a contiguous run of the committed data.
	let leaf = |i: usize| &data[i * batch_size..(i + 1) * batch_size];

	// Leaves are independent, so hash them two at a time in the two lanes of one compression chain.
	let mut digests = Vec::with_capacity(n_leaves);
	let mut i = 0;
	while i + 1 < n_leaves {
		let b = builder.subcircuit(format!("leaf[{i}..{}]", i + 2));
		digests.extend(leaf_digest_2x(&b, [leaf(i), leaf(i + 1)]));
		i += 2;
	}
	// The leaf count is a power of two, so only a single-leaf tree leaves one unpaired.
	if i < n_leaves {
		digests.push(leaf_digest(&builder.subcircuit(format!("leaf[{i}]")), leaf(i)));
	}

	// Folding the leaf digests rebuilds every inner node, so the top digest covers all the data.
	let folded = fold_to_root(&builder, &digests);
	// It must be the root that was committed to.
	builder.assert_eq_v("root", folded, root);
}

/// Verifies one Merkle opening against an already-verified layer of digests.
///
/// The gadget hashes the opened leaf, then climbs one level per authentication-path sibling:
///
/// ```text
///     level k:  (running digest, sibling k)  ->  running digest at level k + 1
/// ```
///
/// Bit `k` of the index says which side the running digest sits on at level `k`.
///
/// - Clear puts it on the left, so that level's sibling is the right child.
/// - Set puts it on the right, so that level's sibling is the left child.
///
/// The digest the climb arrives at must equal the layer entry the remaining index bits address.
/// That is what ties the opened leaf to the root the layer was verified against.
///
/// # Why the index is a wire
///
/// A caller may derive the query index in-circuit, so it cannot be a build-time constant.
/// Reading it from a wire has one consequence worth stating.
///
/// - Only the low index bits spanning the tree depth are read.
/// - So the opening is verified at the index reduced modulo the number of leaves.
/// - A caller whose index may fall out of range must constrain it separately.
///
/// # Panics
///
/// Panics unless all of the following hold.
///
/// - The layer depth is at most the tree depth.
/// - The tree depth is below the wire width.
/// - The layer holds one digest per node at its own depth.
/// - The authentication path holds one sibling per level between the two depths.
pub fn verify_opening(
	builder: &CircuitBuilder,
	index: Wire,
	values: &[Element],
	layer_depth: usize,
	tree_depth: usize,
	layer_digests: &[Digest],
	branch: &[Digest],
) {
	assert!(layer_depth <= tree_depth, "precondition: layer_depth must be at most tree_depth");
	assert!(tree_depth < Word::BITS, "precondition: tree_depth must be below the wire width");
	assert_eq!(
		layer_digests.len(),
		1 << layer_depth,
		"precondition: layer_digests must have 2^layer_depth entries"
	);
	assert_eq!(
		branch.len(),
		tree_depth - layer_depth,
		"precondition: branch must have tree_depth - layer_depth siblings"
	);

	let builder = builder.subcircuit("verify_opening");

	// Bottom of the authentication path: the digest of the leaf the opening claims.
	let mut digest = leaf_digest(&builder.subcircuit("leaf"), values);

	for (level, sibling) in branch.iter().enumerate() {
		let b = builder.subcircuit(format!("climb[{level}]"));

		// A select gate reads bit 63 alone, so lift this level's index bit up to it.
		let on_right = b.shl(index, (Word::BITS - 1 - level) as u32);
		// Order the pair by that bit, putting the running digest on the side it names.
		let left = array::from_fn(|j| b.select(on_right, sibling[j], digest[j]));
		let right = array::from_fn(|j| b.select(on_right, digest[j], sibling[j]));

		// One node hash carries the running digest up a level.
		digest = compress_node(&b, left, right);
	}

	// The climb consumed one index bit per level, so the bits above them address the layer.
	let layer_index = builder.shr(index, (tree_depth - layer_depth) as u32);
	// The multiplexer reads its candidates as slices, one per layer entry.
	let entries = layer_digests.iter().map(|d| &d[..]).collect::<Vec<_>>();
	let selected = multi_wire_multiplex(&builder, &entries, layer_index);
	// Matching the entry there binds the leaf to the layer, hence to the root above it.
	builder.assert_eq_v(
		"layer_digest",
		digest,
		selected
			.try_into()
			.expect("the multiplexer returns one wire per digest wire"),
	);
}

/// Verifies two Merkle openings at once, climbing them in the two lanes of shared cores.
///
/// The BLAKE3 twin of [`crate::merkle::verify_opening_2x`], and the same argument: a climb is
/// sequential, so an opening cannot share cores with itself, but two openings can, since the
/// queries are independent at every level. Only the hashing is shared — each query orders its own
/// pair by its own index bit, as [`verify_opening`] does, and matches its own layer entry at the
/// top.
///
/// This exists because the paired form is what the channel emits. A channel recording under this
/// gadget and replaying under it must build the same constraints either way; routing the pair
/// through the SHA-256 module instead would record a SHA-256 circuit under a BLAKE3 commitment,
/// and the mismatch shows up as digests that do not agree on replay rather than as a build error.
///
/// # Panics
///
/// Panics unless all of the following hold.
///
/// - The layer depth is at most the tree depth.
/// - The tree depth is below the wire width.
/// - The layer holds one digest per node at its own depth.
/// - Both leaves hold the same number of elements.
/// - Both authentication paths hold one sibling per level between the two depths.
pub fn verify_opening_2x(
	builder: &CircuitBuilder,
	indices: [Wire; 2],
	values: [&[Element]; 2],
	layer_depth: usize,
	tree_depth: usize,
	layer_digests: &[Digest],
	branches: [&[Digest]; 2],
) {
	assert!(layer_depth <= tree_depth, "precondition: layer_depth must be at most tree_depth");
	assert!(tree_depth < Word::BITS, "precondition: tree_depth must be below the wire width");
	assert_eq!(
		layer_digests.len(),
		1 << layer_depth,
		"precondition: layer_digests must have 2^layer_depth entries"
	);
	for branch in branches {
		assert_eq!(
			branch.len(),
			tree_depth - layer_depth,
			"precondition: each branch must have tree_depth - layer_depth siblings"
		);
	}

	let builder = builder.subcircuit("verify_opening_2x");

	// Both leaves hold the same number of elements, so the two lanes hash them in lockstep.
	let mut digests = leaf_digest_2x(&builder.subcircuit("leaf"), values);

	for level in 0..tree_depth - layer_depth {
		let b = builder.subcircuit(format!("climb[{level}]"));

		// Ordering a pair reads one query's own index bit, so it stays per query.
		let nodes = array::from_fn(|q| {
			// A select gate reads bit 63 alone, so lift this level's index bit up to it.
			let on_right = b.shl(indices[q], (Word::BITS - 1 - level) as u32);
			let (digest, sibling) = (digests[q], branches[q][level]);
			// Order the pair by that bit, putting the running digest on the side it names.
			let left = array::from_fn(|j| b.select(on_right, sibling[j], digest[j]));
			let right = array::from_fn(|j| b.select(on_right, digest[j], sibling[j]));
			(left, right)
		});

		// The two nodes are independent, so one two-lane compression carries both up a level.
		digests = compress_node_2x(&b, nodes);
	}

	// The multiplexer reads its candidates as slices, one per layer entry.
	let entries = layer_digests.iter().map(|d| &d[..]).collect::<Vec<_>>();
	for (q, digest) in digests.into_iter().enumerate() {
		// The climb consumed one index bit per level, so the bits above them address the layer.
		let layer_index = builder.shr(indices[q], (tree_depth - layer_depth) as u32);
		let selected = multi_wire_multiplex(&builder, &entries, layer_index);
		// Each query is bound to the entry its own index addresses, hence to the root above it.
		builder.assert_eq_v(
			format!("layer_digest[{q}]"),
			digest,
			selected
				.try_into()
				.expect("the multiplexer returns one wire per digest wire"),
		);
	}
}

/// The digest of one leaf: BLAKE3 over its elements, sixteen little-endian bytes each.
///
/// The byte length is fixed while the circuit is built, so the whole chunk-and-tree shape of the
/// hash is fixed with it; [`blake3_fixed`] applies BLAKE3's chunk rules — counter, block length
/// and flags per block, and the parent tree past 1024 bytes — exactly as the native hasher does.
///
/// # Panics
///
/// Panics if the leaf holds no elements.
pub fn leaf_digest(builder: &CircuitBuilder, values: &[Element]) -> Digest {
	assert!(!values.is_empty(), "precondition: a leaf must hold at least one element");

	// The leaf's serialization, as the little-endian message words a compression consumes.
	let words = leaf_message_words(builder, values);
	let out = blake3_fixed(builder, &words, values.len() * ELEMENT_BYTES);

	// BLAKE3 serializes its output little-endian, which is already the wire view.
	pack_words(builder, &out)
}

/// One inner Merkle node: the scheme's compression over its two child digests concatenated.
pub fn compress_node(builder: &CircuitBuilder, left: Digest, right: Digest) -> Digest {
	// Left child then right child is 64 bytes, which is exactly one message block.
	let block = node_block(builder, left, right);
	// The scheme hashes those bytes as a fresh BLAKE3 message: one whole block of one whole
	// chunk, so a single compression from BLAKE3's own initial state carries every flag of a
	// single-block message. All four scalar parameters are build-time constants.
	let out = blake3_compress(
		builder,
		iv_wires(builder),
		block,
		builder.add_constant(Word::ZERO),
		builder.add_constant(Word(BLOCK_BYTES as u64)),
		builder.add_constant(Word(NODE_FLAGS as u64)),
	);

	// Upstream #2142 splits a single compression's rounds across both 32-bit lanes, so the
	// output's high half carries the discarded high lane rather than zero — its own doc says a
	// caller reading it must mask it off. Packing without this yields a digest whose low half is
	// right and whose high half is garbage, which is exactly how it failed: every root word
	// matched in its low 32 bits and differed in its high 32.
	let out: [Wire; 8] = out.map(|w| clear_high_bits(builder, w, 32));

	// A node digest is the output serialized little-endian, so no reversal is due here or ever.
	pack_words(builder, &out)
}

/// Two inner Merkle nodes at once, as the two 32-bit lanes of a single compression.
///
/// Nodes at the same level are independent, and a gate costs one constraint whatever its width.
/// So a pair of nodes costs about what one node costs.
fn compress_node_2x(builder: &CircuitBuilder, nodes: [(Digest, Digest); 2]) -> [Digest; 2] {
	// One message block per node, each still a single-lane value in its low 32 bits.
	let block_0 = node_block(builder, nodes[0].0, nodes[0].1);
	let block_1 = node_block(builder, nodes[1].0, nodes[1].1);

	// Lane 0 in the low half of every wire, lane 1 in the high half.
	// The unpacked words are clean, so XOR merges the disjoint halves without a mask.
	let merged = array::from_fn(|k| builder.bxor(block_0[k], builder.shl(block_1[k], 32)));
	// Both lanes run the same node parameters, so every scalar is one two-lane constant.
	let zero = builder.add_constant(Word::ZERO);
	let out = blake3_compress_2x(
		builder,
		iv_wires_2x(builder),
		merged,
		zero,
		zero,
		constant_2x(builder, BLOCK_BYTES as u32),
		constant_2x(builder, NODE_FLAGS),
	);

	// Split the lanes apart; each is already in digest byte order.
	[Lane::Low, Lane::High].map(|lane| pack_lane(builder, &out, lane))
}

/// Folds a power-of-two layer of digests down to the single digest above them all.
///
/// Each round pairs neighbours and replaces them with their parent, halving the layer:
///
/// ```text
///     [d_0, d_1, ..., d_{n-1}]  ->  [node(d_0, d_1), ..., node(d_{n-2}, d_{n-1})]
/// ```
///
/// # Panics
///
/// Panics unless the number of digests is a non-zero power of two.
fn fold_to_root(builder: &CircuitBuilder, digests: &[Digest]) -> Digest {
	assert!(
		digests.len().is_power_of_two(),
		"precondition: the number of digests must be a non-zero power of two"
	);

	let mut layer = digests.to_vec();
	let mut level = 0;
	// Each round climbs one level, so this runs the base-two logarithm of the layer width.
	while layer.len() > 1 {
		let b = builder.subcircuit(format!("fold[{level}]"));
		let mut parents = Vec::with_capacity(layer.len() / 2);

		// Four digests give two independent parents, which share one two-lane compression.
		let mut quads = layer.chunks_exact(4);
		for quad in &mut quads {
			parents.extend(compress_node_2x(&b, [(quad[0], quad[1]), (quad[2], quad[3])]));
		}
		// A layer of exactly two digests has one parent, with no partner to share a core with.
		if let [left, right] = *quads.remainder() {
			parents.push(compress_node(&b, left, right));
		}

		// The parents become the next round's layer, half as wide.
		layer = parents;
		level += 1;
	}

	// One digest is left, the root above the layer that came in.
	layer[0]
}

/// The digests of two equal-size leaves, as the two 32-bit lanes of one compression chain.
///
/// Both leaves serialize to the same byte length, so both are the same number of blocks and the
/// two lanes consume them in lockstep, carrying the same per-block length and flag constants.
///
/// # Why no hint is needed
///
/// Blocks within one leaf chain sequentially, which is why a lone leaf needs a hint to pair its
/// own blocks. Nothing crosses between these two lanes, since the leaves are separate messages.
///
/// # Why only within a chunk
///
/// Past 1024 bytes BLAKE3 splits a message into chunks under a parent tree, and the chunks stop
/// sharing one chaining-value chain. Leaves that long fall back to one [`leaf_digest`] each,
/// which still pairs consecutive blocks through the chunk gadget's hinted two-lane core.
///
/// # Panics
///
/// Panics unless both leaves are non-empty and hold the same number of elements.
fn leaf_digest_2x(builder: &CircuitBuilder, values: [&[Element]; 2]) -> [Digest; 2] {
	assert!(!values[0].is_empty(), "precondition: a leaf must hold at least one element");
	assert_eq!(
		values[0].len(),
		values[1].len(),
		"precondition: both leaves must hold the same number of elements"
	);

	let len_bytes = values[0].len() * ELEMENT_BYTES;
	// Chunk rules change the shape past one chunk, so longer leaves hash one at a time.
	if len_bytes > CHUNK_BYTES {
		return values.map(|leaf| leaf_digest(builder, leaf));
	}

	// Serialize each leaf on its own: equal lengths in, equal block counts out.
	// The last block zero-fills; its byte count travels as a parameter, not as padding.
	let zero = builder.add_constant(Word::ZERO);
	let n_blocks = len_bytes.div_ceil(BLOCK_BYTES);
	let padded = values.map(|leaf| {
		let mut words = leaf_message_words(builder, leaf);
		words.resize(n_blocks * 16, zero);
		words
	});

	// Both lanes open from BLAKE3's initial state and are one chunk each, at chunk counter zero.
	let mut cv = iv_wires_2x(builder);
	for j in 0..n_blocks {
		let b = builder.subcircuit(format!("compress[{j}]"));
		// Lane 0 low, lane 1 high; the words are clean, so XOR merges the disjoint halves.
		let merged: [Wire; 16] =
			array::from_fn(|k| b.bxor(padded[0][16 * j + k], b.shl(padded[1][16 * j + k], 32)));

		// The chunk rules, as build-time constants shared by both lanes: the first block opens
		// the chunk, the last closes it and is the whole message's root, and only the last block
		// can hold fewer than 64 bytes.
		let last = j + 1 == n_blocks;
		let block_len = if last {
			len_bytes - j * BLOCK_BYTES
		} else {
			BLOCK_BYTES
		};
		let flags = if j == 0 { CHUNK_START } else { 0 } | if last { CHUNK_END | ROOT } else { 0 };
		cv = blake3_compress_2x(
			&b,
			cv,
			merged,
			zero,
			zero,
			constant_2x(&b, block_len as u32),
			constant_2x(&b, flags),
		);
	}

	// Split the lanes apart; BLAKE3's output words are already the digest byte order.
	[Lane::Low, Lane::High].map(|lane| pack_lane(builder, &cv, lane))
}

/// Which 32-bit half of a two-lane wire a word is read from.
#[derive(Clone, Copy)]
enum Lane {
	/// Bits `0..32`.
	Low,
	/// Bits `32..64`.
	High,
}

/// Packs eight single-lane 32-bit words, pairwise, into the four wires of a [`Digest`].
///
/// Word `2j` lands in the low half of wire `j` and word `2j + 1` in the high half.
///
/// It is a precondition that every word's high half is already empty. The compression gadgets
/// guarantee that: a clean-input compression never lets a carry or a rotate cross bit 32, and
/// [`blake3_fixed`] masks the chaining value it returns.
fn pack_words(builder: &CircuitBuilder, words: &[Wire; DIGEST_HALF_WORDS]) -> Digest {
	// The high half is empty by precondition, so the upper word shifts in without a collision.
	array::from_fn(|j| builder.bxor(words[2 * j], builder.shl(words[2 * j + 1], 32)))
}

/// Packs one lane of eight two-lane words, pairwise, into the four wires of a [`Digest`].
fn pack_lane(builder: &CircuitBuilder, words: &[Wire; DIGEST_HALF_WORDS], lane: Lane) -> Digest {
	// Two words per output wire, each carrying the other lane's word in its opposite half.
	array::from_fn(|j| {
		let (lo, hi) = (words[2 * j], words[2 * j + 1]);
		match lane {
			// The low word must be isolated, since the word above it is XORed on top.
			// The upper word needs no masking: shifting it up drops the lane below it.
			Lane::Low => builder.bxor(clear_high_bits(builder, lo, 32), builder.shl(hi, 32)),
			// Shifting down isolates the low word; shifting back up drops what sat beneath it.
			Lane::High => builder.bxor(builder.shr(lo, 32), builder.shl(builder.shr(hi, 32), 32)),
		}
	})
}

/// The eight little-endian message words a [`Digest`] contributes to a block, in block order.
fn digest_message_words(builder: &CircuitBuilder, digest: Digest) -> [Wire; DIGEST_HALF_WORDS] {
	array::from_fn(|k| {
		// Two message words share a wire, so the word index halves to a wire index.
		let packed = digest[k / 2];
		if k.is_multiple_of(2) {
			// Even words sit in the low half, which needs isolating from the word above it.
			clear_high_bits(builder, packed, 32)
		} else {
			// Odd words sit in the high half, so shifting down both isolates and places them.
			builder.shr(packed, 32)
		}
	})
}

/// The 64-byte message block of an inner node: the left child's digest, then the right child's.
fn node_block(builder: &CircuitBuilder, left: Digest, right: Digest) -> [Wire; 16] {
	// Eight message words per digest, so unpacking the children covers the whole block.
	let left = digest_message_words(builder, left);
	let right = digest_message_words(builder, right);
	// The left child fills the block's first half and the right child its second.
	array::from_fn(|k| {
		if k < DIGEST_HALF_WORDS {
			left[k]
		} else {
			right[k - DIGEST_HALF_WORDS]
		}
	})
}

/// BLAKE3's initial chaining value as a compression input, one 32-bit word per wire.
fn iv_wires(builder: &CircuitBuilder) -> [Wire; DIGEST_HALF_WORDS] {
	// The state is fixed by the scheme, so it enters as constants and costs no constraints.
	array::from_fn(|i| builder.add_constant(Word(IV[i] as u64)))
}

/// BLAKE3's initial chaining value replicated into both 32-bit lanes of each wire.
///
/// A two-lane compression starts both lanes from the same state.
fn iv_wires_2x(builder: &CircuitBuilder) -> [Wire; DIGEST_HALF_WORDS] {
	array::from_fn(|i| constant_2x(builder, IV[i]))
}

/// A 32-bit constant carried in both lanes of one wire.
fn constant_2x(builder: &CircuitBuilder, value: u32) -> Wire {
	builder.add_constant(Word(value as u64 | ((value as u64) << 32)))
}

/// The little-endian message words of one leaf's serialized elements, in byte order.
fn leaf_message_words(builder: &CircuitBuilder, values: &[Element]) -> Vec<Wire> {
	// Sixteen bytes an element and four bytes a message word, so four words an element.
	let mut words = Vec::with_capacity(values.len() * 4);
	for &[lo, hi] in values {
		// The low serialized half comes first in the message, then the high half.
		for half in [lo, hi] {
			// The element serializes little-endian and the words are read little-endian, so the
			// wire's earlier four bytes already sit in its low half, the later four above them.
			words.push(clear_high_bits(builder, half, 32));
			words.push(builder.shr(half, 32));
		}
	}
	words
}
