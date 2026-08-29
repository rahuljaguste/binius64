// Copyright 2026 The Binius Developers

//! Measurement harness: what does verifying a ZK-wrapped proof in circuit cost, relative to the
//! plain one?
//!
//! Strategy: the in-circuit cost decomposes into (a) Merkle/challenger hashing, whose event
//! counts are fixed by the FRI parameters and the channel interaction sequence, and (b) field
//! arithmetic, dominated by terms linear in the outer (wrapper) constraint system. This harness
//! extracts both natively:
//!
//! 1. Exact channel-event traces for the plain and ZK verifies, via a counting channel driven
//!    through the same generic verifier code the recursion circuit records.
//! 2. The outer constraint system's dimensions from `ZKVerifier::setup`.
//! 3. The recorded plain circuit's exact `CircuitStat` as the baseline the model is validated
//!    against.

use binius_core::{constraint_system::ConstraintSystem, word::Word};
use binius_field::{Field, Ghash128b as B128};
use binius_frontend::{CircuitBuilder, CircuitStat, Wire};
use binius_hash::Blake3HashSuite;
use binius_iop::{
	fri::FRIParams,
	merkle_channel::{Error as MerkleError, MerkleIPVerifierChannel},
	merkle_tree::{BinaryMerkleTreeScheme, MerkleTreeScheme},
};
use binius_ip::channel::{
	Error as IpError, IPVerifierChannel, WordIPVerifierChannel, pack_words_concrete, select_word,
	subset_sum_word,
};
use binius_recursion::{Binius64BuilderChannel, merkle_gadget::Blake3Merkle};
use binius_verifier::{Verifier, zk_config::ZKVerifier};

// ---------------------------------------------------------------------------------------------
// Inner circuits
// ---------------------------------------------------------------------------------------------

const LOG_INV_RATE: usize = 1;

/// CRC-64 over four input words: the same fixture the recursion end-to-end test measures, so the
/// plain baseline here is comparable to the numbers in the delegation design doc.
fn crc64_cs() -> ConstraintSystem {
	const POLY_REFLECTED: u64 = 0xd800000000000000;
	const INIT: u64 = 0xffffffffffffffff;
	const XOR_OUT: u64 = 0xffffffffffffffff;

	let builder = CircuitBuilder::new();
	let input: [Wire; 4] = std::array::from_fn(|_| builder.add_inout());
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
	builder.build().constraint_system().clone()
}

/// SHA-256 single-block compression: the circuit the native ZK timings were taken over.
fn sha256_cs() -> ConstraintSystem {
	sha256_chain_cs(1)
}

/// A chain of `n` SHA-256 compressions, to scale the inner circuit up.
fn sha256_chain_cs(n: usize) -> ConstraintSystem {
	use binius_circuits::sha256::{State, sha256_compress};
	let circuit = CircuitBuilder::new();
	let mut state = State::iv(&circuit);
	for _ in 0..n {
		let input: [Wire; 16] = std::array::from_fn(|_| circuit.add_witness());
		state = sha256_compress(&circuit, state, input);
	}
	let output: [Wire; 8] = std::array::from_fn(|_| circuit.add_inout());
	let mask32 = circuit.add_constant(Word::MASK_32);
	for (actual, expected) in state.0.iter().zip(output) {
		circuit.assert_eq("eq", circuit.band(*actual, mask32), expected);
	}
	circuit.build().constraint_system().clone()
}

// ---------------------------------------------------------------------------------------------
// Counting channel: an exact event trace of a verifier run
// ---------------------------------------------------------------------------------------------

#[derive(Default, Debug, Clone)]
struct Counts {
	recv_elems: usize,
	observe_elems: usize,
	observe_words: usize,
	samples: usize,
	sample_bits_calls: usize,
	asserts: usize,
	claim_recvs: usize,
	subset_sum_calls: usize,
	subset_sum_elems: usize,
	select_calls: usize,
	select_elems: usize,
	/// (leaf_size, depth) per commitment, in order.
	commitments: Vec<(usize, usize)>,
	/// (leaf_size, depth, n_indices) per multi-opening.
	openings: Vec<(usize, usize, usize)>,
	/// (leaf_size, depth) per fully-received committed vector.
	vectors: Vec<(usize, usize)>,
}

/// Implements the three channel traits with dummy values, recording every event.
///
/// All protocol control flow is shape-driven (no branch reads a received value), and every value
/// check goes through `assert_zero`, which is a no-op here — the same property the symbolic
/// recording relies on. Zero elements are safe: field ops never panic on zero
/// (`invert_or_zero(0) = 0`).
#[derive(Default)]
struct CountingChannel {
	c: Counts,
}

impl IPVerifierChannel<B128> for CountingChannel {
	type Elem = B128;

	fn recv_one(&mut self) -> Result<B128, IpError> {
		self.c.recv_elems += 1;
		Ok(B128::ZERO)
	}

	fn sample(&mut self) -> B128 {
		self.c.samples += 1;
		B128::ZERO
	}

	fn observe_one(&mut self, val: B128) -> B128 {
		self.c.observe_elems += 1;
		val
	}

	fn assert_zero(&mut self, _val: B128) -> Result<(), IpError> {
		self.c.asserts += 1;
		Ok(())
	}

	fn recv_public_claim(&mut self) -> Result<B128, binius_ip::channel::Error> {
		// Counted apart from `recv_one`: a claim is one element the receiver must check, and the
		// cost models below attribute it separately.
		self.c.claim_recvs += 1;
		Ok(B128::ZERO)
	}
}

impl WordIPVerifierChannel<B128> for CountingChannel {
	type Word = Word;

	fn observe_words(&mut self, words: &[Word]) -> Vec<Word> {
		self.c.observe_words += words.len();
		words.to_vec()
	}

	fn subset_sum(&mut self, elems: &[B128], word: &Word) -> B128 {
		self.c.subset_sum_calls += 1;
		self.c.subset_sum_elems += elems.len();
		subset_sum_word(elems, *word)
	}

	fn select(&mut self, elems: &[B128], word: &Word) -> B128 {
		self.c.select_calls += 1;
		self.c.select_elems += elems.len();
		select_word(elems, *word)
	}

	fn sample_bits(&mut self, _bits: usize) -> Word {
		self.c.sample_bits_calls += 1;
		Word::ZERO
	}

	fn pack_words(&mut self, words: &[Word]) -> Vec<B128> {
		pack_words_concrete::<B128, B128>(words)
	}
}

impl MerkleIPVerifierChannel<B128> for CountingChannel {
	type Commitment = (usize, usize);

	fn recv_merkle_commitment(
		&mut self,
		leaf_size: usize,
		depth: usize,
	) -> Result<Self::Commitment, MerkleError> {
		self.c.commitments.push((leaf_size, depth));
		Ok((leaf_size, depth))
	}

	fn recv_openings(
		&mut self,
		&(leaf_size, depth): &Self::Commitment,
		indices: &[Word],
	) -> Result<Vec<B128>, MerkleError> {
		self.c.openings.push((leaf_size, depth, indices.len()));
		Ok(vec![B128::ZERO; indices.len() * leaf_size])
	}

	fn recv_committed_vector(
		&mut self,
		&(leaf_size, depth): &Self::Commitment,
	) -> Result<Vec<B128>, MerkleError> {
		self.c.vectors.push((leaf_size, depth));
		Ok(vec![B128::ZERO; leaf_size << depth])
	}
}

// ---------------------------------------------------------------------------------------------
// Drivers
// ---------------------------------------------------------------------------------------------

/// Event trace of the plain (transparent) verify.
fn trace_plain(verifier: &Verifier<Blake3HashSuite>) -> Counts {
	let counting = CountingChannel::default();
	let mut ch = verifier
		.iop_compiler()
		.as_basefold()
		.expect("this measurement is over the BaseFold opening")
		.create_channel(counting);
	let inout = ch.observe_words(&vec![Word::ZERO; verifier.constraint_system().n_inout]);
	// A counting run proves nothing, so the wiring claim is dropped on purpose.
	let _ = verifier.iop_verifier().verify(&inout, &mut ch).unwrap();
	ch.finish().unwrap().c
}

/// Event trace of the ZK verify: inner IOP through the combined channel, then the outer Spartan
/// verify, then the single combined BaseFold opening.
///
/// This mirrors `ZKVerifier::verify` / `ZKWrappedVerifierChannel` exactly, except that the
/// wrapper's one extra `recv_one` per inner `verify_oracle_relation` (the decrypted evaluation)
/// is not replayed here; the caller accounts for it separately (one element per inner relation).
fn trace_zk(zk: &ZKVerifier<Blake3HashSuite>) -> Counts {
	let counting = CountingChannel::default();
	let mut ch = zk.basefold_compiler().create_channel(counting);

	let inout = ch.observe_words(&vec![Word::ZERO; zk.constraint_system().n_inout]);

	// The wrapper receives the outer precommit oracle before any inner interaction.
	let outer = zk.outer_iop_verifier();
	let outer_specs = outer.oracle_specs();
	let precommit_oracle = binius_iop::channel::IOPVerifierChannel::recv_oracle(
		&mut ch,
		outer_specs[0].log_msg_len,
		true,
	)
	.unwrap();

	let _ = zk.inner_iop_verifier().verify(&inout, &mut ch).unwrap();

	let outer_public = vec![B128::ZERO; 1 << outer.constraint_system().log_public()];
	outer
		.verify(precommit_oracle, &outer_public, &mut ch)
		.unwrap();

	ch.finish().unwrap().c
}

// ---------------------------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------------------------

fn dump_fri_params(label: &str, fri: &FRIParams<B128>) {
	println!("  [{label}] FRI params:");
	println!(
		"    rs_code: log_dim={} log_inv_rate={}  n_test_queries={}  index_bits={}",
		fri.rs_code().log_dim(),
		fri.rs_code().log_inv_rate(),
		fri.n_test_queries(),
		fri.index_bits(),
	);
	println!(
		"    fold_arities={:?}  terminal: log_dim={}  log_msg_len={}  n_fold_rounds={}",
		fri.fold_arities(),
		fri.n_final_challenges(),
		fri.log_msg_len(),
		fri.n_fold_rounds(),
	);
	for (i, o) in fri.input_oracles().iter().enumerate() {
		println!(
			"    input_oracle[{i}]: log_lift={} early={} later={} (committed depth={})",
			o.log_lift,
			o.log_early_batch_size,
			o.log_later_batch_size,
			fri.rs_code().log_dim() - o.log_lift + fri.rs_code().log_inv_rate(),
		);
	}
}

fn dump_counts(label: &str, c: &Counts) {
	println!("  [{label}] events:");
	println!(
		"    recv_elems={} observe_elems={} observe_words={} samples={} sample_bits={} asserts={}",
		c.recv_elems, c.observe_elems, c.observe_words, c.samples, c.sample_bits_calls, c.asserts,
	);
	println!(
		"    claim_recvs={}  subset_sum: calls={} elems={}  select: calls={} elems={}",
		c.claim_recvs, c.subset_sum_calls, c.subset_sum_elems, c.select_calls, c.select_elems,
	);
	println!("    commitments: {:?}", c.commitments);
	println!("    openings (leaf_size, depth, n_indices): {:?}", c.openings);
	println!("    vectors: {:?}", c.vectors);
	println!("    merkle model: {}", merkle_model(c));
	println!("    challenger model: {}", challenger_model(c));
}

/// Rough in-circuit AND cost of the Fiat-Shamir challenger for a trace, from the per-unit costs
/// pinned by `binius_recursion::challenger`'s tests: ~400 AND per observed 64-byte block, 5 AND
/// per observed word's byte reversal, ~700 AND per 32 sampled bytes (refill compressions), plus
/// small per-read costs.
// The cost formulas below are written to be read against the tables they cite, so they stay as
// written sums rather than the nested `mul_add` calls clippy prefers. Rounding is irrelevant here:
// these are projections printed for comparison, not values anything asserts on.
#[allow(clippy::suboptimal_flops)]
fn challenger_model(c: &Counts) -> String {
	let observed_bytes =
		16 * (c.recv_elems + c.observe_elems) + 8 * c.observe_words + 32 * c.commitments.len();
	let sampled_bytes = 16 * c.samples + 4 * c.sample_bits_calls;
	let observe_and = 400.0 * (observed_bytes as f64 / 64.0) + 5.0 * (observed_bytes as f64 / 8.0);
	let sample_and = 700.0 * (sampled_bytes as f64 / 32.0)
		+ 12.0 * c.samples as f64
		+ 4.0 * c.sample_bits_calls as f64;
	format!(
		"observed_bytes={observed_bytes} sampled_bytes={sampled_bytes} observe_and={observe_and:.0} sample_and={sample_and:.0}"
	)
}

/// In-circuit AND cost of the Merkle work in a trace, using the per-unit costs pinned by
/// `binius_recursion::merkle`'s tests:
///
/// - opening: `leaf_and(leaf) + 746*(D-L) + 4*2^L` per query
/// - decommitted layer: `380*(2^L - 1)` once per opened commitment
/// - committed vector: two-lane leaf hashing plus a `380`-per-node rebuild
///
/// Leaf hashing is `697` AND for one 64-byte-padded block plus ~`396` per further block.
// The cost formulas below are written to be read against the tables they cite, so they stay as
// written sums rather than the nested `mul_add` calls clippy prefers. Rounding is irrelevant here:
// these are projections printed for comparison, not values anything asserts on.
#[allow(clippy::suboptimal_flops)]
fn merkle_model(c: &Counts) -> String {
	let scheme = BinaryMerkleTreeScheme::<B128, Blake3HashSuite>::new();
	let leaf_and = |elems: usize| {
		let blocks = (elems * 16 + 9).div_ceil(64);
		697.0 + 396.0 * (blocks as f64 - 1.0)
	};
	let mut opening_and = 0f64;
	for &(leaf_size, depth, n_indices) in &c.openings {
		let l = scheme.optimal_verify_layer(n_indices, depth);
		opening_and += 380.0 * ((1usize << l) as f64 - 1.0);
		opening_and += n_indices as f64
			* (leaf_and(leaf_size) + 746.0 * (depth - l) as f64 + 4.0 * (1usize << l) as f64);
	}
	let mut vector_and = 0f64;
	for &(leaf_size, depth) in &c.vectors {
		let n_leaves = 1usize << depth;
		// Pairs of leaves share a two-lane core, so a pair costs about one single-lane hash.
		vector_and += (n_leaves as f64 / 2.0).max(1.0) * leaf_and(leaf_size) * 1.015;
		vector_and += 380.0 * (n_leaves as f64 - 1.0);
	}
	format!("opening_and={opening_and:.0} vector_and={vector_and:.0}")
}

// ---------------------------------------------------------------------------------------------
// The measurements
// ---------------------------------------------------------------------------------------------

fn measure(name: &str, cs: ConstraintSystem) {
	measure_at_rate(name, cs, LOG_INV_RATE);
}

fn measure_at_rate(name: &str, cs: ConstraintSystem, log_inv_rate: usize) {
	println!("==== {name} (log_inv_rate={log_inv_rate}) ====");
	println!(
		"  inner: n_inout={} n_and={} n_bmul(imul)={} n_witness_words~2^{}",
		cs.n_inout,
		cs.and_constraints.len(),
		cs.imul_constraints.len(),
		Verifier::<Blake3HashSuite>::setup(cs.clone(), log_inv_rate)
			.unwrap()
			.log_witness_words(),
	);

	// --- plain ---
	let verifier = Verifier::<Blake3HashSuite>::setup(cs.clone(), log_inv_rate).unwrap();
	dump_fri_params(
		"plain",
		verifier
			.fri_params()
			.expect("a BaseFold PCS carries FRI parameters"),
	);
	let plain_counts = trace_plain(&verifier);
	dump_counts("plain", &plain_counts);

	// --- ZK ---
	let zk = ZKVerifier::<Blake3HashSuite>::setup(cs, log_inv_rate).unwrap();
	let outer_cs = zk.outer_iop_verifier().constraint_system();
	println!(
		"  [zk] outer CS (padded): n_public={} (log={}) n_inout={} n_precommit={} (log={}) n_private={} (log={}) n_mul={} mask_dims={:?}",
		outer_cs.n_public(),
		outer_cs.log_public(),
		outer_cs.n_inout(),
		outer_cs.n_precommit(),
		outer_cs.log_precommit(),
		outer_cs.n_private(),
		outer_cs.log_private(),
		outer_cs.mul_constraints().len(),
		outer_cs.mask_dims(),
	);
	dump_fri_params("zk", zk.basefold_compiler().fri_params());
	let zk_counts = trace_zk(&zk);
	dump_counts("zk", &zk_counts);
}

#[test]
fn zk_leaf_cost_crc64() {
	measure("crc64", crc64_cs());
}

#[test]
fn zk_leaf_cost_sha256() {
	measure("sha256", sha256_cs());
}

#[test]
fn zk_leaf_cost_sha256_x16() {
	measure("sha256x16", sha256_chain_cs(16));
}

#[test]
fn zk_leaf_cost_sha256_x64() {
	measure("sha256x64", sha256_chain_cs(64));
}

#[test]
fn zk_leaf_cost_sha256_x256() {
	measure("sha256x256", sha256_chain_cs(256));
}

#[test]
fn zk_leaf_cost_rate_sensitivity() {
	for rate in [1, 2, 3] {
		println!(
			"n_test_queries(96, {rate}) = {}",
			binius_verifier::fri::calculate_n_test_queries(96, rate)
		);
	}
	measure_at_rate("sha256", sha256_chain_cs(1), 2);
	measure_at_rate("sha256x64", sha256_chain_cs(64), 2);
}

/// Records the full ZK verify shape as a real circuit: inner IOP verify, outer Spartan verify,
/// and the single combined BaseFold opening, all over the builder channel.
///
/// Two known deviations from the true wrapped circuit, both small:
/// - the inner verifier's private arithmetic IS emitted here, where the ZK wrapper would suppress
///   it (its elements are value-less) — an overcount on the order of the plain circuit's BMUL
///   column (~5-20k);
/// - the wrapper's one extra `recv_one` per inner oracle relation is absent (~1 element).
///
/// The outer public vector enters as constants. Its only consumer is the public wiring eval,
/// which the Spartan verifier now evaluates inline over channel elements; constant public
/// entries fold, so the recorded cost of that eval is its challenge-tensor arithmetic alone.
#[test]
fn zk_leaf_cost_zk_recorded() {
	for (name, cs) in [
		("sha256", sha256_chain_cs(1)),
		("sha256x64", sha256_chain_cs(64)),
	] {
		let zk = ZKVerifier::<Blake3HashSuite>::setup(cs.clone(), LOG_INV_RATE).unwrap();
		let builder_channel = Binius64BuilderChannel::<Blake3Merkle>::new();
		let mut ch = zk.basefold_compiler().create_channel(builder_channel);

		let inout = ch.observe_words(&vec![Word::ZERO; cs.n_inout]);

		// The wrapper receives the outer precommit oracle before any inner interaction.
		let outer = zk.outer_iop_verifier();
		let outer_specs = outer.oracle_specs();
		let precommit_oracle = binius_iop::channel::IOPVerifierChannel::recv_oracle(
			&mut ch,
			outer_specs[0].log_msg_len,
			true,
		)
		.unwrap();

		// This records to measure, not to prove: the wiring claim goes nowhere on purpose, and
		// nothing is left unproven because nothing is being proved.
		let _ = zk.inner_iop_verifier().verify(&inout, &mut ch).unwrap();

		let outer_public = vec![
			binius_recursion::SymbolicElem::from(B128::ZERO);
			1 << outer.constraint_system().log_public()
		];
		outer
			.verify(precommit_oracle, &outer_public, &mut ch)
			.unwrap();

		let builder_channel = ch.finish().unwrap();
		let recorded = builder_channel.build();
		let stat = CircuitStat::collect(&recorded.circuit);
		println!(
			"RECORDED {name} ZK: gates={} AND={} BMUL={} ZERO={} inputs={}",
			stat.n_gates,
			stat.n_and_constraints,
			stat.n_bmul_constraints,
			stat.n_zero_constraints,
			recorded.inputs.len(),
		);
	}
}

/// Exact plain-path baseline: the recorded circuit's stats, with the monster delegated (the
/// architecture's configuration; the constrained monster is linear in the inner circuit and
/// already measured elsewhere).
#[test]
fn zk_leaf_cost_plain_recorded_baseline() {
	for (name, cs) in [
		("crc64", crc64_cs()),
		("sha256", sha256_cs()),
		("sha256x16", sha256_chain_cs(16)),
		("sha256x64", sha256_chain_cs(64)),
		("sha256x256", sha256_chain_cs(256)),
	] {
		let verifier = Verifier::<Blake3HashSuite>::setup(cs.clone(), LOG_INV_RATE).unwrap();
		let builder_channel = Binius64BuilderChannel::<Blake3Merkle>::new();
		let mut ch = verifier
			.iop_compiler()
			.as_basefold()
			.expect("this measurement is over the BaseFold opening")
			.create_channel(builder_channel);
		let inout = ch.observe_words(&vec![Word::ZERO; cs.n_inout]);
		let claim = verifier.iop_verifier().verify(&inout, &mut ch).unwrap();
		let recorded = {
			let mut inner = ch.finish().unwrap();
			inner.publish_claim(&claim.inputs, &claim.claimed);
			drop(claim);
			inner.build()
		};
		let stat = CircuitStat::collect(&recorded.circuit);
		println!(
			"RECORDED {name} plain/delegated: gates={} AND={} BMUL={} ZERO={} inputs={}",
			stat.n_gates,
			stat.n_and_constraints,
			stat.n_bmul_constraints,
			stat.n_zero_constraints,
			recorded.inputs.len(),
		);
	}
}
