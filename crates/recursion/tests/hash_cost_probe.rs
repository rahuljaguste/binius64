// Copyright 2026 The Binius Developers

//! Cost probe: SHA-256 versus BLAKE3 block compression, in circuit.
//!
//! Merkle openings are ~71% of a recorded ZK leaf, and after the recording cache lands, proving is
//! ~93% of per-transaction wall clock — so this 71% is the dominant remaining cost. The recursion
//! crate's Merkle gadget is hard-bound to SHA-256 (`sha256_compress`, `sha256_compress_2x`,
//! `sha256_fixed`), but a BLAKE3 compression circuit already exists with a matching shape, and the
//! branch this work sits on is named for it.
//!
//! Before porting the Merkle gadget, measure whether the port is worth making. The whole saving is
//! bounded by the ratio below: replacing the hash cannot beat it.
//!
//! Nothing here is a soundness claim; it counts constraints on isolated compressions.

use binius_circuits::{
	blake3::{blake3_compress, blake3_compress_2x},
	sha256::{State, sha256_compress, sha256_compress_2x},
};
use binius_core::word::Word;
use binius_frontend::{CircuitBuilder, CircuitStat};

/// Constraints for a circuit built by `f`, minus the empty-builder baseline.
fn cost(label: &str, f: impl Fn(&CircuitBuilder)) -> usize {
	let builder = CircuitBuilder::new();
	f(&builder);
	let circuit = builder.build();
	let stat = CircuitStat::collect(&circuit);
	let total = stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints;
	println!(
		"  {label:<34} {:>6} AND  {:>5} BMUL  {:>6} ZERO  = {total}",
		stat.n_and_constraints, stat.n_bmul_constraints, stat.n_zero_constraints,
	);
	total
}

#[test]
fn sha256_vs_blake3_compression_cost() {
	println!("\nIn-circuit block compression cost — the bound on what swapping the hash can buy\n");

	let sha_1 = cost("sha256_compress (1 lane)", |b| {
		let state = State(std::array::from_fn(|_| b.add_witness()));
		let m: [_; 16] = std::array::from_fn(|_| b.add_witness());
		let out = sha256_compress(b, state, m);
		// Observe the output, or the frontend prunes the whole computation as dead.
		for w in out.0 {
			b.assert_eq("keep", w, b.add_inout());
		}
	});

	let sha_2 = cost("sha256_compress_2x (2 lanes)", |b| {
		let state = State(std::array::from_fn(|_| b.add_witness()));
		let m: [_; 16] = std::array::from_fn(|_| b.add_witness());
		let out = sha256_compress_2x(b, state, m);
		for w in out.0 {
			b.assert_eq("keep", w, b.add_inout());
		}
	});

	let blake_1 = cost("blake3_compress (1 lane)", |b| {
		let cv: [_; 8] = std::array::from_fn(|_| b.add_witness());
		let block: [_; 16] = std::array::from_fn(|_| b.add_witness());
		let counter = b.add_witness();
		let block_len = b.add_constant(Word::from_u64(64));
		let flags = b.add_constant(Word::ZERO);
		let out = blake3_compress(b, cv, block, counter, block_len, flags);
		for w in out {
			b.assert_eq("keep", w, b.add_inout());
		}
	});

	let blake_2 = cost("blake3_compress_2x (2 lanes)", |b| {
		let cv: [_; 8] = std::array::from_fn(|_| b.add_witness());
		let block: [_; 16] = std::array::from_fn(|_| b.add_witness());
		let counter_lo = b.add_witness();
		let counter_hi = b.add_witness();
		let block_len = b.add_constant(Word::from_u64(64));
		let flags = b.add_constant(Word::ZERO);
		let out = blake3_compress_2x(b, cv, block, counter_lo, counter_hi, block_len, flags);
		for w in out {
			b.assert_eq("keep", w, b.add_inout());
		}
	});

	println!("\n  per compression, single lane:  sha256 {sha_1}  blake3 {blake_1}");
	println!("  per compression, two lanes:    sha256 {sha_2}  blake3 {blake_2}");
	if blake_1 < sha_1 {
		println!(
			"\n  BLAKE3 is {:.2}x cheaper single-lane, {:.2}x two-lane.",
			sha_1 as f64 / blake_1 as f64,
			sha_2 as f64 / blake_2 as f64,
		);
		// Merkle is ~71% of a 9.82M-constraint leaf. Replacing the hash scales that share.
		let share = 0.71;
		let ratio = blake_1 as f64 / sha_1 as f64;
		println!(
			"  Applied to the {:.0}% of a leaf that is Merkle: leaf 9,820,589 -> ~{:.0} ({:.2}x overall).",
			share * 100.0,
			9_820_589.0 * ((1.0 - share) + share * ratio),
			1.0 / ((1.0 - share) + share * ratio),
		);
	} else {
		println!("\n  BLAKE3 is NOT cheaper here — swapping the hash is not the lever.");
	}
	println!("\n  Bound, not forecast: the Merkle gadget also does padding, rewiring and layer");
	println!("  folding, and only the compressions change. Treat this as the ceiling.");
}
