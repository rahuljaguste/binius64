// Copyright 2026 The Binius Developers

//! Census of the ZK wrapper's outer constraint system, for pricing an in-circuit ZK verify.
//!
//! The in-circuit cost of the outer Spartan verification carries terms linear in the outer
//! constraint system: the eq tensor at `r_x` (one BMUL per padded constraint) and one wiring
//! transparent per committed segment (one BMUL per (constraint, operand) pair touching that
//! segment, plus an `r_y` tensor of the segment's size). This test counts those exactly.

use binius_circuits::sha256::{State, sha256_compress};
use binius_core::{constraint_system::ConstraintSystem, word::Word};
use binius_frontend::{CircuitBuilder, Wire};
use binius_hash::StdHashSuite;
use binius_spartan_frontend::constraint_system::WitnessSegment;
use binius_verifier::zk_config::ZKVerifier;

const LOG_INV_RATE: usize = 1;

/// A chain of `n` SHA-256 compressions.
fn sha256_chain_cs(n: usize) -> ConstraintSystem {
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

fn census(name: &str, cs: ConstraintSystem) {
	let zk = ZKVerifier::<StdHashSuite>::setup(cs, LOG_INV_RATE).unwrap();
	let outer = zk.outer_iop_verifier().constraint_system();
	let one = outer.one_wire();

	let mut n_pad = 0usize;
	// Operand touches per segment: the BMUL count of that segment's wiring transparent.
	let (mut touch_public, mut touch_precommit, mut touch_private) = (0usize, 0usize, 0usize);
	for mc in outer.mul_constraints() {
		let ops = [&mc.a, &mc.b, &mc.c];
		let is_pad = ops.iter().all(|o| {
			let w = o.wires();
			w.len() == 1 && w[0] == one
		});
		if is_pad {
			n_pad += 1;
			continue;
		}
		for o in ops {
			let mut seen = [false; 3];
			for w in o.wires() {
				match w.segment {
					WitnessSegment::Public => seen[0] = true,
					WitnessSegment::Precommit => seen[1] = true,
					WitnessSegment::Private => seen[2] = true,
				}
			}
			touch_public += usize::from(seen[0]);
			touch_precommit += usize::from(seen[1]);
			touch_private += usize::from(seen[2]);
		}
	}

	let n_total = outer.mul_constraints().len();
	println!(
		"CENSUS {name}: outer mul constraints: padded={} real={} padding={}  n_constants={} n_inout={}",
		n_total,
		n_total - n_pad,
		n_pad,
		outer.constants().len(),
		outer.n_inout(),
	);
	println!(
		"CENSUS {name}: operand touches (=BMUL per wiring transparent): public={touch_public} precommit={touch_precommit} private={touch_private}",
	);
	println!(
		"CENSUS {name}: segment sizes: n_public={} (log={}) n_precommit={} (log={}) n_private={} (log={}) mask_dims={:?}",
		outer.n_public(),
		outer.log_public(),
		outer.n_precommit(),
		outer.log_precommit(),
		outer.n_private(),
		outer.log_private(),
		outer.mask_dims(),
	);
}

/// CRC-64 over four words: no IMUL, few AND constraints, mostly XOR.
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

#[test]
fn zk_outer_census_crc64() {
	let cs = crc64_cs();
	println!(
		"inner crc64: n_and={} n_imul={} n_bmul={} n_zero={}",
		cs.and_constraints.len(),
		cs.imul_constraints.len(),
		cs.bmul_constraints.len(),
		cs.zero_constraints.len(),
	);
	census("crc64", cs);
}

#[test]
fn zk_outer_census_sha256() {
	let cs = sha256_chain_cs(1);
	println!(
		"inner sha256x1: n_and={} n_imul={} n_bmul={} n_zero={}",
		cs.and_constraints.len(),
		cs.imul_constraints.len(),
		cs.bmul_constraints.len(),
		cs.zero_constraints.len(),
	);
	census("sha256x1", cs);
}

#[test]
fn zk_outer_census_sha256_x16() {
	census("sha256x16", sha256_chain_cs(16));
}

#[test]
fn zk_outer_census_sha256_x64() {
	census("sha256x64", sha256_chain_cs(64));
}

#[test]
fn zk_outer_census_sha256_x256() {
	census("sha256x256", sha256_chain_cs(256));
}
