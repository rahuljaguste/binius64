// Copyright 2026 The Binius Developers

//! Phase attribution of the ZK wrapper's outer constraint system, and the finding it pins.
//!
//! The wrapper's outer CS — what `ZKVerifier::setup` records by symbolically executing the inner
//! IOP verifier — measures ~296k real constraints with a ~98k-wire private segment, and is a
//! protocol constant: the same for a 256-AND CRC-64 and a 745k-AND SHA-256 chain, and across
//! Reed–Solomon rates. This matters because the in-circuit cost of verifying a ZK-wrapped proof
//! is dominated by terms sized by this system: the Merkle trees of the outer oracles (the private
//! oracle's tree is the single deepest), the eq tensor at `r_x`, and the wiring transparents.
//!
//! # The finding, pinned by `phase_timeline`
//!
//! Essentially the whole private segment is ONE subroutine, called twice. Of the 98,527 raw mul
//! constraints the builder records for the CRC-64 fixture, all but 735 sit in two identical
//! blocks of 48,896 mul (+49,025 zero) each:
//!
//! - `binius_verifier::ring_switch::verify`'s basis transpose (`TensorAlgebra::transpose` on the
//!   128 received `s_hat_v` elements), reached once from `IOPVerifier::verify` for the witness
//!   claim and once from `reduction::verify_public_eval` for the public-segment claim;
//! - each lowered through `CircuitElem::square_transpose` into the spartan-verifier wrapper's
//!   `square_transpose` gadget, which HINTS the 128x128 matrix of B1 coefficients and pays, per
//!   coefficient, a Frobenius subfield-membership check (one squaring, one assert) plus a
//!   constant-scaled reconstruction sum — ~3 x 2^14 constraints per call.
//!
//! Two fix shapes, in order of containment: batch the membership checks (Frobenius is additive
//! in characteristic 2, so one random linear combination collapses them), or move the transpose
//! across the one-time pad (a fixed B1-linear map commutes with XOR decryption, so the prover can
//! send the transposed form — needs the matching spartan-prover change). Either collapses the
//! outer private segment from ~98k wires to ~1-2k, shrinking the deepest outer Merkle tree and
//! the linear arithmetic together.
//!
//! Caveat that bounds the prize: at large inner circuits the inner trace oracle's tree dominates
//! the combined FRI anyway, so this lever matters most exactly where the ZK/plain in-circuit
//! ratio is worst — small leaves.
//!
//! The exact counts below are pinned deliberately, following the repo's convention of pinning
//! gadget costs in tests: a change here is a change to the wrapper's cost structure, and should
//! arrive as a decision rather than drift.

use std::collections::BTreeMap;

use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment},
	word::Word,
};
use binius_field::Ghash128b as B128;
use binius_frontend::{CircuitBuilder, Wire};
use binius_ip::channel::WordIPVerifierChannel;
use binius_math::BinarySubspace;
use binius_spartan_frontend::compiler::compile;
use binius_spartan_verifier::wrapper::IronSpartanBuilderChannel;
use binius_verifier::{
	IOPVerifier,
	reduction::{Instances, reduce_constraints},
	verify_bitand_reduction,
};

/// CRC-64 over four words: 256 AND, 764 ZERO, no IMUL. The small fixture the counts are pinned
/// on; the attribution is the same for every inner circuit tried (the blocks are protocol
/// constants).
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

/// SHA-256 single-block compression, for the cross-circuit flatness check.
fn sha256_cs() -> ConstraintSystem {
	use binius_circuits::sha256::{State, sha256_compress};
	let circuit = CircuitBuilder::new();
	let mut state = State::iv(&circuit);
	let input: [Wire; 16] = std::array::from_fn(|_| circuit.add_witness());
	state = sha256_compress(&circuit, state, input);
	let output: [Wire; 8] = std::array::from_fn(|_| circuit.add_inout());
	let mask32 = circuit.add_constant(Word::MASK_32);
	for (actual, expected) in state.0.iter().zip(output) {
		circuit.assert_eq("eq", circuit.band(*actual, mask32), expected);
	}
	circuit.build().constraint_system().clone()
}

/// A builder channel that snapshots the constraint counts at every channel event, so the delta
/// between consecutive events attributes constraints to the arithmetic between them.
///
/// A copy of `IronSpartanBuilderChannel`'s semantics with the snapshots added; kept local to the
/// probe so the production channel carries no instrumentation.
mod timeline {
	use std::{
		cell::RefCell,
		rc::{Rc, Weak},
	};

	use binius_core::word::Word;
	use binius_field::Ghash128b as B128;
	use binius_iop::channel::{IOPVerifierChannel, OracleSpec, TransparentEvalFn};
	use binius_ip::channel::{
		IPVerifierChannel, WordIPVerifierChannel, n_packed_elems, select_word, subset_sum_word,
	};
	use binius_spartan_frontend::circuit_builder::{CircuitBuilder, ConstraintBuilder};
	use binius_spartan_verifier::wrapper::circuit_elem::CircuitElem;

	type Elem = CircuitElem<B128, ConstraintBuilder<B128>>;

	pub struct TimelineChannel {
		builder: Rc<RefCell<ConstraintBuilder<B128>>>,
		/// (event kind, mul count, zero count, derived-wire count), one entry per channel event,
		/// taken on entry — so each entry's deltas against the previous one belong to the
		/// arithmetic between them. Derived wires are tracked alongside constraints because they
		/// are what the public segment is made of, and the public segment is the outer CS's
		/// dominant term.
		pub log: Vec<(&'static str, usize, usize, usize)>,
		/// Derived wires allocated inside (subset_sum, select, pack_words). These are compute
		/// helpers rather than transcript events, so they fall between two snapshots and would
		/// otherwise be invisible in the timeline.
		pub derived_by_helper: (usize, usize, usize),
	}

	impl TimelineChannel {
		pub fn new() -> Self {
			Self {
				builder: Rc::new(RefCell::new(ConstraintBuilder::new())),
				log: Vec::new(),
				derived_by_helper: (0, 0, 0),
			}
		}

		fn snap(&mut self, kind: &'static str) {
			let builder = self.builder.borrow();
			let (m, z) = builder.probe_counts();
			let (derived, ..) = builder.probe_wire_counts();
			drop(builder);
			self.log.push((kind, m, z, derived));
		}

		fn alloc_inout_elem(&self) -> Elem {
			let wire = self.builder.borrow_mut().alloc_inout();
			CircuitElem::wire(&self.builder, wire)
		}

		fn alloc_precommit_elem(&self) -> Elem {
			let wire = self.builder.borrow_mut().alloc_precommit();
			CircuitElem::wire(&self.builder, wire)
		}

		/// The raw counts after the run, including arithmetic after the last channel event.
		pub fn final_counts(&self) -> (usize, usize) {
			self.builder.borrow().probe_counts()
		}

		/// Derived wires allocated over the whole run.
		pub fn final_derived(&self) -> usize {
			self.builder.borrow().probe_wire_counts().0
		}
	}

	impl IPVerifierChannel<B128> for TimelineChannel {
		type Elem = Elem;

		fn recv_one(&mut self) -> Result<Elem, binius_ip::channel::Error> {
			self.snap("recv");
			let inout = self.alloc_inout_elem();
			let key = self.alloc_precommit_elem();
			Ok(inout - key)
		}

		fn sample(&mut self) -> Elem {
			self.snap("sample");
			self.alloc_inout_elem()
		}

		fn observe_one(&mut self, _val: B128) -> Elem {
			self.snap("observe");
			self.alloc_inout_elem()
		}

		fn assert_zero(&mut self, val: Elem) -> Result<(), binius_ip::channel::Error> {
			self.snap("assert");
			match val {
				CircuitElem::Constant(c) => {
					if c == binius_field::Field::ZERO {
						Ok(())
					} else {
						Err(binius_ip::channel::Error::InvalidAssert)
					}
				}
				CircuitElem::Wire { builder, wire } => {
					assert!(Weak::ptr_eq(&Rc::downgrade(&self.builder), &builder));
					self.builder.borrow_mut().assert_zero(wire);
					Ok(())
				}
			}
		}

		fn recv_public_claim(&mut self) -> Result<Elem, binius_ip::channel::Error> {
			self.snap("recv_public_claim");
			// Mirror `IronSpartanBuilderChannel`: a claim arrives unencrypted, so it takes one
			// inout wire and no precommit key.
			Ok(self.alloc_inout_elem())
		}
	}

	impl WordIPVerifierChannel<B128> for TimelineChannel {
		type Word = Word;

		fn observe_words(&mut self, words: &[Word]) -> Vec<Word> {
			self.snap("observe_words");
			words.to_vec()
		}

		fn subset_sum(&mut self, elems: &[Elem], word: &Word) -> Elem {
			let before = self.builder.borrow().probe_wire_counts().0;
			let out = subset_sum_word(elems, *word);
			self.derived_by_helper.0 += self.builder.borrow().probe_wire_counts().0 - before;
			out
		}

		fn select(&mut self, elems: &[Elem], word: &Word) -> Elem {
			let before = self.builder.borrow().probe_wire_counts().0;
			let out = select_word(elems, *word);
			self.derived_by_helper.1 += self.builder.borrow().probe_wire_counts().0 - before;
			out
		}

		fn sample_bits(&mut self, _bits: usize) -> Word {
			self.snap("sample_bits");
			Word::ZERO
		}

		fn pack_words(&mut self, words: &[Word]) -> Vec<Elem> {
			// Mirror `IronSpartanBuilderChannel`: the statement enters as inout wires, one per
			// packed element, so the recorded system is not fixed to the statement it was built
			// against. Nothing derived is allocated, so the helper tally stays untouched.
			(0..n_packed_elems::<B128>(words.len()))
				.map(|_| self.alloc_inout_elem())
				.collect()
		}
	}

	impl IOPVerifierChannel<B128> for TimelineChannel {
		type Oracle = ();

		fn remaining_oracle_specs(&self) -> &[OracleSpec] {
			&[]
		}

		fn recv_oracle(
			&mut self,
			_log_msg_len: usize,
			_is_witness_dependent: bool,
		) -> Result<(), binius_iop::channel::Error> {
			self.snap("recv_oracle");
			Ok(())
		}

		fn verify_oracle_relation(
			&mut self,
			_oracle: (),
			_transparent: TransparentEvalFn<Elem>,
			claim: Elem,
		) -> Result<(), binius_iop::channel::Error> {
			self.snap("relation");
			let decrypted_claim = self.alloc_inout_elem();
			self.assert_zero(claim - decrypted_claim)?;
			Ok(())
		}
	}
}

/// Raw mul constraints one ring-switch basis transpose records: one Frobenius squaring per
/// coefficient of the `square_transpose` gadget's 128x128 hint matrix, and nothing else.
///
/// Was 48,896 while the gadget's basis combinations were built out of multiplications. Operands
/// carry coefficients now, so the reconstruction and transposed-output sums are linear constraints
/// and only the membership check still multiplies — see
/// `spartan-verifier/tests/transpose_cost_probe.rs`.
const TRANSPOSE_BLOCK_MUL: usize = 16_384;
/// The zero constraints the same block records: the per-coefficient membership asserts, plus the
/// `2 * degree` basis combinations that used to be multiplications.
const TRANSPOSE_BLOCK_ZERO: usize = 16_769;

/// The two ring-switch transposes are, to within 735 constraints, the entire private machinery
/// the wrapper records for the inner verifier.
#[test]
fn phase_timeline() {
	let cs = crc64_cs();
	let n_inout = cs.n_inout;
	let log_public_words = cs.log_public_words(InoutSegment::Public);
	println!(
		"INNER crc64: n_const={} n_inout={} n_public_words={} log_public_words={log_public_words}",
		cs.n_const(),
		cs.n_inout,
		cs.n_public_values(),
	);
	println!(
		"INNER crc64 shape: n_and={} n_zero={} n_imul={} n_bmul={} n_private={} log_witness_words={}",
		cs.and_constraints.len(),
		cs.zero_constraints.len(),
		cs.imul_constraints.len(),
		cs.bmul_constraints.len(),
		cs.n_private,
		cs.log_witness_words(InoutSegment::Public),
	);
	let verifier = IOPVerifier::new(cs, log_public_words);

	let mut ch = timeline::TimelineChannel::new();
	let inout = vec![Word::ZERO; n_inout];
	// The wiring claim is dropped: `ZKVerifier::verify` checks it natively over the public
	// segment, so the outer system this probe measures carries nothing for it.
	let _ = verifier.verify(&inout, &mut ch).unwrap();

	let (final_mul, final_zero) = ch.final_counts();
	let final_derived = ch.final_derived();
	let (d_subset, d_select, d_pack) = ch.derived_by_helper;
	println!(
		"TIMELINE derived by helper: subset_sum={d_subset} select={d_select} pack_words={d_pack} \
		 (of {final_derived} total)"
	);
	let log = std::mem::take(&mut ch.log);
	println!(
		"TIMELINE: {} events, final raw mul={final_mul} zero={final_zero} derived={final_derived}",
		log.len()
	);

	// Collect every inter-event gap that emitted more than 10k mul constraints.
	let mut blocks = Vec::new();
	let mut prev = (0usize, 0usize, 0usize);
	// And, separately, where the derived wires come from: they are the public segment, whose size
	// is what the outer constraint system tracks, so the phase that allocates them is the phase to
	// attack. A gap can be large in one and small in the other.
	let mut derived_blocks: Vec<(usize, &'static str, usize)> = Vec::new();
	for (i, &(kind, m, z, d)) in log.iter().enumerate() {
		let (dm, dz, dd) = (m - prev.0, z - prev.1, d - prev.2);
		if dm > 10_000 {
			println!(
				"TIMELINE block before event {i} [{kind}]: +{dm} mul +{dz} zero +{dd} derived"
			);
			blocks.push((dm, dz));
		}
		if dd > 10_000 {
			derived_blocks.push((dd, kind, i));
		}
		prev = (m, z, d);
	}
	derived_blocks.sort_unstable_by_key(|&(dd, ..)| std::cmp::Reverse(dd));
	println!("TIMELINE derived-wire blocks over 10k, largest first:");
	for (dd, kind, i) in derived_blocks.iter().take(12) {
		println!(
			"  +{dd} derived before event {i} [{kind}]  ({:.1}% of all derived)",
			100.0 * *dd as f64 / final_derived as f64
		);
		// The surrounding events say which part of the verifier the gap sits in; a bare index does
		// not.
		let lo = i.saturating_sub(6);
		let context = log[lo..(*i + 3).min(log.len())]
			.iter()
			.enumerate()
			.map(|(off, &(k, m, _, d))| format!("{}:{k}(m={m},d={d})", lo + off))
			.collect::<Vec<_>>()
			.join(" ");
		println!("      context: {context}");
	}
	let accounted = derived_blocks.iter().map(|&(dd, ..)| dd).sum::<usize>();
	println!(
		"  {accounted} of {final_derived} derived wires ({:.1}%) sit in blocks over 10k; the rest \
		 is spread thin",
		100.0 * accounted as f64 / final_derived as f64
	);

	// The finding: exactly two blocks, identical, each one ring-switch transpose — the witness
	// claim's (`IOPVerifier::verify`) and the public-segment claim's
	// (`reduction::verify_public_eval`), both landing in `ring_switch::verify`'s
	// `TensorAlgebra::transpose`.
	assert_eq!(
		blocks,
		vec![
			(TRANSPOSE_BLOCK_MUL, TRANSPOSE_BLOCK_ZERO),
			(TRANSPOSE_BLOCK_MUL, TRANSPOSE_BLOCK_ZERO)
		],
		"the outer CS's large blocks must be exactly the two ring-switch basis transposes"
	);

	// And nothing else is large: everything outside the two blocks is sumcheck-round and
	// bookkeeping arithmetic.
	let outside = final_mul - 2 * TRANSPOSE_BLOCK_MUL;
	println!("TIMELINE outside blocks: {outside} mul");

	// Which event kinds that total is made of. An exact pin is a good tripwire and a poor
	// explanation: when it moves, this is the difference between "765 != 735" and knowing which
	// part of the verifier moved. Reconstructing it by hand once was enough.
	let mut by_kind: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
	let mut prev_mul = 0usize;
	for &(kind, m, _, _) in log.iter() {
		let dm = m - prev_mul;
		prev_mul = m;
		if dm > 10_000 {
			continue; // one of the two transposes, already accounted for above
		}
		let entry = by_kind.entry(kind).or_default();
		entry.0 += dm;
		entry.1 += 1;
	}
	let mut rows: Vec<_> = by_kind.into_iter().collect();
	rows.sort_by_key(|&(_, (mul, _))| std::cmp::Reverse(mul));
	println!("TIMELINE outside-mul by event kind:");
	for (kind, (mul, n)) in &rows {
		println!("  {kind:>20}: {mul:>6} mul over {n:>4} events");
	}
	assert_eq!(
		rows.iter().map(|(_, (mul, _))| mul).sum::<usize>(),
		outside,
		"the by-kind attribution must account for every mul outside the transposes"
	);

	// The pin. It moved 735 -> 765 across one upstream merge and 765 -> 766 across the next, and
	// the breakdown says where:
	//
	//     recv 379 over 439 events | assert 259 over 6 | relation 127 over 1
	//     recv_public_claim 1 over 1 | recv_oracle 0 | sample 0
	//
	// One of the first thirty is this probe's own channel: `compute_public_value` used to answer
	// from a `hint_varsize`, which costs no mul, and the port replaced it with
	// `recv_public_claim`, which takes an inout element like the real Iron Spartan channel does.
	// The rest was upstream's reshaped reduction, spread thin across `recv` and `assert`.
	//
	// The one added since is in `recv`, and is upstream's operand batching: a claim's operand
	// weights are an equality tensor now rather than a lambda's powers, so the reduction folds one
	// more received element with a multiplication. It is one constraint over 439 receives, which
	// is what this assertion exists to say: thin and explicable, not a new block.
	assert_eq!(
		outside, 766,
		"mul constraints outside the two transposes should stay small and deliberate"
	);
}

/// Per-phase totals, and their flatness across inner circuits.
///
/// The bitand reduction is noise at every scale; `reduce_constraints` carries one transpose (the
/// public-segment claim's); the full verify adds exactly one more (the witness claim's). The
/// finalized-constraint difference between the two drives is the same for every inner circuit,
/// which is what makes the outer CS a protocol constant.
#[test]
fn phase_probe() {
	/// Runs `drive` over a fresh builder channel and reports the compiled (unpadded) system.
	fn record(
		label: &str,
		drive: impl FnOnce(&mut IronSpartanBuilderChannel<B128>),
	) -> (usize, usize) {
		let mut ch = IronSpartanBuilderChannel::<B128>::new();
		drive(&mut ch);
		let builder = ch.finish();
		let (cs, _layout) = compile(builder);
		println!(
			"PHASE {label}: n_mul={} n_private={} n_precommit={} n_public={}",
			cs.mul_constraints().len(),
			cs.n_private(),
			cs.n_precommit(),
			cs.n_public(),
		);
		(cs.mul_constraints().len(), cs.n_private() as usize)
	}

	// The AND-check univariate-skip domain, exactly as `reduce_constraints` builds it.
	let domain = BinarySubspace::<binius_field::Rijndael8b>::default()
		.isomorphic::<B128>()
		.reduce_dim(Word::LOG_BITS + 1);
	for log_n in [8usize, 12, 16] {
		let domain = domain.clone();
		let (n_mul, _) = record(&format!("bitand log_n={log_n}"), move |ch| {
			let _ = verify_bitand_reduction::<B128, _>(log_n, &domain, ch).unwrap();
		});
		assert!(n_mul < 500, "the bitand reduction records only per-round arithmetic");
	}

	for (name, cs) in [("crc64", crc64_cs()), ("sha256", sha256_cs())] {
		let constants = cs.constants.clone();
		let n_inout = cs.n_inout;
		let (reduce_mul, _) = {
			let cs = cs.clone();
			record(&format!("{name} reduce_constraints"), move |ch| {
				// The public segment as the verifier assembles it: constants lift into the
				// channel's word type, the statement is introduced through `observe_words`.
				let statement = ch.observe_words(&vec![Word::ZERO; n_inout]);
				let public = constants
					.iter()
					.copied()
					.chain(statement)
					.collect::<Vec<_>>();
				let _ =
					reduce_constraints(&cs, Instances::Single, InoutSegment::Public, &public, ch)
						.unwrap();
			})
		};
		let (full_mul, full_private) = {
			let n_inout = cs.n_inout;
			let log_public_words = cs.log_public_words(InoutSegment::Public);
			let verifier = IOPVerifier::new(cs, log_public_words);
			record(&format!("{name} full inner verify"), move |ch| {
				let inout = ch.observe_words(&vec![Word::ZERO; n_inout]);
				// The wiring claim is checked outside the circuit; see `phase_timeline`.
				let _ = verifier.verify(&inout, ch).unwrap();
			})
		};

		// The witness-claim ring switch is the only thing `verify` adds beyond
		// `reduce_constraints`, and its finalized size is circuit-independent.
		assert_eq!(
			full_mul - reduce_mul,
			16_894,
			"{name}: verify beyond reduce_constraints must be exactly one ring-switch transpose"
		);
		// The private segment is protocol-constant: two transposes' hints plus bookkeeping. Was
		// ~98k when each basis combination allocated a wire per multiplication; a combination is
		// one linear constraint now, so what remains is essentially the 2 * 128 * 128 hint wires.
		assert!(
			(33_500..34_500).contains(&full_private),
			"{name}: the private segment must stay the two transposes' ~33.7k hint wires, got {full_private}"
		);
	}
}
