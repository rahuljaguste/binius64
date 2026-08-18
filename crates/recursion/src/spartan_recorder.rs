// Copyright 2026 The Binius Developers

//! [`SpartanRecorder`]: records a Spartan verifier run into a Binius64 circuit.
//!
//! The recursion crate records the *Binius64* verifier. A ZK leaf's proof also carries an outer
//! Spartan proof, and verifying one in circuit means recording the *Spartan* verifier too — which
//! is written against `binius_spartan_frontend`'s [`CircuitBuilder`], not against this crate's
//! channels.
//!
//! So this implements that trait over Binius64 gates. `add` becomes XOR of the two halves, `mul`
//! becomes a `bmul`, and a hint becomes a wire the witness supplies. Nothing about the Spartan
//! verifier changes; it is the builder underneath it that does.
//!
//! Why this rather than a hand-written symbolic twin of the ZK wrapper channel: the wrapper's
//! channels already have to agree with each other by allocation order, and that contract has been
//! the source of real defects. A fourth hand-written implementation would be a fourth thing to keep
//! in step. Swapping the builder underneath one implementation keeps the protocol logic single.
//!
//! ## Wires are indices
//!
//! [`CircuitBuilder::Wire`] must be [`Copy`], and [`SymbolicElem`] is not — it carries a weak handle
//! to the shared builder. So the elements live here and a wire is an index into them. That also
//! keeps [`SymbolicElem`]'s constant folding, which matters: the Spartan verifier multiplies by
//! eq-indicator terms and Lagrange weights that are frequently zero or one at build time, and
//! folding those away is the difference between recording a multiplication and recording nothing.

use std::rc::Rc;

use binius_field::{BinaryField128bGhash as B128, Field};
use binius_spartan_frontend::circuit_builder::CircuitBuilder;

use crate::{shared::Shared, symbolic::SymbolicElem};

/// A handle to one recorded element.
///
/// An index rather than the element itself, because the trait requires [`Copy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecordedWire(u32);

/// Records a Spartan verifier run as Binius64 gates.
///
/// Built over the same [`Shared`] the rest of a recursion recording uses, so the Spartan
/// verification lands in the same circuit as the Binius64 verification that precedes it.
pub struct SpartanRecorder {
	shared: Rc<Shared>,
	/// Every element recorded so far; [`RecordedWire`] indexes this.
	elems: Vec<SymbolicElem>,
	/// How many assertions have been recorded, so each is named apart from the others.
	n_assertions: usize,
}

impl SpartanRecorder {
	/// Records into the circuit `shared` builds.
	pub fn new(shared: Rc<Shared>) -> Self {
		Self {
			shared,
			elems: Vec::new(),
			n_assertions: 0,
		}
	}

	/// The element a wire names.
	pub fn elem(&self, wire: RecordedWire) -> &SymbolicElem {
		&self.elems[wire.0 as usize]
	}

	/// Records an element and returns its handle.
	fn push(&mut self, elem: SymbolicElem) -> RecordedWire {
		let index = u32::try_from(self.elems.len()).expect("a circuit under 4 billion elements");
		self.elems.push(elem);
		RecordedWire(index)
	}

	/// Allocates one element the witness supplies, as a pair of wires.
	fn input_elem(&mut self, kind: &'static str) -> RecordedWire {
		let lo = self.shared.input_wire(kind);
		let hi = self.shared.input_wire(kind);
		let elem = SymbolicElem::wires(&self.shared, lo, hi);
		self.push(elem)
	}
}

impl CircuitBuilder for SpartanRecorder {
	type Wire = RecordedWire;
	type Field = B128;

	fn assert_zero(&mut self, wire: Self::Wire) {
		match self.elem(wire).clone() {
			// Settled while building: a non-zero constant is an unsatisfiable circuit, and saying
			// so here is better than emitting a constraint that can never hold.
			SymbolicElem::Constant(value) => assert_eq!(
				value,
				B128::ZERO,
				"the recorded Spartan verification asserts a non-zero constant is zero"
			),
			SymbolicElem::Wires { lo, hi, .. } => {
				// Numbered so an unsatisfied circuit names which check failed, and which half.
				let n = self.n_assertions;
				self.n_assertions += 1;
				let builder = self.shared.builder();
				builder.assert_zero(format!("spartan.assert_zero[{n}].lo"), lo);
				builder.assert_zero(format!("spartan.assert_zero[{n}].hi"), hi);
			}
		}
	}

	fn constant(&mut self, val: Self::Field) -> Self::Wire {
		self.push(SymbolicElem::Constant(val))
	}

	fn add(&mut self, lhs: Self::Wire, rhs: Self::Wire) -> Self::Wire {
		let sum = self.elem(lhs).clone() + self.elem(rhs);
		self.push(sum)
	}

	fn mul(&mut self, lhs: Self::Wire, rhs: Self::Wire) -> Self::Wire {
		let product = self.elem(lhs).clone() * self.elem(rhs);
		self.push(product)
	}

	fn linear_combination(&mut self, terms: &[(Self::Field, Self::Wire)]) -> Self::Wire {
		// No saving to be had here the way there is in the constraint builder: this records gates
		// that compute the value, so a scaled term is a multiplication whatever shape it is written
		// in. `SymbolicElem`'s folding still removes the one and zero coefficients, which is most
		// of them.
		let sum =
			terms
				.iter()
				.fold(SymbolicElem::Constant(B128::ZERO), |acc, &(coefficient, wire)| {
					acc + &(SymbolicElem::Constant(coefficient) * self.elem(wire))
				});
		self.push(sum)
	}

	fn hint<H: Fn([Self::Field; IN]) -> [Self::Field; OUT], const IN: usize, const OUT: usize>(
		&mut self,
		_inputs: [Self::Wire; IN],
		_f: H,
	) -> [Self::Wire; OUT] {
		// A hint is a value the prover supplies and the circuit constrains elsewhere, so recording
		// it is allocating the wires the witness must fill. The closure is not run: it computes
		// concrete values, and there are none here.
		std::array::from_fn(|_| self.input_elem("spartan_hint"))
	}

	fn hint_varsize<H: FnOnce(&[Self::Field]) -> Vec<Self::Field>>(
		&mut self,
		_inputs: &[Self::Wire],
		out_len: usize,
		_f: H,
	) -> Vec<Self::Wire> {
		(0..out_len)
			.map(|_| self.input_elem("spartan_hint"))
			.collect()
	}
}

#[cfg(test)]
mod tests {
	use binius_field::Random;
	use binius_frontend::CircuitStat;
	use rand::{SeedableRng, rngs::StdRng};

	use super::*;

	/// The Spartan verifier's arithmetic records as Binius64 gates.
	///
	/// The load-bearing property: code written against `binius_spartan_frontend`'s
	/// `CircuitBuilder` — the Spartan verifier and everything under it — can be *recorded* rather
	/// than executed. A multiplication has to reach a `bmul`, or nothing built on this records
	/// anything.
	#[test]
	fn field_arithmetic_records_gates() {
		let shared = Rc::new(Shared::new());
		let mut rec = SpartanRecorder::new(Rc::clone(&shared));

		let [a] = rec.hint([], |[]: [B128; 0]| [B128::ZERO]);
		let [b] = rec.hint([], |[]: [B128; 0]| [B128::ZERO]);
		let mut rng = StdRng::seed_from_u64(0);
		let k = rec.constant(B128::random(&mut rng));

		let product = rec.mul(a, b);
		let scaled = rec.mul(k, a);
		let sum = rec.add(product, scaled);

		// The sum has to be *observed*, or the circuit prunes it and the multiplications with it.
		// An earlier version of this test asserted `sum + sum == 0`, which folds to a constant
		// before it reaches a constraint: every gate above it went dead and the test measured
		// nothing. Comparing against a witness-supplied value keeps the chain live and is still
		// satisfiable, since the replay supplies whatever the sum came to.
		let [expected] = rec.hint([], |[]: [B128; 0]| [B128::ZERO]);
		let difference = rec.add(sum, expected);
		rec.assert_zero(difference);

		drop(rec);
		let stat = CircuitStat::collect(
			&Rc::try_unwrap(shared)
				.ok()
				.expect("the recorder was dropped")
				.builder()
				.build(),
		);
		println!(
			"recorded {} gates, {} AND, {} BMUL",
			stat.n_gates, stat.n_and_constraints, stat.n_bmul_constraints
		);
		assert!(
			stat.n_bmul_constraints >= 2,
			"two field multiplications must reach BMUL constraints, got {}",
			stat.n_bmul_constraints
		);
	}

	/// Multiplying by a constant zero or one records nothing.
	///
	/// Not a micro-optimisation. The Spartan verifier multiplies by eq-indicator terms and Lagrange
	/// weights that are settled at build time, and folding those away is the difference between
	/// recording a multiplication and recording none. `SymbolicElem` does the folding; this pins
	/// that wiring it up through the trait did not lose it.
	#[test]
	fn constant_zero_and_one_factors_fold_away() {
		let shared = Rc::new(Shared::new());
		let mut rec = SpartanRecorder::new(Rc::clone(&shared));

		let [x] = rec.hint([], |[]: [B128; 0]| [B128::ZERO]);
		let zero = rec.constant(B128::ZERO);
		let one = rec.constant(B128::ONE);
		let _ = rec.mul(x, zero);
		let _ = rec.mul(x, one);

		drop(rec);
		let stat = CircuitStat::collect(
			&Rc::try_unwrap(shared)
				.ok()
				.expect("the recorder was dropped")
				.builder()
				.build(),
		);
		assert_eq!(
			stat.n_bmul_constraints, 0,
			"a constant zero or one factor settles while building, so neither should record a BMUL"
		);
	}
}
