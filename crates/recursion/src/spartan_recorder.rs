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
//! ## Two things whoever wires this up needs to know
//!
//! **An unconstrained value must not reach `hint`.** See the note on [`CircuitBuilder::hint`]
//! below: it is the one caller whose hint nothing constrains, and recording it as a free wire
//! loses the binding the native verifier gets by recomputing the value itself.
//!
//! **Prefer the bit transpose.** `CircuitElem`'s `square_transpose` routes to
//! `gadgets::square_transpose` under any builder, which at degree 128 records 48,769 BMULs here.
//! This crate's own [`SymbolicElem::square_transpose`](crate::symbolic::SymbolicElem) does the same
//! transpose in 768 ANDs — the two were measured to agree — because it can use word operations the
//! field-generic gadget cannot. Both are correct; one is 60x cheaper.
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
/// Built over the same `Shared` state the rest of a recursion recording uses, so the Spartan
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
	pub const fn new(shared: Rc<Shared>) -> Self {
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

	/// Takes an element the caller already built and gives it a handle.
	///
	/// For values that arrive from outside the recorder — a word read off the proof, a challenge —
	/// which the Spartan verifier then computes with like any other.
	pub fn adopt(&mut self, elem: SymbolicElem) -> RecordedWire {
		self.push(elem)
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

	/// Asserts an element is zero.
	///
	/// A non-zero constant panics, where the other builders degrade: `ConstraintBuilder` records an
	/// unsatisfiable constraint, `WitnessGenerator` returns an error, `InstanceGenerator` does
	/// nothing. Reachable only for a circuit function that is statically broken — per-proof values
	/// are never constants here — so it turns "this statement can never be satisfied" into "the
	/// recursive build panics", which is louder and earlier. Noted because it is a divergence from
	/// the sibling builders rather than an oversight.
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
		// A hint is a value the prover supplies, so recording it is allocating the wires the
		// witness must fill. The closure is not run: it computes concrete values, and there are
		// none here.
		//
		// THIS IS ONLY SOUND FOR HINTS THE CIRCUIT CONSTRAINS ELSEWHERE, and every caller today
		// is one: `CircuitElem::invert` (pinned afterwards by `x * inv == 1`) and
		// `gadgets::square_transpose` (pinned by the Frobenius membership and reconstruction
		// checks) — both verified to reject forgeries through the recorded constraints alone.
		//
		// The caller that was NOT of that kind — the channel seam's delegated public value, a
		// one-output `hint_varsize` with no constraints at all, where `public_eval` feeds
		// `private_claim = batched_sum - public_eval - precommit_claim` — retired with the seam:
		// the Spartan verifier evaluates its public wiring inline over channel elements now, so
		// it can no longer arrive through a hint. A new unconstrained hint caller would recreate
		// the hazard; the recording census pins today's absence of `spartan_hint` wires beyond
		// the transposes'.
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
		let stat = CircuitStat::collect(&{
			// `build()` now consumes the builder and demands sole ownership, so the `Shared`
			// holding the original must be released before the clone is built.
			let shared = Rc::try_unwrap(shared)
				.ok()
				.expect("the recorder was dropped");
			let owned = shared.builder().clone();
			drop(shared);
			owned.build()
		});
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
	/// The products are observed, which is the whole difficulty: an earlier version of this test
	/// left them dead, so the frontend pruned them and the assertion passed whether or not any
	/// folding happened. Measured — deleting `SymbolicElem`'s zero/one shortcuts left that version
	/// green. It is the same blind spot as the first test in this file, twice in one file, and the
	/// reason `recorded_values_match_the_concrete_builders` pins the exact BMUL count rather than
	/// trusting a bound.
	///
	/// On the claim this defends: folding is real and worth keeping, but the assertion that it is
	/// *load-bearing* for the Spartan verifier is not yet measured. In the one real gadget
	/// recordable today it removed 256 of 49,152 BMULs — about 0.5%. The larger claim waits on the
	/// wrapper channel being generic.
	#[test]
	fn constant_zero_and_one_factors_fold_away() {
		let shared = Rc::new(Shared::new());
		let mut rec = SpartanRecorder::new(Rc::clone(&shared));

		let [x] = rec.hint([], |[]: [B128; 0]| [B128::ZERO]);
		let zero = rec.constant(B128::ZERO);
		let one = rec.constant(B128::ONE);

		// Both products are asserted, so neither can be pruned as dead. When the factors fold, the
		// products are constants and the assertions settle while building; when they do not, the
		// products are wires and each records a BMUL. That is the difference this measures.
		let times_zero = rec.mul(x, zero);
		rec.assert_zero(times_zero);
		let times_one = rec.mul(x, one);
		let difference = rec.add(times_one, x);
		rec.assert_zero(difference);

		drop(rec);
		let stat = CircuitStat::collect(&{
			// `build()` now consumes the builder and demands sole ownership, so the `Shared`
			// holding the original must be released before the clone is built.
			let shared = Rc::try_unwrap(shared)
				.ok()
				.expect("the recorder was dropped");
			let owned = shared.builder().clone();
			drop(shared);
			owned.build()
		});
		assert_eq!(
			stat.n_bmul_constraints, 0,
			"a constant zero or one factor settles while building, so neither should record a BMUL"
		);
	}
}

/// Review-only differential tests: the recorded circuit must compute the same values the
/// concrete builders compute.
#[cfg(test)]
mod differential_tests {
	use binius_field::{ExtensionField, Random, arithmetic_traits::InvertOrZero};
	use binius_frontend::{Circuit, CircuitStat};
	use binius_spartan_frontend::circuit_builder::{
		ConstraintBuilder, InstanceGenerator, WitnessGenerator,
	};
	use rand::{SeedableRng, rngs::StdRng};

	use super::*;
	use crate::{merkle::element_words, shared::Input};

	/// One fixed operation sequence, generic over the builder, exercising every trait method.
	///
	/// Returns `(trace, hints)`: the wires whose values the two runs must agree on, and the
	/// hint-output wires in call order (which is the order the recorder allocates input wires).
	fn scenario<B: CircuitBuilder<Field = B128>>(
		b: &mut B,
		xs: [B128; 4],
		ks: [B128; 3],
	) -> (Vec<B::Wire>, Vec<B::Wire>) {
		let mut trace = Vec::new();
		let mut hints = Vec::new();

		// Inputs arrive as hints: the concrete builders run the closures, the recorder
		// allocates witness wires the fill below supplies.
		let ws: Vec<B::Wire> = xs
			.iter()
			.map(|&x| {
				let [w] = b.hint([], move |[]: [B128; 0]| [x]);
				hints.push(w);
				w
			})
			.collect();
		let (a, x, y, z) = (ws[0], ws[1], ws[2], ws[3]);

		let kw = b.constant(ks[0]);
		let one = b.constant(B128::ONE);
		let zero = b.constant(B128::ZERO);

		let s1 = b.add(a, x);
		trace.push(s1);
		let s2 = b.sub(s1, y);
		trace.push(s2);
		let s3 = b.add(s2, kw); // wire + constant
		trace.push(s3);
		let s4 = b.add(kw, s3); // constant + wire
		trace.push(s4);
		let cc = b.add(kw, one); // constant + constant: folds in the recorder
		trace.push(cc);

		let m1 = b.mul(a, x);
		trace.push(m1);
		let m2 = b.mul(m1, y); // chained
		trace.push(m2);
		let m3 = b.mul(m2, z); // chained deeper
		trace.push(m3);
		let mk = b.mul(kw, m3); // constant * wire
		trace.push(mk);
		let mo = b.mul(one, m1); // 1 * wire: folds away
		trace.push(mo);
		let mz = b.mul(zero, m2); // 0 * wire: folds to zero
		trace.push(mz);
		let mcc = b.mul(kw, kw); // constant * constant
		trace.push(mcc);

		// A chain of squarings, the Frobenius shape from the square_transpose gadget.
		let mut frob = m1;
		for _ in 0..3 {
			frob = b.mul(frob, frob);
		}
		trace.push(frob);

		// Linear combinations: mixed coefficients, empty, all-constant terms, zero coefficients.
		let lc = b.linear_combination(&[(ks[1], a), (B128::ONE, m1), (B128::ZERO, y), (ks[2], s2)]);
		trace.push(lc);
		let lc_empty = b.linear_combination(&[]);
		trace.push(lc_empty);
		let lc_const = b.linear_combination(&[(ks[1], kw), (B128::ONE, one)]);
		trace.push(lc_const);
		let lc_zero = b.linear_combination(&[(B128::ZERO, a), (B128::ZERO, m2)]);
		trace.push(lc_zero);
		let lc_mixed = b.linear_combination(&[(ks[1], kw), (ks[2], m1)]); // constant and private wires
		trace.push(lc_mixed);

		// A hint whose input the recorder folded to a constant: the closure still defines the
		// value in the concrete builders, and the recorder must allocate the same witness shape.
		let [hc] = b.hint([cc], |[v]: [B128; 1]| [v * v]);
		hints.push(hc);
		trace.push(hc);

		// The invert shape from circuit_elem.rs: a hint with an input, constrained afterwards.
		let [inv] = b.hint([m1], |[v]: [B128; 1]| [v.invert_or_zero()]);
		hints.push(inv);
		trace.push(inv);
		let prod = b.mul(m1, inv);
		trace.push(prod);
		b.assert_eq(prod, one); // the trait's default: add + assert_zero

		// hint_varsize with several outputs.
		let hv = b.hint_varsize(&[a, y], 3, |vals: &[B128]| {
			vec![vals[0] * vals[1], vals[0] + vals[1], vals[0]]
		});
		for &w in &hv {
			hints.push(w);
			trace.push(w);
		}

		// Satisfiable assertions through both arms of the recorder's assert_zero.
		let d = b.sub(s1, s1);
		b.assert_zero(d); // wire-backed, value zero
		b.assert_zero(mz); // constant zero in the recorder
		b.assert_zero(lc_zero); // folded constant zero in the recorder

		(trace, hints)
	}

	struct Recording {
		circuit: Circuit,
		inputs: Vec<Input>,
		claims: Vec<[binius_frontend::Wire; 2]>,
		stat: CircuitStat,
	}

	/// Records the scenario, observes every trace element against an inout claim, and builds.
	fn record(xs: [B128; 4], ks: [B128; 3]) -> Recording {
		let shared = Rc::new(Shared::new());
		let mut rec = SpartanRecorder::new(Rc::clone(&shared));
		let (trace, _hints) = scenario(&mut rec, xs, ks);

		let builder = shared.builder();
		let claims = trace
			.iter()
			.enumerate()
			.map(|(i, wire)| {
				let (lo, hi) = rec.elem(*wire).to_wires(builder);
				let claim = [builder.add_inout(), builder.add_inout()];
				builder.assert_eq_v(format!("diff[{i}]"), [lo, hi], claim);
				claim
			})
			.collect();
		let inputs = shared.inputs();
		// Upstream's `build()` consumes the builder and requires sole ownership. `builder` is a
		// borrow into `shared`, so take an owned handle first, then release `shared` — leaving the
		// clone as the only one.
		let owned = builder.clone();
		// The recorder holds its own `Rc<Shared>`, so releasing `shared` alone is not enough.
		drop(rec);
		drop(shared);
		let circuit = owned.build();
		let stat = CircuitStat::collect(&circuit);
		Recording {
			circuit,
			inputs,
			claims,
			stat,
		}
	}

	/// Fills the recording's witness wires with `hint_vals` (in call order, low half first) and
	/// its claims with `claim_vals`, then populates.
	fn populate(
		recording: &Recording,
		hint_vals: &[B128],
		claim_vals: &[B128],
	) -> Result<(), binius_frontend::PopulateError> {
		assert_eq!(
			recording.inputs.len(),
			hint_vals.len() * 2,
			"every hint element must be exactly two input wires, in call order"
		);
		assert_eq!(recording.claims.len(), claim_vals.len());
		let mut w = recording.circuit.new_witness_filler();
		for (pair, val) in recording.inputs.chunks(2).zip(hint_vals) {
			let words = element_words(u128::from(*val));
			w[pair[0].wire] = binius_core::word::Word(words[0]);
			w[pair[1].wire] = binius_core::word::Word(words[1]);
		}
		for (claim, val) in recording.claims.iter().zip(claim_vals) {
			for (wire, word) in claim.iter().zip(element_words(u128::from(*val))) {
				w[*wire] = binius_core::word::Word(word);
			}
		}
		recording.circuit.populate_wire_witness(&mut w)
	}

	/// The recorded circuit computes the same values the concrete builders compute.
	///
	/// The same scenario runs through `ConstraintBuilder` (for the layout), `WitnessGenerator`
	/// and `InstanceGenerator` (for concrete values), and `SpartanRecorder`. The recorder's
	/// circuit is filled with the same inputs and must reproduce every intermediate value; then
	/// each mutation must make it fail, so the agreement is enforced rather than vacuous.
	#[test]
	fn recorded_values_match_the_concrete_builders() {
		let mut rng = StdRng::seed_from_u64(0xd1ff);
		for round in 0..8 {
			let xs: [B128; 4] = std::array::from_fn(|_| {
				loop {
					let v = B128::random(&mut rng);
					if v != B128::ZERO {
						break v;
					}
				}
			});
			let ks: [B128; 3] = std::array::from_fn(|_| B128::random(&mut rng));

			// Ground truth: the constraint builder's layout, then concrete values.
			let mut cb = ConstraintBuilder::<B128>::new();
			let _ = scenario(&mut cb, xs, ks);
			let (_cs, layout) = cb.build().finalize();

			let mut wg = WitnessGenerator::new(&layout);
			let (trace_w, hints_w) = scenario(&mut wg, xs, ks);
			assert!(wg.error().is_none(), "the scenario must satisfy its own assertions");
			let trace_vals: Vec<B128> = trace_w.iter().map(|w| w.val()).collect();
			let hint_vals: Vec<B128> = hints_w.iter().map(|w| w.val()).collect();

			// Cross-check the ground truth against the instance generator.
			let mut ig = InstanceGenerator::new(&layout);
			let (trace_i, _) = scenario(&mut ig, xs, ks);
			for (w, expect) in trace_i.iter().zip(&trace_vals) {
				assert_eq!(
					w.value()
						.expect("everything here derives from public hints"),
					*expect,
					"witness and instance generators disagree (round {round})"
				);
			}

			let recording = record(xs, ks);
			// m1, m2, m3, mk, three squarings, the two non-0/1 linear_combination terms in lc,
			// the one wire term in lc_mixed (its constant term folds), and prod. The folded cases
			// (1*m1, 0*m2, const*const, 0/1 coefficients) must NOT appear.
			assert_eq!(
				recording.stat.n_bmul_constraints, 11,
				"exactly the eleven live multiplications must reach BMULs"
			);

			populate(&recording, &hint_vals, &trace_vals)
				.expect("the recorded circuit must reproduce the concrete builders' values");

			// Mutations: a wrong value anywhere must be rejected, including at a trace element
			// the recorder folded to a constant, or the observation is vacuous.
			for corrupt in [7usize, 15] {
				let mut bad = trace_vals.clone();
				bad[corrupt] += B128::ONE;
				populate(&recording, &hint_vals, &bad)
					.expect_err("a corrupted claimed value must fail population");
			}
			// A corrupted hint input: the inverse, which the scenario constrains via mul.
			let mut bad_hints = hint_vals.clone();
			bad_hints[5] += B128::ONE;
			populate(&recording, &bad_hints, &trace_vals)
				.expect_err("a corrupted inverse hint must fail the product constraint");
		}
	}

	/// The real `square_transpose` gadget, recorded at degree 128, must reproduce the field's
	/// own transpose — and must reject a forged coefficient matrix, which is the property the
	/// gadget's post-hint constraints exist to give.
	#[test]
	fn square_transpose_gadget_records_and_matches_the_field() {
		use binius_field::BinaryField1b as B1;

		const DEGREE: usize = 128;
		let mut rng = StdRng::seed_from_u64(7);
		let values: Vec<B128> = (0..DEGREE).map(|_| B128::random(&mut rng)).collect();
		let mut expected = values.clone();
		<B128 as ExtensionField<B1>>::square_transpose(&mut expected);

		let shared = Rc::new(Shared::new());
		let mut rec = SpartanRecorder::new(Rc::clone(&shared));
		let input_wires: Vec<RecordedWire> = (0..DEGREE)
			.map(|_| {
				let [w] = rec.hint([], |[]: [B128; 0]| [B128::ZERO]);
				w
			})
			.collect();
		let outputs = binius_spartan_verifier::wrapper::gadgets::square_transpose::<_, B1>(
			&mut rec,
			&input_wires,
		);

		let builder = shared.builder();
		let claims: Vec<[binius_frontend::Wire; 2]> = outputs
			.iter()
			.enumerate()
			.map(|(i, out)| {
				let (lo, hi) = rec.elem(*out).to_wires(builder);
				let claim = [builder.add_inout(), builder.add_inout()];
				builder.assert_eq_v(format!("st[{i}]"), [lo, hi], claim);
				claim
			})
			.collect();
		let inputs = shared.inputs();
		// Upstream's `build()` consumes the builder and requires sole ownership. `builder` is a
		// borrow into `shared`, so take an owned handle first, then release `shared` — leaving the
		// clone as the only one.
		let owned = builder.clone();
		// The recorder holds its own `Rc<Shared>`, so releasing `shared` alone is not enough.
		drop(rec);
		drop(shared);
		let circuit = owned.build();
		let stat = CircuitStat::collect(&circuit);
		println!(
			"square_transpose via recorder: {} gates, {} AND, {} BMUL (SymbolicElem path: 192*4 AND, 0 BMUL)",
			stat.n_gates, stat.n_and_constraints, stat.n_bmul_constraints
		);

		// Hint values in call order: the 128 inputs, then coeffs[i][j] = get_base(values[i], j).
		let mut hint_vals: Vec<B128> = values.clone();
		for value in &values {
			for j in 0..DEGREE {
				hint_vals.push(B128::from(<B128 as ExtensionField<B1>>::get_base(value, j)));
			}
		}
		assert_eq!(inputs.len(), hint_vals.len() * 2);

		let populate = |hint_vals: &[B128], claim_vals: &[B128]| {
			let mut w = circuit.new_witness_filler();
			for (pair, val) in inputs.chunks(2).zip(hint_vals) {
				let words = element_words(u128::from(*val));
				w[pair[0].wire] = binius_core::word::Word(words[0]);
				w[pair[1].wire] = binius_core::word::Word(words[1]);
			}
			for (claim, val) in claims.iter().zip(claim_vals) {
				for (wire, word) in claim.iter().zip(element_words(u128::from(*val))) {
					w[*wire] = binius_core::word::Word(word);
				}
			}
			circuit.populate_wire_witness(&mut w)
		};

		populate(&hint_vals, &expected)
			.expect("the recorded gadget must reproduce the field's transpose");

		// Forgery: flip one coefficient bit and adjust the claimed outputs to be consistent with
		// the forged matrix, so only the recorded reconstruction constraint can catch it. This is
		// the "hint constrained elsewhere" contract surviving the recording.
		let (i, j) = (3usize, 5usize);
		let mut forged_hints = hint_vals.clone();
		forged_hints[DEGREE + i * DEGREE + j] += B128::ONE;
		let mut forged_claims = expected.clone();
		forged_claims[j] += B128::from(1u128 << i);
		populate(&forged_hints, &forged_claims)
			.expect_err("a forged coefficient must fail the recorded reconstruction check");

		// Forgery: a coefficient outside the bit subfield, caught by the recorded Frobenius check.
		let mut nonsub_hints = hint_vals.clone();
		nonsub_hints[DEGREE + i * DEGREE + j] = B128::from(1u128 << 7);
		populate(&nonsub_hints, &expected)
			.expect_err("a non-subfield coefficient must fail the recorded Frobenius check");
	}

	/// Dropping a recorder mid-way leaves the shared builder usable, but its hint input wires
	/// stay in `Shared::inputs()`: a replay that does not know about the aborted recording
	/// would misalign. This pins the current behavior so the hazard is at least visible.
	#[test]
	fn dropped_recorder_leaves_builder_usable_and_orphan_inputs() {
		let shared = Rc::new(Shared::new());
		let mut rec = SpartanRecorder::new(Rc::clone(&shared));
		let [a] = rec.hint([], |[]: [B128; 0]| [B128::ZERO]);
		let b = rec.constant(B128::ONE);
		let _ = rec.mul(a, b);
		drop(rec);

		assert_eq!(shared.inputs().len(), 2, "the aborted recording's input wires remain");
		println!("size_of::<SymbolicElem>() = {}", std::mem::size_of::<SymbolicElem>());
		let builder = shared.builder();
		let w = builder.add_witness();
		builder.assert_zero("post_drop", builder.band(w, builder.add_constant_64(0)));
		let owned = builder.clone();
		// `rec` was already dropped above — that is what this test is about.
		drop(shared);
		let circuit = owned.build();
		let mut filler = circuit.new_witness_filler();
		filler[w] = binius_core::word::Word(3);
		circuit
			.populate_wire_witness(&mut filler)
			.expect("the shared builder must stay usable after a recorder is dropped");
	}
}
