// Copyright 2026 The Binius Developers

//! [`SymbolicInstanceGenerator`]: assembles the ZK wrapper's outer public vector, in circuit.
//!
//! Verifying a ZK leaf means verifying its outer Spartan proof, and that proof is *about* a public
//! vector the verifier builds for itself as the inner verification runs. Natively that is
//! `InstanceGenerator`'s job: it lays out `[constants | inout | derived]`, writing each value into
//! its slot as the arithmetic produces it. This is that, recording gates instead of computing
//! values.
//!
//! ## The discipline it has to keep
//!
//! Slots are found by wire id, so this must allocate derived wires in the *same order and on the
//! same condition* as the constraint builder that produced the layout. Three rules follow, and all
//! three are load-bearing rather than stylistic:
//!
//! - a value is public-derivable iff every input to it was — tracked structurally by the `Option`
//!   in the wire type, never by inspecting a value, which is what lets a symbolic run make the same
//!   decisions a concrete one does;
//! - an operation over a private input allocates nothing, because the constraint builder emitted a
//!   private wire and a constraint there rather than a derived slot;
//! - `assert_zero` and `constant` allocate nothing at all.
//!
//! Get any of them wrong and the ids shift, `layout.get` resolves to neighbouring slots, and the
//! public vector is quietly wrong rather than loudly missing — the same silent-misalignment failure
//! that has bitten this codebase before.
//!
//! ## Hints
//!
//! `InstanceGenerator` runs a hint's closure when its inputs are public, because it has concrete
//! values. This cannot: there are none. So a hint becomes a wire the witness supplies, which is
//! sound exactly when the circuit constrains it elsewhere — true of `CircuitElem::invert` (pinned
//! by `x * inv == 1`) and of `square_transpose`'s coefficient matrix (pinned by the Frobenius
//! membership and reconstruction checks).
//!
//! It is NOT true of a channel's `compute_public_value`, which has no constraints at all and is
//! enforced natively only because the verifier recomputes it. That one must never reach a hint —
//! see [`crate::spartan_recorder`] — and the channel above this is where that is arranged.

use std::{rc::Rc, sync::Arc};

use binius_field::{BinaryField128bGhash as B128, ExtensionField, Field, FieldOps};
use binius_spartan_frontend::{
	circuit_builder::{CircuitBuilder, WireAllocator},
	constraint_system::{ConstraintWire, WireKind, WitnessLayout, WitnessSegment},
};
use binius_spartan_verifier::wrapper::circuit_elem::SquareTranspose;

use crate::{
	shared::Shared,
	spartan_recorder::{RecordedWire, SpartanRecorder},
	symbolic::SymbolicElem,
};

/// A value in the outer public segment, or nothing if it is private to the prover.
///
/// The `Option` is the public-derivability flag, mirroring `PublicWire`. It is set structurally, by
/// where the value came from, never by looking at it.
pub type PublicElem = Option<RecordedWire>;

/// Records the arithmetic that produces the outer public vector.
pub struct SymbolicInstanceGenerator {
	recorder: SpartanRecorder,
	derived_alloc: WireAllocator,
	/// The public vector under construction. Slots nobody writes stay zero, as they do natively.
	public: Vec<SymbolicElem>,
	layout: Arc<WitnessLayout<B128>>,
}

impl SymbolicInstanceGenerator {
	/// Starts a public vector for `layout`, recording into the circuit `shared` builds.
	pub fn new(shared: Rc<Shared>, layout: Arc<WitnessLayout<B128>>) -> Self {
		let mut public = vec![SymbolicElem::Constant(B128::ZERO); layout.public_size()];
		for (slot, &constant) in public.iter_mut().zip(layout.constants()) {
			*slot = SymbolicElem::Constant(constant);
		}
		Self {
			recorder: SpartanRecorder::new(shared),
			derived_alloc: WireAllocator::new(WireKind::Derived),
			public,
			layout,
		}
	}

	/// Writes a received value into its inout slot.
	pub fn write_inout(&mut self, wire: ConstraintWire, elem: SymbolicElem) -> PublicElem {
		assert_eq!(wire.kind(), WireKind::InOut);
		let handle = self.recorder.adopt(elem);
		self.write_public(wire, handle)
	}

	/// Records a precommit wire as private: the verifier does not know its value.
	pub fn placeholder_precommit(&mut self, wire: ConstraintWire) -> PublicElem {
		assert_eq!(wire.kind(), WireKind::Precommit);
		None
	}

	/// Writes a value to its public slot if it has one, and hands back the handle either way.
	///
	/// A wire with no slot is a pruned intermediate: the layout dropped it because no surviving
	/// constraint reads it, so it is computed inline and written nowhere.
	fn write_public(&mut self, wire: ConstraintWire, handle: RecordedWire) -> PublicElem {
		if let Some(index) = self.layout.get(&wire) {
			debug_assert_eq!(index.segment, WitnessSegment::Public);
			self.public[index.index as usize] = self.recorder.elem(handle).clone();
		}
		Some(handle)
	}

	/// Allocates the next derived slot for a value the recorder has already produced.
	fn derive(&mut self, handle: RecordedWire) -> PublicElem {
		let wire = self.derived_alloc.alloc();
		self.write_public(wire, handle)
	}

	/// One derived slot for a value the caller computed in gates: the channel's
	/// `compute_public_value`.
	///
	/// Allocation-wise this is a one-output `hint_varsize` over public inputs — exactly one
	/// derived slot, so the wire ids stay aligned with the sibling builders. Value-wise it is the
	/// opposite of a hint: the slot holds an element the caller derived from public inputs with
	/// recorded gates, never a free wire the witness supplies. A delegated public value is
	/// constrained by nothing else — it *is* the claim — so a free wire here would let the prover
	/// choose it; see the module docs.
	///
	/// The private branch (`hint_varsize` over a private input) is the caller's to mirror: pass
	/// nothing and allocate nothing, as [`CircuitBuilder::hint_varsize`] does.
	pub fn derive_computed(&mut self, value: SymbolicElem) -> PublicElem {
		let handle = self.recorder.adopt(value);
		self.derive(handle)
	}

	/// The element a public wire names, for a caller that needs the value rather than the slot.
	pub fn elem(&self, wire: RecordedWire) -> &SymbolicElem {
		self.recorder.elem(wire)
	}

	/// The public vector so far: `[constants | inout | derived]`, one element per slot.
	///
	/// Final once every inout and alive-derived wire has been written, which is when the inner
	/// verification has run to the end.
	pub fn public(&self) -> &[SymbolicElem] {
		&self.public
	}

	/// How many derived wires have been allocated so far.
	///
	/// The counterpart of `InstanceGenerator::n_derived`, so the two can be compared operation by
	/// operation rather than only at the end.
	pub const fn n_derived(&self) -> u32 {
		self.derived_alloc.n_wires()
	}

	/// The recorder underneath, for a caller that needs to emit gates outside the public segment.
	pub fn recorder_mut(&mut self) -> &mut SpartanRecorder {
		&mut self.recorder
	}
}

impl CircuitBuilder for SymbolicInstanceGenerator {
	type Wire = PublicElem;
	type Field = B128;

	/// A no-op, and it must not allocate.
	///
	/// Assertions are enforced as ordinary constraints of the outer system, which the outer proof
	/// covers; allocating here would shift every later derived id.
	fn assert_zero(&mut self, _wire: Self::Wire) {}

	fn assert_eq(&mut self, _lhs: Self::Wire, _rhs: Self::Wire) {}

	fn constant(&mut self, val: Self::Field) -> Self::Wire {
		// No allocation: a constant occupies no derived slot.
		Some(self.recorder.constant(val))
	}

	fn add(&mut self, lhs: Self::Wire, rhs: Self::Wire) -> Self::Wire {
		let (lhs, rhs) = (lhs?, rhs?);
		let sum = self.recorder.add(lhs, rhs);
		self.derive(sum)
	}

	fn mul(&mut self, lhs: Self::Wire, rhs: Self::Wire) -> Self::Wire {
		let (lhs, rhs) = (lhs?, rhs?);
		let product = self.recorder.mul(lhs, rhs);
		self.derive(product)
	}

	fn linear_combination(&mut self, terms: &[(Self::Field, Self::Wire)]) -> Self::Wire {
		// One private input makes the whole combination private, matching the constraint builder,
		// which emitted a private wire and a constraint rather than a derived slot.
		let resolved = terms
			.iter()
			.map(|&(coefficient, wire)| wire.map(|wire| (coefficient, wire)))
			.collect::<Option<Vec<_>>>()?;
		let combined = self.recorder.linear_combination(&resolved);
		self.derive(combined)
	}

	fn hint<H: Fn([Self::Field; IN]) -> [Self::Field; OUT], const IN: usize, const OUT: usize>(
		&mut self,
		inputs: [Self::Wire; IN],
		f: H,
	) -> [Self::Wire; OUT] {
		// Allocation must match the concrete generator, which allocates only when every input is
		// public. The values differ — it computes the hint, this takes it from the witness — but
		// the wire ids must not.
		if inputs.iter().any(Option::is_none) {
			return [None; OUT];
		}
		let handles = self.recorder.hint([], f_ignored(&f));
		handles.map(|handle| self.derive(handle))
	}

	fn hint_varsize<H: FnOnce(&[Self::Field]) -> Vec<Self::Field>>(
		&mut self,
		inputs: &[Self::Wire],
		out_len: usize,
		_f: H,
	) -> Vec<Self::Wire> {
		if inputs.iter().any(Option::is_none) {
			return vec![None; out_len];
		}
		(0..out_len)
			.map(|_| {
				let handle = self.recorder.hint_varsize(&[], 1, |_: &[B128]| Vec::new())[0];
				self.derive(handle)
			})
			.collect()
	}
}

/// The recorder never runs a hint's closure, so this stands in for one of the right shape.
const fn f_ignored<const IN: usize, const OUT: usize, H>(
	_f: &H,
) -> impl Fn([B128; 0]) -> [B128; OUT]
where
	H: Fn([B128; IN]) -> [B128; OUT],
{
	|_| [B128::ZERO; OUT]
}

/// The square transpose, recorded as word operations instead of the field-generic gadget.
///
/// The gadget hints a `d x d` coefficient matrix and constrains it. Symbolically each of those
/// hints would become a wire the witness supplies — 32,768 of them per transpose that the native
/// replay fills nowhere — and the Frobenius and reconstruction arithmetic records 48,769
/// multiplications. This walks the gadget's *allocation* exactly while producing every slot's
/// value with word operations: 768 AND constraints for the transpose itself plus one AND per
/// extracted bit, and no free wires at all.
///
/// ## The walk it must reproduce
///
/// The outer layout was compiled from [`gadgets::square_transpose`] running on the constraint
/// builder, and the concrete generators run the same gadget, so this must allocate derived slots
/// in its exact order: the `d x d` coefficient hints row-major, then one Frobenius squaring per
/// coefficient, then one reconstruction combination per row, then one output combination per
/// column. The *values* those slots must hold are all cheap in word form:
///
/// - a coefficient is one extracted bit of its input element (a shift and a mask);
/// - its Frobenius square is itself, because a bit squared is the bit — honest by construction,
///   which is all the public vector's values ever are;
/// - a row's reconstruction is the input element it decomposed;
/// - the outputs are [`SymbolicElem::square_transpose`]'s word-level transpose.
///
/// Transposes over private (received) elements never reach any of this: every gadget step is a
/// no-op over value-less wires on every backend, so nothing is allocated and nothing recorded.
/// A mixed public/private transpose has no caller on the wrapped path and panics rather than
/// silently walking a different allocation than the gadget would.
///
/// [`gadgets::square_transpose`]: binius_spartan_verifier::wrapper::gadgets::square_transpose
impl SquareTranspose for SymbolicInstanceGenerator {
	fn square_transpose<FSub: Field>(&mut self, wires: &[Self::Wire]) -> Vec<Self::Wire>
	where
		B128: ExtensionField<FSub>,
	{
		let degree = <B128 as ExtensionField<FSub>>::DEGREE;
		assert_eq!(wires.len(), degree);
		// The gadget returns the inputs untouched at degree one; so must this.
		if degree == 1 {
			return wires.to_vec();
		}
		// Private inputs: every hint, multiplication and combination in the gadget is a no-op
		// over value-less wires, on this backend and the concrete ones alike.
		if wires.iter().all(Option::is_none) {
			return vec![None; degree];
		}
		let handles: Vec<RecordedWire> = wires
			.iter()
			.copied()
			.collect::<Option<Vec<_>>>()
			.unwrap_or_else(|| {
				panic!(
					"a mixed public/private square transpose has no caller on the wrapped path; \
					 reproduce the gadget's mixed allocation walk before wiring one through"
				)
			});

		// The bit reading below and the value shortcuts (a bit squares to itself) hold for the
		// bit subfield under the monomial basis only — the same limitation SymbolicElem's own
		// transpose states, checked rather than assumed.
		assert_eq!(
			degree,
			B128::ORDER_EXPONENT,
			"the recorded square transpose is implemented for the trivial and the bit subfield \
			 only"
		);
		assert!(
			(0..degree).all(|i| {
				<B128 as ExtensionField<FSub>>::basis(i) == <B128 as From<u128>>::from(1u128 << i)
			}),
			"the bit reading assumes basis(i) = X^i"
		);
		assert_eq!(
			B128::ORDER_EXPONENT / degree,
			1,
			"one Frobenius squaring per coefficient, so each squaring slot's value is the \
			 coefficient itself"
		);

		let inputs: Vec<SymbolicElem> = handles
			.iter()
			.map(|&handle| self.recorder.elem(handle).clone())
			.collect();

		// The outputs, by the word-level transpose. Computed up front — gate order carries no
		// contract, only slot order does.
		let mut transposed = inputs.clone();
		<SymbolicElem as FieldOps>::square_transpose::<FSub>(&mut transposed);

		// 1. The coefficient matrix, row-major: one derived slot per (i, j), holding bit j of input
		//    i.
		let mut coeff_elems = Vec::with_capacity(degree * degree);
		for input in &inputs {
			let bits = extract_bits::<FSub>(input, degree);
			for bit in bits {
				let handle = self.recorder.adopt(bit.clone());
				self.derive(handle);
				coeff_elems.push(bit);
			}
		}

		// 2. One Frobenius squaring per coefficient, in the same order: the slot holds c^2 = c.
		for coeff in &coeff_elems {
			let handle = self.recorder.adopt(coeff.clone());
			self.derive(handle);
		}

		// 3. One reconstruction combination per row: the slot holds the input element back.
		for input in &inputs {
			let handle = self.recorder.adopt(input.clone());
			self.derive(handle);
		}

		// 4. One output combination per column: the slot holds the transposed element.
		transposed
			.into_iter()
			.map(|elem| {
				let handle = self.recorder.adopt(elem);
				self.derive(handle)
			})
			.collect()
	}
}

/// The `degree` subfield coefficients of one element, as elements: bit `j` of the wire pair,
/// moved to position zero.
///
/// A constant folds to the same values [`gadgets::square_transpose`]'s hint closures compute, so
/// a constant row costs no gates at all.
///
/// [`gadgets::square_transpose`]: binius_spartan_verifier::wrapper::gadgets::square_transpose
fn extract_bits<FSub: Field>(elem: &SymbolicElem, degree: usize) -> Vec<SymbolicElem>
where
	B128: ExtensionField<FSub>,
{
	match elem {
		SymbolicElem::Constant(value) => (0..degree)
			.map(|j| {
				SymbolicElem::Constant(B128::from(<B128 as ExtensionField<FSub>>::get_base(
					value, j,
				)))
			})
			.collect(),
		SymbolicElem::Wires { .. } => {
			let shared = elem
				.shared()
				.expect("a wire-backed element always names its builder");
			let builder = shared.builder();
			let (lo, hi) = elem.to_wires(builder);
			let one = builder.add_constant_64(1);
			let zero = builder.add_constant_64(0);
			(0..degree)
				.map(|j| {
					let word_bits = binius_core::word::Word::BITS;
					let word = if j < word_bits { lo } else { hi };
					let shift = (j % word_bits) as u32;
					let shifted = if shift == 0 {
						word
					} else {
						builder.shr(word, shift)
					};
					let bit = builder.band(shifted, one);
					SymbolicElem::wires(&shared, bit, zero)
				})
				.collect()
		}
	}
}

#[cfg(test)]
mod tests {
	use binius_field::Random;
	use binius_spartan_frontend::{
		circuit_builder::{ConstraintBuilder, InstanceGenerator},
		compiler::compile,
	};
	use rand::{SeedableRng, rngs::StdRng};

	use super::*;

	/// One operation sequence, run against whichever builder is handed in.
	///
	/// Mixes the cases the allocation discipline turns on: values reached from public inputs,
	/// values reached from a private one, constants, an assertion, and a hint over each. Returns
	/// the public segment's shape as this builder saw it.
	fn scenario<B: CircuitBuilder<Field = B128>>(
		b: &mut B,
		public_in: B::Wire,
		private_in: B::Wire,
		k: B128,
		mut after_each: impl FnMut(&B),
	) -> Vec<B::Wire> {
		macro_rules! step {
			($e:expr) => {{
				let out = $e;
				after_each(b);
				out
			}};
		}

		let konst = step!(b.constant(k));
		let sum = step!(b.add(public_in, konst));
		let product = step!(b.mul(sum, public_in));
		// Reached from a private input: allocates nothing on the concrete generator, so it must
		// allocate nothing here either.
		let tainted = step!(b.mul(product, private_in));
		let tainted_sum = step!(b.add(tainted, konst));
		let combo = step!(b.linear_combination(&[(k, sum), (B128::ONE, product)]));
		let tainted_combo = step!(b.linear_combination(&[(k, sum), (B128::ONE, tainted)]));
		let [hinted] = step!(b.hint([sum], |[v]| [v + B128::ONE]));
		let [tainted_hint] = step!(b.hint([tainted], |[v]| [v + B128::ONE]));
		let zero = step!(b.constant(B128::ZERO));
		step!(b.assert_zero(zero));
		vec![
			sum,
			product,
			tainted,
			tainted_sum,
			combo,
			tainted_combo,
			hinted,
			tainted_hint,
		]
	}

	/// The symbolic generator must place values in exactly the slots the concrete one does.
	///
	/// This is the property the whole design rests on. Slots are found by wire id, so allocating a
	/// derived wire where the concrete generator would not — or not allocating where it would —
	/// shifts every later id and silently fills the public vector with neighbours' values. A wrong
	/// public vector makes the outer proof prove something other than the statement, and nothing
	/// downstream would say so.
	///
	/// Checked as which slots are written and which are left alone, per operation, rather than by
	/// counting allocations: the same count in a different order is exactly the failure that
	/// counting cannot see.
	#[test]
	fn derived_slots_match_the_concrete_generator() {
		let mut rng = StdRng::seed_from_u64(0x5107);
		for _ in 0..4 {
			let k = B128::random(&mut rng);

			// A layout to place values into. The constraint builder decides which derived wires
			// survive, which is what both generators then have to agree with.
			let mut cb = ConstraintBuilder::<B128>::new();
			let public_in = cb.alloc_inout();
			let private_in = cb.alloc_precommit();
			let (public_in, private_in) = (
				<ConstraintBuilder<B128> as CircuitBuilder>::Wire::from(public_in),
				<ConstraintBuilder<B128> as CircuitBuilder>::Wire::from(private_in),
			);
			let _ = scenario(&mut cb, public_in, private_in, k, |_| {});
			let (_cs, layout) = compile(cb);
			let layout = Arc::new(layout);

			// Concrete: which of the returned wires are public, and what the vector looks like.
			let mut ig = InstanceGenerator::new(Arc::clone(&layout));
			let ig_public_in = ig.write_inout(ConstraintWire::inout(0), B128::random(&mut rng));
			let ig_private_in = ig.placeholder_precommit(ConstraintWire::precommit(0));
			let mut concrete_steps = Vec::new();
			let concrete = scenario(&mut ig, ig_public_in, ig_private_in, k, |g| {
				concrete_steps.push(g.n_derived())
			});

			// Symbolic: the same sequence, recording gates.
			let shared = Rc::new(Shared::new());
			let mut sg = SymbolicInstanceGenerator::new(Rc::clone(&shared), Arc::clone(&layout));
			let lo = shared.input_wire("test_public_in");
			let hi = shared.input_wire("test_public_in");
			let sg_public_in =
				sg.write_inout(ConstraintWire::inout(0), SymbolicElem::wires(&shared, lo, hi));
			let sg_private_in = sg.placeholder_precommit(ConstraintWire::precommit(0));
			let mut symbolic_steps = Vec::new();
			let symbolic = scenario(&mut sg, sg_public_in, sg_private_in, k, |g| {
				symbolic_steps.push(g.n_derived())
			});

			// The allocation trace, operation by operation. This is what catches a slot landing in
			// the wrong place: totals alone cannot see a reordering, and comparing resulting values
			// cannot see a shift into a slot that happens to hold the same thing. An earlier
			// version of this test compared only public-derivability and zero slots, and a mutation
			// that made `constant` allocate a derived wire sailed through it.
			assert_eq!(
				symbolic_steps, concrete_steps,
				"the two generators allocated derived wires differently, so every later wire id is \
				 shifted and the public vector silently holds its neighbours' values"
			);

			// Public-derivability must agree operation by operation.
			assert_eq!(concrete.len(), symbolic.len());
			for (i, (c, s)) in concrete.iter().zip(&symbolic).enumerate() {
				assert_eq!(
					c.value().is_some(),
					s.is_some(),
					"operation {i}: the two generators disagree about whether the value is public, \
					 so one of them allocated a derived slot the other did not"
				);
			}

			// And the vectors must be the same length with the same private/public shape.
			assert_eq!(sg.public().len(), ig.public().len());
			for (i, (c, s)) in ig.public().iter().zip(sg.public()).enumerate() {
				// Slots nobody wrote hold zero on both sides.
				if *c == B128::ZERO {
					assert!(
						matches!(s, SymbolicElem::Constant(v) if *v == B128::ZERO),
						"slot {i} is zero concretely but not symbolically, so the two disagree \
						 about which slots were written"
					);
				}
			}
		}
	}

	/// `derive_computed` must take exactly the slot a one-output `hint_varsize` takes.
	///
	/// The wrapped channel's `compute_public_value` calls it where the sibling builders run
	/// `hint_varsize(inputs, 1, f)`, so its allocation — one derived slot, at that point in the
	/// walk — is what keeps every later wire id aligned. Checked by running the same operation
	/// sequence through the concrete generator (with the hint) and the symbolic one (with
	/// `derive_computed`), over constant inputs so the symbolic public vector folds to values and
	/// the two vectors can be compared slot for slot. An operation *after* the hint is part of the
	/// sequence on purpose: a `derive_computed` that allocated zero or two slots would shift that
	/// operation's slot and the vectors would disagree.
	#[test]
	fn derive_computed_takes_the_slot_a_one_output_hint_varsize_takes() {
		let mut rng = StdRng::seed_from_u64(0xdc01);
		let k = B128::random(&mut rng);
		let x = B128::random(&mut rng);
		let f = |v: B128| v * v + k;

		// The layout, with the hint at a known point and an operation after it.
		let mut cb = ConstraintBuilder::<B128>::new();
		let cb_in = cb.alloc_inout();
		let cb_konst = <ConstraintBuilder<B128> as CircuitBuilder>::constant(&mut cb, k);
		let cb_before = cb.mul(cb_in, cb_konst);
		let cb_value = cb.hint_varsize(&[cb_before], 1, |vals| vec![f(vals[0])])[0];
		let cb_after = cb.add(cb_value, cb_before);
		cb.assert_zero(cb_after);
		let (_cs, layout) = compile(cb);
		let layout = Arc::new(layout);

		// Concrete: the generator runs the hint's closure.
		let mut ig = InstanceGenerator::new(Arc::clone(&layout));
		let ig_in = ig.write_inout(ConstraintWire::inout(0), x);
		let ig_konst = ig.constant(k);
		let ig_before = ig.mul(ig_in, ig_konst);
		let ig_value = ig.hint_varsize(&[ig_before], 1, |vals| vec![f(vals[0])])[0];
		let _ig_after = ig.add(ig_value, ig_before);

		// Symbolic: the channel computed the value itself; `derive_computed` only slots it. The
		// input is a constant, so the computed element folds and the vectors compare by value.
		let shared = Rc::new(Shared::new());
		let mut sg = SymbolicInstanceGenerator::new(Rc::clone(&shared), Arc::clone(&layout));
		let sg_in = sg.write_inout(ConstraintWire::inout(0), SymbolicElem::Constant(x));
		let sg_konst = sg.constant(k);
		let sg_before = sg.mul(sg_in, sg_konst);
		assert_eq!(sg.n_derived(), ig.n_derived() - 2, "traces already diverged before the hint");
		let sg_value = sg.derive_computed(SymbolicElem::Constant(f(x * k)));
		let _sg_after = sg.add(sg_value, sg_before);

		assert_eq!(
			sg.n_derived(),
			ig.n_derived(),
			"derive_computed must allocate exactly the one slot the hint_varsize allocates"
		);
		for (i, (c, s)) in ig.public().iter().zip(sg.public()).enumerate() {
			let SymbolicElem::Constant(s) = s else {
				panic!("slot {i}: constant inputs must fold to a constant public vector");
			};
			assert_eq!(
				c, s,
				"slot {i} disagrees, so an id shifted between the hint and its reader"
			);
		}
	}

	/// The transpose override must take the gadget's slots and fill them with the gadget's values.
	///
	/// The outer layout is compiled from the field-generic gadget, and the concrete generator runs
	/// that gadget; the symbolic override walks its own cheaper lowering. So the property is
	/// differential: same 128 public inputs, gadget on the concrete side, override on the symbolic
	/// side (over constants, so its values fold and compare), and the public vectors must agree
	/// slot for slot. An operation *after* the transpose is part of the walk so that an override
	/// allocating too few or too many slots lands that operation's value in the wrong place.
	#[test]
	fn recorded_transpose_takes_the_gadget_slots_with_the_gadget_values() {
		use binius_field::BinaryField1b as B1;
		use binius_spartan_verifier::wrapper::circuit_elem::SquareTranspose as _;

		const DEGREE: usize = 128;
		let mut rng = StdRng::seed_from_u64(0x7a05);
		let values: Vec<B128> = (0..DEGREE).map(|_| B128::random(&mut rng)).collect();

		// The layout: the real gadget over 128 inout wires, then a reader of its first output.
		let mut cb = ConstraintBuilder::<B128>::new();
		let cb_in: Vec<_> = (0..DEGREE).map(|_| cb.alloc_inout()).collect();
		let cb_out = cb.square_transpose::<B1>(&cb_in);
		// Every output is asserted so every output slot stays alive: without this the layout
		// prunes them, their value comparison below is vacuous, and a transpose wrong only in
		// output 5 would pass. (Satisfiability is irrelevant — nothing here is proved.)
		for &out in &cb_out {
			cb.assert_zero(out);
		}
		let cb_after = cb.mul(cb_out[0], cb_in[0]);
		cb.assert_zero(cb_after);
		let (_cs, layout) = compile(cb);
		let layout = Arc::new(layout);

		// Concrete: the gadget computes coefficient hints, Frobenius squares, reconstructions and
		// outputs natively. This side is ground truth.
		let mut ig = InstanceGenerator::new(Arc::clone(&layout));
		let ig_in: Vec<_> = values
			.iter()
			.enumerate()
			.map(|(i, &value)| ig.write_inout(ConstraintWire::inout(i as u32), value))
			.collect();
		let ig_out = ig.square_transpose::<B1>(&ig_in);
		for &out in &ig_out {
			ig.assert_zero(out);
		}
		let _ig_after = ig.mul(ig_out[0], ig_in[0]);

		// Symbolic: the override, over constants so every slot folds to a comparable value.
		let shared = Rc::new(Shared::new());
		let mut sg = SymbolicInstanceGenerator::new(Rc::clone(&shared), Arc::clone(&layout));
		let sg_in: Vec<_> = values
			.iter()
			.enumerate()
			.map(|(i, &value)| {
				sg.write_inout(ConstraintWire::inout(i as u32), SymbolicElem::Constant(value))
			})
			.collect();
		let sg_out = sg.square_transpose::<B1>(&sg_in);
		for &out in &sg_out {
			sg.assert_zero(out);
		}
		let _sg_after = sg.mul(sg_out[0], sg_in[0]);

		assert_eq!(
			sg.n_derived(),
			ig.n_derived(),
			"the override allocated a different number of derived slots than the gadget"
		);
		// Vacuity guard: the transpose really allocated its matrix (2 * d^2 + 2 * d), plus one
		// for the reader.
		assert_eq!(ig.n_derived() as usize, 2 * DEGREE * DEGREE + 2 * DEGREE + 1);

		let mut mismatches = 0;
		for (i, (c, s)) in ig.public().iter().zip(sg.public()).enumerate() {
			let SymbolicElem::Constant(s) = s else {
				panic!("slot {i}: constant inputs must fold to a constant public vector");
			};
			if c != s {
				mismatches += 1;
				assert!(
					mismatches <= 3,
					"slot {i} disagrees (and more follow): the override's walk is not the \
					 gadget's walk"
				);
			}
		}
		assert_eq!(mismatches, 0, "{mismatches} slots disagree with the gadget's values");

		// Vacuity guard on the output slots themselves: the field's own transpose of the inputs
		// must appear among the compared IG slots, or the outputs were pruned and the comparison
		// above never saw them.
		let mut expected = values.clone();
		<B128 as ExtensionField<B1>>::square_transpose(&mut expected);
		for (j, want) in expected.iter().enumerate() {
			assert!(
				ig.public().contains(want),
				"transposed output {j} does not appear in the public vector, so the output slots \
				 are not being compared"
			);
		}
	}

	/// The wire branch of `extract_bits` really reads the bits off the wires.
	///
	/// The differential test above compares values by running the override over *constants*, which
	/// exercises only `extract_bits`'s folding branch — measured: reversing the bit order in the
	/// wire branch left it green. This pins the wire branch at the gate level: each extracted bit
	/// is asserted against an inout claim and the circuit populated with real values, so a wrong
	/// bit read fails population.
	#[test]
	fn extract_bits_reads_the_bits_off_the_wires() {
		use binius_field::BinaryField1b as B1;

		use crate::merkle::element_words;

		let mut rng = StdRng::seed_from_u64(0xb17);
		let value = B128::random(&mut rng);

		let shared = Rc::new(Shared::new());
		let builder = shared.builder();
		let in_wires = [builder.add_inout(), builder.add_inout()];
		let elem = SymbolicElem::wires(&shared, in_wires[0], in_wires[1]);
		let bits = extract_bits::<B1>(&elem, 128);

		let mut fill = vec![(in_wires, value)];
		for (j, bit) in bits.iter().enumerate() {
			let (lo, hi) = bit.to_wires(builder);
			let claim = [builder.add_inout(), builder.add_inout()];
			builder.assert_eq_v(format!("bit[{j}]"), [lo, hi], claim);
			fill.push((claim, B128::from(<B128 as ExtensionField<B1>>::get_base(&value, j))));
		}
		let circuit = builder.clone().build();

		let populate = |fill: &[([binius_frontend::Wire; 2], B128)]| {
			let mut w = circuit.new_witness_filler();
			for (wires, value) in fill {
				for (wire, word) in wires.iter().zip(element_words(u128::from(*value))) {
					w[*wire] = binius_core::word::Word(word);
				}
			}
			circuit.populate_wire_witness(&mut w)
		};

		populate(&fill).expect("every extracted bit must equal the element's subfield coefficient");

		// Vacuity guard on the fixture: the value must have both zero and one bits, or half the
		// claims check nothing.
		let ones = (0..128)
			.filter(|&j| u128::from(value) >> j & 1 == 1)
			.count();
		assert!(ones > 0 && ones < 128, "a degenerate value would leave bit claims untested");

		// Negative control: one flipped claim must fail.
		let mut bad = fill.clone();
		bad[1 + 7].1 += B128::ONE;
		populate(&bad).expect_err("a wrong claimed bit must fail population");
	}
}
