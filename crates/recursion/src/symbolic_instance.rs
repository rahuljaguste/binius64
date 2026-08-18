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

use binius_field::{BinaryField128bGhash as B128, Field};
use binius_spartan_frontend::{
	circuit_builder::{CircuitBuilder, WireAllocator},
	constraint_system::{ConstraintWire, WireKind, WitnessLayout, WitnessSegment},
};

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
	/// Which slots have been written, so a drift is caught here rather than as an unsatisfiable
	/// circuit. A slot left unwritten means this allocated fewer wires of some kind than the
	/// constraint builder did, and every wire past that point landed in its neighbour's slot.
	/// Tracked rather than inferred from the value: a legitimately-written zero is
	/// indistinguishable from an untouched slot.
	written: Vec<bool>,
	layout: Arc<WitnessLayout<B128>>,
}

impl SymbolicInstanceGenerator {
	/// Starts a public vector for `layout`, recording into the circuit `shared` builds.
	pub fn new(shared: Rc<Shared>, layout: Arc<WitnessLayout<B128>>) -> Self {
		let mut public = vec![SymbolicElem::Constant(B128::ZERO); layout.public_size()];
		let mut written = vec![false; layout.public_size()];
		for ((slot, seen), &constant) in public
			.iter_mut()
			.zip(written.iter_mut())
			.zip(layout.constants())
		{
			*slot = SymbolicElem::Constant(constant);
			*seen = true;
		}
		Self {
			recorder: SpartanRecorder::new(shared),
			derived_alloc: WireAllocator::new(WireKind::Derived),
			public,
			written,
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
			self.written[index.index as usize] = true;
		}
		Some(handle)
	}

	/// Allocates the next derived slot for a value the recorder has already produced.
	fn derive(&mut self, handle: RecordedWire) -> PublicElem {
		let wire = self.derived_alloc.alloc();
		self.write_public(wire, handle)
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

	/// The circuit being recorded into.
	pub fn shared(&self) -> Rc<Shared> {
		self.recorder.shared()
	}

	/// How many derived wires have been allocated so far.
	///
	/// The counterpart of `InstanceGenerator::n_derived`, so the two can be compared operation by
	/// operation rather than only at the end.
	pub const fn n_derived(&self) -> u32 {
		self.derived_alloc.n_wires()
	}

	/// Slots the layout gave a wire that nothing has written, excluding the padding.
	///
	/// Zero once the inner verification has run to the end, and the cheapest statement of the
	/// property the whole record/replay arrangement rests on: this allocated the same wires, in the
	/// same order, as the constraint builder that produced `layout`. Non-zero means it did not, and
	/// says how far short it fell. The tail of the public vector past `n_constants + n_inout +
	/// n_derived` is padding no wire claims, so it is not counted.
	pub fn n_unwritten_public_slots(&self) -> usize {
		let claimed = self.layout.n_constants() + self.layout.n_inout() + self.layout.n_derived();
		self.written[..claimed]
			.iter()
			.filter(|seen| !**seen)
			.count()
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
}
