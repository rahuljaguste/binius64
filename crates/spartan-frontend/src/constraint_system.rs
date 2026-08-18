// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use std::{
	cmp::Ordering,
	collections::HashMap,
	mem,
	ops::{Index, IndexMut},
};

use binius_field::Field;
use binius_utils::checked_arithmetics::log2_ceil_usize;
use smallvec::{SmallVec, smallvec};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum WireKind {
	Constant,
	InOut,
	/// A wire whose value is a pure function of public-derivable inputs (constants, inout, and
	/// other derived wires). Derived wires live in the public segment and emit no constraint; the
	/// verifier recomputes them itself via the `InstanceGenerator`.
	Derived,
	Precommit,
	Private,
}

impl WireKind {
	/// The witness segment a wire of this kind lives in: constants, inout, and derived wires occupy
	/// the public segment; precommit and private wires occupy their own segments.
	pub const fn segment(self) -> WitnessSegment {
		match self {
			WireKind::Constant | WireKind::InOut | WireKind::Derived => WitnessSegment::Public,
			WireKind::Precommit => WitnessSegment::Precommit,
			WireKind::Private => WitnessSegment::Private,
		}
	}

	/// Returns whether this wire kind lives in the public segment: its value is determined once the
	/// public inputs (constants and inout) are known, so the verifier can recompute it without any
	/// secret data.
	///
	/// Shared by all `CircuitBuilder` implementations so they make identical derived-vs-private
	/// decisions. The output of a binary op (or hint) is [`WireKind::Derived`] iff every input is
	/// public, and [`WireKind::Private`] otherwise.
	pub fn is_public(self) -> bool {
		self.segment() == WitnessSegment::Public
	}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ConstraintWire {
	pub(crate) kind: WireKind,
	pub(crate) id: u32,
}

impl ConstraintWire {
	/// Which segment this wire belongs to.
	///
	/// Exposed because a builder outside this crate cannot otherwise keep the allocation
	/// discipline the layout depends on — it has to be able to check that an inout write really is
	/// going to an inout wire.
	pub const fn kind(&self) -> WireKind {
		self.kind
	}

	/// Creates a constraint wire referencing an inout wire by ID.
	///
	/// TODO: This is not ideal, and instead we should use some sort of allocator.
	pub const fn inout(id: u32) -> Self {
		Self {
			kind: WireKind::InOut,
			id,
		}
	}

	/// Creates a constraint wire referencing a precommit wire by ID.
	pub const fn precommit(id: u32) -> Self {
		Self {
			kind: WireKind::Precommit,
			id,
		}
	}
}

/// A linear combination of wires: `sum_i coefficient_i * wire_i`.
///
/// Terms are kept sorted by wire, with repeated wires summed and zero coefficients dropped. That
/// rule generalises the one this held before coefficients existed rather than replacing it: when
/// every coefficient is `ONE` an operand is the sum of a set of distinct wires, and because
/// `ONE + ONE == ZERO` in characteristic 2, a wire appearing twice still cancels exactly as it did.
///
/// Coefficients are what let a scaling by a compile-time constant be a linear constraint. Without
/// them `k * w` has nowhere to live and has to become a multiplication constraint, which is most of
/// what the ring-switch basis transpose used to spend (see
/// `spartan-verifier/tests/transpose_cost_probe.rs`).
#[derive(Debug, Clone)]
pub struct Operand<F, W>(SmallVec<[(F, W); 4]>);

impl<F, W> Default for Operand<F, W> {
	fn default() -> Self {
		Operand(SmallVec::new())
	}
}

impl<F: Field, W: Copy + Ord> Operand<F, W> {
	/// Every wire with coefficient one, which is what a plain sum of wires compiles to.
	pub fn new(term: SmallVec<[W; 4]>) -> Self {
		Self::from_terms(term.into_iter().map(|wire| (F::ONE, wire)))
	}

	/// An arbitrary linear combination, normalised.
	pub fn from_terms(terms: impl IntoIterator<Item = (F, W)>) -> Self {
		let mut terms = terms.into_iter().collect::<SmallVec<[(F, W); 4]>>();
		terms.sort_unstable_by_key(|&(_, wire)| wire);
		Self(coalesce(terms))
	}

	pub fn len(&self) -> usize {
		self.0.len()
	}

	pub fn is_empty(&self) -> bool {
		self.0.is_empty()
	}

	/// The terms, sorted by wire, each with a non-zero coefficient.
	pub fn terms(&self) -> &[(F, W)] {
		&self.0
	}

	/// The wires this operand reads, sorted and without repeats.
	pub fn wires(&self) -> impl ExactSizeIterator<Item = W> + '_ {
		self.0.iter().map(|&(_, wire)| wire)
	}

	/// The coefficient this combination gives `wire`, if it reads it at all.
	pub fn coefficient_of(&self, wire: W) -> Option<F> {
		self.0
			.binary_search_by_key(&wire, |&(_, w)| w)
			.ok()
			.map(|at| self.0[at].0)
	}

	/// This combination with every coefficient multiplied by `factor`.
	///
	/// Scaling by zero is the empty operand, which is why the normalisation drops zero terms rather
	/// than keeping them: substituting a wire whose coefficient cancels must leave no trace of it,
	/// or the use-site bookkeeping in the elimination pass goes stale.
	pub fn scale(&self, factor: F) -> Self {
		if factor == F::ZERO {
			return Self::default();
		}
		Self(self.0.iter().map(|&(c, w)| (c * factor, w)).collect())
	}

	/// Adds `rhs` into this operand, reporting which wires it gained and which cancelled away.
	///
	/// The two returned operands carry wire identity only — the elimination pass uses them to keep
	/// its per-wire use index in step — so their coefficients are not meaningful.
	pub fn merge(&mut self, rhs: &Self) -> (Operand<F, W>, Operand<F, W>) {
		// Both sides are already sorted by wire, so this is one linear walk rather than a
		// concatenate-and-sort. The pass calls it once per use site of every eliminated wire, so the
		// difference is not academic.
		let lhs = mem::take(&mut self.0);
		let mut merged = SmallVec::<[(F, W); 4]>::with_capacity(lhs.len() + rhs.0.len());
		let mut additions = Operand::default();
		let mut removals = Operand::default();

		let mut lhs = lhs.into_iter().peekable();
		let mut rhs = rhs.0.iter().copied().peekable();
		loop {
			// Which side the next wire comes from, or both when they name the same one.
			let take = match (lhs.peek(), rhs.peek()) {
				(Some((_, l)), Some((_, r))) => l.cmp(r),
				(Some(_), None) => Ordering::Less,
				(None, Some(_)) => Ordering::Greater,
				(None, None) => break,
			};
			match take {
				Ordering::Less => merged.push(lhs.next().expect("peek returned Some")),
				Ordering::Greater => {
					let term = rhs.next().expect("peek returned Some");
					additions.0.push(term);
					merged.push(term);
				}
				Ordering::Equal => {
					let (left, wire) = lhs.next().expect("peek returned Some");
					let (right, _) = rhs.next().expect("peek returned Some");
					let sum = left + right;
					// A wire whose coefficients cancel leaves the operand entirely, which is the
					// case the caller must hear about: its use of this site is gone.
					if sum == F::ZERO {
						removals.0.push((F::ONE, wire));
					} else {
						merged.push((sum, wire));
					}
				}
			}
		}

		self.0 = merged;
		(additions, removals)
	}
}

/// Sums repeated wires in a wire-sorted term list and drops the ones that cancel.
fn coalesce<F: Field, W: Copy + Ord>(terms: SmallVec<[(F, W); 4]>) -> SmallVec<[(F, W); 4]> {
	let mut out = SmallVec::<[(F, W); 4]>::new();
	for (coefficient, wire) in terms {
		match out.last_mut() {
			Some((accumulated, seen)) if *seen == wire => *accumulated += coefficient,
			_ => out.push((coefficient, wire)),
		}
		if out.last().is_some_and(|&(c, _)| c == F::ZERO) {
			out.pop();
		}
	}
	out
}

impl<F: Field, W> From<W> for Operand<F, W> {
	fn from(value: W) -> Self {
		Operand(smallvec![(F::ONE, value)])
	}
}

#[derive(Debug, Clone)]
pub struct MulConstraint<F, W> {
	pub a: Operand<F, W>,
	pub b: Operand<F, W>,
	pub c: Operand<F, W>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum WitnessSegment {
	/// The public segment contains constant and input/output witness values.
	Public,
	/// The precommit segment contains values committed in a separate oracle before the private
	/// segment. These are zero-knowledge hidden but not prunable or rearrangeable.
	Precommit,
	/// The private segment contains the remaining witness values, which are hidden from the
	/// verifier.
	Private,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct WitnessIndex {
	pub segment: WitnessSegment,
	pub index: u32,
}

impl WitnessIndex {
	pub const fn public(index: u32) -> Self {
		Self {
			segment: WitnessSegment::Public,
			index,
		}
	}

	pub const fn precommit(index: u32) -> Self {
		Self {
			segment: WitnessSegment::Precommit,
			index,
		}
	}

	pub const fn private(index: u32) -> Self {
		Self {
			segment: WitnessSegment::Private,
			index,
		}
	}
}

pub struct Witness<F> {
	public: Vec<F>,
	precommit: Vec<F>,
	private: Vec<F>,
}

impl<F> Witness<F> {
	pub const fn new(public: Vec<F>, precommit: Vec<F>, private: Vec<F>) -> Self {
		Self {
			public,
			precommit,
			private,
		}
	}

	pub fn public(&self) -> &[F] {
		&self.public
	}

	pub fn precommit(&self) -> &[F] {
		&self.precommit
	}

	pub fn private(&self) -> &[F] {
		&self.private
	}
}

impl<F> Index<WitnessIndex> for Witness<F> {
	type Output = F;

	fn index(&self, index: WitnessIndex) -> &Self::Output {
		match index.segment {
			WitnessSegment::Public => &self.public[index.index as usize],
			WitnessSegment::Precommit => &self.precommit[index.index as usize],
			WitnessSegment::Private => &self.private[index.index as usize],
		}
	}
}

impl<F> IndexMut<WitnessIndex> for Witness<F> {
	fn index_mut(&mut self, index: WitnessIndex) -> &mut Self::Output {
		match index.segment {
			WitnessSegment::Public => &mut self.public[index.index as usize],
			WitnessSegment::Precommit => &mut self.precommit[index.index as usize],
			WitnessSegment::Private => &mut self.private[index.index as usize],
		}
	}
}

/// A constraint system with multiplication constraints over witness indices.
///
/// Contains multiplication constraints of the form `A * B = C` where A, B, C are operands
/// (XOR combinations of witness values). Constraints directly reference [`WitnessIndex`]
/// positions in the witness array.
///
/// This struct does not guarantee power-of-two constraint counts or witness size.
#[derive(Debug, Clone)]
pub struct ConstraintSystem<F: Field> {
	constants: Vec<F>,
	n_inout: u32,
	n_precommit: u32,
	n_private: u32,
	log_public: u32,
	mul_constraints: Vec<MulConstraint<F, WitnessIndex>>,
	one_wire_index: u32,
}

impl<F: Field> ConstraintSystem<F> {
	/// Create a new constraint system.
	pub const fn new(
		constants: Vec<F>,
		n_inout: u32,
		n_precommit: u32,
		n_private: u32,
		log_public: u32,
		mul_constraints: Vec<MulConstraint<F, WitnessIndex>>,
		one_wire_index: u32,
	) -> Self {
		Self {
			constants,
			n_inout,
			n_precommit,
			n_private,
			log_public,
			mul_constraints,
			one_wire_index,
		}
	}

	pub fn constants(&self) -> &[F] {
		&self.constants
	}

	pub const fn n_inout(&self) -> u32 {
		self.n_inout
	}

	pub const fn n_precommit(&self) -> u32 {
		self.n_precommit
	}

	pub const fn n_private(&self) -> u32 {
		self.n_private
	}

	pub const fn log_public(&self) -> u32 {
		self.log_public
	}

	pub const fn n_public(&self) -> u32 {
		1 << self.log_public
	}

	pub fn mul_constraints(&self) -> &[MulConstraint<F, WitnessIndex>] {
		&self.mul_constraints
	}

	pub const fn one_wire(&self) -> WitnessIndex {
		WitnessIndex {
			segment: WitnessSegment::Public,
			index: self.one_wire_index,
		}
	}

	/// Validate that a witness satisfies all multiplication constraints.
	pub fn validate(&self, witness: &Witness<F>) {
		let operand_val = |operand: &Operand<F, WitnessIndex>| {
			operand
				.terms()
				.iter()
				.map(|&(coefficient, idx)| coefficient * witness[idx])
				.sum::<F>()
		};

		for MulConstraint { a, b, c } in &self.mul_constraints {
			assert_eq!(operand_val(a) * operand_val(b), operand_val(c));
		}
	}
}

#[derive(Debug, Clone, Copy)]
pub struct BlindingInfo {
	/// The number of random dummy wires that must be added.
	pub n_dummy_wires: usize,
	/// The number of random dummy multiplication constraints that must be added.
	pub n_dummy_constraints: usize,
}

#[derive(Debug, Clone)]
pub struct WitnessLayout<F: Field> {
	pub(crate) constants: Vec<F>,
	n_inout: u32,
	n_derived: u32,
	/// Every derived wire the builder allocated, pruned ones included.
	///
	/// [`Self::n_derived`] counts only those that kept a slot, so it cannot say whether a
	/// generator walked the same allocation sequence: a generator that skips one allocation still
	/// fills every live slot whenever the pruned tail absorbs the shortfall. This is the quantity
	/// a generator has to match exactly, so it is kept rather than discarded with the liveness
	/// flags.
	n_derived_allocated: u32,
	n_precommit: u32,
	n_private: u32,
	log_public: u32,
	log_precommit: u32,
	log_private: u32,
	derived_index_map: HashMap<u32, u32>,
	private_index_map: HashMap<u32, u32>,
}

impl<F: Field> WitnessLayout<F> {
	pub fn sparse(
		constants: Vec<F>,
		n_inout: u32,
		n_precommit: u32,
		derived_alive: &[bool],
		private_alive: &[bool],
	) -> Self {
		let n_constants = constants.len() as u32;
		let log_precommit = log2_ceil_usize(n_precommit as usize) as u32;

		// Derived wires occupy the public segment after constants and inout. Only derived wires
		// referenced by a surviving constraint need a slot; intermediates that feed only other
		// derived wires are computed inline by the generators and get no slot.
		let derived_index_map = derived_alive
			.iter()
			.enumerate()
			.filter(|(_, alive)| **alive)
			.enumerate()
			.map(|(new_idx, (id, _))| (id as u32, new_idx as u32))
			.collect::<HashMap<_, _>>();

		let n_derived = derived_index_map.len() as u32;
		let n_derived_allocated = derived_alive.len() as u32;
		let n_public = n_constants + n_inout + n_derived;
		let log_public = log2_ceil_usize(n_public as usize) as u32;

		let private_index_map = private_alive
			.iter()
			.enumerate()
			.filter(|(_, alive)| **alive)
			.enumerate()
			.map(|(new_idx, (id, _))| (id as u32, new_idx as u32))
			.collect::<HashMap<_, _>>();

		let n_private = private_index_map.len() as u32;
		let log_private = log2_ceil_usize(n_private as usize) as u32;

		Self {
			constants,
			n_inout,
			n_derived,
			n_derived_allocated,
			n_precommit,
			n_private,
			log_public,
			log_precommit,
			log_private,
			derived_index_map,
			private_index_map,
		}
	}

	pub fn with_blinding(self, info: BlindingInfo) -> Self {
		// Precommit is a ZK-hidden oracle that only needs dummy wires; no dummy mul constraints
		// are added to it. Private gets both. Keep this in sync with
		// `ConstraintSystemPadded::new` in the verifier crate.
		let precommit_blinding_size = info.n_dummy_wires;
		let private_blinding_size = info.n_dummy_wires + 3 * info.n_dummy_constraints;

		let total_precommit = self.n_precommit as usize + precommit_blinding_size;
		let log_precommit = log2_ceil_usize(total_precommit) as u32;

		let total_private = self.n_private as usize + private_blinding_size;
		let log_private = log2_ceil_usize(total_private) as u32;

		Self {
			log_precommit,
			log_private,
			..self
		}
	}

	pub const fn public_size(&self) -> usize {
		1 << self.log_public as usize
	}

	pub const fn precommit_size(&self) -> usize {
		1 << self.log_precommit as usize
	}

	pub const fn private_size(&self) -> usize {
		1 << self.log_private as usize
	}

	/// The constant values that open the public segment.
	///
	/// Exposed for the same reason as [`ConstraintWire::kind`]: a builder outside this crate has to
	/// prefill the public vector's constant prefix, and counting them is not enough.
	pub fn constants(&self) -> &[F] {
		&self.constants
	}

	pub const fn n_constants(&self) -> usize {
		self.constants.len()
	}

	pub const fn n_inout(&self) -> usize {
		self.n_inout as usize
	}

	pub const fn n_derived(&self) -> usize {
		self.n_derived as usize
	}

	/// Every derived wire the builder allocated, pruned ones included.
	///
	/// A generator filling this layout must allocate exactly this many, because slots are found by
	/// wire id: one allocation too few and every wire past that point takes its neighbour's id.
	/// Comparing against [`Self::n_derived`] instead misses that, since the pruned tail hides a
	/// small shortfall.
	pub const fn n_derived_allocated(&self) -> usize {
		self.n_derived_allocated as usize
	}

	pub const fn n_precommit(&self) -> usize {
		self.n_precommit as usize
	}

	pub const fn n_private(&self) -> usize {
		self.n_private as usize
	}

	pub const fn log_public(&self) -> u32 {
		self.log_public
	}

	pub const fn log_precommit(&self) -> u32 {
		self.log_precommit
	}

	pub const fn log_private(&self) -> u32 {
		self.log_private
	}

	/// Returns the first index of the inout
	pub const fn inout_offset(&self) -> WitnessIndex {
		WitnessIndex::public(self.constants.len() as u32)
	}

	pub fn get(&self, wire: &ConstraintWire) -> Option<WitnessIndex> {
		match wire.kind {
			WireKind::Constant => {
				assert!((wire.id as usize) < self.constants.len());
				Some(WitnessIndex::public(wire.id))
			}
			WireKind::InOut => {
				assert!(wire.id < self.n_inout);
				Some(WitnessIndex::public(self.constants.len() as u32 + wire.id))
			}
			WireKind::Derived => self.derived_index_map.get(&wire.id).map(|&derived_idx| {
				WitnessIndex::public(self.constants.len() as u32 + self.n_inout + derived_idx)
			}),
			WireKind::Precommit => {
				assert!(wire.id < self.n_precommit);
				Some(WitnessIndex::precommit(wire.id))
			}
			WireKind::Private => self
				.private_index_map
				.get(&wire.id)
				.map(|&id| WitnessIndex::private(id)),
		}
	}
}

#[cfg(test)]
mod tests {
	use binius_field::BinaryField128bGhash as F;
	use smallvec::smallvec;

	use super::*;

	#[test]
	fn test_wires_added_mod2() {
		// Create 4 wires with different kinds to ensure proper sorting
		let w = [
			ConstraintWire {
				kind: WireKind::Constant,
				id: 0,
			},
			ConstraintWire {
				kind: WireKind::InOut,
				id: 0,
			},
			ConstraintWire {
				kind: WireKind::Private,
				id: 0,
			},
			ConstraintWire {
				kind: WireKind::Private,
				id: 1,
			},
		];

		// Input sequence: w[0], w[2], w[2], w[3], w[3], w[1], w[2], w[1], w[3], w[3]
		// Counts: w[0]=1, w[1]=2, w[2]=3, w[3]=4
		// After mod 2: w[0]=1, w[1]=0, w[2]=1, w[3]=0
		let input = smallvec![w[0], w[2], w[2], w[3], w[3], w[1], w[2], w[1], w[3], w[3]];
		let operand = Operand::<F, _>::new(input);

		// Expected result: w[0], w[2] (sorted)
		assert_eq!(operand.wires().collect::<Vec<_>>(), [w[0], w[2]]);
	}

	#[test]
	fn test_sorting_when_no_duplicates() {
		// Create 4 wires with different kinds to ensure proper sorting
		let w = [
			ConstraintWire {
				kind: WireKind::Constant,
				id: 0,
			},
			ConstraintWire {
				kind: WireKind::InOut,
				id: 0,
			},
			ConstraintWire {
				kind: WireKind::Private,
				id: 0,
			},
			ConstraintWire {
				kind: WireKind::Private,
				id: 1,
			},
		];

		// Input sequence: w[2], w[3], w[0], w[1]
		let input = smallvec![w[2], w[3], w[0], w[1]];
		let operand = Operand::<F, _>::new(input);

		// Expected result: w[0], w[1], w[2], w[3] (sorted by WireKind then ID)
		assert_eq!(operand.wires().collect::<Vec<_>>(), [w[0], w[1], w[2], w[3]]);
	}

	#[test]
	fn test_merge() {
		// Create 4 wires with different kinds to ensure proper sorting
		let w = [
			ConstraintWire {
				kind: WireKind::Constant,
				id: 0,
			},
			ConstraintWire {
				kind: WireKind::InOut,
				id: 0,
			},
			ConstraintWire {
				kind: WireKind::Private,
				id: 0,
			},
			ConstraintWire {
				kind: WireKind::Private,
				id: 1,
			},
		];

		// Test case 1: merge([w[0]], [])
		let mut lhs = Operand::<F, _>::new(smallvec![w[0]]);
		let rhs = Operand::<F, _>::new(smallvec![]);
		let (additions, removals) = lhs.merge(&rhs);
		assert_eq!(lhs.wires().collect::<Vec<_>>(), [w[0]]);
		assert_eq!(additions.wires().collect::<Vec<_>>(), [] as [ConstraintWire; 0]);
		assert_eq!(removals.wires().collect::<Vec<_>>(), [] as [ConstraintWire; 0]);

		// Test case 2: merge([], [w[0]])
		let mut lhs = Operand::<F, _>::new(smallvec![]);
		let rhs = Operand::<F, _>::new(smallvec![w[0]]);
		let (additions, removals) = lhs.merge(&rhs);
		assert_eq!(lhs.wires().collect::<Vec<_>>(), [w[0]]);
		assert_eq!(additions.wires().collect::<Vec<_>>(), [w[0]]);
		assert_eq!(removals.wires().collect::<Vec<_>>(), [] as [ConstraintWire; 0]);

		// Test case 3: merge([w[0]], [w[0]])
		let mut lhs = Operand::<F, _>::new(smallvec![w[0]]);
		let rhs = Operand::<F, _>::new(smallvec![w[0]]);
		let (additions, removals) = lhs.merge(&rhs);
		assert_eq!(lhs.wires().collect::<Vec<_>>(), [] as [ConstraintWire; 0]);
		assert_eq!(additions.wires().collect::<Vec<_>>(), [] as [ConstraintWire; 0]);
		assert_eq!(removals.wires().collect::<Vec<_>>(), [w[0]]);

		// Test case 4: merge([w[0]], [w[1]])
		let mut lhs = Operand::<F, _>::new(smallvec![w[0]]);
		let rhs = Operand::<F, _>::new(smallvec![w[1]]);
		let (additions, removals) = lhs.merge(&rhs);
		assert_eq!(lhs.wires().collect::<Vec<_>>(), [w[0], w[1]]);
		assert_eq!(additions.wires().collect::<Vec<_>>(), [w[1]]);
		assert_eq!(removals.wires().collect::<Vec<_>>(), [] as [ConstraintWire; 0]);

		// Test case 5: merge([w[0]], [w[0], w[1]])
		let mut lhs = Operand::<F, _>::new(smallvec![w[0]]);
		let rhs = Operand::<F, _>::new(smallvec![w[0], w[1]]);
		let (additions, removals) = lhs.merge(&rhs);
		assert_eq!(lhs.wires().collect::<Vec<_>>(), [w[1]]);
		assert_eq!(additions.wires().collect::<Vec<_>>(), [w[1]]);
		assert_eq!(removals.wires().collect::<Vec<_>>(), [w[0]]);

		// Test case 6: merge([w[0], w[2]], [w[1], w[3]])
		let mut lhs = Operand::<F, _>::new(smallvec![w[0], w[2]]);
		let rhs = Operand::<F, _>::new(smallvec![w[1], w[3]]);
		let (additions, removals) = lhs.merge(&rhs);
		assert_eq!(lhs.wires().collect::<Vec<_>>(), [w[0], w[1], w[2], w[3]]);
		assert_eq!(additions.wires().collect::<Vec<_>>(), [w[1], w[3]]);
		assert_eq!(removals.wires().collect::<Vec<_>>(), [] as [ConstraintWire; 0]);

		// Test case 7: merge([w[0], w[2]], [w[0], w[1], w[2], w[3]])
		let mut lhs = Operand::<F, _>::new(smallvec![w[0], w[2]]);
		let rhs = Operand::<F, _>::new(smallvec![w[0], w[1], w[2], w[3]]);
		let (additions, removals) = lhs.merge(&rhs);
		assert_eq!(lhs.wires().collect::<Vec<_>>(), [w[1], w[3]]);
		assert_eq!(additions.wires().collect::<Vec<_>>(), [w[1], w[3]]);
		assert_eq!(removals.wires().collect::<Vec<_>>(), [w[0], w[2]]);
	}
}
