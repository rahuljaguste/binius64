// Copyright 2026 The Binius Developers

//! The monster multilinear, materialised over the word-index axis.
//!
//! Upstream removed this from `protocols::shift::monster` when it rebuilt that module around
//! `WiringWeights`. The batched delegated-claim discharge still needs it: its second phase folds
//! the decoupled monster at the shift challenges its first phase bound, which is not something
//! upstream's own reduction asks for.
//!
//! It lives here rather than back in upstream's file on purpose. Code of ours inside a file
//! upstream also edits is what every sync pays for; code in a file only we have is free. This was
//! upstream's, is now ours, and belongs on our side of that line.

use std::{cmp::max, ops::Index};

use binius_compute::{Allocator, VecLike};
use binius_core::constraint_system::Shift;
use binius_field::{BinaryField, Field, PackedField, WideMul};
use binius_math::{FieldBuffer, FieldVec, multilinear::eq::eq_ind_partial_eval};
use binius_utils::{checked_arithmetics::log2_ceil_usize, rayon::prelude::*};
use binius_verifier::protocols::shift::{BINMUL_ARITY, BITAND_ARITY, INTMUL_ARITY, ZERO_ARITY};
use tracing::instrument;

use crate::protocols::shift::{
	DenseShiftEncoding, KeyCollection, KeySegment, Operation, ShiftChallenge,
};

// `build_monster_segments` is not here: upstream moved it onto `KeyCollection`, so that
// one is theirs to maintain and this module keeps only what they removed outright.

pub struct MonsterOperatorWeights<'a, F> {
	/// The equality-indicator expansion of the operation's constraint point, one weight per padded
	/// constraint index.
	pub r_x_prime_tensor: &'a [F],
	/// One scalar per operand slot, so exactly the operation's arity of them.
	pub operand_scalars: &'a [F],
}

// Two shared slices copy freely whatever `F` is; deriving would demand `F: Copy`.
impl<F> Clone for MonsterOperatorWeights<'_, F> {
	fn clone(&self) -> Self {
		*self
	}
}

impl<F> Copy for MonsterOperatorWeights<'_, F> {}

/// Every operation's monster weights, indexed by the operation a shift key names.
///
/// [`From<&PreparedOperatorClaims>`] borrows the shift reduction's own prepared claims; an
/// independent protocol builds the four entries directly.
pub struct MonsterWeights<'a, F> {
	pub zero: MonsterOperatorWeights<'a, F>,
	pub bitand: MonsterOperatorWeights<'a, F>,
	pub intmul: MonsterOperatorWeights<'a, F>,
	pub binmul: MonsterOperatorWeights<'a, F>,
}

impl<'a, F> Index<Operation> for MonsterWeights<'a, F> {
	type Output = MonsterOperatorWeights<'a, F>;

	fn index(&self, operation: Operation) -> &MonsterOperatorWeights<'a, F> {
		match operation {
			Operation::Zero => &self.zero,
			Operation::BitwiseAnd => &self.bitand,
			Operation::IntegerMul => &self.intmul,
			Operation::BinMul => &self.binmul,
		}
	}
}

// The `From<&PreparedOperatorClaims>` conversion is gone: it read `lambda_powers`, and
// upstream now batches the operand axis with an equality indicator instead. Nothing used it
// here — the batched discharge builds its weights directly.

/// The monster multilinear over the word-index axis, materialised as its two value segments.
///
/// The monster combines every operation's constraints, weighted per operand slot and per
/// constraint by [`MonsterWeights`] and per shift by the `(r_s, r_v)` equality indicators. What
/// remains after those contractions is a multilinear over the word index alone, and this is it:
/// the shift reduction's phase 2 folds it against the witness, and an independent sumcheck (a
/// delegated-claim batching argument, say) folds [`Self::into_combined`] on its own.
///
/// The identity tying it to the verifier's side, pinned by the
/// `monster_multilinear_matches_the_verifiers_evaluation` test: with the operand scalars set to
/// `λ^(k+1)` and `scale` to one,
///
/// ```text
/// sum_w eq((r_y, r_segment); w) * combined[w]
///     = evaluate_monster(cs, inout, [λs | r_x's | r_s | r_v | r_s_outer | r_v_outer | r_y | r_segment])
/// ```
///
/// where `combined` is [`Self::into_combined`]'s layout and `evaluate_monster` is
/// [`binius_verifier::protocols::shift::evaluate_monster`]. This is the equality a delegated
/// monster claim's discharge — batched or not — rests on.
pub struct MonsterMultilinear<P: PackedField, A: Allocator> {
	/// The public segment's monster values, over `log2_ceil(n_public_words)` variables.
	public: FieldVec<P, A>,
	/// The hidden segment's monster values, over `log_witness_words` variables (the hidden words
	/// at the base, zeros above).
	hidden: FieldVec<P, A>,
}

impl<P: PackedField, A: Allocator> MonsterMultilinear<P, A> {
	/// Materialises the monster over the word-index axis.
	///
	/// For each word w, computes:
	/// ```text
	/// scale * ∑_{key ∈ keys[w]} key.accumulate(constraint_indices, tensor, scalars[key.dense_shift_idx])
	/// ```
	/// where `scalars[key.dense_shift_idx]` is the contiguous per-operand chunk encoding
	/// `operand_scalars[operand_idx] × r_v_tensor[shift_variant] × r_s_tensor[shift_amount]`, and
	/// `(shift_variant, shift_amount)` the pair the key's segment decodes its dense shift index
	/// to.
	///
	/// `scale` multiplies every entry; it exists for the shift reduction, which scales the whole
	/// monster by the h evaluation its [`ShiftIndSumcheck`](super::ShiftIndSumcheck) proves. A
	/// standalone materialisation passes one.
	///
	/// # Panics
	///
	/// Panics unless each operation's `operand_scalars` holds exactly its arity of weights.
	#[instrument(skip_all, name = "build_monster_multilinear")]
	pub fn build<F>(
		alloc: &A,
		key_collection: &KeyCollection,
		weights: &MonsterWeights<'_, F>,
		scale: F,
		inner: &ShiftChallenge<F>,
		outer: &ShiftChallenge<F>,
	) -> Self
	where
		F: BinaryField,
		P: PackedField<Scalar = F>,
	{
		assert_eq!(weights.zero.operand_scalars.len(), ZERO_ARITY);
		assert_eq!(weights.bitand.operand_scalars.len(), BITAND_ARITY);
		assert_eq!(weights.intmul.operand_scalars.len(), INTMUL_ARITY);
		assert_eq!(weights.binmul.operand_scalars.len(), BINMUL_ARITY);

		let r_v_tensor = eq_ind_partial_eval::<F>(&inner.variant);
		let r_s_tensor = eq_ind_partial_eval::<F>(&inner.amount);

		// Invariant: a key's sequence weight factorizes across its two slots.
		//
		//     eq(r_v1, v_1) * eq(r_s1, s_1)  *  eq(r_v2, v_2) * eq(r_s2, s_2)
		//     \______ inner slot _________/     \______ outer slot ________/
		//
		// So one table per slot suffices, at `2 * SHIFT_COUNT` entries instead of `SHIFT_COUNT^2`.
		//
		// The outer slot carries its own challenge point. It used to sit at the all-zero point,
		// where the indicator selects the identity — right only while every key's outer slot held
		// `Shift::IDENTITY`. Passing the run's own outer challenges is what lets a doubly-shifted
		// key be weighed rather than excluded. An all-zero point still reproduces the old
		// behaviour exactly, so a caller with no outer axis loses nothing.
		let outer = OuterSlotWeights::<F>::new(outer);

		// The scalars of one operation, laid out with the operand index innermost so that the
		// `arity` weights for one `key.dense_shift_idx` form a contiguous chunk that
		// [`Key::accumulate_wide`] can index directly by operand index.
		//
		// A key's sequence selects itself through an equality indicator over both slots' axes.
		// The scale is one factor shared by every key of every operation.
		let build_scalars =
			|arity: usize, operand_scalars: &[F], dense_shift_enc: &DenseShiftEncoding| {
				let mut scalars = vec![F::ZERO; arity * dense_shift_enc.len()];
				for (dense_shift_idx, [inner, outer_shift]) in dense_shift_enc.iter().enumerate() {
					let shift_scalar = scale
						* r_v_tensor.as_ref()[inner.variant as usize]
						* r_s_tensor.as_ref()[inner.amount as usize]
						* outer.weight(outer_shift);
					for operand_idx in 0..arity {
						scalars[dense_shift_idx * arity + operand_idx] =
							operand_scalars[operand_idx] * shift_scalar;
					}
				}
				scalars
			};

		// Each segment has its own dense shift encoding, so it has its own scalar tables.
		let build_scalar_tables = |dense_shift_enc: &DenseShiftEncoding| ScalarTables {
			zero: build_scalars(ZERO_ARITY, weights.zero.operand_scalars, dense_shift_enc),
			bitand: build_scalars(BITAND_ARITY, weights.bitand.operand_scalars, dense_shift_enc),
			intmul: build_scalars(INTMUL_ARITY, weights.intmul.operand_scalars, dense_shift_enc),
			binmul: build_scalars(BINMUL_ARITY, weights.binmul.operand_scalars, dense_shift_enc),
		};

		// The scalar for one word of a segment: the accumulated contribution of all its keys. The
		// per-key wide accumulations are summed unreduced and reduced once at the end.
		let word_scalar = |segment: &KeySegment, tables: &ScalarTables<F>, index: usize| {
			let wide = segment
				.word_keys(index)
				.iter()
				.map(|key| {
					// The scalar table is per operation, and its stride is that operation's arity.
					let (scalars, arity) = match key.operation {
						Operation::Zero => (&tables.zero, ZERO_ARITY),
						Operation::BitwiseAnd => (&tables.bitand, BITAND_ARITY),
						Operation::IntegerMul => (&tables.intmul, INTMUL_ARITY),
						Operation::BinMul => (&tables.binmul, BINMUL_ARITY),
					};
					let base = key.dense_shift_idx as usize * arity;
					key.accumulate_wide(
						&segment.constraint_indices,
						weights[key.operation].r_x_prime_tensor,
						&scalars[base..base + arity],
					)
				})
				.sum::<<F as WideMul>::Output>();
			F::reduce(wide)
		};

		// Each segment sits at the base of its buffer: the public piece fills its power-of-two
		// length exactly, the hidden piece is zero-padded up to the hidden segment length.
		let build_segment = |segment: &KeySegment, log_len: usize| {
			let tables = build_scalar_tables(&segment.dense_shift_enc);
			let capacity = 1 << log_len.saturating_sub(P::LOG_WIDTH);
			let n_words = segment.n_words();
			// Full packed elements: each maps exactly `P::WIDTH` words, so `from_scalars` sees a
			// statically-sized iterator. The trailing partial element is filled separately below.
			let n_full = n_words / P::WIDTH;
			// Allocate the backing buffer up front from the allocator, then fill the `n_full`
			// aligned packed elements in parallel through its spare capacity — the single
			// allocation happens before the parallel region, which only writes.
			let mut values = alloc.alloc::<P>(capacity);
			values.spare_capacity_mut()[..n_full]
				.par_iter_mut()
				.enumerate()
				.for_each(|(chunk_index, slot)| {
					let start = chunk_index * P::WIDTH;
					slot.write(P::from_scalars(
						(0..P::WIDTH).map(|i| word_scalar(segment, &tables, start + i)),
					));
				});
			// Safety: the parallel loop above initialized every one of the `n_full` slots.
			unsafe { values.set_len(n_full) };
			if !n_words.is_multiple_of(P::WIDTH) {
				let start = n_full * P::WIDTH;
				values.push(P::from_scalars(
					(start..n_words).map(|word_index| word_scalar(segment, &tables, word_index)),
				));
			}
			values.resize(capacity, P::default());
			FieldBuffer::new(log_len, values)
		};

		// The segment word count need not be a power of two; the monster spans the rounded-up
		// count.
		let log_public_words = log2_ceil_usize(key_collection.public.n_words());
		let public = build_segment(&key_collection.public, log_public_words);
		let hidden = build_segment(&key_collection.hidden, key_collection.log_witness_words());

		Self { public, hidden }
	}

	/// The two segment buffers, as the shift reduction's phase-2 sumcheck consumes them: the
	/// public piece first, then the hidden one. That sumcheck binds the segment selector with a
	/// sparse first round, so it never wants the combined buffer.
	pub fn into_segments(self) -> (FieldVec<P, A>, FieldVec<P, A>) {
		(self.public, self.hidden)
	}

	/// The number of word-index variables below the segment selector: the wider segment's span,
	/// which the narrower segment zero-extends to. Matches
	/// [`ConstraintSystem::log_segment_words`](binius_core::constraint_system::ConstraintSystem::log_segment_words)
	/// for the system the key collection was built from.
	pub fn log_segment_words(&self) -> usize {
		max(self.public.log_len(), self.hidden.log_len())
	}

	/// The monster as one dense multilinear over the whole word-index space, foldable by any
	/// sumcheck.
	///
	/// The layout is the one the verifier's word-index tensor reads: `log_segment_words + 1`
	/// variables, the public segment at the base of the low half-cube and the hidden segment at
	/// the base of the high one, the top variable selecting between them. Everything either
	/// segment does not fill is zero, which is exactly what the verifier's tensor cut assigns the
	/// unaddressable padding words.
	pub fn into_combined(self, alloc: &A) -> FieldVec<P, A> {
		let log_segment_words = self.log_segment_words();
		let mut combined = FieldVec::<P, A>::zeros_in(alloc, log_segment_words + 1);
		if log_segment_words >= P::LOG_WIDTH {
			// Each half is a whole number of packed elements, so the segments copy across. A
			// trailing partial packed element of a segment narrower than its half carries zero
			// high lanes — exactly the zeros the extension pads with.
			let half = 1 << (log_segment_words - P::LOG_WIDTH);
			let (low, high) = combined.as_mut().split_at_mut(half);
			low[..self.public.as_ref().len()].copy_from_slice(self.public.as_ref());
			high[..self.hidden.as_ref().len()].copy_from_slice(self.hidden.as_ref());
		} else {
			// The halves fall inside one packed element, so the segments land scalar by scalar.
			for (index, segment) in [&self.public, &self.hidden].into_iter().enumerate() {
				for word in 0..1 << segment.log_len() {
					combined.set((index << log_segment_words) | word, segment.get(word));
				}
			}
		}
		combined
	}
}

/// The equality-indicator weights of a shift sequence's outer slot.
///
/// The sequence weight factorizes across its two slots, so each slot carries its own two tensors:
/// one over the variant axis, one over the amount axis.
/// Keeping them apart holds the weights at `2 * SHIFT_COUNT` entries rather than `SHIFT_COUNT^2`.
struct OuterSlotWeights<F: Field> {
	/// The equality indicator over the outer variant axis, one weight per shift variant.
	variant: FieldBuffer<F>,
	/// The equality indicator over the outer amount axis, one weight per shift amount.
	amount: FieldBuffer<F>,
}

impl<F: Field> OuterSlotWeights<F> {
	/// The equality indicators of the outer slot's challenge point.
	fn new(outer: &ShiftChallenge<F>) -> Self {
		Self {
			variant: eq_ind_partial_eval::<F>(&outer.variant),
			amount: eq_ind_partial_eval::<F>(&outer.amount),
		}
	}

	/// The weight one outer shift contributes to its sequence's scalar.
	#[inline]
	fn weight(&self, shift: Shift) -> F {
		self.variant.as_ref()[shift.variant as usize] * self.amount.as_ref()[shift.amount as usize]
	}
}

/// The phase-2 scalar weights of one key segment, one table per operation.
///
/// A table holds the `arity` weights of each shift sequence the segment uses, in dense shift index
/// order, so a key's weights are the chunk at `key.dense_shift_idx * arity`.
struct ScalarTables<F> {
	zero: Vec<F>,
	bitand: Vec<F>,
	intmul: Vec<F>,
	binmul: Vec<F>,
}

#[cfg(test)]
mod tests {
	use binius_compute::GlobalAllocator;
	use binius_core::{
		ShiftVariant,
		constraint_system::{
			AndConstraint, BmulConstraint, Composition, ConstraintSystem, ImulConstraint,
			InoutSegment, Operand, Shift, ShiftedValueIndex, ValueIndex, ZeroConstraint,
		},
		word::Word,
	};
	use binius_field::{Ghash128b, PackedBinaryGhash2x128b, Random};
	use binius_math::{
		inner_product::inner_product_buffers,
		multilinear::eq::{eq_ind_partial_eval, eq_ind_partial_eval_scalars},
		test_utils::random_scalars,
	};
	use binius_verifier::{
		monster_eval::{MonsterEvalLayout, evaluate_monster},
		protocols::shift::{
			BINMUL_ARITY, BITAND_ARITY, INTMUL_ARITY, LOG_MAX_ARITY, LOG_OPERATION_COUNT,
			ZERO_ARITY,
		},
	};
	use rand::{RngExt, SeedableRng, rngs::StdRng};

	use super::*;
	use crate::protocols::shift::{KeyCollection, ShiftChallenge};

	/// The materialised monster and the verifier's monster evaluation are the same function.
	///
	/// [`MonsterMultilinear`] holds the monster over the word-index axis with everything else —
	/// the operand weights, the constraint points, `r_s` and `r_v` — contracted in; the verifier's
	/// [`evaluate_monster`] computes the whole thing from the flat published point. Evaluating the
	/// multilinear at `(r_y, r_segment)` must give the verifier's value exactly.
	///
	/// This is the identity a delegated monster claim's discharge rests on, and below a full
	/// prove/verify run nothing else ties the two sides together. Both inout placements are
	/// checked, since they cut the word-index tensor differently, and a system without
	/// multiplication constraints, since both sides skip those reductions rather than pad them.
	#[test]
	fn monster_multilinear_matches_the_verifiers_evaluation() {
		type F = Ghash128b;
		type P = PackedBinaryGhash2x128b;
		let mut rng = StdRng::seed_from_u64(11);

		let full = all_operations_system(&mut rng);
		full.validate().unwrap();
		let mut no_muls = full.clone();
		no_muls.imul_constraints.clear();
		no_muls.bmul_constraints.clear();

		for cs in [&full, &no_muls] {
			for inout in [InoutSegment::Public, InoutSegment::Hidden] {
				// Non-vacuity: the outer axis is only exercised past its identity entry if the
				// fixture carries a genuine pair. `random_operand` gives up after a few draws when
				// none composes, so this is a real possibility rather than a formality.
				let pairs = cs
					.and_constraints
					.iter()
					.flat_map(|constraint| constraint.0.iter())
					.flat_map(|operand| operand.iter())
					.filter(|svi| svi.is_doubly_shifted())
					.count();
				assert!(
					pairs > 0,
					"the fixture must carry a shift pair, or the outer axis is untested"
				);

				let key_collection = KeyCollection::build(cs, inout);
				let layout = MonsterEvalLayout::for_constraint_system(cs, inout);

				// The two batching runs upstream's reduction now samples, in place of the four
				// lambdas whose powers used to weight the operand slots.
				let operation_batch = random_scalars::<F>(&mut rng, LOG_OPERATION_COUNT);
				let operand_batch = random_scalars::<F>(&mut rng, LOG_MAX_ARITY);
				let r_x_primes: [Vec<F>; 4] = [
					random_scalars(&mut rng, layout.zero_r_x_prime_len),
					random_scalars(&mut rng, layout.bitand_r_x_prime_len),
					random_scalars(&mut rng, layout.intmul_r_x_prime_len),
					random_scalars(&mut rng, layout.binmul_r_x_prime_len),
				];
				let r_s = random_scalars::<F>(&mut rng, layout.r_s_len);
				let r_v = random_scalars::<F>(&mut rng, layout.r_v_len);
				let r_s_outer = random_scalars::<F>(&mut rng, layout.r_s_len);
				let r_v_outer = random_scalars::<F>(&mut rng, layout.r_v_len);
				let r_y = random_scalars::<F>(&mut rng, layout.r_y_len);
				let r_segment = F::random(&mut rng);

				// The weights the shift reduction derives: the expanded constraint points, and the
				// two batching axes' equality tensors folded into one scalar per operand slot.
				//
				// This multilinear carries no per-operation coefficient, so the operation axis's
				// weight has to ride the operand scalars. The verifier keeps the two apart —
				// `<operation_weights, [op.batched_eval(operand_weights)]>` — and multiplying them
				// here is the same product, associated the other way.
				let tensors = r_x_primes
					.each_ref()
					.map(|point| eq_ind_partial_eval::<F>(point));
				let arities = [ZERO_ARITY, BITAND_ARITY, INTMUL_ARITY, BINMUL_ARITY];
				let operation_weights = eq_ind_partial_eval_scalars(&operation_batch);
				let operand_weights = eq_ind_partial_eval_scalars(&operand_batch);
				let operand_scalars: [Vec<F>; 4] = std::array::from_fn(|op| {
					operand_weights[..arities[op]]
						.iter()
						.map(|weight| operation_weights[op] * *weight)
						.collect()
				});
				let operator = |op: usize| MonsterOperatorWeights {
					r_x_prime_tensor: tensors[op].as_ref(),
					operand_scalars: &operand_scalars[op],
				};
				let weights = MonsterWeights {
					zero: operator(0),
					bitand: operator(1),
					intmul: operator(2),
					binmul: operator(3),
				};

				let build = |scale: F| {
					MonsterMultilinear::<P, _>::build(
						&GlobalAllocator,
						&key_collection,
						&weights,
						scale,
						&ShiftChallenge::new(r_s.clone(), r_v.clone()),
						&ShiftChallenge::new(r_s_outer.clone(), r_v_outer.clone()),
					)
				};
				let combined = build(F::ONE).into_combined(&GlobalAllocator);
				assert_eq!(combined.log_len(), cs.log_segment_words(inout) + 1);

				// Evaluate the multilinear at the word-index point, the segment selector on top.
				let w_point = [r_y.clone(), vec![r_segment]].concat();
				let w_tensor = eq_ind_partial_eval::<P>(&w_point);
				let got = inner_product_buffers(&combined, &w_tensor);

				// The verifier's function of the flat published point, at the SAME outer
				// challenges the build was given. Those used to be all-zero on both sides, which
				// weighs the outer slot at its identity — the only entry a singly-shifted system
				// occupies. Drawing them at random is what makes this a cross-check over both
				// slots: the fixture carries genuine pairs, so an outer axis indexed wrongly on
				// either side moves one of these and not the other.
				let point = [
					&operation_batch[..],
					&operand_batch[..],
					&r_x_primes[0],
					&r_x_primes[1],
					&r_x_primes[2],
					&r_x_primes[3],
					&r_s,
					&r_v,
					&r_s_outer,
					&r_v_outer,
					&r_y,
					&[r_segment],
				]
				.concat();
				let expected =
					evaluate_monster(cs, inout, &point).expect("the point matches the layout");
				assert_eq!(got, expected);
				// A non-degenerate fixture, or the equality proves little.
				assert_ne!(got, F::ZERO);

				// The scale enters every entry as a plain factor — the seam the shift reduction
				// hangs its h evaluation on.
				let scale = F::random(&mut rng);
				let scaled = build(scale).into_combined(&GlobalAllocator);
				assert_eq!(inner_product_buffers(&scaled, &w_tensor), scale * expected);
			}
		}
	}

	/// A constraint system exercising every operation, all three value segments, shifted and plain
	/// terms, and non-power-of-two counts throughout.
	///
	/// The counts (3 ZERO, 5 AND, 2 IMUL, 3 BMUL over 3 constants, 2 inout and 5 private values)
	/// keep every `r_x'` section a different length, so a mis-split of the flat point cannot go
	/// unnoticed. The system validates, so it is one the pipeline could actually carry.
	fn all_operations_system(rng: &mut StdRng) -> ConstraintSystem {
		let n_const = 3usize;
		let n_inout = 2usize;
		let n_private = 5usize;
		let random_value = |rng: &mut StdRng| match rng.random_range(0..3) {
			0 => ValueIndex::constant(rng.random_range(0..n_const) as u32),
			1 => ValueIndex::inout(rng.random_range(0..n_inout) as u32),
			_ => ValueIndex::private(rng.random_range(0..n_private) as u32),
		};
		let random_operand = |rng: &mut StdRng| -> Operand {
			(0..rng.random_range(0..=2))
				.map(|_| {
					let value = random_value(rng);
					if rng.random_range(0..4) == 0 {
						// A plain term, whose canonical spelling is the identity shift.
						return ShiftedValueIndex::plain(value);
					}
					// A genuine shift: the amount starts at one, since a zero amount spells the
					// identity and only `plain` is its canonical form.
					let shift = |rng: &mut StdRng| {
						let variant =
							ShiftVariant::ALL[rng.random_range(0..ShiftVariant::ALL.len())];
						let amount = rng.random_range(1..variant.max_amount()) as u8;
						Shift { variant, amount }
					};
					let inner = shift(rng);
					if rng.random_range(0..3) == 0 {
						// A genuine pair, the shape upstream's compiler emits for
						// `sar(shl(x, 63), 63)`. Without these the outer slot is only ever read at
						// its identity entry, and a build that indexed the outer axis wrongly
						// would still match.
						//
						// Not every pair is one: two shifts that compose into a single shift, or
						// into zero, are not canonical and `validate` rejects them. `compose` is
						// the validator's own predicate, so ask it rather than guess, and fall
						// back to the lone shift if a few draws do not find a genuine pair.
						for _ in 0..16 {
							let outer = shift(rng);
							if Shift::compose(inner, outer) == Composition::Pair {
								return ShiftedValueIndex::new(value, [inner, outer]);
							}
						}
					}
					ShiftedValueIndex::single(value, inner)
				})
				.collect()
		};
		let constraints = |rng: &mut StdRng, count: usize, arity: usize| {
			(0..count)
				.map(|_| (0..arity).map(|_| random_operand(rng)).collect::<Vec<_>>())
				.collect::<Vec<_>>()
		};
		ConstraintSystem {
			constants: vec![Word::ZERO; n_const],
			n_inout,
			n_private,
			zero_constraints: constraints(rng, 3, ZERO_ARITY)
				.into_iter()
				.map(|operands| ZeroConstraint(operands.try_into().unwrap()))
				.collect(),
			and_constraints: constraints(rng, 5, BITAND_ARITY)
				.into_iter()
				.map(|operands| AndConstraint(operands.try_into().unwrap()))
				.collect(),
			imul_constraints: constraints(rng, 2, INTMUL_ARITY)
				.into_iter()
				.map(|operands| ImulConstraint(operands.try_into().unwrap()))
				.collect(),
			bmul_constraints: constraints(rng, 3, BINMUL_ARITY)
				.into_iter()
				.map(|operands| BmulConstraint(operands.try_into().unwrap()))
				.collect(),
		}
	}
}
