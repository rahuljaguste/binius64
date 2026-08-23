// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use std::{cmp::max, iter, ops::Index};

use binius_compute::{Allocator, VecLike};
use binius_core::{ShiftVariant, constraint_system::Shift, word::Word};
use binius_field::{BinaryField, Field, PackedField, WideMul};
use binius_math::{FieldBuffer, FieldVec, multilinear::eq::eq_ind_partial_eval};
use binius_utils::{checked_arithmetics::log2_ceil_usize, rayon::prelude::*};
use binius_verifier::protocols::shift::{BINMUL_ARITY, BITAND_ARITY, INTMUL_ARITY, ZERO_ARITY};
use tracing::instrument;

use super::{
	PreparedOperatorData,
	claims::PreparedOperatorClaims,
	key_collection::{DenseShiftEncoding, KeyCollection, KeySegment, Operation},
	phase_1::SHIFT_OPERATOR_LOG_LEN,
	shift_ind::ShiftChallenge,
};

/// The width the half-word (`*32`) shift variants act over.
const HALF_WORD_BITS: usize = 32;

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

/// Writes the row of a shift operator table that one `(variant, amount)` pair contributes.
///
/// The row holds, for each bit position, the weight that pair moves there:
///
/// ```text
///     row[j] = sum_k psi(k) * shift-ind_variant(k, j, amount)
/// ```
///
/// This is the one place that says what a variant does to a weight vector:
/// - Logical left and logical right move the weights and leave zeros behind.
/// - Arithmetic right piles every weight that falls off the end onto the sign position.
/// - Rotate wraps them around instead.
/// - The half-word forms apply the same rule to each 32-bit half, reading only the low 5 bits of
///   the amount.
///
/// # Arguments
///
/// The amount is an index over the reduction's amount axis rather than a validated
/// [`Shift`] amount: that axis spans `Word::BITS` for every
/// variant, and a half-word variant reads it modulo its own 32-bit width.
///
/// Every cell of `row` is written, so the caller need not zero it first. A caller reading one
/// slice at a time can therefore carry a single scratch row across every pair it visits.
///
/// # Panics
///
/// Panics unless the row and the weights each hold one entry per bit position of a word.
pub fn shift_operator_row<F: Field>(
	variant: ShiftVariant,
	amount: usize,
	row: &mut [F],
	psi: &[F],
) {
	assert_eq!(row.len(), Word::BITS, "the row is indexed by bit position");
	assert_eq!(psi.len(), Word::BITS, "the weights are indexed by bit position");

	// A half-word variant repeats the full-width rule over each half, so both share one closure.
	let halves = |row: &mut [F], rule: fn(usize, &mut [F], &[F])| {
		let amount = amount % HALF_WORD_BITS;
		for (row_half, psi_half) in
			iter::zip(row.chunks_mut(HALF_WORD_BITS), psi.chunks(HALF_WORD_BITS))
		{
			rule(amount, row_half, psi_half);
		}
	};

	fn sll<F: Field>(amount: usize, row: &mut [F], psi: &[F]) {
		let width = row.len();
		row[..width - amount].copy_from_slice(&psi[amount..]);
		// The positions the weights vacate take no weight at all.
		row[width - amount..].fill(F::ZERO);
	}
	fn srl<F: Field>(amount: usize, row: &mut [F], psi: &[F]) {
		let width = row.len();
		row[..amount].fill(F::ZERO);
		row[amount..].copy_from_slice(&psi[..width - amount]);
	}
	fn sar<F: Field>(amount: usize, row: &mut [F], psi: &[F]) {
		let width = row.len();
		srl(amount, row, psi);
		// Every position past the shift reads the sign bit, so their weights pile onto it.
		row[width - 1] += psi[width - amount..].iter().sum::<F>();
	}
	fn rotr<F: Field>(amount: usize, row: &mut [F], psi: &[F]) {
		let width = row.len();
		row[..amount].copy_from_slice(&psi[width - amount..]);
		row[amount..].copy_from_slice(&psi[..width - amount]);
	}

	match variant {
		ShiftVariant::Sll => sll(amount, row, psi),
		ShiftVariant::Slr => srl(amount, row, psi),
		ShiftVariant::Sar => sar(amount, row, psi),
		ShiftVariant::Rotr => rotr(amount, row, psi),
		ShiftVariant::Sll32 => halves(row, sll),
		ShiftVariant::Srl32 => halves(row, srl),
		ShiftVariant::Sra32 => halves(row, sar),
		ShiftVariant::Rotr32 => halves(row, rotr),
	}
}

/// Pushes one weight vector through every shift.
///
/// A shift indicator says whether an output bit reads a given input bit at a given amount.
/// This contracts it on the output index, against the supplied weights:
///
/// ```text
///     T[psi](j, s, o) = sum_k psi(k) * shift-ind_op(o)(k, j, s)
/// ```
///
/// At most one input bit feeds each output bit.
/// So a slice at fixed `(s, o)` is the weights moved by that shift, not a matrix applied to them.
///
/// The reduction contracts the indicator once per slot of a shift sequence.
/// Both contractions are this operator:
///
/// - the first carries the oblong weights to the bits of the intermediate word;
/// - the second carries that result down to the witness bit.
///
/// # Returns
///
/// One multilinear over [`SHIFT_OPERATOR_LOG_LEN`] variables, indexed from the low variables up:
///
/// ```text
///     low     Word::LOG_BITS             the bit position
///     middle  Word::LOG_BITS             the shift amount
///     high    LOG_SHIFT_VARIANT_COUNT    the shift variant
/// ```
///
/// # Performance
///
/// Every entry is one copy or one accumulation.
/// So the whole table costs `O(2^15)` field operations, and a single slice `O(2^6)`.
/// A caller needing one slice rather than the whole table calls [`shift_operator_row`] itself.
///
/// # Panics
///
/// Panics unless the weights hold one entry per bit position of a word.
#[instrument(skip_all, name = "shift_operator_table")]
pub fn shift_operator_table<F, P: PackedField<Scalar = F>, A: Allocator>(
	alloc: &A,
	psi: &[F],
) -> FieldVec<P, A>
where
	F: BinaryField,
{
	assert_eq!(psi.len(), Word::BITS, "the weights are indexed by bit position");
	assert_eq!(
		Word::BITS % P::WIDTH,
		0,
		"a row of Word::BITS weights must be packed-element aligned"
	);

	// One row of `Word::BITS` weights per `(variant, amount)`, variant most significant, packed
	// `P::WIDTH` scalars at a time straight into the destination buffer. The scratch row is
	// reused across every pair rather than collected into a second full-size buffer.
	let row_packed_len = Word::BITS / P::WIDTH;
	let packed_len = 1 << SHIFT_OPERATOR_LOG_LEN.saturating_sub(P::LOG_WIDTH);
	let mut values = alloc.alloc::<P>(packed_len);
	let mut row = [F::ZERO; Word::BITS];
	for (variant, block) in iter::zip(
		ShiftVariant::ALL,
		values
			.spare_capacity_mut()
			.chunks_exact_mut(Word::BITS * row_packed_len),
	) {
		for (amount, packed_row) in block.chunks_exact_mut(row_packed_len).enumerate() {
			shift_operator_row(variant, amount, &mut row, psi);
			for (slot, chunk) in iter::zip(packed_row, row.chunks_exact(P::WIDTH)) {
				slot.write(P::from_scalars(chunk.iter().copied()));
			}
		}
	}
	// Safety: the loop above wrote every one of the `packed_len` slots.
	unsafe { values.set_len(packed_len) };

	FieldBuffer::new(SHIFT_OPERATOR_LOG_LEN, values)
}

/// Constructs the "monster multilinear" that combines all shift operations into a single
/// multilinear.
///
/// This function builds a comprehensive multilinear polynomial that encapsulates the AND, IMUL and
/// BMUL constraints with their associated shift operations. For each witness word, it computes the
/// contribution from all constraints involving that word, weighted by the h evaluation and lambda
/// powers.
///
/// # Construction Process
///
/// 1. **Compute lambda powers**: Powers λ^(i+1) for each operand index in both operations
/// 2. **Build scalar matrix**: Create scalars combining lambda powers, the h evaluation, and the
///    `r_s` and `r_v` tensors
/// 3. **Process keys in parallel**: For each word, accumulate contributions from all its
///    constraints
///
/// # Formula
///
/// For each word w, computes:
/// ```text
/// ∑_{key ∈ keys[w]} key.accumulate(constraint_indices, tensor, scalars[key.dense_shift_idx])
/// ```
/// where `scalars[key.dense_shift_idx]` is the contiguous per-operand chunk encoding
/// `λ^(operand_idx+1) × h_eval × r_v_tensor[shift_variant] × r_s_tensor[shift_amount]` for operand
/// index `operand_idx`, and `(shift_variant, shift_amount)` the pair the key's segment decodes its
/// dense shift index to. The h evaluation comes from
/// [`ShiftIndSumcheck`](super::ShiftIndSumcheck), which proves it.
///
/// # Usage
///
/// Used in phase 2 of the shift protocol. The two returned buffers are the segments of the
/// witness's monster multilinear: the public piece over `log_public_words` variables and the
/// hidden piece over `log_witness_words` variables (the hidden words at the base, zeros above).
/// The sparse first sumcheck round consumes them without materializing the combined buffer.
#[instrument(skip_all, name = "build_monster_segments")]
#[allow(clippy::too_many_arguments)]
pub fn build_monster_segments<F, P: PackedField<Scalar = F>, A: Allocator>(
	alloc: &A,
	key_collection: &KeyCollection,
	prepared: &PreparedOperatorClaims<F>,
	h_eval: F,
	inner: &ShiftChallenge<F>,
	outer: &ShiftChallenge<F>,
) -> (FieldVec<P, A>, FieldVec<P, A>)
where
	F: BinaryField,
{
	let r_v_tensor = eq_ind_partial_eval::<F>(&inner.variant);
	let r_s_tensor = eq_ind_partial_eval::<F>(&inner.amount);

	// Invariant: a key's sequence weight factorizes across its two slots.
	//
	//     eq(r_v1, v_1) * eq(r_s1, s_1)  *  eq(r_v2, v_2) * eq(r_s2, s_2)
	//     \______ inner slot _________/     \______ outer slot ________/
	//
	// So one table per slot suffices, at `2 * SHIFT_COUNT` entries instead of `SHIFT_COUNT^2`.
	let outer_weights = OuterSlotWeights::<F>::new(outer);

	// The scalars of one operation, laid out with the operand index innermost so that the `arity`
	// weights for one `key.dense_shift_idx` form a contiguous chunk that [`Key::accumulate_wide`]
	// can index directly by operand index.
	//
	// A key's sequence selects itself through an equality indicator over both slots' axes.
	// The h evaluation is one factor shared by every key of the operation.
	let build_scalars = |arity: usize,
	                     lambda_powers: &[F],
	                     dense_shift_enc: &DenseShiftEncoding| {
		let mut scalars = vec![F::ZERO; arity * dense_shift_enc.len()];
		for (dense_shift_idx, [inner_shift, outer_shift]) in dense_shift_enc.iter().enumerate() {
			let shift_scalar = h_eval
				* r_v_tensor.as_ref()[inner_shift.variant as usize]
				* r_s_tensor.as_ref()[inner_shift.amount as usize]
				* outer_weights.weight(outer_shift);
			for operand_idx in 0..arity {
				scalars[dense_shift_idx * arity + operand_idx] =
					lambda_powers[operand_idx] * shift_scalar;
			}
		}
		scalars
	};

	// Each segment has its own dense shift encoding, so it has its own scalar tables.
	let build_scalar_tables = |dense_shift_enc: &DenseShiftEncoding| ScalarTables {
		zero: build_scalars(ZERO_ARITY, &prepared.zero.lambda_powers, dense_shift_enc),
		bitand: build_scalars(BITAND_ARITY, &prepared.bitand.lambda_powers, dense_shift_enc),
		intmul: build_scalars(INTMUL_ARITY, &prepared.intmul.lambda_powers, dense_shift_enc),
		binmul: build_scalars(BINMUL_ARITY, &prepared.binmul.lambda_powers, dense_shift_enc),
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
					prepared[key.operation].r_x_prime_tensor.as_ref(),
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
		// Allocate the backing buffer up front from the allocator, then fill the `n_full` aligned
		// packed elements in parallel through its spare capacity — the single allocation happens
		// before the parallel region, which only writes.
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

	// The segment word count need not be a power of two; the monster spans the rounded-up count.
	let log_public_words = log2_ceil_usize(key_collection.public.n_words());
	let public_monster = build_segment(&key_collection.public, log_public_words);
	let hidden_monster = build_segment(&key_collection.hidden, key_collection.log_witness_words());

	(public_monster, hidden_monster)
}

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

impl<'a, F: Field> From<&'a PreparedOperatorClaims<F>> for MonsterWeights<'a, F> {
	fn from(prepared: &'a PreparedOperatorClaims<F>) -> Self {
		let operator = |data: &'a PreparedOperatorData<F>| MonsterOperatorWeights {
			r_x_prime_tensor: data.r_x_prime_tensor.as_ref(),
			operand_scalars: &data.lambda_powers,
		};
		Self {
			zero: operator(&prepared.zero),
			bitand: operator(&prepared.bitand),
			intmul: operator(&prepared.intmul),
			binmul: operator(&prepared.binmul),
		}
	}
}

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

#[cfg(test)]
mod tests {
	use binius_compute::GlobalAllocator;
	use binius_core::constraint_system::{
		AndConstraint, BmulConstraint, Composition, ConstraintSystem, ImulConstraint, InoutSegment,
		Operand, ShiftedValueIndex, ValueIndex, ZeroConstraint,
	};
	use binius_field::{
		AESTowerField8b, BinaryField128bGhash, PackedBinaryGhash2x128b, Random, util::powers,
	};
	use binius_math::{
		BinarySubspace, inner_product::inner_product_buffers, multilinear::eq::eq_ind_partial_eval,
		test_utils::random_scalars, univariate::lagrange_evals,
	};
	use binius_verifier::protocols::shift::LOG_SHIFT_VARIANT_COUNT;
	use binius_verifier::protocols::shift::{MonsterEvalLayout, evaluate_monster};
	use proptest::prelude::*;
	use rand::{RngExt, SeedableRng, rngs::StdRng};

	use super::{
		super::{ShiftChallenge, ShiftChallengePoint, ShiftIndSumcheck, build_key_collection},
		*,
	};

	/// Phase 1's h multilinear and the claim phase 3 starts from must agree.
	///
	/// Phase 3 sums the shift indicators over the bit index, weighted by the Lagrange evaluations
	/// and by the constant it carries; the multilinear holds those sums over the whole shift axis.
	/// So with the carried constant set to one, evaluating the multilinear at `(r_j, r_s, r_v)`
	/// must give phase 3's claim.
	#[test]
	fn h_op_consistency() {
		type F = BinaryField128bGhash;
		type P = PackedBinaryGhash2x128b;

		let mut rng = StdRng::seed_from_u64(0);

		let num_random_tests = 10;

		for test_case in 0..num_random_tests {
			let r_zhat_prime = F::random(&mut rng);

			let r_j = random_scalars::<F>(&mut rng, Word::LOG_BITS);
			let r_s = random_scalars::<F>(&mut rng, Word::LOG_BITS);
			let r_v = random_scalars::<F>(&mut rng, LOG_SHIFT_VARIANT_COUNT);
			let shift = ShiftChallenge::new(r_s.clone(), r_v.clone());

			// Method 1: the claim phase 3 starts from, with the carried constant set to one.
			let subspace = BinarySubspace::<AESTowerField8b>::with_dim(Word::LOG_BITS).isomorphic();
			let l_tilde = lagrange_evals(&subspace, r_zhat_prime);
			let claimed = ShiftIndSumcheck::<P, _>::new(
				&GlobalAllocator,
				l_tilde.as_ref(),
				&ShiftChallengePoint::new(&r_j, &shift),
				F::ONE,
			)
			.beta();

			// Method 2: evaluate the built multilinear at the whole point.
			let h = shift_operator_table::<F, P, _>(&GlobalAllocator, l_tilde.as_ref());
			let evaluation_point = [r_j, r_s, r_v].concat();
			let tensor = eq_ind_partial_eval::<P>(&evaluation_point);
			let direct = inner_product_buffers(&h, &tensor);

			assert_eq!(
				claimed, direct,
				"H-op evaluation mismatch (test_case={test_case}): claimed != direct",
			);
		}
	}

	/// Whether output bit `k` of `variant` at `amount` reads input bit `j`.
	///
	/// Read off the word operation itself.
	/// Shifting a word with only bit `j` set leaves bits exactly where that bit is read.
	fn reads_input_bit(variant: ShiftVariant, k: usize, j: usize, amount: usize) -> bool {
		let shifted = variant.apply(Word(1u64 << j), amount);
		(shifted.as_u64() >> k) & 1 == 1
	}

	/// The operator table computed straight from the indicator definition, one entry at a time.
	fn reference_table<F: Field>(psi: &[F]) -> Vec<F> {
		let mut table = vec![F::ZERO; 1 << SHIFT_OPERATOR_LOG_LEN];
		for (variant_idx, variant) in ShiftVariant::ALL.into_iter().enumerate() {
			for amount in 0..Word::BITS {
				for j in 0..Word::BITS {
					// Contract on the indicator's output-bit index, which is the summed one.
					let entry = (0..Word::BITS)
						.filter(|&k| reads_input_bit(variant, k, j, amount))
						.map(|k| psi[k])
						.sum();
					table[(variant_idx * Word::BITS + amount) * Word::BITS + j] = entry;
				}
			}
		}
		table
	}

	proptest! {
		// Invariant: every entry is the contraction the definition names.
		//
		// The eight variants and all 64 amounts are enumerated in full.
		// Only the weights are sampled, since the operator is linear in them.
		//
		// This is what pins `sra`.
		// Its vacated positions all read bit 63, so several weights land in one entry.
		// That is the only slice which is not a plain move of the weights.
		#[test]
		fn shift_operator_table_matches_the_indicator_definition(seed: u64) {
			type F = BinaryField128bGhash;

			let mut rng = StdRng::seed_from_u64(seed);
			let psi = random_scalars::<F>(&mut rng, Word::BITS);

			let table = shift_operator_table::<F, F, _>(&GlobalAllocator, &psi);
			let reference = reference_table(&psi);
			prop_assert_eq!(table.as_ref(), reference.as_slice());
		}

		// Invariant: the operator is linear in the weights.
		//
		//     T[a * psi_1 + b * psi_2] == a * T[psi_1] + b * T[psi_2]
		//
		// The reduction folds the weights between its two contractions.
		// Linearity is what lets it fold first and contract after.
		#[test]
		fn shift_operator_table_is_linear_in_the_weights(seed: u64) {
			type F = BinaryField128bGhash;

			let mut rng = StdRng::seed_from_u64(seed);
			let psi_1 = random_scalars::<F>(&mut rng, Word::BITS);
			let psi_2 = random_scalars::<F>(&mut rng, Word::BITS);
			let (a, b) = (F::random(&mut rng), F::random(&mut rng));

			// The combination pushed through the operator.
			let combined = iter::zip(&psi_1, &psi_2)
				.map(|(&x, &y)| a * x + b * y)
				.collect::<Vec<F>>();
			let lhs = shift_operator_table::<F, F, _>(&GlobalAllocator, &combined);

			// The two tables combined afterwards.
			let table_1 = shift_operator_table::<F, F, _>(&GlobalAllocator, &psi_1);
			let table_2 = shift_operator_table::<F, F, _>(&GlobalAllocator, &psi_2);
			let rhs = iter::zip(table_1.as_ref(), table_2.as_ref())
				.map(|(&x, &y)| a * x + b * y)
				.collect::<Vec<F>>();

			prop_assert_eq!(lhs.as_ref(), rhs.as_slice());
		}
	}

	// Invariant: the row builder writes exactly the slice the table holds for that pair.
	//
	// The reduction's outer phase reads one slice at a time rather than building the table, so the
	// two paths have to agree entry for entry.
	//
	// The scratch row is carried across every pair and starts out non-zero, which is what pins the
	// full-write contract: a builder that left cells alone would leak the previous pair's weights.
	#[test]
	fn shift_operator_row_matches_its_slice_of_the_table() {
		type F = BinaryField128bGhash;

		let mut rng = StdRng::seed_from_u64(0);
		let psi = random_scalars::<F>(&mut rng, Word::BITS);

		let table = shift_operator_table::<F, F, _>(&GlobalAllocator, &psi);
		let mut row = vec![F::ONE; Word::BITS];
		for (variant_idx, variant) in ShiftVariant::ALL.into_iter().enumerate() {
			for amount in 0..Word::BITS {
				shift_operator_row(variant, amount, &mut row, &psi);
				let offset = (variant_idx * Word::BITS + amount) * Word::BITS;
				assert_eq!(
					row.as_slice(),
					&table.as_ref()[offset..offset + Word::BITS],
					"{variant:?} at amount {amount}"
				);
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
		type F = BinaryField128bGhash;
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

				let key_collection = build_key_collection(cs, inout);
				let layout = MonsterEvalLayout::for_constraint_system(cs, inout);

				let lambdas: [F; 4] = std::array::from_fn(|_| F::random(&mut rng));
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
				// batching coefficients fanned into one power per operand slot.
				let tensors = r_x_primes
					.each_ref()
					.map(|point| eq_ind_partial_eval::<F>(point));
				let arities = [ZERO_ARITY, BITAND_ARITY, INTMUL_ARITY, BINMUL_ARITY];
				let operand_scalars: [Vec<F>; 4] = std::array::from_fn(|op| {
					powers(lambdas[op]).skip(1).take(arities[op]).collect()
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
					&lambdas[..],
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

	// Invariant: the amount-zero slice hands back the weights untouched.
	//
	// A zero amount is the identity for every variant.
	// That is what makes a single shift the special case of a sequence with a zero outer amount.
	//
	// The half-word forms read the amount modulo 32, so they are the identity at zero as well.
	#[test]
	fn the_zero_amount_slice_returns_the_weights_unchanged() {
		type F = BinaryField128bGhash;

		let mut rng = StdRng::seed_from_u64(0);
		let psi = random_scalars::<F>(&mut rng, Word::BITS);

		let table = shift_operator_table::<F, F, _>(&GlobalAllocator, &psi);
		for (variant_idx, variant) in ShiftVariant::ALL.into_iter().enumerate() {
			// Amount zero sits at the front of the variant's block of rows.
			let row = &table.as_ref()[variant_idx * Word::BITS * Word::BITS..][..Word::BITS];
			assert_eq!(row, psi.as_slice(), "{variant:?} at amount zero is not the identity");
		}
	}
}
