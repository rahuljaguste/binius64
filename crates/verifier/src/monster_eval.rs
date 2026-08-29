// Copyright 2026 The Binius Developers

//! Evaluating the wiring multilinear at a published point, for the delegated-claim dischargers.
//!
//! These lived in `protocols::shift::verify`, which upstream owns and rewrites — they were the
//! largest single source of conflict in the last two syncs. Nothing here changes upstream's
//! reduction; it reads the same `WiringEvalFn` over a point a claim published, which is what
//! settling a delegated claim needs and what upstream's own one-at-a-time settle does not cover.
//!
//! Keeping them on our side of the file boundary is the point: code of ours inside a file upstream
//! also edits is what every sync pays for.

use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment},
	word::Word,
};
use binius_field::{BinaryField, field::FieldOps, util::FieldFn};

use crate::protocols::shift::{
	LOG_MAX_ARITY, LOG_OPERATION_COUNT, LOG_SHIFT_COUNT, WiringEvalFn, WiringEvalShape,
};

/// How the wiring evaluation's point divides into its sections.
///
/// Every length is fixed by the constraint system, so anyone holding that can reconstruct the
/// division without watching a verification run. That is what lets a *delegated* wiring claim be
/// discharged: the claim publishes its point as one flat vector, and this says how to read it.
///
/// [`Self::for_constraint_system`] is the single source of truth. Nothing asserts it against the
/// shape a live run builds — upstream's `check_eval` holds that shape privately — so what keeps the
/// two from drifting is indirect and worth stating plainly:
///
/// - A **length** disagreement is caught here: every entry point compares `point.len()` against
///   [`Self::point_len`] and returns `None` rather than evaluating.
/// - An **ordering** disagreement that preserves the total length is caught only by a test that
///   evaluates a real claim both ways: the run's own `eval_fn` against [`evaluate_monster`] over
///   the same point. A mis-derived split gives a different field element, and the comparison fails.
///
/// **Neither guard lives in this crate's tests.** Every test under `-p binius-verifier` is a unit
/// test of a helper; none builds a proof, so a broken derivation leaves them all green. It is
/// caught by `-p binius-prover` (`prove_verify`, the only coverage of a non-empty IMUL set) and by
/// `-p binius-recursion`. Run those after touching this.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MonsterEvalLayout {
	/// Length of the Zero operator's `r_x_prime` section.
	pub zero_r_x_prime_len: usize,
	/// Length of the BitAnd operator's `r_x_prime` section.
	pub bitand_r_x_prime_len: usize,
	/// Length of the IntMul operator's `r_x_prime` section.
	pub intmul_r_x_prime_len: usize,
	/// Length of the BinMul operator's `r_x_prime` section.
	pub binmul_r_x_prime_len: usize,
	/// Length of each `r_s` section (one shift slot's amount challenges). The point carries two
	/// such runs — inner, then outer — of this same length.
	pub r_s_len: usize,
	/// Length of each `r_v` section (one shift slot's variant challenges); likewise one run per
	/// slot.
	pub r_v_len: usize,
	/// Length of the `r_y` section (the column challenges).
	pub r_y_len: usize,
}

impl MonsterEvalLayout {
	/// Derives the division from the constraint system the evaluation is over.
	pub const fn for_constraint_system(cs: &ConstraintSystem, inout: InoutSegment) -> Self {
		// An absent constraint set contributes an empty point: the reduction hands
		// `OperatorData::new(Vec::new(), ..)` through in that case, and `zero::reduction_point`
		// returns exactly `log_zero_constraints` coordinates.
		const fn or_zero(log: Option<usize>) -> usize {
			match log {
				Some(log) => log,
				None => 0,
			}
		}
		Self {
			zero_r_x_prime_len: or_zero(cs.log_zero_constraints()),
			bitand_r_x_prime_len: or_zero(cs.log_and_constraints()),
			intmul_r_x_prime_len: or_zero(cs.log_imul_constraints()),
			binmul_r_x_prime_len: or_zero(cs.log_bmul_constraints()),
			// The sumcheck point runs word index (with the segment selector on top), the three bit
			// indices, then the inner and outer shift slots. Each slot is an amount run of
			// `Word::LOG_BITS` with a variant run above it; one pair of lengths covers both slots.
			r_s_len: Word::LOG_BITS,
			r_v_len: LOG_SHIFT_COUNT - Word::LOG_BITS,
			// `r_y` spans the word index with its top coordinate — the segment selector — removed.
			r_y_len: cs.log_segment_words(inout),
		}
	}

	/// How many field elements the flat point holds.
	///
	/// The operation- and operand-batching challenge runs, the four operator points, the two shift
	/// slots' challenge runs, the word-index run, and the segment selector. A discharger needs this
	/// to find where a published claim begins.
	///
	/// The head used to be four lambdas, one per operation. Upstream now batches the operation and
	/// operand axes with equality indicators instead, which is why it is
	/// `LOG_OPERATION_COUNT + LOG_MAX_ARITY` challenges rather than four coefficients — and why the
	/// explicit operand-weight override this module used to need is gone: a weight the batch wants
	/// on the operand axis is now simply a point it puts there.
	pub const fn point_len(&self) -> usize {
		LOG_OPERATION_COUNT
			+ LOG_MAX_ARITY
			+ self.zero_r_x_prime_len
			+ self.bitand_r_x_prime_len
			+ self.intmul_r_x_prime_len
			+ self.binmul_r_x_prime_len
			+ 2 * (self.r_s_len + self.r_v_len)
			+ self.r_y_len
			+ 1
	}
}

/// Evaluates the constraint system's wiring multilinear at a point, natively.
///
/// The wiring multilinear is the monster with the three bit-index factors divided out — exactly
/// what [`WiringEvalFn`] computes and what a [`WiringEvalClaim`] claims a value of.
///
/// This is the check a delegated claim needs. A recursion circuit that takes the value as an input
/// rather than computing it publishes the point alongside it; running this over that point and
/// comparing is what ties the value back to the function it is supposed to be the value of.
///
/// `point` is the flat input vector the claim published, in the order [`check_eval`] assembles it.
/// Returns `None` if it is not the length this constraint system's layout calls for.
pub fn evaluate_monster<F: BinaryField>(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	point: &[F],
) -> Option<F> {
	let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
	if point.len() != layout.point_len() {
		return None;
	}
	Some(WiringEvalFn::new(constraint_system, layout.to_shape(inout)).call_native(point))
}

/// Which operation a basis evaluation isolates, and how it weights that operation's operand axis.
///
/// The batched discharge evaluates one operation at a time at its sumcheck's terminal, where the
/// operand axis carries equality-indicator weights. Upstream's point expresses both directly: the
/// operation-batch run is an equality point selecting one operation, and the operand-batch run is
/// the point whose expansion IS the operand weights. So this is a small struct rather than the
/// table override it replaced.
#[derive(Clone, Debug)]
pub struct BasisSelector<E> {
	/// Which operation, in `[Zero, BitAnd, IntMul, BinMul]` order.
	pub operation: usize,
	/// The operand axis's equality point, at most `LOG_MAX_ARITY` coordinates. Shorter runs are
	/// zero-extended, which confines the weight to the low entries — exactly the operation's own
	/// arity, the rest being padding the basis vanishes on.
	pub operand_point: Vec<E>,
}

impl<E: FieldOps> BasisSelector<E> {
	/// The `LOG_OPERATION_COUNT + LOG_MAX_ARITY` head this selector puts at the front of a point.
	fn head(&self) -> Vec<E> {
		assert!(self.operation < 1 << LOG_OPERATION_COUNT, "four operations");
		assert!(self.operand_point.len() <= LOG_MAX_ARITY, "operand axis is at most LOG_MAX_ARITY");
		// An equality indicator at a binary vertex is one there and zero elsewhere, so a vertex
		// point isolates the operation exactly as the zero-weights-elsewhere table used to.
		let mut head: Vec<E> = (0..LOG_OPERATION_COUNT)
			.map(|bit| {
				if (self.operation >> bit) & 1 == 1 {
					E::one()
				} else {
					E::zero()
				}
			})
			.collect();
		head.extend(self.operand_point.iter().cloned());
		head.resize(LOG_OPERATION_COUNT + LOG_MAX_ARITY, E::zero());
		head
	}
}

/// Evaluates the wiring multilinear with one operation isolated and explicit operand weights.
///
/// This is [`evaluate_monster`] with the point's batching head supplied rather than inherited from
/// a run: the batched discharge calls it at each sumcheck's terminal, where the operand axis
/// carries equality-indicator weights and the other operations must contribute nothing.
///
/// `point` is the claim's own point WITHOUT its batching head — the operator sections onward.
///
/// Returns `None` if the point is not the length this constraint system's layout calls for.
pub fn evaluate_monster_basis<F: BinaryField>(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	point: &[F],
	selector: &BasisSelector<F>,
) -> Option<F> {
	let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
	let tail = layout.point_len() - LOG_OPERATION_COUNT - LOG_MAX_ARITY;
	if point.len() != tail {
		return None;
	}
	let flat = [selector.head(), point.to_vec()].concat();
	Some(WiringEvalFn::new(constraint_system, layout.to_shape(inout)).call_native(&flat))
}

/// [`evaluate_monster_basis`] over any channel element type.
///
/// A batched discharge running over a circuit-building channel needs the basis as element
/// arithmetic rather than as a native pass; this is the same evaluation with the base field's
/// `WideMul` fast path traded for genericity.
pub fn evaluate_monster_basis_in<F, E>(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	point: &[E],
	selector: &BasisSelector<E>,
) -> Option<E>
where
	F: BinaryField,
	E: FieldOps<Scalar = F> + From<F>,
{
	let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
	let tail = layout.point_len() - LOG_OPERATION_COUNT - LOG_MAX_ARITY;
	if point.len() != tail {
		return None;
	}
	let flat = [selector.head(), point.to_vec()].concat();
	Some(FieldFn::<F>::call::<E>(
		&WiringEvalFn::new(constraint_system, layout.to_shape(inout)),
		&flat,
	))
}

impl MonsterEvalLayout {
	/// This layout as the shape upstream's `WiringEvalFn` reads.
	///
	/// The two describe the same split; ours names each operator's section, theirs indexes them.
	pub const fn to_shape(self, inout: InoutSegment) -> WiringEvalShape {
		WiringEvalShape::new(
			inout,
			[
				self.zero_r_x_prime_len,
				self.bitand_r_x_prime_len,
				self.intmul_r_x_prime_len,
				self.binmul_r_x_prime_len,
			],
			self.r_s_len,
			self.r_v_len,
			self.r_y_len,
		)
	}
}
