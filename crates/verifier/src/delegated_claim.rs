// Copyright 2026 The Binius Developers

//! Checking the claims a recursion circuit leaves behind when it delegates.
//!
//! A circuit that records a verifier run can either evaluate the constraint system's monster
//! multilinear over wires or take the value as an input and publish it. Evaluating it is what makes
//! such a circuit grow with the *inner* circuit — 7.74 BMUL per inner constraint — and so what
//! stops recursion nesting: measured, one level of composition costs 27x in gates when the value is
//! constrained and 8.5x when it is delegated.
//!
//! The price of delegating is that the circuit no longer says anything about that value. This is
//! where it gets said. Until it does, a delegated circuit proves strictly less than it appears to:
//! a prover picks the value freely.
//!
//! ```text
//!   public statement = [ inner statement | point | value ]
//!                                          \_____ _____/
//!                                                V
//!                                evaluate_monster(cs, point) == value ?
//! ```
//!
//! The work is `O(inner constraints)` of native field arithmetic — cheap natively, ruinous in
//! circuit, which is the whole reason for moving it here.

use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment},
	word::Word,
};
use binius_field::BinaryField128bGhash as B128;

use crate::protocols::shift::{MonsterEvalLayout, evaluate_monster};

/// Why a delegated claim was not discharged.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
	/// The statement is too short to hold a claim of the shape this constraint system calls for.
	#[error("public statement holds {got} words, too few for a claim needing {needed}")]
	TooShort { got: usize, needed: usize },
	/// The statement does not divide into whole runs of statement-plus-claim.
	#[error("public statement holds {got} words, not a multiple of the {stride}-word run")]
	Ragged { got: usize, stride: usize },
	/// The point was not the length this constraint system's layout calls for.
	#[error("the published point does not fit this constraint system's layout")]
	MalformedPoint,
	/// The claim is not the value the function takes at the point it was claimed at.
	#[error("the claimed value is not the evaluation at the published point")]
	Mismatch,
}

/// Whether the **batched** argument ([`crate::delegated_batch`]) can read this system.
///
/// That argument sumchecks one shift slot and reads the outer slot at its identity, which lets the
/// outer weight factor out as one scalar shared by every term. A system carrying a genuine shift
/// pair breaks that factoring, so it is outside what the batch proves.
///
/// The per-claim walk ([`discharge_tree`]) has no such restriction: the wiring evaluation reads
/// both slots, and a claim's point carries an eq run per slot, so it evaluates a paired system
/// directly. Measured on the CRC-64 aggregate whose terms are 30% `Sll(63) then Sar(63)`, the
/// per-claim discharge accepts the honest claims and rejects corrupted ones.
///
/// **The two domains therefore differ, deliberately.** They used to be held equal so that whether
/// a deployment can discharge would not depend on which path it ran. That equality cost more than
/// it bought once upstream's compiler began emitting pairs for the broadcast-LSB idiom
/// `sar(shl(x, 63), 63)`: it left *neither* path able to discharge a plain CRC-64. The batch still
/// fails closed on such a system, naming itself, so the difference surfaces as an error rather
/// than as a wrong answer.
///
/// The shift prover and verifier handle pairs, so such a system is not malformed — just outside
/// what the batch can read today. Widening it needs a second sumcheck axis over the outer slot:
/// grouping terms by outer shift and running the one-axis argument per group does not scale, since
/// a BLAKE3 Merkle opening carries twelve distinct outer shifts.
///
/// Checked once per level rather than per claim, so it costs one pass over the constraints against
/// the many the evaluations make.
pub(crate) fn is_batch_dischargeable(cs: &ConstraintSystem) -> bool {
	let no_pairs = |operands: &[Vec<binius_core::constraint_system::ShiftedValueIndex>]| {
		operands
			.iter()
			.all(|operand| operand.iter().all(|svi| !svi.is_doubly_shifted()))
	};
	cs.zero_constraints.iter().all(|c| no_pairs(c.as_ref()))
		&& cs.and_constraints.iter().all(|c| no_pairs(c.as_ref()))
		&& cs.imul_constraints.iter().all(|c| no_pairs(c.as_ref()))
		&& cs.bmul_constraints.iter().all(|c| no_pairs(c.as_ref()))
}

/// How many words a delegated claim occupies at the end of a public statement.
///
/// Two per field element: the point, and then the one value.
pub const fn claim_words(constraint_system: &ConstraintSystem, inout: InoutSegment) -> usize {
	(MonsterEvalLayout::for_constraint_system(constraint_system, inout).point_len() + 1) * 2
}

/// Checks every delegated claim in a recording circuit's public statement.
///
/// `constraint_system` is the *inner* one — the system whose proofs the recording circuit verified,
/// not the recording circuit's own. `public` is that circuit's public statement, as whoever
/// verifies its proof holds it. `statement_words` is how many words one inner statement occupies.
///
/// A circuit aggregating several proofs lays its public segment down **per proof**, because each
/// run publishes its statement and then reaches its own claim:
///
/// ```text
///   [ statement | point | value ][ statement | point | value ] ...
/// ```
///
/// So the claims are interleaved rather than gathered at the end, and reading one off the end would
/// check the last proof's and quietly ignore the rest.
///
/// Returns how many claims were checked. That number is a **shape** quantity — `public.len()`
/// divided by the stride — and comparing it against the number of proofs you expected catches a
/// deployment mismatch, a wrong constraint system or a wrong statement length. It does **not**
/// certify that many *distinct* proofs. An aggregate holding one proof in every slot discharges
/// cleanly and returns the full count; measured, two identical runs give `Ok(2)` with the two
/// halves byte-identical.
///
/// That is not a defect in the circuit — the slots are independent sub-statements by construction,
/// so a prover may put any valid proof in any of them. Distinctness is the application's business,
/// and usually falls out of statements carrying a nonce. Use [`runs`] to read each slot's statement
/// and check whatever distinctness your protocol needs.
pub fn discharge_all(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	public: &[Word],
	statement_words: usize,
) -> Result<usize, Error> {
	discharge_tree(
		&[Level {
			constraint_system,
			arity: {
				let stride = statement_words + claim_words(constraint_system, inout);
				if stride == 0 || public.len() < stride {
					return Err(Error::TooShort {
						got: public.len(),
						needed: stride,
					});
				}
				if !public.len().is_multiple_of(stride) {
					return Err(Error::Ragged {
						got: public.len(),
						stride,
					});
				}
				public.len() / stride
			},
		}],
		inout,
		public,
		statement_words,
	)
}

/// The statement each aggregated run names, in slot order.
///
/// [`discharge_all`] returns a count and nothing else, so a caller wanting the statements had to
/// re-derive the stride from [`claim_words`] and slice by hand. That duplicated arithmetic is what
/// produced a bug where a discharger read one claim off the end and passed silently over the rest,
/// so it lives here once instead.
pub fn runs<'a>(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	public: &'a [Word],
	statement_words: usize,
) -> Result<impl Iterator<Item = &'a [Word]>, Error> {
	let stride = statement_words + claim_words(constraint_system, inout);
	if stride == 0 || public.len() < stride {
		return Err(Error::TooShort {
			got: public.len(),
			needed: stride,
		});
	}
	if !public.len().is_multiple_of(stride) {
		return Err(Error::Ragged {
			got: public.len(),
			stride,
		});
	}
	Ok(public
		.chunks_exact(stride)
		.map(move |run| &run[..statement_words]))
}

/// The delegated claim of every aggregated run, in slot order, as flat field elements.
///
/// Each item is one run's `[point.. | value]` tail, reassembled from the word pairs the witness
/// filler wrote (low half first). This is the form a batched discharge
/// ([`crate::delegated_batch`]) parses; [`discharge_all`] is the claim-by-claim checker over the
/// same elements. The two read the same slots by construction: both slice with the stride
/// [`claim_words`] fixes.
pub fn claims<'a>(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	public: &'a [Word],
	statement_words: usize,
) -> Result<impl Iterator<Item = Vec<B128>> + 'a, Error> {
	let claim = claim_words(constraint_system, inout);
	let stride = statement_words + claim;
	if stride == 0 || public.len() < stride {
		return Err(Error::TooShort {
			got: public.len(),
			needed: stride,
		});
	}
	if !public.len().is_multiple_of(stride) {
		return Err(Error::Ragged {
			got: public.len(),
			stride,
		});
	}
	Ok(public
		.chunks_exact(stride)
		.map(move |run| words_to_elems(&run[stride - claim..])))
}

/// One level of a nested aggregation, as [`discharge_tree`] walks it.
#[derive(Clone, Copy, Debug)]
pub struct Level<'a> {
	/// The constraint system whose proofs *this* level verified — the one below it, not its own.
	pub constraint_system: &'a ConstraintSystem,
	/// How many proofs this level aggregated.
	pub arity: usize,
}

/// Checks every delegated claim in a nested aggregation, at every level.
///
/// [`discharge_all`] handles one level. It is not enough for a tree, and the way it falls short is
/// quiet: at level two, level one's claim sits *inside* what level two calls its statement, so
/// `discharge_all` walks straight past it and returns success. Measured on a two-level chain,
/// corrupting the level-one claim left the level-two check returning `Ok(1)`, unchanged.
///
/// That matters because nothing else can catch it. The circuit places no constraint tying a
/// delegated value to the function it is the value of — that is the definition of delegating — so
/// after a level is proved, the root check is the only thing that will ever say anything about its
/// claim.
///
/// `levels` runs **outermost first**. Each level peels its own claims off the end of each run and
/// hands what remains to the level below:
///
/// ```text
///   [ [ leaf statement | claim of level 1 ] | claim of level 2 ]
///     \_____________ level 1's whole statement ______________/
/// ```
///
/// `leaf_statement_words` is the innermost statement's length, which is what the walk stops on.
/// Returns the total number of claims checked, across every level.
pub fn discharge_tree(
	levels: &[Level<'_>],
	inout: InoutSegment,
	public: &[Word],
	leaf_statement_words: usize,
) -> Result<usize, Error> {
	let Some((level, below)) = levels.split_first() else {
		// Past the innermost level, what remains must be the statement itself.
		return if public.len() == leaf_statement_words {
			Ok(0)
		} else {
			Err(Error::Ragged {
				got: public.len(),
				stride: leaf_statement_words,
			})
		};
	};

	let claim = claim_words(level.constraint_system, inout);
	if level.arity == 0 || public.len() < level.arity * claim {
		return Err(Error::TooShort {
			got: public.len(),
			needed: level.arity * claim,
		});
	}
	if !public.len().is_multiple_of(level.arity) {
		return Err(Error::Ragged {
			got: public.len(),
			stride: level.arity,
		});
	}

	let stride = public.len() / level.arity;
	let mut checked = 0;
	for run in public.chunks_exact(stride) {
		let (inner, mine) = run.split_at(stride - claim);
		let elems = words_to_elems(mine);
		let (point, value) = elems.split_at(elems.len() - 1);
		let evaluated = evaluate_monster::<B128>(level.constraint_system, inout, point)
			.ok_or(Error::MalformedPoint)?;
		if evaluated != value[0] {
			return Err(Error::Mismatch);
		}
		checked += 1 + discharge_tree(below, inout, inner, leaf_statement_words)?;
	}
	Ok(checked)
}

/// Reassembles field elements from the word pairs a witness filler writes, low half first.
fn words_to_elems(words: &[Word]) -> Vec<B128> {
	words
		.chunks_exact(2)
		.map(|pair| B128::from(u128::from(pair[0].0) | (u128::from(pair[1].0) << 64)))
		.collect()
}
