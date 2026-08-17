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
/// Returns how many claims were checked. **Compare it against the number of proofs you expect**: a
/// statement that divides evenly into the wrong number of runs is otherwise indistinguishable from
/// a correct one.
pub fn discharge_all(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	public: &[Word],
	statement_words: usize,
) -> Result<usize, Error> {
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

	for run in public.chunks_exact(stride) {
		let elems = words_to_elems(&run[statement_words..]);
		let (point, value) = elems.split_at(elems.len() - 1);
		let evaluated = evaluate_monster::<B128>(constraint_system, inout, point)
			.ok_or(Error::MalformedPoint)?;
		if evaluated != value[0] {
			return Err(Error::Mismatch);
		}
	}
	Ok(public.len() / stride)
}

/// Reassembles field elements from the word pairs a witness filler writes, low half first.
fn words_to_elems(words: &[Word]) -> Vec<B128> {
	words
		.chunks_exact(2)
		.map(|pair| B128::from(u128::from(pair[0].0) | (u128::from(pair[1].0) << 64)))
		.collect()
}
