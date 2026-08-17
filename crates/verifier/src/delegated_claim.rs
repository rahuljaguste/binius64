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

/// Reads a delegated claim off the end of a public statement and checks it.
///
/// `constraint_system` is the *inner* one — the system whose proof the recording circuit verified,
/// not the recording circuit's own. `public` is that circuit's public statement, as whoever
/// verifies its proof holds it.
///
/// The claim sits at the end because the recording publishes the inner statement first and appends
/// the point and value as it reaches them.
pub fn discharge(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	public: &[Word],
) -> Result<(), Error> {
	let needed = claim_words(constraint_system, inout);
	if public.len() < needed {
		return Err(Error::TooShort {
			got: public.len(),
			needed,
		});
	}

	let elems = words_to_elems(&public[public.len() - needed..]);
	let (point, value) = elems.split_at(elems.len() - 1);

	let evaluated =
		evaluate_monster::<B128>(constraint_system, inout, point).ok_or(Error::MalformedPoint)?;
	if evaluated == value[0] {
		Ok(())
	} else {
		Err(Error::Mismatch)
	}
}

/// Reassembles field elements from the word pairs a witness filler writes, low half first.
fn words_to_elems(words: &[Word]) -> Vec<B128> {
	words
		.chunks_exact(2)
		.map(|pair| B128::from(u128::from(pair[0].0) | (u128::from(pair[1].0) << 64)))
		.collect()
}
