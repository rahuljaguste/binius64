// Copyright 2026 The Binius Developers

//! [`WrapperWord`]: the word type the wrapper channels carry.
//!
//! Words reach a channel from two places and the difference is the whole point of this type.
//! Constraint-system constants and challenge-derived indices are *fixed by the protocol*: every
//! party knows them before any instance exists, so a recorded circuit may embed them. The statement
//! is not. It is per-instance data, and a circuit that embeds it is a circuit for one statement.
//!
//! The wrapper channels used to carry [`Word`] itself, which left them no way to express the
//! difference — so symbolically executing the inner verifier with a placeholder statement recorded
//! a circuit specific to that placeholder, and the prover's replay of a real statement did not
//! satisfy it. Carrying the statement on wires is what makes the outer constraint system the
//! per-circuit parameter it is meant to be.

use std::ops::Shr;

use binius_core::word::Word;
use binius_field::{BinaryField1b, ExtensionField, Field};
use binius_spartan_frontend::circuit_builder::CircuitBuilder;

use super::circuit_elem::CircuitElem;

/// A word a wrapper channel carries: either fixed by the protocol, or a wire the prover fills.
pub enum WrapperWord<F: Field, B: CircuitBuilder<Field = F>> {
	/// Fixed by the protocol — a constraint-system constant, or an index drawn from the transcript.
	/// Embedding it in the recorded circuit is correct: it is the same for every instance.
	Concrete(Word),
	/// Per-instance — the statement. The element holds the word's bits at basis positions
	/// `[0, Word::BITS)`, so packing only has to move it to its slot within an element.
	Symbolic(CircuitElem<F, B>),
}

// Manual `Clone`: the derived impl would bound `B: Clone`, which no builder is.
impl<F: Field, B: CircuitBuilder<Field = F>> Clone for WrapperWord<F, B> {
	fn clone(&self) -> Self {
		match self {
			Self::Concrete(word) => Self::Concrete(*word),
			Self::Symbolic(elem) => Self::Symbolic(elem.clone()),
		}
	}
}

impl<F: Field, B: CircuitBuilder<Field = F>> From<Word> for WrapperWord<F, B> {
	fn from(word: Word) -> Self {
		Self::Concrete(word)
	}
}

impl<F: Field, B: CircuitBuilder<Field = F>> Shr<u32> for WrapperWord<F, B> {
	type Output = Self;

	/// Index arithmetic between code-proximity fold rounds.
	///
	/// Only ever applied to an index the channel sampled, which is concrete on every wrapper
	/// channel. A statement word never reaches this: the statement is packed and nothing else.
	fn shr(self, rhs: u32) -> Self {
		match self {
			Self::Concrete(word) => Self::Concrete(word >> rhs),
			Self::Symbolic(_) => unreachable!(
				"shifting is index arithmetic on a sampled word, and sampled words are concrete on \
				 every wrapper channel; a symbolic word here means the statement reached index \
				 arithmetic, which would need a bit decomposition this type deliberately does not \
				 carry"
			),
		}
	}
}

/// The element a statement word is carried as: its bits at basis positions `[0, Word::BITS)`.
///
/// The value a channel with real data writes into the wire that [`WrapperWord::Symbolic`] holds.
/// Packing moves it to its slot, so the wire itself is offset-free and the three wrapper channels
/// can agree on it without knowing where in the public segment the word lands.
pub fn statement_word_value<F>(word: Word) -> F
where
	F: Field + ExtensionField<BinaryField1b>,
{
	embed(word, 0)
}

/// The element whose bit at position `offset + j` is bit `j` of `word`.
fn embed<F>(word: Word, offset: usize) -> F
where
	F: Field + ExtensionField<BinaryField1b>,
{
	(0..Word::BITS)
		.filter(|&bit| word.extract_bit(bit))
		.map(|bit| <F as ExtensionField<BinaryField1b>>::basis(offset + bit))
		.sum()
}

/// Packs words into field elements, emitting gates only for the words that are wires.
///
/// Word `i` occupies bits `[Word::BITS * i, Word::BITS * (i + 1))` of its element, matching
/// [`pack_words_concrete`](binius_ip::channel::pack_words_concrete) — this has to agree with it,
/// because a channel over concrete values uses that one and the two must produce the same packing.
///
/// Moving a symbolic word to a non-zero slot is a multiplication by `basis(offset)`. That is a bit
/// shift rather than a general field multiplication only because the basis is monomial and
/// `offset + bit < F::N_BITS`, so no reduction occurs. That is checked as a property of the field
/// in this module's tests, not assumed.
pub fn pack_words<F, B>(words: &[WrapperWord<F, B>]) -> Vec<CircuitElem<F, B>>
where
	F: Field + ExtensionField<BinaryField1b>,
	B: CircuitBuilder<Field = F>,
{
	let words_per_elem = <F as ExtensionField<BinaryField1b>>::DEGREE / Word::BITS;
	assert!(words_per_elem > 0, "an element must hold at least one word");

	words
		.chunks(words_per_elem)
		.map(|chunk| {
			// The concrete words of the chunk fold into one constant, so a chunk with no statement
			// word in it costs nothing at all.
			let constant = chunk
				.iter()
				.enumerate()
				.filter_map(|(i, word)| match word {
					WrapperWord::Concrete(word) => Some(embed::<F>(*word, i * Word::BITS)),
					WrapperWord::Symbolic(_) => None,
				})
				.sum::<F>();

			chunk
				.iter()
				.enumerate()
				.filter_map(|(i, word)| match word {
					WrapperWord::Symbolic(elem) => Some((i, elem)),
					WrapperWord::Concrete(_) => None,
				})
				.fold(CircuitElem::Constant(constant), |acc, (i, elem)| {
					if i == 0 {
						acc + elem.clone()
					} else {
						let shift = <F as ExtensionField<BinaryField1b>>::basis(i * Word::BITS);
						acc + elem.clone() * CircuitElem::Constant(shift)
					}
				})
		})
		.collect()
}

#[cfg(test)]
mod tests {
	use binius_field::BinaryField128bGhash as B128;
	use binius_spartan_frontend::circuit_builder::ConstraintBuilder;

	use super::*;

	type Builder = ConstraintBuilder<B128>;

	/// The assumption the packing rests on: moving a word to slot `i` is a multiplication by
	/// `basis(i * Word::BITS)`.
	///
	/// True only because the basis is monomial and no reduction occurs in range. Checked as the
	/// property actually used — `embed(w, 0) * basis(offset) == embed(w, offset)` — rather than as
	/// a statement about the basis, so it fails if either half of the reasoning is wrong.
	#[test]
	fn shifting_a_word_into_its_slot_is_a_constant_multiplication() {
		let words_per_elem = <B128 as ExtensionField<BinaryField1b>>::DEGREE / Word::BITS;
		for raw in [
			0u64,
			1,
			0xdead_beef_dead_beef,
			u64::MAX,
			0xa5a5_a5a5_a5a5_a5a5,
		] {
			let word = Word::from_u64(raw);
			for slot in 0..words_per_elem {
				let offset = slot * Word::BITS;
				let shift = <B128 as ExtensionField<BinaryField1b>>::basis(offset);
				assert_eq!(
					embed::<B128>(word, 0) * shift,
					embed::<B128>(word, offset),
					"word {raw:#x} into slot {slot}"
				);
			}
		}
	}

	/// Packing agrees with the concrete packing every other channel uses.
	///
	/// The two must produce the same elements or a symbolic run records a different protocol from
	/// the one a concrete run executes, which is the class of defect this type exists to remove.
	#[test]
	fn packing_symbolically_agrees_with_packing_concretely() {
		let words = [0u64, 1, 0xdead_beef, u64::MAX, 7, 0]
			.map(Word::from_u64)
			.to_vec();

		let concrete: Vec<B128> = binius_ip::channel::pack_words_concrete::<B128, B128>(&words);

		let expect_constants = |packed: Vec<CircuitElem<B128, Builder>>, label: &str| {
			for (packed, expected) in packed.iter().zip(&concrete) {
				match packed {
					CircuitElem::Constant(value) => assert_eq!(value, expected, "{label}"),
					CircuitElem::Wire { .. } => panic!("{label}: expected a constant"),
				}
			}
		};

		// Every word carried concretely: the packing folds to constants and matches.
		expect_constants(
			pack_words(
				&words
					.iter()
					.map(|&w| WrapperWord::<B128, Builder>::Concrete(w))
					.collect::<Vec<_>>(),
			),
			"all concrete",
		);

		// Every word carried symbolically. A wire-backed element cannot be compared by value, so
		// the payload is a constant holding exactly what a channel writes into that wire —
		// `statement_word_value`. That takes the same branch a real statement word takes, including
		// the `* basis(offset)` shift into slot 1, which the all-concrete case never reaches: with
		// only the case above, changing that shift to `basis(offset + 1)` left this module's tests
		// green and was caught nowhere nearer than an end-to-end proof.
		expect_constants(
			pack_words(
				&words
					.iter()
					.map(|&w| {
						WrapperWord::<B128, Builder>::Symbolic(CircuitElem::Constant(
							statement_word_value(w),
						))
					})
					.collect::<Vec<_>>(),
			),
			"all symbolic",
		);

		// And mixed, so a statement word sharing an element with a constant is covered — the shape
		// an odd number of constraint-system constants produces.
		expect_constants(
			pack_words(
				&words
					.iter()
					.enumerate()
					.map(|(i, &w)| {
						if i % 2 == 0 {
							WrapperWord::<B128, Builder>::Concrete(w)
						} else {
							WrapperWord::Symbolic(CircuitElem::Constant(statement_word_value(w)))
						}
					})
					.collect::<Vec<_>>(),
			),
			"mixed",
		);
	}
}
