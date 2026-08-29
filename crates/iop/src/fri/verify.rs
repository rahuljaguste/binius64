// Copyright 2024-2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use std::iter::{self, repeat_with};

use binius_core::word::Word;
use binius_field::{BinaryField, FieldOps};
use binius_math::ntt::domain_context::GaoMateerOnTheFly;
use binius_utils::checked_arithmetics::log2_ceil_usize;

use super::{
	batch::{BatchBrakedownOracle, BrakedownOracle, FRIOracle, ProxTestOracle, fold_coset},
	common::FRIParams,
	error::Error,
};
use crate::merkle_channel::MerkleIPVerifierChannel;

/// A verifier for the FRI query phase.
///
/// The verifier is instantiated after the folding rounds and is used to test consistency of the
/// round messages and the original purported codeword.
///
/// Internally, this is a composition of `ProxTestOracle`s: a `BatchBrakedownOracle` performs
/// the first, interleaved reduction of the committed codeword(s), then one `FRIOracle` per fold
/// arity performs each subsequent FRI reduction. The verifier orchestrates the consistency checks
/// between these oracles and the final, fully-folded terminal codeword. The oracles are
/// parameterized by the Merkle commitment handle type `C` of the channel that receives the query
/// openings.
pub struct FRIQueryVerifier<'a, F, E, C>
where
	F: BinaryField,
{
	params: &'a FRIParams<F>,
	/// Commitment to the fully-folded terminal codeword, sent in full by the prover.
	terminal_commitment: C,
	/// The folding challenges applied after the last committed oracle.
	final_challenges: &'a [E],
	/// Performs the first, interleaved reduction of the committed codeword(s).
	codeword_oracle: BatchBrakedownOracle<E, C>,
	/// Performs each subsequent FRI reduction, one per fold arity.
	fri_oracles: Vec<FRIOracle<E, C, GaoMateerOnTheFly<F>>>,
}

impl<'a, F, E, C> FRIQueryVerifier<'a, F, E, C>
where
	F: BinaryField,
	E: FieldOps<Scalar = F> + From<F>,
	C: Clone,
{
	pub fn new(
		params: &'a FRIParams<F>,
		codeword_commitment: &C,
		round_commitments: &[C],
		challenges: &'a [E],
	) -> Self {
		Self::new_batch(
			params,
			std::slice::from_ref(codeword_commitment),
			round_commitments,
			challenges,
		)
	}

	/// Constructs a query verifier for a batch of committed input oracles.
	///
	/// The input oracles share the Reed-Solomon code but may have differing batch sizes; they are
	/// reduced into a single first-round FRI oracle. The commitments must be supplied in the same
	/// order as [`FRIParams::input_oracles`].
	///
	/// ## Preconditions
	///
	/// * `codeword_commitments.len()` must equal `params.input_oracles().len()`.
	/// * `round_commitments.len()` must equal `params.n_oracles()`.
	/// * `challenges.len()` must equal `params.n_fold_rounds()`.
	/// * Each input oracle's dimension (`log_msg_len - log_batch_size`) must be at most
	///   `params.rs_code().log_dim()`.
	pub fn new_batch(
		params: &'a FRIParams<F>,
		codeword_commitments: &[C],
		round_commitments: &[C],
		challenges: &'a [E],
	) -> Self {
		assert_eq!(
			codeword_commitments.len(),
			params.input_oracles().len(),
			"precondition: codeword_commitments.len() must equal params.input_oracles().len()"
		);
		assert_eq!(
			round_commitments.len(),
			params.n_oracles(),
			"precondition: round_commitments.len() must equal params.n_oracles()"
		);
		assert_eq!(
			challenges.len(),
			params.n_fold_rounds(),
			"precondition: challenges.len() must equal params.n_fold_rounds()"
		);

		// Each input oracle's Reed-Solomon dimension (`log_dim - log_lift`) must not exceed the
		// first-round (reduced) code dimension; smaller oracles are lifted (padded) to it. This
		// holds whenever `log_lift <= log_dim`, so assert it here rather than trusting the
		// caller.
		let log_dim = params.rs_code().log_dim();
		for spec in params.input_oracles() {
			assert!(
				spec.log_lift <= log_dim,
				"precondition: input oracle dimension must not exceed the reduced code dimension"
			);
		}

		// A verification is where the query count and the codeword width stop being numbers and
		// start being audits, so both are checked here rather than at parameter construction —
		// which WHIR's size estimation and its saturating budgets also walk without ever drawing
		// a query.
		//
		// Zero queries is a verifier that checks nothing and accepts everything.
		assert!(
			params.n_test_queries() > 0,
			"precondition: a FRI verification must draw at least one test query"
		);
		// Query indices are sampled with `sample_bits`, which consumes four stream bytes and so
		// yields at most 32 bits — on the native side and in circuit alike, by construction. A
		// codeword wider than 2^32 would therefore have every query confined to its low 2^32
		// positions, the rest never audited, and NOTHING would object: the two sides agree on the
		// truncated index, so no test and no verifier notices. Refuse to verify instead.
		assert!(
			params.rs_code().log_len() <= u32::BITS as usize,
			"query indices are sampled at 32 bits, so a codeword of 2^{} would leave most of it \
			 unaudited",
			params.rs_code().log_len(),
		);

		// The committed codeword's Merkle tree has one coset per leaf, so its depth is the number
		// of index bits.
		let index_bits = params.index_bits();
		// The first fold consumes `log_batch_size()` challenges, ordered `[early ++ outer ++
		// later]`: `max_early` early within-oracle batch challenges, then `log_n_oracles` outer
		// challenges (batching the oracles together), then `max_later` later within-oracle batch
		// challenges. Oracle `i` folds its interleaving with `early_window ++ later_window`, the
		// suffixes of the early and later groups of lengths `log_early_batch_size_i` and
		// `log_later_batch_size_i`.
		let max_early = params
			.input_oracles()
			.iter()
			.map(|spec| spec.log_early_batch_size)
			.max()
			.expect("input_oracles is non-empty as an invariant");
		let max_later = params
			.input_oracles()
			.iter()
			.map(|spec| spec.log_later_batch_size)
			.max()
			.expect("input_oracles is non-empty as an invariant");
		let log_n_oracles = log2_ceil_usize(params.input_oracles().len());
		let early_challenges = &challenges[..max_early];
		let outer_challenges = challenges[max_early..max_early + log_n_oracles].to_vec();
		let later_challenges = &challenges[max_early + log_n_oracles..params.log_batch_size()];
		let codeword_sub_oracles = iter::zip(codeword_commitments, params.input_oracles())
			.map(|(commitment, spec)| {
				// The oracle is lifted to the common first-round length (`index_bits`) by
				// duplicating each entry `2^log_lift` times.
				let early_window = &early_challenges[max_early - spec.log_early_batch_size..];
				let later_window = &later_challenges[max_later - spec.log_later_batch_size..];
				let fold_challenges: Vec<E> =
					early_window.iter().chain(later_window).cloned().collect();
				BrakedownOracle::new(fold_challenges, commitment.clone(), spec.log_lift)
			})
			.collect();
		let codeword_oracle = BatchBrakedownOracle::new(codeword_sub_oracles, outer_challenges);

		// All FRI reductions fold cosets of the same Reed–Solomon codeword domain, so they share a
		// single domain context.
		// `ReedSolomonCode` fixes the evaluation domain as the Gao-Mateer basis of its length, so
		// the verifier rebuilds it from the code's shape rather than being told which basis the
		// prover used.
		let domain_context = GaoMateerOnTheFly::generate(params.rs_code().log_len());
		let mut fri_oracles = Vec::with_capacity(params.fold_arities().len());
		let mut depth = index_bits;
		let mut fold_round = params.log_batch_size();
		for (round_commitment, &arity) in iter::zip(round_commitments, params.fold_arities()) {
			depth -= arity;
			fri_oracles.push(FRIOracle::new(
				challenges[fold_round..fold_round + arity].to_vec(),
				round_commitment.clone(),
				depth,
				domain_context.clone(),
			));
			fold_round += arity;
		}

		let final_challenges = &challenges[fold_round..];
		let terminal_commitment = round_commitments
			.last()
			.expect("round_commitments is non-empty as an invariant")
			.clone();

		Self {
			params,
			terminal_commitment,
			final_challenges,
			codeword_oracle,
			fri_oracles,
		}
	}

	/// Number of oracles sent during the fold rounds.
	pub const fn n_oracles(&self) -> usize {
		self.params.n_oracles()
	}

	pub fn verify<Channel>(&self, channel: &mut Channel) -> Result<E, Error>
	where
		Channel: MerkleIPVerifierChannel<F, Commitment = C, Elem = E>,
	{
		// Sample all query indices up front to facilitate batched Merkle openings.
		let mut indices = repeat_with(|| channel.sample_bits(self.params.index_bits()))
			.take(self.params.n_test_queries())
			.collect::<Vec<_>>();

		// Open and reduce the queries through each oracle in turn, receiving the per-oracle
		// batched openings over the channel.
		let mut claims = self.codeword_oracle.open_queries(&indices, channel)?;
		for (oracle, &arity) in self.fri_oracles.iter().zip(self.params.fold_arities()) {
			claims = oracle.reduce_queries(&indices, &claims, channel)?;
			indices = indices
				.into_iter()
				.map(|index| index >> arity as u32)
				.collect();
		}

		// Check the fully-reduced queries against the terminal codeword sent in full.
		self.verify_terminal_queries(&claims, &indices, channel)
	}

	/// Verifies the terminal codeword the prover sends in full at the end of the query phase.
	///
	/// Receives the terminal codeword over the channel, checked against its commitment, then
	/// checks that the fully-reduced query `claims` match it at the queried `indices`. Finally it
	/// folds each coset of the terminal codeword and checks they are equal, i.e. that it is a
	/// repetition codeword of the claimed low degree, and returns the fully-folded message value.
	fn verify_terminal_queries<Channel>(
		&self,
		claims: &[E],
		indices: &[Channel::Word],
		channel: &mut Channel,
	) -> Result<E, Error>
	where
		Channel: MerkleIPVerifierChannel<F, Commitment = C, Elem = E>,
	{
		let n_final_challenges = self.params.n_final_challenges();
		let log_inv_rate = self.params.rs_code().log_inv_rate();

		let terminate_codeword = channel.recv_committed_vector(&self.terminal_commitment)?;

		// Check the fully-reduced claims against the terminal codeword the verifier holds in full.
		iter::zip(claims, indices).try_for_each(|(claim, index)| {
			let entry = channel.select(&terminate_codeword, index);
			channel.assert_zero(claim.clone() - entry)
		})?;

		// Fold each coset of the terminal codeword and check that the folds are all equal, i.e.
		// that the codeword has the claimed low degree.
		let domain_context = GaoMateerOnTheFly::generate(self.params.rs_code().log_len());
		let log_len = n_final_challenges + log_inv_rate;
		let repetition_codeword = terminate_codeword
			.chunks(1 << n_final_challenges)
			.enumerate()
			.map(|(coset_index, coset)| {
				// The coset index is fixed by the protocol here rather than sampled, so it is
				// lifted from a concrete word.
				let coset_index = Channel::Word::from(Word::from_u64(coset_index as u64));
				fold_coset(
					&domain_context,
					log_len,
					&coset_index,
					self.final_challenges,
					coset.to_vec(),
					channel,
				)
			})
			.collect::<Vec<_>>();

		let final_value = repetition_codeword[0].clone();

		// Check that the fully-folded purported codeword is a repetition codeword.
		repetition_codeword[1..]
			.iter()
			.try_for_each(|entry| channel.assert_zero(entry.clone() - final_value.clone()))?;

		Ok(final_value)
	}
}

#[cfg(test)]
mod tests {
	use binius_field::Ghash128b as B128;
	use binius_math::reed_solomon::ReedSolomonCode;

	use super::*;
	use crate::fri::common::CodewordSpec;

	/// Parameters over a `2^(log_dim + log_inv_rate)` codeword: one oracle, no folds.
	///
	/// Nothing here allocates at the codeword's size — a `ReedSolomonCode` is two integers and a
	/// marker, and the verifier is built from the shape alone — so an absurd width costs nothing
	/// to ask for, which is what makes the guard below testable at all.
	fn params(log_dim: usize, log_inv_rate: usize, n_test_queries: usize) -> FRIParams<B128> {
		FRIParams::new_batch(
			ReedSolomonCode::new(log_dim, log_inv_rate),
			vec![CodewordSpec {
				log_lift: 0,
				log_early_batch_size: 0,
				log_later_batch_size: 0,
			}],
			vec![],
			n_test_queries,
		)
	}

	/// Builds a query verifier over `params`, satisfying every earlier precondition so the
	/// assertion under test is the one that fires.
	fn build(params: &FRIParams<B128>) {
		let challenges = vec![B128::default(); params.n_fold_rounds()];
		let round_commitments = vec![(); params.n_oracles()];
		FRIQueryVerifier::<B128, B128, ()>::new_batch(
			params,
			&[()],
			&round_commitments,
			&challenges,
		);
	}

	/// A codeword wider than the sampled index is refused.
	///
	/// This is the one failure in the file that nothing else could catch. `sample_bits` yields at
	/// most 32 bits, so past `2^32` every query lands in the codeword's low half and the rest is
	/// never audited — and both sides agree on the truncated index, so no transcript mismatch, no
	/// verification failure, and no other test objects. The guard is the only thing standing
	/// between that and a verifier reporting success over an unaudited codeword.
	#[test]
	#[should_panic(expected = "would leave most of it unaudited")]
	fn a_codeword_wider_than_the_sampled_index_is_refused() {
		build(&params(32, 1, 10));
	}

	/// The widest codeword the index can address is accepted, so the guard bounds rather than
	/// forbids. Without this the assertion above would also pass if the guard rejected everything.
	#[test]
	fn the_widest_codeword_the_index_can_address_is_accepted() {
		let params = params(31, 1, 10);
		assert_eq!(params.rs_code().log_len(), u32::BITS as usize, "the boundary itself");
		build(&params);
	}

	/// Zero test queries is a verifier that checks nothing and accepts everything.
	///
	/// Guarded here rather than at parameter construction, because WHIR's size estimation walks
	/// the same parameters with a saturating query budget and never draws a query.
	#[test]
	#[should_panic(expected = "must draw at least one test query")]
	fn a_verification_with_no_test_queries_is_refused() {
		build(&params(4, 1, 0));
	}
}
