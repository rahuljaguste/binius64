// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use std::marker::PhantomData;

use binius_core::{constraint_system::ConstraintSystem, word::Word};
use binius_field::{AESTowerField8b as B8, BinaryField, ExtensionField, FieldOps, PackedField};
use binius_hash::binary_merkle_tree::HashSuite;
pub use binius_iop::fri::{SECURITY_BITS, SECURITY_BITS_WIDE};
use binius_iop::{
	basefold::compiler::BaseFoldVerifierCompiler,
	channel::{
		IOPVerifierChannel, OracleLinearRelation, OracleSpec, oracle_setup::OracleSetupChannel,
	},
};
use binius_ip::channel::IPVerifierChannel;
use binius_math::{
	BinarySubspace, inner_product::inner_product_scalars, univariate::lagrange_evals_scalars,
};
use binius_transcript::{VerifierTranscript, fiat_shamir::Challenger};
use binius_utils::DeserializeBytes;
use digest::Output;
use itertools::chain;

use super::error::Error;
use crate::{
	config::{
		B1, LOG_WORDS_PER_ELEM, PROVER_SMALL_FIELD_ZEROCHECK_CHALLENGES, log_words_per_elem,
		pack_words_into_elem,
	},
	fri::{ConstantArityStrategy, FRIParams, calculate_n_test_queries},
	merkle_tree::BinaryMerkleTreeScheme,
	protocols::{
		binmul::{BinMulOutput, verify as verify_binmul_reduction},
		bitand::{AndCheckOutput, verify_with_channel},
		intmul::{IntMulOutput, verify as verify_intmul_reduction},
		shift::{self, OperatorData},
		zero,
	},
	ring_switch,
};

/// IOP verifier for a particular constraint system.
///
/// This struct encapsulates the constraint system, providing the core verification logic
/// independent of the specific IOP compilation strategy. Most users should use [`Verifier`]
/// instead, which wraps this with a BaseFold compiler.
#[derive(Debug, Clone)]
pub struct IOPVerifier {
	constraint_system: ConstraintSystem,
	log_public_words: usize,
}

impl IOPVerifier {
	/// Constructs an IOP verifier for a constraint system.
	///
	/// The constraint system must already be validated via [`ConstraintSystem::validate`].
	pub const fn new(constraint_system: ConstraintSystem, log_public_words: usize) -> Self {
		Self {
			constraint_system,
			log_public_words,
		}
	}

	/// Returns the constraint system.
	pub const fn constraint_system(&self) -> &ConstraintSystem {
		&self.constraint_system
	}

	/// Consumes the IOP verifier and returns the inner constraint system.
	pub fn into_constraint_system(self) -> ConstraintSystem {
		self.constraint_system
	}

	/// Returns log2 of the number of public constants and input/output words.
	pub const fn log_public_words(&self) -> usize {
		self.log_public_words
	}

	/// Returns log2 of the number of field elements in the packed trace.
	///
	/// The trace oracle commits only the witness's hidden segment, padded to the segment
	/// length; the public segment is a verifier-known polynomial.
	pub const fn log_witness_elems(&self) -> usize {
		let log_witness_words = self.constraint_system.log_witness_words();
		log_witness_words - LOG_WORDS_PER_ELEM
	}

	/// Returns log2 of the number of words in the committed trace.
	pub const fn log_witness_words(&self) -> usize {
		self.log_witness_elems() + LOG_WORDS_PER_ELEM
	}

	/// Returns log2 of the committed trace's element count when the trace is packed into `F`.
	///
	/// [`Self::log_witness_elems`] answers the same question for `B128` only. Every site that
	/// depends on the challenge field must use this one, or the prover and verifier disagree on
	/// the oracle length.
	pub const fn log_witness_elems_for<F: BinaryField>(&self) -> usize {
		self.constraint_system.log_witness_words() - log_words_per_elem::<F>()
	}

	/// Returns the oracle specs for the IOP channel.
	///
	/// These describe the oracles (the witness) that the prover commits to.
	///
	/// `is_zk` is the protocol-level zero-knowledge flag: in a ZK proof the witness oracle is
	/// masked, in a transparent proof it is not. The flag is taken per call so that a non-ZK
	/// oracle can still participate in a ZK protocol (e.g. indexed relation openings).
	///
	/// The specs are derived by running [`Self::verify`] against an [`OracleSetupChannel`], which
	/// records each oracle received (via `recv_oracle`) without performing any real verification.
	/// This keeps the spec sequence automatically in lockstep with the `recv_oracle` calls in
	/// `verify`, rather than duplicating it here.
	///
	/// The specs depend on the challenge field `F`, since the trace is packed into `F` elements.
	pub fn oracle_specs<F>(&self, is_zk: bool) -> Vec<OracleSpec>
	where
		F: BinaryField + From<B8> + PackedField<Scalar = F> + ExtensionField<B1>,
	{
		let mut channel = OracleSetupChannel::new(is_zk);
		let public = vec![Word::ZERO; 1 << self.log_public_words()];
		// The result is discarded: the setup channel performs no real verification (all `recv_*`
		// return zero, `assert_zero` is a no-op), so we only read back the recorded oracle specs.
		let _ = self.verify::<F, _>(&public, &mut channel);
		channel.into_oracle_specs()
	}

	/// Verifies a proof using an IOP channel.
	///
	/// This is the core verification logic, independent of the specific IOP compilation strategy.
	/// For most users, [`Verifier::verify`] is the simpler interface.
	pub fn verify<F, Channel>(&self, public: &[Word], channel: &mut Channel) -> Result<(), Error>
	where
		F: BinaryField + From<B8> + PackedField<Scalar = F> + ExtensionField<B1>,
		Channel: IOPVerifierChannel<F>,
		Channel::Elem: FieldOps<Scalar = F> + From<F>,
	{
		// Check that the public input length is correct
		if public.len() != 1 << self.log_public_words() {
			return Err(Error::IncorrectPublicInputLength {
				expected: 1 << self.log_public_words(),
				actual: public.len(),
			});
		}

		// Verifier observes the public input (includes it in Fiat-Shamir).
		channel.observe_many(&encode_public::<F>(public));

		let _verify_guard =
			tracing::info_span!("Verify", operation = "verify", perfetto_category = "operation")
				.entered();

		let subfield_subspace = BinarySubspace::<B8>::default().isomorphic();
		let extended_subspace = subfield_subspace.reduce_dim(Word::LOG_BITS + 1);
		let domain_subspace = extended_subspace.reduce_dim(Word::LOG_BITS);

		// Receive the trace oracle commitment via channel. The trace is the witness, so it is
		// witness-dependent (masked in a ZK proof).
		// The trace is packed into `F` elements, so the committed element count depends on the
		// challenge field's width, not on the B128-derived `LOG_WORDS_PER_ELEM`.
		let trace_oracle = channel.recv_oracle(self.log_witness_elems_for::<F>(), true)?;

		// SOUNDNESS: the IntMul reduction must run *before* the BitAnd reduction. The BitAnd
		// reduction samples the univariate challenge `r_zhat_prime` (the `channel.sample()` in
		// `bitand::verify_with_channel`), and the IntMul per-bit `a`/`b`/`c_lo`/`c_hi` evaluations
		// are collapsed at that point via the Lagrange weights `l_tilde(r_zhat_prime)` below. Those
		// evaluations are bound to the transcript while the IntMul reduction runs, so they must be
		// committed *before* `r_zhat_prime` is drawn; otherwise a malicious prover could choose
		// them adaptively as a function of `r_zhat_prime` and satisfy the collapsed claim without
		// a valid witness. Do not reorder these two reductions, and keep the same order in
		// `prover::prove`.
		//
		// [phase] Verify IntMul Reduction - multiplication constraint verification
		//
		// Skipped (no transcript reads) when the constraint system has no IMUL constraints,
		// mirroring the prover's identical guard so the transcript stays in sync.
		let intmul_output =
			if let Some(log_n_constraints) = self.constraint_system.log_imul_constraints() {
				let intmul_guard = tracing::info_span!(
					"[phase] Verify IntMul Reduction",
					phase = "verify_intmul_reduction",
					perfetto_category = "phase",
					n_constraints = self.constraint_system.n_imul_constraints()
				)
				.entered();
				let intmul_output = verify_intmul_reduction::<F, _>(log_n_constraints, channel)?;
				drop(intmul_guard);
				Some(intmul_output)
			} else {
				None
			};

		// [phase] Verify BinMul Reduction - GHASH-field multiplication constraint verification
		//
		// Runs immediately after the IntMul reduction and before BitAnd, so the transcript stays in
		// sync with the prover. Skipped (no transcript reads) when there are no BMUL constraints,
		// mirroring the prover's identical guard. The per-bit operand evaluations are collapsed
		// below with the shared `r_zhat_prime` challenge that BitAnd draws.
		let binmul_output =
			if let Some(log_n_constraints) = self.constraint_system.log_bmul_constraints() {
				let binmul_guard = tracing::info_span!(
					"[phase] Verify BinMul Reduction",
					phase = "verify_binmul_reduction",
					perfetto_category = "phase",
					n_constraints = self.constraint_system.n_bmul_constraints()
				)
				.entered();
				let binmul_output = verify_binmul_reduction::<F, _>(log_n_constraints, channel)?;
				drop(binmul_guard);
				Some(binmul_output)
			} else {
				None
			};

		// [phase] Verify BitAnd Reduction - AND constraint verification
		let bitand_guard = tracing::info_span!(
			"[phase] Verify BitAnd Reduction",
			phase = "verify_bitand_reduction",
			perfetto_category = "phase",
			n_constraints = self.constraint_system.n_and_constraints()
		)
		.entered();
		// The BitAnd reduction has no skip branch: an empty AND set still reduces, over the single
		// all-zero padding row, so `None` is zero variables here.
		let log_n_and = self.constraint_system.log_and_constraints().unwrap_or(0);
		let (r_zhat_prime, bitand_claim) = {
			let AndCheckOutput {
				a_eval,
				b_eval,
				c_eval,
				z_challenge,
				eval_point,
			} = verify_bitand_reduction(log_n_and, &extended_subspace, channel)?;
			(z_challenge, OperatorData::new(eval_point, [a_eval, b_eval, c_eval]))
		};
		drop(bitand_guard);

		// Build `OperatorData` for IntMul. The univariate challenge `r_zhat_prime` is
		// shared with BitAnd (computed above) — sharing it improves prover
		// ShiftReduction perf and lets the verifier compute `h_op_evals` once for both
		// operations in `shift::check_eval`. When IntMul was skipped, synthesize a zero claim
		// (four zero evals at an empty point); it contributes zero to the shift reduction, whose
		// monster evaluation iterates the (empty) IMUL constraints.
		let intmul_claim = match intmul_output {
			Some(IntMulOutput {
				a_evals,
				b_evals,
				c_lo_evals,
				c_hi_evals,
				eval_point,
			}) => {
				let l_tilde = lagrange_evals_scalars(&domain_subspace, &r_zhat_prime);
				let make_final_claim =
					|evals| inner_product_scalars(evals, l_tilde.iter().cloned());
				OperatorData::new(
					eval_point,
					[
						make_final_claim(a_evals),
						make_final_claim(b_evals),
						make_final_claim(c_lo_evals),
						make_final_claim(c_hi_evals),
					],
				)
			}
			None => OperatorData::new(Vec::new(), std::array::from_fn(|_| Channel::Elem::zero())),
		};

		// Build `OperatorData` for BinMul. It shares the univariate challenge `r_zhat_prime` with
		// BitAnd and IntMul (computed above), and its six per-bit operand columns are collapsed
		// identically to IntMul. When BinMul was skipped, synthesize a zero claim (six zero evals
		// at an empty point); it contributes zero to the shift reduction, whose monster
		// evaluation iterates the (empty) BMUL constraints.
		let binmul_claim = match binmul_output {
			Some(BinMulOutput {
				eval_point,
				a_lo_evals,
				a_hi_evals,
				b_lo_evals,
				b_hi_evals,
				c_lo_evals,
				c_hi_evals,
			}) => {
				let l_tilde = lagrange_evals_scalars(&domain_subspace, &r_zhat_prime);
				let make_final_claim =
					|evals| inner_product_scalars(evals, l_tilde.iter().cloned());
				OperatorData::new(
					eval_point,
					[
						make_final_claim(a_lo_evals),
						make_final_claim(a_hi_evals),
						make_final_claim(b_lo_evals),
						make_final_claim(b_hi_evals),
						make_final_claim(c_lo_evals),
						make_final_claim(c_hi_evals),
					],
				)
			}
			None => OperatorData::new(Vec::new(), std::array::from_fn(|_| Channel::Elem::zero())),
		};

		// [phase] Verify Zero Reduction - linear constraint verification
		//
		// The reduction reads nothing from the transcript and runs no sumcheck: a ZERO constraint
		// is linear, so its oblong multilinearization vanishing at one unpredictable point
		// certifies it. The point is the one the BitAnd sumcheck just output, extended when the
		// ZERO set has more rows; the prover draws the same extension at the same place. Like
		// BitAnd, an empty ZERO set still reduces, over the single all-zero padding row.
		let log_n_zero = self.constraint_system.log_zero_constraints().unwrap_or(0);
		let zero_point =
			zero::reduction_point(&bitand_claim.r_x_prime, log_n_zero, || channel.sample());
		let zero_claim = OperatorData::new(zero_point, [Channel::Elem::zero()]);

		// [phase] Verify Shift Reduction - shift operations and constraint validation
		let constraint_guard = tracing::info_span!(
			"[phase] Verify Shift Reduction",
			phase = "verify_shift_reduction",
			perfetto_category = "phase"
		)
		.entered();
		let shift_output = shift::verify(
			self.constraint_system(),
			&zero_claim,
			&bitand_claim,
			&intmul_claim,
			&binmul_claim,
			channel,
		)?;
		drop(constraint_guard);

		// [phase] Verify Public Input - public input verification
		let public_guard = tracing::info_span!(
			"[phase] Verify Public Input",
			phase = "verify_public_input",
			perfetto_category = "phase"
		)
		.entered();
		shift::check_eval(
			self.constraint_system(),
			public,
			&zero_claim,
			&bitand_claim,
			&intmul_claim,
			&binmul_claim,
			&domain_subspace,
			r_zhat_prime,
			&shift_output,
			channel,
		)?;
		drop(public_guard);

		// [phase] Ring-Switching + Verify PCS Opening
		let pcs_guard = tracing::info_span!(
			"[phase] Verify PCS Opening",
			phase = "verify_pcs_opening",
			perfetto_category = "phase"
		)
		.entered();

		// Ring-switching verification of the witness claim.
		let eval_point = [shift_output.r_j(), shift_output.r_y()].concat();
		let ring_switch::RingSwitchVerifyOutput {
			eq_r_double_prime,
			sumcheck_claim,
		} = ring_switch::verify(shift_output.witness_eval().clone(), &eval_point, channel)?;

		let log_packing = <F as ExtensionField<B1>>::LOG_DEGREE;
		let eval_point_high = eval_point[log_packing..].to_vec();

		let transparent = Box::new(move |point: &[Channel::Elem]| {
			ring_switch::eval_rs_eq(&eval_point_high, point, eq_r_double_prime.as_ref())
		});

		// Verify oracle relations (runs BaseFold internally and verifies the product check). The
		// intmul pushforward relation, when the IntMul reduction ran, was already queued inside
		// phase 5.
		channel.verify_oracle_relations([OracleLinearRelation {
			oracle: trace_oracle,
			transparent,
			claim: sumcheck_claim,
		}])?;

		drop(pcs_guard);

		Ok(())
	}
}

/// Struct for verifying instances of a particular constraint system.
///
/// The [`Self::setup`] constructor determines public parameters for proving instances of the given
/// constraint system. Then [`Self::verify`] is called one or more times with individual instances.
#[derive(Clone)]
pub struct Verifier<F: BinaryField, H: HashSuite> {
	iop_verifier: IOPVerifier,
	iop_compiler: BaseFoldVerifierCompiler<F>,
	/// The verifier creates its Merkle transcript channels with the hash suite `H`.
	_hash_marker: PhantomData<H>,
}

impl<F, H> Verifier<F, H>
where
	F: BinaryField + From<B8> + PackedField<Scalar = F> + ExtensionField<B1>,
	H: HashSuite,
	Output<H::LeafHash>: DeserializeBytes,
{
	/// Constructs a verifier for a constraint system.
	///
	/// See [`Verifier`] struct documentation for details.
	pub fn setup(constraint_system: ConstraintSystem, log_inv_rate: usize) -> Result<Self, Error> {
		Self::setup_with_security_bits(constraint_system, log_inv_rate, SECURITY_BITS)
	}

	/// Constructs a verifier with an explicit FRI query-phase target.
	///
	/// [`Self::setup`] uses [`SECURITY_BITS`], which is sized for the `B128` + SHA-256
	/// configuration. A configuration that lifts both the field and hash terms — GF(2^256)
	/// challenges with SHA-512 commitments — should pass [`SECURITY_BITS_WIDE`] instead, or the
	/// query phase remains the binding term.
	pub fn setup_with_security_bits(
		constraint_system: ConstraintSystem,
		log_inv_rate: usize,
		security_bits: usize,
	) -> Result<Self, Error> {
		constraint_system.validate()?;

		// A precondition on the caller, not something `validate` establishes: it only guarantees
		// `MIN_WORDS_PER_SEGMENT` (2) words, which is a full 128-bit element but half a 256-bit
		// one. Unlike `ZKVerifier` this type has no `DeserializeBytes` impl, so its parameters
		// never arrive over the wire and an assert is the right tool. Were one added, it would
		// need the boundary check that `ZKVerifier::from_untrusted_parts` performs.
		let log_public_words = constraint_system.log_public_words();
		assert!(log_public_words >= log_words_per_elem::<F>());

		let iop_verifier = IOPVerifier::new(constraint_system, log_public_words);

		let log_witness_elems = iop_verifier.log_witness_elems_for::<F>();
		// A plain `Verifier` produces a transparent (non-ZK) proof, so the witness oracle is not
		// masked.
		let oracle_specs = iop_verifier.oracle_specs::<F>(false);

		let log_code_len = log_witness_elems + log_inv_rate;
		let merkle_scheme = BinaryMerkleTreeScheme::<F, H>::new();
		let fri_arity =
			ConstantArityStrategy::with_optimal_arity::<F, _>(&merkle_scheme, log_code_len).arity;

		let n_test_queries = calculate_n_test_queries(security_bits, log_inv_rate);

		let iop_compiler = BaseFoldVerifierCompiler::new(
			&merkle_scheme,
			oracle_specs,
			log_inv_rate,
			n_test_queries,
			&ConstantArityStrategy::new(fri_arity),
		);

		Ok(Self {
			iop_verifier,
			iop_compiler,
			_hash_marker: PhantomData,
		})
	}

	/// Returns a reference to the IOP verifier.
	pub const fn iop_verifier(&self) -> &IOPVerifier {
		&self.iop_verifier
	}

	/// Consumes the verifier and returns the inner IOP verifier.
	pub fn into_iop_verifier(self) -> IOPVerifier {
		self.iop_verifier
	}

	/// Returns log2 of the number of words in the witness.
	pub const fn log_witness_words(&self) -> usize {
		self.iop_verifier.log_witness_words()
	}

	/// Returns log2 of the number of field elements in the packed trace.
	///
	/// The trace is packed into `F`, so this forwards to
	/// [`IOPVerifier::log_witness_elems_for`] rather than to the `B128`-only
	/// [`IOPVerifier::log_witness_elems`] — at `F = GhashSq256b` the two differ by one.
	pub const fn log_witness_elems(&self) -> usize {
		self.iop_verifier.log_witness_elems_for::<F>()
	}

	/// Returns the constraint system.
	pub const fn constraint_system(&self) -> &ConstraintSystem {
		self.iop_verifier.constraint_system()
	}

	/// Returns the chosen FRI parameters.
	pub const fn fri_params(&self) -> &FRIParams<F> {
		self.iop_compiler.fri_params()
	}

	/// Returns log2 of the number of public constants and input/output words.
	pub const fn log_public_words(&self) -> usize {
		self.iop_verifier.log_public_words()
	}

	/// Returns the IOP compiler for creating verifier channels.
	pub const fn iop_compiler(&self) -> &BaseFoldVerifierCompiler<F> {
		&self.iop_compiler
	}

	pub fn verify<Challenger_: Challenger>(
		&self,
		public: &[Word],
		transcript: &mut VerifierTranscript<Challenger_>,
	) -> Result<(), Error> {
		let cs = self.iop_verifier.constraint_system();

		let _verify_scope = tracing::info_span!(
			"Verify",
			n_hidden_words = cs.n_hidden_words(),
			n_bitand = cs.and_constraints.len(),
			n_intmul = cs.imul_constraints.len(),
		)
		.entered();

		// Create channel, delegate to IOPVerifier::verify, then finish it. Scoped so the channel's
		// borrow of the transcript ends before the consumed-in-full check below.
		{
			let mut channel = self
				.iop_compiler
				.create_channel_from_transcript::<H, Challenger_, _>(&mut *transcript);
			self.iop_verifier.verify::<F, _>(public, &mut channel)?;
			channel.finish()?;
		}

		// SOUNDNESS: reject a proof the verifier did not fully consume. Trailing bytes never enter
		// the Fiat-Shamir state, so without this two distinct byte strings verify against the same
		// statement — and a verifier that stopped early would look identical to one that passed.
		let unread = transcript.unread_len();
		if unread != 0 {
			return Err(binius_transcript::Error::TranscriptNotEmpty { remaining: unread }.into());
		}
		Ok(())
	}
}

/// Verifies the batched BitAnd check: `A & B == C` on every row.
///
/// This is the univariate-skip zerocheck of `A(Z, X) * B(Z, X) - C(Z, X) == 0` for all rows
/// `(Z, X)`, where `Z` is the bit index within a 64-bit word and `X` is the row index.
///
/// # Arguments
///
/// - `log_constraint_count`: base-2 logarithm of the row count — the operand column length, which
///   the prover zero-pads up to a power of two. The single-instance verifier passes `ceil(log2(n))`
///   for `n` AND constraints; the batched M4 verifier adds its log instance count, since one row
///   there is an (instance, constraint) pair.
/// - `eval_domain`: the univariate-skip domain, one dimension above the 64-bit word, already lifted
///   to `F`. The caller passes it so it matches the shift reduction's domain by construction.
/// - `channel`: the verifier channel that reads messages and redraws Fiat-Shamir challenges.
///
/// # Errors
///
/// Returns an error if any sumcheck round message or the final consistency check fails.
pub fn verify_bitand_reduction<F, C>(
	log_constraint_count: usize,
	eval_domain: &BinarySubspace<F>,
	channel: &mut C,
) -> Result<AndCheckOutput<C::Elem>, Error>
where
	F: BinaryField + From<B8>,
	C: IPVerifierChannel<F>,
	// Used to make deterministic basis challenges symbolic
	C::Elem: From<F>,
{
	let small_field_zerocheck_challenges = PROVER_SMALL_FIELD_ZEROCHECK_CHALLENGES
		.into_iter()
		.take(log_constraint_count)
		.map(|b8_val| C::Elem::from(F::from(b8_val)))
		.collect::<Vec<_>>();

	let big_field_zerocheck_challenges =
		channel.sample_many(log_constraint_count - small_field_zerocheck_challenges.len());

	let zerocheck_challenges =
		chain!(small_field_zerocheck_challenges, big_field_zerocheck_challenges)
			.collect::<Vec<_>>();
	verify_with_channel(&zerocheck_challenges, channel, eval_domain)
}

/// Encode public input words as `F` elements, for compliance with the IOP interface.
///
/// Words are packed little-endian into each element: word `k` of a chunk occupies bits
/// `[64k, 64k+64)` of the element's `BinaryField1b` basis expansion. At `F = B128` this packs two
/// words per element and reproduces the `(w1 << 64) | w0` layout; a wider `F` packs
/// proportionally more.
fn encode_public<F>(public: &[Word]) -> Vec<F>
where
	F: BinaryField + ExtensionField<B1>,
{
	let words_per_elem = 1 << log_words_per_elem::<F>();
	assert!(
		public.len().is_multiple_of(words_per_elem),
		"ValueVecLayout ensures the public section is a multiple of the words per element"
	);
	public
		.chunks(words_per_elem)
		.map(pack_words_into_elem::<F>)
		.collect()
}

#[cfg(test)]
mod tests {
	use super::*;
	// Only the regression test pins a concrete field; the module itself is field-generic.
	use crate::config::B128;

	/// [`encode_public`] was rewritten from a `u128` bit-packing into a `BinaryField1b` basis
	/// expansion so it could be generic over the challenge field. At `B128` it must still produce
	/// exactly the old `(w1 << 64) | w0` layout, or every existing proof would break.
	#[test]
	fn encode_public_b128_matches_word_pair_packing() {
		let words: Vec<Word> = (0..8u64)
			.map(|i| Word(0x0123_4567_89AB_CDEFu64 ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
			.collect();

		let (pairs, rest) = words.as_chunks::<2>();
		assert!(rest.is_empty());
		let expected: Vec<B128> = pairs
			.iter()
			.map(|[w0, w1]| B128::new(((w1.as_u64() as u128) << 64) | w0.as_u64() as u128))
			.collect();

		assert_eq!(encode_public::<B128>(&words), expected);
	}
}
