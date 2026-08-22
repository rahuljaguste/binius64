// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use std::{array, iter};

use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment},
	word::Word,
};
use binius_field::{BinaryField, field::FieldOps, util::FieldFn};
use binius_ip::{
	channel::IPVerifierChannel,
	sumcheck::{SumcheckOutput, verify as verify_sumcheck},
};
use binius_math::{
	BinarySubspace,
	line::extrapolate_line,
	multilinear::{
		eq::{
			eq_ind_partial_eval_scalars, eq_ind_zero, eq_one_var, scaled_eq_ind_partial_eval,
			scaled_eq_ind_partial_eval_scalars,
		},
		evaluate::evaluate_inplace_scalars,
	},
	univariate::{evaluate_univariate, lagrange_evals_scalars},
};
use getset::Getters;

use super::{
	BINMUL_ARITY, BITAND_ARITY, INTMUL_ARITY, LOG_SHIFT_COUNT, OperationEvalFn, SHIFT_COUNT,
	SHIFT_LOG_VARS, ShiftScalars, ZERO_ARITY, encode_operation_input, error::Error,
	shift_ind::evaluate_shift_inds,
};

/// Evaluates the bit-level multilinear extension of a word slice at the point `r_j ++ r_y`.
///
/// The multilinear has `Word::LOG_BITS + r_y.len()` variables: the low variables index the
/// bit within a word and the high variables index the word. Words past `words.len()` (up to
/// `2^r_y.len()`) are treated as zero.
///
/// ## Preconditions
///
/// * `r_j` has exactly `Word::LOG_BITS` entries
/// * `words` has at most `2^r_y.len()` entries
pub fn evaluate_words_mle<F, E>(words: &[Word], r_j: &[E], r_y: &[E]) -> E
where
	F: BinaryField,
	E: FieldOps<Scalar = F> + From<F>,
{
	assert_eq!(r_j.len(), Word::LOG_BITS); // precondition
	assert!(words.len() <= 1 << r_y.len()); // precondition

	let r_j_tensor = eq_ind_partial_eval_scalars(r_j);
	let r_y_tensor = eq_ind_partial_eval_scalars(r_y);
	iter::zip(words, r_y_tensor)
		.map(|(word, weight)| {
			let word_eval = (0..Word::BITS)
				.filter(|bit| (word.as_u64() >> bit) & 1 == 1)
				.map(|bit| &r_j_tensor[bit])
				.sum::<E>();
			weight * word_eval
		})
		.sum()
}

/// Verifier data for an operation with the specified arity.
///
/// Contains the challenge points and evaluation claims needed by the verifier.
/// The verifier receives these values during the protocol and uses them to
/// verify the monster multilinear evaluations.
///
/// # Fields
///
/// - `r_x_prime`: multilinear challenge point from the protocol
/// - `evals`: array of evaluation claims, one per operand position
#[derive(Debug, Clone)]
pub struct OperatorData<F, const ARITY: usize> {
	pub r_x_prime: Vec<F>,
	pub evals: [F; ARITY],
}

impl<F: FieldOps, const ARITY: usize> OperatorData<F, ARITY> {
	// Constructs a new operator data instance encoding
	// evaluation claim with multilinear challenge `r_x_prime` and evaluations `evals`
	// (one eval for each operand of the operation).
	pub const fn new(r_x_prime: Vec<F>, evals: [F; ARITY]) -> Self {
		Self { r_x_prime, evals }
	}

	// Batching is scaled by random lambda and therefore this batched
	// evaluation claim can be added to other batched evaluation claims
	// without further random scaling.
	fn batched_eval(&self, lambda: F) -> F {
		let eval = evaluate_univariate(&self.evals, &lambda);
		lambda * eval
	}
}

/// Output of the shift reduction verification protocol.
///
/// Contains all the challenge points, evaluation claims, and random coefficients
/// produced during the shift reduction protocol. These values are used for subsequent
/// verification steps including PCS verification.
#[derive(Debug, Getters)]
pub struct VerifyOutput<F> {
	/// Random coefficient for batching ZERO constraint evaluations.
	zero_lambda: F,
	/// Random coefficient for batching AND constraint evaluations.
	bitand_lambda: F,
	/// Random coefficient for batching IMUL constraint evaluations.
	intmul_lambda: F,
	/// Random coefficient for batching BMUL constraint evaluations.
	binmul_lambda: F,
	/// Challenge point for the witness bit index (length `Word::LOG_BITS`).
	pub r_j: Vec<F>,
	/// Challenge point for the inner shift's amount variables (length `Word::LOG_BITS`).
	pub r_s_inner: Vec<F>,
	/// Challenge point for the inner shift's variant variables (length
	/// `LOG_SHIFT_VARIANT_COUNT`).
	pub r_v_inner: Vec<F>,
	/// Challenge point for the outer shift's amount variables (length `Word::LOG_BITS`).
	pub r_s_outer: Vec<F>,
	/// Challenge point for the outer shift's variant variables (length
	/// `LOG_SHIFT_VARIANT_COUNT`).
	pub r_v_outer: Vec<F>,
	/// Challenge point for the word index variables (length `log_segment_words`).
	pub r_y: Vec<F>,
	/// Challenge point for the bit index of the intermediate word, where the two shift indicators
	/// meet (length `Word::LOG_BITS`).
	pub r_k: Vec<F>,
	/// Challenge point for the output bit index the oblong weights attach to (length
	/// `Word::LOG_BITS`).
	pub r_i: Vec<F>,
	/// Challenge for the witness's segment selector variable.
	pub r_segment: F,
	/// Final evaluation claim from the sumcheck.
	eval: F,
	/// The claimed witness evaluation at the challenge point.
	#[getset(get = "pub")]
	pub witness_eval: F,
}

impl<F> VerifyOutput<F> {
	/// Returns the challenge point for bit index variables.
	///
	/// This corresponds to the first `Word::LOG_BITS` variables
	/// in the witness encoding, indexing individual bits within words.
	pub fn r_j(&self) -> &[F] {
		&self.r_j
	}

	/// Returns the challenge point for word index variables.
	///
	/// This corresponds to `log_word_count` variables indexing
	/// the words in the witness vector.
	pub fn r_y(&self) -> &[F] {
		&self.r_y
	}
}

/// Verifies the shift protocol with a single sumcheck.
///
/// # Protocol Overview
/// 1. **Sampling Phase**: Samples random lambda coefficients for batching bitand, intmul and binmul
///    evaluation claims across operands.
/// 2. **Sumcheck**: Verifies the batched evaluation claim over all `SHIFT_LOG_VARS +
///    log_word_count` variables of the claim, degree 2 in each. A shifted value index names two
///    shifts applied in sequence, and the rounds peel them from the output end inward: the outer
///    shift's variant and amount, then the inner shift's, then the bit position within a word, then
///    the intermediate word's bit index where the two shift indicators meet, then the output bit
///    index, and last the word index — the order the prover's phases need.
/// 3. **Challenge Splitting**: Splits the challenge point into its per-slot shift runs, its three
///    bit-index runs and `r_y`
/// 4. **Monster Multilinear Verification**: Checks that the claim the sumcheck reduced to matches
///    the product of its five factors, for AND constraints (bitand), IMUL constraints (intmul) and
///    BMUL constraints (binmul)
///
/// # Parameters
/// - `constraint_system`: The constraint system containing AND, IMUL and BMUL constraints
/// - `inout`: Which segment holds the inout values, which fixes where the two segments split
/// - `bitand_data`: Operator data for bit multiplication operations
/// - `intmul_data`: Operator data for integer multiplication operations
/// - `binmul_data`: Operator data for GHASH-field multiplication operations
/// - `transcript`: Interactive transcript for challenge sampling and message reading
///
/// # Returns
/// Returns [`VerifyOutput`] containing the final challenges and witness evaluation,
/// or an error if verification fails.
///
/// # Errors
/// - Returns `Error::VerificationFailure` if monster multilinear evaluations don't match expected
///   values
/// - Propagates sumcheck verification errors
pub fn verify<F, C>(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	zero_data: &OperatorData<C::Elem, ZERO_ARITY>,
	bitand_data: &OperatorData<C::Elem, BITAND_ARITY>,
	intmul_data: &OperatorData<C::Elem, INTMUL_ARITY>,
	binmul_data: &OperatorData<C::Elem, BINMUL_ARITY>,
	channel: &mut C,
) -> Result<VerifyOutput<C::Elem>, Error>
where
	F: BinaryField,
	C: IPVerifierChannel<F>,
{
	let zero_lambda = channel.sample();
	let bitand_lambda = channel.sample();
	let intmul_lambda = channel.sample();
	let binmul_lambda = channel.sample();

	let eval = zero_data.batched_eval(zero_lambda.clone())
		+ bitand_data.batched_eval(bitand_lambda.clone())
		+ intmul_data.batched_eval(intmul_lambda.clone())
		+ binmul_data.batched_eval(binmul_lambda.clone());

	// The sumcheck runs over the witness as well: the public segment in the low half-cube and
	// the hidden segment in the high half-cube, selected by the top word-index variable. Each
	// half spans the wider of the two segments, which the prover zero-pads the shorter one up
	// to, so a public segment longer than the hidden one draws the extra word-index challenges.
	let log_word_count = constraint_system.log_segment_words(inout) + 1;

	let SumcheckOutput {
		eval,
		challenges: mut point,
	} = verify_sumcheck(SHIFT_LOG_VARS + log_word_count, 2, eval, channel)?;

	// Reverse the challenges into the evaluation point, whose coordinates then run in increasing
	// order of significance: the word index, the output bit index, the intermediate bit index, the
	// witness bit index, then the inner shift slot and the outer one. The rounds bind them in the
	// opposite order — the outer shift first, the word index last — which is what admits the
	// prover's phases, and which peels the two shifts from the output end inward.
	point.reverse();
	debug_assert_eq!(point.len(), SHIFT_LOG_VARS + log_word_count);
	// Where each run starts, counting up from the word index. `split_off` cuts from the top, so
	// the runs come off in decreasing significance.
	let bit_indices = log_word_count + Word::LOG_BITS * 3;
	let inner_slot = bit_indices + LOG_SHIFT_COUNT;
	let r_v_outer = point.split_off(inner_slot + Word::LOG_BITS);
	let r_s_outer = point.split_off(inner_slot);
	let r_v_inner = point.split_off(bit_indices + Word::LOG_BITS);
	let r_s_inner = point.split_off(bit_indices);
	let r_j = point.split_off(log_word_count + Word::LOG_BITS * 2);
	let r_k = point.split_off(log_word_count + Word::LOG_BITS);
	let r_i = point.split_off(log_word_count);
	let mut r_y = point;
	let r_segment = r_y.pop().expect("log_word_count >= 1");

	let witness_eval = channel.recv_one()?;

	Ok(VerifyOutput {
		zero_lambda,
		bitand_lambda,
		intmul_lambda,
		binmul_lambda,
		r_j,
		r_y,
		r_segment,
		r_s_inner,
		r_v_inner,
		r_s_outer,
		r_v_outer,
		r_k,
		r_i,
		eval,
		witness_eval,
	})
}

/// Validates the evaluation claims from the shift reduction protocol.
///
/// After the shift reduction protocol completes, this function checks that the
/// prover-provided witness evaluation is consistent with the expected values.
/// It reads the wiring multilinear's evaluation from the prover and verifies the final equation
/// relating the witness and monster evaluations.
///
/// # Protocol Details
///
/// The function verifies that:
/// ```text
/// eval = trace_eval * monster_eval
/// ```
///
/// where `monster_eval` is the prover's claimed wiring evaluation — the AND, IMUL and BMUL
/// constraint polynomials summed — scaled by the sumcheck's two bit-index factors, the Lagrange
/// weights and the interpolated shift indicators, both at `r_i`.
///
/// That claim is not checked here. It comes back as a [`WiringEvalClaim`], holding the function
/// that evaluates the wiring multilinear from public-channel-derived values together with the
/// claimed value it must equal, for the caller to discharge however it opens claims.
///
/// `trace_eval` is the witness evaluation reconstructed from its two segments:
/// ```text
/// trace_eval = (1 - r_segment) * public_eval + r_segment * witness_eval
/// ```
///
/// `public_eval` is the public segment over the shift's whole index space — `r_j` over the bit
/// within a word and all of `r_y` over the word — so it already carries the zero-padding above the
/// segment's own length. Tying it to the public values is the caller's job: the caller reads it
/// from the prover and reduces it onto the packed public segment, so a prover that used different
/// public values fails there rather than here.
///
/// # Errors
///
/// - `Error::VerificationFailure` if the evaluation equation doesn't hold
/// - Propagates errors from reading the wiring evaluation off the channel
#[allow(clippy::too_many_arguments)]
pub fn check_eval<'a, F, C>(
	constraint_system: &'a ConstraintSystem,
	inout: InoutSegment,
	public_eval: C::Elem,
	zero_data: &OperatorData<C::Elem, ZERO_ARITY>,
	bitand_data: &OperatorData<C::Elem, BITAND_ARITY>,
	intmul_data: &OperatorData<C::Elem, INTMUL_ARITY>,
	binmul_data: &OperatorData<C::Elem, BINMUL_ARITY>,
	subspace: &BinarySubspace<F>,
	r_zhat_prime: &C::Elem,
	output: &VerifyOutput<C::Elem>,
	channel: &mut C,
) -> Result<WiringEvalClaim<'a, C::Elem>, Error>
where
	F: BinaryField,
	C: IPVerifierChannel<F>,
	C::Elem: FieldOps<Scalar = F> + From<F>,
{
	let VerifyOutput {
		zero_lambda,
		bitand_lambda,
		intmul_lambda,
		binmul_lambda,
		eval,
		r_j,
		r_s_inner,
		r_v_inner,
		r_s_outer,
		r_v_outer,
		r_y,
		r_segment,
		r_k,
		r_i,
		witness_eval,
	} = output;

	// Three of the sumcheck's five factors are the verifier's to evaluate from the bit-index
	// challenges alone: the Lagrange weights of the univariate challenge at `r_i`, and the two
	// shift indicators, one per slot of a term's shift sequence. The indicators chain through the
	// intermediate word — the outer one carries the output bit down to `r_k`, the inner one carries
	// `r_k` down to the witness bit — which is what makes a sequence of two shifts one index entry.
	let l_tilde_eval =
		evaluate_inplace_scalars(lagrange_evals_scalars(subspace, r_zhat_prime), r_i);
	let outer_ind_eval =
		evaluate_inplace_scalars(&mut evaluate_shift_inds(r_i, r_k, r_s_outer)[..], r_v_outer);
	let inner_ind_eval =
		evaluate_inplace_scalars(&mut evaluate_shift_inds(r_k, r_j, r_s_inner)[..], r_v_inner);
	let shift_ind_eval = outer_ind_eval * inner_ind_eval;

	// The wiring multilinear's evaluation comes from the prover, as a claim the verifier could
	// compute for itself. Checking it against the constraint system is left to the caller, which is
	// handed the function that computes it below.
	let wiring_eval = channel.recv_public_claim()?;

	// The three bit-index factors scale every shift scalar of the wiring multilinear; they multiply
	// the claim out here rather than entering the function, which keeps its input free of `r_i` and
	// `r_k`.
	let monster_eval = l_tilde_eval * shift_ind_eval * wiring_eval.clone();

	// The function the caller checks the claim with, and the flat input it reads. Every entry is a
	// public-channel-derived element (`bitand_lambda`, `intmul_lambda`, the operator data's
	// `r_x_prime` vectors, both shift slots' challenges, `r_y`); the constraint system it sums over
	// is fixed.
	let claim = {
		// The lengths this run observed, and the ones a discharger derives from the constraint
		// system alone. They must agree: a delegated claim publishes its point as one flat vector,
		// and the two sides would otherwise read it differently — quietly, since both slicings
		// produce a field element.
		let observed = MonsterEvalLayout {
			zero_r_x_prime_len: zero_data.r_x_prime.len(),
			bitand_r_x_prime_len: bitand_data.r_x_prime.len(),
			intmul_r_x_prime_len: intmul_data.r_x_prime.len(),
			binmul_r_x_prime_len: binmul_data.r_x_prime.len(),
			r_s_len: r_s_inner.len(),
			r_v_len: r_v_inner.len(),
			r_y_len: r_y.len(),
		};
		assert_eq!(
			observed,
			MonsterEvalLayout::for_constraint_system(constraint_system, inout),
			"the wiring point's layout must be a function of the constraint system"
		);
		// One pair of lengths covers both shift slots, so the outer runs must match the inner
		// ones — [`WiringEvalFn`] reads the flat slice on that assumption.
		assert_eq!(r_s_outer.len(), observed.r_s_len);
		assert_eq!(r_v_outer.len(), observed.r_v_len);
		let MonsterEvalLayout {
			zero_r_x_prime_len,
			bitand_r_x_prime_len,
			intmul_r_x_prime_len,
			binmul_r_x_prime_len,
			r_s_len,
			r_v_len,
			r_y_len,
		} = observed;

		let inputs: Vec<C::Elem> = iter::once(zero_lambda.clone())
			.chain(iter::once(bitand_lambda.clone()))
			.chain(iter::once(intmul_lambda.clone()))
			.chain(iter::once(binmul_lambda.clone()))
			.chain(zero_data.r_x_prime.iter().cloned())
			.chain(bitand_data.r_x_prime.iter().cloned())
			.chain(intmul_data.r_x_prime.iter().cloned())
			.chain(binmul_data.r_x_prime.iter().cloned())
			.chain(r_s_inner.iter().cloned())
			.chain(r_v_inner.iter().cloned())
			.chain(r_s_outer.iter().cloned())
			.chain(r_v_outer.iter().cloned())
			.chain(r_y.iter().cloned())
			.chain(iter::once(r_segment.clone()))
			.collect();

		let eval_fn = WiringEvalFn {
			constraint_system,
			inout,
			zero_r_x_prime_len,
			bitand_r_x_prime_len,
			intmul_r_x_prime_len,
			binmul_r_x_prime_len,
			r_s_len,
			r_v_len,
			r_y_len,
		};
		WiringEvalClaim {
			eval_fn,
			inputs,
			claimed: wiring_eval,
		}
	};

	// Reconstruct the witness evaluation from its two segments.
	let trace_eval = extrapolate_line(public_eval, witness_eval.clone(), r_segment.clone());

	// Check if the reconstructed trace value is satisfying.
	//
	// The protocol could compute the committed-half value instead of reading it from the prover.
	// This would require inverting a random element, however, making the protocol incomplete
	// with negligible probability. As a matter of taste, we read the value from the prover.
	let expected_eval = trace_eval * monster_eval;
	channel.assert_zero(expected_eval - eval)?;

	Ok(claim)
}

/// The prover's wiring multilinear evaluation, with what it takes to check it.
///
/// [`check_eval`] reads the evaluation from the prover and closes the shift reduction with it,
/// leaving this behind: the claimed value, and the function and inputs that recompute it from the
/// constraint system. The holder discharges the claim by evaluating the function and requiring the
/// two to agree.
///
/// Both discharges below evaluate the same function; they differ in where. A verifier holding
/// values checks it in the field, and one building a circuit checks it in constraints — which is
/// why the function is kept rather than a value, and why the claimed value sits beside it rather
/// than folded into it.
///
/// Dropping a claim drops a check, so it is `#[must_use]`.
#[must_use]
#[derive(Debug)]
pub struct WiringEvalClaim<'a, E> {
	/// Evaluates the wiring multilinear from `inputs`.
	pub eval_fn: WiringEvalFn<'a>,
	/// The flat input `eval_fn` reads.
	pub inputs: Vec<E>,
	/// The evaluation the prover claims, which `eval_fn` must return.
	pub claimed: E,
}

impl<F: BinaryField> WiringEvalClaim<'_, F> {
	/// Discharges the claim in the field: evaluates the wiring multilinear and compares.
	///
	/// This is the discharge for a verifier holding values rather than wires, and it takes
	/// [`FieldFn::call_native`]'s accelerated path.
	pub fn check_native(self) -> Result<(), Error> {
		if self.eval_fn.call_native(&self.inputs) == self.claimed {
			Ok(())
		} else {
			Err(Error::VerificationFailure)
		}
	}
}

impl<E> WiringEvalClaim<'_, E> {
	/// Discharges the claim over `channel`'s elements: evaluates the wiring multilinear there and
	/// asserts it equals the claimed value.
	///
	/// This is the discharge for a channel carrying elements as wires, where the evaluation becomes
	/// a sub-circuit and the comparison an assertion within it. A holder with another way to open a
	/// claim — a sparse-polynomial argument, say — reads the fields instead.
	pub fn check_symbolic<F, C>(self, channel: &mut C) -> Result<(), Error>
	where
		F: BinaryField,
		C: IPVerifierChannel<F, Elem = E>,
		E: FieldOps<Scalar = F> + From<F>,
	{
		let Self {
			eval_fn,
			inputs,
			claimed,
		} = self;
		let wiring_eval = FieldFn::<F>::call::<E>(&eval_fn, &inputs);
		channel.assert_zero(wiring_eval - claimed)?;
		Ok(())
	}
}

/// How the wiring evaluation's point divides into its sections.
///
/// Every length is fixed by the constraint system, so anyone holding that can reconstruct the
/// division without watching a verification run. That is what lets a *delegated* wiring claim be
/// discharged: the claim publishes its point as one flat vector, and this says how to read it.
///
/// [`Self::for_constraint_system`] is the single source of truth, and [`check_eval`] asserts the
/// lengths it actually observed against it, so the two cannot drift apart silently.
///
/// **That guard does not live in this crate's tests.** Every test under `-p binius-verifier` is a
/// unit test of a helper; none builds a proof, so none reaches [`check_eval`], and a broken
/// derivation leaves them all green. It is caught by `-p binius-prover` (`prove_verify`, the only
/// coverage of a non-empty IMUL set) and by `-p binius-recursion`. Run those after touching this.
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
	/// Four scaling challenges, the four operator points, the two shift slots' challenge runs, the
	/// word-index run, and the segment selector. A discharger needs this to find where a published
	/// claim begins.
	pub const fn point_len(&self) -> usize {
		4 + self.zero_r_x_prime_len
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
	Some(WiringEvalFn::from_layout(constraint_system, inout, layout).call_native(point))
}

/// One explicit weight per operand slot of each operation, for [`evaluate_monster_basis`].
///
/// The wiring evaluation derives these from its four lambdas — slot `k` of an operation carries
/// `lambda^(k+1)` — so they never appear in its published point. A batched delegated-claim check
/// needs them free: at its sumcheck's terminal point the operand axis carries equality-indicator
/// weights, and isolating one operation means zero weights for the others.
#[derive(Clone, Debug)]
pub struct MonsterOperandScalars<F> {
	/// The Zero operation's slot weights, `ZERO_ARITY` of them.
	pub zero: Vec<F>,
	/// The BitAnd operation's slot weights, `BITAND_ARITY` of them.
	pub bitand: Vec<F>,
	/// The IntMul operation's slot weights, `INTMUL_ARITY` of them.
	pub intmul: Vec<F>,
	/// The BinMul operation's slot weights, `BINMUL_ARITY` of them.
	pub binmul: Vec<F>,
}

/// Evaluates the wiring multilinear with explicit per-slot operand weights, natively.
///
/// This is [`evaluate_monster`] with the lambda fan-out replaced: instead of raising each
/// operation's lambda to one power per operand slot, the slots take the weights the caller passes.
/// With `operand_scalars` holding each lambda's powers the two functions agree exactly, which
/// `evaluate_monster_basis_with_lambda_powers_is_evaluate_monster` pins.
///
/// A batched delegated-claim check calls this at its sumcheck's terminal point: the point's four
/// lambda slots are dead (pass zeros), the slot weights carry the operand-axis equality
/// indicator scaled per operation, and operations outside the batch's current claim carry zero
/// weights. Everything else — the section layout, the segment cut of the word-index tensor, the
/// shift-scalar tables — is exactly the wiring evaluation's own.
///
/// Returns `None` if the point is not the length this constraint system's layout calls for.
pub fn evaluate_monster_basis<F: BinaryField>(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	point: &[F],
	operand_scalars: &MonsterOperandScalars<F>,
) -> Option<F> {
	let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
	if point.len() != layout.point_len() {
		return None;
	}
	Some(
		WiringEvalFn::from_layout(constraint_system, inout, layout)
			.call_native_with_operand_scalars(point, operand_scalars),
	)
}

/// [`evaluate_monster_basis`] over any channel element type.
///
/// A batched discharge running over a circuit-building channel needs the basis as element
/// arithmetic rather than as a native pass; this is the same evaluation with the base field's
/// `WideMul` fast path traded for genericity. The two agree exactly, which the native/generic
/// equivalence tests on [`OperationEvalFn`] pin one operation at a time.
pub fn evaluate_monster_basis_in<F, E>(
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	point: &[E],
	operand_scalars: &MonsterOperandScalars<E>,
) -> Option<E>
where
	F: BinaryField,
	E: FieldOps<Scalar = F> + From<F>,
{
	let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
	if point.len() != layout.point_len() {
		return None;
	}
	Some(
		WiringEvalFn::from_layout(constraint_system, inout, layout)
			.call_with_operand_scalars(point, operand_scalars),
	)
}

/// The wiring multilinear evaluation, as a [`FieldFn`] over public-channel-derived inputs.
///
/// The inputs are the flat concatenation of these sections, in order:
///
/// ```text
/// zero_lambda | bitand_lambda | intmul_lambda | binmul_lambda | zero_r_x_prime.. | bitand_r_x_prime.. | intmul_r_x_prime.. | binmul_r_x_prime.. | r_s_inner.. | r_v_inner.. | r_s_outer.. | r_v_outer.. | r_y..
/// ```
///
/// The stored lengths recover each variable-length section from that flat slice. Both shift slots
/// have the same shape, so one pair of lengths covers the two.
///
/// The bit-index factors every shift scalar is scaled by are left out: they depend on prover
/// messages, so [`check_eval`] multiplies them in outside.
#[derive(Debug)]
pub struct WiringEvalFn<'a> {
	/// The AND, IMUL and BMUL constraints whose monster multilinears are evaluated.
	constraint_system: &'a ConstraintSystem,
	/// Which segment holds the inout values, which fixes where the word-index tensor is cut.
	inout: InoutSegment,
	/// Length of the Zero operator's `r_x_prime` section.
	zero_r_x_prime_len: usize,
	/// Length of the BitAnd operator's `r_x_prime` section.
	bitand_r_x_prime_len: usize,
	/// Length of the IntMul operator's `r_x_prime` section.
	intmul_r_x_prime_len: usize,
	/// Length of the BinMul operator's `r_x_prime` section.
	binmul_r_x_prime_len: usize,
	/// Length of each `r_s` section (one shift slot's amount challenges).
	r_s_len: usize,
	/// Length of each `r_v` section (one shift slot's variant challenges).
	r_v_len: usize,
	/// Length of the `r_y` section (the column challenges).
	r_y_len: usize,
}

impl<'a> WiringEvalFn<'a> {
	/// Builds the evaluation from a layout rather than from a live run's observed lengths.
	const fn from_layout(
		constraint_system: &'a ConstraintSystem,
		inout: InoutSegment,
		layout: MonsterEvalLayout,
	) -> Self {
		Self {
			constraint_system,
			inout,
			zero_r_x_prime_len: layout.zero_r_x_prime_len,
			bitand_r_x_prime_len: layout.bitand_r_x_prime_len,
			intmul_r_x_prime_len: layout.intmul_r_x_prime_len,
			binmul_r_x_prime_len: layout.binmul_r_x_prime_len,
			r_s_len: layout.r_s_len,
			r_v_len: layout.r_v_len,
			r_y_len: layout.r_y_len,
		}
	}
}

/// The per-operation [`OperationEvalFn`] inputs [`WiringEvalFn::operation_inputs`] splits out of
/// its flat input slice. A `None` marks an operation with no constraints, whose reduction is
/// skipped.
struct OperationInputs<E> {
	zero: Vec<E>,
	bitand: Vec<E>,
	intmul: Option<Vec<E>>,
	binmul: Option<Vec<E>>,
}

impl WiringEvalFn<'_> {
	/// Shared setup for [`FieldFn::call`] and [`FieldFn::call_native`]: splits the flat `vals`
	/// slice, builds the shared shift-scalar and word-index tensors, and re-encodes them (with each
	/// operation's `r_x'` and `lambda`) into the per-operation [`OperationEvalFn`] input via
	/// [`encode_operation_input`].
	///
	/// The Zero and BitAnd inputs are always present; the IntMul and BinMul inputs are `None` when
	/// that operation has no constraints and is skipped.
	///
	/// The scaled word-index expansion is supplied by the caller:
	///
	/// - That axis spans the whole trace, so it is the expansion worth threading.
	/// - Only a concrete field element can cross threads, so the generic path stays serial.
	fn operation_inputs<E: FieldOps>(
		&self,
		vals: &[E],
		scaled_expand: impl Fn(&[E], E) -> Vec<E>,
	) -> OperationInputs<E> {
		// Each operation's `r_x'` section is as long as its reduction has constraint variables, and
		// [`OperationEvalFn::split_input`] re-derives that length from the constraint count alone.
		// The two derivations must agree or both sides mis-split the same input. An absent IntMul
		// (resp. BinMul) reduction contributes an empty point, which matches the `None` the
		// accessor reports for an empty constraint set; so do the Zero and BitAnd reductions'
		// single all-zero padding rows.
		debug_assert_eq!(
			self.zero_r_x_prime_len,
			self.constraint_system.log_zero_constraints().unwrap_or(0)
		);
		debug_assert_eq!(
			self.bitand_r_x_prime_len,
			self.constraint_system.log_and_constraints().unwrap_or(0)
		);
		debug_assert_eq!(
			self.intmul_r_x_prime_len,
			self.constraint_system.log_imul_constraints().unwrap_or(0)
		);
		debug_assert_eq!(
			self.binmul_r_x_prime_len,
			self.constraint_system.log_bmul_constraints().unwrap_or(0)
		);

		// Split the flat input back into its sections, in the order they were concatenated.
		let zero_lambda_v = vals[0].clone();
		let bitand_lambda_v = vals[1].clone();
		let intmul_lambda_v = vals[2].clone();
		let binmul_lambda_v = vals[3].clone();
		let mut off = 4;
		let zero_r_x_prime_v = &vals[off..off + self.zero_r_x_prime_len];
		off += self.zero_r_x_prime_len;
		let bitand_r_x_prime_v = &vals[off..off + self.bitand_r_x_prime_len];
		off += self.bitand_r_x_prime_len;
		let intmul_r_x_prime_v = &vals[off..off + self.intmul_r_x_prime_len];
		off += self.intmul_r_x_prime_len;
		let binmul_r_x_prime_v = &vals[off..off + self.binmul_r_x_prime_len];
		off += self.binmul_r_x_prime_len;
		let r_s_inner_v = &vals[off..off + self.r_s_len];
		off += self.r_s_len;
		let r_v_inner_v = &vals[off..off + self.r_v_len];
		off += self.r_v_len;
		let r_s_outer_v = &vals[off..off + self.r_s_len];
		off += self.r_s_len;
		let r_v_outer_v = &vals[off..off + self.r_v_len];
		off += self.r_v_len;
		let r_y_v = &vals[off..off + self.r_y_len];
		off += self.r_y_len;
		// `r_segment` is the top word-index coordinate, appended after `r_y`; it selects the public
		// (0) vs hidden (1) segment.
		let r_segment = vals[off].clone();

		// Build the word-index equality tensor over the value vector: public words in the low
		// segment, hidden words in the high segment.
		//
		// Rather than expand the full `(r_y, r_segment)` tensor (which doubles the multiplications
		// and then gets re-indexed), build each segment's portion directly from the shared `r_y`
		// indicator:
		//   * hidden — the `r_y` indicator scaled by `r_segment` (the high-half weight);
		//   * public — the `log_public_words`-length prefix indicator (the public segment occupies
		//     that prefix of the address space) scaled by `(1 - r_segment)` and the eq-zero padding
		//     over the unused `r_y` coordinates — the same `padded_public_eval` factor that
		//     `check_eval` reconstructs the witness evaluation with.
		let cs = &self.constraint_system;
		let log_public_words = cs.log_public_words(self.inout);

		let public_scale =
			eq_one_var(r_segment.clone(), E::zero()) * eq_ind_zero(&r_y_v[log_public_words..]);
		let public_tensor = scaled_expand(&r_y_v[..log_public_words], public_scale);
		let hidden_tensor = scaled_expand(r_y_v, r_segment);

		// Cut the two indicators into one run per value segment, which is what an operand term's
		// `(segment, index)` pair reads against. The constants lead the public indicator and the
		// private values trail the hidden one; the inout values follow whichever indicator they
		// are placed in. The padding words between the runs are dropped, since no index can name
		// one.
		let r_y_tensor = match self.inout {
			InoutSegment::Public => [
				&public_tensor[..cs.n_const()],
				&public_tensor[cs.offset_inout()..cs.offset_inout() + cs.n_inout],
				&hidden_tensor[..cs.n_private],
			],
			InoutSegment::Hidden => [
				&public_tensor[..cs.n_const()],
				&hidden_tensor[..cs.n_inout],
				&hidden_tensor[cs.n_inout..cs.n_inout + cs.n_private],
			],
		};
		// A term's sequence selects itself through an equality indicator over both slots' axes.
		// The weight factorizes, so this is one table per slot rather than one over the whole
		// sequence space — see the two-table split on the scalars type.
		//
		// Both are built once, so the Zero, BitAnd, IntMul and BinMul monster evaluations share
		// them. Each is indexed by `variant * Word::BITS + amount`. The bit-index factors scaling
		// all of them are left for `check_eval` to multiply in.
		let slot_scalars = |r_s: &[E], r_v: &[E]| {
			let eq_r_v = eq_ind_partial_eval_scalars(r_v);
			let eq_r_s = eq_ind_partial_eval_scalars(r_s);
			Box::new(array::from_fn::<_, SHIFT_COUNT, _>(|i| {
				eq_r_v[i / Word::BITS].clone() * &eq_r_s[i % Word::BITS]
			}))
		};
		let inner_shift_scalars = slot_scalars(r_s_inner_v, r_v_inner_v);
		let outer_shift_scalars = slot_scalars(r_s_outer_v, r_v_outer_v);
		let shift_scalars = ShiftScalars {
			inner: &inner_shift_scalars,
			outer: &outer_shift_scalars,
		};

		// Re-encode the shared tensors with each operation's `r_x'` and `lambda`. IntMul and BinMul
		// are skipped (no input built) when they have no constraints.
		let zero_input =
			encode_operation_input(zero_r_x_prime_v, zero_lambda_v, shift_scalars, r_y_tensor);
		let bitand_input =
			encode_operation_input(bitand_r_x_prime_v, bitand_lambda_v, shift_scalars, r_y_tensor);
		let intmul_input = (!self.constraint_system.imul_constraints.is_empty()).then(|| {
			encode_operation_input(intmul_r_x_prime_v, intmul_lambda_v, shift_scalars, r_y_tensor)
		});
		let binmul_input = (!self.constraint_system.bmul_constraints.is_empty()).then(|| {
			encode_operation_input(binmul_r_x_prime_v, binmul_lambda_v, shift_scalars, r_y_tensor)
		});

		OperationInputs {
			zero: zero_input,
			bitand: bitand_input,
			intmul: intmul_input,
			binmul: binmul_input,
		}
	}

	/// [`FieldFn::call_native`] with each operation's operand weights passed explicitly instead of
	/// fanned out of the point's lambda slots, which are ignored. See [`evaluate_monster_basis`].
	fn call_native_with_operand_scalars<F: BinaryField>(
		&self,
		vals: &[F],
		operand_scalars: &MonsterOperandScalars<F>,
	) -> F {
		let OperationInputs {
			zero: zero_input,
			bitand: bitand_input,
			intmul: intmul_input,
			binmul: binmul_input,
		} = self.operation_inputs(vals, |point, scale| {
			// The packed expansion threads the tensor's multiplications.
			// It applies over the base field, which is its own single-element packing.
			scaled_eq_ind_partial_eval::<F>(point, scale).take_data()
		});
		let cs = &self.constraint_system;

		let zero =
			OperationEvalFn::new(&cs.zero_constraints, cs.n_const(), cs.n_inout, cs.n_private)
				.call_native_with_operand_scalars(&zero_input, &operand_scalars.zero);
		let bitand =
			OperationEvalFn::new(&cs.and_constraints, cs.n_const(), cs.n_inout, cs.n_private)
				.call_native_with_operand_scalars(&bitand_input, &operand_scalars.bitand);
		let intmul = match intmul_input {
			Some(input) => {
				OperationEvalFn::new(&cs.imul_constraints, cs.n_const(), cs.n_inout, cs.n_private)
					.call_native_with_operand_scalars(&input, &operand_scalars.intmul)
			}
			None => F::ZERO,
		};
		let binmul = match binmul_input {
			Some(input) => {
				OperationEvalFn::new(&cs.bmul_constraints, cs.n_const(), cs.n_inout, cs.n_private)
					.call_native_with_operand_scalars(&input, &operand_scalars.binmul)
			}
			None => F::ZERO,
		};

		zero + bitand + intmul + binmul
	}

	/// [`FieldFn::call`] with each operation's operand weights passed explicitly instead of fanned
	/// out of the point's lambda slots, which are ignored. The generic twin of
	/// [`Self::call_native_with_operand_scalars`], for channel element types.
	fn call_with_operand_scalars<F, E>(
		&self,
		vals: &[E],
		operand_scalars: &MonsterOperandScalars<E>,
	) -> E
	where
		F: BinaryField,
		E: FieldOps<Scalar = F> + From<F>,
	{
		let OperationInputs {
			zero: zero_input,
			bitand: bitand_input,
			intmul: intmul_input,
			binmul: binmul_input,
		} = self.operation_inputs(vals, scaled_eq_ind_partial_eval_scalars);
		let cs = &self.constraint_system;

		let zero =
			OperationEvalFn::new(&cs.zero_constraints, cs.n_const(), cs.n_inout, cs.n_private)
				.call_with_operand_scalars(&zero_input, &operand_scalars.zero);
		let bitand =
			OperationEvalFn::new(&cs.and_constraints, cs.n_const(), cs.n_inout, cs.n_private)
				.call_with_operand_scalars(&bitand_input, &operand_scalars.bitand);
		let intmul = match intmul_input {
			Some(input) => {
				OperationEvalFn::new(&cs.imul_constraints, cs.n_const(), cs.n_inout, cs.n_private)
					.call_with_operand_scalars(&input, &operand_scalars.intmul)
			}
			None => E::zero(),
		};
		let binmul = match binmul_input {
			Some(input) => {
				OperationEvalFn::new(&cs.bmul_constraints, cs.n_const(), cs.n_inout, cs.n_private)
					.call_with_operand_scalars(&input, &operand_scalars.binmul)
			}
			None => E::zero(),
		};

		zero + bitand + intmul + binmul
	}
}

impl<F: BinaryField> FieldFn<F> for WiringEvalFn<'_> {
	fn call<E: FieldOps<Scalar = F> + From<F>>(&self, vals: &[E]) -> E {
		let OperationInputs {
			zero: zero_input,
			bitand: bitand_input,
			intmul: intmul_input,
			binmul: binmul_input,
		} = self.operation_inputs(vals, scaled_eq_ind_partial_eval_scalars);
		let cs = &self.constraint_system;

		let zero =
			OperationEvalFn::new(&cs.zero_constraints, cs.n_const(), cs.n_inout, cs.n_private)
				.call::<E>(&zero_input);
		let bitand =
			OperationEvalFn::new(&cs.and_constraints, cs.n_const(), cs.n_inout, cs.n_private)
				.call::<E>(&bitand_input);
		let intmul = match intmul_input {
			Some(input) => {
				OperationEvalFn::new(&cs.imul_constraints, cs.n_const(), cs.n_inout, cs.n_private)
					.call::<E>(&input)
			}
			None => E::zero(),
		};
		let binmul = match binmul_input {
			Some(input) => {
				OperationEvalFn::new(&cs.bmul_constraints, cs.n_const(), cs.n_inout, cs.n_private)
					.call::<E>(&input)
			}
			None => E::zero(),
		};

		zero + bitand + intmul + binmul
	}

	/// Native fast path: each operation's evaluation defers `WideMul` reductions (see
	/// [`OperationEvalFn`]'s `call_native`).
	fn call_native(&self, vals: &[F]) -> F {
		let OperationInputs {
			zero: zero_input,
			bitand: bitand_input,
			intmul: intmul_input,
			binmul: binmul_input,
		} = self.operation_inputs(vals, |point, scale| {
			// The packed expansion threads the tensor's multiplications.
			// It applies over the base field, which is its own single-element packing.
			scaled_eq_ind_partial_eval::<F>(point, scale).take_data()
		});
		let cs = &self.constraint_system;

		let zero =
			OperationEvalFn::new(&cs.zero_constraints, cs.n_const(), cs.n_inout, cs.n_private)
				.call_native(&zero_input);
		let bitand =
			OperationEvalFn::new(&cs.and_constraints, cs.n_const(), cs.n_inout, cs.n_private)
				.call_native(&bitand_input);
		let intmul = match intmul_input {
			Some(input) => {
				OperationEvalFn::new(&cs.imul_constraints, cs.n_const(), cs.n_inout, cs.n_private)
					.call_native(&input)
			}
			None => F::ZERO,
		};
		let binmul = match binmul_input {
			Some(input) => {
				OperationEvalFn::new(&cs.bmul_constraints, cs.n_const(), cs.n_inout, cs.n_private)
					.call_native(&input)
			}
			None => F::ZERO,
		};

		zero + bitand + intmul + binmul
	}
}

#[cfg(test)]
mod tests {
	use binius_core::constraint_system::{
		AndConstraint, BmulConstraint, ImulConstraint, ShiftedValueIndex, ValueIndex,
		ZeroConstraint,
	};
	use binius_field::{Field, util::powers};
	use binius_math::test_utils::random_scalars;
	use rand::{RngExt, SeedableRng, rngs::StdRng};

	use super::*;
	use crate::config::B128;

	#[test]
	fn test_evaluate_words_mle_matches_naive() {
		let mut rng = StdRng::seed_from_u64(0);
		let log_words = 3;
		// A non-power-of-two word count exercises the implicit zero padding.
		let words = (0..(1 << log_words) - 3)
			.map(|_| Word::from_u64(rng.random()))
			.collect::<Vec<_>>();
		let r_j = random_scalars::<B128>(&mut rng, Word::LOG_BITS);
		let r_y = random_scalars::<B128>(&mut rng, log_words);

		// Naive reference: sum the full bit-level eq tensor over every set bit.
		let full_point = [r_j.clone(), r_y.clone()].concat();
		let full_tensor = eq_ind_partial_eval_scalars::<B128>(&full_point);
		let mut expected = B128::ZERO;
		for (word_index, word) in words.iter().enumerate() {
			for bit in 0..Word::BITS {
				if (word.as_u64() >> bit) & 1 == 1 {
					expected += full_tensor[(word_index << Word::LOG_BITS) | bit];
				}
			}
		}

		assert_eq!(evaluate_words_mle::<B128, B128>(&words, &r_j, &r_y), expected);
	}

	/// With each operation's slot weights set to its lambda's powers, the basis evaluation IS the
	/// monster evaluation.
	///
	/// [`evaluate_monster_basis`] exists so a batched delegated-claim check can weight the operand
	/// axis freely; this pins that the generalisation changed nothing at the point the monster
	/// itself occupies. It also demonstrates the isolation a batched check relies on: zeroing every
	/// operation's weights but one leaves exactly that operation's contribution, and the four
	/// contributions sum back to the whole.
	#[test]
	fn evaluate_monster_basis_with_lambda_powers_is_evaluate_monster() {
		let mut rng = StdRng::seed_from_u64(17);

		// Every operation present, at non-power-of-two counts, over all three value segments.
		let value = |i: u32| match i % 3 {
			0 => ValueIndex::constant(i % 2),
			1 => ValueIndex::inout(i % 2),
			_ => ValueIndex::private(i % 3),
		};
		let term = |i: u32| {
			if i.is_multiple_of(2) {
				ShiftedValueIndex::plain(value(i))
			} else {
				ShiftedValueIndex::srl(value(i), 1 + (i as usize % 60))
			}
		};
		let operand = |i: u32| (0..1 + i % 2).map(|j| term(i + j)).collect::<Vec<_>>();
		let cs = ConstraintSystem {
			constants: vec![Word::ZERO; 2],
			n_inout: 2,
			n_private: 3,
			zero_constraints: (0..3)
				.map(|i| ZeroConstraint(std::array::from_fn(|j| operand(i + j as u32))))
				.collect(),
			and_constraints: (0..5)
				.map(|i| AndConstraint(std::array::from_fn(|j| operand(i + j as u32))))
				.collect(),
			imul_constraints: (0..2)
				.map(|i| ImulConstraint(std::array::from_fn(|j| operand(i + j as u32))))
				.collect(),
			bmul_constraints: (0..3)
				.map(|i| BmulConstraint(std::array::from_fn(|j| operand(i + j as u32))))
				.collect(),
		};

		for inout in [InoutSegment::Public, InoutSegment::Hidden] {
			let layout = MonsterEvalLayout::for_constraint_system(&cs, inout);
			let point = random_scalars::<B128>(&mut rng, layout.point_len());

			let lambda_powers =
				|lambda: B128, arity: usize| powers(lambda).skip(1).take(arity).collect::<Vec<_>>();
			let scalars = MonsterOperandScalars {
				zero: lambda_powers(point[0], ZERO_ARITY),
				bitand: lambda_powers(point[1], BITAND_ARITY),
				intmul: lambda_powers(point[2], INTMUL_ARITY),
				binmul: lambda_powers(point[3], BINMUL_ARITY),
			};

			let monster = evaluate_monster(&cs, inout, &point).unwrap();
			assert_eq!(evaluate_monster_basis(&cs, inout, &point, &scalars), Some(monster));
			assert_ne!(monster, B128::ZERO, "a degenerate fixture would prove nothing");

			// Isolating one operation at a time: the four isolated contributions sum to the whole,
			// and at least one is nonzero on its own.
			let zeros = MonsterOperandScalars {
				zero: vec![B128::ZERO; ZERO_ARITY],
				bitand: vec![B128::ZERO; BITAND_ARITY],
				intmul: vec![B128::ZERO; INTMUL_ARITY],
				binmul: vec![B128::ZERO; BINMUL_ARITY],
			};
			let isolated = [
				MonsterOperandScalars {
					zero: scalars.zero.clone(),
					..zeros.clone()
				},
				MonsterOperandScalars {
					bitand: scalars.bitand.clone(),
					..zeros.clone()
				},
				MonsterOperandScalars {
					intmul: scalars.intmul.clone(),
					..zeros.clone()
				},
				MonsterOperandScalars {
					binmul: scalars.binmul.clone(),
					..zeros.clone()
				},
			]
			.map(|scalars| evaluate_monster_basis(&cs, inout, &point, &scalars).unwrap());
			assert_eq!(isolated.iter().copied().sum::<B128>(), monster);
			assert!(
				isolated
					.iter()
					.any(|&contribution| contribution != B128::ZERO)
			);

			// The length check survives the generalisation.
			assert_eq!(evaluate_monster_basis(&cs, inout, &point[1..], &scalars), None);

			// A random-weight sanity draw: the weights reach the evaluation (a fixed answer
			// independent of them would pass everything above with a constant-zero IMUL section).
			let random_scalars_struct = MonsterOperandScalars {
				zero: random_scalars::<B128>(&mut rng, ZERO_ARITY),
				bitand: random_scalars::<B128>(&mut rng, BITAND_ARITY),
				intmul: random_scalars::<B128>(&mut rng, INTMUL_ARITY),
				binmul: random_scalars::<B128>(&mut rng, BINMUL_ARITY),
			};
			assert_ne!(
				evaluate_monster_basis(&cs, inout, &point, &random_scalars_struct),
				Some(monster)
			);
		}
	}
}
