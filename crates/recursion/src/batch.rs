// Copyright 2026 The Binius Developers

//! Recording and replaying a level's own batched discharge of its collected claims.
//!
//! A level that verifies k proofs under [`PublicValuePolicy::Collect`] holds k wiring claims —
//! each run's returned `WiringEvalClaim`, kept as [`DelegatedClaimWires`] — on internal wires.
//! Running `binius_verifier::delegated_batch::verify_batched_discharge` over the same circuit —
//! through [`AggregationRecorder::discharge_channel`] — constrains those k claim wires through
//! the batched sumcheck, and leaves exactly one value untied: the terminal's combined basis
//! evaluation, which comes back as a `CollapsedEvalClaim` and is published here as the level's
//! own collapsed claim. The statement then carries the k child statements and that one claim,
//! instead of one claim per child; `discharge_collapsed` checks it one level up.
//!
//! Three runs must absorb the same claims before the batching challenge is drawn, or a witness
//! could pick claim values after seeing it:
//!
//! - the recording, over claim *wires* ([`Binius64BuilderChannel::absorb_claim_elems`]);
//! - the replay, over the concrete values, into the transcript without filling wires;
//! - the native prover building that transcript, over the same values.
//!
//! [`claim_elems_flat`] fixes the shared flat order: each claim's point, then its value.
//!
//! [`PublicValuePolicy::Collect`]: crate::PublicValuePolicy::Collect
//! [`AggregationRecorder::discharge_channel`]: crate::AggregationRecorder::discharge_channel
//! [`DelegatedClaimWires`]: crate::DelegatedClaimWires

use std::borrow::BorrowMut;

use binius_core::constraint_system::{ConstraintSystem, InoutSegment};
use binius_field::BinaryField128bGhash as B128;
use binius_transcript::{VerifierTranscript, fiat_shamir::Challenger};
use binius_verifier::{
	delegated_batch::{
		BasisClaim, DelegatedClaim, Error as BatchError, verify_batched_basis_discharge,
		verify_batched_discharge,
	},
	protocols::shift::MonsterEvalLayout,
};

use crate::{
	WitnessFillerChannel,
	channel::{Binius64BuilderChannel, DelegatedClaimWires},
	merkle_gadget::MerkleGadget,
};

/// The flat run all three sides absorb before the batching challenge: each claim's point, then
/// its value, claims in collection order.
pub fn claim_elems_flat(claims: &[(Vec<B128>, B128)]) -> Vec<B128> {
	claims
		.iter()
		.flat_map(|(inputs, value)| inputs.iter().copied().chain([*value]))
		.collect()
}

/// Parses collected claims against the inner system's layout, whatever the element type.
fn parse_claims<E: Clone>(
	layout: &MonsterEvalLayout,
	claims: impl Iterator<Item = Vec<E>>,
) -> Result<Vec<DelegatedClaim<E>>, BatchError> {
	claims
		.enumerate()
		.map(|(index, elems)| {
			DelegatedClaim::parse(layout, &elems).ok_or(BatchError::MalformedClaim { index })
		})
		.collect()
}

/// Records a batched discharge of the collected claims into the circuit the channel builds.
///
/// `channel` should come from
/// [`AggregationRecorder::discharge_channel`](crate::AggregationRecorder::discharge_channel), so
/// the terminal's combined basis evaluation is delegated and published as the level's collapsed
/// claim. `constraint_system` is the *inner* one the claims are about — the system whose proofs
/// this level verified.
pub fn record_batched_discharge(
	channel: &mut Binius64BuilderChannel,
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	claims: &[DelegatedClaimWires],
) -> Result<(), BatchError> {
	let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
	// Bind every claim — wires here — before the batching challenge.
	let flat = claims
		.iter()
		.flat_map(|claim| claim.inputs.iter().cloned().chain([claim.value.clone()]))
		.collect::<Vec<_>>();
	let bound = channel.absorb_claim_elems(&flat);
	let parsed = parse_claims(
		&layout,
		claims.iter().map(|claim| {
			let mut elems = claim.inputs.clone();
			elems.push(claim.value.clone());
			elems
		}),
	)?;
	let collapsed = verify_batched_discharge(constraint_system, inout, &parsed, channel, bound)?;
	// The terminal comes back as this level's own claim; publishing it is what turns k child
	// claims into one, so the statement carries the k child statements and this single pair.
	channel.publish_claim(&collapsed.inputs, &collapsed.claimed);
	Ok(())
}

/// Replays a batched discharge over the transcript its native prover produced, filling the wires
/// the recording allocated.
///
/// `claims` are the concrete values of the per-proof replays' returned claims, as
/// `(point, value)` pairs in run order; the transcript must hold a proof from
/// `binius_prover::delegated_batch::prove_batched_discharge` over the same claims, bound with
/// [`claim_elems_flat`]. Returns the channel for the caller to drain
/// ([`WitnessFillerChannel::into_remaining`]).
pub fn replay_batched_discharge<'a, 'c, T, Challenger_, M>(
	mut channel: WitnessFillerChannel<'a, 'c, T, Challenger_, M>,
	constraint_system: &ConstraintSystem,
	inout: InoutSegment,
	claims: &[(Vec<B128>, B128)],
) -> Result<WitnessFillerChannel<'a, 'c, T, Challenger_, M>, BatchError>
where
	T: BorrowMut<VerifierTranscript<Challenger_>>,
	Challenger_: Challenger,
	M: MerkleGadget,
{
	let layout = MonsterEvalLayout::for_constraint_system(constraint_system, inout);
	let bound = channel.absorb_claim_elems(&claim_elems_flat(claims));
	let parsed = parse_claims(
		&layout,
		claims.iter().map(|(inputs, value)| {
			let mut elems = inputs.clone();
			elems.push(*value);
			elems
		}),
	)?;
	let collapsed =
		verify_batched_discharge(constraint_system, inout, &parsed, &mut channel, bound)?;
	// Fill the inout wires the recording published for the collapsed claim.
	channel.fill_published_claim(&collapsed.inputs, collapsed.claimed);
	Ok(channel)
}

/// Records a batched discharge across constraint-system groups into the circuit the channel
/// builds.
///
/// The grouped form of [`record_batched_discharge`], for a level whose claims span several
/// systems — fresh monster claims about the system it verifies alongside inherited collapsed
/// claims about the systems below. The claims arrive already lowered into the batch's vocabulary,
/// which is lossy — a [`BasisClaim`] holds weights, not the raw elements the challenge must bind —
/// so the caller supplies those separately.
///
/// **One run per claim, in the same order.** `bound[i]` is claim `i`'s raw elements, absorbed here
/// — wires, allocating nothing — before the batching challenge is drawn. Replay and the native
/// prover must absorb the same flattening.
///
/// This used to take one flat slice, which let a caller omit a claim's elements silently. That is
/// not a small mistake: `alpha` is then independent of the omitted claim, and since claim values
/// are free witness wires under [`Collect`], a prover can pick the omitted value AFTER seeing
/// `alpha` as a balancing term — which frees *every* claim value in the batch, not just that one.
/// One claim per entry makes the omission a length mismatch instead.
///
/// [`Collect`]: crate::PublicValuePolicy::Collect
pub fn record_batched_basis_discharge(
	channel: &mut Binius64BuilderChannel,
	groups: &[(&ConstraintSystem, InoutSegment)],
	bound: &[Vec<crate::SymbolicElem>],
	claims: &[BasisClaim<crate::SymbolicElem>],
) -> Result<(), BatchError> {
	if bound.len() != claims.len() {
		return Err(BatchError::MalformedClaim {
			index: bound.len().min(claims.len()),
		});
	}
	let flat = bound.iter().flatten().cloned().collect::<Vec<_>>();
	let claims_bound = channel.absorb_claim_elems(&flat);
	let collapsed = verify_batched_basis_discharge(groups, claims, channel, claims_bound)?;
	channel.publish_claim(&collapsed.inputs, &collapsed.claimed);
	Ok(())
}

/// Replays a batched discharge across groups over the transcript its native prover produced.
///
/// The grouped form of [`replay_batched_discharge`]: `bound` is the same one-run-per-claim
/// structure the recording absorbed — concrete values now — and the transcript must hold a proof
/// from `binius_prover::delegated_batch::prove_batched_basis_discharge` over the same lowered
/// claims. The shapes must match the recording's or the two absorb different runs and the
/// challengers diverge.
pub fn replay_batched_basis_discharge<'a, 'c, T, Challenger_, M>(
	mut channel: WitnessFillerChannel<'a, 'c, T, Challenger_, M>,
	groups: &[(&ConstraintSystem, InoutSegment)],
	bound: &[Vec<B128>],
	claims: &[BasisClaim<B128>],
) -> Result<WitnessFillerChannel<'a, 'c, T, Challenger_, M>, BatchError>
where
	T: BorrowMut<VerifierTranscript<Challenger_>>,
	Challenger_: Challenger,
	M: MerkleGadget,
{
	if bound.len() != claims.len() {
		return Err(BatchError::MalformedClaim {
			index: bound.len().min(claims.len()),
		});
	}
	let flat = bound.iter().flatten().copied().collect::<Vec<_>>();
	let claims_bound = channel.absorb_claim_elems(&flat);
	let collapsed = verify_batched_basis_discharge(groups, claims, &mut channel, claims_bound)?;
	channel.fill_published_claim(&collapsed.inputs, collapsed.claimed);
	Ok(channel)
}
