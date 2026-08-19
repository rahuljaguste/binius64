// Copyright 2026 The Binius Developers

//! Building a Binius64 circuit that verifies a Binius64 proof.
//!
//! A verifier written against the channel traits does not name a concrete field element or word
//! type: it reads [`SymbolicElem`]s and [`SymbolicWord`]s off a channel and asks the channel to do
//! what it cannot express itself. Running such a verifier against [`Binius64BuilderChannel`]
//! therefore produces, instead of an accept or a reject, a circuit that records what the verifier
//! did.
//!
//! ```text
//!   verifier + builder channel  ->  circuit
//!   verifier + filler channel   ->  its witness
//! ```
//!
//! The same verifier drives both. No shape in the protocol depends on a received value — every
//! length comes from the FRI parameters and the oracle specs — so the two runs reach the same
//! operations in the same order, and one cursor pairs what the second saw with the wires the first
//! allocated.
//!
//! # Status: complete, and not yet reviewed
//!
//! Every value the verifier derives is now derived in circuit. The Fiat-Shamir state was the last
//! gadget left out, and [`challenger`] supplies it: `sample` and `sample_bits` return its output
//! rather than free wires, so a challenge is tied to the transcript that produced it and a prover
//! can no longer pick its own.
//!
//! What is constrained is the verifier's arithmetic — the sumcheck folding, the eq-indicator and
//! Lagrange evaluations, the monster multilinear, every `assert_zero` along the way, both field
//! gadgets that used to be bare hints — and now the transcript binding as well.
//!
//! The Merkle commitments are constrained by [`merkle`].
//! An opened leaf is hashed and climbed to a decommitted layer the root fixes.
//! A committed vector has its tree rebuilt over it.
//! Both keep their values as circuit inputs, since those values are proof data.
//!
//! **This has not had an independent soundness review.** The end-to-end test is real evidence, not
//! a proof: the circuit derives its own challenges and then checks relations that hold only for the
//! challenges the native transcript produced, so a divergence in the absorbed byte stream would
//! leave it unsatisfiable. That covers the honest path. It does not establish that no *dishonest*
//! witness satisfies the circuit, which is the property that matters and which wants a reader who
//! can reason about the binding independently.

pub mod batch;
pub mod challenger;
mod channel;
mod filler;
mod hints;
pub mod merkle;
pub mod merkle_blake3;
mod shared;
pub mod spartan_recorder;
pub mod symbolic;
pub mod symbolic_instance;
mod wrapped_channel;

pub use channel::{
	AggregationRecorder, Binius64BuilderChannel, Commitment, DelegatedClaimWires,
	PublicValuePolicy, Recorded,
};
pub use filler::WitnessFillerChannel;
pub use symbolic::{SymbolicElem, SymbolicWord};
pub use wrapped_channel::ZKWrappedBuilderChannel;
