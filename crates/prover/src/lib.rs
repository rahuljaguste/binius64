// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

//! High-level proof generation for Binius64 constraint systems.
//!
//! This crate provides the main [`Prover`] struct for generating proofs that a witness satisfies
//! a constraint system. It is the prover-side counterpart to `binius_verifier`.
//!
//! [`Prover`] produces *transparent* proofs, which are not zero-knowledge. For zero-knowledge, use
//! [`zk_config::ZKProver`], which wraps the same IOP prover in an Iron Spartan proof.
//!
//! # When to use this crate
//!
//! Use this crate when you have a compiled constraint system and witness and need to
//! generate a proof. For building circuits and compiling them to constraint systems,
//! see `binius_frontend`.
//!
//! # Key types
//!
//! - [`Prover`] - Main proving interface; call [`Prover::setup`] with a verifier, then
//!   [`Prover::prove`] with witness data
//! - [`IOPProver`] - Core IOP proving logic, independent of the compilation strategy
//! - [`KeyCollection`] - Precomputed keys for shift reduction (can be serialized for reuse)
//!
//! # Related crates
//!
//! - `binius_verifier` - Verification counterpart
//! - `binius_frontend` - Circuit construction and compilation
//! - `binius_spartan_prover` - Spartan-based proving (alternative backend)

#![warn(rustdoc::missing_crate_level_docs)]

pub mod and_reduction;
mod error;
pub mod fold_word;
pub mod protocols;
mod prove;
pub mod ring_switch;
pub mod zk_config;

pub use binius_field::arch::OptimalPackedB128;
use binius_field::{AESTowerField8b as B8, Divisible, PackedField, WithUnderlier};

/// A challenge field the Binius64 prover can work over.
///
/// Bundles what the prover requires of the field: ring-switch table sizing, self-packing, an
/// underlier addressable by byte and by word, and the small-field embeddings the IntMul and BinMul
/// reductions use.
///
/// Two further bounds cannot live here. `PackedSubfield<Self, B1>` is a type *built from* `Self`'s
/// underlier rather than `Self` or one of its associated types, so bounds on it must be
/// where-clauses — and Rust does not imply a trait's where-clauses at its use sites. Callers
/// therefore still restate:
///
/// ```text
/// PackedSubfield<F, B1>: PackedField<Scalar = B1> + WithUnderlier,
/// <PackedSubfield<F, B1> as WithUnderlier>::Underlier: Divisible<u8>,
/// ```
pub trait ChallengeField:
	ring_switch::RingSwitchWidth
	+ PackedField<Scalar = Self>
	+ WithUnderlier<Underlier: Divisible<u8> + Divisible<u64>>
	+ From<B8>
	+ From<u128>
{
}

impl<F> ChallengeField for F where
	F: ring_switch::RingSwitchWidth
		+ PackedField<Scalar = F>
		+ WithUnderlier<Underlier: Divisible<u8> + Divisible<u64>>
		+ From<B8>
		+ From<u128>
{
}
pub use binius_hash as hash;
pub use binius_iop_prover::{fri, merkle_tree};
pub use error::*;
pub use protocols::shift::KeyCollection;
pub use prove::*;
