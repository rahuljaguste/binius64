// Copyright 2026 The Binius Developers

//! Pinning the constraint system a discharger checks against.
//!
//! A delegated recording stops depending on the inner constraint system's content — that is the
//! point of delegating, and [`PublicValuePolicy::Delegate`] measures it: two systems differing
//! only in the order of two AND constraints record bit-identical circuits. The system a discharger
//! is handed is therefore what picks out *which* program the proof is about, and nothing in the
//! artifact says which one that should be.
//!
//! So it is a verifying key in everything but name, and it was passed as a bare reference. A
//! discharger configured with the wrong system does not fail: it checks the wrong statement,
//! successfully.
//!
//! There is deliberately no digest *inside* the protocol — absorbing one would make a recording's
//! challenger diverge from the native verifier's, and an unconstrained public one is a label a
//! prover chooses. This is the other place to put it: outside the transcript entirely, in the
//! deployment's own configuration, where it is checked before the argument runs and no prover
//! influences it.
//!
//! [`PublicValuePolicy::Delegate`]: https://docs.rs/binius-recursion

use binius_core::constraint_system::ConstraintSystem;
use binius_hash::StdDigest;
use binius_utils::SerializeBytes;
use digest::Digest;

/// The identity of a constraint system, as a deployment records it.
///
/// A SHA-256 over the system's canonical serialization, which carries its format version, its
/// constants and every constraint in order. Order matters and must: the systems this has to
/// separate are exactly the ones that record identically.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ConstraintSystemId([u8; 32]);

impl ConstraintSystemId {
	/// The identity as bytes, for writing into a configuration file.
	pub const fn as_bytes(&self) -> &[u8; 32] {
		&self.0
	}

	/// Reads an identity back from a configuration file.
	pub const fn from_bytes(bytes: [u8; 32]) -> Self {
		Self(bytes)
	}
}

impl std::fmt::Display for ConstraintSystemId {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		for byte in &self.0 {
			write!(f, "{byte:02x}")?;
		}
		Ok(())
	}
}

/// Computes a constraint system's identity.
///
/// # Panics
///
/// Panics if the system does not serialize, which for a system that came from the compiler cannot
/// happen — the serialization is infallible over an unbounded buffer.
pub fn constraint_system_id(constraint_system: &ConstraintSystem) -> ConstraintSystemId {
	let mut bytes = Vec::new();
	constraint_system
		.serialize(&mut bytes)
		.expect("serializing into an unbounded buffer cannot fail");
	ConstraintSystemId(StdDigest::digest(&bytes).into())
}

/// A constraint system is not the one the deployment expects.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("constraint system {got} is not the expected {expected}")]
pub struct IdMismatch {
	/// What the system handed over actually is.
	pub got: ConstraintSystemId,
	/// What the deployment's configuration says it must be.
	pub expected: ConstraintSystemId,
}

/// A constraint system checked against the identity a deployment expects.
///
/// Discharging takes one of these rather than a bare reference, so the check cannot be skipped by
/// forgetting it — the only ways to get one are to pin against an expected identity, or to say
/// out loud ([`Self::in_process`]) that no configuration was involved.
#[derive(Clone, Copy, Debug)]
pub struct PinnedConstraintSystem<'a> {
	constraint_system: &'a ConstraintSystem,
	id: ConstraintSystemId,
}

impl<'a> PinnedConstraintSystem<'a> {
	/// Pins a system to the identity the deployment's configuration records.
	///
	/// This is the constructor a deployment uses. `expected` belongs beside the verifying key and
	/// should be versioned with it: a system that fails here is a misconfiguration, and the only
	/// safe response is to refuse rather than to check a statement nobody asked about.
	pub fn pin(
		constraint_system: &'a ConstraintSystem,
		expected: ConstraintSystemId,
	) -> Result<Self, IdMismatch> {
		let id = constraint_system_id(constraint_system);
		if id == expected {
			Ok(Self {
				constraint_system,
				id,
			})
		} else {
			Err(IdMismatch { got: id, expected })
		}
	}

	/// Takes a system that this same process just built, with no configuration in between.
	///
	/// For a caller holding a system it constructed itself — a test, or a circuit that compiled the
	/// thing it is about to discharge — where there is no channel for a wrong one to arrive
	/// through. **Never for a system that came from a file, a flag, a peer or a registry**: that is
	/// what [`Self::pin`] is for, and the whole hazard this type exists for.
	pub fn in_process(constraint_system: &'a ConstraintSystem) -> Self {
		Self {
			constraint_system,
			id: constraint_system_id(constraint_system),
		}
	}

	/// The system itself.
	pub const fn get(&self) -> &'a ConstraintSystem {
		self.constraint_system
	}

	/// Its identity, already computed.
	pub const fn id(&self) -> ConstraintSystemId {
		self.id
	}
}

#[cfg(test)]
mod tests {
	use binius_core::{
		constraint_system::{AndConstraint, ConstraintSystem, ShiftedValueIndex, ValueIndex},
		word::Word,
	};

	use super::*;

	/// Two AND constraints, in the order given.
	fn system(order: [u32; 2]) -> ConstraintSystem {
		let and = |value: u32| {
			AndConstraint([
				vec![ShiftedValueIndex::plain(ValueIndex::private(value))],
				vec![ShiftedValueIndex::plain(ValueIndex::private(1))],
				vec![ShiftedValueIndex::plain(ValueIndex::private(1))],
			])
		};
		ConstraintSystem {
			constants: vec![Word::ZERO; 2],
			n_inout: 0,
			n_private: 4,
			zero_constraints: Vec::new(),
			and_constraints: vec![and(order[0]), and(order[1])],
			imul_constraints: Vec::new(),
			bmul_constraints: Vec::new(),
		}
	}

	/// The identity must separate the systems a delegated recording cannot.
	///
	/// This is the whole reason the type exists. Reordering two AND constraints records a
	/// bit-identical delegated circuit — that is measured in `channel.rs` — so if the identity
	/// agreed on these two it would be useless for exactly the case it is meant to catch.
	#[test]
	fn reordering_constraints_changes_the_identity() {
		let (a, b) = (system([0, 2]), system([2, 0]));
		assert_ne!(
			a.and_constraints[0].0[0], b.and_constraints[0].0[0],
			"the fixture must actually differ, or this proves nothing"
		);
		assert_ne!(constraint_system_id(&a), constraint_system_id(&b));
	}

	/// And it is stable: the same system twice is the same identity, or pinning would reject
	/// honest deployments.
	#[test]
	fn the_identity_is_stable() {
		assert_eq!(constraint_system_id(&system([0, 2])), constraint_system_id(&system([0, 2])));
	}

	/// The round trip a deployment actually performs: compute the identity, store it, read it
	/// back, pin against it.
	///
	/// `as_bytes` and `from_bytes` exist for exactly this and nothing else calls them, so without
	/// this they would be untested API — a `from_bytes` that disagreed with `as_bytes` would break
	/// every deployment and no test would notice.
	#[test]
	fn an_identity_survives_a_trip_through_configuration() {
		let cs = system([0, 2]);
		let stored: [u8; 32] = *constraint_system_id(&cs).as_bytes();

		// What a configuration file would hold, and what it parses back to.
		let recovered = ConstraintSystemId::from_bytes(stored);
		assert_eq!(recovered, constraint_system_id(&cs));
		assert!(PinnedConstraintSystem::pin(&cs, recovered).is_ok());

		// And it refuses a different system, so the round trip did not quietly lose the identity.
		assert!(PinnedConstraintSystem::pin(&system([2, 0]), recovered).is_err());

		// The `Display` form is what a human pastes into that file: 32 bytes as 64 hex digits.
		let shown = constraint_system_id(&cs).to_string();
		assert_eq!(shown.len(), 64);
		assert!(shown.chars().all(|c| c.is_ascii_hexdigit()));
	}

	#[test]
	fn pinning_accepts_the_expected_system_and_refuses_another() {
		let expected = constraint_system_id(&system([0, 2]));
		let good = system([0, 2]);
		assert!(PinnedConstraintSystem::pin(&good, expected).is_ok());

		let wrong = system([2, 0]);
		let error = PinnedConstraintSystem::pin(&wrong, expected)
			.expect_err("a different system must be refused, not accepted");
		assert_eq!(error.expected, expected);
		assert_ne!(error.got, expected);
	}
}
