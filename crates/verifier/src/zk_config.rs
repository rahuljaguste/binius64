// Copyright 2026 The Binius Developers

//! Zero-knowledge verification configuration for Binius64 constraint systems.
//!
//! This module provides [`ZKVerifier`], which wraps the Binius64 IOP verifier with a
//! Spartan-based zero-knowledge wrapper. The wrapper transforms the non-ZK Binius64
//! verification into a ZK proof by:
//!
//! 1. Symbolically executing the inner verifier to build an outer Spartan constraint system
//! 2. Combining inner and outer oracle specs into a single BaseFold ZK compiler
//! 3. At verification time, running the inner verifier through a [`ZKWrappedVerifierChannel`] that
//!    records all values as outer public inputs, then finishing with outer Spartan verification
//!
//! [`ZKWrappedVerifierChannel`]: binius_spartan_verifier::wrapper::ZKWrappedVerifierChannel

use std::{marker::PhantomData, sync::Arc};

use binius_core::{constraint_system::ConstraintSystem, word::Word};
use binius_field::{AESTowerField8b as B8, BinaryField, ExtensionField, PackedField};
use binius_hash::binary_merkle_tree::HashSuite;
use binius_iop::{
	basefold::compiler::BaseFoldVerifierCompiler,
	channel::OracleSpec,
	fri::{self, MinProofSizeStrategy},
	merkle_tree::BinaryMerkleTreeScheme,
};
use binius_spartan_frontend::{
	compiler::compile,
	constraint_system::{BlindingInfo, WitnessLayout},
};
use binius_spartan_verifier::{
	IOPVerifier as IronSpartanIOPVerifier,
	constraint_system::ConstraintSystemPadded,
	wrapper::{IronSpartanBuilderChannel, ZKWrappedVerifierChannel},
};
use binius_transcript::{VerifierTranscript, fiat_shamir::Challenger};
use binius_utils::{DeserializeBytes, SerializeBytes, serialization::SerializationError};
use bytes::{Buf, BufMut};
use digest::Output;

use crate::{
	config::{B1, log_words_per_elem},
	verify::{IOPVerifier, SECURITY_BITS},
};

/// Zero-knowledge verifier for Binius64 constraint systems.
///
/// Wraps the Binius64 IOP verifier with a Spartan-based ZK wrapper. Call [`Self::setup`] with
/// a constraint system, then [`Self::verify`] with public inputs and a proof transcript.
#[derive(Clone)]
pub struct ZKVerifier<F: BinaryField, H: HashSuite> {
	inner_iop_verifier: IOPVerifier,
	outer_iop_verifier: IronSpartanIOPVerifier<F>,
	outer_layout: Arc<WitnessLayout<F>>,
	basefold_compiler: BaseFoldVerifierCompiler<F>,
	/// The FRI query-phase target this verifier was built for.
	///
	/// Retained because it cannot be recovered from the derived state: `n_test_queries` is a
	/// ceiling, so several budgets map to the same count. Serialization carries it so a
	/// round-trip cannot silently restore a different security level.
	security_bits: usize,
	/// The verifier creates its Merkle transcript channels with the hash suite `H`.
	_hash_marker: PhantomData<H>,
}

impl<F, H> ZKVerifier<F, H>
where
	F: BinaryField + From<B8> + PackedField<Scalar = F> + ExtensionField<B1>,
	H: HashSuite,
	Output<H::LeafHash>: DeserializeBytes,
{
	/// Constructs a ZK verifier for a constraint system.
	pub fn setup(constraint_system: ConstraintSystem, log_inv_rate: usize) -> Result<Self, Error> {
		Self::setup_with_security_bits(constraint_system, log_inv_rate, SECURITY_BITS)
	}

	/// Constructs a ZK verifier with an explicit FRI query-phase target.
	///
	/// The inner Binius64 oracles and the outer Spartan oracles share one BaseFold commitment, so
	/// this budget covers both. A configuration on `GF(2^256)` challenges with SHA-512
	/// commitments should pass [`SECURITY_BITS_WIDE`]; leaving it at [`SECURITY_BITS`] makes the
	/// query phase the binding term regardless of how wide the field and hash are.
	///
	/// [`SECURITY_BITS_WIDE`]: crate::SECURITY_BITS_WIDE
	pub fn setup_with_security_bits(
		constraint_system: ConstraintSystem,
		log_inv_rate: usize,
		security_bits: usize,
	) -> Result<Self, Error> {
		let _setup_guard = tracing::debug_span!("Setup ZK verifier").entered();

		constraint_system.validate()?;

		// A precondition on the caller, not something `validate` establishes: it only guarantees
		// `MIN_WORDS_PER_SEGMENT` (2) words, which is a full 128-bit element but half a 256-bit
		// one. Callers that got their constraint system over the wire must check this themselves
		// — see [`Self::from_untrusted_parts`].
		let log_public_words = constraint_system.log_public_words();
		assert!(log_public_words >= log_words_per_elem::<F>());

		let inner_iop_verifier = IOPVerifier::new(constraint_system, log_public_words);

		// Symbolically execute the inner verifier to build the outer constraint system.
		let dummy_public_words =
			vec![Word::from_u64(0); 1 << inner_iop_verifier.log_public_words()];

		let outer_builder = {
			let _guard = tracing::debug_span!("Build ZK wrapper circuit").entered();
			let mut builder_channel = IronSpartanBuilderChannel::new();
			inner_iop_verifier
				.verify::<F, _>(&dummy_public_words, &mut builder_channel)
				.expect("symbolic verify should not fail");
			builder_channel.finish()
		};
		let (outer_cs, outer_layout) = {
			let _guard = tracing::debug_span!("Compile ZK wrapper circuit").entered();
			compile(outer_builder)
		};

		tracing::debug!(
			n_public = outer_cs.n_public(),
			n_precommit = outer_cs.n_precommit(),
			n_private = outer_cs.n_private(),
			n_mul_constraints = outer_cs.mul_constraints().len(),
			"ZK wrapper circuit stats"
		);

		// Pad the outer constraint system for zero-knowledge.
		let n_test_queries = fri::calculate_n_test_queries(security_bits, log_inv_rate);
		let blinding_info = BlindingInfo {
			n_dummy_wires: n_test_queries,
			n_dummy_constraints: 2,
		};
		let outer_cs = ConstraintSystemPadded::new(outer_cs, blinding_info);
		let outer_layout = Arc::new(outer_layout.with_blinding(*outer_cs.blinding_info()));
		let outer_iop_verifier = IronSpartanIOPVerifier::new(outer_cs);

		// Transcript layout: outer precommit oracle first (committed at wrapper construction),
		// then all inner oracles, then the remaining outer oracles (private, mask).
		let outer_oracle_specs = outer_iop_verifier.oracle_specs();
		let oracle_specs: Vec<OracleSpec> = [
			vec![outer_oracle_specs[0]],
			inner_iop_verifier.oracle_specs::<F>(true),
			outer_oracle_specs[1..].to_vec(),
		]
		.concat();

		let merkle_scheme = BinaryMerkleTreeScheme::<F, H>::new();
		let basefold_compiler = BaseFoldVerifierCompiler::new(
			&merkle_scheme,
			oracle_specs,
			log_inv_rate,
			n_test_queries,
			&MinProofSizeStrategy,
		);

		Ok(Self {
			inner_iop_verifier,
			outer_iop_verifier,
			outer_layout,
			basefold_compiler,
			security_bits,
			_hash_marker: PhantomData,
		})
	}

	/// Returns the FRI query-phase target this verifier was built for.
	pub const fn security_bits(&self) -> usize {
		self.security_bits
	}

	/// The largest `log_inv_rate` [`Self::from_untrusted_parts`] will accept.
	///
	/// A boundary policy rather than a protocol limit — see the reasoning at the check itself.
	/// Real configurations use 1 or 2.
	pub const MAX_UNTRUSTED_LOG_INV_RATE: usize = 16;

	/// Rebuilds a verifier from parameters that arrived over the wire.
	///
	/// [`Self::setup_with_security_bits`] treats its inputs as setup preconditions and asserts on
	/// them. That is right for a caller choosing its own parameters and wrong for bytes an
	/// attacker controls, where every such assert is a panic. This rejects the parameter ranges
	/// that reach those asserts and returns an error instead.
	///
	/// The bounds here are deliberately far tighter than what setup could technically accept.
	/// They are policy limits at a trust boundary, not statements about what the protocol
	/// supports: a caller constructing its own parameters goes through
	/// [`Self::setup_with_security_bits`] and is not restricted by them.
	///
	/// Every `DeserializeBytes` impl that rebuilds a verifier must route through here — this
	/// type's and [`ZKProver`](binius_prover::zk_config::ZKProver)'s — so the two cannot drift
	/// apart.
	pub fn from_untrusted_parts(
		constraint_system: ConstraintSystem,
		log_inv_rate: usize,
		security_bits: usize,
	) -> Result<Self, SerializationError> {
		// Zero on either yields a verifier with no FRI query phase at all;
		// `calculate_n_test_queries` asserts against exactly that.
		if log_inv_rate == 0 {
			return Err(SerializationError::InvalidConstruction {
				name: "ZKVerifier::log_inv_rate",
			});
		}
		// Bounded above as well as below. The query count scales linearly with the target, and
		// `ZKProver` turns it into one blinding wire per query, so a four-byte field left
		// unchecked buys an allocation of billions of wires. `F::DEGREE` is the natural ceiling:
		// the field-based soundness terms cap the achievable level at the field width anyway, and
		// it admits `SECURITY_BITS_WIDE` (256) exactly.
		if security_bits == 0 || security_bits > <F as ExtensionField<B1>>::DEGREE {
			return Err(SerializationError::InvalidConstruction {
				name: "ZKVerifier::security_bits",
			});
		}
		// `log_inv_rate` is not bounded by the field degree, which is the mistake an earlier
		// version of this check made. `BaseFoldVerifierCompiler::new` forms
		// `max_log_code_len = longest_oracle_message + log_inv_rate` and hands *that* to
		// `BinarySubspace::with_dim`, so a rate comfortably below `F::DEGREE` still overflows once
		// the message length is added. Three distinct failures sit in that band, all reachable
		// from a payload and all confirmed by test at `B128`:
		//
		// - rate 120-127: `assert!(dim <= F::DEGREE)` in `BinarySubspace::with_dim`
		// - rate 64: `assert!(layer_depth <= log_len)` in the Merkle scheme
		// - rate 100: no panic in release at all — the `F::BYTE_SIZE << log_code_len` shift in
		//   `fri::common` overflows `usize`, release wraps it, and a verifier is built whose FRI
		//   parameters do not match the security it reports. Debug catches this one; release does
		//   not, which makes it the worst of the three.
		//
		// Bound the rate itself instead. Real configurations use 1 or 2; the examples never
		// exceed 2. Sixteen is 65536x redundancy, already far past anything a prover would pay
		// for, and it keeps `longest_oracle_message + log_inv_rate` well inside `F::DEGREE` for
		// any constraint system that passes `MAX_WORDS_PER_SEGMENT`. Rejecting above it also
		// covers `log_inv_rate >= 2^31`, where the `as i32` cast in `calculate_n_test_queries`
		// overflows on negation.
		//
		// This is a boundary policy, not a protocol limit. `setup_with_security_bits` still
		// accepts any rate; a caller that genuinely wants a larger one is not going through here.
		if log_inv_rate > Self::MAX_UNTRUSTED_LOG_INV_RATE {
			return Err(SerializationError::InvalidConstruction {
				name: "ZKVerifier::log_inv_rate",
			});
		}
		// `ConstraintSystem::validate` only guarantees a public segment of `MIN_WORDS_PER_SEGMENT`
		// (2) words, which is short of the four a 256-bit element needs. The payload encodes
		// neither `F` nor `H`, so a constraint system written by a narrow configuration can be
		// read back as a wide one and reach the assert in `setup_with_security_bits`.
		if constraint_system.log_public_words() < log_words_per_elem::<F>() {
			return Err(SerializationError::InvalidConstruction {
				name: "ZKVerifier::log_public_words",
			});
		}

		Self::setup_with_security_bits(constraint_system, log_inv_rate, security_bits)
			.map_err(|_| SerializationError::InvalidConstruction { name: "ZKVerifier" })
	}

	/// Returns a reference to the inner IOP verifier.
	pub const fn inner_iop_verifier(&self) -> &IOPVerifier {
		&self.inner_iop_verifier
	}

	/// Returns a reference to the outer spartan IOP verifier.
	pub const fn outer_iop_verifier(&self) -> &IronSpartanIOPVerifier<F> {
		&self.outer_iop_verifier
	}

	/// Returns the witness layout of the outer Spartan constraint system.
	///
	/// The layout maps each logical wire to its position in the witness vector.
	pub fn outer_layout(&self) -> &WitnessLayout<F> {
		&self.outer_layout
	}

	/// Returns the shared handle to the outer witness layout.
	///
	/// The prover clones this `Arc` to share the layout instead of deep-cloning it.
	pub fn outer_layout_arc(&self) -> Arc<WitnessLayout<F>> {
		Arc::clone(&self.outer_layout)
	}

	/// Returns the BaseFold ZK verifier compiler.
	pub const fn basefold_compiler(&self) -> &BaseFoldVerifierCompiler<F> {
		&self.basefold_compiler
	}

	/// Returns the constraint system.
	pub const fn constraint_system(&self) -> &ConstraintSystem {
		self.inner_iop_verifier.constraint_system()
	}

	/// Returns log2 of the number of public words.
	pub const fn log_public_words(&self) -> usize {
		self.inner_iop_verifier.log_public_words()
	}

	/// Returns the log of the inverse Reed–Solomon rate this verifier was set up with.
	pub fn log_inv_rate(&self) -> usize {
		self.basefold_compiler.fri_params().rs_code().log_inv_rate()
	}

	/// Verifies a ZK proof against the constraint system.
	pub fn verify<Challenger_: Challenger>(
		&self,
		public: &[Word],
		transcript: &mut VerifierTranscript<Challenger_>,
	) -> Result<(), Error> {
		// Create BaseFold channel and wrap with outer verifier.
		let channel = self
			.basefold_compiler
			.create_channel_from_transcript::<H, Challenger_, _>(&mut *transcript);
		let mut wrapped_channel = ZKWrappedVerifierChannel::new(
			channel,
			&self.outer_iop_verifier,
			Arc::clone(&self.outer_layout),
		)?;

		// Run the inner IOP verification through the wrapped channel.
		{
			let inner_cs = self.inner_iop_verifier.constraint_system();
			let _scope = tracing::debug_span!(
				"Binius64",
				n_hidden_words = inner_cs.n_hidden_words(),
				n_bitand = inner_cs.and_constraints.len(),
				n_intmul = inner_cs.imul_constraints.len(),
			)
			.entered();

			self.inner_iop_verifier
				.verify::<F, _>(public, &mut wrapped_channel)?;
		};

		// Finish runs the outer spartan verification.
		{
			let outer_cs = self.outer_iop_verifier.constraint_system();
			let _scope = tracing::debug_span!(
				"ZK Wrapper",
				n_witness = outer_cs.n_private(),
				n_constraints = outer_cs.mul_constraints().len(),
			)
			.entered();

			wrapped_channel.finish()?;
		}

		// Defence in depth, not the primary guard: unlike the transparent path, this one already
		// rejects an unconsumed transcript before reaching here (removing this check does not make
		// `malformed_proofs_are_rejected` fail). Kept so the two verify entry points state the
		// same postcondition explicitly, and so a refactor of the outer verification cannot
		// silently drop it.
		let unread = transcript.unread_len();
		if unread != 0 {
			return Err(binius_transcript::Error::TranscriptNotEmpty { remaining: unread }.into());
		}
		Ok(())
	}

	/// Verifies a ZK signature of knowledge over `message`.
	///
	/// Binds `message` into the transcript before any other data, then runs the ordinary
	/// [`Self::verify`] checks. See [`crate::signature`] for details.
	pub fn verify_sig<Challenger_: Challenger>(
		&self,
		public: &[Word],
		message: &[u8],
		transcript: &mut VerifierTranscript<Challenger_>,
	) -> Result<(), Error> {
		crate::signature::observe_message::<H, _>(&mut transcript.observe(), message);
		self.verify(public, transcript)
	}
}

/// Serializes the seed a [`ZKVerifier`] is built from — its constraint system and
/// `log_inv_rate`. The derived state (outer constraint system, oracle specs, BaseFold compiler)
/// is recomputed on [`DeserializeBytes::deserialize`], which is cheap relative to proving.
impl<F, H> SerializeBytes for ZKVerifier<F, H>
where
	F: BinaryField + From<B8> + PackedField<Scalar = F> + ExtensionField<B1>,
	H: HashSuite,
	Output<H::LeafHash>: DeserializeBytes,
{
	fn serialize(&self, mut write_buf: impl BufMut) -> Result<(), SerializationError> {
		const VERSION: u32 = 2;
		VERSION.serialize(&mut write_buf)?;
		self.constraint_system().serialize(&mut write_buf)?;
		self.log_inv_rate().serialize(&mut write_buf)?;
		// Version 1 omitted this, so deserializing restored whatever `setup` defaulted to
		// regardless of the level the verifier was built with.
		self.security_bits().serialize(write_buf)
	}
}

impl<F, H> DeserializeBytes for ZKVerifier<F, H>
where
	F: BinaryField + From<B8> + PackedField<Scalar = F> + ExtensionField<B1>,
	H: HashSuite,
	Output<H::LeafHash>: DeserializeBytes,
{
	fn deserialize(mut read_buf: impl Buf) -> Result<Self, SerializationError> {
		// Bumped to 2 when `security_bits` joined the payload. Version 1 is rejected rather than
		// read with a defaulted level: silently restoring a different security level is the
		// failure this version exists to prevent.
		const VERSION: u32 = 2;
		let version = u32::deserialize(&mut read_buf)?;
		if version != VERSION {
			return Err(SerializationError::InvalidConstruction {
				name: "ZKVerifier::version",
			});
		}
		let constraint_system = ConstraintSystem::deserialize(&mut read_buf)?;
		let log_inv_rate = usize::deserialize(&mut read_buf)?;
		let security_bits = usize::deserialize(&mut read_buf)?;

		Self::from_untrusted_parts(constraint_system, log_inv_rate, security_bits)
	}
}

/// Error type for ZK verification.
#[derive(Debug, thiserror::Error)]
pub enum Error {
	#[error("inner verification error: {0}")]
	InnerVerification(#[from] crate::error::Error),
	#[error("outer verification error: {0}")]
	OuterVerification(#[from] binius_spartan_verifier::Error),
	#[error("constraint system error: {0}")]
	ConstraintSystem(#[from] binius_core::ConstraintSystemError),
	#[error("transcript error: {0}")]
	Transcript(#[from] binius_transcript::Error),
}
