// Copyright 2026 The Binius Developers

//! [`ZKWrappedBuilderChannel`]: records a ZK-wrapped verification as a Binius64 circuit.
//!
//! A ZK leaf is a Binius64 proof wrapped in Iron Spartan: the inner verifier runs over a
//! [`ZKWrappedVerifierChannel`], its interaction reconstructs the outer public vector, and the
//! outer Spartan proof — checked over the same BaseFold channel — enforces every constraint the
//! symbolic [`IronSpartanBuilderChannel`] recorded about that interaction. Verifying a ZK leaf
//! inside a Binius64 circuit means running that whole stack symbolically, and this channel is the
//! recording counterpart of the native wrapper: same struct shape, same methods, same order.
//!
//! ```text
//!   native verify:  ZKWrappedVerifierChannel / InstanceGenerator   over a transcript channel
//!   recording:      ZKWrappedBuilderChannel  / SymbolicInstanceGenerator over Binius64BuilderChannel
//!   replay:         ZKWrappedVerifierChannel / InstanceGenerator   over WitnessFillerChannel
//! ```
//!
//! The replay is the native channel itself: driven over a [`WitnessFillerChannel`], it runs the
//! real verification while the filler writes every transcript value into the wire the recording
//! allocated for it, and its [`InstanceGenerator`] assembles the very public vector the outer
//! proof was made against. No third implementation exists to drift.
//!
//! ## The allocation-order contract
//!
//! The outer [`WitnessLayout`] is positional. Three wire dimensions must advance identically
//! under every sibling, or `layout.get` resolves to neighbouring slots and the public vector is
//! quietly wrong:
//!
//! - **inout** — one slot per channel event, allocated *here*: per statement word, per `recv_one`,
//!   per `sample`, per oracle relation's decrypted claim. Kept in step by this file being a
//!   line-by-line sibling of `zk_wrapped_channel.rs`; a diff between the two files is the review
//!   artifact.
//! - **precommit** — one per `recv_one` (the one-time-pad key), likewise allocated here.
//! - **derived** — allocated inside the builder backend by `CircuitElem` arithmetic, on the "every
//!   input public" condition. That dimension is [`SymbolicInstanceGenerator`]'s contract with
//!   `InstanceGenerator`, tested operation-by-operation in its module.
//!
//! The oracle layer below — masking, the batched sumcheck, the combined FRI opening, the Merkle
//! climbs — is [`BaseFoldVerifierChannel`], the *same generic code* on the native, recording and
//! replay sides, so it cannot diverge between them by construction.
//!
//! ## The wiring claim rides the channel as a public value
//!
//! The inner verifier reads the prover's wiring evaluation through `recv_public_claim`, and on
//! this stack — as on the native siblings — it enters as one inout slot of the outer public
//! vector, unencrypted and with no precommit key. What ties it to the inner constraint system is
//! the `WiringEvalClaim` the recorded `verify` hands back: the caller either discharges it in
//! recorded gates (`check_symbolic`, linear in the inner circuit — what stops nesting) or keeps
//! it for the level's own batched discharge, exactly as on the plain recording path. Dropping it
//! unhandled leaves the slot claiming whatever the leaf's prover put there.
//!
//! The outer Spartan wiring evaluation that used to ride the same seam is gone as a seam: the
//! Spartan verifier evaluates its public wiring MLE inline over channel elements, which on this
//! stack lowers to recorded gates during `finish()`'s outer verification.
//!
//! ## The transpose, and what stays off this path
//!
//! The inner verifier *does* transpose public elements: `eval_rs_eq` scales a tensor-algebra
//! element per coordinate, each scaling is transpose-scale-transpose, and it runs both during the
//! constraint reduction (where slot allocation is load-bearing) and in the trace oracle's
//! transparent closure. Under the field-generic gadget each of those transposes would hint a
//! 128 x 128 coefficient matrix — measured: 32,768 free `spartan_hint` wires and 48,769
//! multiplications per transpose, and the native replay fills none of those wires. They lower
//! instead through [`SquareTranspose`](binius_spartan_verifier::wrapper::circuit_elem), which
//! [`SymbolicInstanceGenerator`] overrides with the gadget's exact allocation walk around the
//! word-level bit transpose. The ring-switch transpose of *received* elements stays free: every
//! gadget step is a no-op over value-less wires.
//!
//! `sample_bits`, `subset_sum` and `select` have no caller above the oracle layer (the FRI query
//! phase samples and selects on the Merkle channel below, where [`Binius64BuilderChannel`]
//! records real multiplexers). `sample_bits` here delegates to that inner channel, so a sampled
//! wire-word is derived in circuit like any other challenge; `subset_sum` and `select` panic
//! rather than guess at a representation. Elem-level inversions on this path invert protocol
//! constants only, so no public hint remains reachable; if that changes,
//! [`SymbolicInstanceGenerator`]'s hint allocates a `spartan_hint` input wire the native replay
//! will not fill, and the replay's very next fill fails its kind assertion: loud, not silent.
//! The recording census test pins the absence of those wires today.
//!
//! [`ZKWrappedVerifierChannel`]: binius_spartan_verifier::wrapper::ZKWrappedVerifierChannel
//! [`IronSpartanBuilderChannel`]: binius_spartan_verifier::wrapper::IronSpartanBuilderChannel
//! [`InstanceGenerator`]: binius_spartan_frontend::circuit_builder::InstanceGenerator
//! [`WitnessFillerChannel`]: crate::WitnessFillerChannel
//! [`WitnessLayout`]: binius_spartan_frontend::constraint_system::WitnessLayout

use std::{cell::RefCell, rc::Rc, sync::Arc};

use binius_core::word::Word;
use binius_field::{BinaryField128bGhash as B128, Field, util::FieldFn};
use binius_iop::{
	basefold::channel::{BaseFoldOracle, BaseFoldVerifierChannel},
	channel::{IOPVerifierChannel, OracleSpec, TransparentEvalFn},
};
use binius_ip::channel::{IPVerifierChannel, WordIPVerifierChannel};
use binius_spartan_frontend::{
	circuit_builder::WireAllocator,
	constraint_system::{WireKind, WitnessLayout},
};
use binius_spartan_verifier::{
	Error as SpartanError, IOPVerifier as SpartanIOPVerifier, wrapper::circuit_elem::CircuitElem,
};

use binius_verifier::protocols::shift::WiringEvalClaim;

use crate::{
	channel::{Binius64BuilderChannel, DelegatedClaimWires},
	merkle::ELEMENT_WORDS,
	shared::Shared,
	symbolic::{SymbolicElem, SymbolicWord},
	symbolic_instance::SymbolicInstanceGenerator,
};

/// The element this channel carries: a value in the outer public segment, as recorded gates.
type RecordingElem = CircuitElem<B128, SymbolicInstanceGenerator>;

/// Records a ZK-wrapped verification — inner Binius64 verify, outer Spartan verify, and the
/// single combined BaseFold opening — as a Binius64 circuit.
///
/// The recording sibling of
/// [`ZKWrappedVerifierChannel`](binius_spartan_verifier::wrapper::ZKWrappedVerifierChannel):
/// the inner channel is a [`BaseFoldVerifierChannel`] over a [`Binius64BuilderChannel`] instead
/// of a transcript channel, and the public vector is assembled by a
/// [`SymbolicInstanceGenerator`] instead of an `InstanceGenerator`. Every departure from the
/// native file is commented at the departure.
pub struct ZKWrappedBuilderChannel<'a> {
	inner_channel: BaseFoldVerifierChannel<'a, B128, Binius64BuilderChannel>,
	outer_verifier: &'a SpartanIOPVerifier<B128>,
	precommit_oracle: BaseFoldOracle,
	/// Records the outer public-input vector as the channel replays the inner verifier;
	/// `finish()` reads the `[constants | inout | derived]` segment for the outer verify.
	instance_gen: Rc<RefCell<SymbolicInstanceGenerator>>,
	/// The circuit under construction, for the gates this channel emits itself (the statement
	/// words' element form). The same `Shared` the inner channel and the generator record into.
	shared: Rc<Shared>,
	/// Kept for the finish-time tripwires: the channel-level allocators must land exactly on the
	/// layout's counts, or the recording walked a different interaction than the layout was
	/// compiled from.
	outer_layout: Arc<WitnessLayout<B128>>,
	/// Allocators for the InOut and Precommit segments. As on the native channel: allocating
	/// wires in interaction order is the channel's job, and the order must match the symbolic
	/// [`IronSpartanBuilderChannel`](binius_spartan_verifier::wrapper::IronSpartanBuilderChannel).
	inout_alloc: WireAllocator,
	precommit_alloc: WireAllocator,
	/// Number of outer oracles still to be received on `inner_channel` after inner verification
	/// completes (the outer verifier's non-precommit oracles — private and mask).
	n_outer_suffix_oracles: usize,
}

impl<'a> ZKWrappedBuilderChannel<'a> {
	/// Creates a new ZK-wrapped recording channel.
	///
	/// Same construction contract as the native channel: the outer precommit spec sits at
	/// position 0 of the channel specs, the remaining outer specs form the final suffix, and the
	/// outer precommit oracle is received here, before any inner interaction — on this channel
	/// that records its root onto wires and absorbs it into the in-circuit Fiat-Shamir state.
	///
	/// `outer_layout` must be the layout the ZK verifier was set up with (blinding applied), the
	/// same one the prover's witness generator used.
	///
	/// # Panics
	///
	/// Panics if the channel's oracle specs do not match the expected layout
	/// `[outer_precommit, inner..., outer_private, outer_mask]`.
	pub fn new(
		mut inner_channel: BaseFoldVerifierChannel<'a, B128, Binius64BuilderChannel>,
		outer_verifier: &'a SpartanIOPVerifier<B128>,
		outer_layout: Arc<WitnessLayout<B128>>,
	) -> Result<Self, SpartanError> {
		let outer_oracle_specs = outer_verifier.oracle_specs();
		let channel_oracle_specs = inner_channel.remaining_oracle_specs();

		let n_outer = outer_oracle_specs.len();
		let n_total = channel_oracle_specs.len();
		assert!(
			n_outer >= 1 && n_outer <= n_total,
			"outer oracle specs ({n_outer}) exceed channel oracle specs ({n_total}) or are empty"
		);
		assert_eq!(
			channel_oracle_specs[0], outer_oracle_specs[0],
			"outer precommit oracle spec must be the first spec on the channel"
		);
		let suffix_len = n_outer - 1;
		assert_eq!(
			&channel_oracle_specs[n_total - suffix_len..],
			&outer_oracle_specs[1..],
			"outer private/mask oracle specs must be the final suffix of channel specs"
		);

		// The generator records into the same circuit the builder channel does, so the whole
		// stack lands in one recording.
		let shared = inner_channel.channel().shared();

		let precommit_oracle =
			inner_channel.recv_oracle(outer_oracle_specs[0].log_msg_len, true)?;

		Ok(Self {
			inner_channel,
			outer_verifier,
			precommit_oracle,
			instance_gen: Rc::new(RefCell::new(SymbolicInstanceGenerator::new(
				Rc::clone(&shared),
				Arc::clone(&outer_layout),
			))),
			shared,
			outer_layout,
			inout_alloc: WireAllocator::new(WireKind::InOut),
			precommit_alloc: WireAllocator::new(WireKind::Precommit),
			n_outer_suffix_oracles: suffix_len,
		})
	}

	/// The claim's elements as the recording's own wires, for the level's batched discharge.
	///
	/// The wrapped counterpart of the native channel's `public_value` walk in
	/// `ZKVerifier::verify`: there the verifier holds values and reads them out to check the
	/// claim natively; here it holds recorded elements, and reads them out so a batched discharge
	/// over the same circuit can fold the claim. The result is `MonsterEvalLayout`-shaped about
	/// the INNER system, so [`crate::batch::record_batched_discharge`] consumes it unchanged.
	///
	/// # Panics
	///
	/// Panics if an element reads a precommit wire. A claim and its inputs are public-derived by
	/// construction, so a private element here means the verifier fed the claim something it
	/// should not have.
	pub fn claim_wires(&self, claim: &WiringEvalClaim<'_, RecordingElem>) -> DelegatedClaimWires {
		let lower = |elem: &RecordingElem| -> SymbolicElem {
			let mut instance_gen = self.instance_gen.borrow_mut();
			match elem {
				CircuitElem::Constant(val) => SymbolicElem::Constant(*val),
				elem => {
					let handle = elem
						.to_wire(&mut instance_gen)
						.expect("a public claim and its inputs are public wires");
					instance_gen.elem(handle).clone()
				}
			}
		};
		DelegatedClaimWires {
			inputs: claim.inputs.iter().map(&lower).collect(),
			value: lower(&claim.claimed),
		}
	}

	/// Discharges the claim in recorded Binius64 gates: evaluates the wiring multilinear over the
	/// recording's elements and asserts it equals the claimed value.
	///
	/// This is `WiringEvalClaim::check_symbolic` lowered onto the recording: the wrapped
	/// channel's own `assert_zero` is a no-op for wires (the outer verification enforces the
	/// symbolic system), so the equality is asserted on the underlying circuit builder instead.
	/// For the inner wiring multilinear the evaluation is linear in the inner circuit, which is
	/// what stops recursion nesting; [`Self::claim_wires`] with a batched discharge is the way
	/// around that.
	// The claim is taken by value on purpose and clippy cannot see why: `WiringEvalClaim` is
	// `#[must_use]` because dropping one drops a check, so discharging it has to consume it.
	// Borrowing instead would let a caller discharge and go on holding a live claim.
	#[allow(clippy::needless_pass_by_value)]
	pub fn check_claim_in_gates(&mut self, claim: WiringEvalClaim<'_, RecordingElem>) {
		let lowered = self.claim_wires(&claim);
		let eval = FieldFn::<B128>::call::<SymbolicElem>(&claim.eval_fn, &lowered.inputs);
		let diff = eval - lowered.value;
		match diff {
			SymbolicElem::Constant(c) => assert_eq!(c, B128::ZERO, "an unsatisfiable claim"),
			diff => {
				let builder = self.shared.builder();
				let (lo, hi) = diff.to_wires(builder);
				builder.assert_zero("wrapped_wiring_claim.lo", lo);
				builder.assert_zero("wrapped_wiring_claim.hi", hi);
			}
		}
	}

	/// Allocates the next inout wire, writing the recorded element into the public segment, and
	/// wraps it as an element. Allocation order must match the symbolic
	/// [`IronSpartanBuilderChannel`](binius_spartan_verifier::wrapper::IronSpartanBuilderChannel).
	fn alloc_inout_elem(&mut self, value: SymbolicElem) -> RecordingElem {
		let wire = self.inout_alloc.alloc();
		let public_wire = self.instance_gen.borrow_mut().write_inout(wire, value);
		CircuitElem::wire(&self.instance_gen, public_wire)
	}

	/// Allocates the next precommit wire (value-less to the verifier) as an element.
	fn alloc_precommit_elem(&mut self) -> RecordingElem {
		let wire = self.precommit_alloc.alloc();
		let public_wire = self.instance_gen.borrow_mut().placeholder_precommit(wire);
		CircuitElem::wire(&self.instance_gen, public_wire)
	}

	/// Consumes the channel, records the outer verification and the combined opening, and hands
	/// back the [`Binius64BuilderChannel`] for the caller to build.
	///
	/// The public vector is read before the outer verify, exactly as on the native channel, and
	/// for the same reason: the transparent closures queued onto `inner_channel` evaluate during
	/// its `finish()`, and the derived wires their arithmetic allocates then land past the
	/// layout's count, where `layout.get` returns `None` and nothing is written.
	pub fn finish(self) -> Result<Binius64BuilderChannel, SpartanError> {
		// Tripwires for the silent-misalignment hazard: writes to wires the layout does not know
		// are ignored, so a divergence in event order shows up nowhere until values are wrong.
		// The channel-level dimensions are cheap to check exactly: the interaction must have
		// allocated precisely the layout's inout and precommit wires.
		//
		// What each actually catches, from the mutation run: the inout segment is dense in the
		// layout, so OVER-allocating inout dies at the frontend's bounds assert on the first
		// out-of-range write, long before this — the inout check here is the backstop for
		// UNDER-allocation, which writes nothing out of range. Precommit wires never touch the
		// layout at all (`placeholder_precommit` resolves no slot), so for them this check is the
		// only observer in either direction; a dropped key slot is caught here and nowhere else.
		assert_eq!(
			self.inout_alloc.n_wires() as usize,
			self.outer_layout.n_inout(),
			"the recording allocated a different number of inout wires than the outer layout \
			 holds, so the interaction it walked is not the one the layout was compiled from"
		);
		assert_eq!(
			self.precommit_alloc.n_wires() as usize,
			self.outer_layout.n_precommit(),
			"the recording allocated a different number of precommit wires than the outer layout \
			 holds, so the interaction it walked is not the one the layout was compiled from"
		);

		let public = self.instance_gen.borrow().public().to_vec();

		let mut inner_channel = self.inner_channel;
		self.outer_verifier
			.verify(self.precommit_oracle, &public, &mut inner_channel)?;
		// Both the inner and outer verifications queued their oracle relations onto
		// `inner_channel`; record the single combined opening over all committed oracles now.
		// `instance_gen` stays alive in `self` for the duration (and the transparent closures
		// hold their own strong handles), so the recorded elements stay reachable.
		let builder_channel = inner_channel.finish()?;
		Ok(builder_channel)
	}
}

impl IPVerifierChannel<B128> for ZKWrappedBuilderChannel<'_> {
	type Elem = RecordingElem;

	fn recv_one(&mut self) -> Result<Self::Elem, binius_ip::channel::Error> {
		// Mirror the native channel's shape: `inout - key`. The inout carries the encrypted
		// element received in circuit (wires the challenger absorbed); the key is a precommit
		// wire the verifier does not know. The subtraction yields a private result, matching the
		// symbolic phase's private result wire — and allocates nothing, on every sibling.
		let val = self.inner_channel.recv_one()?;
		let inout = self.alloc_inout_elem(val);
		let key = self.alloc_precommit_elem();
		Ok(inout - key)
	}

	fn sample(&mut self) -> Self::Elem {
		// The inner channel derives the challenge in circuit, so the slot's element is the
		// challenger gadget's output rather than a free wire.
		let val = self.inner_channel.sample();
		self.alloc_inout_elem(val)
	}

	fn observe_one(&mut self, val: B128) -> Self::Elem {
		// Same delegation as the native channel. On this stack the call reaches
		// `Binius64BuilderChannel::observe_one`, which refuses: no caller exists on the wrapped
		// path, and which sound reading applies (circuit constant vs inout wire) is unsettled.
		let elem = self.inner_channel.observe_one(val);
		self.alloc_inout_elem(elem)
	}

	fn recv_public_claim(&mut self) -> Result<Self::Elem, binius_ip::channel::Error> {
		// Mirror the native `ZKWrappedVerifierChannel`: the claim arrives unencrypted, so it
		// enters as one inout slot of the outer public vector, with no precommit key to subtract.
		// On this stack the value is a `SymbolicElem` read from the leaf proof's wires; tying it
		// to the inner system is the caller's job, through the claim `verify` hands back.
		let val = self.inner_channel.recv_one()?;
		Ok(self.alloc_inout_elem(val))
	}

	fn assert_zero(&mut self, val: Self::Elem) -> Result<(), binius_ip::channel::Error> {
		match val {
			// A compile-time constant is checked here; a non-zero one is an unsatisfiable
			// assertion.
			CircuitElem::Constant(c) => {
				if c == B128::ZERO {
					Ok(())
				} else {
					Err(binius_ip::channel::Error::InvalidAssert)
				}
			}
			// No-op for wires: the corresponding constraint was recorded symbolically into the
			// outer system, and the outer verification recorded below enforces it over the
			// public vector this channel assembles.
			CircuitElem::Wire { .. } => Ok(()),
		}
	}
}

impl WordIPVerifierChannel<B128> for ZKWrappedBuilderChannel<'_> {
	type Word = SymbolicWord;

	/// Absorbs the statement in circuit; the packed form reaches the outer public segment through
	/// [`Self::pack_words`], as on the native channel.
	///
	/// The inner channel holds the in-circuit Fiat-Shamir state, so the words go there —
	/// becoming Binius64 *inout* wires, which is what makes the recorded circuit a statement
	/// about the statement.
	fn observe_words(&mut self, words: &[Word]) -> Vec<Self::Word> {
		self.inner_channel.observe_words(words)
	}

	fn subset_sum(&mut self, _elems: &[Self::Elem], _word: &Self::Word) -> Self::Elem {
		// A word here is a wire, and the settled sums the native channel computes need a value.
		// No caller exists above the oracle layer — the FRI query phase subsets and selects on
		// the Merkle channel below, where the builder channel records real multiplexers — so
		// this stops rather than guesses.
		panic!("subset_sum has no caller above the oracle layer on the wrapped path")
	}

	fn select(&mut self, _elems: &[Self::Elem], _word: &Self::Word) -> Self::Elem {
		panic!("select has no caller above the oracle layer on the wrapped path")
	}

	fn sample_bits(&mut self, bits: usize) -> Self::Word {
		// Mirror the native channel, which delegates to its inner channel; the sampled word is
		// derived in circuit like any other challenge.
		self.inner_channel.sample_bits(bits)
	}

	/// Writes the packed statement into the outer public segment, one inout slot per element.
	///
	/// The native siblings fixed this seam in #2167: the symbolic builder allocates an inout
	/// wire per packed element and the concrete channels fill it, so the outer circuit is built
	/// once and reused across statements. Here the statement is itself wires, and a
	/// [`SymbolicElem`] is the low and high wire of one element, so packing pairs the word wires
	/// up — the layout `pack_words_concrete` fixes — and writes each pair into its slot. It
	/// costs no gates; a trailing odd word takes the low half against a zero high half.
	fn pack_words(&mut self, words: &[Self::Word]) -> Vec<Self::Elem> {
		let shared = Rc::clone(&self.shared);
		words
			.chunks(ELEMENT_WORDS)
			.map(|chunk| {
				let builder = shared.builder();
				let lo = chunk[0].to_wire(builder);
				let hi = chunk
					.get(1)
					.map_or_else(|| builder.add_constant_64(0), |word| word.to_wire(builder));
				let elem = SymbolicElem::wires(&shared, lo, hi);
				self.alloc_inout_elem(elem)
			})
			.collect()
	}
}

impl IOPVerifierChannel<B128> for ZKWrappedBuilderChannel<'_> {
	type Oracle = BaseFoldOracle;

	fn remaining_oracle_specs(&self) -> &[OracleSpec] {
		let all = self.inner_channel.remaining_oracle_specs();
		let n_remaining_inner = all.len() - self.n_outer_suffix_oracles;
		&all[..n_remaining_inner]
	}

	fn recv_oracle(
		&mut self,
		log_msg_len: usize,
		is_witness_dependent: bool,
	) -> Result<Self::Oracle, binius_iop::channel::Error> {
		assert!(
			!self.remaining_oracle_specs().is_empty(),
			"recv_oracle called but no remaining inner oracle specs"
		);
		self.inner_channel
			.recv_oracle(log_msg_len, is_witness_dependent)
	}

	fn verify_oracle_relation(
		&mut self,
		oracle: Self::Oracle,
		transparent: TransparentEvalFn<Self::Elem>,
		claim: Self::Elem,
	) -> Result<(), binius_iop::channel::Error> {
		// As on the native channel: the prover sends the decrypted evaluation; it enters the
		// public segment as an inout wire, `claim == decrypted_claim` is attested (a no-op here,
		// but evaluating the difference keeps the derived allocation aligned with the symbolic
		// constraint system), and the relation passes on with the decrypted element.
		let decrypted_value = self.inner_channel.recv_one()?;
		let decrypted_claim = self.alloc_inout_elem(decrypted_value.clone());
		self.assert_zero(claim - decrypted_claim)?;

		// Wrap the sumcheck challenge coordinates for the transparent closure. The native
		// channel wraps concrete values as `Constant`s, whose arithmetic folds without touching
		// the generator. Here the coordinates are wires, so they are adopted into the recorder as
		// public elements — no derived slot is taken by the adoption itself — and the closure's
		// arithmetic over them both emits the gates the recorded circuit needs (the opening's
		// final checks assert over its result) and allocates derived ids past the layout's
		// count, where nothing is written; `finish()` read the public vector before any of this
		// runs. The result must be public-derived, as on the native channel.
		let instance_gen = Rc::clone(&self.instance_gen);
		let eval_fn = move |vals: &[SymbolicElem]| -> SymbolicElem {
			let wrapped = vals
				.iter()
				.map(|val| {
					let handle = instance_gen.borrow_mut().recorder_mut().adopt(val.clone());
					CircuitElem::wire(&instance_gen, Some(handle))
				})
				.collect::<Vec<_>>();

			match transparent(&wrapped) {
				CircuitElem::Constant(val) => SymbolicElem::Constant(val),
				CircuitElem::Wire {
					wire: Some(handle), ..
				} => instance_gen.borrow().elem(handle).clone(),
				CircuitElem::Wire { wire: None, .. } => panic!(
					"precondition: the transparent polynomial evaluation must depend only on \
					 public-derived values (constants or sampled challenges)"
				),
			}
		};
		self.inner_channel
			.verify_oracle_relation(oracle, Box::new(eval_fn), decrypted_value)
	}
}
