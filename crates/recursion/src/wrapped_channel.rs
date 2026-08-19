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
//! ## `compute_public_value` is computed, never hinted
//!
//! The native wrapper computes a delegated public value natively and writes it into its derived
//! slot; nothing else constrains it — the slot *is* the claim. Recording it as a wire the witness
//! supplies (any form of `hint`) would let the prover choose it, and a chosen value propagates:
//! the inner monster's leverage is `expected_eval = trace_eval * monster_eval` in the shift
//! reduction (`verifier/src/protocols/shift/verify.rs`), so a free monster wire buys a free
//! expected evaluation. The outer wiring eval has the same shape one layer up, where `public_eval`
//! feeds `private_claim = batched_sum - public_eval - precommit_claim`. Either way the choice is
//! not local to the slot. Here the value is evaluated in recorded gates over [`SymbolicElem`]s —
//! [`FieldFn::call`] with the recorder's element type — and enters the public vector through
//! [`SymbolicInstanceGenerator::derive_computed`], which allocates the one derived slot the
//! siblings allocate and takes the caller's computed element rather than a free wire.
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
//! records real multiplexers). `sample_bits` here panics rather than guessing at a
//! representation for a sampled wire-word. Elem-level inversions on this path invert protocol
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
use binius_ip::channel::{IPVerifierChannel, WordIPVerifierChannel, select_word, subset_sum_word};
use binius_spartan_frontend::{
	circuit_builder::WireAllocator,
	constraint_system::{WireKind, WitnessLayout},
};
use binius_spartan_verifier::{
	Error as SpartanError, IOPVerifier as SpartanIOPVerifier,
	wrapper::{circuit_elem::CircuitElem, word::WrapperWord},
};

use crate::{
	channel::{Binius64BuilderChannel, DelegatedClaimWires, PublicValuePolicy},
	shared::Shared,
	symbolic::SymbolicElem,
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
	/// What [`compute_public_value`](IPVerifierChannel::compute_public_value) does with the inner
	/// monster: evaluate it in recorded gates, or take it as a claim for a batched discharge.
	public_values: PublicValuePolicy,
	/// The claims a collecting [`compute_public_value`] left behind, in the order the verifier
	/// reached them. Guarded: dropping them untaken is the mistake the wrapper's Drop complains
	/// about, because an undischarged claim's value wire is constrained by nothing.
	///
	/// [`compute_public_value`]: IPVerifierChannel::compute_public_value
	delegated_claims: CollectedClaims,
}

/// The collected claims, with a drop guard.
///
/// Under [`PublicValuePolicy::Collect`] a claim's value sits on a free witness wire and is
/// published nowhere; it is redeemed only by the batched discharge the caller runs over the same
/// circuit. Forgetting to take the claims leaves that wire constrained by nothing, and — unlike
/// `Delegate` — nothing downstream can tell. This is the same complaint
/// [`Binius64BuilderChannel`]'s own drop guard makes, carried on the field rather than the
/// channel so `finish()` can still move the channel's other fields out.
#[derive(Default)]
struct CollectedClaims(Vec<DelegatedClaimWires>);

impl Drop for CollectedClaims {
	fn drop(&mut self) {
		// A hard error in release too, not a `debug_assert`: a guard that vanishes from the
		// build that matters is not a guard, and the test pinning it cannot see the difference.
		assert!(
			self.0.is_empty() || std::thread::panicking(),
			"a Collect run left {} inner-monster claim(s) undischarged: their value wires are \
			 constrained by nothing until a batched discharge consumes them, so take the claims \
			 (take_delegated_claims) before finishing",
			self.0.len()
		);
	}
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
		inner_channel: BaseFoldVerifierChannel<'a, B128, Binius64BuilderChannel>,
		outer_verifier: &'a SpartanIOPVerifier<B128>,
		outer_layout: Arc<WitnessLayout<B128>>,
	) -> Result<Self, SpartanError> {
		Self::with_public_value_policy(
			inner_channel,
			outer_verifier,
			outer_layout,
			PublicValuePolicy::Constrain,
		)
	}

	/// Creates a recording channel that takes the inner monster as a claim for a batched
	/// discharge, instead of evaluating it in recorded gates.
	///
	/// See [`PublicValuePolicy::Collect`]: the resulting circuit is sound only once the claims —
	/// [`Self::take_delegated_claims`], before [`Self::finish`] — are consumed by a batched
	/// discharge recorded over the same circuit. The claims are `MonsterEvalLayout`-shaped about
	/// the INNER system, so [`crate::batch::record_batched_discharge`] consumes them unchanged.
	/// The replay must run its filler channel with the same policy
	/// ([`crate::WitnessFillerChannel::with_collected_public_values`]) or the wire cursor
	/// misaligns loudly.
	pub fn with_collected_public_values(
		inner_channel: BaseFoldVerifierChannel<'a, B128, Binius64BuilderChannel>,
		outer_verifier: &'a SpartanIOPVerifier<B128>,
		outer_layout: Arc<WitnessLayout<B128>>,
	) -> Result<Self, SpartanError> {
		Self::with_public_value_policy(
			inner_channel,
			outer_verifier,
			outer_layout,
			PublicValuePolicy::Collect,
		)
	}

	fn with_public_value_policy(
		mut inner_channel: BaseFoldVerifierChannel<'a, B128, Binius64BuilderChannel>,
		outer_verifier: &'a SpartanIOPVerifier<B128>,
		outer_layout: Arc<WitnessLayout<B128>>,
		public_values: PublicValuePolicy,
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
			public_values,
			delegated_claims: CollectedClaims::default(),
		})
	}

	/// Hands over the claims a collecting [`compute_public_value`] left behind, in the order the
	/// verifier reached them — the wrapped counterpart of
	/// [`Binius64BuilderChannel::take_delegated_claims`]. Call after the inner verification and
	/// before [`Self::finish`]; the claims' elements hold weak handles, so parse them before the
	/// recording is built.
	///
	/// [`compute_public_value`]: IPVerifierChannel::compute_public_value
	pub fn take_delegated_claims(&mut self) -> Vec<DelegatedClaimWires> {
		std::mem::take(&mut self.delegated_claims.0)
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

	fn compute_public_value(&mut self, inputs: &[Self::Elem], f: impl FieldFn<B128>) -> Self::Elem {
		// THE departure from the native channel, and the one that must not regress: the native
		// computes this natively via the generator's `hint_varsize`; under the symbolic generator
		// a hint is a free wire the witness supplies, and nothing else constrains a delegated
		// public value — it IS the claim. So the value is evaluated in recorded gates over the
		// recorder's elements, and `derive_computed` gives it the single derived slot the
		// siblings allocate. See the module docs.
		let sym_inputs: Option<Vec<SymbolicElem>> = {
			let mut instance_gen = self.instance_gen.borrow_mut();
			inputs
				.iter()
				.map(|elem| {
					let wire = elem.to_wire(&mut instance_gen);
					wire.map(|handle| instance_gen.elem(handle).clone())
				})
				.collect()
		};
		// A private input: the siblings' `hint_varsize` allocates no derived slot there, and no
		// gates could compute the value anyway — the result is private, like theirs.
		let Some(sym_inputs) = sym_inputs else {
			return CircuitElem::wire(&self.instance_gen, None);
		};
		let value = match self.public_values {
			// Evaluated in recorded gates, so the circuit constrains it. For the inner monster
			// this is linear in the inner circuit, which is what stops recursion nesting.
			PublicValuePolicy::Constrain => f.call::<SymbolicElem>(&sym_inputs),
			// Taken as a claim: the value lands on a free witness wire pair — filled by a
			// collecting replay — and the (point, value) pair goes to `take_delegated_claims`
			// for the caller's batched discharge to consume. Until that discharge runs, nothing
			// constrains the wire; see `CollectedClaims`.
			//
			// The derived slot below is allocated either way, so the outer layout walk is
			// policy-invariant; only the element written into it changes.
			PublicValuePolicy::Collect => {
				let lo = self.shared.input_wire("public_value");
				let hi = self.shared.input_wire("public_value");
				let value = SymbolicElem::wires(&self.shared, lo, hi);
				self.delegated_claims.0.push(DelegatedClaimWires {
					inputs: sym_inputs.clone(),
					value: value.clone(),
				});
				value
			}
			// The published form of the inner-monster claim belongs to the plain path; nothing
			// commissions it here, and an untested arm would be a liability rather than symmetry.
			PublicValuePolicy::Delegate => unimplemented!(
				"Delegate is not plumbed for the wrapped channel's inner monster; use Collect \
				 with a batched discharge, or Constrain"
			),
		};
		let out_wire = self.instance_gen.borrow_mut().derive_computed(value);
		CircuitElem::wire(&self.instance_gen, out_wire)
	}
}

impl WordIPVerifierChannel<B128> for ZKWrappedBuilderChannel<'_> {
	type Word = WrapperWord<B128, SymbolicInstanceGenerator>;

	/// Absorbs the statement in circuit, then places it in the outer public segment.
	///
	/// As on the native channel, the statement plays two roles. The inner channel holds the
	/// in-circuit Fiat-Shamir state, so the words go there first — becoming Binius64 *inout*
	/// wires, which is what makes the recorded circuit a statement about the statement. And the
	/// outer constraint system carries the statement on its own inout wires, so each word's
	/// element form — its bits at basis positions `[0, Word::BITS)`, the recorded counterpart of
	/// `statement_word_value` — is written into the public segment here, in the order the
	/// symbolic builder allocated.
	fn observe_words(&mut self, words: &[Word]) -> Vec<Self::Word> {
		let absorbed = self.inner_channel.observe_words(words);
		// A local handle, so the closure can hold the builder and `self` at once.
		let shared = Rc::clone(&self.shared);
		absorbed
			.into_iter()
			.map(|word| {
				let builder = shared.builder();
				let lo = word.to_wire(builder);
				let hi = builder.add_constant_64(0);
				let elem = SymbolicElem::wires(&shared, lo, hi);
				WrapperWord::Symbolic(self.alloc_inout_elem(elem))
			})
			.collect()
	}

	fn subset_sum(&mut self, elems: &[Self::Elem], word: &Self::Word) -> Self::Elem {
		subset_sum_word(elems, concrete(word, "subset_sum"))
	}

	fn select(&mut self, elems: &[Self::Elem], word: &Self::Word) -> Self::Elem {
		select_word(elems, concrete(word, "select"))
	}

	fn sample_bits(&mut self, _bits: usize) -> Self::Word {
		// The native channel wraps the concretely sampled word. Here a sampled word is a wire,
		// and `WrapperWord` deliberately has no way to carry one: its `Concrete` is protocol
		// data a circuit may embed, its `Symbolic` is the statement, and a sampled index is
		// neither. No caller exists above the oracle layer — the FRI query phase samples on the
		// Merkle channel below, where the builder channel records a real masked sample — so this
		// stops rather than guesses. A caller that appears has to decide how a sampled wire-word
		// is carried and indexed by.
		panic!(
			"sample_bits has no caller above the oracle layer on the wrapped path; a sampled \
			 word here is a wire, which WrapperWord cannot carry — decide its representation \
			 before wiring one through"
		)
	}

	fn pack_words(&mut self, words: &[Self::Word]) -> Vec<Self::Elem> {
		binius_spartan_verifier::wrapper::word::pack_words(words)
	}
}

/// The concrete value of a word the protocol fixes, for the operations that index by it.
///
/// Same guard as the native channels: reaching here with the statement would index by
/// per-instance data. On this channel it is doubly unreachable — no caller above the oracle
/// layer indexes at all — but the failure stays named rather than silent.
fn concrete(word: &WrapperWord<B128, SymbolicInstanceGenerator>, method: &str) -> Word {
	match word {
		WrapperWord::Concrete(word) => *word,
		WrapperWord::Symbolic(_) => panic!(
			"{method} indexes by a word, so the word must be one the protocol fixes; a statement \
			 word here would make the recorded circuit depend on the instance"
		),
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
