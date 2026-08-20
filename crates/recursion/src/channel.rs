// Copyright 2026 The Binius Developers

//! The channel that turns a verifier run into a circuit.

use std::{array, rc::Rc};

use binius_circuits::multiplexer::multi_wire_multiplex;
use binius_core::word::Word;
use binius_field::{BinaryField128bGhash as B128, Field, FieldOps, util::FieldFn};
use binius_frontend::{Circuit, CircuitBuilder, Wire};
use binius_hash::Blake3HashSuite;
use binius_iop::{
	merkle_channel::{self, MerkleIPVerifierChannel},
	merkle_tree::{BinaryMerkleTreeScheme, MerkleTreeScheme},
};
use binius_ip::channel::{IPVerifierChannel, WordIPVerifierChannel, select_word, subset_sum_word};

use crate::{
	challenger::Sha256Challenger,
	merkle_blake3::{self as merkle, Digest, ELEMENT_WORDS, Element},
	shared::Shared,
	symbolic::{SymbolicElem, SymbolicWord},
};

/// A Merkle commitment received by the builder channel.
///
/// The root is wires, since the prover supplies it in the proof. The shape is fixed by the
/// protocol, so it stays concrete.
#[derive(Clone)]
pub struct Commitment {
	/// The commitment root.
	pub root: Digest,
	/// Field elements in each leaf.
	pub leaf_size: usize,
	/// Base-2 logarithm of the number of leaves.
	pub depth: usize,
}

/// A compiled circuit and what a witness for it needs.
pub struct Recorded {
	/// The compiled circuit.
	pub circuit: Circuit,
	/// The wires the witness must supply, in the order the verifier reached them.
	///
	/// Across several recordings this runs proof by proof, so a replay walks it with one cursor in
	/// the same order the recordings were made.
	pub inputs: Vec<crate::shared::Input>,
}

impl Recorded {
	/// Compiles what a shared builder recorded.
	///
	/// # Panics
	///
	/// If a channel is still alive. [`SymbolicElem`] and [`SymbolicWord`] hold weak handles, so
	/// they never keep the builder alive and cannot trip this — using one after the build is what
	/// panics for them, and separately.
	fn from_shared(shared: Rc<Shared>) -> Self {
		let shared = Rc::try_unwrap(shared).unwrap_or_else(|_| {
			panic!("a channel, SymbolicElem or SymbolicWord is still holding the builder")
		});
		Self {
			inputs: shared.inputs(),
			circuit: shared.builder().build(),
		}
	}
}

/// A channel that records a verifier run as a Binius64 circuit.
///
/// Drive a verifier with this in place of a transcript channel and the result is a circuit rather
/// than a verdict. Wrap it in a `BaseFoldVerifierChannel` for the oracle layer, exactly as the
/// transcript channel is wrapped.
///
/// The builder is shared through an [`Rc`] because `IOPVerifierChannel` requires `SymbolicElem:
/// 'static`, so an element cannot borrow the builder it was built on. The frontend's
/// `CircuitBuilder` takes `&self` throughout, so no interior-mutability wrapper is needed around
/// it.
///
/// See the crate docs for what this does and does not constrain.
pub struct Binius64BuilderChannel {
	shared: Rc<Shared>,
	/// The Fiat-Shamir state, rebuilt over wires.
	///
	/// Driven in the same order the native challenger is, because both are driven by the same
	/// verifier: whatever the native transcript absorbs or samples at a call, this absorbs or
	/// samples here. Which calls absorb is not uniform — see [`Self::observe_elem`].
	challenger: Sha256Challenger,
	/// How many assertions have been recorded, so each gets a distinct name.
	n_assertions: usize,
	/// Consulted only for the layer depth an opening decommits to, so no tree is ever built.
	scheme: BinaryMerkleTreeScheme<B128, Blake3HashSuite>,
	/// Merkle verifications emitted so far, used to name subcircuits.
	n_merkle_checks: usize,
	/// Where this run's gates are emitted.
	///
	/// A handle over the same circuit as [`Self::shared`]'s, but positioned at this run's path.
	/// The naming counters below restart per run, so several runs sharing one circuit would
	/// otherwise give byte-identical names — `layer[0]`, `assert_zero[0].lo` — to different
	/// constraints, and an unsatisfied aggregate could not say which proof failed.
	///
	/// It reaches what the channel emits, which is the Merkle checks and the assertions. It does
	/// not reach gates emitted by [`SymbolicElem`] and [`SymbolicWord`]: those find the builder
	/// through their owning `Shared`, which is the root, so the verifier's field arithmetic stays
	/// unnamespaced.
	///
	/// Most of that arithmetic is unnamed and so collides with nothing, but not all of it: the
	/// symbolic layer emits named assertions of its own on the root builder — `x_times_p` and
	/// `inv_times_p` for the inverse pins, and a `square_transpose` subcircuit that fires two or
	/// three times per recorded run. Those DO collide across runs, so a failure inside one cannot
	/// say which proof it came from. An earlier version of this comment claimed the diagnostics
	/// that matter were all covered; they are not, and the gap is exactly the shape this
	/// namespacing was added to close, one layer down.
	///
	/// Diagnostics only, not soundness: every `assert_*` emits its own gate with the name in a
	/// per-gate side table, and `PathSpecTree::extend` always pushes a fresh node, so duplicate
	/// names can never merge or drop constraints.
	builder: CircuitBuilder,
	/// Whether [`compute_public_value`] hands back a claim instead of a computation.
	///
	/// [`compute_public_value`]: IPVerifierChannel::compute_public_value
	public_values: PublicValuePolicy,
	/// The claims [`compute_public_value`] left behind under a delegating policy, in the order the
	/// verifier reached them.
	///
	/// [`compute_public_value`]: IPVerifierChannel::compute_public_value
	delegated_claims: Vec<DelegatedClaimWires>,
}

/// One claim a delegating [`compute_public_value`] left behind: the point it published or held,
/// and the free value wire.
///
/// Under [`PublicValuePolicy::Delegate`] the inputs are the published inout copies; under
/// [`PublicValuePolicy::Collect`] they are the verifier's own elements. Either way the pair is
/// what a batched discharge of this circuit's claims consumes. The elements hold weak handles, so
/// keeping them does not keep the builder alive — but using them after the build panics, so parse
/// and drop them before [`AggregationRecorder::build`].
///
/// [`compute_public_value`]: IPVerifierChannel::compute_public_value
#[derive(Clone)]
pub struct DelegatedClaimWires {
	/// The claim's point: the flat public-derived inputs, in the order the claim's layout fixes.
	pub inputs: Vec<SymbolicElem>,
	/// The claimed value, on a free wire pair.
	pub value: SymbolicElem,
}

/// Records several verifier runs into one circuit.
///
/// A recursion circuit that verifies one proof is not an aggregation. This hands out a channel per
/// proof — each with its own Fiat-Shamir state, all emitting into the same circuit — and builds the
/// result once every channel has been dropped.
///
/// ```ignore
/// let recorder = AggregationRecorder::with_delegated_public_values();
/// for proved in &proofs {
///     let channel = recorder.channel();
///     // ... run the verifier over it, then drop it ...
/// }
/// let recorded = recorder.build();
/// ```
///
/// Each run appends its own statement and, under
/// [`Delegate`](PublicValuePolicy::Delegate), its own claim, so the circuit's public statement
/// names every proof it aggregated.
pub struct AggregationRecorder {
	shared: Rc<Shared>,
	public_values: PublicValuePolicy,
	/// Which run the next channel is, so each is named apart from the others.
	next_run: std::cell::Cell<usize>,
}

impl AggregationRecorder {
	/// Records with computed public values constrained.
	pub fn new() -> Self {
		Self::with_public_value_policy(PublicValuePolicy::Constrain)
	}

	/// Records with computed public values left as claims.
	///
	/// See [`PublicValuePolicy::Delegate`]: the result is sound only once the claims are
	/// discharged, one per proof aggregated.
	pub fn with_delegated_public_values() -> Self {
		Self::with_public_value_policy(PublicValuePolicy::Delegate)
	}

	/// Records with computed public values kept for this circuit's own batched discharge.
	///
	/// See [`PublicValuePolicy::Collect`]: nothing per-proof reaches the public statement, and the
	/// result is sound only once [`Self::discharge_channel`] batches the collected claims and the
	/// one collapsed claim that leaves behind is discharged.
	pub fn with_collected_public_values() -> Self {
		Self::with_public_value_policy(PublicValuePolicy::Collect)
	}

	fn with_public_value_policy(public_values: PublicValuePolicy) -> Self {
		Self {
			shared: Rc::new(Shared::new()),
			public_values,
			next_run: std::cell::Cell::new(0),
		}
	}

	/// A channel for one more proof, recording into the same circuit.
	///
	/// # Panics
	///
	/// If the previous channel is still alive. Runs must be recorded one after another: both
	/// [`Recorded::inputs`] and the public segment are laid down in the order operations happen,
	/// and a replay walks the first with one cursor while a discharger slices the second by a
	/// fixed stride. Interleaving two recordings interleaves both.
	pub fn channel(&self) -> Binius64BuilderChannel {
		assert_eq!(
			Rc::strong_count(&self.shared),
			1,
			"the previous run's channel must be dropped before the next is taken"
		);
		let run = self.next_run.get();
		self.next_run.set(run + 1);
		Binius64BuilderChannel::joining(
			Rc::clone(&self.shared),
			self.public_values,
			Some(format!("proof[{run}]")),
		)
	}

	/// A channel for the level's own batched discharge of the claims its runs collected.
	///
	/// It records into the same circuit, after the runs, under
	/// [`Delegate`](PublicValuePolicy::Delegate): the batched terminal's one combined basis
	/// evaluation becomes the level's own published claim, whatever policy the runs used. Like
	/// [`Self::channel`] it gets a fresh Fiat-Shamir state — the batched discharge is its own
	/// protocol with its own transcript — and requires the previous channel dropped.
	pub fn discharge_channel(&self) -> Binius64BuilderChannel {
		assert_eq!(
			Rc::strong_count(&self.shared),
			1,
			"the previous run's channel must be dropped before the discharge is recorded"
		);
		Binius64BuilderChannel::joining(
			Rc::clone(&self.shared),
			PublicValuePolicy::Delegate,
			Some("batched_discharge".to_string()),
		)
	}

	/// Binds the recorded leaves into an ordered chain of state transitions.
	///
	/// Aggregating k proofs shows that each verifies. It does not, on its own, say they belong
	/// together: nothing stops two leaves describing incompatible histories, so the aggregate
	/// means "these k things are true" rather than "this batch advanced the state from A to B".
	///
	/// This supplies the missing part. Each leaf's statement is expected to begin with two state
	/// roots of `root_words` words each — the root it starts from, then the root it ends at — and
	/// this asserts that consecutive leaves meet: leaf *i* starts where leaf *i-1* ended. The
	/// endpoints need no publishing; [`WordIPVerifierChannel::observe_words`] already puts every
	/// statement word on an inout wire, so a verifier reads the first leaf's prior root and the
	/// last leaf's new root straight off the aggregate's public statement.
	///
	/// Equality is free here in the way that matters: `a == b` is `a XOR b == 0`, and XOR rides
	/// the operand structure, so each link costs `root_words` ZERO constraints and no
	/// multiplications. Binding a batch is a rounding error against a ~10M-constraint leaf.
	///
	/// Returns the number of links asserted — `k - 1` for k leaves — so a caller can guard against
	/// binding a chain that has no links to assert.
	///
	/// # What this does and does not prove
	///
	/// It proves the roots **chain**. It does not prove any transition is **valid**: a leaf may
	/// claim whatever `new_root` it likes, and this only forces its successor to start there.
	/// Validity — that the new root really is the old one with the right notes inserted and
	/// nullifiers consumed — belongs to the transaction-semantics layer above this one.
	///
	/// # Panics
	///
	/// If a statement cannot hold two roots, or if the recorded statement wires do not divide
	/// evenly into `statement_len` — either means the layout passed here is not the one recorded.
	pub fn bind_state_chain(&self, statement_len: usize, root_words: usize) -> usize {
		assert!(
			statement_len >= 2 * root_words,
			"a statement of {statement_len} words cannot carry two {root_words}-word roots"
		);
		let statement_wires: Vec<Wire> = self
			.shared
			.inputs()
			.iter()
			.filter(|input| input.kind == "observe_words")
			.map(|input| input.wire)
			.collect();
		assert!(
			!statement_wires.is_empty(),
			"no statement wires recorded: bind the chain after recording the leaves, not before"
		);
		assert_eq!(
			statement_wires.len() % statement_len,
			0,
			"{} recorded statement wires do not divide into {statement_len}-word statements",
			statement_wires.len()
		);
		let builder = self.shared.builder();
		let leaves: Vec<&[Wire]> = statement_wires.chunks(statement_len).collect();
		// The chunking must recover exactly the runs recorded, or this binds the wrong thing while
		// appearing to work. Three ways that happens, all closed here: a `statement_len` that is
		// wrong but still divides (fewer, wider chunks); calling this before every leaf is recorded
		// (a prefix is bound and the shortfall shows only in the return value); and the degenerate
		// single-chunk case, which asserts nothing at all. Returning the link count leaves all three
		// to a caller who remembers to check, and silent vacuity is this code's recurring failure
		// mode, so check it here instead.
		assert_eq!(
			leaves.len(),
			self.next_run.get(),
			"the statement layout recovers {} leaves but {} were recorded",
			leaves.len(),
			self.next_run.get()
		);
		for pair in leaves.windows(2) {
			let (prev, next) = (pair[0], pair[1]);
			for word in 0..root_words {
				// `prev`'s new root is its second root; `next`'s prior root is its first.
				builder.assert_eq("state_chain", prev[root_words + word], next[word]);
			}
		}
		leaves.len().saturating_sub(1)
	}

	/// Compiles everything recorded so far.
	///
	/// # Panics
	///
	/// If any channel this handed out, or any value derived from one, is still alive.
	pub fn build(self) -> Recorded {
		Recorded::from_shared(self.shared)
	}
}

impl Default for AggregationRecorder {
	fn default() -> Self {
		Self::new()
	}
}

/// What the channel does with a value the verifier computes from public data.
///
/// The verifier reaches [`IPVerifierChannel::compute_public_value`] for values it derives rather
/// than reads, the dominant one being the constraint system's monster multilinear. Evaluating that
/// symbolically is what makes a recursion circuit grow with the *inner* circuit — 7.74 BMUL per
/// inner constraint — and so what stops recursion nesting: one level of composition measures 27x
/// in gates and 647x in BMUL, essentially all of it this one function.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PublicValuePolicy {
	/// Evaluate the function over wires, so the circuit constrains the result.
	///
	/// Sound on its own, and the reason the circuit does not nest.
	Constrain,
	/// Take the result as an input wire, leaving a claim for someone else to discharge.
	///
	/// **The recording stops depending on the inner constraint system's content.** The system
	/// reaches a recording through two doors: its constants, which are lifted onto wires and stay,
	/// and its constraints, which arrive only through the monster evaluation. This closes the
	/// second. Measured: two systems differing only in the order of two AND constraints record
	/// bit-identical delegated circuits, where under [`Constrain`](Self::Constrain) they differ.
	///
	/// So a delegated recording is a statement about a program *of that shape*, and the constraint
	/// system a discharger is handed is what picks out *which* program. That parameter is part of
	/// the verification's configuration, like a verifying key: fix it at deployment, and never
	/// derive it from anything the prover influences. There is no digest that would tighten this —
	/// absorbing one would make the circuit's challenger diverge from the native verifier's, and an
	/// unconstrained public one is a label a prover chooses.
	///
	/// **A circuit built this way is not sound on its own.** Nothing ties the wire to the function
	/// it is supposed to be the value of, so a prover chooses it freely. It is usable only with an
	/// accumulation that carries the claim to a verifier able to check it — see
	/// `docs/superpowers/specs/2026-08-17-monster-eval-delegation-design.md`. That machinery does
	/// not exist yet, so this exists to measure what it would buy, not to be deployed.
	Delegate,
	/// Take the result as a witness wire, keeping the claim for this circuit's own batched
	/// discharge to consume.
	///
	/// Where [`Delegate`](Self::Delegate) publishes each claim for someone *outside* the circuit
	/// to discharge, this keeps it internal: the value lands on a free witness wire, the claim's
	/// point is whatever elements the verifier already holds, and nothing reaches the public
	/// statement. The claims are handed to
	/// [`take_delegated_claims`](Binius64BuilderChannel::take_delegated_claims), whose caller runs
	/// a batched discharge over the same circuit and publishes only that discharge's one collapsed
	/// claim. That is what stops a level's public statement growing by one claim per child.
	///
	/// The soundness story shifts accordingly: the free value wires are constrained *through* the
	/// in-circuit batched sumcheck to the collapsed claim, so discharging that one claim
	/// discharges them all. A circuit built with this policy whose claims are never batched is as
	/// unsound as a [`Delegate`](Self::Delegate) one whose claims are never discharged.
	Collect,
}

impl Binius64BuilderChannel {
	/// Creates a channel over a fresh builder.
	///
	/// The inner statement enters through [`observe_words`] as inout wires, so the recorded circuit
	/// is a statement about that statement rather than an existential over all of them
	/// (BINIUS-433). Proof data stays on witness wires: it is bound by the challenger or by a
	/// Merkle root, and nobody checking the proof holds it.
	///
	/// [`observe_words`]: WordIPVerifierChannel::observe_words
	pub fn new() -> Self {
		Self::with_public_value_policy(PublicValuePolicy::Constrain)
	}

	/// Creates a channel that leaves computed public values as claims rather than constraining
	/// them.
	///
	/// See [`PublicValuePolicy::Delegate`] for why the result is not a sound circuit.
	pub fn with_delegated_public_values() -> Self {
		Self::with_public_value_policy(PublicValuePolicy::Delegate)
	}

	/// Creates a channel that keeps computed public values for an in-circuit batched discharge.
	///
	/// See [`PublicValuePolicy::Collect`]; the aggregation form is
	/// [`AggregationRecorder::with_collected_public_values`].
	pub fn with_collected_public_values() -> Self {
		Self::with_public_value_policy(PublicValuePolicy::Collect)
	}

	fn with_public_value_policy(public_values: PublicValuePolicy) -> Self {
		Self::joining(Rc::new(Shared::new()), public_values, None)
	}

	/// A channel recording into a circuit that may already hold other recordings.
	///
	/// The Fiat-Shamir state is fresh, which is the whole point: each proof was produced against
	/// its own transcript, so verifying several in one circuit means several challengers, not one
	/// driven several times. Sharing a challenger across proofs would derive challenges no prover
	/// ever used and leave the circuit unsatisfiable.
	fn joining(
		shared: Rc<Shared>,
		public_values: PublicValuePolicy,
		label: Option<String>,
	) -> Self {
		// A standalone recording keeps the root path, so its names are unchanged. A section within
		// an aggregate is namespaced by which proof — or which discharge — it is.
		let builder = match label {
			Some(label) => shared.builder().subcircuit(label),
			None => shared.builder().clone(),
		};
		let challenger = Sha256Challenger::new(&builder);
		Self {
			shared,
			builder,
			challenger,
			public_values,
			n_assertions: 0,
			scheme: BinaryMerkleTreeScheme::new(),
			n_merkle_checks: 0,
			delegated_claims: Vec::new(),
		}
	}

	/// Allocates a digest as circuit inputs and absorbs its 32 bytes, as a transcript message does.
	///
	/// The conventions agree here, and the agreement is load-bearing.
	/// [`digest_words`](crate::merkle_blake3::digest_words) packs a digest as eight *little-endian*
	/// bytes to a wire, and [`absorb_word`] takes exactly that — "eight stream bytes held
	/// little-endian in one wire" — reversing each 32-bit half itself on the way in. So the wire is
	/// absorbed as it stands.
	///
	/// The SHA-256 sibling could not: it packs two *big-endian* 32-bit words to a wire, the order a
	/// SHA-256 schedule consumes, so it reverses first to cancel the challenger's own reversal.
	/// Getting that wrong is silent — a replay makes the same mistake, so the circuit stays
	/// satisfiable while committing to the wrong 32 bytes and binding nothing. Do not add a
	/// reversal here on the assumption that the sibling's is missing.
	///
	/// [`absorb_word`]: crate::challenger::Sha256Challenger
	fn observe_digest(&mut self, kind: &'static str) -> Digest {
		let digest = self.input_digest(kind);
		self.challenger.observe_words(&digest);
		digest
	}

	/// Allocates a field element as circuit inputs and absorbs it, as a transcript message does.
	///
	/// A [`SymbolicElem`]'s two wires are the element's low and high halves, which is also the
	/// order 16 little-endian serialized bytes arrive in. So the pair is already the challenger's
	/// word convention and absorbs without any shuffling.
	fn observe_elem(&mut self, kind: &'static str) -> SymbolicElem {
		let element = self.input_element(kind);
		self.challenger.observe_words(&element);
		self.elem(element)
	}

	/// Consumes the channel and compiles what it recorded.
	///
	/// Every [`SymbolicElem`] and [`SymbolicWord`] derived from this channel must be dropped first:
	/// they hold weak handles to the builder, and using one afterwards panics.
	pub fn build(self) -> Recorded {
		// Hold the builder over this channel's own drop so the undischarged-claims guard runs
		// first: building a `Collect` circuit whose claims nobody took is exactly the mistake it
		// exists to catch. The clone leaves the count at one once `self` is gone, which is what
		// `from_shared` needs.
		let shared = Rc::clone(&self.shared);
		drop(self);
		Recorded::from_shared(shared)
	}

	/// Hands over the claims a delegating [`compute_public_value`] left behind, in the order the
	/// verifier reached them.
	///
	/// A caller aggregating several runs collects each run's claims after its verification and
	/// hands the lot to a batched discharge recorded over [`AggregationRecorder`]'s
	/// [`discharge_channel`](AggregationRecorder::discharge_channel).
	///
	/// [`compute_public_value`]: IPVerifierChannel::compute_public_value
	pub fn take_delegated_claims(&mut self) -> Vec<DelegatedClaimWires> {
		std::mem::take(&mut self.delegated_claims)
	}

	/// Drops the collected claims on purpose, for a circuit that will never be proved with.
	///
	/// A harness that records a run only to measure it — counting gates, pricing a phase — leaves
	/// claims behind like any other `Collect` run, but nothing is left unproven because nothing is
	/// being proved. [`Drop`] cannot tell that apart from forgetting, so this says which it is.
	///
	/// Named rather than served by calling [`take_delegated_claims`](Self::take_delegated_claims)
	/// and ignoring the result, so the exception is greppable and a reviewer can see at the call
	/// site that dropping them was a decision.
	pub fn discard_delegated_claims(&mut self) {
		self.delegated_claims.clear();
	}

	/// The claims this channel is still holding.
	///
	/// Exists so [`Drop`] can complain about the ones nobody took; see there for why that matters.
	fn undischarged_claims(&self) -> usize {
		self.delegated_claims.len()
	}

	/// Absorbs existing elements into this channel's Fiat-Shamir state, allocating nothing.
	///
	/// [`IPVerifierChannel::observe_many`] observes *concrete* values by allocating fresh input
	/// wires. A batched discharge instead binds values already on wires — its children's claims —
	/// before drawing its batching challenge, or a witness could pick claim values after seeing
	/// it. One call absorbs the whole slice, turning the challenger exactly once, which is what
	/// the native side's single scalar-slice observe does; recording, replay and the native prover
	/// must all absorb the same flat run.
	pub fn absorb_claim_elems(&mut self, elems: &[SymbolicElem]) {
		let builder = &self.builder;
		let words = elems
			.iter()
			.flat_map(|elem| {
				let (lo, hi) = elem.to_wires(builder);
				[lo, hi]
			})
			.collect::<Vec<_>>();
		self.challenger.observe_words(&words);
	}

	/// The shared circuit this channel records into.
	///
	/// For a companion recorder that must emit gates into the *same* circuit — the ZK-wrapped
	/// channel's [`SymbolicInstanceGenerator`](crate::symbolic_instance::SymbolicInstanceGenerator)
	/// — so the outer public vector it assembles and the interaction this channel records land in
	/// one recording.
	pub(crate) fn shared(&self) -> Rc<Shared> {
		Rc::clone(&self.shared)
	}

	/// Allocates the `(lo, hi)` pair one field element occupies, as circuit inputs.
	fn input_element(&mut self, kind: &'static str) -> Element {
		array::from_fn(|_| self.shared.input_wire(kind))
	}

	/// Allocates the wires one digest occupies, as circuit inputs.
	fn input_digest(&mut self, kind: &'static str) -> Digest {
		array::from_fn(|_| self.shared.input_wire(kind))
	}

	/// Lifts a wire pair to the element type the protocol sees.
	fn elem(&self, [lo, hi]: Element) -> SymbolicElem {
		SymbolicElem::wires(&self.shared, lo, hi)
	}

	/// A subcircuit named for the next Merkle verification.
	fn merkle_subcircuit(&mut self, what: &str) -> CircuitBuilder {
		// A distinct name per check keeps a failing assertion traceable to the check that broke.
		let name = format!("{what}[{}]", self.n_merkle_checks);
		self.n_merkle_checks += 1;
		self.builder.subcircuit(name)
	}
}

impl Default for Binius64BuilderChannel {
	fn default() -> Self {
		Self::new()
	}
}

impl IPVerifierChannel<B128> for Binius64BuilderChannel {
	type Elem = SymbolicElem;

	fn recv_one(&mut self) -> Result<SymbolicElem, binius_ip::channel::Error> {
		// The native reads this through `message()`, which observes what it reads. So a received
		// value is absorbed exactly like an observed one.
		Ok(self.observe_elem("recv_one"))
	}

	fn sample(&mut self) -> SymbolicElem {
		let (lo, hi) = self.challenger.sample_b128();
		self.elem([lo, hi])
	}

	/// Refuses to observe a concrete value, deliberately.
	///
	/// The native channel absorbs `val` itself. This recorded the value as a fresh *witness* wire
	/// and absorbed that instead, discarding `val` — which is the one divergence class that is not
	/// fail-closed. Every structural divergence strands the honest replay and shows up as an
	/// unsatisfiable circuit; this one leaves the circuit satisfiable with a prover-chosen wire in
	/// place of a value the protocol fixed, and no test would flip.
	///
	/// The two ways to make it sound pull in opposite directions, and which is right depends on
	/// where `val` comes from. A value the protocol fixes should be absorbed as a circuit constant.
	/// A per-instance value must go on an inout wire the verifier fills, or the recorded circuit is
	/// a circuit for one instance — the defect that made the ZK wrapper's outer constraint system
	/// statement-specific.
	///
	/// Nothing calls this, so rather than guess, it stops. A caller that appears has to decide, and
	/// the panic says what the decision is.
	fn observe_one(&mut self, _val: B128) -> SymbolicElem {
		panic!(
			"observe_one has no caller on the recorded path, so which of the two sound readings \
			 applies has never been settled: absorb `val` as a circuit constant if the protocol \
			 fixes it, or introduce it on an inout wire the verifier fills if it is per-instance. \
			 Recording it as a free witness wire — what this used to do — is neither, and is not \
			 fail-closed."
		)
	}

	/// Observes a batch, turning the channel once for the whole slice.
	///
	/// Overridden rather than left to the default loop over [`Self::observe_one`], because the two
	/// part company on an empty slice. [`VerifierTranscript`] overrides it as well, and its
	/// `observe()` is eager, so asking it to observe nothing still turns the channel and appends
	/// the sampled-byte count. The default loop's body would not run at all, and every byte after
	/// that point would differ — a circuit faithfully re-executing a protocol the native verifier
	/// is not running.
	///
	/// No protocol code in the verifier reaches this today; the statement goes in through
	/// `observe_words`, which both sides turn on. It is overridden so that changing that stays a
	/// choice rather than a silent break.
	///
	/// The empty slice is the reachable case and the reason for the override, so it is served: the
	/// channel turns and nothing is absorbed. A non-empty slice defers to [`Self::observe_one`],
	/// which refuses for the reason given there — it used to discard the values it was handed.
	///
	/// [`VerifierTranscript`]: binius_transcript::VerifierTranscript
	fn observe_many(&mut self, vals: &[B128]) -> Vec<SymbolicElem> {
		// One call, so the channel turns exactly once — including when there is nothing to absorb.
		self.challenger.observe_words(&[]);
		vals.iter().map(|&val| self.observe_one(val)).collect()
	}

	fn assert_zero(&mut self, val: SymbolicElem) -> Result<(), binius_ip::channel::Error> {
		match val {
			// A build-time constant is decided here; a non-zero one is unsatisfiable.
			SymbolicElem::Constant(c) => {
				if c == B128::ZERO {
					Ok(())
				} else {
					Err(binius_ip::channel::Error::InvalidAssert)
				}
			}
			SymbolicElem::Wires { lo, hi, .. } => {
				// Number the assertions so an unsatisfied circuit names which check failed, and
				// which half of the element it failed in.
				let n = self.n_assertions;
				self.n_assertions += 1;
				self.builder.assert_zero(format!("assert_zero[{n}].lo"), lo);
				self.builder.assert_zero(format!("assert_zero[{n}].hi"), hi);
				Ok(())
			}
		}
	}

	fn compute_public_value(
		&mut self,
		inputs: &[SymbolicElem],
		f: impl FieldFn<B128>,
	) -> SymbolicElem {
		match self.public_values {
			// Evaluated symbolically, so the circuit constrains it. For the constraint system's
			// monster multilinear that is proportional to the inner circuit's size.
			PublicValuePolicy::Constrain => f.call::<SymbolicElem>(inputs),
			// Taken as a claim. The replay computes the value natively and writes it here; nothing
			// in the circuit ties it to `f`, which is the whole point and the whole danger.
			//
			// Under `Delegate` the claim is inout, so it is visible to whoever checks the proof. A
			// claim nobody can see is one nobody can discharge, and discharging it is the entire
			// plan for making this policy sound.
			//
			// The point goes out with the value. Discharging means evaluating `f` where the
			// verifier said it was evaluated and comparing, so a value on its own is uncheckable —
			// a prover would be free to pair an honest value with a point it never used. These are
			// the challenge-derived inputs, so they are logarithmic in the circuit, and pinning
			// each to its wire costs two zero constraints.
			//
			// Under `Collect` nothing is published and nothing is pinned: the claim's point stays
			// the elements the verifier already holds, its value is one free witness wire pair,
			// and the pair goes to `take_delegated_claims` for this circuit's own batched
			// discharge to consume.
			PublicValuePolicy::Delegate | PublicValuePolicy::Collect => {
				let publish = self.public_values == PublicValuePolicy::Delegate;
				let builder = &self.builder;
				let mut claim_inputs = Vec::with_capacity(inputs.len());
				for (i, input) in inputs.iter().enumerate() {
					if publish {
						let public: Element =
							array::from_fn(|_| self.shared.inout_wire("public_value_input"));
						let (lo, hi) = input.to_wires(builder);
						builder.assert_eq_v(format!("public_value_input[{i}]"), [lo, hi], public);
						claim_inputs.push(self.elem(public));
					} else {
						claim_inputs.push(input.clone());
					}
				}
				let element: Element = if publish {
					array::from_fn(|_| self.shared.inout_wire("public_value"))
				} else {
					array::from_fn(|_| self.shared.input_wire("public_value"))
				};
				let value = self.elem(element);
				self.delegated_claims.push(DelegatedClaimWires {
					inputs: claim_inputs,
					value: value.clone(),
				});
				value
			}
		}
	}
}

/// Complains when a `Collect` run's claims are dropped instead of discharged.
///
/// Under [`Collect`](PublicValuePolicy::Collect) a claim's value sits on a free witness wire and is
/// published nowhere. If nobody takes it, nothing in the circuit ties that wire to anything and
/// that child's verification is vacuous — and, unlike [`Delegate`](PublicValuePolicy::Delegate),
/// there is no published claim for a downstream discharger to notice is missing. The artifact looks
/// identical either way, since a collapsed claim's size does not depend on how many claims went
/// into it.
///
/// The policy's own documentation calls taking them the caller's job, which is true and was the
/// only thing enforcing it. This makes forgetting loud in debug builds rather than silent.
///
/// It stands down while panicking — a caller unwinding from an earlier failure has every right to
/// drop a half-built channel — but is otherwise a hard error, in release as well as debug. It was
/// a `debug_assert` until a release run showed what that meant: the test that pins this guard
/// (`dropping_collected_inner_claims_untaken_is_loud`) passed only because the profile compiled the
/// check in, so a production build had no guard at all and no test could tell.
impl Drop for Binius64BuilderChannel {
	fn drop(&mut self) {
		assert!(
			!(self.public_values == PublicValuePolicy::Collect
				&& self.undischarged_claims() > 0
				&& !std::thread::panicking()),
			"a Collect run left {} claim(s) undischarged: their value wires are constrained by \
			 nothing, so what they claim about is unproven, and nothing downstream can tell",
			self.undischarged_claims()
		);
	}
}

impl WordIPVerifierChannel<B128> for Binius64BuilderChannel {
	type Word = SymbolicWord;

	fn observe_words(&mut self, words: &[Word]) -> Vec<SymbolicWord> {
		// The statement enters the circuit here, one input wire per word, so everything downstream
		// reads it symbolically instead of baking it in as constants. That is what makes the
		// recorded circuit verify a *statement* rather than one fixed instance of it.
		//
		// Inout, not witness: this is what the recorded circuit is a statement *about*. As witness
		// wires it would prove only that some statement and some proof verify together, which any
		// valid proof of anything satisfies — useless to aggregate. As inout they are fixed by
		// whoever checks the proof.
		//
		// Absorbing them is separate and still needed: it ties them to the challenges, so they
		// cannot be varied against a fixed transcript. A word wire is eight little-endian bytes,
		// which is how the native writes one.
		let wires = words
			.iter()
			.map(|_| self.shared.inout_wire("observe_words"))
			.collect::<Vec<_>>();
		self.challenger.observe_words(&wires);
		wires
			.into_iter()
			.map(|wire| SymbolicWord::wire(&self.shared, wire))
			.collect()
	}

	fn subset_sum(&mut self, elems: &[SymbolicElem], word: &SymbolicWord) -> SymbolicElem {
		assert!(elems.len() <= Word::BITS); // precondition

		// A word fixed while the circuit is built decides the selection there too, so it costs no
		// gates. `fold_coset` reaches this on every round of the terminal fold, where the coset
		// index is a constant.
		if let SymbolicWord::Constant(word) = word {
			return subset_sum_word(elems, *word);
		}

		// Each element is kept or dropped by its own bit, and the survivors are summed. The sum is
		// XOR, which the constraint system absorbs, so the cost is the keep-or-drop.
		let builder = &self.builder;
		let (zero_lo, zero_hi) = SymbolicElem::zero().to_wires(builder);
		(0..elems.len())
			.map(|bit| {
				// Move the bit into the most significant position, where `select` reads it.
				let sel = (word.clone() << (Word::BITS - 1 - bit) as u32).to_wire(builder);
				let (lo, hi) = elems[bit].to_wires(builder);
				SymbolicElem::wires(
					&self.shared,
					builder.select(sel, lo, zero_lo),
					builder.select(sel, hi, zero_hi),
				)
			})
			.sum()
	}

	fn select(&mut self, elems: &[SymbolicElem], word: &SymbolicWord) -> SymbolicElem {
		assert!(!elems.is_empty() && elems.len().is_power_of_two()); // precondition

		// As in `subset_sum`, a constant index picks its element while the circuit is built.
		if let SymbolicWord::Constant(word) = word {
			return select_word(elems, *word);
		}

		// One multiplexer over the `(lo, hi)` pairs, which is the same select-gate tree per wire
		// position with the index bits read inside.
		let builder = &self.builder;
		let pairs = elems
			.iter()
			.map(|elem| {
				let (lo, hi) = elem.to_wires(builder);
				[lo, hi]
			})
			.collect::<Vec<_>>();
		let groups = pairs.iter().map(|pair| pair.as_slice()).collect::<Vec<_>>();
		let sel = word.to_wire(builder);
		let selected = multi_wire_multiplex(builder, &groups, sel);
		SymbolicElem::wires(&self.shared, selected[0], selected[1])
	}

	fn sample_bits(&mut self, bits: usize) -> SymbolicWord {
		// The gadget masks to `bits` with a real gate, so the result provably lies below `2^bits`
		// and a query index needs no separate range check.
		let wire = self.challenger.sample_bits(bits);
		SymbolicWord::wire(&self.shared, wire)
	}

	fn pack_words(&mut self, words: &[SymbolicWord]) -> Vec<SymbolicElem> {
		// A `SymbolicElem` *is* the low and high wire of a 128-bit element, and a word fills half
		// of it, so packing is pairing the wires up. It costs no gates, and a trailing odd word
		// takes the low half against a zero high half.
		let builder = &self.builder;
		words
			.chunks(ELEMENT_WORDS)
			.map(|chunk| {
				let lo = chunk[0].to_wire(builder);
				let hi = chunk
					.get(1)
					.map_or_else(|| builder.add_constant_64(0), |word| word.to_wire(builder));
				SymbolicElem::wires(&self.shared, lo, hi)
			})
			.collect()
	}
}

impl MerkleIPVerifierChannel<B128> for Binius64BuilderChannel {
	type Commitment = Commitment;

	fn recv_merkle_commitment(
		&mut self,
		leaf_size: usize,
		depth: usize,
	) -> Result<Commitment, merkle_channel::Error> {
		// `Blake3HashSuite` gives leaves and inner nodes no domain separation: a node is plain
		// `blake3` over its two 32-byte children concatenated, and a leaf is plain `blake3` over its
		// elements, so a four-element leaf hashes identically to some node. That is NOT hypothetical
		// here — the plain recursion path commits with four-element leaves, and an assertion added on
		// the assumption it did not fired across six tests in 0.02s.
		//
		// What makes it safe is structural, and worth stating because the obvious guard is the wrong
		// one: both `leaf_size` and `depth` come from the oracle spec, not from the proof, and
		// `verify_opening` asserts the branch is exactly `tree_depth - layer_depth` long. A prover
		// cannot offer a node where a leaf is expected without changing how many levels are climbed,
		// and that count is fixed and checked. The SHA-256 sibling does not rely on this — it
		// domain-separates via its compression IV — so the property is BLAKE3-specific and would be
		// worth revisiting if either dimension ever became prover-influenced.

		// The native reads a root through `message()`, so it is absorbed. The layer, branch and
		// leaf digests below are not: those come from `decommitment()`, which reads without
		// observing, because the root already binds them.
		let root = self.observe_digest("merkle_root");
		Ok(Commitment {
			root,
			leaf_size,
			depth,
		})
	}

	/// Opens the commitment at every query index, returning the elements the opened leaves hold.
	///
	/// The opened values stay circuit inputs, since they are proof data.
	/// They stop being *free*: each leaf is hashed and climbed to a layer the root fixes.
	///
	/// An opening is verified at the index reduced modulo the leaf count, since the index is a wire
	/// and the multiplexer addressing the layer reads only `ceil(log2(N))` selector bits.
	///
	/// That reduction is a no-op, which is what BINIUS-470 asked for. [`sample_bits`] masks with a
	/// real gate, so an index provably lies below `2^bits`, and every caller shifts it to exactly
	/// the width of the tree it addresses: an input oracle by its `log_lift` against a depth of
	/// `index_bits - log_lift`, a FRI round by its arity against `index_bits` less the arities
	/// consumed so far, and the terminal codeword by all of them. The fit is exact at each step,
	/// with no slack.
	///
	/// It is exact rather than slack by construction, which is worth a word of caution: the native
	/// channel *asserts* an index is in range and aborts otherwise, while this one silently
	/// reduces. Nothing reaches that today. But a parameter change that broke the fit above would
	/// stop the native verifier in testing and leave this one quietly verifying a different leaf
	/// than the transcript named.
	///
	/// [`sample_bits`]: WordIPVerifierChannel::sample_bits
	fn recv_openings(
		&mut self,
		commitment: &Commitment,
		indices: &[SymbolicWord],
	) -> Result<Vec<SymbolicElem>, merkle_channel::Error> {
		let tree_depth = commitment.depth;
		// The same rule the native verifier applies, so both sides stop climbing at the same level.
		let layer_depth = self.scheme.optimal_verify_layer(indices.len(), tree_depth);

		// One internal layer, folded to the root once and then shared by every climb below.
		let layer = (0..1 << layer_depth)
			.map(|_| self.input_digest("merkle_layer"))
			.collect::<Vec<_>>();
		let builder = self.merkle_subcircuit("layer");
		merkle::verify_layer(&builder, commitment.root, &layer);

		// Every query then climbs from its own leaf up to that layer.
		let mut values = Vec::with_capacity(indices.len() * commitment.leaf_size);
		for index in indices {
			let leaf = (0..commitment.leaf_size)
				.map(|_| self.input_element("opening"))
				.collect::<Vec<_>>();
			let branch = (0..tree_depth - layer_depth)
				.map(|_| self.input_digest("merkle_branch"))
				.collect::<Vec<_>>();

			// Hashes the leaf, climbs the branch, then matches the layer entry the index addresses.
			let builder = self.merkle_subcircuit("opening");
			let index = index.to_wire(&builder);

			// The climb consumes one index bit per level and the remainder addresses the layer, so
			// the index must fit in `tree_depth` bits. `sample_bits` masks to its own width with a
			// real gate, so an index is never wider than it was sampled — but nothing ties that
			// width to THIS commitment's depth. The fit is `index_bits() - sum(fold arities)`
			// against `tree_depth`, maintained across FRI rounds in `fri/verify.rs` and asserted
			// nowhere. Were it ever to drift high, `layer_index` would run past the layer and the
			// multiplexer would select on the low bits: the circuit would verify a leaf at a
			// different position than the transcript named, and stay satisfiable doing it.
			//
			// Both sides of the fit are protocol parameters, so no prover reaches this — it is a
			// parameter-change hazard, not an attack. Constraining it here is a shift and one
			// assertion per opening against a leaf of millions, and it turns a silent wrong answer
			// into an unsatisfiable circuit. Tracking the width in `SymbolicWord` instead would
			// carry provenance through every word in the channel to prove the same thing.
			builder.assert_zero(
				"index_fits_tree_depth",
				builder.shr(index, tree_depth as u32),
			);
			merkle::verify_opening(
				&builder,
				index,
				&leaf,
				layer_depth,
				tree_depth,
				&layer,
				&branch,
			);
			values.extend(leaf.into_iter().map(|element| self.elem(element)));
		}
		Ok(values)
	}

	/// Receives the whole committed vector, checked by rebuilding its tree.
	///
	/// The data arrives in the clear, so there is no path to climb: the tree is rebuilt over it.
	fn recv_committed_vector(
		&mut self,
		commitment: &Commitment,
	) -> Result<Vec<SymbolicElem>, merkle_channel::Error> {
		// One leaf's worth of elements per leaf, across every leaf of the tree.
		let len = commitment.leaf_size << commitment.depth;
		let data = (0..len)
			.map(|_| self.input_element("committed_vector"))
			.collect::<Vec<_>>();

		let builder = self.merkle_subcircuit("vector");
		merkle::verify_vector(&builder, commitment.root, &data, commitment.leaf_size);

		Ok(data.into_iter().map(|element| self.elem(element)).collect())
	}
}
