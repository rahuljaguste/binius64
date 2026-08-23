// Copyright 2026 The Binius Developers

//! The channel that turns a verifier run into a circuit.

use std::{array, rc::Rc};

use binius_circuits::{bytes::swap_bytes_32, multiplexer::multi_wire_multiplex};
use binius_core::word::Word;
use binius_field::{BinaryField128bGhash as B128, Field, FieldOps};
use binius_frontend::{Circuit, CircuitBuilder, Wire};

use binius_iop::{
	merkle_channel::{self, MerkleIPVerifierChannel},
	merkle_tree::{BinaryMerkleTreeScheme, MerkleTreeScheme},
};
use binius_ip::channel::{IPVerifierChannel, WordIPVerifierChannel, select_word, subset_sum_word};

use binius_verifier::delegated_batch::ClaimsBound;

use crate::{
	challenger::Sha256Challenger,
	merkle::{Digest, ELEMENT_WORDS, Element},
	merkle_gadget::{Blake3Merkle, MerkleGadget},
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
		// `build()` consumes the builder and demands sole ownership, so take an owned handle and
		// release the `Shared` that holds the original before building it.
		let inputs = shared.inputs();
		let owned = shared.builder().clone();
		drop(shared);
		Self {
			inputs,
			circuit: owned.build(),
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
pub struct Binius64BuilderChannel<M: MerkleGadget = Blake3Merkle> {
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
	scheme: BinaryMerkleTreeScheme<B128, M::Suite>,
	/// Merkle verifications emitted so far, used to name subcircuits.
	n_merkle_checks: usize,
	/// How many words [`Self::bind_public`] has bound, so bindings are numbered across calls.
	n_public: usize,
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
}

/// One claim for a batched discharge: the point's elements and the claimed value, as the run's
/// wires.
///
/// A recorded verification returns its wiring claim as a
/// [`WiringEvalClaim`](binius_verifier::protocols::shift::WiringEvalClaim) over [`SymbolicElem`]s;
/// converting it here keeps the pair the batched discharge consumes and sheds the evaluation
/// function, whose check the batch takes over — which is the one place shedding it is sound.
/// The elements hold weak handles, so keeping them does not keep the builder alive — but using
/// them after the build panics, so parse and drop them before [`AggregationRecorder::build`].
#[derive(Clone)]
pub struct DelegatedClaimWires {
	/// The claim's point: the flat public-derived inputs, in the order the claim's layout fixes.
	pub inputs: Vec<SymbolicElem>,
	/// The claimed value's wire pair.
	pub value: SymbolicElem,
}

impl From<binius_verifier::protocols::shift::WiringEvalClaim<'_, SymbolicElem>>
	for DelegatedClaimWires
{
	fn from(claim: binius_verifier::protocols::shift::WiringEvalClaim<'_, SymbolicElem>) -> Self {
		Self {
			inputs: claim.inputs.clone(),
			value: claim.claimed,
		}
	}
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
		Binius64BuilderChannel::joining(Rc::clone(&self.shared), Some(format!("proof[{run}]")))
	}

	/// The policy this recorder was built with — what its caller does with each run's wiring
	/// claim. The channel no longer branches on it: the claim comes back from `verify` itself,
	/// and the caller constrains, publishes or collects it.
	pub const fn policy(&self) -> PublicValuePolicy {
		self.public_values
	}

	/// A channel for the level's own batched discharge of the claims its runs collected.
	///
	/// It records into the same circuit, after the runs: the batched terminal's one combined
	/// basis evaluation is published ([`crate::batch::record_batched_discharge`] does it) as the
	/// level's own collapsed claim, whatever policy the runs used. Like [`Self::channel`] it gets
	/// a fresh Fiat-Shamir state — the batched discharge is its own protocol with its own
	/// transcript — and requires the previous channel dropped.
	/// `own_claims` is how many of the batch's claims came from THIS recorder's runs — all of them
	/// for a single-system discharge, the *fresh* ones for a grouped level that also carries
	/// inherited claims. It must equal the number of runs recorded, and this is where that is
	/// checked, because it is the only place both numbers exist.
	///
	/// Under [`Collect`](PublicValuePolicy::Collect) a run whose claim reaches no batch is
	/// unconstrained, and that run's verification is then vacuous while the circuit still proves
	/// and verifies. The policy's own doc says so; nothing enforced it, and a driver that collected
	/// claims for two of three runs compiled, replayed and proved cleanly.
	pub fn discharge_channel(&self, own_claims: usize) -> Binius64BuilderChannel {
		assert_eq!(
			Rc::strong_count(&self.shared),
			1,
			"the previous run's channel must be dropped before the discharge is recorded"
		);
		assert_eq!(
			own_claims,
			self.next_run.get(),
			"every recorded run's claim must reach the batch, or that run's verification is \
			 vacuous: {own_claims} claims against {} runs",
			self.next_run.get(),
		);
		Binius64BuilderChannel::joining(
			Rc::clone(&self.shared),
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

/// What a recording's caller does with the wiring claim each verified proof leaves behind.
///
/// A recorded `verify` returns a
/// [`WiringEvalClaim`](binius_verifier::protocols::shift::WiringEvalClaim): the prover's wiring
/// evaluation with the function that would recompute it. Evaluating that function symbolically is
/// what makes a recursion circuit grow with the *inner* circuit — 7.74 BMUL per inner constraint —
/// and so what stops recursion nesting: one level of composition measures 27x in gates and 647x in
/// BMUL, essentially all of it this one function. The channel no longer intercepts anything; this
/// names the caller's choice, and [`AggregationRecorder`] carries it so a driver and its replay
/// agree on the flow.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PublicValuePolicy {
	/// Discharge each claim in constraints (`check_symbolic`), so the circuit carries the
	/// evaluation.
	///
	/// Sound on its own, and the reason the circuit does not nest.
	Constrain,
	/// Publish each claim ([`Binius64BuilderChannel::publish_claim`]), leaving it for someone
	/// outside the circuit to discharge.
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
	/// derive it from anything the prover influences. No digest *inside* the protocol would tighten
	/// this — absorbing one would make the circuit's challenger diverge from the native verifier's,
	/// and an unconstrained public one is a label a prover chooses. Outside it, one does:
	/// [`binius_verifier::deployment`] pins the system against an identity the configuration
	/// records, which is what the dischargers now take.
	///
	/// **A circuit built this way is not sound on its own.** Nothing ties the wire to the function
	/// it is supposed to be the value of, so a prover chooses it freely. It is sound only once
	/// something carries the claim to a verifier able to check it —
	/// [`binius_verifier::delegated_claim::discharge_all`] does that natively, and
	/// [`crate::batch::record_batched_discharge`] does it in circuit for a whole level at once. A
	/// recording whose claims nobody discharges proves strictly less than it appears to.
	Delegate,
	/// Keep each claim ([`DelegatedClaimWires::from`]) for this circuit's own batched discharge
	/// to consume.
	///
	/// Where [`Delegate`](Self::Delegate) publishes each claim for someone *outside* the circuit
	/// to discharge, this keeps it internal: the claimed value stays on the witness wires
	/// `recv_public_claim` read it onto, the claim's point is whatever elements the verifier
	/// already holds, and nothing reaches the public statement. The caller keeps the claims and
	/// runs a batched discharge over the same circuit
	/// ([`crate::batch::record_batched_discharge`]), which publishes only that discharge's one
	/// collapsed claim. That is what stops a level's public statement growing by one claim per
	/// child.
	///
	/// The soundness story shifts accordingly: the claim wires are constrained *through* the
	/// in-circuit batched sumcheck to the collapsed claim, so discharging that one claim
	/// discharges them all. A circuit built with this policy whose claims are never batched is as
	/// unsound as a [`Delegate`](Self::Delegate) one whose claims are never discharged.
	Collect,
}

impl<M: MerkleGadget> Binius64BuilderChannel<M> {
	/// Creates a channel over a fresh builder.
	///
	/// The inner statement enters through [`observe_words`] as inout wires, so the recorded circuit
	/// is a statement about that statement rather than an existential over all of them
	/// (BINIUS-433). Proof data stays on witness wires: it is bound by the challenger or by a
	/// Merkle root, and nobody checking the proof holds it.
	///
	/// [`observe_words`]: WordIPVerifierChannel::observe_words
	pub fn new() -> Self {
		Self::joining(Rc::new(Shared::new()), None)
	}

	/// A channel recording into a circuit that may already hold other recordings.
	///
	/// The Fiat-Shamir state is fresh, which is the whole point: each proof was produced against
	/// its own transcript, so verifying several in one circuit means several challengers, not one
	/// driven several times. Sharing a challenger across proofs would derive challenges no prover
	/// ever used and leave the circuit unsatisfiable.
	fn joining(shared: Rc<Shared>, label: Option<String>) -> Self {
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
			n_assertions: 0,
			scheme: BinaryMerkleTreeScheme::new(),
			n_merkle_checks: 0,
			n_public: 0,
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
		// The challenger takes eight stream bytes held little-endian in a wire. SHA-256 packs a
		// digest as two big-endian 32-bit words and so must reverse to cancel the challenger's own
		// reversal; BLAKE3 already packs little-endian and must not. Getting this wrong is silent
		// — a replay repeats the mistake, so the circuit stays satisfiable while committing to the
		// wrong 32 bytes and binding nothing.
		if M::ABSORB_NEEDS_SWAP {
			let builder = &self.builder;
			let stream: Digest = digest.map(|wire| swap_bytes_32(builder, wire));
			self.challenger.observe_words(&stream);
		} else {
			self.challenger.observe_words(&digest);
		}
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
		// The clone leaves the count at one once `self` is gone, which is what `from_shared`
		// needs.
		let shared = Rc::clone(&self.shared);
		drop(self);
		Recorded::from_shared(shared)
	}

	/// Binds words to fresh public inputs, returning the inout wire allocated for each.
	///
	/// Each word keeps the witness wire the replay fills, and gains a public wire equal to it.
	/// An outer proof can then read the value rather than trust whoever filled it.
	///
	/// Which words to bind is the caller's choice, so part of a statement can stay unexposed.
	pub fn bind_public(&mut self, words: Vec<SymbolicWord>) -> Vec<Wire> {
		// Numbered across calls, so a failing binding names which word it was.
		let first = self.n_public;
		self.n_public += words.len();

		// One named subcircuit, so a broken binding is traceable to this gadget.
		let builder = self.shared.builder().subcircuit("bind_public");
		words
			.into_iter()
			.enumerate()
			.map(|(i, word)| {
				let public = builder.add_inout();
				builder.assert_eq(format!("{}", first + i), word.to_wire(&builder), public);
				public
			})
			.collect()
	}

	/// Publishes a claim into the circuit's public statement: `[point.. | value]`.
	///
	/// Each input and the claimed value get fresh inout wires pinned to the run's own elements by
	/// zero constraints, laid down in exactly the order
	/// [`binius_verifier::delegated_claim`]'s dischargers parse — the point, then the one value.
	/// The claim's value wire itself (a witness wire `recv_public_claim` filled from the proof)
	/// stays where it is; the published copy is what a discharger can see.
	///
	/// A claim nobody can see is one nobody can discharge, and discharging is the entire plan for
	/// making a delegating recording sound. The inputs are challenge-derived, so they are
	/// logarithmic in the circuit, and pinning each costs two zero constraints.
	///
	/// Returns the published wire pairs, point coordinates first and the value pair last, so a
	/// test can name the exact wires a forgery must move.
	pub fn publish_claim(&mut self, inputs: &[SymbolicElem], value: &SymbolicElem) -> Vec<Element> {
		let builder = &self.builder;
		let mut published = Vec::with_capacity(inputs.len() + 1);
		for (i, input) in inputs.iter().enumerate() {
			let public: Element = array::from_fn(|_| self.shared.inout_wire("public_value_input"));
			let (lo, hi) = input.to_wires(builder);
			builder.assert_eq_v(format!("public_value_input[{i}]"), [lo, hi], public);
			published.push(public);
		}
		let public: Element = array::from_fn(|_| self.shared.inout_wire("public_value"));
		let (lo, hi) = value.to_wires(builder);
		builder.assert_eq_v("public_value".to_string(), [lo, hi], public);
		published.push(public);
		published
	}

	/// Absorbs existing elements into this channel's Fiat-Shamir state, allocating nothing.
	///
	/// [`IPVerifierChannel::observe_many`] observes *concrete* values by allocating fresh input
	/// wires. A batched discharge instead binds values already on wires — its children's claims —
	/// before drawing its batching challenge, or a witness could pick claim values after seeing
	/// it. One call absorbs the whole slice, turning the challenger exactly once, which is what
	/// the native side's single scalar-slice observe does; recording, replay and the native prover
	/// must all absorb the same flat run.
	///
	/// Returns the [`ClaimsBound`] the discharge demands, so binding is what produces the right to
	/// run rather than something a caller has to remember alongside it.
	pub fn absorb_claim_elems(&mut self, elems: &[SymbolicElem]) -> ClaimsBound {
		let builder = &self.builder;
		let words = elems
			.iter()
			.flat_map(|elem| {
				let (lo, hi) = elem.to_wires(builder);
				[lo, hi]
			})
			.collect::<Vec<_>>();
		self.challenger.observe_words(&words);
		ClaimsBound::after_absorbing()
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

impl<M: MerkleGadget> Default for Binius64BuilderChannel<M> {
	fn default() -> Self {
		Self::new()
	}
}

impl<M: MerkleGadget> IPVerifierChannel<B128> for Binius64BuilderChannel<M> {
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
}

impl<M: MerkleGadget> WordIPVerifierChannel<B128> for Binius64BuilderChannel<M> {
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

impl<M: MerkleGadget> MerkleIPVerifierChannel<B128> for Binius64BuilderChannel<M> {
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
		M::verify_layer(&builder, commitment.root, &layer);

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
			builder.assert_zero("index_fits_tree_depth", builder.shr(index, tree_depth as u32));
			M::verify_opening(&builder, index, &leaf, layer_depth, tree_depth, &layer, &branch);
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
		M::verify_vector(&builder, commitment.root, &data, commitment.leaf_size);

		Ok(data.into_iter().map(|element| self.elem(element)).collect())
	}
}
