// Copyright 2026 The Binius Developers

//! [`ZKWrappedBuilderChannel`]: records the verification of a ZK-wrapped proof.
//!
//! A ZK leaf's proof has two halves. The inner Binius64 verification runs over values the prover
//! has one-time-padded, so the verifier learns nothing from them; the outer Spartan proof is what
//! says those padded values were handled correctly. `ZKWrappedVerifierChannel` is the native
//! arrangement — it hands the inner verifier padded elements, assembles the outer public vector as
//! it goes, and runs the outer verification on `finish`. This records that instead of running it.
//!
//! It is deliberately a line-for-line parallel of the native channel rather than a rewrite. Four
//! channels now have to agree with each other by allocation order, and every defect this area has
//! produced has been one of them drifting; keeping the shapes identical is what makes a drift
//! visible in a diff.
//!
//! ## What is not yet sound
//!
//! [`IPVerifierChannel::compute_public_value`] records a claim rather than discharging one. The
//! native channel computes the value, and the native *verifier* recomputes it, which is what binds
//! it; a recording cannot do either, so the value is a wire the witness supplies and the fact that
//! it needs checking is written down in [`Self::pending_public_values`]. Until those are
//! discharged the recorded circuit proves less than it appears to — `public_eval` feeds
//! `private_claim = batched_sum - public_eval - precommit_claim`, so a prover free to choose one
//! chooses the other.
//!
//! That is the known gap, not an oversight, and it is why this type refuses to pretend: the claims
//! are counted and exposed rather than quietly folded into a hint the way a naive port would.

use std::{cell::RefCell, rc::Rc, sync::Arc};

use binius_field::{BinaryField128bGhash as B128, Field, util::FieldFn};
use binius_iop::channel::IOPVerifierChannel;
use binius_ip::channel::{IPVerifierChannel, WordIPVerifierChannel};
use binius_spartan_frontend::{
	circuit_builder::{CircuitBuilder, WireAllocator},
	constraint_system::{WireKind, WitnessLayout},
};
use binius_spartan_verifier::{
	IOPVerifier as IronSpartanIOPVerifier,
	wrapper::{circuit_elem::CircuitElem, word::WrapperWord},
};

use crate::{symbolic::SymbolicElem, symbolic_instance::SymbolicInstanceGenerator};

/// The element type the inner verifier sees: a value in the outer public segment, or a private one.
pub type WrappedElem = CircuitElem<B128, SymbolicInstanceGenerator>;

/// A public value the recording could not check, and what it was computed from.
///
/// The native verifier recomputes such a value itself, which is what makes it binding. A recording
/// has no values to recompute with, so the output is a witness wire and this says so: `inputs` is
/// the point the value was claimed at, `output` the claimed value.
pub struct PendingPublicValue {
	/// The inputs the value is a function of, in the order the caller supplied them.
	pub inputs: Vec<WrappedElem>,
	/// The claimed value, on a wire nothing yet constrains.
	pub output: WrappedElem,
}

/// Records a ZK-wrapped verification into a Binius64 circuit.
pub struct ZKWrappedBuilderChannel<'a, Inner>
where
	Inner: IOPVerifierChannel<B128>,
{
	inner_channel: Inner,
	outer_verifier: &'a IronSpartanIOPVerifier<B128>,
	precommit_oracle: Inner::Oracle,
	instance_gen: Rc<RefCell<SymbolicInstanceGenerator>>,
	/// Allocators for the inout and precommit segments. Allocation order must match the symbolic
	/// `IronSpartanBuilderChannel`, because the layout resolves slots by wire id.
	inout_alloc: WireAllocator,
	precommit_alloc: WireAllocator,
	/// Outer oracles still to arrive after the inner verification finishes.
	n_outer_suffix_oracles: usize,
	pending_public_values: Vec<PendingPublicValue>,
}

impl<'a, Inner> ZKWrappedBuilderChannel<'a, Inner>
where
	Inner: IOPVerifierChannel<B128, Elem = SymbolicElem> + WordIPVerifierChannel<B128>,
{
	/// Wraps `inner_channel`, taking the outer precommit oracle off it first.
	///
	/// The oracle ordering is checked rather than assumed: the outer precommit oracle comes first
	/// and the outer private and mask oracles are the final suffix, with the inner proof's oracles
	/// between them. A mismatch here would be read as a differently-shaped proof later.
	pub fn new(
		mut inner_channel: Inner,
		outer_verifier: &'a IronSpartanIOPVerifier<B128>,
		outer_layout: Arc<WitnessLayout<B128>>,
		shared: Rc<crate::shared::Shared>,
	) -> Result<Self, binius_iop::channel::Error> {
		let outer_specs = outer_verifier.oracle_specs();
		let channel_specs = inner_channel.remaining_oracle_specs();
		let (n_outer, n_total) = (outer_specs.len(), channel_specs.len());
		assert!(
			n_outer >= 1 && n_outer <= n_total,
			"outer oracle specs ({n_outer}) exceed the channel's ({n_total}) or are empty"
		);
		assert_eq!(
			channel_specs[0], outer_specs[0],
			"the outer precommit oracle must be the channel's first spec"
		);
		let suffix_len = n_outer - 1;
		assert_eq!(
			&channel_specs[n_total - suffix_len..],
			&outer_specs[1..],
			"the outer private and mask oracles must be the channel's final specs"
		);

		let precommit_oracle = inner_channel.recv_oracle(outer_specs[0].log_msg_len, true)?;

		Ok(Self {
			inner_channel,
			outer_verifier,
			precommit_oracle,
			instance_gen: Rc::new(RefCell::new(SymbolicInstanceGenerator::new(
				shared,
				outer_layout,
			))),
			inout_alloc: WireAllocator::new(WireKind::InOut),
			precommit_alloc: WireAllocator::new(WireKind::Precommit),
			n_outer_suffix_oracles: suffix_len,
			pending_public_values: Vec::new(),
		})
	}

	/// The public values this recording claimed but could not check.
	///
	/// Empty means the circuit says everything it appears to. Non-empty means a discharge is owed,
	/// and how many.
	pub fn pending_public_values(&self) -> &[PendingPublicValue] {
		&self.pending_public_values
	}

	/// The circuit being recorded into.
	fn shared(&self) -> Rc<crate::shared::Shared> {
		self.instance_gen.borrow().shared()
	}

	/// How many derived wires the recording has allocated into the outer public segment.
	///
	/// The constraint builder allocated a fixed number when the outer system was built, and slots
	/// are matched by wire id, so this is the quantity a drift shows up in. It is exposed so a test
	/// can compare it against the layout rather than discovering the mismatch as an unsatisfiable
	/// circuit later.
	pub fn n_derived(&self) -> u32 {
		self.instance_gen.borrow().n_derived()
	}

	/// Public slots the outer layout gave a wire that this recording never wrote.
	///
	/// Zero when the recording allocated the same wires in the same order as the constraint
	/// builder. See [`SymbolicInstanceGenerator::n_unwritten_public_slots`].
	pub fn n_unwritten_public_slots(&self) -> usize {
		self.instance_gen.borrow().n_unwritten_public_slots()
	}

	/// Allocates the next inout wire and writes `elem` into its public slot.
	fn alloc_inout_elem(&mut self, elem: SymbolicElem) -> WrappedElem {
		let wire = self.inout_alloc.alloc();
		let public = self.instance_gen.borrow_mut().write_inout(wire, elem);
		CircuitElem::wire(&self.instance_gen, public)
	}

	/// Allocates the next precommit wire, whose value the verifier does not learn.
	fn alloc_precommit_elem(&mut self) -> WrappedElem {
		let wire = self.precommit_alloc.alloc();
		let public = self.instance_gen.borrow_mut().placeholder_precommit(wire);
		CircuitElem::wire(&self.instance_gen, public)
	}

	/// Runs the outer verification against the public vector the inner run assembled.
	///
	/// The generator is read by borrow and kept alive, exactly as the native channel does: the
	/// oracle relations queued onto the inner channel hold weak references to it, and opening them
	/// evaluates their closures.
	pub fn finish(self) -> Result<Inner, binius_iop::channel::Error> {
		let public = self.instance_gen.borrow().public().to_vec();
		let mut inner_channel = self.inner_channel;
		self.outer_verifier
			.verify(self.precommit_oracle, &public, &mut inner_channel)
			.map_err(|_| binius_ip::channel::Error::InvalidAssert)?;
		Ok(inner_channel)
	}
}

impl<Inner> IPVerifierChannel<B128> for ZKWrappedBuilderChannel<'_, Inner>
where
	Inner: IOPVerifierChannel<B128, Elem = SymbolicElem> + WordIPVerifierChannel<B128>,
{
	type Elem = WrappedElem;

	fn recv_one(&mut self) -> Result<Self::Elem, binius_ip::channel::Error> {
		// `inout - key`: the inout carries the padded value the prover sent, the key a precommit
		// wire the verifier does not learn. The difference is private, which is the point.
		let padded = self.inner_channel.recv_one()?;
		let inout = self.alloc_inout_elem(padded);
		let key = self.alloc_precommit_elem();
		Ok(inout - key)
	}

	fn sample(&mut self) -> Self::Elem {
		let challenge = self.inner_channel.sample();
		self.alloc_inout_elem(challenge)
	}

	fn observe_one(&mut self, val: B128) -> Self::Elem {
		let elem = self.inner_channel.observe_one(val);
		self.alloc_inout_elem(elem)
	}

	fn assert_zero(&mut self, val: Self::Elem) -> Result<(), binius_ip::channel::Error> {
		match val {
			CircuitElem::Constant(c) => {
				if c == B128::ZERO {
					Ok(())
				} else {
					Err(binius_ip::channel::Error::InvalidAssert)
				}
			}
			// The corresponding constraint belongs to the outer constraint system, which the outer
			// proof covers, so there is nothing to emit here.
			CircuitElem::Wire { .. } => Ok(()),
		}
	}

	fn compute_public_value(
		&mut self,
		inputs: &[Self::Elem],
		_f: impl FieldFn<B128>,
	) -> Self::Elem {
		// Two obligations here, pulling opposite ways.
		//
		// The value cannot be computed. The native channel computes it and the native verifier
		// recomputes it, and that recomputation is the whole of what binds it; a recording can do
		// neither, so the value comes from the witness and the debt goes on the list below.
		//
		// The *allocation*, though, is not optional, and an earlier version of this method got
		// that wrong by taking the wire straight off the recorder. The outer constraint system
		// reserved a derived slot at exactly this point — `IronSpartanBuilderChannel` put one here
		// via its own `hint_varsize` — and slots are matched by wire id. Skipping the allocation
		// slides every later derived wire into its neighbour's slot and leaves the reserved one
		// unwritten. Nothing reports it: recording still succeeds, and the circuit is merely
		// unsatisfiable, thousands of wires away from the cause.
		//
		// So allocate exactly as the native channel does, down to passing the real input wires —
		// `hint_varsize` allocates only when every input is public, and handing it an empty slice
		// would make that test answer differently from the concrete generator's.
		let output = {
			let mut generator = self.instance_gen.borrow_mut();
			let input_wires: Vec<_> = inputs
				.iter()
				.map(|elem| elem.to_wire(&mut generator))
				.collect();
			// Never run: there are no values to run it on. The output comes from the witness.
			let out_wire = generator.hint_varsize(&input_wires, 1, |_: &[B128]| Vec::new())[0];
			CircuitElem::wire(&self.instance_gen, out_wire)
		};
		self.pending_public_values.push(PendingPublicValue {
			inputs: inputs.to_vec(),
			output: output.clone(),
		});
		output
	}
}

impl<Inner> WordIPVerifierChannel<B128> for ZKWrappedBuilderChannel<'_, Inner>
where
	Inner: IOPVerifierChannel<B128, Elem = SymbolicElem>
		+ WordIPVerifierChannel<B128, Word = crate::symbolic::SymbolicWord>,
{
	type Word = WrapperWord<B128, SymbolicInstanceGenerator>;

	/// Absorbs the statement, then places it in the outer public segment.
	///
	/// Two roles, so two things happen. The inner channel absorbs the words into the Fiat-Shamir
	/// state and hands them back on wires — the statement is per-instance data, so the recorded
	/// circuit takes it as input rather than embedding it. And the outer constraint system carries
	/// it in its public segment, which is what this places.
	///
	/// Embedding a word as a field element costs nothing: the element holding a word's bits at
	/// basis positions `[0, 64)` is just that word in the low half and zero in the high one, since
	/// the basis is monomial. No gate is needed to move it.
	fn observe_words(&mut self, words: &[binius_core::word::Word]) -> Vec<Self::Word> {
		let absorbed = self.inner_channel.observe_words(words);
		let shared = self.shared();
		absorbed
			.into_iter()
			.map(|word| {
				let lo = word.to_wire(shared.builder());
				let hi = shared.builder().add_constant_64(0);
				WrapperWord::Symbolic(self.alloc_inout_elem(SymbolicElem::wires(&shared, lo, hi)))
			})
			.collect()
	}

	/// Unreachable, along with [`Self::select`] and [`Self::sample_bits`].
	///
	/// These three are the code-proximity test's, and it runs on the inner channel inside its own
	/// `finish` — never on a wrapper channel. Confirmed by tripwire on the native wrapper channels:
	/// replacing all three with panics leaves a full ZK prove-and-verify green, so none is invoked
	/// in any wrapper role.
	///
	/// They refuse rather than improvise because there is no right answer here. An index sampled on
	/// the inner channel is a wire, so selecting by it would mean a multiplexer over elements this
	/// channel tracks in the outer public segment — and every gate of it would have to allocate
	/// derived slots matching what the constraint builder did. Guessing at that is how the public
	/// vector silently fills with its neighbours' values.
	fn subset_sum(&mut self, _elems: &[Self::Elem], _word: &Self::Word) -> Self::Elem {
		unreachable!(
			"subset_sum belongs to the code-proximity test, which runs on the inner channel"
		)
	}

	fn select(&mut self, _elems: &[Self::Elem], _word: &Self::Word) -> Self::Elem {
		unreachable!("select belongs to the code-proximity test, which runs on the inner channel")
	}

	fn sample_bits(&mut self, _bits: usize) -> Self::Word {
		unreachable!(
			"sample_bits belongs to the code-proximity test, which runs on the inner channel"
		)
	}

	fn pack_words(&mut self, words: &[Self::Word]) -> Vec<Self::Elem> {
		binius_spartan_verifier::wrapper::word::pack_words(words)
	}
}

impl<Inner> IOPVerifierChannel<B128> for ZKWrappedBuilderChannel<'_, Inner>
where
	Inner: IOPVerifierChannel<B128, Elem = SymbolicElem> + WordIPVerifierChannel<B128>,
{
	type Oracle = Inner::Oracle;

	/// The inner proof's oracles: everything except the outer suffix, which arrives after this
	/// recording hands back to the outer verification.
	fn remaining_oracle_specs(&self) -> &[binius_iop::channel::OracleSpec] {
		let all = self.inner_channel.remaining_oracle_specs();
		&all[..all.len() - self.n_outer_suffix_oracles]
	}

	fn recv_oracle(
		&mut self,
		log_msg_len: usize,
		is_witness_dependent: bool,
	) -> Result<Self::Oracle, binius_iop::channel::Error> {
		assert!(
			!self.remaining_oracle_specs().is_empty(),
			"an oracle was requested past the inner proof's last one"
		);
		self.inner_channel
			.recv_oracle(log_msg_len, is_witness_dependent)
	}

	fn verify_oracle_relation(
		&mut self,
		oracle: Self::Oracle,
		transparent: binius_iop::channel::TransparentEvalFn<Self::Elem>,
		claim: Self::Elem,
	) -> Result<(), binius_iop::channel::Error> {
		// The prover sends the unpadded evaluation. It becomes an inout wire in the outer public
		// segment, and the claim is attested against it -- the same shape the native channel keeps,
		// so the two allocate alike.
		let unpadded = self.inner_channel.recv_one()?;
		let unpadded_claim = self.alloc_inout_elem(unpadded.clone());
		self.assert_zero(claim - unpadded_claim)?;

		// The relation passes down to the inner channel, which will record the opening. Its
		// transparent closure speaks in this crate's elements while the one handed to us speaks in
		// the wrapper's, so it is bridged here.
		//
		// The native channel wraps the coordinates as constants and reads a concrete value back
		// out, which it can do because its values are concrete and because the symbolic outer
		// circuit never invokes the closure. Neither holds here: the coordinates are wires, so the
		// bridge goes through the generator, and the evaluation really is recorded.
		let generator = Rc::clone(&self.instance_gen);
		let bridged = move |vals: &[SymbolicElem]| -> SymbolicElem {
			let wrapped = vals
				.iter()
				.map(|val| {
					let handle = generator.borrow_mut().recorder_mut().adopt(val.clone());
					CircuitElem::wire(&generator, Some(handle))
				})
				.collect::<Vec<_>>();
			match transparent(&wrapped) {
				CircuitElem::Constant(value) => SymbolicElem::Constant(value),
				CircuitElem::Wire { wire, .. } => {
					let handle = wire.expect(
						"a transparent evaluation depends only on public values, so its result \
						 cannot be private",
					);
					generator.borrow().elem(handle).clone()
				}
			}
		};

		self.inner_channel
			.verify_oracle_relation(oracle, Box::new(bridged), unpadded)
	}
}
