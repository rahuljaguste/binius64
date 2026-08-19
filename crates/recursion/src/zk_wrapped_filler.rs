// Copyright 2026 The Binius Developers

//! [`ZKWrappedFillerChannel`]: replays a ZK-wrapped verification into a recorded circuit.
//!
//! The counterpart of [`ZKWrappedBuilderChannel`](crate::zk_wrapped_builder::ZKWrappedBuilderChannel).
//! The build recorded a ZK leaf's verification as Binius64 gates and left, for every value the
//! circuit cannot derive, a wire waiting for it. This runs the same verification over the real
//! transcript and writes each of those values into the wire the build recorded for it.
//!
//! It is a third shape of the same channel, and the reason there are three rather than one is that
//! each has a different element type: the outer constraint system's builder carries
//! `CircuitElem<F, ConstraintBuilder<F>>`, the recording carries
//! `CircuitElem<B128, SymbolicInstanceGenerator>`, and this carries
//! `CircuitElem<B128, InstanceGenerator<B128>>` — concrete values, so the public vector it
//! assembles is the one the outer proof was made against. What they share, and must keep sharing,
//! is the order in which they allocate wires. Everything here is arranged to make a divergence
//! visible in a diff against its siblings.
//!
//! Two of the three are natively paired already: this is semantically
//! [`ZKWrappedVerifierChannel`](binius_spartan_verifier::wrapper::zk_wrapped_channel::ZKWrappedVerifierChannel)
//! with the fills added. It is not that type wrapping a filler because the fill has to happen at
//! the moment the value is produced — the recorded wires are consumed in order — and a callback
//! able to do that would have to borrow the inner channel the type already owns.

use std::{cell::RefCell, rc::Rc, sync::Arc};

use binius_core::word::Word;
use binius_field::{BinaryField128bGhash as B128, Field, util::FieldFn};
use binius_hash::binary_merkle_tree::HashSuite;
use binius_iop::{
	basefold::channel::{BaseFoldOracle, BaseFoldVerifierChannel},
	channel::{IOPVerifierChannel, OracleSpec, TransparentEvalFn},
};
use binius_ip::channel::{IPVerifierChannel, WordIPVerifierChannel, select_word, subset_sum_word};
use binius_spartan_frontend::{
	circuit_builder::{CircuitBuilder, InstanceGenerator, PublicWire, WireAllocator},
	constraint_system::{WireKind, WitnessLayout},
};
use binius_spartan_verifier::{
	IOPVerifier as IronSpartanIOPVerifier,
	wrapper::{
		circuit_elem::CircuitElem,
		word::{WrapperWord, statement_word_value},
	},
};
use binius_transcript::{VerifierTranscript, fiat_shamir::Challenger};
use std::borrow::BorrowMut as StdBorrowMut;

use crate::WitnessFillerChannel;

/// The element type the inner verifier sees during a replay.
pub type FilledElem = CircuitElem<B128, HintQueueingGenerator>;

/// The concrete instance generator, with the hint values it computed queued for the replay.
///
/// A hint is a value the circuit cannot derive, so the recording left a wire for it and the replay
/// has to write it. Six `square_transpose` calls and the one computed public value put 98,305 of
/// them in a small leaf's recording — far more than the channel alone can account for, which is
/// what makes this the right layer.
///
/// They queue rather than being written here because the two constraints do not fit together. The
/// wires are consumed through one order-sensitive cursor the channel owns; a generator holding a
/// handle to that cursor could not be `'static`, and [`TransparentEvalFn`] requires its element
/// type — hence this generator — to be. So the channel drains the queue before each of its own
/// fills. Every hint between two channel operations happened before the second one, so draining at
/// the top of each keeps the recorded order.
pub struct HintQueueingGenerator {
	inner: InstanceGenerator<B128>,
	pending: Vec<B128>,
}

impl HintQueueingGenerator {
	fn new(layout: Arc<WitnessLayout<B128>>) -> Self {
		Self {
			inner: InstanceGenerator::new(layout),
			pending: Vec::new(),
		}
	}

	/// Hands over the hint values computed since the last call, in the order they were computed.
	fn take_pending(&mut self) -> Vec<B128> {
		std::mem::take(&mut self.pending)
	}

	fn write_inout(&mut self, wire: binius_spartan_frontend::constraint_system::ConstraintWire, value: B128) -> PublicWire<B128> {
		self.inner.write_inout(wire, value)
	}

	fn placeholder_precommit(&mut self, wire: binius_spartan_frontend::constraint_system::ConstraintWire) -> PublicWire<B128> {
		self.inner.placeholder_precommit(wire)
	}

	fn public(&self) -> &[B128] {
		self.inner.public()
	}

	/// How many derived wires this has allocated, for comparing against the recording's count.
	pub const fn n_derived(&self) -> u32 {
		self.inner.n_derived()
	}
}

/// Delegates to the concrete generator, queueing every hint value it produces.
///
/// Nothing else is intercepted: a hint is the only operation whose output the recorded circuit
/// cannot compute for itself.
impl CircuitBuilder for HintQueueingGenerator {
	type Wire = PublicWire<B128>;
	type Field = B128;

	fn assert_zero(&mut self, wire: Self::Wire) {
		self.inner.assert_zero(wire);
	}

	fn assert_eq(&mut self, lhs: Self::Wire, rhs: Self::Wire) {
		self.inner.assert_eq(lhs, rhs);
	}

	fn constant(&mut self, val: Self::Field) -> Self::Wire {
		self.inner.constant(val)
	}

	fn add(&mut self, lhs: Self::Wire, rhs: Self::Wire) -> Self::Wire {
		self.inner.add(lhs, rhs)
	}

	fn sub(&mut self, lhs: Self::Wire, rhs: Self::Wire) -> Self::Wire {
		self.inner.sub(lhs, rhs)
	}

	fn mul(&mut self, lhs: Self::Wire, rhs: Self::Wire) -> Self::Wire {
		self.inner.mul(lhs, rhs)
	}

	fn linear_combination(&mut self, terms: &[(Self::Field, Self::Wire)]) -> Self::Wire {
		self.inner.linear_combination(terms)
	}

	fn hint<H: Fn([Self::Field; IN]) -> [Self::Field; OUT], const IN: usize, const OUT: usize>(
		&mut self,
		inputs: [Self::Wire; IN],
		f: H,
	) -> [Self::Wire; OUT] {
		let out = self.inner.hint(inputs, f);
		self.queue(&out);
		out
	}

	fn hint_varsize<H: FnOnce(&[Self::Field]) -> Vec<Self::Field>>(
		&mut self,
		inputs: &[Self::Wire],
		out_len: usize,
		f: H,
	) -> Vec<Self::Wire> {
		let out = self.inner.hint_varsize(inputs, out_len, f);
		self.queue(&out);
		out
	}
}

impl HintQueueingGenerator {
	/// Queues the values of a hint's outputs, if it allocated any.
	///
	/// A hint over a private input allocates nothing and yields value-less wires, in both this
	/// generator and the symbolic one the recording ran. So a `None` means the recording left no
	/// wire either, and skipping it is what keeps the two aligned.
	fn queue(&mut self, out: &[PublicWire<B128>]) {
		self.pending
			.extend(out.iter().filter_map(|wire| wire.value()));
	}
}

/// The inner channel a replay runs against: the recorded circuit's filler, under BaseFold.
type Inner<'a, 'b, 'c, T, Challenger_, H> =
	BaseFoldVerifierChannel<'a, B128, WitnessFillerChannel<'b, 'c, T, Challenger_, H>>;

/// Replays a ZK-wrapped verification, filling the wires the build recorded.
pub struct ZKWrappedFillerChannel<'a, 'b, 'c, T, Challenger_, H>
where
	T: StdBorrowMut<VerifierTranscript<Challenger_>>,
	Challenger_: Challenger,
	H: HashSuite,
{
	inner_channel: Inner<'a, 'b, 'c, T, Challenger_, H>,
	outer_verifier: &'a IronSpartanIOPVerifier<B128>,
	precommit_oracle: BaseFoldOracle,
	instance_gen: Rc<RefCell<HintQueueingGenerator>>,
	/// Allocators for the inout and precommit segments, in interaction order, exactly as the
	/// recording and the constraint builder allocate them.
	inout_alloc: WireAllocator,
	precommit_alloc: WireAllocator,
	/// Outer oracles still to arrive after the inner verification finishes.
	n_outer_suffix_oracles: usize,
}

impl<'a, 'b, 'c, T, Challenger_, H> ZKWrappedFillerChannel<'a, 'b, 'c, T, Challenger_, H>
where
	T: StdBorrowMut<VerifierTranscript<Challenger_>>,
	Challenger_: Challenger,
	H: HashSuite,
{
	/// Wraps `inner_channel`, taking the outer precommit oracle off it first.
	///
	/// The oracle ordering is checked rather than assumed, for the same reason the recording checks
	/// it: a mismatch here would be read as a differently-shaped proof later.
	pub fn new(
		mut inner_channel: Inner<'a, 'b, 'c, T, Challenger_, H>,
		outer_verifier: &'a IronSpartanIOPVerifier<B128>,
		outer_layout: Arc<WitnessLayout<B128>>,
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
			instance_gen: Rc::new(RefCell::new(HintQueueingGenerator::new(outer_layout))),
			inout_alloc: WireAllocator::new(WireKind::InOut),
			precommit_alloc: WireAllocator::new(WireKind::Precommit),
			n_outer_suffix_oracles: suffix_len,
		})
	}

	/// Writes every hint the generator has computed since the last call into the recorded circuit.
	///
	/// Called at the head of every method that fills, which is what keeps the order: the hints a
	/// verifier produces between two channel operations all happened before the second one.
	fn flush_hints(&mut self) {
		let values = RefCell::borrow_mut(&self.instance_gen).take_pending();
		for value in values {
			self.inner_channel.channel_mut().fill_spartan_hint(value);
		}
	}

	/// Allocates the next inout wire and writes `value` into its public slot.
	fn alloc_inout_elem(&mut self, value: B128) -> FilledElem {
		let wire = self.inout_alloc.alloc();
		let public = RefCell::borrow_mut(&self.instance_gen).write_inout(wire, value);
		CircuitElem::wire(&self.instance_gen, public)
	}

	/// Allocates the next precommit wire, whose value the verifier does not learn.
	fn alloc_precommit_elem(&mut self) -> FilledElem {
		let wire = self.precommit_alloc.alloc();
		let public = RefCell::borrow_mut(&self.instance_gen).placeholder_precommit(wire);
		CircuitElem::wire(&self.instance_gen, public)
	}

	/// Runs the outer verification against the public vector the inner run assembled, then opens
	/// every oracle both halves queued.
	///
	/// The generator is read by borrow and kept alive, exactly as the native channel does: the
	/// oracle relations queued onto the inner channel hold weak references to it.
	pub fn finish(mut self) -> Result<(), binius_iop::channel::Error> {
		self.flush_hints();
		let public = RefCell::borrow(&self.instance_gen).public().to_vec();
		let instance_gen = Rc::clone(&self.instance_gen);
		let mut inner_channel = self.inner_channel;
		self.outer_verifier
			.verify(self.precommit_oracle, &public, &mut inner_channel)
			.map_err(|_| binius_ip::channel::Error::InvalidAssert)?;
		let filler_channel = inner_channel.finish()?;
		// The outer verification and the openings run against the inner channel, not through this
		// one, so neither reaches the generator. If either did, its hints would have no wire left
		// to go to and the count below would say so.
		assert!(
			RefCell::borrow_mut(&instance_gen).take_pending().is_empty(),
			"a hint was computed after the last chance to write it"
		);
		filler_channel.finish();
		Ok(())
	}
}

impl<T, Challenger_, H> IPVerifierChannel<B128> for ZKWrappedFillerChannel<'_, '_, '_, T, Challenger_, H>
where
	T: StdBorrowMut<VerifierTranscript<Challenger_>>,
	Challenger_: Challenger,
	H: HashSuite,
{
	type Elem = FilledElem;

	fn recv_one(&mut self) -> Result<Self::Elem, binius_ip::channel::Error> {
		self.flush_hints();
		// `inout - key`: the inout carries the padded value the prover sent, the key a precommit
		// wire the verifier does not learn. The difference is private, which is the point.
		let padded = self.inner_channel.recv_one()?;
		let inout = self.alloc_inout_elem(padded);
		let key = self.alloc_precommit_elem();
		Ok(inout - key)
	}

	fn sample(&mut self) -> Self::Elem {
		self.flush_hints();
		let challenge = self.inner_channel.sample();
		self.alloc_inout_elem(challenge)
	}

	fn observe_one(&mut self, val: B128) -> Self::Elem {
		self.flush_hints();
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
			// proof covers, so there is nothing to check here.
			CircuitElem::Wire { .. } => Ok(()),
		}
	}

	fn compute_public_value(&mut self, inputs: &[Self::Elem], f: impl FieldFn<B128>) -> Self::Elem {
		// Identical to the native channel. The value is a hint like any other, so the generator
		// queues it and the next channel operation writes it; there is nothing special to do here
		// beyond allocating the same derived slot the recording did.
		self.flush_hints();
		let out_wire = {
			let mut generator = RefCell::borrow_mut(&self.instance_gen);
			let input_wires: Vec<_> = inputs
				.iter()
				.map(|elem| elem.to_wire(&mut *generator))
				.collect();
			CircuitBuilder::hint_varsize(&mut *generator, &input_wires, 1, move |vals| {
				vec![f.call_native(vals)]
			})[0]
		};
		CircuitElem::wire(&self.instance_gen, out_wire)
	}
}

impl<T, Challenger_, H> WordIPVerifierChannel<B128>
	for ZKWrappedFillerChannel<'_, '_, '_, T, Challenger_, H>
where
	T: StdBorrowMut<VerifierTranscript<Challenger_>>,
	Challenger_: Challenger,
	H: HashSuite,
{
	type Word = WrapperWord<B128, HintQueueingGenerator>;

	/// Absorbs the statement, then places it in the outer public segment.
	///
	/// Both halves, as in the recording: the inner channel takes the words into the Fiat-Shamir
	/// state and fills the wires the build recorded for them, and the values land in the outer
	/// public segment on the inout wires the constraint builder allocated.
	fn observe_words(&mut self, words: &[Word]) -> Vec<Self::Word> {
		self.flush_hints();
		let absorbed = self.inner_channel.observe_words(words);
		absorbed
			.into_iter()
			.map(|word| WrapperWord::Symbolic(self.alloc_inout_elem(statement_word_value(word))))
			.collect()
	}

	fn subset_sum(&mut self, elems: &[Self::Elem], word: &Self::Word) -> Self::Elem {
		subset_sum_word(elems, protocol_word(word))
	}

	fn select(&mut self, elems: &[Self::Elem], word: &Self::Word) -> Self::Elem {
		select_word(elems, protocol_word(word))
	}

	fn sample_bits(&mut self, bits: usize) -> Self::Word {
		self.flush_hints();
		WrapperWord::Concrete(self.inner_channel.sample_bits(bits))
	}

	fn pack_words(&mut self, words: &[Self::Word]) -> Vec<Self::Elem> {
		binius_spartan_verifier::wrapper::word::pack_words(words)
	}
}

/// The concrete value of a word the protocol fixes, for the operations that index by it.
fn protocol_word<F: Field, B: CircuitBuilder<Field = F>>(word: &WrapperWord<F, B>) -> Word {
	match word {
		WrapperWord::Concrete(word) => *word,
		WrapperWord::Symbolic(_) => {
			panic!("indexing by a word requires one the protocol fixes, not the statement")
		}
	}
}

impl<T, Challenger_, H> IOPVerifierChannel<B128>
	for ZKWrappedFillerChannel<'_, '_, '_, T, Challenger_, H>
where
	T: StdBorrowMut<VerifierTranscript<Challenger_>>,
	Challenger_: Challenger,
	H: HashSuite,
{
	type Oracle = BaseFoldOracle;

	/// The inner proof's oracles: everything except the outer suffix, which arrives after this
	/// replay hands back to the outer verification.
	fn remaining_oracle_specs(&self) -> &[OracleSpec] {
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
		self.flush_hints();
		self.inner_channel
			.recv_oracle(log_msg_len, is_witness_dependent)
	}

	fn verify_oracle_relation(
		&mut self,
		oracle: Self::Oracle,
		transparent: TransparentEvalFn<Self::Elem>,
		claim: Self::Elem,
	) -> Result<(), binius_iop::channel::Error> {
		// The prover sends the unpadded evaluation. It becomes an inout wire in the outer public
		// segment, and the claim is attested against it -- the same shape the sibling channels
		// keep, so the three allocate alike.
		self.flush_hints();
		let unpadded = self.inner_channel.recv_one()?;
		let unpadded_claim = self.alloc_inout_elem(unpadded);
		self.assert_zero(claim - unpadded_claim)?;

		// The coordinates go in as wires, not constants, and this is where the replay parts company
		// with the native channel it otherwise copies.
		//
		// Natively the coordinates are wrapped as `Constant`s: they are sampled challenges, the
		// closure needs no generator, and the outer constraint system never invoked the closure
		// anyway. The recording cannot do that — it bridges them through its generator, so the
		// transparent evaluation really is recorded, as gates over wires. A replay that folded to
		// constants would compute the right value while filling none of the wires those gates read,
		// and the divergence surfaces far downstream as a wire-kind mismatch.
		//
		// So: wrap each coordinate as a value-carrying wire, exactly as the recording adopts its
		// element, and read the value back out at the end.
		let generator = Rc::clone(&self.instance_gen);
		let eval_fn = move |vals: &[B128]| {
			let wrapped = vals
				.iter()
				.map(|val| {
					let wire = RefCell::borrow_mut(&generator).constant(*val);
					CircuitElem::wire(&generator, wire)
				})
				.collect::<Vec<_>>();
			match transparent(&wrapped) {
				CircuitElem::Constant(val) => val,
				CircuitElem::Wire { wire, .. } => wire.value().expect(
					"a transparent evaluation depends only on public values, so its result cannot \
					 be private",
				),
			}
		};

		self.inner_channel
			.verify_oracle_relation(oracle, Box::new(eval_fn), unpadded)
	}
}
