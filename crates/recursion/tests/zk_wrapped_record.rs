// Copyright 2026 The Binius Developers

//! The ZK recursion pipeline, end to end.
//!
//! ```text
//!   build circuit  ->  prove it with ZK  ->  transcript
//!         |                                      |
//!         |  ZK verifier run symbolically        |  ZK verifier run for real
//!         v                                      v
//!   recursive circuit  <------------------  its witness  ->  validated
//! ```
//!
//! A ZK leaf's verification has two halves — the inner Binius64 half over one-time-padded values,
//! and the outer Spartan proof that says those values were handled correctly. Both become one
//! Binius64 circuit here, and the same verification run over the real transcript fills it.
//!
//! What this does NOT establish is that the circuit is *sound*. `compute_public_value` records a
//! claim rather than discharging one, because a recording can neither compute the value nor
//! recompute it the way the native verifier does. The count is asserted below rather than ignored,
//! so the debt is visible and a later change that quietly grows it fails here.

use binius_core::{constraint_system::ValueVec, word::Word};
use binius_field::arch::OptimalPackedB128;
use binius_frontend::{Circuit, CircuitBuilder, CircuitStat, Wire, WitnessFiller};
use binius_hash::StdHashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::zk_config::ZKProver;
use binius_recursion::{
	Binius64BuilderChannel, Recorded, WitnessFillerChannel,
	zk_wrapped_builder::ZKWrappedBuilderChannel, zk_wrapped_filler::ZKWrappedFillerChannel,
};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{config::StdChallenger, zk_config::ZKVerifier};
use rand::{SeedableRng, rngs::StdRng};

const LOG_INV_RATE: usize = 1;

/// A small circuit with public outputs, so the statement is not degenerate.
struct Small {
	circuit: Circuit,
	wires: [(Wire, Wire, Wire); 2],
}

fn small_circuit() -> Small {
	let builder = CircuitBuilder::new();
	let wires = std::array::from_fn(|_| {
		let a = builder.add_witness();
		let b = builder.add_witness();
		let out = builder.add_inout();
		builder.assert_eq("and", builder.band(a, b), out);
		(a, b, out)
	});
	Small {
		circuit: builder.build(),
		wires,
	}
}

fn small_witness(small: &Small, values: [(u64, u64); 2]) -> ValueVec {
	let mut filler = small.circuit.new_witness_filler();
	for (&(a, b, out), (va, vb)) in small.wires.iter().zip(values) {
		filler[a] = Word::from_u64(va);
		filler[b] = Word::from_u64(vb);
		// An inout wire is the statement, so it is supplied rather than derived.
		filler[out] = Word::from_u64(va & vb);
	}
	small.circuit.populate_wire_witness(&mut filler).unwrap();
	filler.into_value_vec()
}

/// What a recording produced, and what it could not check.
struct RecordedZK {
	recorded: Recorded,
	/// Public values the recording claimed rather than computed.
	pending: usize,
	/// Derived wires the recording allocated into the outer public segment.
	n_derived: usize,
	/// Public slots the layout gave a wire that nothing wrote.
	unwritten: usize,
}

/// Records the ZK verification of a statement of `n_inout` words.
///
/// The statement handed in is a placeholder: it reaches the circuit on wires, so what it holds
/// while recording cannot matter. The replay below supplies the real one, which is the check.
fn record(zk: &ZKVerifier<StdHashSuite>, n_inout: usize) -> RecordedZK {
	// One circuit holds both halves: the inner channel records into it, and the wrapper records
	// alongside into the same one.
	let builder_channel = Binius64BuilderChannel::new();
	let shared = builder_channel.shared();
	let inner = zk.basefold_compiler().create_channel(builder_channel);

	let mut wrapped = ZKWrappedBuilderChannel::new(
		inner,
		zk.outer_iop_verifier(),
		zk.outer_layout_arc(),
		shared,
	)
	.expect("the oracle order is the one the wrapper lays down");

	let statement = wrapped.observe_words(&vec![Word::ZERO; n_inout]);
	zk.inner_iop_verifier()
		.verify(&statement, &mut wrapped)
		.expect("a symbolic run records rather than checks, so it cannot fail");

	let pending = wrapped.pending_public_values().len();
	let n_derived = wrapped.n_derived() as usize;
	let unwritten = wrapped.n_unwritten_public_slots();
	eprintln!("[phase] record: wrapped.finish");
	let inner = wrapped.finish().expect("the outer verification records");
	eprintln!("[phase] record: inner.finish");
	RecordedZK {
		recorded: inner.finish().unwrap().build(),
		pending,
		n_derived,
		unwritten,
	}
}

/// Replays the ZK verification over the real transcript, filling every wire the build recorded.
fn replay(
	zk: &ZKVerifier<StdHashSuite>,
	proof: &[u8],
	inout: &[Word],
	recorded: &Recorded,
	filler: &mut WitnessFiller,
) {
	let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof.to_vec());
	let filler_channel = WitnessFillerChannel::<_, StdChallenger, StdHashSuite>::new(
		&mut transcript,
		filler,
		recorded.inputs.clone(),
	);
	let inner = zk.basefold_compiler().create_channel(filler_channel);

	let mut wrapped =
		ZKWrappedFillerChannel::new(inner, zk.outer_iop_verifier(), zk.outer_layout_arc())
			.expect("the oracle order is the one the build laid down");

	let statement = wrapped.observe_words(inout);
	zk.inner_iop_verifier()
		.verify(&statement, &mut wrapped)
		.expect("the proof is honest, so the replayed verification passes");
	eprintln!("[phase] replay: wrapped.finish");
	wrapped.finish().expect("the outer verification passes");
}

#[test]
fn a_zk_verification_records_a_circuit_its_own_witness_satisfies() {
	let small = small_circuit();
	let witness = small_witness(&small, [(0xdead_beef, 0x0f0f_0f0f), (0x1234_5678, 0xffff_0000)]);
	let cs = small.circuit.constraint_system().clone();
	let n_inout = cs.n_inout;

	let zk = ZKVerifier::<StdHashSuite>::setup(cs, LOG_INV_RATE).unwrap();

	// --- a real ZK proof -------------------------------------------------------------------
	let prover = ZKProver::<OptimalPackedB128, StdHashSuite>::setup(&zk).unwrap();
	let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
	prover
		.prove(&witness, &mut StdRng::seed_from_u64(0), &mut prover_transcript)
		.unwrap();
	let proof = prover_transcript.finalize();

	// --- the circuit -----------------------------------------------------------------------
	let RecordedZK {
		recorded,
		pending,
		n_derived,
		unwritten,
	} = record(&zk, n_inout);

	let stat = CircuitStat::collect(&recorded.circuit);
	println!(
		"ZK verification recorded: {} gates, {} AND, {} BMUL, {} ZERO, {} inputs, {} pending claims",
		stat.n_gates,
		stat.n_and_constraints,
		stat.n_bmul_constraints,
		stat.n_zero_constraints,
		recorded.inputs.len(),
		pending,
	);
	println!(
		"derived: recording allocated {n_derived}, builder allocated {} ({} alive), {unwritten} \
		 unwritten",
		zk.outer_layout().n_derived_allocated(),
		zk.outer_layout().n_derived(),
	);

	{
		use std::collections::BTreeMap;
		let mut by_kind: BTreeMap<&str, usize> = BTreeMap::new();
		for input in &recorded.inputs {
			*by_kind.entry(input.kind).or_default() += 1;
		}
		println!("recorded input kinds: {by_kind:?}");
		let mut runs: Vec<(&str, usize, usize)> = Vec::new();
		for (i, input) in recorded.inputs.iter().enumerate() {
			match runs.last_mut() {
				Some((kind, _, n)) if *kind == input.kind => *n += 1,
				_ => runs.push((input.kind, i, 1)),
			}
		}
		println!("recorded input runs ({} total):", runs.len());
		for (kind, start, n) in &runs {
			println!("  [{start:>6}] {kind} x{n}");
		}
	}

	assert!(stat.n_gates > 0, "the verification must record something");
	assert!(
		stat.n_and_constraints > 0 && stat.n_bmul_constraints > 0,
		"both the hashing and the field arithmetic must be recorded"
	);

	// The property everything else rests on: the recording allocated the same wires, in the same
	// order, as the constraint builder that produced the layout. It is checked directly because
	// nothing else reports a drift early — recording succeeds either way.
	//
	// Against the *allocated* count, not the alive one. A recording that skips a single allocation
	// still writes every live slot, because the pruned tail absorbs the shortfall; that mutant was
	// applied and survived an unwritten-slot check.
	assert_eq!(
		n_derived,
		zk.outer_layout().n_derived_allocated(),
		"the recording allocated a different number of derived wires than the constraint builder, \
		 so every wire past the divergence is in its neighbour's slot"
	);
	// Not redundant with the count above, which speaks only for the derived segment: this also
	// covers the inout one, where a shortfall leaves a slot at zero rather than shifting ids.
	assert_eq!(
		unwritten, 0,
		"the recording left public slots the layout gave a wire unwritten, so some segment of the \
		 public vector is short"
	);
	// The debt, stated. Exactly one: the inner shift protocol's monster evaluation. The outer
	// wiring evaluation is NOT here — it is reached during `finish`, on the inner channel, whose
	// default policy constrains it rather than delegating. A move in this number means something
	// started delegating that was not before, or stopped.
	assert_eq!(
		pending, 1,
		"the recording owes exactly the public values it could not check; a change here means the \
		 set of undischarged claims moved"
	);

	// The statement reaches the circuit as wires. The recording was handed zeros and the replay
	// the real thing, so a circuit that had baked the statement in could not be satisfied below.
	let statement_wires = recorded
		.inputs
		.iter()
		.filter(|input| input.kind == "observe_words")
		.count();
	assert_eq!(statement_wires, n_inout);

	// --- its witness -------------------------------------------------------------------------
	let mut filler = recorded.circuit.new_witness_filler();
	replay(&zk, &proof, witness.inout(), &recorded, &mut filler);

	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the recorded circuit is satisfied by the replayed witness");
}
