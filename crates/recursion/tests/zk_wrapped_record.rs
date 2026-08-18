// Copyright 2026 The Binius Developers

//! Recording the verification of a real ZK-wrapped proof.
//!
//! The milestone this is here to mark: a ZK leaf's verification — the inner Binius64 half over
//! one-time-padded values, and the outer Spartan proof that says those values were handled
//! correctly — becomes a Binius64 circuit.
//!
//! What it does NOT yet establish is that the circuit is *sound*. `compute_public_value` records a
//! claim rather than discharging one, because a recording can neither compute the value nor
//! recompute it the way the native verifier does. The count is asserted below rather than ignored,
//! so the debt is visible and a later change that quietly grows it fails here.

use binius_core::{constraint_system::ConstraintSystem, word::Word};
use binius_field::{BinaryField128bGhash as B128, arch::OptimalPackedB128};
use binius_frontend::{CircuitBuilder, CircuitStat};
use binius_hash::StdHashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_recursion::{Binius64BuilderChannel, zk_wrapped_builder::ZKWrappedBuilderChannel};
use binius_verifier::zk_config::ZKVerifier;

const LOG_INV_RATE: usize = 1;

/// A small circuit with a public output, so the statement is not degenerate.
fn small_circuit() -> ConstraintSystem {
	let builder = CircuitBuilder::new();
	for _ in 0..2 {
		let a = builder.add_witness();
		let b = builder.add_witness();
		let out = builder.add_inout();
		builder.assert_eq("and", builder.band(a, b), out);
	}
	builder.build().constraint_system().clone()
}

#[test]
fn a_zk_verification_records_as_a_circuit() {
	let cs = small_circuit();
	let n_inout = cs.n_inout;
	let zk = ZKVerifier::<StdHashSuite>::setup(cs, LOG_INV_RATE).unwrap();

	// One circuit holds both halves: the inner channel records into it, and the wrapper records
	// alongside into the same one.
	let builder_channel = Binius64BuilderChannel::new();
	let shared = builder_channel.shared();
	let inner = zk.basefold_compiler().create_channel(builder_channel);

	let mut wrapped =
		ZKWrappedBuilderChannel::new(inner, zk.outer_iop_verifier(), zk.outer_layout_arc(), shared)
			.expect("the oracle order is the one the wrapper lays down");

	let statement = wrapped.observe_words(&vec![Word::ZERO; n_inout]);
	zk.inner_iop_verifier()
		.verify(&statement, &mut wrapped)
		.expect("a symbolic run records rather than checks, so it cannot fail");

	let pending = wrapped.pending_public_values().len();
	let n_derived = wrapped.n_derived() as usize;
	let unwritten = wrapped.n_unwritten_public_slots();
	let inner = wrapped.finish().expect("the outer verification records");
	let recorded = inner.finish().unwrap().build();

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

	assert!(stat.n_gates > 0, "the verification must record something");
	assert!(
		stat.n_and_constraints > 0 && stat.n_bmul_constraints > 0,
		"both the hashing and the field arithmetic must be recorded"
	);
	// The property everything else rests on: the recording allocated the same wires, in the same
	// order, as the constraint builder that produced the layout. Nothing else reports a drift —
	// recording succeeds either way, and the circuit is merely unsatisfiable later, at a wire with
	// nothing to say about the cause — so it is checked here.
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
	let _ = B128::default();
	let _: Option<OptimalPackedB128> = None;
}
