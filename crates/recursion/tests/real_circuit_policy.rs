// Copyright 2026 The Binius Developers

//! The policy comparison on a real transaction circuit, not a stand-in.
//!
//! Every earlier comparison ran on a four-AND-gate placeholder, three orders of magnitude below the
//! point where the two policies cross, so all of them measured the wrong regime. `Constrain`'s cost
//! is the in-circuit monster evaluation and that is proportional to the INNER constraint count — at
//! depth one, the transaction's own circuit. So the answer depends entirely on how big a real
//! transaction is, and nothing here had ever asked one.
//!
//! An XMSS multi-signature verification is the apt choice for a post-quantum chain: it is the
//! signature check such a chain actually performs, and at ~149k constraints it is a real
//! transaction rather than a microbenchmark.
//!
//! Recording is symbolic — it needs the constraint system and no witness, no proof and no signing
//! — so this measures the thing that matters without paying for any of that.
//!
//! Run with `--release --nocapture`.

use binius_circuits::hash_based_sig::aggregate::{MultiSigWires, circuit_xmss_multisig};
use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment},
	word::Word,
};
use binius_frontend::{CircuitBuilder, CircuitStat};
use binius_hash::Blake3HashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_recursion::{
	AggregationRecorder, Recorded, ZKWrappedBuilderChannel, batch::record_batched_discharge,
};
use binius_verifier::zk_config::ZKVerifier;

const LOG_INV_RATE: usize = 2;
/// How many leaves the aggregate carries. Two is enough to separate the fixed cost of the
/// discharge from its per-leaf term.
const K: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Policy {
	Constrain,
	Collect,
}

/// A real transaction: `n` XMSS signatures verified against one message and epoch.
fn xmss_transaction(n: usize) -> ConstraintSystem {
	let builder = CircuitBuilder::new();
	let wires = MultiSigWires::new(&builder, n);
	circuit_xmss_multisig(&builder, &wires);
	builder.build().constraint_system().clone()
}

/// Records `K` leaves under `policy`; returns the recorded circuit's constraint count.
fn record(zk: &ZKVerifier<Blake3HashSuite>, inner: &ConstraintSystem, policy: Policy) -> usize {
	let recorder = AggregationRecorder::new();
	let mut claim_wires = Vec::new();
	for _ in 0..K {
		let channel = recorder.channel();
		let basefold = zk.basefold_compiler().create_channel(channel);
		let mut wrapped =
			ZKWrappedBuilderChannel::new(basefold, zk.outer_iop_verifier(), zk.outer_layout_arc())
				.unwrap();
		let inout = wrapped.observe_words(&vec![Word::ZERO; inner.n_inout]);
		let claim = zk
			.inner_iop_verifier()
			.verify(&inout, &mut wrapped)
			.unwrap();
		match policy {
			Policy::Constrain => wrapped.check_claim_in_gates(claim),
			Policy::Collect => {
				claim_wires.push(wrapped.claim_wires(&claim));
				drop(claim);
			}
		}
		drop(inout);
		let _ = wrapped.finish().unwrap();
	}
	if policy == Policy::Collect {
		let mut discharge = recorder.discharge_channel(claim_wires.len());
		record_batched_discharge(&mut discharge, inner, InoutSegment::Public, &claim_wires)
			.unwrap();
	}
	drop(claim_wires);
	let recorded: Recorded = recorder.build();
	let stat = CircuitStat::collect(&recorded.circuit);
	stat.n_and_constraints + stat.n_bmul_constraints + stat.n_zero_constraints
}

#[test]
fn which_policy_for_a_real_transaction() {
	println!("\nPolicy on a real transaction circuit (XMSS multi-signature), k = {K}\n");
	println!(
		"  {:>8}  {:>10}  {:>13}  {:>13}  {:>9}",
		"signers", "tx", "Constrain", "Collect", "saved"
	);
	for n_signers in [1usize, 4] {
		let inner = xmss_transaction(n_signers);
		let tx = inner.zero_constraints.len()
			+ inner.and_constraints.len()
			+ inner.imul_constraints.len()
			+ inner.bmul_constraints.len();
		let zk = ZKVerifier::<Blake3HashSuite>::setup(inner.clone(), LOG_INV_RATE).unwrap();
		let constrain = record(&zk, &inner, Policy::Constrain);
		let collect = record(&zk, &inner, Policy::Collect);
		println!(
			"  {n_signers:>8}  {tx:>10}  {constrain:>13}  {collect:>13}  {:>8.1}%",
			100.0 * (constrain as f64 - collect as f64) / constrain as f64
		);
	}
}
