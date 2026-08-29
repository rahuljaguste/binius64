// Copyright 2026 The Binius Developers

//! Aggregation end to end: several proofs verified inside one circuit, and their claims settled.
//!
//! This was `recursion_end_to_end.rs`, which upstream also owns and rewrites. Sharing that file
//! cost a conflict on every sync for tests that exercise entirely different APIs — theirs the
//! `RecursiveCircuit` and deferred claims, ours the aggregation recorder, the delegation policies
//! and the batched discharge. Ours lives here now, in a file upstream does not have.

//! The recursion pipeline, end to end, over a CRC-64 inner circuit.
//!
//! ```text
//!   build crc64  ->  prove it  ->  transcript
//!        |                              |
//!        |  verifier run symbolically   |  verifier run for real
//!        v                              v
//!   recursive circuit  <----------  its witness  ->  validated
//! ```
//!
//! One verifier runs over both channels and reaches the same operations in the same order.
//! The circuit the first produced is satisfied by the witness the second filled.
//!
//! The Merkle commitments are checked in-circuit, so tampering with their advice is rejected here.
//! The Fiat-Shamir state is not, so a challenge is still whatever the replay supplies.

use binius_core::{
	constraint_system::{InoutSegment, ValueVec},
	word::Word,
};
use binius_field::{Ghash128b as B128, arch::OptimalPackedB128};
use binius_frontend::{
	Circuit, CircuitBuilder, CircuitStat, MAX_ASSERTION_FAILURES, PopulateError, Wire,
	WitnessFiller,
};
use binius_hash::Blake3HashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::Prover;
use binius_recursion::{
	AggregationRecorder, Binius64BuilderChannel, Recorded, WitnessFillerChannel,
	merkle_gadget::Blake3Merkle,
};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
	Verifier,
	config::StdChallenger,
	delegated_claim::{
		Error as DischargeError, Level, claim_words, discharge_all, discharge_tree, runs,
	},
	deployment::PinnedConstraintSystem,
	monster_eval::evaluate_monster,
};

const LOG_INV_RATE: usize = 1;
const N_INPUT_WORDS: usize = 4;

// CRC-64/GO-ISO, reflected.
const POLY_REFLECTED: u64 = 0xd800000000000000;
const INIT: u64 = 0xffffffffffffffff;
const XOR_OUT: u64 = 0xffffffffffffffff;

fn crc64_reference(words: &[u64; N_INPUT_WORDS]) -> u64 {
	let mut crc = INIT;
	for &word in words {
		for i in 0..64 {
			let bit = (word >> i) & 1;
			let mix = (crc ^ bit) & 1;
			crc >>= 1;
			if mix != 0 {
				crc ^= POLY_REFLECTED;
			}
		}
	}
	crc ^ XOR_OUT
}

struct Crc64 {
	circuit: Circuit,
	input: [Wire; N_INPUT_WORDS],
	output: Wire,
}

/// Builds a CRC-64 circuit whose message and digest are its public interface.
fn crc64_circuit() -> Crc64 {
	let builder = CircuitBuilder::new();
	let input: [Wire; N_INPUT_WORDS] = std::array::from_fn(|_| builder.add_inout());

	let mut crc = builder.add_constant_64(INIT);
	let poly = builder.add_constant_64(POLY_REFLECTED);
	for word in input {
		for i in 0..64 {
			let bit = if i == 0 { word } else { builder.shr(word, i) };
			let mixed = builder.bxor(crc, bit);
			// Broadcast the low bit across the word: all ones iff it is set.
			let to_msb = builder.shl(mixed, 63);
			let mask = builder.sar(to_msb, 63);
			let poly_term = builder.band(mask, poly);
			let shifted = builder.shr(crc, 1);
			crc = builder.bxor(shifted, poly_term);
		}
	}
	let xor_out = builder.add_constant_64(XOR_OUT);
	let output = builder.bxor(crc, xor_out);
	builder.mark_inout(output);

	Crc64 {
		circuit: builder.build(),
		input,
		output,
	}
}

/// Fills the CRC-64 witness for one message.
fn crc64_witness(crc64: &Crc64, message: &[u64; N_INPUT_WORDS]) -> ValueVec {
	let mut filler = crc64.circuit.new_witness_filler();
	for (wire, &word) in crc64.input.iter().zip(message) {
		filler[*wire] = Word::from_u64(word);
	}
	crc64.circuit.populate_wire_witness(&mut filler).unwrap();
	assert_eq!(filler[crc64.output], Word::from_u64(crc64_reference(message)));
	filler.into_value_vec()
}

/// One CRC-64 statement, proved once, for the recursion pipeline to consume.
struct Proved {
	verifier: Verifier<Blake3HashSuite>,
	witness: ValueVec,
	proof: Vec<u8>,
}

/// Proves one CRC-64 statement, and checks it verifies natively.
///
/// A proof that fails here would make every recursion failure below ambiguous.
fn prove_crc64() -> Proved {
	prove_crc64_message([0x0123456789abcdef, 0xfedcba9876543210, 1, u64::MAX])
}

/// Proves one CRC-64 statement over a chosen message, so several distinct proofs can be made.
fn prove_crc64_message(message: [u64; N_INPUT_WORDS]) -> Proved {
	let crc64 = crc64_circuit();
	let witness = crc64_witness(&crc64, &message);

	let verifier =
		Verifier::<Blake3HashSuite>::setup(crc64.circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	let prover = Prover::<OptimalPackedB128, Blake3HashSuite>::setup(verifier.clone()).unwrap();

	let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
	prover.prove(&witness, &mut prover_transcript).unwrap();
	let proof = prover_transcript.finalize();

	let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof.clone());
	verifier.verify(witness.inout(), &mut transcript).unwrap();
	transcript.finalize().unwrap();

	Proved {
		verifier,
		witness,
		proof,
	}
}

/// Records the verifier run as a circuit.
///
/// The builder channel is wrapped in the same BaseFold layer the transcript channel gets.
/// What the verifier does over it becomes the circuit.
fn record(proved: &Proved) -> Recorded {
	let builder_channel = Binius64BuilderChannel::<Blake3Merkle>::new();
	let mut channel = proved
		.verifier
		.iop_compiler()
		.as_basefold()
		.expect("the recursion path opens with BaseFold")
		.create_channel(builder_channel);
	// The statement is observed by the caller, and what comes back is what the verifier reads.
	// On this channel those are wires, so the recorded circuit takes the statement as input
	// rather than baking it in.
	let inout = channel.observe_words(proved.witness.inout());
	proved
		.verifier
		.iop_verifier()
		.verify(&inout, &mut channel)
		.expect("the symbolic run records rather than checks, so it cannot fail")
		// Constrained: the wiring claim is discharged in recorded gates, which is what makes
		// this the sound-but-inner-proportional baseline.
		.check_symbolic(&mut channel)
		.expect("recording the discharge cannot fail");
	channel.finish().unwrap().build()
}

/// Replays the verifier over the real transcript, filling every wire the build recorded.
fn replay(proved: &Proved, recorded: &Recorded, filler: &mut WitnessFiller<'_>) {
	let mut transcript = VerifierTranscript::new(StdChallenger::default(), proved.proof.clone());
	let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
		&mut transcript,
		filler,
		recorded.inputs.clone(),
	);
	let mut channel = proved
		.verifier
		.iop_compiler()
		.as_basefold()
		.expect("the recursion path opens with BaseFold")
		.create_channel(filler_channel);
	let inout = channel.observe_words(proved.witness.inout());
	proved
		.verifier
		.iop_verifier()
		.verify(&inout, &mut channel)
		.unwrap()
		.check_symbolic(&mut channel)
		.unwrap();
	channel.finish().unwrap().finish();
}

#[test]
fn recursive_circuit_is_satisfied_by_a_real_proof() {
	let proved = prove_crc64();
	let recorded = record(&proved);
	let witness = &proved.witness;

	let stat = CircuitStat::collect(&recorded.circuit);
	println!(
		"recursive circuit: {} gates, {} AND, {} BMUL, {} ZERO, {} recorded inputs",
		stat.n_gates,
		stat.n_and_constraints,
		stat.n_bmul_constraints,
		stat.n_zero_constraints,
		recorded.inputs.len(),
	);
	assert!(stat.n_bmul_constraints > 0, "the verifier's field arithmetic should be recorded");

	// The statement reaches the circuit as wires, one per inout word, rather than as constants
	// baked in while building. That is what makes the recorded circuit verify a statement rather
	// than one fixed instance of it.
	let statement_wires = recorded
		.inputs
		.iter()
		.filter(|input| input.kind == "observe_words")
		.count();
	assert_eq!(statement_wires, witness.inout().len());

	// The decommitted layer is on wires now, which is what the opened leaves are matched against.
	assert!(
		recorded
			.inputs
			.iter()
			.any(|input| input.kind == "merkle_layer"),
		"the query phase must record the layer it decommits to"
	);

	// --- its witness ---------------------------------------------------------------------------
	// The same verifier runs again over the real transcript, and every value the circuit cannot
	// derive is written into the wire the build recorded for it.
	let mut filler = recorded.circuit.new_witness_filler();
	replay(&proved, &recorded, &mut filler);

	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the recorded circuit is satisfied by the replayed witness");
}

/// Flips one bit of the first recorded wire of `kind`, and returns why the circuit then fails.
///
/// The wire is tampered after an honest replay, so only that bit differs from a good witness.
fn reject_tampered(kind: &'static str) -> Vec<String> {
	let proved = prove_crc64();
	let recorded = record(&proved);
	let mut filler = recorded.circuit.new_witness_filler();
	replay(&proved, &recorded, &mut filler);

	let input = recorded
		.inputs
		.iter()
		.find(|input| input.kind == kind)
		.unwrap_or_else(|| panic!("the verifier must record at least one {kind} wire"));
	filler[input.wire] = Word(filler[input.wire].0 ^ 1);

	let error = recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect_err("a tampered witness must leave the circuit unsatisfied");

	// `..` is forced: `PopulateError` is non-exhaustive. Both of its fields are checked here.
	let PopulateError {
		failures, total, ..
	} = error;
	assert!(total > 0, "an unsatisfied circuit must report a failing assertion");
	assert_eq!(failures.len(), total.min(MAX_ASSERTION_FAILURES));
	for failure in &failures {
		assert!(!failure.detail.is_empty(), "a failure must carry a diagnostic");
	}
	failures.into_iter().map(|failure| failure.path).collect()
}

#[test]
fn a_tampered_layer_digest_leaves_the_circuit_unsatisfied() {
	// Invariant: the decommitted layer is folded to the root, so its digests are not free.
	//
	// Fixture state: one honest proof, replayed in full, with one layer digest then flipped.
	//
	//     before:  layer  -> fold -> the root the commitment carries
	//     after:   layer' -> fold -> a digest that root does not match
	//
	// A layer digest reaches no arithmetic anywhere in the verifier, so the fold is the only thing
	// that reads it. That is what makes this isolate the binding under test.
	let paths = reject_tampered("merkle_layer");
	assert!(
		paths.iter().any(|path| path.contains("verify_layer")),
		"a corrupted layer digest must fail the fold to the root: {paths:?}"
	);
}

#[test]
fn a_tampered_committed_vector_leaves_the_circuit_unsatisfied() {
	// Invariant: a vector sent in the clear is bound by the tree rebuilt over it.
	//
	// Fixture state: one honest proof, replayed in full, with one committed value then flipped.
	//
	//     before:  data  -> rebuild -> the root the commitment carries
	//     after:   data' -> rebuild -> a different root
	let paths = reject_tampered("committed_vector");
	assert!(
		paths.iter().any(|path| path.contains("verify_vector")),
		"a corrupted committed value must fail the rebuilt tree: {paths:?}"
	);
}

/// Records the verifier run with computed public values left as claims.
fn record_delegated(proved: &Proved) -> Recorded {
	let builder_channel = Binius64BuilderChannel::<Blake3Merkle>::new();
	let mut channel = proved
		.verifier
		.iop_compiler()
		.as_basefold()
		.expect("the recursion path opens with BaseFold")
		.create_channel(builder_channel);
	let inout = channel.observe_words(proved.witness.inout());
	let claim = proved
		.verifier
		.iop_verifier()
		.verify(&inout, &mut channel)
		.expect("the symbolic run records rather than checks, so it cannot fail");
	let mut inner = channel.finish().unwrap();
	inner.publish_claim(&claim.inputs, &claim.claimed);
	drop(claim);
	inner.build()
}

/// Replays against a delegated build, writing the claimed values into their wires.
fn replay_delegated(proved: &Proved, recorded: &Recorded, filler: &mut WitnessFiller<'_>) {
	let mut transcript = VerifierTranscript::new(StdChallenger::default(), proved.proof.clone());
	let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
		&mut transcript,
		filler,
		recorded.inputs.clone(),
	);
	let mut channel = proved
		.verifier
		.iop_compiler()
		.as_basefold()
		.expect("the recursion path opens with BaseFold")
		.create_channel(filler_channel);
	let inout = channel.observe_words(proved.witness.inout());
	let claim = proved
		.verifier
		.iop_verifier()
		.verify(&inout, &mut channel)
		.unwrap();
	let mut inner = channel.finish().unwrap();
	inner.fill_published_claim(&claim.inputs, claim.claimed);
	inner.finish();
}

/// Delegating the computed public values leaves a circuit the replay still satisfies, and shows
/// what constraining them costs.
///
/// The delegated circuit is *not* sound — nothing ties the claim wires to the function they are
/// supposed to be the value of. This measures the prize, and pins the claim count so that the
/// accumulation which will discharge them knows how many it must carry.
#[test]
fn delegating_public_values_removes_the_inner_proportional_cost() {
	let proved = prove_crc64();

	let constrained = CircuitStat::collect(&record(&proved).circuit);
	let recorded = record_delegated(&proved);
	let delegated = CircuitStat::collect(&recorded.circuit);

	let claims = recorded
		.inputs
		.iter()
		.filter(|input| input.kind == "public_value")
		.count();
	println!(
		"constrained: gates={} BMUL={}\ndelegated:   gates={} BMUL={}  ({} claim wires)",
		constrained.n_gates,
		constrained.n_bmul_constraints,
		delegated.n_gates,
		delegated.n_bmul_constraints,
		claims,
	);

	assert!(claims > 0, "delegation must leave claims behind");
	assert!(
		delegated.n_bmul_constraints < constrained.n_bmul_constraints,
		"delegation must remove field arithmetic, not add it"
	);

	// The delegated circuit is still a circuit: the replay fills every wire it recorded, claims
	// included, and everything else it constrains still holds.
	let mut filler = recorded.circuit.new_witness_filler();
	replay_delegated(&proved, &recorded, &mut filler);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the delegated circuit is satisfied by the replayed witness");
}

/// The recorded circuit is a statement about a *particular* inner statement, not an existential.
///
/// With the statement on witness wires the circuit proves only that some statement and some proof
/// verify together, which any valid proof of anything satisfies. Aggregating those would prove
/// that something was verified, not that these transactions were. Putting the statement in the
/// public segment is what makes the claim specific.
#[test]
fn the_recorded_circuit_names_the_statement_it_verified() {
	let proved = prove_crc64();
	let n_statement = proved.witness.inout().len();
	assert!(n_statement > 0, "the fixture must have a statement to name");

	let constrained = record(&proved);
	assert_eq!(
		constrained.circuit.constraint_system().n_inout,
		n_statement,
		"the inner statement must be the recorded circuit's public statement"
	);

	// Delegation adds the claim to it, point and value both: a value without the point it was
	// evaluated at is uncheckable, so the pair goes out together.
	let delegated = record_delegated(&proved);
	let claim_wires = delegated
		.inputs
		.iter()
		.filter(|i| i.kind == "public_value" || i.kind == "public_value_input")
		.count();
	println!("claim occupies {claim_wires} wires ({} field elements)", claim_wires / 2);
	assert!(claim_wires > 2, "the point must be published, not just the value");
	assert_eq!(
		delegated.circuit.constraint_system().n_inout,
		n_statement + claim_wires,
		"a delegated claim must be public alongside the statement"
	);

	// It is still a circuit the replay satisfies, with the statement now public.
	let mut filler = constrained.circuit.new_witness_filler();
	replay(&proved, &constrained, &mut filler);
	constrained
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the recorded circuit is satisfied with its statement made public");
}

/// A recursion proof is bound to the statement it names, and rejects any other.
///
/// This is the point of the public segment. With the statement on witness wires there would be
/// nothing to disagree with: the verifier would supply no statement and accept the proof on its
/// own terms.
#[test]
fn a_recursion_proof_rejects_a_different_statement() {
	let proved0 = prove_crc64();
	let recorded = record(&proved0);

	let mut filler = recorded.circuit.new_witness_filler();
	replay(&proved0, &recorded, &mut filler);
	recorded.circuit.populate_wire_witness(&mut filler).unwrap();
	let witness = filler.into_value_vec();

	let verifier = Verifier::<Blake3HashSuite>::setup(
		recorded.circuit.constraint_system().clone(),
		LOG_INV_RATE,
	)
	.unwrap();
	let prover = Prover::<OptimalPackedB128, Blake3HashSuite>::setup(verifier.clone()).unwrap();
	let mut pt = ProverTranscript::new(StdChallenger::default());
	prover.prove(&witness, &mut pt).unwrap();
	let proof = pt.finalize();

	// The statement it was proved for verifies.
	let mut vt = VerifierTranscript::new(StdChallenger::default(), proof.clone());
	verifier.verify(witness.inout(), &mut vt).unwrap();
	vt.finalize().unwrap();

	// Any other does not. One flipped bit of the named statement is enough.
	let mut tampered = witness.inout().to_vec();
	assert!(!tampered.is_empty(), "the recorded circuit must name a statement to tamper");
	tampered[0] = Word(tampered[0].0 ^ 1);
	let mut vt = VerifierTranscript::new(StdChallenger::default(), proof);
	assert!(
		verifier.verify(&tampered, &mut vt).is_err(),
		"a recursion proof must not verify against a statement it did not name"
	);
}

/// Delegated claims accumulate in the public statement on their own, without a carrying protocol.
///
/// Level N observes level N-1's public statement, which already contains every claim below it, and
/// appends its own. So the root's statement names all of them and a verifier that can discharge
/// the set needs nothing else carried alongside the proof.
#[test]
fn delegated_claims_accumulate_up_the_levels() {
	let proved0 = prove_crc64();
	let n_statement = proved0.witness.inout().len();

	let claim_wires = |r: &Recorded| {
		r.inputs
			.iter()
			.filter(|i| i.kind == "public_value" || i.kind == "public_value_input")
			.count()
	};

	let recorded1 = record_delegated(&proved0);
	let inout1 = recorded1.circuit.constraint_system().n_inout;
	assert_eq!(
		inout1,
		n_statement + claim_wires(&recorded1),
		"level 1 names the statement and its own claim"
	);

	let mut filler1 = recorded1.circuit.new_witness_filler();
	replay_delegated(&proved0, &recorded1, &mut filler1);
	recorded1
		.circuit
		.populate_wire_witness(&mut filler1)
		.unwrap();
	let witness1 = filler1.into_value_vec();
	assert_eq!(witness1.inout().len(), inout1);

	let verifier1 = Verifier::<Blake3HashSuite>::setup(
		recorded1.circuit.constraint_system().clone(),
		LOG_INV_RATE,
	)
	.unwrap();
	let prover1 = Prover::<OptimalPackedB128, Blake3HashSuite>::setup(verifier1.clone()).unwrap();
	let mut pt = ProverTranscript::new(StdChallenger::default());
	prover1.prove(&witness1, &mut pt).unwrap();
	let proof1 = pt.finalize();
	let mut vt = VerifierTranscript::new(StdChallenger::default(), proof1.clone());
	verifier1.verify(witness1.inout(), &mut vt).unwrap();
	vt.finalize().unwrap();

	let proved1 = Proved {
		verifier: verifier1,
		witness: witness1,
		proof: proof1,
	};

	let recorded2 = record_delegated(&proved1);
	let inout2 = recorded2.circuit.constraint_system().n_inout;
	println!("ACCUM: statement={n_statement} level1_inout={inout1} level2_inout={inout2}");

	// Level 2 carries everything level 1 named, plus one more claim. Nothing is dropped and
	// nothing needs a side channel.
	assert_eq!(
		inout2,
		inout1 + claim_wires(&recorded2),
		"level 2 must carry level 1's whole statement, claim included, and add its own"
	);
}

/// A delegated claim is discharged by evaluating the same function at the point it published, and
/// a claim that is not that evaluation is rejected.
///
/// This is what makes the delegated policy usable: the circuit stops saying anything about the
/// value, and this says it instead.
#[test]
fn a_delegated_claim_discharges_and_a_wrong_one_does_not() {
	let proved = prove_crc64();
	let recorded = record_delegated(&proved);

	let mut filler = recorded.circuit.new_witness_filler();
	replay_delegated(&proved, &recorded, &mut filler);
	recorded.circuit.populate_wire_witness(&mut filler).unwrap();
	let witness = filler.into_value_vec();

	let inner_cs = proved.verifier.constraint_system();
	let public = witness.inout();

	// The claim the honest replay published is the evaluation at the point it published.
	let n_statement = proved.witness.inout().len();
	assert_eq!(
		discharge_all(
			PinnedConstraintSystem::in_process(inner_cs),
			InoutSegment::Public,
			public,
			n_statement
		),
		Ok(1),
		"an honestly filled claim must discharge"
	);

	// Any other value is not. The value is the last element, so its low half is the second word
	// from the end.
	let mut tampered = public.to_vec();
	let value_lo = tampered.len() - 2;
	tampered[value_lo] = Word(tampered[value_lo].0 ^ 1);
	assert_eq!(
		discharge_all(
			PinnedConstraintSystem::in_process(inner_cs),
			InoutSegment::Public,
			&tampered,
			n_statement
		),
		Err(DischargeError::Mismatch),
		"a claim that is not the evaluation must be rejected"
	);

	// So is an honest value claimed at a point it was not evaluated at.
	let mut moved = public.to_vec();
	let point_start = moved.len() - claim_words(inner_cs, InoutSegment::Public);
	moved[point_start] = Word(moved[point_start].0 ^ 1);
	assert_eq!(
		discharge_all(
			PinnedConstraintSystem::in_process(inner_cs),
			InoutSegment::Public,
			&moved,
			n_statement
		),
		Err(DischargeError::Mismatch),
		"a value must be claimed at the point it was evaluated at"
	);
}

/// The published claim point is pinned to the challenge the circuit derived.
///
/// Delegation takes the monster evaluation out of the circuit, so the circuit deliberately says
/// nothing about the claim's *value*. It must still say where that value was claimed. Discharging
/// checks `value == monster(point)` at whatever point the statement carries, and the monster is
/// multilinear — linear in each coordinate — so a prover free to choose the point solves
/// `a + b*t = v` for one that hits whatever value its proof needs. Both checks would pass and
/// delegation would prove nothing.
///
/// `assert_eq_v("public_value_input[i]")` in the recording channel is what stands between those
/// two facts, and it is the *only* in-circuit reader of those wires: without it they are free.
/// Nothing tested it. The sibling above tampers the native word vector, which never reaches a
/// circuit; the other delegated tests only count these wires. Measured: deleting the pin left this
/// entire suite green.
///
/// So the control has to corrupt past the native gate. The forgery below moves a coordinate of the
/// point and then claims the value the monster genuinely takes there — precisely the claim
/// `discharge_all` is built to accept. The first half asserts that it does accept it, which is
/// what makes the second half mean something: only the circuit can refuse this witness.
#[test]
fn a_delegated_claim_is_pinned_to_the_point_the_circuit_derived() {
	let proved = prove_crc64();
	let recorded = record_delegated(&proved);

	let mut filler = recorded.circuit.new_witness_filler();
	replay_delegated(&proved, &recorded, &mut filler);
	recorded.circuit.populate_wire_witness(&mut filler).unwrap();
	let witness = filler.into_value_vec();

	let inner_cs = proved.verifier.constraint_system();
	let n_statement = proved.witness.inout().len();

	// Move one coordinate, then re-evaluate the monster there and claim that. The claim is honest
	// about everything except which point the verifier actually reached.
	let mut forged = witness.inout().to_vec();
	let point_start = forged.len() - claim_words(inner_cs, InoutSegment::Public);
	let value_lo = forged.len() - 2;
	forged[point_start] = Word(forged[point_start].0 ^ 1);

	let moved_point = forged[point_start..value_lo]
		.chunks_exact(2)
		.map(|pair| B128::from(u128::from(pair[0].0) | (u128::from(pair[1].0) << 64)))
		.collect::<Vec<_>>();
	let moved_value = u128::from(
		evaluate_monster::<B128>(inner_cs, InoutSegment::Public, &moved_point)
			.expect("moving a coordinate keeps the point the length the layout calls for"),
	);
	forged[value_lo] = Word::from_u64(moved_value as u64);
	forged[value_lo + 1] = Word::from_u64((moved_value >> 64) as u64);

	assert_eq!(
		discharge_all(
			PinnedConstraintSystem::in_process(inner_cs),
			InoutSegment::Public,
			&forged,
			n_statement
		),
		Ok(1),
		"the forgery must satisfy native discharging, or it is not the attack this pins"
	);

	// The circuit refuses it. Writing the moved coordinate into its wire leaves the pin comparing
	// it against the challenge the circuit derived, which the tamper did not touch.
	let mut tampered = recorded.circuit.new_witness_filler();
	replay_delegated(&proved, &recorded, &mut tampered);
	let point_wire = recorded
		.inputs
		.iter()
		.find(|input| input.kind == "public_value_input")
		.expect("a delegated recording must publish the point it evaluated at");
	tampered[point_wire.wire] = Word(tampered[point_wire.wire].0 ^ 1);

	let PopulateError { failures, .. } = recorded
		.circuit
		.populate_wire_witness(&mut tampered)
		.expect_err("a claim moved to another point must leave the circuit unsatisfied");
	assert!(
		failures
			.iter()
			.any(|failure| failure.path.contains("public_value_input")),
		"the point pin must be what rejects it, not something downstream: {:?}",
		failures.iter().map(|f| &f.path).collect::<Vec<_>>()
	);

	// The value pin, in isolation. The claim's value reaches the circuit as a received message
	// (Fiat-Shamir-bound), and the published copy is pinned to it; the copy feeds nothing
	// downstream, so that pin is the one constraint that can catch a moved copy. Without it a
	// prover could pair the honest point with any published value a native discharger would
	// accept at some other transcript.
	let mut tampered = recorded.circuit.new_witness_filler();
	replay_delegated(&proved, &recorded, &mut tampered);
	let value_wire = recorded
		.inputs
		.iter()
		.find(|input| input.kind == "public_value")
		.expect("a delegated recording must publish the claim's value");
	tampered[value_wire.wire] = Word(tampered[value_wire.wire].0 ^ 1);
	let PopulateError { failures, .. } = recorded
		.circuit
		.populate_wire_witness(&mut tampered)
		.expect_err("a moved value copy alone must leave the circuit unsatisfied");
	assert!(
		failures
			.iter()
			.any(|failure| failure.path.contains("public_value")),
		"the value pin must be what rejects it: {:?}",
		failures.iter().map(|f| &f.path).collect::<Vec<_>>()
	);
}

/// Records several verifier runs into one circuit.
fn record_aggregate(proofs: &[Proved], delegate: bool) -> Recorded {
	let recorder = if delegate {
		AggregationRecorder::with_delegated_public_values()
	} else {
		AggregationRecorder::new()
	};
	for proved in proofs {
		let mut channel = proved
			.verifier
			.iop_compiler()
			.as_basefold()
			.expect("the recursion path opens with BaseFold")
			.create_channel(recorder.channel());
		let inout = channel.observe_words(proved.witness.inout());
		let claim = proved
			.verifier
			.iop_verifier()
			.verify(&inout, &mut channel)
			.expect("the symbolic run records rather than checks, so it cannot fail");
		if delegate {
			let mut inner = channel.finish().unwrap();
			inner.publish_claim(&claim.inputs, &claim.claimed);
		} else {
			claim
				.check_symbolic(&mut channel)
				.expect("recording the discharge cannot fail");
			// Dropped here, so the builder is free by the time `build` reclaims it.
			let _ = channel.finish().unwrap();
		}
	}
	recorder.build()
}

/// Replays every proof in turn, each starting where the last stopped.
fn replay_aggregate(
	proofs: &[Proved],
	recorded: &Recorded,
	filler: &mut WitnessFiller<'_>,
	delegate: bool,
) {
	let mut remaining = recorded.inputs.clone();
	for proved in proofs {
		let mut transcript =
			VerifierTranscript::new(StdChallenger::default(), proved.proof.clone());
		let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
			&mut transcript,
			filler,
			remaining,
		);
		let mut channel = proved
			.verifier
			.iop_compiler()
			.as_basefold()
			.expect("the recursion path opens with BaseFold")
			.create_channel(filler_channel);
		let inout = channel.observe_words(proved.witness.inout());
		let claim = proved
			.verifier
			.iop_verifier()
			.verify(&inout, &mut channel)
			.unwrap();
		let mut inner = channel.finish().unwrap();
		if delegate {
			inner.fill_published_claim(&claim.inputs, claim.claimed);
		} else {
			// The constrained build discharged the claim in gates; the replay's own values
			// already satisfy them, and the equality holds natively too.
			claim.check_native().unwrap();
		}
		remaining = inner.into_remaining();
	}
	assert!(remaining.is_empty(), "{} recorded wires went unfilled", remaining.len());
}

/// Several proofs verify in one circuit, and it names every statement and claim it aggregated.
///
/// A circuit that verifies one proof is recursion; this is the aggregation the tree is built from.
/// Each proof brings its own transcript, so each run gets its own Fiat-Shamir state — sharing one
/// would derive challenges no prover used and leave the circuit unsatisfiable.
#[test]
fn several_proofs_aggregate_into_one_circuit() {
	let proofs: Vec<Proved> = (0..3u64)
		.map(|i| {
			prove_crc64_message([
				0x0123456789abcdef ^ i,
				0xfedcba9876543210,
				i + 1,
				u64::MAX - i,
			])
		})
		.collect();
	let n_statement: usize = proofs.iter().map(|p| p.witness.inout().len()).sum();

	let one = CircuitStat::collect(&record_aggregate(&proofs[..1], true).circuit);
	let recorded = record_aggregate(&proofs, true);
	let all = CircuitStat::collect(&recorded.circuit);
	println!(
		"AGGREGATE 1 proof: gates={}   3 proofs: gates={}  ratio={:.2}x",
		one.n_gates,
		all.n_gates,
		all.n_gates as f64 / one.n_gates as f64
	);

	// The public statement names every proof: each run appended its statement, and delegation its
	// claim. One claim per proof is what the batching argument will collapse.
	let claims = recorded
		.inputs
		.iter()
		.filter(|i| i.kind == "public_value")
		.count();
	assert_eq!(claims / 2, proofs.len(), "one claim per proof aggregated");
	assert!(
		recorded.circuit.constraint_system().n_inout > n_statement,
		"the aggregate must name every statement it verified, and the claims besides"
	);

	// And it is satisfied: three independent transcripts, three challengers, one circuit.
	let mut filler = recorded.circuit.new_witness_filler();
	replay_aggregate(&proofs, &recorded, &mut filler, true);
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the aggregate is satisfied by replaying every proof");
}

/// Every aggregated proof's claim is checked, not just the last one.
///
/// The public segment is laid down per proof, so the claims are interleaved rather than gathered
/// at the end. Reading one claim off the end discharges the last proof's and silently passes over
/// the rest — which is worse than not checking at all, because it reports success.
#[test]
fn every_aggregated_claim_is_discharged() {
	let proofs: Vec<Proved> = (0..3u64)
		.map(|i| {
			prove_crc64_message([
				0x0123456789abcdef ^ i,
				0xfedcba9876543210,
				i + 1,
				u64::MAX - i,
			])
		})
		.collect();
	let recorded = record_aggregate(&proofs, true);
	let mut filler = recorded.circuit.new_witness_filler();
	replay_aggregate(&proofs, &recorded, &mut filler, true);
	recorded.circuit.populate_wire_witness(&mut filler).unwrap();
	let witness = filler.into_value_vec();

	let inner_cs = proofs[0].verifier.constraint_system();
	let n_statement = proofs[0].witness.inout().len();
	let public = witness.inout();

	// All three discharge, and the count is what says all three were looked at.
	assert_eq!(
		discharge_all(
			PinnedConstraintSystem::in_process(inner_cs),
			InoutSegment::Public,
			public,
			n_statement
		),
		Ok(proofs.len()),
		"every aggregated claim must be checked"
	);

	// The count is a shape quantity, not a distinctness certificate: `runs` is how a caller reads
	// the slots and checks whatever its protocol needs.
	let statements: Vec<&[Word]> = runs(inner_cs, InoutSegment::Public, public, n_statement)
		.expect("a well-formed aggregate must divide into runs")
		.collect();
	assert_eq!(statements.len(), proofs.len());
	for (slot, proved) in statements.iter().zip(&proofs) {
		assert_eq!(*slot, proved.witness.inout(), "each slot must name its own proof's statement");
	}
	assert_ne!(statements[0], statements[1], "the fixture's statements must differ");

	// Corrupting the *first* proof's claim must be caught. Reading a claim off the end would
	// check only the third and report success here.
	let stride = n_statement + claim_words(inner_cs, InoutSegment::Public);
	let first_value_lo = stride - 2;
	let mut tampered = public.to_vec();
	tampered[first_value_lo] = Word(tampered[first_value_lo].0 ^ 1);
	assert_eq!(
		discharge_all(
			PinnedConstraintSystem::in_process(inner_cs),
			InoutSegment::Public,
			&tampered,
			n_statement
		),
		Err(DischargeError::Mismatch),
		"a bad claim on the first proof must be caught, not passed over"
	);
}

/// An unsatisfied aggregate says which proof failed.
///
/// The naming counters restart per run, so without namespacing every run would call its first
/// Merkle check `layer[0]` and a diagnostic could not tell proof 0's failure from proof 2's.
#[test]
fn an_unsatisfied_aggregate_names_the_proof_that_failed() {
	let proofs: Vec<Proved> = (0..3u64)
		.map(|i| {
			prove_crc64_message([
				0x0123456789abcdef ^ i,
				0xfedcba9876543210,
				i + 1,
				u64::MAX - i,
			])
		})
		.collect();
	let recorded = record_aggregate(&proofs, false);
	let mut filler = recorded.circuit.new_witness_filler();
	replay_aggregate(&proofs, &recorded, &mut filler, false);

	// Break the *last* proof's first layer digest, so a run-agnostic name would point at the
	// first proof's check instead.
	let target = recorded
		.inputs
		.iter()
		.rfind(|input| input.kind == "merkle_layer")
		.expect("the query phase must record layer digests");
	filler[target.wire] = Word(filler[target.wire].0 ^ 1);

	let error = recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect_err("a tampered aggregate must be unsatisfied");
	let PopulateError { failures, .. } = error;
	let paths: Vec<String> = failures.into_iter().map(|f| f.path).collect();

	assert!(
		paths.iter().any(|p| p.contains("verify_layer")),
		"the failure must name the Merkle check that broke: {paths:?}"
	);
	assert!(
		paths.iter().any(|p| p.contains("proof[2]")),
		"the failure must name which proof it came from: {paths:?}"
	);

	// A layer digest reaches no arithmetic, so that failure surfaces in `verify_layer`. The
	// arithmetic's own checks land in `assert_zero`, which the channel emits itself rather than a
	// gadget — so tamper something that reaches it, or the namespacing of the case that matters
	// most goes untested. An opened value does: it is hashed into its leaf *and* consumed by the
	// sumcheck, so one tamper exercises both namespaces at once.
	let recorded = record_aggregate(&proofs, true);
	let mut filler = recorded.circuit.new_witness_filler();
	replay_aggregate(&proofs, &recorded, &mut filler, true);
	let opened = recorded
		.inputs
		.iter()
		.rfind(|input| input.kind == "opening")
		.expect("the query phase must record opened values");
	filler[opened.wire] = Word(filler[opened.wire].0 ^ 1);
	let PopulateError { failures, .. } = recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect_err("a tampered opening must be unsatisfied");
	let paths: Vec<String> = failures.into_iter().map(|f| f.path).collect();
	assert!(
		paths.iter().any(|p| p.contains("assert_zero")),
		"a tampered opening must fail the arithmetic: {paths:?}"
	);
	assert!(
		paths.iter().any(|p| p.contains("proof[2]")),
		"even the arithmetic's own check must name the proof it came from: {paths:?}"
	);
	assert!(
		!paths.iter().any(|p| p.contains("proof[0]")),
		"an untouched proof must not be blamed: {paths:?}"
	);

	// The published claim is a case of its own, and one the merge onto `WiringEval` created.
	// The claimed value now sits on the witness wire `recv_public_claim` read it onto, and
	// `publish_claim` pins a public copy to it; the arithmetic reads the witness wire, not the
	// copy. So moving the copy is caught by that pin alone — a prover who forges the claim it
	// publishes, while leaving the run beneath it honest, is refused by name.
	let mut filler = recorded.circuit.new_witness_filler();
	replay_aggregate(&proofs, &recorded, &mut filler, true);
	let claim = recorded
		.inputs
		.iter()
		.rfind(|input| input.kind == "public_value")
		.expect("a delegated run must record a claim");
	filler[claim.wire] = Word(filler[claim.wire].0 ^ 1);
	let PopulateError { failures, .. } = recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect_err("a forged published claim must be unsatisfied");
	let paths: Vec<String> = failures.into_iter().map(|f| f.path).collect();
	assert!(
		paths.iter().any(|p| p.contains("public_value")),
		"a forged published claim must fail the pin that ties it to the run: {paths:?}"
	);
	// `all` over an empty list is true, so the blame check below would pass on no failures at all.
	assert!(!paths.is_empty(), "an unsatisfied circuit must name at least one check");
	assert!(
		paths.iter().all(|p| p.contains("proof[2]")),
		"only the proof whose claim was moved may be blamed: {paths:?}"
	);
}

/// The named statement is what the circuit verified, not merely a public word beside it.
///
/// The sibling test — flipping a word of the public statement and watching the *proof* fail —
/// passes for a weaker reason than it claims: Binius64 folds the whole public segment into
/// `public_eval`, so any change to any public word breaks the final check whether or not that word
/// reaches a single constraint. A circuit with a dangling inout wire passes that test.
///
/// This one holds the proof fixed and substitutes the statement at the wire level. The tie it
/// exercises is that `observe_words` absorbs the *same* wires the verifier goes on to fold in, so a
/// statement the proof was not about cannot be made to fit.
#[test]
fn a_statement_the_proof_was_not_about_does_not_fit_the_circuit() {
	let proved = prove_crc64_message([1, 2, 3, 4]);
	let other = prove_crc64_message([1, 2, 3, 5]);
	assert_ne!(
		proved.witness.inout(),
		other.witness.inout(),
		"the two statements must differ for this to test anything"
	);

	let recorded = record(&proved);
	let mut filler = recorded.circuit.new_witness_filler();
	replay(&proved, &recorded, &mut filler);

	// Honest first: the statement it was recorded for satisfies it.
	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the recorded statement must satisfy its own circuit");

	// Now swap only the statement wires, leaving every byte of the proof in place.
	let mut filler = recorded.circuit.new_witness_filler();
	replay(&proved, &recorded, &mut filler);
	let statement: Vec<_> = recorded
		.inputs
		.iter()
		.filter(|input| input.kind == "observe_words")
		.collect();
	assert_eq!(statement.len(), other.witness.inout().len());
	for (input, &word) in statement.iter().zip(other.witness.inout()) {
		filler[input.wire] = word;
	}

	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect_err("a proof of one statement must not satisfy the circuit for another");
}

/// A nested chain's claims are all checked, including the ones buried inside a statement.
///
/// At level two, level one's claim sits inside what level two calls its statement. A one-level
/// discharge walks straight past it and reports success — and nothing else can catch it, because
/// delegating is precisely the removal of any circuit constraint on that value.
#[test]
fn a_nested_chain_discharges_every_level() {
	let proved0 = prove_crc64();
	let leaf_statement = proved0.witness.inout().len();

	let recorded1 = record_delegated(&proved0);
	let mut filler1 = recorded1.circuit.new_witness_filler();
	replay_delegated(&proved0, &recorded1, &mut filler1);
	recorded1
		.circuit
		.populate_wire_witness(&mut filler1)
		.unwrap();
	let witness1 = filler1.into_value_vec();
	let level1_statement = witness1.inout().len();

	let verifier1 = Verifier::<Blake3HashSuite>::setup(
		recorded1.circuit.constraint_system().clone(),
		LOG_INV_RATE,
	)
	.unwrap();
	let prover1 = Prover::<OptimalPackedB128, Blake3HashSuite>::setup(verifier1.clone()).unwrap();
	let mut pt = ProverTranscript::new(StdChallenger::default());
	prover1.prove(&witness1, &mut pt).unwrap();
	let proved1 = Proved {
		verifier: verifier1,
		witness: witness1,
		proof: pt.finalize(),
	};

	let recorded2 = record_delegated(&proved1);
	let mut filler2 = recorded2.circuit.new_witness_filler();
	replay_delegated(&proved1, &recorded2, &mut filler2);
	recorded2
		.circuit
		.populate_wire_witness(&mut filler2)
		.unwrap();
	let witness2 = filler2.into_value_vec();

	let cs0 = proved0.verifier.constraint_system();
	let cs1 = proved1.verifier.constraint_system();
	let levels = [
		Level {
			constraint_system: cs1,
			arity: 1,
		},
		Level {
			constraint_system: cs0,
			arity: 1,
		},
	];
	let public = witness2.inout();

	// Two levels, two claims.
	assert_eq!(
		discharge_tree(&levels, InoutSegment::Public, public, leaf_statement),
		Ok(2),
		"a two-level chain must have both its claims checked"
	);

	// A one-level discharge sees only the outer one. Kept as a live demonstration of why the
	// nested walk exists rather than a comment claiming it.
	assert_eq!(
		discharge_all(
			PinnedConstraintSystem::in_process(cs1),
			InoutSegment::Public,
			public,
			level1_statement
		),
		Ok(1),
		"one level checks one claim"
	);

	// The buried claim is the one that matters: corrupt it and the nested walk must object.
	let inner_value_lo = level1_statement - 2;
	let mut tampered = public.to_vec();
	tampered[inner_value_lo] = Word(tampered[inner_value_lo].0 ^ 1);
	assert_eq!(
		discharge_tree(&levels, InoutSegment::Public, &tampered, leaf_statement),
		Err(DischargeError::Mismatch),
		"a corrupted level-one claim must be caught"
	);
	assert_eq!(
		discharge_all(
			PinnedConstraintSystem::in_process(cs1),
			InoutSegment::Public,
			&tampered,
			level1_statement
		),
		Ok(1),
		"and a one-level discharge must be seen not to catch it"
	);
}
