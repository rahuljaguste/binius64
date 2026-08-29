// Copyright 2026 The Binius Developers

//! A real two-level chain with in-circuit batching at both levels.
//!
//! Level 1 verifies a CRC-64 proof under `Collect` and publishes one collapsed claim about the
//! leaf system. Level 2 verifies two level-1 proofs, holding — per child — one fresh monster
//! claim about the level-1 system and one inherited collapsed claim about the leaf system carried
//! in the child's statement. It batches BOTH kinds in one discharge across the two
//! constraint-system groups and publishes ONE collapsed claim spanning the chain, which
//! discharges natively above.
//!
//! The rejections cover both kinds: a corrupted fresh claim and a wire-tampered inherited claim
//! each leave the level-2 circuit unsatisfiable, a tampered inherited claim handed to the batch
//! protocol fails its value gate, and a tampered chain claim is refused by the native discharge
//! above. A finding worth the record: the collapsed value wire is NOT free — the in-circuit
//! terminal assert binds it to the batch fold — so a lying level-1 prover cannot simply write a
//! different value; the residual freedom is the transcript streams, each of which folds into a
//! published claim that some level's batch or the root's discharge checks.

use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment, ValueVec},
	word::Word,
};
use binius_field::{Field, arch::OptimalPackedB128};
use binius_frontend::{Circuit, CircuitBuilder, Wire, WitnessFiller};
use binius_hash::Blake3HashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_prover::{
	Prover,
	delegated_batch::{prove_batched_basis_discharge, prove_batched_discharge},
	protocols::shift::KeyCollection,
};
use binius_recursion::{
	AggregationRecorder, Recorded, WitnessFillerChannel,
	batch::{
		claim_elems_flat, record_batched_basis_discharge, record_batched_discharge,
		replay_batched_basis_discharge, replay_batched_discharge,
	},
	merkle_gadget::Blake3Merkle,
};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{
	Verifier,
	config::{B128, StdChallenger},
	delegated_batch::{
		BasisClaim, ClaimsBound, CollapsedClaim, DelegatedClaim, Error as BatchError,
		collapsed_claim_words, discharge_collapsed,
	},
	deployment::PinnedConstraintSystem,
	monster_eval::MonsterEvalLayout,
};

const LOG_INV_RATE: usize = 1;
const N_INPUT_WORDS: usize = 4;

const POLY_REFLECTED: u64 = 0xd800000000000000;
const INIT: u64 = 0xffffffffffffffff;
const XOR_OUT: u64 = 0xffffffffffffffff;

fn crc64_circuit() -> (Circuit, [Wire; N_INPUT_WORDS]) {
	let builder = CircuitBuilder::new();
	let input: [Wire; N_INPUT_WORDS] = std::array::from_fn(|_| builder.add_inout());
	let mut crc = builder.add_constant_64(INIT);
	let poly = builder.add_constant_64(POLY_REFLECTED);
	for word in input {
		for i in 0..64 {
			let bit = if i == 0 { word } else { builder.shr(word, i) };
			let mixed = builder.bxor(crc, bit);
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
	(builder.build(), input)
}

struct Proved {
	verifier: Verifier<Blake3HashSuite>,
	witness: ValueVec,
	proof: Vec<u8>,
}

fn prove_witness(verifier: &Verifier<Blake3HashSuite>, witness: ValueVec) -> Proved {
	let prover = Prover::<OptimalPackedB128, Blake3HashSuite>::setup(verifier.clone()).unwrap();
	let mut transcript = ProverTranscript::new(StdChallenger::default());
	prover.prove(&witness, &mut transcript).unwrap();
	let proof = transcript.finalize();
	let mut check = VerifierTranscript::new(StdChallenger::default(), proof.clone());
	verifier.verify(witness.inout(), &mut check).unwrap();
	check.finalize().unwrap();
	Proved {
		verifier: verifier.clone(),
		witness,
		proof,
	}
}

fn prove_crc64_message(message: [u64; N_INPUT_WORDS]) -> Proved {
	let (circuit, input) = crc64_circuit();
	let mut filler = circuit.new_witness_filler();
	for (wire, &word) in input.iter().zip(&message) {
		filler[*wire] = Word::from_u64(word);
	}
	circuit.populate_wire_witness(&mut filler).unwrap();
	let witness = filler.into_value_vec();
	let verifier =
		Verifier::<Blake3HashSuite>::setup(circuit.constraint_system().clone(), LOG_INV_RATE)
			.unwrap();
	prove_witness(&verifier, witness)
}

/// Records the level-1 circuit: one leaf verification under `Collect`, its claim batched and
/// collapsed in the same circuit.
fn record_level_1(leaf: &Proved) -> Recorded {
	let recorder = AggregationRecorder::with_collected_public_values();
	let mut claim_wires = Vec::new();
	{
		let mut channel = leaf
			.verifier
			.iop_compiler()
			.as_basefold()
			.expect("the recursion path opens with BaseFold")
			.create_channel(recorder.channel());
		let inout = channel.observe_words(leaf.witness.inout());
		let claim = leaf
			.verifier
			.iop_verifier()
			.verify(&inout, &mut channel)
			.unwrap();
		claim_wires.push(binius_recursion::DelegatedClaimWires::from(claim));
		let _ = channel.finish().unwrap();
	}
	{
		let mut discharge = recorder.discharge_channel(claim_wires.len());
		record_batched_discharge(
			&mut discharge,
			leaf.verifier.constraint_system(),
			InoutSegment::Public,
			&claim_wires,
		)
		.unwrap();
	}
	drop(claim_wires);
	recorder.build()
}

/// Replays the level-1 circuit over one leaf proof, returning the filled witness.
fn fill_level_1(recorded: &Recorded, leaf: &Proved) -> ValueVec {
	let leaf_cs = leaf.verifier.constraint_system();
	let mut filler = recorded.circuit.new_witness_filler();
	let mut remaining = recorded.inputs.clone();
	let mut claims: Vec<(Vec<B128>, B128)> = Vec::new();
	{
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), leaf.proof.clone());
		let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
			&mut transcript,
			&mut filler,
			remaining,
		);
		let mut channel = leaf
			.verifier
			.iop_compiler()
			.as_basefold()
			.expect("the recursion path opens with BaseFold")
			.create_channel(filler_channel);
		let inout = channel.observe_words(leaf.witness.inout());
		let claim = leaf
			.verifier
			.iop_verifier()
			.verify(&inout, &mut channel)
			.unwrap();
		claims.push((claim.inputs, claim.claimed));
		remaining = channel.finish().unwrap().into_remaining();
	}

	let key_collection = KeyCollection::build(leaf_cs, InoutSegment::Public);
	let layout = MonsterEvalLayout::for_constraint_system(leaf_cs, InoutSegment::Public);
	let parsed: Vec<DelegatedClaim<B128>> = claims
		.iter()
		.map(|(inputs, value)| {
			let mut elems = inputs.clone();
			elems.push(*value);
			DelegatedClaim::parse(&layout, &elems).unwrap()
		})
		.collect();
	let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
	prover_transcript
		.observe()
		.write_scalar_slice(&claim_elems_flat(&claims));
	prove_batched_discharge(
		leaf_cs,
		InoutSegment::Public,
		&key_collection,
		&parsed,
		&mut prover_transcript,
		ClaimsBound::after_absorbing(),
	);
	let batch_proof = prover_transcript.finalize();
	let mut transcript = VerifierTranscript::new(StdChallenger::default(), batch_proof);
	let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
		&mut transcript,
		&mut filler,
		remaining,
	);
	let channel =
		replay_batched_discharge(filler_channel, leaf_cs, InoutSegment::Public, &claims).unwrap();
	assert!(channel.into_remaining().is_empty());

	recorded
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the level-1 circuit is satisfied by an honest replay");
	filler.into_value_vec()
}

/// One child's claims at level 2, in every form the record, replay and prover sides need.
struct ChildClaims {
	/// The fresh monster claim about the level-1 system: `[point.. | value]`.
	fresh: Vec<B128>,
	/// The inherited collapsed claim about the leaf system: `[inputs.. | value]`.
	inherited: Vec<B128>,
}

#[test]
fn a_two_level_chain_batches_both_kinds_and_publishes_one_claim() {
	// --- level 0: two distinct leaves; level 1: the same collapsed circuit, two instances ---
	let leaf_a = prove_crc64_message([1, 2, 3, 4]);
	let leaf_b = prove_crc64_message([5, 6, 7, 8]);
	let leaf_cs = leaf_a.verifier.constraint_system().clone();
	let chain_child: [(&ConstraintSystem, InoutSegment); 1] = [(&leaf_cs, InoutSegment::Public)];

	let recorded_1 = record_level_1(&leaf_a);
	let verifier_1 = Verifier::<Blake3HashSuite>::setup(
		recorded_1.circuit.constraint_system().clone(),
		LOG_INV_RATE,
	)
	.unwrap();
	let level_1_statement = recorded_1.circuit.constraint_system().n_inout;
	assert_eq!(
		level_1_statement,
		leaf_a.witness.inout().len() + collapsed_claim_words(&chain_child),
		"level 1 carries the leaf statement and one collapsed claim"
	);

	let child_a = prove_witness(&verifier_1, fill_level_1(&recorded_1, &leaf_a));
	let child_b = prove_witness(&verifier_1, fill_level_1(&recorded_1, &leaf_b));

	let cs_1 = verifier_1.constraint_system().clone();
	let layout_1 = MonsterEvalLayout::for_constraint_system(&cs_1, InoutSegment::Public);
	let groups: [(&ConstraintSystem, InoutSegment); 2] = [
		(&cs_1, InoutSegment::Public),
		(&leaf_cs, InoutSegment::Public),
	];
	let collapsed_child_words = collapsed_claim_words(&chain_child);

	// The claims a child contributes, lowered identically on every side: fresh about group 0,
	// inherited about group 1. The bound run is each child's fresh then inherited elements.
	let lower = |child: &ChildClaims| -> [BasisClaim<B128>; 2] {
		let fresh = DelegatedClaim::parse(&layout_1, &child.fresh)
			.unwrap()
			.to_basis_claim(0, 2, &cs_1, InoutSegment::Public);
		let inherited = CollapsedClaim::parse(&chain_child, &child.inherited)
			.unwrap()
			.to_basis_claim(&chain_child, &[1], 2);
		[fresh, inherited]
	};
	// One run per claim, in the order `lower` produces them — the grouped discharge couples the
	// two lengths, so an omitted claim is a length mismatch rather than a silent free value.
	let bound_of = |children: &[ChildClaims]| -> Vec<Vec<B128>> {
		children
			.iter()
			.flat_map(|child| [child.fresh.clone(), child.inherited.clone()])
			.collect()
	};

	// --- level 2, recorded: two child verifications under Collect, one grouped discharge ---
	let recorder = AggregationRecorder::with_collected_public_values();
	let mut bound_wires = Vec::new();
	let mut lowered_wires = Vec::new();
	for child in [&child_a, &child_b] {
		let mut channel = verifier_1
			.iop_compiler()
			.as_basefold()
			.expect("the recursion path opens with BaseFold")
			.create_channel(recorder.channel());
		let statement = channel.observe_words(child.witness.inout());
		// The fresh claim: the wiring claim the child verification hands back.
		let fresh = binius_recursion::DelegatedClaimWires::from(
			verifier_1
				.iop_verifier()
				.verify(&statement, &mut channel)
				.unwrap(),
		);
		let mut inner = channel.finish().unwrap();
		let mut fresh_elems = fresh.inputs.clone();
		fresh_elems.push(fresh.value.clone());

		// The inherited collapsed claim, packed out of the observed statement's trailing words.
		let claim_words_wires = &statement[statement.len() - collapsed_child_words..];
		let inherited_elems = inner.pack_words(claim_words_wires);

		bound_wires.push(fresh_elems.clone());
		bound_wires.push(inherited_elems.clone());
		let fresh_lowered = DelegatedClaim::parse(&layout_1, &fresh_elems)
			.expect("a collected claim fits its own system's layout")
			.to_basis_claim(0, 2, &cs_1, InoutSegment::Public);
		let inherited_lowered = CollapsedClaim::parse(&chain_child, &inherited_elems)
			.expect("a child statement carries its collapsed claim")
			.to_basis_claim(&chain_child, &[1], 2);
		lowered_wires.push(fresh_lowered);
		lowered_wires.push(inherited_lowered);
	}
	{
		// Half the lowered claims are this level's own (fresh); the other half are inherited from
		// the children and belong to no run of this recorder.
		let own = lowered_wires.len() / 2;
		let mut discharge = recorder.discharge_channel(own);
		record_batched_basis_discharge(&mut discharge, &groups, &bound_wires, &lowered_wires)
			.expect("recording a grouped discharge cannot fail on wires");
	}
	drop(bound_wires);
	drop(lowered_wires);
	let recorded_2 = recorder.build();

	// --- level 2, replayed over real child proofs and a real grouped batch proof ---
	let key_collection_1 = KeyCollection::build(&cs_1, InoutSegment::Public);
	let key_collection_0 = KeyCollection::build(&leaf_cs, InoutSegment::Public);
	let replay_level_2 = |children: [&Proved; 2]| -> Result<WitnessFiller<'_>, BatchError> {
		let mut filler = recorded_2.circuit.new_witness_filler();
		let mut remaining = recorded_2.inputs.clone();
		let mut child_claims = Vec::new();
		for child in children {
			let mut transcript =
				VerifierTranscript::new(StdChallenger::default(), child.proof.clone());
			let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
				&mut transcript,
				&mut filler,
				remaining,
			);
			let mut channel = verifier_1
				.iop_compiler()
				.as_basefold()
				.expect("the recursion path opens with BaseFold")
				.create_channel(filler_channel);
			let statement = channel.observe_words(child.witness.inout());
			let fresh = verifier_1
				.iop_verifier()
				.verify(&statement, &mut channel)
				.unwrap();
			let inner = channel.finish().unwrap();
			let mut fresh_elems = fresh.inputs.clone();
			fresh_elems.push(fresh.claimed);
			let statement_words = child.witness.inout();
			let inherited = statement_words[statement_words.len() - collapsed_child_words..]
				.chunks_exact(2)
				.map(|pair| B128::new(u128::from(pair[0].0) | (u128::from(pair[1].0) << 64)))
				.collect::<Vec<_>>();
			child_claims.push(ChildClaims {
				fresh: fresh_elems,
				inherited,
			});
			remaining = inner.into_remaining();
		}

		let bound = bound_of(&child_claims);
		let lowered = child_claims.iter().flat_map(&lower).collect::<Vec<_>>();
		let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
		let bound_flat = bound.iter().flatten().copied().collect::<Vec<_>>();
		prover_transcript.observe().write_scalar_slice(&bound_flat);
		prove_batched_basis_discharge(
			&[
				(&cs_1, InoutSegment::Public, &key_collection_1),
				(&leaf_cs, InoutSegment::Public, &key_collection_0),
			],
			&lowered,
			&mut prover_transcript,
			ClaimsBound::after_absorbing(),
		);
		let batch_proof = prover_transcript.finalize();

		let mut transcript = VerifierTranscript::new(StdChallenger::default(), batch_proof);
		let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
			&mut transcript,
			&mut filler,
			remaining,
		);
		let channel = replay_batched_basis_discharge(filler_channel, &groups, &bound, &lowered)?;
		let remaining = channel.into_remaining();
		assert!(remaining.is_empty(), "{} wires unfilled", remaining.len());
		Ok(filler)
	};

	let mut filler = replay_level_2([&child_a, &child_b]).expect("an honest chain replays");
	recorded_2
		.circuit
		.populate_wire_witness(&mut filler)
		.expect("the two-level chain is satisfied by honest replays");
	let witness_2 = filler.into_value_vec();

	// --- ONE claim spanning the chain, and the statement measured against the baseline ---
	let public = witness_2.inout();
	let collapsed_chain_words = collapsed_claim_words(&groups);
	assert_eq!(
		public.len(),
		2 * level_1_statement + collapsed_chain_words,
		"level 2 carries the two child statements and ONE collapsed claim"
	);

	// The un-collapsed baseline at the same k and depth, from a really-built uncollapsed level-1
	// recording rather than remembered constants.
	let uncollapsed_1 = {
		let builder_channel = binius_recursion::Binius64BuilderChannel::<Blake3Merkle>::new();
		let mut channel = leaf_a
			.verifier
			.iop_compiler()
			.as_basefold()
			.expect("the recursion path opens with BaseFold")
			.create_channel(builder_channel);
		let inout = channel.observe_words(leaf_a.witness.inout());
		let claim = leaf_a
			.verifier
			.iop_verifier()
			.verify(&inout, &mut channel)
			.unwrap();
		let mut inner = channel.finish().unwrap();
		inner.publish_claim(&claim.inputs, &claim.claimed);
		drop(claim);
		inner.build()
	};
	let uncollapsed_1_statement = uncollapsed_1.circuit.constraint_system().n_inout;
	let uncollapsed_2_statement = 2
		* (uncollapsed_1_statement
			+ binius_verifier::delegated_claim::claim_words(
				uncollapsed_1.circuit.constraint_system(),
				InoutSegment::Public,
			));
	println!(
		"TWO-LEVEL k=2: collapsed statement {} words vs uncollapsed {} ({} per child vs {}); \
		 chain claim {} words",
		public.len(),
		uncollapsed_2_statement,
		level_1_statement,
		uncollapsed_2_statement / 2,
		collapsed_chain_words,
	);

	// --- the collapsed chain claim discharges above, and only honestly ---
	let collapsed_elems = public[public.len() - collapsed_chain_words..]
		.chunks_exact(2)
		.map(|pair| B128::new(u128::from(pair[0].0) | (u128::from(pair[1].0) << 64)))
		.collect::<Vec<_>>();
	discharge_collapsed(&pin(&groups), &collapsed_elems)
		.expect("the chain's collapsed claim must discharge");
	let mut tampered = collapsed_elems;
	let last = tampered.len() - 1;
	tampered[last] += B128::ONE;
	assert!(matches!(
		discharge_collapsed(&pin(&groups), &tampered),
		Err(BatchError::CollapsedMismatch)
	));

	// --- corrupting a FRESH claim: the circuit itself refuses ---
	let claim_value_wires: Vec<_> = recorded_2
		.inputs
		.iter()
		.filter(|input| input.kind == "public_value")
		.collect();
	let mut filler = replay_level_2([&child_a, &child_b]).unwrap();
	let wire = claim_value_wires[0].wire;
	filler[wire] = Word(filler[wire].0 ^ 1);
	recorded_2
		.circuit
		.populate_wire_witness(&mut filler)
		.expect_err("a corrupted fresh claim must leave the circuit unsatisfiable");

	// --- corrupting an INHERITED claim, both places it can be attacked ---
	//
	// A first version of this test tried a third path: flip the collapsed value wire in a level-1
	// witness and prove it, on the premise that the delegated value is free. The circuit refuted
	// the premise — the published value is pinned (`public_value` equality) to the in-circuit
	// batch fold's own terminal — which is worth keeping on the record: a lying level-1 prover
	// cannot just write a different value. The residual freedom is the transcript streams
	// themselves, every one of which is folded into a published claim that some level's batch or
	// the root's discharge checks.
	//
	// (1) At the protocol level: a batch handed a tampered inherited claim rejects it — the sums
	// the prover can prove are fixed by the bases, and the value gate fails.
	{
		let statement = child_a.witness.inout();
		let mut inherited = statement[statement.len() - collapsed_child_words..]
			.chunks_exact(2)
			.map(|pair| B128::new(u128::from(pair[0].0) | (u128::from(pair[1].0) << 64)))
			.collect::<Vec<_>>();
		let last = inherited.len() - 1;
		inherited[last] += B128::ONE;
		let tampered = CollapsedClaim::parse(&chain_child, &inherited)
			.unwrap()
			.to_basis_claim(&chain_child, &[1], 2);
		let honest_fresh = {
			// A well-formed fresh claim alongside, so the batch is the mixed shape under test.
			let mut transcript =
				VerifierTranscript::new(StdChallenger::default(), child_a.proof.clone());
			let mut sink = recorded_2.circuit.new_witness_filler();
			let filler_channel = WitnessFillerChannel::<_, StdChallenger, Blake3Merkle>::new(
				&mut transcript,
				&mut sink,
				recorded_2.inputs.clone(),
			);
			let mut channel = verifier_1
				.iop_compiler()
				.as_basefold()
				.expect("the recursion path opens with BaseFold")
				.create_channel(filler_channel);
			let inout = channel.observe_words(child_a.witness.inout());
			let fresh = verifier_1
				.iop_verifier()
				.verify(&inout, &mut channel)
				.unwrap();
			let _ = channel.finish().unwrap();
			let mut elems = fresh.inputs.clone();
			elems.push(fresh.claimed);
			DelegatedClaim::parse(&layout_1, &elems)
				.unwrap()
				.to_basis_claim(0, 2, &cs_1, InoutSegment::Public)
		};
		let claims = [honest_fresh, tampered];
		// Absorbed symmetrically on both sides; adaptivity is not the property under test here,
		// the value gate is.
		// Deliberately empty runs: adaptivity is not the property under test here, the value gate
		// is. One entry per claim so the length coupling is satisfied.
		let bound: Vec<Vec<B128>> = vec![Vec::new(); 2];
		let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
		let bound_flat = bound.iter().flatten().copied().collect::<Vec<_>>();
		prover_transcript.observe().write_scalar_slice(&bound_flat);
		prove_batched_basis_discharge(
			&[
				(&cs_1, InoutSegment::Public, &key_collection_1),
				(&leaf_cs, InoutSegment::Public, &key_collection_0),
			],
			&claims,
			&mut prover_transcript,
			ClaimsBound::after_absorbing(),
		);
		let proof = prover_transcript.finalize();
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof);
		transcript.observe().write_scalar_slice(&bound_flat);
		assert!(
			matches!(
				binius_verifier::delegated_batch::verify_batched_basis_discharge(
					&groups,
					&claims,
					&mut transcript,
					ClaimsBound::after_absorbing(),
				),
				Err(BatchError::ClaimSumMismatch)
			),
			"a tampered inherited claim must fail the batch's value gate"
		);
	}

	// (2) At the wire level: the inherited claim rides in the child's proven statement, so
	// tampering it there breaks the child's own binding and the circuit refuses.
	{
		let mut filler = replay_level_2([&child_a, &child_b]).unwrap();
		let statement_wires: Vec<_> = recorded_2
			.inputs
			.iter()
			.filter(|input| input.kind == "observe_words")
			.collect();
		// Child A's statement leads; its inherited claim's value is its last element, low half
		// first.
		let wire = statement_wires[level_1_statement - 2].wire;
		filler[wire] = Word(filler[wire].0 ^ 1);
		recorded_2
			.circuit
			.populate_wire_witness(&mut filler)
			.expect_err("a tampered inherited claim must leave the circuit unsatisfiable");
	}
}

/// The deployment-facing dischargers take pinned systems; these were built in this process.
fn pin<'a>(
	groups: &[(&'a ConstraintSystem, InoutSegment)],
) -> Vec<(PinnedConstraintSystem<'a>, InoutSegment)> {
	groups
		.iter()
		.map(|&(cs, inout)| (PinnedConstraintSystem::in_process(cs), inout))
		.collect()
}
