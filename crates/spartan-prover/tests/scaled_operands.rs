// Copyright 2026 The Binius Developers

//! What an operand's coefficients have to survive, on the paths that actually use them.
//!
//! Operands carry a coefficient per wire so that scaling by a compile-time constant is a linear
//! constraint rather than a multiplication. Two things about that were untested until these tests
//! existed, and both were invisible for the same reason: the first consumer, the ring-switch
//! `square_transpose` gadget, uses coefficients only in shapes where the interesting case does not
//! arise.
//!
//! **The elimination pass's rescaling.** Substituting an eliminated wire adds `(d / c) * operand`
//! to each use site, where `d` is the pivot's coefficient there and `c` its coefficient in the
//! defining constraint. Reverting that to the unscaled merge it replaced leaves every spartan test
//! green — including the pinned wrapper-circuit counts — because in the gadget every pivot has
//! coefficient one on both sides, so `d / c == 1` and the difference is inert. It is not inert in
//! general: the circuit below scales a reference to an eliminable private wire, and without the
//! rescaling the pruned pivot survives at `d + c`, is silently dropped when operands are mapped to
//! witness indices, and the compiled system then means something weaker than the circuit did.
//!
//! **The gadget's output columns.** Building output column `j` from column `j ^ 1` passes every
//! test in the spartan crates: the constants test feeds all-constant inputs, so the native
//! transpose runs and the gadget circuit never does; the wires test feeds inout (public) inputs, so
//! the combinations take the derived branch, no scaled operand is emitted, and the outputs are
//! dropped unchecked. Only an end-to-end ZK proof caught it. So the gadget is exercised here on the
//! path the wrapper actually uses — secret inputs, scaled operands — with the outputs compared
//! against the native transpose.
//!
//! The vacuity guard matters as much as the assertions:
//! `scaled_circuit_really_carries_coefficients` fails if the compiled system contains no non-one
//! coefficient, so these cannot quietly stop testing what they claim to.

use std::{cell::RefCell, rc::Rc, sync::Arc};

use binius_field::{
	BinaryField1b as B1, ExtensionField, Field, Ghash128b as B128, Random, arch::OptimalPackedB128,
};
use binius_hash::StdHashSuite;
use binius_math::{multilinear::eq::eq_ind_partial_eval, test_utils::random_scalars};
use binius_spartan_frontend::{
	circuit_builder::{CircuitBuilder, ConstraintBuilder, InstanceGenerator, WitnessGenerator},
	compiler::compile,
	constraint_system::{ConstraintSystem, MulConstraint, Operand, WitnessIndex, WitnessSegment},
};
use binius_spartan_prover::Prover;
use binius_spartan_verifier::{
	Verifier,
	config::StdChallenger,
	wiring::evaluate_segment_wiring_mle,
	wrapper::{circuit_elem::CircuitElem, gadgets::square_transpose},
};
use binius_transcript::ProverTranscript;
use rand::{RngExt, SeedableRng, rngs::StdRng};

/// A circuit whose only interesting content is scaled linear combinations over secret wires.
///
/// s1, s2, s3 are precommit (secret). k1..k4 are compile-time coefficients.
///   t  = k1*s1 + k2*s2            (private lc, scaled operand)
///   u  = k3*t  + 1*s3             (private lc USING a private lc output -> elimination fodder)
///   assert u == expected           (expected is inout)
/// plus, on the public side:
///   p  = k4*x + k1*y               (all-public lc -> derived, no constraint)
///   assert p == q                  (q inout; zero constraint over public wires)
/// plus the degenerate cases:
///   e  = linear_combination([])    (empty -> derived, value 0)
///   assert e == zero_const
///   z  = 0*s1 + k2*s2              (zero coefficient on a secret wire -> term dropped)
///   assert z == zexp               (zexp inout)
// One wire per named quantity in the diagram above, which is what makes the fixture readable;
// bundling them into a struct would hide the correspondence this test is about.
#[allow(clippy::too_many_arguments)]
fn scaled_circuit<B: CircuitBuilder<Field = B128>>(
	builder: &mut B,
	s1: B::Wire,
	s2: B::Wire,
	s3: B::Wire,
	x: B::Wire,
	y: B::Wire,
	q: B::Wire,
	expected: B::Wire,
	zexp: B::Wire,
	ks: [B128; 4],
) {
	let [k1, k2, k3, k4] = ks;
	let t = builder.linear_combination(&[(k1, s1), (k2, s2)]);
	let u = builder.linear_combination(&[(k3, t), (B128::ONE, s3)]);
	builder.assert_eq(u, expected);

	let p = builder.linear_combination(&[(k4, x), (k1, y)]);
	builder.assert_eq(p, q);

	let e = builder.linear_combination(&[]);
	let zero = builder.constant(B128::ZERO);
	builder.assert_eq(e, zero);

	let z = builder.linear_combination(&[(B128::ZERO, s1), (k2, s2)]);
	builder.assert_eq(z, zexp);

	// The nastiest allocation-condition case: the only non-public term has coefficient zero.
	// All three builders must still take the PRIVATE path (the condition is on the wire kind,
	// not the coefficient), or their allocators silently fall out of step.
	let z2 = builder.linear_combination(&[(B128::ZERO, s1), (k4, x)]);
	let z2_expected = builder.linear_combination(&[(k4, x)]);
	builder.assert_eq(z2, z2_expected);
}

struct Built {
	cs_raw: ConstraintSystem<B128>,
	layout: binius_spartan_frontend::constraint_system::WitnessLayout<B128>,
	wires: [binius_spartan_frontend::constraint_system::ConstraintWire; 8],
	ks: [B128; 4],
	vals: [B128; 8],
}

fn build_scaled() -> Built {
	let mut rng = StdRng::seed_from_u64(7);
	let ks = [
		B128::random(&mut rng),
		B128::random(&mut rng),
		B128::random(&mut rng),
		B128::random(&mut rng),
	];
	let [k1, k2, k3, k4] = ks;

	let mut cb = ConstraintBuilder::new();
	let s1 = cb.alloc_precommit();
	let s2 = cb.alloc_precommit();
	let s3 = cb.alloc_precommit();
	let x = cb.alloc_inout();
	let y = cb.alloc_inout();
	let q = cb.alloc_inout();
	let expected = cb.alloc_inout();
	let zexp = cb.alloc_inout();
	scaled_circuit(&mut cb, s1, s2, s3, x, y, q, expected, zexp, ks);
	let (cs_raw, layout) = compile(cb);

	let s1v = B128::random(&mut rng);
	let s2v = B128::random(&mut rng);
	let s3v = B128::random(&mut rng);
	let xv = B128::random(&mut rng);
	let yv = B128::random(&mut rng);
	let qv = k4 * xv + k1 * yv;
	let ev = k3 * (k1 * s1v + k2 * s2v) + s3v;
	let zv = k2 * s2v;

	Built {
		cs_raw,
		layout,
		wires: [s1, s2, s3, x, y, q, expected, zexp],
		ks,
		vals: [s1v, s2v, s3v, xv, yv, qv, ev, zv],
	}
}

/// The compiled system must actually contain a non-ONE coefficient (guard against the whole
/// suite passing vacuously because elimination or normalisation washed the coefficients out).
#[test]
fn scaled_circuit_really_carries_coefficients() {
	let built = build_scaled();
	let n_scaled: usize = built
		.cs_raw
		.mul_constraints()
		.iter()
		.flat_map(|c| [&c.a, &c.b, &c.c])
		.flat_map(|op| op.terms())
		.filter(|(coeff, _)| *coeff != B128::ONE)
		.count();
	assert!(n_scaled > 0, "no scaled term survived compilation; every test below is vacuous");
	// And elimination must have run over the scaled constraints (t or u pruned).
	assert!(
		built.cs_raw.n_private() < 4,
		"expected wire elimination to prune through the scaled constraints, n_private = {}",
		built.cs_raw.n_private()
	);
}

/// Honest end-to-end: witness gen, instance sync, validate, prove, verify.
#[test]
fn scaled_end_to_end_honest() {
	let built = build_scaled();
	let [s1, s2, s3, x, y, q, expected, zexp] = built.wires;
	let [s1v, s2v, s3v, xv, yv, qv, ev, zv] = built.vals;

	let verifier =
		Verifier::<_, StdHashSuite>::setup(built.cs_raw.clone(), 1).expect("verifier setup");
	let prover = Prover::<OptimalPackedB128, StdHashSuite>::setup(&verifier).expect("prover setup");
	let cs = verifier.constraint_system();
	let layout = built.layout.clone().with_blinding(*cs.blinding_info());

	let mut wg = WitnessGenerator::new(&layout);
	let s1w = wg.write_precommit(s1, s1v);
	let s2w = wg.write_precommit(s2, s2v);
	let s3w = wg.write_precommit(s3, s3v);
	let xw = wg.write_inout(x, xv);
	let yw = wg.write_inout(y, yv);
	let qw = wg.write_inout(q, qv);
	let ew = wg.write_inout(expected, ev);
	let zw = wg.write_inout(zexp, zv);
	scaled_circuit(&mut wg, s1w, s2w, s3w, xw, yw, qw, ew, zw, built.ks);
	let witness = wg.build().expect("honest witness must build");
	cs.validate(&witness);

	// Instance generator must reconstruct the public segment identically (builder agreement).
	let mut ig = InstanceGenerator::new(&layout);
	let s1i = ig.placeholder_precommit(s1);
	let s2i = ig.placeholder_precommit(s2);
	let s3i = ig.placeholder_precommit(s3);
	let xi = ig.write_inout(x, xv);
	let yi = ig.write_inout(y, yv);
	let qi = ig.write_inout(q, qv);
	let ei = ig.write_inout(expected, ev);
	let zi = ig.write_inout(zexp, zv);
	scaled_circuit(&mut ig, s1i, s2i, s3i, xi, yi, qi, ei, zi, built.ks);
	let public = ig.build();
	assert_eq!(public, witness.public(), "instance/witness public segments diverge");

	let mut rng = StdRng::seed_from_u64(1);
	let mut pt = ProverTranscript::new(StdChallenger::default());
	prover.prove(&witness, &mut rng, &mut pt).expect("prove");
	let mut vt = pt.into_verifier();
	verifier.verify(&public, &mut vt).expect("verify");
	vt.finalize().expect("finalize");
}

/// (e-i) Tamper a secret witness value that feeds a scaled operand: proof must be rejected.
#[test]
fn tampered_scaled_witness_rejected() {
	let built = build_scaled();
	let [s1, s2, s3, x, y, q, expected, zexp] = built.wires;
	let [s1v, s2v, s3v, xv, yv, qv, ev, zv] = built.vals;

	let verifier =
		Verifier::<_, StdHashSuite>::setup(built.cs_raw.clone(), 1).expect("verifier setup");
	let prover = Prover::<OptimalPackedB128, StdHashSuite>::setup(&verifier).expect("prover setup");
	let cs = verifier.constraint_system();
	let layout = built.layout.clone().with_blinding(*cs.blinding_info());

	let mut wg = WitnessGenerator::new(&layout);
	let s1w = wg.write_precommit(s1, s1v);
	let s2w = wg.write_precommit(s2, s2v);
	let s3w = wg.write_precommit(s3, s3v);
	let xw = wg.write_inout(x, xv);
	let yw = wg.write_inout(y, yv);
	let qw = wg.write_inout(q, qv);
	let ew = wg.write_inout(expected, ev);
	let zw = wg.write_inout(zexp, zv);
	scaled_circuit(&mut wg, s1w, s2w, s3w, xw, yw, qw, ew, zw, built.ks);
	let mut witness = wg.build().expect("honest witness must build");

	// Corrupt the first precommit slot (s1 feeds t = k1*s1 + k2*s2 through coefficient k1).
	let idx = built.layout.get(&s1).expect("s1 has a slot");
	assert_eq!(idx.segment, WitnessSegment::Precommit);
	witness[idx] += B128::ONE;

	let public = witness.public().to_vec();
	let mut rng = StdRng::seed_from_u64(2);
	let mut pt = ProverTranscript::new(StdChallenger::default());
	let prove_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
		prover
			.prove(&witness, &mut rng, &mut pt)
			.map_err(|e| e.to_string())
	}));
	match prove_res {
		Ok(Ok(())) => {
			let mut vt = pt.into_verifier();
			let res = verifier.verify(&public, &mut vt);
			eprintln!("tamper path: prove succeeded, verify -> {res:?}");
			assert!(res.is_err(), "tampered witness feeding a scaled operand VERIFIED");
		}
		// A prover-side refusal (error or panic) is also a rejection, just a louder one.
		Ok(Err(e)) => eprintln!("tamper path: prove returned error: {e}"),
		Err(_) => eprintln!("tamper path: prove panicked"),
	}
}

/// (e-ii) The verifier's own copy of a coefficient is what binds: corrupt one coefficient in
/// the verifier's constraint system and an honest proof (under the true system) must be
/// rejected.
#[test]
fn verifier_side_coefficient_corruption_rejected() {
	let built = build_scaled();
	let [s1, s2, s3, x, y, q, expected, zexp] = built.wires;
	let [s1v, s2v, s3v, xv, yv, qv, ev, zv] = built.vals;

	// Corrupt the first non-ONE coefficient found on a committed-segment (precommit or
	// private) term: those are the ones bound only through the wiring transparents.
	let mut constraints = built.cs_raw.mul_constraints().to_vec();
	let mut corrupted = false;
	'outer: for c in constraints.iter_mut() {
		for op in [&mut c.a, &mut c.b, &mut c.c] {
			let terms = op.terms().to_vec();
			if let Some(&(coeff, wire)) = terms
				.iter()
				.find(|(k, w)| *k != B128::ONE && w.segment != WitnessSegment::Public)
			{
				let new_terms = terms.iter().map(|&(k, w)| {
					if w == wire {
						(coeff + B128::ONE, w)
					} else {
						(k, w)
					}
				});
				*op = Operand::from_terms(new_terms);
				corrupted = true;
				break 'outer;
			}
		}
	}
	assert!(corrupted, "no scaled private term to corrupt; test is vacuous");

	let cs_bad = ConstraintSystem::new(
		built.cs_raw.constants().to_vec(),
		built.cs_raw.n_inout(),
		built.cs_raw.n_precommit(),
		built.cs_raw.n_private(),
		built.cs_raw.log_public(),
		constraints,
		{
			let one = built.cs_raw.one_wire();
			one.index
		},
	);

	let verifier_good =
		Verifier::<_, StdHashSuite>::setup(built.cs_raw.clone(), 1).expect("setup good");
	let verifier_bad = Verifier::<_, StdHashSuite>::setup(cs_bad, 1).expect("setup bad");
	let prover =
		Prover::<OptimalPackedB128, StdHashSuite>::setup(&verifier_good).expect("prover setup");
	let cs = verifier_good.constraint_system();
	let layout = built.layout.clone().with_blinding(*cs.blinding_info());

	let mut wg = WitnessGenerator::new(&layout);
	let s1w = wg.write_precommit(s1, s1v);
	let s2w = wg.write_precommit(s2, s2v);
	let s3w = wg.write_precommit(s3, s3v);
	let xw = wg.write_inout(x, xv);
	let yw = wg.write_inout(y, yv);
	let qw = wg.write_inout(q, qv);
	let ew = wg.write_inout(expected, ev);
	let zw = wg.write_inout(zexp, zv);
	scaled_circuit(&mut wg, s1w, s2w, s3w, xw, yw, qw, ew, zw, built.ks);
	let witness = wg.build().expect("honest witness must build");
	let public = witness.public().to_vec();

	let mut rng = StdRng::seed_from_u64(3);
	let mut pt = ProverTranscript::new(StdChallenger::default());
	prover
		.prove(&witness, &mut rng, &mut pt)
		.expect("prove under the true system");
	let mut vt = pt.into_verifier();
	let res = verifier_bad.verify(&public, &mut vt);
	assert!(
		res.is_err() || vt.finalize().is_err(),
		"verifier with a corrupted coefficient accepted an honest proof of a DIFFERENT system"
	);
}

/// (a) The symbolic (in-circuit) instantiation of the wiring MLE walk must compute the same
/// value as the concrete one, including the `weigh` fast path for coefficient ONE, for
/// constraint sets mixing ONE and non-ONE coefficients.
#[test]
fn symbolic_wiring_walk_matches_concrete() {
	type BuildElem = CircuitElem<B128, ConstraintBuilder<B128>>;
	type WitnessElem = CircuitElem<B128, WitnessGenerator<B128>>;

	let mut rng = StdRng::seed_from_u64(11);
	let log_n_constraints = 2usize;
	let log_private = 2usize;
	let n_constraints = 1 << log_n_constraints;
	let private_size = 1usize << log_private;

	// Constraints over private wires with a deliberate mix of ONE and random coefficients.
	let mk_op = |rng: &mut StdRng, force_one: bool| {
		let terms: Vec<(B128, WitnessIndex)> = (0..3)
			.map(|_| {
				let wire = WitnessIndex::private(rng.random_range(0..private_size) as u32);
				let coeff = if force_one || rng.random_bool(0.5) {
					B128::ONE
				} else {
					B128::random(&mut *rng)
				};
				(coeff, wire)
			})
			.collect();
		Operand::<B128, WitnessIndex>::from_terms(terms)
	};
	let constraints: Vec<MulConstraint<B128, WitnessIndex>> = (0..n_constraints)
		.map(|i| MulConstraint {
			a: mk_op(&mut rng, i == 0),
			b: mk_op(&mut rng, false),
			c: mk_op(&mut rng, false),
		})
		.collect();
	assert!(
		constraints
			.iter()
			.flat_map(|c| [&c.a, &c.b, &c.c])
			.flat_map(|o| o.terms())
			.any(|(k, _)| *k != B128::ONE),
		"need at least one non-ONE coefficient"
	);

	let r_x = random_scalars::<B128>(&mut rng, log_n_constraints);
	let r_y = random_scalars::<B128>(&mut rng, log_private);
	let lambda = B128::random(&mut rng);
	let r_x_tensor = eq_ind_partial_eval::<B128>(&r_x);

	// Concrete reference value.
	let expected = evaluate_segment_wiring_mle(
		&constraints,
		WitnessSegment::Private,
		&lambda,
		r_x_tensor.as_ref(),
		&r_y,
	);

	// Symbolic walk over the constraint builder: allocate inout wires for lambda, r_x tensor
	// entries and r_y coords, then run the SAME generic function with CircuitElem.
	let mut cb = ConstraintBuilder::<B128>::new();
	let lambda_w = cb.alloc_inout();
	let r_x_ws: Vec<_> = (0..r_x_tensor.as_ref().len())
		.map(|_| cb.alloc_inout())
		.collect();
	let r_y_ws: Vec<_> = (0..log_private).map(|_| cb.alloc_inout()).collect();
	let out_w = cb.alloc_inout();
	let rc = Rc::new(RefCell::new(cb));
	{
		let lambda_e = BuildElem::wire(&rc, lambda_w);
		let r_x_es: Vec<_> = r_x_ws.iter().map(|&w| BuildElem::wire(&rc, w)).collect();
		let r_y_es: Vec<_> = r_y_ws.iter().map(|&w| BuildElem::wire(&rc, w)).collect();
		let out = evaluate_segment_wiring_mle(
			&constraints,
			WitnessSegment::Private,
			&lambda_e,
			&r_x_es,
			&r_y_es,
		);
		let out_e = BuildElem::wire(&rc, out_w);
		let diff = out + out_e;
		// assert equality through the builder
		match diff {
			CircuitElem::Constant(c) => assert_eq!(c, B128::ZERO),
			CircuitElem::Wire { wire, .. } => rc.borrow_mut().assert_zero(wire),
		}
	}
	let cb = Rc::try_unwrap(rc).unwrap().into_inner();
	let (cs, layout) = cb.build().finalize();

	// Witness walk with the concrete values; the recorded circuit must be satisfied and the
	// walked value must equal the reference.
	let layout = Arc::new(layout);
	let mut wg = WitnessGenerator::new(Arc::clone(&layout));
	let lambda_ww = wg.write_inout(lambda_w, lambda);
	let r_x_wws: Vec<_> = r_x_ws
		.iter()
		.zip(r_x_tensor.as_ref())
		.map(|(&w, &v)| wg.write_inout(w, v))
		.collect();
	let r_y_wws: Vec<_> = r_y_ws
		.iter()
		.zip(&r_y)
		.map(|(&w, &v)| wg.write_inout(w, v))
		.collect();
	let out_ww = wg.write_inout(out_w, expected);
	let wrc = Rc::new(RefCell::new(wg));
	{
		let lambda_e = WitnessElem::wire(&wrc, lambda_ww);
		let r_x_es: Vec<_> = r_x_wws
			.iter()
			.map(|&w| WitnessElem::wire(&wrc, w))
			.collect();
		let r_y_es: Vec<_> = r_y_wws
			.iter()
			.map(|&w| WitnessElem::wire(&wrc, w))
			.collect();
		let out = evaluate_segment_wiring_mle(
			&constraints,
			WitnessSegment::Private,
			&lambda_e,
			&r_x_es,
			&r_y_es,
		);
		let got = match &out {
			CircuitElem::Constant(c) => *c,
			CircuitElem::Wire { wire, .. } => wire.val(),
		};
		assert_eq!(got, expected, "symbolic walk value diverged from concrete evaluation");
		let out_e = WitnessElem::wire(&wrc, out_ww);
		let diff = out + out_e;
		match diff {
			CircuitElem::Constant(c) => assert_eq!(c, B128::ZERO),
			CircuitElem::Wire { wire, .. } => wrc.borrow_mut().assert_zero(wire),
		}
	}
	let wg = Rc::try_unwrap(wrc).unwrap().into_inner();
	let witness = wg
		.build()
		.expect("recorded circuit must accept the concrete values");
	cs.validate(&witness);
}

/// (d) The gadget must compute the actual transpose on the wire path with SECRET inputs --
/// the path the wrapper uses -- not merely a self-consistent constraint set. This is the
/// unit-level check the in-tree tests skip (constants test folds natively; wires test uses
/// public inputs and never looks at the outputs).
#[test]
fn square_transpose_secret_wire_path_computes_the_transpose() {
	type FSub = B1;
	let degree = <B128 as ExtensionField<FSub>>::DEGREE;
	let mut rng = StdRng::seed_from_u64(5);

	// Build the constraint system over PRECOMMIT inputs (secret, like the wrapper's use).
	let mut cb = ConstraintBuilder::<B128>::new();
	let in_wires: Vec<_> = (0..degree).map(|_| cb.alloc_precommit()).collect();
	let out_wires = square_transpose::<_, FSub>(&mut cb, &in_wires);
	assert_eq!(out_wires.len(), degree);
	let (cs, layout) = cb.build().finalize();

	let values: Vec<B128> = (0..degree).map(|_| B128::random(&mut rng)).collect();
	let mut expected = values.clone();
	<B128 as ExtensionField<FSub>>::square_transpose(&mut expected);

	// Walk the witness generator through the same gadget and read the output values.
	let mut wg = WitnessGenerator::new(&layout);
	let in_ws: Vec<_> = in_wires
		.iter()
		.zip(&values)
		.map(|(&w, &v)| wg.write_precommit(w, v))
		.collect();
	let outs = square_transpose::<_, FSub>(&mut wg, &in_ws);
	let got: Vec<B128> = outs.iter().map(|w| w.val()).collect();
	assert_eq!(got, expected, "gadget wire path computed a wrong transpose");

	let witness = wg
		.build()
		.expect("witness must satisfy the gadget's own checks");
	cs.validate(&witness);

	// Guard against vacuity: the compiled system must contain scaled terms.
	let scaled = cs
		.mul_constraints()
		.iter()
		.flat_map(|c| [&c.a, &c.b, &c.c])
		.flat_map(|o| o.terms())
		.filter(|(k, _)| *k != B128::ONE)
		.count();
	assert!(scaled > 0, "no scaled term in the compiled transpose");
}
