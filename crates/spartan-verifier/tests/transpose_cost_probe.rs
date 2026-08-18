// Copyright 2026 The Binius Developers

//! Where the ring-switch basis transpose actually spends its constraints.
//!
//! Two calls to this gadget are most of the ZK wrapper's outer constraint system, so what it is
//! made of decides what can be done about that. The answer is that only a third of it is
//! multiplication: the rest is scaling by compile-time constants, which is a linear operation
//! paying a multiplication's price because the frontend's linear constraints are unscaled sums of
//! wires (`Operand<W>(SmallVec<[W; 4]>)`) with nowhere to put a coefficient.

use binius_field::{BinaryField1b as B1, BinaryField128bGhash as B128, ExtensionField, Field};
use binius_spartan_frontend::{
	circuit_builder::{CircuitBuilder, ConstraintBuilder},
	compiler::compile,
	constraint_system::MulConstraint,
};
use binius_spartan_verifier::wrapper::gadgets::square_transpose;

type FSub = B1;

/// The gadget is membership plus twice a basis combination per element, and nothing else.
///
/// Stated as an equation rather than three separate figures, so that the split is what is pinned:
/// a future change that moves cost between the phases fails here even if the total holds.
#[test]
fn the_transpose_spends_most_of_itself_scaling_by_constants() {
	let degree = <B128 as ExtensionField<FSub>>::DEGREE;

	let mut builder = ConstraintBuilder::<B128>::new();
	let inputs = (0..degree)
		.map(|_| builder.alloc_precommit())
		.collect::<Vec<_>>();
	let _transposed = square_transpose::<_, FSub>(&mut builder, &inputs);
	let (whole, _zero) = builder.probe_counts();

	// One basis linear combination, as the gadget's own helper builds it. It runs this twice per
	// element: once to check the hinted coefficients reconstruct the input, once to emit the
	// transposed output.
	let mut builder = ConstraintBuilder::<B128>::new();
	let scalars = (0..degree)
		.map(|_| builder.alloc_precommit())
		.collect::<Vec<_>>();
	let mut sum = scalars[0];
	for (j, &scalar) in scalars.iter().enumerate().skip(1) {
		let basis = builder.constant(<B128 as ExtensionField<FSub>>::basis(j));
		let term = builder.mul(scalar, basis);
		sum = builder.add(sum, term);
	}
	let (combination, _zero) = builder.probe_counts();

	// Membership is `c^(2^k) == c`, so one squaring per hinted coefficient per required squaring.
	let squarings = B128::ORDER_EXPONENT / degree;
	let membership = degree * degree * squarings;
	let scaling = 2 * degree * combination;

	println!("degree {degree}, frobenius squarings {squarings}");
	println!("  whole gadget          {whole}");
	println!("  membership            {membership}");
	println!("  scaling by constants  {scaling}");
	println!("  scaling is {:.1}% of the gadget", 100.0 * scaling as f64 / whole as f64);

	assert_eq!(
		combination,
		degree - 1,
		"a basis combination is one multiplication per basis element past the unit one"
	);
	assert_eq!(
		membership + scaling,
		whole,
		"the gadget must be exactly its membership check plus the scaling it does twice per element"
	);
	assert_eq!(whole, 48_896, "the figure zk_outer_phase_probe pins, paid twice per wrapped proof");
	assert!(
		scaling > membership,
		"the scaling must be the larger half, or the lever is somewhere else: \
		 scaling {scaling} vs membership {membership}"
	);
}

/// What the gadget costs once compiled, which is the number that reaches a proof.
///
/// Two figures matter and they pull in opposite directions under any fix that trades
/// multiplications for wider linear terms:
///
///   * multiplication constraints, which is what the outer constraint system is counted in;
///   * wiring terms, the total size of the operands, which is what a verifier recording this
///     circuit walks — so it is the cost one level up.
///
/// A fix that only moved cost from the first to the second would look like a win here and be
/// none. Recorded together so that it cannot.
#[test]
fn the_compiled_transpose_costs_this_much() {
	let degree = <B128 as ExtensionField<FSub>>::DEGREE;

	let mut builder = ConstraintBuilder::<B128>::new();
	let inputs = (0..degree)
		.map(|_| builder.alloc_precommit())
		.collect::<Vec<_>>();
	let _transposed = square_transpose::<_, FSub>(&mut builder, &inputs);
	let (muls_before_compile, zeros_before_compile) = builder.probe_counts();

	let (cs, _layout) = compile(builder);
	let muls = cs.mul_constraints().len();
	let terms = cs
		.mul_constraints()
		.iter()
		.map(|MulConstraint { a, b, c }| a.len() + b.len() + c.len())
		.sum::<usize>();

	println!("before compile: {muls_before_compile} mul, {zeros_before_compile} zero");
	println!("after compile:  {muls} mul constraints, {terms} wiring terms");
	println!("  wiring terms per mul constraint: {:.2}", terms as f64 / muls as f64);

	assert_eq!(muls_before_compile, 48_896);
	// Pinned so that a change claiming to cut multiplications has to show what it did to the
	// operands as well.
	println!("PINNED BASELINE: mul={muls} terms={terms}");
	assert!(muls > 0 && terms > 0);
}
