// Copyright 2026 The Binius Developers

//! Where the ring-switch basis transpose spends its constraints.
//!
//! Two calls to this gadget are most of the ZK wrapper's outer constraint system, so what it is
//! made of decides what can be done about that. Measured, it was 48,896 multiplications of which
//! only 16,384 were genuinely non-linear: the other 32,512 were scalings by compile-time constants,
//! a linear operation paying a multiplication's price because the frontend's linear constraints
//! were unscaled sums of wires with nowhere to put a coefficient.
//!
//! Operands carry coefficients now, so those scalings are linear constraints and the gadget is its
//! membership check plus `2 * degree` of them. The figures below are what that is worth.

use binius_field::{BinaryField1b as B1, BinaryField128bGhash as B128, ExtensionField, Field};
use binius_spartan_frontend::{
	circuit_builder::{CircuitBuilder, ConstraintBuilder},
	compiler::compile,
	constraint_system::MulConstraint,
};
use binius_spartan_verifier::wrapper::gadgets::square_transpose;

type FSub = B1;

/// What the gadget cost before operands carried coefficients, as raw multiplications.
const BEFORE: usize = 48_896;
/// And once compiled: multiplication constraints, then total operand size.
const BEFORE_COMPILED: (usize, usize) = (48_896, 179_072);

fn transpose_builder() -> ConstraintBuilder<B128> {
	let degree = <B128 as ExtensionField<FSub>>::DEGREE;
	let mut builder = ConstraintBuilder::<B128>::new();
	let inputs = (0..degree)
		.map(|_| builder.alloc_precommit())
		.collect::<Vec<_>>();
	let _transposed = square_transpose::<_, FSub>(&mut builder, &inputs);
	builder
}

/// Every multiplication the gadget makes is a membership check; the basis combinations make none.
///
/// Stated as an equation rather than as bare figures, so the split is what is pinned: a change that
/// moved cost back into the combinations fails here even if it left the total alone.
#[test]
fn the_transpose_multiplies_only_for_its_membership_check() {
	let degree = <B128 as ExtensionField<FSub>>::DEGREE;
	let (whole, _zero) = transpose_builder().probe_counts();

	// One basis linear combination, as the gadget's helper builds it. It runs this twice per
	// element: once to check the hinted coefficients reconstruct the input, once per output column.
	let mut builder = ConstraintBuilder::<B128>::new();
	let scalars = (0..degree)
		.map(|_| builder.alloc_precommit())
		.collect::<Vec<_>>();
	let terms = scalars
		.iter()
		.enumerate()
		.map(|(j, &scalar)| (<B128 as ExtensionField<FSub>>::basis(j), scalar))
		.collect::<Vec<_>>();
	let _combined = builder.linear_combination(&terms);
	let (combination_muls, combination_zeros) = builder.probe_counts();

	// Membership is `c^(2^k) == c`: one squaring per hinted coefficient per required squaring.
	let squarings = B128::ORDER_EXPONENT / degree;
	let membership = degree * degree * squarings;

	println!("degree {degree}, frobenius squarings {squarings}");
	println!("  whole gadget    {whole} multiplications, against {BEFORE} before");
	println!("  membership      {membership}");
	println!("  one combination {combination_muls} multiplications, {combination_zeros} linear");

	assert_eq!(
		combination_muls, 0,
		"a basis combination is linear: scaling by a constant belongs in the operand, not in a \
		 multiplication constraint"
	);
	assert_eq!(
		combination_zeros, 1,
		"and it is one constraint, not one per basis element"
	);
	assert_eq!(
		whole, membership,
		"with the combinations linear, every multiplication left must be a membership squaring"
	);
	assert_eq!(whole, 16_384);
}

/// What the gadget costs once compiled, which is the number that reaches a proof.
///
/// Two figures matter and they pull in opposite directions under any fix that trades
/// multiplications for wider linear terms:
///
///   * multiplication constraints, which is what the outer constraint system is counted in;
///   * wiring terms, the total size of the operands, which is what a verifier recording this
///     circuit walks -- so it is the cost one level up.
///
/// A fix that only moved cost from the first to the second would look like a win here and be none.
/// Recorded together so that it cannot.
#[test]
fn the_compiled_transpose_costs_this_much() {
	let builder = transpose_builder();
	let (muls_before_compile, zeros_before_compile) = builder.probe_counts();

	let (cs, _layout) = compile(builder);
	let muls = cs.mul_constraints().len();
	let terms = cs
		.mul_constraints()
		.iter()
		.map(|MulConstraint { a, b, c }| a.len() + b.len() + c.len())
		.sum::<usize>();

	let (was_muls, was_terms) = BEFORE_COMPILED;
	println!("before compile: {muls_before_compile} mul, {zeros_before_compile} zero");
	println!("after compile:  {muls} mul constraints, {terms} wiring terms");
	println!(
		"  against {was_muls} / {was_terms}: {:.2}x fewer constraints, {:.2}x fewer terms",
		was_muls as f64 / muls as f64,
		was_terms as f64 / terms as f64
	);

	assert_eq!(muls_before_compile, 16_384);
	assert_eq!(
		muls, 16_512,
		"membership, plus one constraint per basis combination"
	);
	assert_eq!(terms, 65_792);
	// The point of measuring both: a fix that merely moved multiplications into wider operands
	// would leave the second figure worse, and this gadget is walked in circuit one level up.
	assert!(
		muls < was_muls && terms < was_terms,
		"the change must reduce both, not trade one for the other"
	);
}
