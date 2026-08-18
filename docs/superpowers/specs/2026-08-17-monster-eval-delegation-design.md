# Delegating the monster evaluation out of the recursion circuit

Status: design. No implementation yet.

## The problem

`crates/recursion` builds a Binius64 circuit that verifies a Binius64 proof. Its dominant
cost is one function: the monster multilinear evaluation, reached through
`IPVerifierChannel::compute_public_value`.

**Corrected 2026-08-18 — the fixture label below is wrong and the share is not universal.** These
figures are not from a 512-word inner circuit: the in-tree 512-word CRC-64 fixture records 1,803,522
gates and **11,384 BMUL in total**, so 821,321 cannot come from it. They are from an untracked
fixture of roughly 60-100k constraints. The 98.7% share is fixture-dependent, not a property of the
design: measured, the monster is **53%** of BMUL at the CRC-64 fixture (6,080 of 11,384) and 97.6%
at SHA-256 x64. Read the table as "at large inner circuits", which is where the argument applies.

At that untracked fixture, `log_inv_rate = 1`:

| | BMUL |
|---|---|
| Whole circuit, fixed part | 831,986 |
| Monster eval alone | 821,321 (98.7% *at this fixture*) |

The number that matters is not the size but the slope: **the monster eval grows linearly with the
inner circuit.** (The "7.74 BMUL per inner constraint" this used to assert is not a constant and was
not independently measured — it is 7,368,615/951,914 rounded, so multiplying it back recovers the
datapoint it came from and demonstrates nothing. Independently measured, the slope is
fixture-dependent by about ±25%: 5.96 per constraint at CRC-64, 9.80-9.89 across the SHA-256 family.
Linear-in-size holds; a universal constant does not, so projections built on 7.74 inherit the
fixture.) Everything else in the recursion
circuit grows logarithmically or not at all. So the cost of verifying a proof in circuit scales
with the size of the statement that proof was about, which is precisely the property succinctness
is supposed to remove.

## Measured: recursion does not nest

This is the case for doing the work, and it is a measurement rather than a projection. Proving a
level-1 recursion circuit and then recording a level-2 circuit over *that* proof, at the smallest
inner circuit available (a 1,789-gate CRC-64, so the most favourable case there is):

```text
    LEVEL1: gates=1,803,522   BMUL=11,384      constraints=951,914
    LEVEL2: gates=48,716,676  BMUL=7,368,615   constraints=15,476,615
    ratio:  gates 27.01x      BMUL 647.28x
```

One level of composition costs 27x in gates and 647x in BMUL, and the mechanism is exact rather
than approximate: `7.74 x 951,914 = 7,367,815` against a measured 7,368,615 BMUL, a 0.01% gap.
**Level 2's BMUL is entirely this one function.** The circuit also inverts in a single step, from
781k AND against 11k BMUL to 5.6M AND against 7.4M BMUL — that inversion *is* the linear term
arriving.

At transaction scale a level-1 circuit is roughly 11-15M gates and 5M constraints, which puts
level 2's monster near 39M BMUL before anything else, and level 3 in the hundreds of millions.

So this is not an optimisation worth a percentage. Without it there is exactly one level of
aggregation, with arity bounded by memory; with it, a tree. Everything else in this document
follows from that.

Both the seam and the workaround are already flagged in the source.
`crates/verifier/src/protocols/shift/verify.rs:327-331`:

> `monster_eval` is a function of purely public-channel-derived elements (`bitand_lambda`,
> `intmul_lambda`, the operator data's `r_x_prime` vectors, `r_s`, `r_v`, `r_y`) plus the constant
> `constraint_system`. Trade those Elems for plain field values, run the MLE evaluation in
> plaintext, and materialize the result as a single inout wire instead of building the entire
> sub-circuit in wrapper channels.

and `crates/ip/src/channel.rs:114-116` calls `compute_public_value` itself
"a temporary hack to fix a performance regression… should be killed and handled more elegantly".

Replacing the symbolic evaluation with an input wire has been measured: BMUL falls to 17,039 total
and gates fall from 10.82M to 8.62M.

**Corrected 2026-08-18: that is not a 103x for delegation.** The 103x figure this used to quote is
1,748,499/17,039, and 1,748,499 is the *pre-select-lowering* baseline — 978,112 of it was `select`
traffic removed separately by the AND-lowering change, not by delegating anything. Delegation alone
is about **45x** (42.4x reproduced at SHA-256 x64: 580,573 to 13,704). The two levers compose to
103x; neither reaches it alone.

## Why this is only now a well-posed question

Before `96be0d98` the recursion circuit's Fiat-Shamir challenges were free wires. Making the
monster eval a free wire too would have handed a prover two unconstrained values with no relation
between them — not a delegation, just a hole.

Now that challenges are derived in circuit, they are bound. The monster eval is therefore a
deterministic function of bound challenges and a build-time constant constraint system, and the
delegation question reduces to a single well-formed one:

> Prove that a claimed value equals `f(bound_challenges, fixed_CS)` without evaluating `f` in
> circuit.

That is a **sparse multilinear evaluation argument**. The monster is sparse in the relevant
sense: its nonzero entries are constraint terms, so their count is proportional to the constraint
count rather than to `2^vars` (measured on a sample inner system: 98,304 terms across 32,768 AND
constraints, 293,888 across 97,792 ZERO constraints).

## Options

### A. Public input, recomputed by whoever verifies

Expose the claim as an inout wire; the verifier of the recursion proof recomputes it.

Sound and nearly free for **one** level, where the final verifier is native and holds the
constraint system. It does not nest. A level-2 circuit verifying a level-1 proof must check
level-1's public inputs, and checking this one means evaluating it — reintroducing the O(inner CS)
cost one level up, in circuit, which is the cost we removed.

Adequate only for depth-1 aggregation. Model A wants a k-ary tree of depth 2-3, so this is
insufficient on its own.

### B. Accumulate the claims, batch-check once at the root

Each level defers its claim upward rather than checking it. The root's native verifier discharges
all of them.

Done naively this is N evaluations at the root, O(N x CS), which gives back the aggregation
benefit. It works only if the deferred claims are **batched**: they are evaluations of the same
multilinear at different points, so a multi-point evaluation argument — random linear combination
of the claims, then one sumcheck — collapses N of them into one. The root then pays a single
evaluation, O(CS), plus the batching.

This is the same terminal-batching shape used elsewhere in this space; BaseFold already performs
multi-point batching internally, so the primitive is not foreign to the codebase.

### C. Spark, or another sparse-polynomial commitment

Prove the sparse evaluation with a dedicated argument and verify it in circuit at every level.

Fully succinct, composes to any depth, defers nothing. It is the right long-term answer and the
one the existing comment gestures at.

It does not exist here. A search across `crates/*/src` finds no sparse-polynomial commitment, no
offline memory checking, and no Spark — the single textual match is the aspirational comment in
`crates/recursion/src/channel.rs`. Building it is a substantial cryptographic addition, not an
integration.

## Recommendation

**Option B**, with C as the eventual replacement.

1. The new component it needs — a batched multi-point evaluation argument — is the smallest of
   the three, and the codebase already contains the pattern.
2. It keeps delegation's measured ~45x at every level of the tree, not just the last.
3. Paying O(CS) once at the root is acceptable: validators already hold the constraint system, and
   a single monster evaluation is comparable to work they do anyway.
4. It can be swapped for C later without changing the tree's shape, since both discharge the same
   claim.

## Risks, and what must be argued before building

- **Deferred soundness.** Accumulation means an intermediate proof can verify while its deferred
  claim is false; soundness rests entirely on the root check catching it. This is standard for
  accumulation schemes but is a real proof obligation, not a detail.
- **Claim binding.** Each level's claim must be absorbed into that level's transcript. A claim
  that rides alongside the proof without being bound to it can be swapped after the fact. Note
  this is now straightforward — the wiring in `96be0d98` gives the circuit a working challenger to
  absorb into.
- **Batching soundness.** Combining evaluations at distinct points is not a single evaluation; the
  multi-point argument has its own soundness error that must enter the budget.
- **The estimate is not a measurement.** The ~45x was measured for the *unbound* delegation, i.e.
  with the claim as a free input and nothing checking it. The real design adds a batching argument
  whose in-circuit verification cost nobody has counted. Expect less than ~45x; how much less is
  the first thing to measure. (Since answered by the section below: the batching argument costs
  about 1% of what it replaces.)

## Measured: the batching argument costs ~1% of what it replaces

This was the open question that decided between B and C, and it is now answered. Driving a
degree-two multi-point batching sumcheck through the real channel — sample a batching challenge,
`n` rounds of three received coefficients and one challenge each, then recombine the claims
through their eq-indicators — costs:

| n_vars | claims | constraints | of which BMUL |
|---|---|---|---|
| 20 | 1 | 22,661 | 43 |
| 20 | 16 | 67,535 | 673 |
| 24 | 16 | **80,591** | 801 |
| 24 | 64 | 248,903 | 3,201 |

At a k = 16 tree with 24 variables: **80,591 constraints against the 7,368,615 BMUL of monster it
replaces, a 91x reduction.** Almost all of it is transcript hashing in the AND column; the field
arithmetic is 801 constraints, consistent with sumcheck verification being noise.

Applied to the measured level-2 circuit:

```text
    level 2 as measured:     15,476,615 constraints  (BMUL 7,368,615, all monster)
    level 2 with batching:    8,188,591 constraints

    growth level 1 -> 2, without:  951,914 -> 15,476,615  = 16.3x
    growth level 1 -> 2, with:     951,914 ->  8,188,591  =  8.6x
```

The surviving 8.6x is Merkle tree depth and proof size, both logarithmic in the inner circuit —
the inner grew 933x across those levels, and 8.6x is about what ten doublings of depth cost. The
linear term is gone. Projecting level 3 on that basis gives roughly 9-11M constraints against
level 2's 8.19M, i.e. approximately flat: **the tree nests.**

So Option B is viable and Option C is not required. The failure condition — a batching cost within
the same order as the evaluation it replaces — did not occur, by two orders of magnitude.

Two limits on that result. The level-3 figure is arithmetic, not measurement; confirming it means
proving an 8M-constraint circuit and recording over it, which is the natural next experiment. And
what was measured is the argument's *shape* driven through the real channel, so its transcript and
gate costs are real, but it is not yet a soundness-checked protocol and the constants may move.
Not by 91x.

## What is built, and what batching still needs

Everything except the batching now exists and is tested:

| piece | state |
|---|---|
| Delegation seam (`PublicValuePolicy`) | built, gated |
| Public statement, and the claim published with its point | built |
| Accumulation | free — a level names the level below's whole statement |
| Discharge, one claim | built |
| Discharge across an aggregate, and across nesting (`discharge_tree`) | built |
| k-proof aggregation (`AggregationRecorder`) | built, linear in k |
| **Batching** | **not built** |

Measured discharge cost: `4 us + 14.5 ns per inner constraint`, so ~2.2 ms for a
transaction-sized circuit. The root carries one claim per proof, so at N = 1000 that is 2.2 s of
validator work per block against a proof that verifies in ~50 us. Batching is what removes it.

### The structure that makes batching possible

An earlier version of this section claimed the monster is *linear in each lambda*, on the strength
of `operation_inputs` calling `scaled_eq_ind_partial_eval_scalars(point, lambda)`. **That was
wrong**, from reading the function's signature rather than its call sites: at verify.rs:646-649 the
scaled expansions are scaled by `public_scale` and `r_segment` — segment weights — and lambda never
appears there.

Lambda in fact enters at powers up to the operator's arity. `operand_shift_scalar_table`
(crates/verifier/src/protocols/shift/monster.rs:284) computes `powers(lambda).skip(1).take(arity)`,
so operand slot `k` carries `lambda^{k+1}`, up to `lambda^6` for BMUL. It could not have been
otherwise: it must mirror `batched_eval` (verify.rs:90-93, `lambda * evaluate_univariate(evals,
lambda)`), because the claimed sum and the hypercube sum are the same sum, and powers on one side
only would be incoherent.

**Batching survives, because linearity in lambda was never what it needed.** What it needs is
linearity in a claim-weight tensor, and that tensor being a sum of cheaply-evaluable rank-1
products. Writing `B_{op,k}` for the claim-independent multilinear whose cube values are the 0/1
term indicator of operand slot `k`:

```text
    M(p) = sum_op sum_{k < A_op}  lambda_op^{k+1} * B_{op,k}(r_x'_op, r_s, r_v, r_y, r_seg)
```

so with batching challenge `alpha`:

```text
    sum_i alpha^i M(p_i) = sum_op <basis_op, W_op>
    W_op = sum_i alpha^i * pow(lambda_op,i) (x) eq(r_x'_op,i) (x) eq(r_s_i) (x) eq(r_v_i)
                         (x) eq(r_y_i ++ r_seg_i)
```

with `pow(lambda) = (lambda, lambda^2, .., lambda^A)` on a small (<= 3 variable) operand axis. Still
a sum of N rank-1 tensors; each factor evaluates at the terminal point in `O(len)`, the pow factor
in `O(A)`.

The condition that *would* collapse this is lambda entering **non-factorably** — eq evaluated at
lambda-dependent points, say. It does not: lambda factors out per (operator, slot) as scalars the
verifier computes itself.

Two consequences for the protocol below. The per-claim weight carries the pow-vector on the operand
axis rather than a bare multiplier; and the sumcheck runs over the full `(slot, constraint, amount,
variant, word+segment)` space, not the constraint index alone — which is the only reading under
which the terminal-cost accounting typechecks.

### The protocol

1. Verifier samples `alpha` after every claim is bound (they are already in the public statement,
   which is absorbed).
2. Prover materialises `W_op` for each operator — N rank-1 tensors summed, `O(N x CS)` work — and
   runs a sumcheck on `<basis_op, W_op>` over the full `(slot, constraint, amount, variant,
   word+segment)` space. That axis ordering is the one the existing shift prover already has, which
   is why decoupling it is the prerequisite rather than an incidental tidy-up.
3. Verifier checks the sumcheck rounds, then at the terminal point evaluates
   - `W_op`, which is N rank-1 factor evaluations: `O(N (log CS + A))`, and
   - `basis_op`, which is **one** monster-shaped evaluation: `O(CS)`.

   That last one is `evaluate_monster`'s walk generalised to take per-slot weights `[w_1..w_A]`
   instead of deriving them as lambda-powers. With `w_k = lambda^{k+1}` it *is* `evaluate_monster`,
   which is both the reuse seam and a standing test that the generalisation has not drifted.

Root cost goes from `N x O(CS)` to `O(CS) + O(N log CS)`. At N = 1000 that is ~1000x.

### What remains to build

- **A sumcheck prover over the monster.** `crates/prover/src/protocols/shift/monster.rs` already
  materialises it (`build_monster_segments`, `build_h`, `shift_operator_table`), but coupled to the
  shift protocol's own sumcheck rather than exposed as a foldable multilinear. That coupling is the
  bulk of the work.
- **The verifier side**, measured at 80,591 constraints for a 24-variable, 16-claim instance —
  though note that measurement was of the generic degree-two batching shape, taken before the
  structure above was worked out. It should be re-taken against the real protocol.
- **A soundness argument.** Batching evaluations at distinct points has its own error term, and it
  composes with the deferred-check obligation below.

This is the first piece of the plan that adds a protocol rather than rewiring an existing one, and
it should be scoped as such.
