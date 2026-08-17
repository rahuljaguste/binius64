# Replacing the recursion circuit's table reads with a lookup argument

Status: design. No implementation yet.

## The cost

Per FRI query, the recursion circuit spends almost all of its per-query budget reading two tables
by a binary multiplexer tree:

| item | selects per query |
|---|---|
| terminal-codeword mux, `2 * (2^10 - 1)` | 2,046 |
| Merkle layer-entry mux, `4 * (2^8 - 1)` per oracle | ~2,040 |
| coset mux and twiddles | 74 |
| fold butterflies (actual field multiplications) | 29 |

The terminal read alone is **474,672 constraints to pull 232 values out of a 1,024-entry table**.
The shape is `O(table x queries)`: every query walks the whole mux tree. A lookup argument makes
it `O(table + queries)`.

Estimated saving for the two table reads: **~0.96M constraints** at 232 queries, against a circuit
of 11.33M gates and 3.49M AND. Roughly 8.5% of gates.

## What already exists

More than expected. `crates/ip/src/logup_star/` is a complete verifier for the logUp* indexed-
lookup reduction ([Soukhanov25](https://eprint.iacr.org/2025/946)), with the prover in
`crates/ip-prover/src/logup_star/` and IOP layers in `crates/iop{,-prover}/src/logup_star.rs`.

It proves exactly the relation these muxes compute — `(I^* T)[i] = T[I[i]]` for a table `T` and an
index vector `I` — and it never commits the looked-up vector, reducing one claim to three
evaluation claims (on the table, on the pushforward, on the index). Several lookers share one
table by random linear combination.

**Binius64 already drives it.** The IntMul reduction is a working end-to-end example:
`crates/prover/src/protocols/intmul/prove.rs:11` imports `logup_star::{self, Looker}`, and
:135-141 describes building the table, reading from it "via a committed logup* lookup", committing
the pushforward oracle, and opening it through the channel. M4 uses it the same way
(`crates/m4-prover/src/prove.rs:77`).

So the cryptography is in-tree, proven, and exercised.

## The gap

There is no way for a *circuit* to ask for a lookup. The Binius64 constraint system carries ZERO,
AND, IMUL and BMUL constraints and nothing else; no gate in `crates/frontend/src/compiler/gate/`
emits a lookup, and grepping `crates/core/src/constraint_system/` for one finds nothing.

logUp* lives one layer down, inside protocol reductions. IntMul uses it because IntMul *is* a
reduction. A circuit author has no equivalent.

That is what makes this a design problem rather than a wiring task: the primitive is present, the
seam to reach it is not.

## Two routes

### A. Add a LOOKUP constraint type to Binius64

Constraint system, frontend gate, prover reduction driving the existing `logup_star::Looker`,
verifier reduction. IntMul is the template for all four layers.

Benefits every circuit, not just recursion — table-driven gadgets (S-boxes, byte decomposition,
range checks) are common and currently pay mux trees for the same reason. It is also the shape
that would let the *inner* circuits shrink, not only the recursion one.

Cost: a new constraint column means a new reduction in both prover and verifier, a new oracle to
commit, and a share of the soundness budget. Wide blast radius.

### B. Special-case the FRI table reads in the verifier protocol

Do not expose a general lookup. Instead recognise that the terminal-codeword read and the Merkle
layer read are table reads performed by the *verifier*, and discharge them with a logup* inside
the FRI verification, so the recursion channel records a lookup claim rather than a mux tree.

Narrower and touches no constraint system. But it changes the verifier protocol, which every
existing proof depends on, and it buys nothing for ordinary circuits.

## Recommendation

**Neither, yet — and this is the honest part of the design.**

P5 is a constant-factor win of roughly 8.5% of gates. Two things argue for deferring it:

1. **P1 already moved these constraints to the cheap column.** Before Select was lowered to an
   AND, these muxes were BMUL, the expensive column. They are now AND. So the saving is real but
   worth materially less than it was when the ~0.96M figure was first estimated, and it only
   matters under a total-constraint or AND-budget objective.
2. **It is the wrong problem to solve first.** The monster evaluation grows *linearly* with the
   inner circuit; these table reads do not — they scale with query count and table size, both of
   which are logarithmic in the inner circuit or fixed by the security parameter. Removing a
   constant factor while a linear term stands is the wrong order of work. See
   `2026-08-17-monster-eval-delegation-design.md`.

If P2 lands and the linear term is gone, P5 becomes the next largest item and route A is the one
to take, because by then the same lookup facility would also shrink the inner circuits feeding the
tree.

## What to measure before building either

The estimate assumes a lookup claim is nearly free in circuit. It is not free: the recursion
circuit would have to verify the logUp* reduction, which brings its own sumchecks, its own
pushforward oracle commitment, and three evaluation claims to discharge. Nobody has counted that.

Measure the in-circuit verification cost of one logUp* reduction against the ~0.96M constraints it
would replace. If it lands within the same order, the whole idea collapses — exactly as with the
monster delegation, where the batching argument's cost is the deciding number.
