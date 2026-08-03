# Soundness accounting

Per-reduction soundness error for the Binius64 IOP, in the random-oracle model, for the two
configurations the code supports. `L` is the base-2 log of the relevant constraint count
(circuit-dependent, typically 20–32).

| configuration | challenge field | Merkle + Fiat-Shamir | query budget |
|---|---|---|---|
| narrow | `B128` = GF(2^128), GHASH | SHA-256 | `SECURITY_BITS = 96` |
| wide | `GhashSq256b` = GF(2^256) | SHA-512 | `SECURITY_BITS_WIDE = 256` |

## Terms

| reduction | form | narrow | wide | source |
|---|---|---|---|---|
| BitAnd (univariate-skip zerocheck) | `(2(2^7 − 1) + 2·L)/\|F\|` | ~2^-119 | ~2^-247 | `verifier/protocols/bitand.rs` |
| IntMul, non-logUp parts | `O(k·L·d)/\|F\|`, k ≤ 6, d ≤ 3 | ~2^-118 | ~2^-246 | `verifier/protocols/intmul/` |
| **logUp\* identity** | **`2^m/\|F\|`, m = `LIMB_BITS` = 16** | **2^-112** | **2^-240** | `ip/logup_star/` |
| BinMul (degree-2 MLE-check) | `2·L/\|F\|` | ~2^-120 | ~2^-248 | `verifier/protocols/binmul.rs` |
| Shift | `(24 + 2L + 4)/\|F\|` | ~2^-121 | ~2^-249 | `verifier/protocols/shift/` |
| Zero | `(7 + L)/\|F\|` | ~2^-122 | ~2^-250 | `verifier/protocols/zero.rs` |
| Ring-switching | `κ/\|F\|`, κ = 7 / 8 | 2^-124.6 | 2^-253 | `verifier/ring_switch.rs` |
| Sumcheck family (aggregate) | `O(Σ vars · deg)/\|F\|` | ~2^-116 | ~2^-244 | `ip/` |
| BaseFold batching + MLE-check | `O(n_vars + log k)/\|F\|` | ~2^-117 | ~2^-245 | `iop/basefold/` |
| FRI folding / proximity | DP24 unique-decoding term | ≪ 2^-112 | ≪ 2^-240 | `iop/fri/fold.rs` |
| **FRI query phase** | `((1+ρ)/2)^q ≤ 2^-security_bits` | **2^-96** | 2^-256 | `iop/fri/common.rs` |
| Merkle collision | digest birthday bound | ~2^-128 | ~2^-256 | `iop/merkle_tree/` |
| Fiat-Shamir transcript collision | digest birthday bound | ~2^-128 | ~2^-256 | `transcript/fiat_shamir/` |

## Binding terms

**Narrow: the FRI query phase, at 2^-96.** Every other term is smaller, so the query budget is what
sets the level. Raising `SECURITY_BITS` moves the bound up until it meets the logUp\* term at
2^-112, and no further.

**Wide: logUp\*, at 2^-240 — not the query phase.** `SECURITY_BITS_WIDE = 256` over-provisions the
query phase to 2^-256, but logUp\* contributes a fixed `2^16/|F|` that no query budget affects. So
the wide configuration delivers **≈240 bits classical**, not 256.

Under the square-root Grover heuristic for Fiat-Shamir challenge search, that is **≈120 bits
quantum** — logUp\* again, marginally below the ≈128 the query phase alone would give. Reaching 128
would need a field wider than GF(2^256) or a smaller `LIMB_BITS`, both costly.

There is **no grinding or proof-of-work** anywhere in the codebase, so Fiat-Shamir security is
round-by-round soundness with no cushion, and a quantum adversary gets the full Grover speedup on
challenge search.

## Zero-knowledge wrapper

The wrapper (`verifier/zk_config.rs`) reruns the *same* `IOPVerifier::verify` against a symbolic
channel at setup and a wrapped channel at verification. The correspondence between the two holds
because `verify`'s control flow is **data-oblivious**: every branch is on the constraint system or
on a length, never on a received or sampled field value. A pattern search over `verifier/`, `ip/`
and `iop/` found comparisons against a field value only inside `assert_zero` itself, which in the ZK
path is a no-op for wires. That is a search, not a proof of absence.

It would be broken by introducing a data-dependent branch on a field value, or by violating the
`compute_public_value` contract. The latter is guarded: the three channels whose `Elem` is a
`CircuitElem` — the constraint builder, the instance generator and the prover's replay channel —
each assert that every input is a constant or a public-tagged wire, in release builds too. The
former is not guarded; it rests on review.

This is load-bearing rather than a convenience: in the ZK path `assert_zero` on a wire is a no-op
(`spartan-verifier/wrapper/zk_wrapped_channel.rs`), so inner checks are enforced *only* by the
outer Spartan verifier over the symbolically recorded constraints.

Inner and outer oracles share one BaseFold commitment. This adds no cross-term: the batching
challenges are drawn in `finish()`, after every oracle has been received, so the batching is
post-commitment. The outer Spartan reduction itself adds ~2^-118 and does not bind.

## Zero-knowledge blinding

Distinct from the soundness terms above: `BlindingInfo` controls how much randomness pads the
private segment. `n_dummy_wires` tracks the FRI query count, one random wire per opening.
`n_dummy_constraints = 2` is **not derived anywhere in this repository** — see the type's
documentation. If it is short, the consequence is a zero-knowledge leak rather than a soundness
failure, so it does not appear in the table above, but it should be settled before the ZK path
carries anything sensitive.

## Measured cost of the wide configuration

Measured on aarch64, single-threaded (no `rayon` feature), each configuration using its own query
budget. Ratios are wide over narrow.

| path | prove | verify | proof |
|---|---|---|---|
| transparent (~512 AND + 64 IMUL) | 2.17x | 3.55x | 3.91x |
| zero-knowledge (64 AND) | 8.51x | 6.80x | 5.37x |

Component measurements, at fixed query count, isolating each variable:

| component | wide cost |
|---|---|
| BaseFold prover | 1.16–1.23x |
| ring-switch fold kernel | 1.27x |
| SHA-512 vs SHA-256 (prover) | 1.02x |
| Binius64 recursive circuit (constraints) | 3.66x |

The ZK path is disproportionate because the recursive circuit grows 3.66x in constraint count —
the Binius64 verifier does bit-level work tied to field width, so the synthesized outer Spartan
circuit grows with it — and each of those constraints is then over a 2x wider field.

Absolute figures worth noting rather than ratios: ZK verification took 328 ms for a 64-gate
circuit. That is the number to check against a verification budget, not the ratio.

## Status of these figures

**Derived from the source:** the logUp\* bound and its correction (see `ip/logup_star/mod.rs`), the
ring-switching term, the identification of logUp\* as the wide binding term, and the
data-obliviousness argument for the wrapper.

**Standard results, not re-derived here:** sumcheck and zerocheck Schwartz-Zippel bounds; the FRI
query-phase bound ([DP24] Section 5.2, at the unique decoding radius); the small-field zerocheck
challenges' F_2-independence argument.

**Model-dependent:** the quantum figures rest on the square-root Grover heuristic for Fiat-Shamir,
which is not established here. Merkle and Fiat-Shamir collision terms are quoted at standard
birthday values; both are sub-dominant.

**Not determined:** the exact FRI commit-phase constant is bounded in order of magnitude via DP24
rather than reproduced from the theorem.

**This accounting has not been reviewed by an independent cryptographer.** It is a working
reference for choosing parameters, not a security proof.

[DP24]: <https://eprint.iacr.org/2024/504>
[Soukhanov25]: <https://eprint.iacr.org/2025/946>
