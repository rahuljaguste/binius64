# Architecture

This document describes the high-level architecture of the Binius64 repository.

## Proof Systems

This repository implements three proof systems. They share common dependencies, and Binius64 and
Iron Spartan additionally *compose*: Iron Spartan supplies Binius64's zero-knowledge mode.

| System | Crates | Zero-Knowledge | Constraint Type |
|--------|--------|----------------|-----------------|
| Binius64 | binius-prover, binius-verifier | Optional, via the Iron Spartan wrapper | AND/MUL on 64-bit words |
| Iron Spartan | binius-spartan-prover, binius-spartan-verifier | Yes | Multiplication over GF(2^128) |
| Binius64 M4 | binius-m4-prover, binius-m4-verifier | No | Data-parallel Binius64 |

### Binius64

Binius64 proves satisfiability of constraint systems over 64-bit words. The witness is an array of 64-bit words, and constraints reference these words using *shifted value indices*—tuples combining a word index, a shift operation (logical left, logical right, or arithmetic right), and a shift amount.

**AND constraints** assert bitwise AND relations:
```
(w[i] << s₁ ⊕ w[j] >> s₂ ⊕ ...) & (w[k] ⊕ ...) = (w[m] ~>> s₃ ⊕ ...)
```

**MUL constraints** assert 64-bit unsigned integer multiplication:
```
p * q = 2^64 * hi + lo
```
where `p`, `q`, `hi`, and `lo` are each XOR-sums of shifted witness values.

This design achieves a 64-fold reduction in constraint complexity compared to bit-level approaches. XOR provides free linear combinations, while AND and MUL are the non-linear operations.

For the detailed protocol specification, see the [Blueprint](https://www.binius.xyz/blueprint) documentation.

### Iron Spartan

Iron Spartan is a zero-knowledge proof system using multiplication constraints over the GHASH binary field GF(2^128). This is analogous to R1CS but adapted for binary fields:

- Constraints have the form `A * B = C`
- Operands A, B, C are XOR-sums of witness field elements
- The sparse constraint matrices have only 0 and 1 entries (no arbitrary field coefficients)

The use of binary field arithmetic and XOR-based linear combinations makes this well-suited for binary computations while maintaining zero-knowledge properties.

Iron Spartan serves two roles. It is usable on its own (`binius_spartan_verifier::Verifier`), and it
is also the mechanism by which Binius64 obtains zero-knowledge — see below.

### Zero-knowledge for Binius64

The Binius64 IOP is not zero-knowledge on its own. `ZKVerifier` (`binius-verifier`) and `ZKProver`
(`binius-prover`) add it by wrapping Binius64 in an Iron Spartan proof:

1. The inner Binius64 verifier is *symbolically executed* against an `IronSpartanBuilderChannel`,
   which records the operations it performs and emits them as an outer Spartan constraint system.
2. The inner and outer oracle specifications are combined into a single BaseFold compiler.
3. At verification time the inner verifier runs again through a `ZKWrappedVerifierChannel`, which
   records its values as outer public inputs, and the outer Spartan proof is verified to finish.

The recursive circuit is therefore generated from the verifier's own source rather than written by
hand, so the two cannot drift apart. The trade-off is that the channel abstraction
(`binius_ip::channel::IPVerifierChannel`) becomes load-bearing for soundness: a verifier check that
does not route through the channel is invisible to the outer constraint system.

### Binius64 M4

M4 is a data-parallel variant of Binius64 rather than an independent system: `binius-m4-verifier`
and `binius-m4-prover` build on `binius-verifier` and `binius-prover`. It proves many instances of
one constraint system at once, batching them under a shared commitment.

## Crate Organization

### Shared Crates

| Crate | Purpose |
|-------|---------|
| binius-field | Binary field arithmetic with architecture-specific optimizations |
| binius-math | Mathematical primitives (multilinear polynomials, FFT, Reed-Solomon) |
| binius-hash | Hash functions (SHA-256, Blake3), Merkle trees and compression functions |
| binius-transcript | Fiat-Shamir transcript handling for non-interactive proofs |
| binius-utils | Common utilities (serialization, bitwise operations, arrays) |
| binius-compute | Buffer pooling and the allocator abstraction for prover working memory |

### Frontend Crates

| Crate | Purpose |
|-------|---------|
| binius-core | Constraint system data structures shared by prover and verifier |
| binius-frontend | Circuit construction API for Binius64 (CircuitBuilder, wires, witness) |
| binius-circuits | Standard library of circuit gadgets (SHA256, ECDSA, base64, etc.) |
| binius-spartan-frontend | Constraint system builder for Iron Spartan |

### Verifier Crates

| Crate | Purpose |
|-------|---------|
| binius-ip | Interactive polynomial protocol structures (sumcheck, prodcheck) |
| binius-iop | Interactive oracle protocol structures (BaseFold, FRI, Merkle trees) |
| binius-verifier | High-level Binius64 proof verification API |
| binius-spartan-verifier | Iron Spartan proof verification |
| binius-m4-verifier | Commitment shape and verifier for data-parallel Binius64 (M4) |

### Prover Crates

| Crate | Purpose |
|-------|---------|
| binius-ip-prover | IP prover implementations |
| binius-iop-prover | IOP prover implementations |
| binius-prover | High-level Binius64 proof generation API |
| binius-spartan-prover | Iron Spartan proof generation |
| binius-m4-prover | Witness table and prover for data-parallel Binius64 (M4) |

### Examples and Benchmarks

| Crate | Purpose |
|-------|---------|
| binius-examples | Example circuits with CLI framework |
| binius-arith-bench | Arithmetic microbenchmarks |

## Design Principles

### Dependency Direction

**Prover crates depend on verifier crates, not vice versa.** This allows:
- Verifiers to be deployed independently
- Provers to reuse verifier data structures for consistency
- Clear separation of security-critical code

**Frontend crates must not depend on backend (prover/verifier) crates.** Circuit definitions should be independent of the proving system.

Note the converse is *not* forbidden, and one such edge is deliberate: `binius-verifier` depends on
`binius-spartan-frontend`. The zero-knowledge wrapper has to *build* the outer Spartan constraint
system during setup, so the Binius64 verifier legitimately reaches for a frontend. This is intended
rather than an oversight.

### Verifier vs Prover Priorities

**Verifier crates** prioritize security, auditability, and clarity:
- Use only scalar fields (not packed fields)
- Avoid parallelization
- Prefer simple data structures
- Optimize for readability over performance

**Prover crates** prioritize performance:
- Use packed fields and SIMD optimizations
- Leverage parallelization (Rayon)
- May sacrifice code clarity for efficiency

### Test Location

Most tests live in prover crates rather than verifier crates. This is a natural consequence of the dependency order—prover crates can test the full prove-then-verify flow, while verifier crates cannot generate proofs to test against.

## Soundness

[SOUNDNESS.md](SOUNDNESS.md) records the per-reduction soundness accounting for both supported
configurations, which term binds at each, and what is derived versus assumed.

## Further Reading

- [binius.xyz](https://www.binius.xyz) - Documentation website
- [docs.binius.xyz](https://docs.binius.xyz) - Rust API documentation
- Individual crate documentation via `cargo doc`
