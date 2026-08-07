# pq-anoncred's statement in Binius64 — measured

> **2026-08-07: EVERY NUMBER BELOW THIS BANNER IS THE `narrow` CONFIGURATION,
> AND NARROW IS NOT PQ-DEPLOYABLE.** Per `SOUNDNESS.md`, narrow is bound by the
> logUp\* term at `2^-112` classical, i.e. **~56 bits quantum** under the
> square-root Grover heuristic — the `SECURITY_BITS = 96` constant is not even
> the binding term. The PQ-adequate configuration is `wide` (GF(2^256),
> SHA-512), at 240 classical / **~120 quantum**.
>
> ## Wide, measured in-browser, same statement, same machine
>
> Chrome 150, M1 Pro, single-threaded wasm, depth 20, BLAKE3, `verified: true`:
>
> | | security_bits | queries | prove | verify | proof | end-to-end |
> |---|---|---|---|---|---|---|
> | narrow | 96 | 232 | 364 ms | 159 ms | 385,040 B | 662 ms |
> | **wide** | **256** | **617** | **3,130 ms** | **1,300 ms** | **2,002,080 B** | **4,693 ms** |
>
> **8.6x prove, 8.2x verify, 5.2x proof.** Native on the same statement:
> narrow 48.1 ms / 385 KB, wide 306.6 ms / 2.00 MB — so the browser is ~7.6x
> native at narrow and ~10x at wide.
>
> `security_bits: 256` is the FRI QUERY BUDGET, not the delivered level:
> `SOUNDNESS.md` shows logUp\* binds at 2^-240 classical whatever the budget
> says. Do not quote 256 as a security level.
>
> Note the reporting defect this exposed: `to_json` read
> `binius_verifier::SECURITY_BITS` unconditionally, so the first wide run
> reported **96** while proving over GF(2^256). Fixed — the budget is now
> carried on the `Measurement`.
>
> **Untested lever:** every figure here is SINGLE-THREADED wasm. Workers plus
> SharedArrayBuffer are the obvious 4-8x and would put wide near 0.4-0.8 s.
> Nothing here measures that.

Run 2026-08-01. binius64 `21f0cee`, Chrome 150.0.7871.187, M1 Pro.
`pq-anoncred` was NOT modified; this crate lives outside it and vendors
nothing from it — the predicate semantics were read out of
`pqac-relation/src/predicates.rs` and re-expressed.

**The full credential statement, proven in the browser in ~325 ms with a
1,048,576-member anonymity set and a PROVEN nullifier derivation.**

The statement's hash is swappable (SHA-256 / BLAKE3), as is the proof system's
own internal Merkle suite. **BLAKE3 more than halves the constraint count**;
see the matrix below.

## What is proven

Public: merkle `root`, `nullifier`, `reg_digest`, `epoch`, and the policy
(`today`, `age_threshold`, `required_level`, `allowed[16]`).
Private: attributes, `rho`, leaf index, authentication path.

1. `leaf = C(IV, birthdate ‖ expiry ‖ jurisdiction ‖ level ‖ rho)`
2. depth-`D` Merkle path from `leaf` to `root`
3. `nullifier = C(C(IV, reg_digest ‖ epoch), rho)` — **the gap, closed**
4. `birthdate <= age_threshold` (age)
5. `expiry > today` (expiry; matches the shipped `expiry - today - 1 >= 0`)
6. `level == required_level` (assurance)
7. `jurisdiction ∈ allowed[0..16]` (jurisdiction)

## BLAKE3 vs SHA-256 — browser, depth 20, all `verified: true`

Two independent axes: the hash the STATEMENT uses (leaf, Merkle path,
nullifier), and the hash the PROOF SYSTEM uses for its own Merkle commitments.

| statement | proof suite | AND constraints | witness | setup | prove | verify | proof |
|---|---|---|---|---|---|---|---|
| sha256 | sha256 | 16,901 | 54 ms | 56 ms | 421 ms | 168 ms | 399,984 B |
| sha256 | blake3 | 16,901 | 81 ms | 73 ms | 409 ms | 172 ms | 399,984 B |
| blake3 | sha256 | 7,884 | 21 ms | 50 ms | 347 ms | 151 ms | 385,040 B |
| **blake3** | **blake3** | **7,884** | **21 ms** | **49 ms** | **325 ms** | **151 ms** | **385,040 B** |

**BLAKE3 as the statement hash is the win: 2.14x fewer constraints
(16,901 -> 7,884), 4x faster witness generation, 23% faster prove, 3.7% smaller
proof.** End-to-end (witness + setup + prove) 530 ms -> 394 ms, a 26% cut.

The proof system's own suite matters much less (~10-20 ms).

**Why the constraint halving only buys 23% of prove time:** the ZK Spartan
wrapper has a fixed floor of roughly 300 ms in-browser, and at this statement
size we are close to it. The saving would scale with a larger statement.

Native, depth 20: blake3/blake3 prove **36 ms** vs sha256/sha256 **44 ms**;
witness generation 16 ms vs 61 ms.

At depth 24 (16,777,216 anonymity set) with blake3: prove **333 ms**,
9,276 constraints, 385,072 B — 8 ms and 32 bytes more than depth 20.

## Browser, single-threaded, ZK path, all `verified: true` (SHA-256 statement)

| depth | anonymity set | AND constraints | witness | setup | prove | verify | proof |
|---|---|---|---|---|---|---|---|
| 10 | 1,024 | 9,521 | 47 ms | 68 ms | 381 ms | 151 ms | 385,072 B |
| **20** | **1,048,576** | **16,901** | 56 ms | 58 ms | **417 ms** | 167 ms | **399,984 B** |
| 24 | 16,777,216 | 19,853 | 75 ms | 60 ms | 422 ms | 167 ms | 399,984 B |

Native (M1 Pro) at depth 20: prove **42 ms**, verify 38 ms, same proof size.
Single-threaded native is indistinguishable from multi-threaded at this size,
which is why the browser number holds up without SharedArrayBuffer.

Proof size is flat in depth. Going from a 1M to a 16.7M anonymity set costs
5 ms and 0 bytes.

## Against the shipped lattice system, browser-to-browser

| | prove | proof | anonymity set | nullifier derivation |
|---|---|---|---|---|
| pq-anoncred lattice | 15,514 ms | 3.31 MiB | 64 | **not proven** |
| Binius64 (depth 20) | **417 ms** | **0.38 MiB** | **1,048,576** | **proven** |

~37x faster, ~8.7x smaller, 16,384x the anonymity set, and it closes a
correctness gap the lattice system documents as open
(`pqac-holder/src/m3.rs:557`).

## Adversarial suite — 9/9, under BOTH hashes

`cargo test -p binius-anoncred-spike --release` — every check runs against
SHA-256 and BLAKE3, so a swap that quietly stopped constraining something
cannot pass. Two further tests guard the swap itself: the off-circuit
reference and the in-circuit compression must agree for each hash, and the two
hashes must not produce the same digest.

honest instance satisfiable; underage, expired, wrong assurance level,
jurisdiction off the allowlist, tampered path, wrong leaf index, forged
nullifier, and **a second nullifier for the same credential** all rejected.

The last one is the point: `rho` is bound by both the leaf and the nullifier,
so a holder cannot present one credential under two unlinkable nullifiers.

**What these tests establish, precisely:** the CONSTRAINT SYSTEM rejects — an
honest prover cannot even populate a witness for a false statement. They do not
exercise a maliciously crafted proof; that is soundness, and it rests on
Binius64's security, not on this circuit.

## Deliberate deviations from the shipped system

- The hash is SHA-256's or BLAKE3's compression used directly as a two-to-one
  compression. The shipped nullifier uses SHAKE256. For BLAKE3 the tweak is
  fixed at `counter = 0`, `block_len = 64`, `flags = PARENT` — the flag BLAKE3
  itself uses for interior tree nodes.
- The leaf commits attributes with `rho` as hiding randomness, where the
  shipped system uses a lattice `Opening`. A hash commitment is the natural
  choice for a hash-based backend and is what a Merkle set needs.
- `age_threshold` is passed in as a public input rather than derived in-circuit
  from `today` and `min_age_years`. The shipped
  `Policy::age_threshold_days()` is calendar-correct with Feb-29 clamping;
  reproducing that in-circuit is real work and was deliberately left out.

## Reproducing

    git clone --depth 1 https://github.com/binius-zk/binius64
    cp -r src tests Cargo.toml binius64/crates/anoncred-spike/
    # add "crates/*" already covers it
    cd binius64
    cargo test -p binius-anoncred-spike --release
    RUSTFLAGS="-C target-cpu=native" cargo build --release -p binius-anoncred-spike --bin bench
    ./target/release/bench

    # browser
    RUSTFLAGS='--cfg getrandom_backend="wasm_js"' \
      wasm-pack build crates/anoncred-spike --target web --release --out-dir ../acspike/pkg
    python3 -m http.server 8775 --directory ../acspike
    "Google Chrome" --headless=new --remote-debugging-port=9224 \
      --user-data-dir=/tmp/prof about:blank
    node web/cdp.mjs http://localhost:8775/index.html

Driven over CDP with plain Node — no puppeteer, no npm install.

## Traps that cost real time — do not repeat

- **`--zk` is a flag on the `prove` SUBCOMMAND** of binius64's examples.
  Passing it before `prove` parses fine and is silently ignored, making ZK and
  non-ZK runs byte-identical and ZK look free. It is not: ZK costs ~6.9x prove
  and ~3.9x proof size.
- **A circuit with no assertion is dead-code-eliminated to zero constraints.**
  An early browser run reported a lovely 328 ms while proving nothing;
  `n_and_constraints: 0` was the only tell. `measure()` now refuses to report a
  circuit with zero AND constraints.

---

# What 128-bit security costs

Binius64 ships `SECURITY_BITS = 96`. Measured the cost of raising it, since
pq-anoncred is parameterised for 128.

**`SECURITY_BITS` is a hardcoded `const`, not a config knob.** Reaching 128
means patching binius64 in two places on the ZK path —
`crates/verifier/src/verify.rs:39` and `crates/spartan-verifier/src/lib.rs:59`
(a third, `m4-verifier`, is a different prover and does not affect this path).
That is an integration cost and an upstream ask, not a setting.

Query count is `ceil(bits / -log2(0.5 * (1 + 2^-log_inv_rate)))`.

## Browser, BLAKE3, depth 20

| bits | log_inv_rate | queries | prove | verify | proof |
|---|---|---|---|---|---|
| 96 | 1 | 232 | **325 ms** | 151 ms | 385,040 B |
| **128** | **1** | **309** | **351 ms** | 156 ms | **483,312 B** |
| 128 | 2 | 189 | 499 ms | 150 ms | 372,336 B |
| 128 | 3 | 155 | 859 ms | 150 ms | 365,840 B |

**128 bits costs +8% prove time and +26% proof size** at the same rate.
Prover work is essentially unchanged — the extra queries add Merkle opening
paths to the proof, not encoding work. Native prove is flat: 42.5 ms at 96,
42.8 ms at 128.

**Or trade the other way:** at `log_inv_rate = 2` you get 128 bits in a
372,336-byte proof — SMALLER than today's 96-bit 385,040 — for 499 ms
(1.5x prove). Rate 3 is smaller still but 2.6x prove.

Native, depth 20, for reference:

| bits | rate | queries | prove | proof |
|---|---|---|---|---|
| 96 | 1 | 232 | 42.5 ms | 385,040 B |
| 96 | 3 | 116 | 92.8 ms | 284,336 B |
| 128 | 1 | 309 | 42.8 ms | 483,312 B |
| 128 | 3 | 155 | 93.5 ms | 365,840 B |

## The caveat that matters more than the cost

Raising `SECURITY_BITS` raises the **FRI query term only**. The other
soundness terms — sumcheck, ring-switching, proximity gaps — carry `|F|` in
the denominator, and the field here is GF(2^128). With ~20-30 sumcheck rounds
those terms sit around 2^-120, so **total soundness is capped near ~120 bits
whatever `SECURITY_BITS` says**. Setting it to 128 removes the query term as
the binding constraint; it does not make the system 128-bit secure.

This is reasoning from the standard FRI/sumcheck structure, NOT from a written
analysis by the Binius authors — confirm with them before relying on it. Their
choice of 96 may be deliberate headroom for exactly this reason.
