// Copyright 2026 The Binius Developers

//! Verifier for the logUp* indexed-lookup reduction of knowledge.
//!
//! logUp* proves an indexed lookup `(I^* T)[i] = T[I[i]]`.
//! Unlike classic logUp, it never commits the looked-up vector `I^* T`.
//! Multiple lookers may share one table (and one pushforward) by a random linear combination:
//! a challenge `gamma` weights looker `j` by `gamma^j`, and the per-looker circuits run batched
//! (see [`crate::fracaddcheck`]).
//! See [Soukhanov25] for the construction.
//!
//! [Soukhanov25]: <https://eprint.iacr.org/2025/946>
//!
//! # What is being proved
//!
//! The caller holds a claim about the looked-up vector at a point:
//!
//! ```text
//!     (I^* T)(r) = e
//! ```
//!
//! The symbols are:
//!
//! - `T`: the table multilinear, with `m` variables (`2^m` entries).
//! - `I`: the index multilinear, with `n` variables (`2^n` entries).
//! - `r`: the `n`-coordinate evaluation point.
//! - `e`: the claimed evaluation.
//!
//! The reduction turns this one claim into three separate evaluation claims:
//!
//! - one on the table `T`,
//! - one on the pushforward `Y`,
//! - one on the index `I`.
//!
//! The caller verifies those three claims, which is out of scope here.
//!
//! # The pushforward trick
//!
//! Let `X = eq_r` be the equality-indicator multilinear at the point `r`.
//! Pullback and pushforward are dual under the inner product, which gives:
//!
//! ```text
//!     (I^* T)(r) = <I^* T, eq_r> = <T, I_* eq_r> = <T, Y>
//! ```
//!
//! Here `Y = I_* eq_r` is the pushforward of `eq_r` along `I`.
//! `Y` has only `2^m` entries, which is cheap.
//! The avoided vector `I^* T` has `2^n` entries, which is expensive when `n` is large.
//!
//! # The two checks
//!
//! First, pushforward correctness, via a logarithmic-derivative (logUp) identity for a random `c`:
//!
//! ```text
//!     sum_{i in B_n} eq_r(i) / (c - I(i)) = sum_{j in B_m} Y(j) / (c - j)
//! ```
//!
//! - Each side is a sum of fractions.
//! - A fractional-addition GKR circuit collapses each side to a single root fraction.
//! - Equality of the two sums is the cross-multiplication of the two root fractions.
//!
//! See [`crate::fracaddcheck`] for the GKR circuit.
//!
//! Second, the product claim `<T, Y> = e`, proved by a product sumcheck over the `m`-variable cube.
//!
//! # Batching the last GKR layer with the product sumcheck
//!
//! The table-side GKR circuit ends in an evaluation of `Y`.
//! The product sumcheck also ends in an evaluation of `Y`.
//! Run naively, these are two distinct evaluations at two distinct points.
//!
//! Both reductions share the same final step:
//!
//! - they split the leaf multilinears on the highest variable into two halves,
//! - they combine the halves over the same `m-1` low variables,
//! - they finish with one line-fold over the highest variable.
//!
//! So both can run as one `(m-1)`-variable sumcheck followed by one shared line-fold.
//! That yields a single evaluation point, collapsing the two `Y` evaluations into one.
//!
//! # Soundness
//!
//! - The logUp identity for a random `c` catches a wrong `Y` except with probability `2^m / |F|` —
//!   exponential in the table's variable count, not linear in it.
//! - This is Lemma 2 of [Soukhanov25]: the identity holds only when `Y = I_* eq_r`.
//! - Cross-multiplying the two sides gives `num_L·den_R - num_R·den_L`, a polynomial in `c` whose
//!   degree is bounded by the number of *distinct* poles. Schwartz-Zippel then bounds the failure
//!   probability by (distinct poles) / |F|.
//! - The poles are the factors `c - I(i)` and `c - j`. Every `j` is a table position, and every
//!   index value `I(i)` is also a table position, so all poles lie in the `2^m`-point table domain:
//!   at most `2^m` distinct values however many lookups there are. Hence `2^m / |F|`, independent
//!   of `n`.
//! - That containment relies on the caller keeping indices in range, which the IntMul caller does
//!   structurally (16-bit limbs into a `2^16` table). A caller that does not must fall back to the
//!   conservative `(2^n + 2^m) / |F|`, which does grow with the lookup count.
//! - The same `2^m / |F|` bounds the event that a root denominator vanishes.
//! - The two GKR circuits and the batched sumcheck add the usual sumcheck soundness error.
//!
//! With `LIMB_BITS = 16` in the sole caller this is `2^16 / |F|` — `2^-112` over `GF(2^128)` and
//! `2^-240` over `GF(2^256)` — which makes it the largest algebraic term in both configurations.
//! See `SOUNDNESS.md` for the full accounting.
//!
//! # Index embedding
//!
//! Table positions `j` in `0..2^m` and committed index values `I[i]` live in the same domain.
//! A position is embedded into `F` through the `GF(2)`-linear basis:
//!
//! ```text
//!     iota(j) = sum_{t : bit t of j is set} basis(t)
//! ```
//!
//! The table-side denominator multilinear is therefore `J(x) = sum_t basis(t) * x_t`.
//! The verifier evaluates it by itself.
//! This matches the index encoding used elsewhere in the Spartan verifier.

mod error;
mod final_layer;
mod output;
mod verify;

pub use self::{
	error::{Error, VerificationError},
	output::LogupOutput,
	verify::{LookerClaim, verify_reduction},
};
