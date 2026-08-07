//! Prove/verify the anon-cred statement and report timings, native or in a
//! browser. The ZK path is used throughout: a credential presentation that
//! leaks the witness is not a credential presentation.

use binius_field::{
    BinaryField128bGhash as B128, Divisible, GhashSq256b, PackedField, PackedGhashSq1x256b,
    PackedSubfield, WithUnderlier, arch::OptimalPackedB128,
};
use binius_hash::{Blake3HashSuite, Sha512HashSuite, StdHashSuite, binary_merkle_tree::HashSuite};
use binius_utils::{DeserializeBytes, SerializeBytes};
use digest::Output;
use binius_prover::zk_config::ZKProver;
use binius_transcript::ProverTranscript;
use binius_verifier::{
    SECURITY_BITS_WIDE,
    config::{StdChallenger, WideChallenger},
    transcript::VerifierTranscript,
    zk_config::ZKVerifier,
};
use rand::{SeedableRng, rngs::StdRng};

use crate::{Hash, honest_inputs, instance};



/// Seed a CSPRNG from real OS/browser entropy. ZK blinding must not be
/// predictable, so this is `crypto.getRandomValues` in the browser.
fn os_seeded_rng() -> StdRng {
    let mut seed = [0u8; 32];
    getrandom::fill(&mut seed).expect("entropy unavailable");
    StdRng::from_seed(seed)
}

pub struct Measurement {
    /// The FRI query budget this run actually used.
    pub security_bits: usize,
    pub verified: bool,
    pub proof_bytes: usize,
    pub n_and: usize,
    pub n_imul: usize,
    pub ms_witness: f64,
    pub ms_setup: f64,
    pub ms_prove: f64,
    pub ms_verify: f64,
}

impl Measurement {
    pub fn to_json(&self, depth: usize, hash: Hash, suite: Suite, log_inv_rate: usize) -> String {
        // The ACTUAL budget this run used. This used to read
        // `binius_verifier::SECURITY_BITS` unconditionally, so a wide run
        // reported 96 -- the narrow constant -- while proving over GF(2^256).
        // A reader would have taken that as the wide configuration's level.
        let sec = self.security_bits;
        let nq = binius_verifier::fri::calculate_n_test_queries(sec, log_inv_rate);
        format!(
            "{{\"security_bits\":{},\"log_inv_rate\":{},\"n_queries\":{},\"hash\":\"{}\",\"suite\":\"{}\",\"depth\":{},\"anonymity_set\":{},\"verified\":{},\"proof_bytes\":{},\
             \"n_and_constraints\":{},\"n_imul_constraints\":{},\"ms_witness\":{:.1},\
             \"ms_setup\":{:.1},\"ms_prove\":{:.1},\"ms_verify\":{:.1}}}",
            sec,
            log_inv_rate,
            nq,
            hash.name(),
            suite.name(),
            depth,
            1u64 << depth,
            self.verified,
            self.proof_bytes,
            self.n_and,
            self.n_imul,
            self.ms_witness,
            self.ms_setup,
            self.ms_prove,
            self.ms_verify,
        )
    }
}

/// `now` is injected so the same code times with `Instant` natively and
/// `performance.now()` in the browser.
/// Which hash suite the PROOF SYSTEM uses internally for its Merkle
/// commitments. Independent of the statement's own hash.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Suite {
    Sha256,
    Blake3,
}

/// Which soundness configuration to measure.
///
/// `Narrow` is what upstream ships and what every published Binius64 number
/// uses: `B128` challenges, SHA-256, `SECURITY_BITS = 96`. Per `SOUNDNESS.md`
/// its binding term is logUp* at `2^-112` classical, so **~56 bits quantum**
/// under the square-root Grover heuristic — not deployable for a PQ target.
///
/// `Wide` is `GF(2^256)` challenges with SHA-512 and `SECURITY_BITS_WIDE`:
/// 240 classical, **~120 quantum**, again bound by logUp*. This is the
/// configuration a PQ credential system would have to ship, and no browser
/// measurement of it existed before this.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Width {
    Narrow,
    Wide,
}

impl Width {
    pub fn label(self) -> &'static str {
        match self {
            Width::Narrow => "narrow",
            Width::Wide => "wide",
        }
    }
}

impl Suite {
    pub fn name(self) -> &'static str {
        match self {
            Suite::Sha256 => "sha256",
            Suite::Blake3 => "blake3",
        }
    }
}

pub fn measure(
    depth: usize,
    hash: Hash,
    suite: Suite,
    log_inv_rate: usize,
    now: &dyn Fn() -> f64,
) -> Result<Measurement, String> {
    measure_at(depth, hash, suite, Width::Narrow, log_inv_rate, now)
}

/// The wide configuration fixes its own hash suite (SHA-512) and challenger, so
/// `suite` only selects the STATEMENT hash there, not the proof system's.
pub fn measure_at(
    depth: usize,
    hash: Hash,
    suite: Suite,
    width: Width,
    log_inv_rate: usize,
    now: &dyn Fn() -> f64,
) -> Result<Measurement, String> {
    match (width, suite) {
        (Width::Narrow, Suite::Sha256) => {
            run::<OptimalPackedB128, StdHashSuite, StdChallenger>(
                depth, hash, log_inv_rate, None, now,
            )
        }
        (Width::Narrow, Suite::Blake3) => {
            run::<OptimalPackedB128, Blake3HashSuite, StdChallenger>(
                depth, hash, log_inv_rate, None, now,
            )
        }
        // Wide is GF(2^256) + SHA-512 + the wide query budget; the proof
        // system's own suite is not a free choice there.
        (Width::Wide, _) => {
            run::<PackedGhashSq1x256b, Sha512HashSuite, WideChallenger>(
                depth,
                hash,
                log_inv_rate,
                Some(SECURITY_BITS_WIDE),
                now,
            )
        }
    }
}

fn run<P, H, C>(
    depth: usize,
    hash: Hash,
    log_inv_rate: usize,
    security_bits: Option<usize>,
    now: &dyn Fn() -> f64,
) -> Result<Measurement, String>
where
    // Copied from `ZKProver`'s own bounds rather than guessed; see
    // `crates/prover/src/zk_config.rs`.
    P: PackedField,
    P::Scalar: binius_prover::ChallengeField,
    PackedSubfield<P::Scalar, binius_verifier::config::B1>:
        PackedField<Scalar = binius_verifier::config::B1> + WithUnderlier,
    <PackedSubfield<P::Scalar, binius_verifier::config::B1> as WithUnderlier>::Underlier:
        Divisible<u8>,
    H: HashSuite + Clone,
    C: binius_transcript::fiat_shamir::Challenger + Default,
    Output<H::LeafHash>: SerializeBytes + DeserializeBytes,
{
    let inp = honest_inputs(depth, hash);

    let t0 = now();
    let (cs, witness) = instance(depth, &inp, None, None)?;
    let t_witness = now();

    let n_and = cs.n_and_constraints();
    let n_imul = cs.n_imul_constraints();
    if n_and == 0 {
        return Err("circuit compiled to ZERO and-constraints - it was optimised away".into());
    }

    let verifier = match security_bits {
        Some(sec) => ZKVerifier::<P::Scalar, H>::setup_with_security_bits(cs, log_inv_rate, sec),
        None => ZKVerifier::<P::Scalar, H>::setup(cs, log_inv_rate),
    }
    .map_err(|e| format!("{e:?}"))?;
    let prover = ZKProver::<P, H>::setup(&verifier).map_err(|e| format!("{e:?}"))?;
    let t_setup = now();

    let mut rng = os_seeded_rng();
    let mut tr = ProverTranscript::new(C::default());
    prover
        .prove(&witness, &mut rng, &mut tr)
        .map_err(|e| format!("{e:?}"))?;
    let t_prove = now();

    let proof = tr.finalize();
    let proof_bytes = proof.len();

    // Verify the SAME proof that was just timed.
    let mut vtr = VerifierTranscript::new(C::default(), proof);
    let t_v0 = now();
    let verified = verifier.verify(witness.public(), &mut vtr).is_ok();
    let t_verify = now();

    Ok(Measurement {
        security_bits: security_bits.unwrap_or(binius_verifier::SECURITY_BITS),
        verified,
        proof_bytes,
        n_and,
        n_imul,
        ms_witness: t_witness - t0,
        ms_setup: t_setup - t_witness,
        ms_prove: t_prove - t_setup,
        ms_verify: t_verify - t_v0,
    })
}
