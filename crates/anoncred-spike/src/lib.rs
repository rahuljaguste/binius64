//! pq-anoncred's statement, expressed in Binius64.
//!
//! This is a SPIKE. It measures whether the real anonymous-credential
//! statement is cheap in Binius64, and whether it closes the
//! nullifier-derivation gap that the lattice system leaves open
//! (`pqac-holder/src/m3.rs:557`: the derivation "is NOT proven").
//!
//! # What is proven
//!
//! Public: merkle `root`, `nullifier`, `reg_digest`, `epoch`, and the policy
//! (`today`, `age_threshold`, `required_level`, `allowed[16]`).
//! Private: the attributes, `rho`, the leaf index and its authentication path.
//!
//! 1. `leaf = C(IV, birthdate ‖ expiry ‖ jurisdiction ‖ level ‖ rho)`
//! 2. a depth-`D` Merkle path from `leaf` to `root`
//! 3. `nullifier = C(C(IV, reg_digest ‖ epoch), rho)`  ← **the gap, closed**
//! 4. `birthdate <= age_threshold`          (age)
//! 5. `expiry > today`                      (expiry, matching `expiry-today-1 >= 0`)
//! 6. `level == required_level`             (assurance)
//! 7. `jurisdiction ∈ allowed[0..16]`       (jurisdiction)
//!
//! Predicate semantics are copied from `pqac-relation/src/predicates.rs`
//! (`predicate_witness`), not invented.
//!
//! # Two deliberate deviations from the shipped system, both noted
//!
//! - The hash is BLAKE3's compression function (the default; see `Hash`) used
//!   directly as a two-to-one compression, with SHA-256 available for
//!   comparison. The shipped nullifier uses SHAKE256. Structure and cost are
//!   what this spike measures.
//! - The leaf commits the attributes with `rho` as the hiding randomness. The
//!   shipped system commits them in a lattice `Opening`. A hash commitment is
//!   the natural choice for a hash-based backend and is what a Merkle
//!   anonymity set needs.

use binius_core::{constraint_system::ValueVec, word::Word};
use binius_frontend::{CircuitBuilder, WitnessFiller, Wire};

pub mod hash;
pub use hash::Hash;

/// Allowed-jurisdiction slots (`pqac_credential::policy::MAX_ALLOWED_JURISDICTIONS`).
pub const N_JUR: usize = 16;

pub struct Wires {
    pub root: [Wire; 8],
    pub nullifier: [Wire; 8],
    pub reg_digest: [Wire; 8],
    pub epoch: Wire,
    pub today: Wire,
    pub age_threshold: Wire,
    pub required_level: Wire,
    pub allowed: [Wire; N_JUR],
    pub birthdate: Wire,
    pub expiry: Wire,
    pub jurisdiction: Wire,
    pub level: Wire,
    pub rho: [Wire; 8],
    pub path: Vec<[Wire; 8]>,
    pub idx_bits: Vec<Wire>,
}

/// The holder's secret data plus the public statement it is proven against.
#[derive(Clone)]
pub struct Inputs {
    pub birthdate: u32,
    pub expiry: u32,
    pub jurisdiction: u32,
    pub level: u32,
    pub rho: [u32; 8],
    pub reg_digest: [u32; 8],
    pub epoch: u32,
    pub today: u32,
    pub age_threshold: u32,
    pub required_level: u32,
    pub allowed: [u32; N_JUR],
    /// Sibling hashes, leaf-to-root.
    pub path: Vec<[u32; 8]>,
    /// Leaf index; bit `d` selects the side at depth `d`.
    pub index: u64,
    /// Which hash the statement uses.
    pub hash: Hash,
}

impl Inputs {
    /// The leaf commitment, computed natively with the same compression the
    /// circuit uses.
    pub fn leaf(&self) -> [u32; 8] {
        let mut m = [0u32; 16];
        m[0] = self.birthdate;
        m[1] = self.expiry;
        m[2] = self.jurisdiction;
        m[3] = self.level;
        m[4..12].copy_from_slice(&self.rho);
        self.hash.compress_native(self.hash.iv(), m)
    }

    /// The Merkle root implied by `leaf`, `path` and `index`.
    pub fn root(&self) -> [u32; 8] {
        let mut node = self.leaf();
        for (d, sib) in self.path.iter().enumerate() {
            let bit = (self.index >> d) & 1 == 1;
            let (l, r) = if bit { (*sib, node) } else { (node, *sib) };
            let mut m = [0u32; 16];
            m[..8].copy_from_slice(&l);
            m[8..].copy_from_slice(&r);
            node = self.hash.compress_native(self.hash.iv(), m);
        }
        node
    }

    /// `nullifier = C(C(IV, reg_digest ‖ epoch), rho)`.
    pub fn nullifier(&self) -> [u32; 8] {
        let mut m1 = [0u32; 16];
        m1[..8].copy_from_slice(&self.reg_digest);
        m1[8] = self.epoch;
        let s1 = self.hash.compress_native(self.hash.iv(), m1);
        let mut m2 = [0u32; 16];
        m2[..8].copy_from_slice(&self.rho);
        self.hash.compress_native(s1, m2)
    }
}

pub fn build(b: &CircuitBuilder, depth: usize, hash: Hash) -> Wires {
    let zero = b.add_constant(Word::ZERO);

    let root: [Wire; 8] = std::array::from_fn(|_| b.add_inout());
    let nullifier: [Wire; 8] = std::array::from_fn(|_| b.add_inout());
    let reg_digest: [Wire; 8] = std::array::from_fn(|_| b.add_inout());
    let epoch = b.add_inout();
    let today = b.add_inout();
    let age_threshold = b.add_inout();
    let required_level = b.add_inout();
    let allowed: [Wire; N_JUR] = std::array::from_fn(|_| b.add_inout());

    let birthdate = b.add_witness();
    let expiry = b.add_witness();
    let jurisdiction = b.add_witness();
    let level = b.add_witness();
    let rho: [Wire; 8] = std::array::from_fn(|_| b.add_witness());
    let path: Vec<[Wire; 8]> = (0..depth)
        .map(|_| std::array::from_fn(|_| b.add_witness()))
        .collect();
    let idx_bits: Vec<Wire> = (0..depth).map(|_| b.add_witness()).collect();

    // 1. The leaf commitment binds every attribute and the hiding randomness.
    let mut m = [zero; 16];
    m[0] = birthdate;
    m[1] = expiry;
    m[2] = jurisdiction;
    m[3] = level;
    m[4..12].copy_from_slice(&rho);
    let mut node = hash.compress(b, hash.iv_wires(b), m);

    // 2. Walk the authentication path. `select` reads the MSB of the index bit,
    //    so no booleanity constraint is needed: a wire has exactly one MSB.
    for d in 0..depth {
        let sib = path[d];
        let bit = idx_bits[d];
        let mut mm = [zero; 16];
        for i in 0..8 {
            mm[i] = b.select(bit, sib[i], node[i]);
            mm[8 + i] = b.select(bit, node[i], sib[i]);
        }
        node = hash.compress(b, hash.iv_wires(b), mm);
    }
    for i in 0..8 {
        b.assert_eq("root", node[i], root[i]);
    }

    // 3. THE NULLIFIER DERIVATION, PROVEN. This is what the lattice system
    //    cannot do: there, the nullifier is handed to the verifier and its
    //    derivation from `rho` is asserted only by the honest prover.
    let mut n1 = [zero; 16];
    n1[..8].copy_from_slice(&reg_digest);
    n1[8] = epoch;
    let s1 = hash.compress(b, hash.iv_wires(b), n1);
    let mut n2 = [zero; 16];
    n2[..8].copy_from_slice(&rho);
    let nf = hash.compress(b, s1, n2);
    for i in 0..8 {
        b.assert_eq("nullifier", nf[i], nullifier[i]);
    }

    // 4-7. The four predicates, semantics from `predicate_witness`.
    b.assert_true("age", b.icmp_ule(birthdate, age_threshold));
    b.assert_true("expiry", b.icmp_ugt(expiry, today));
    b.assert_eq("assurance", level, required_level);
    let mut hit = b.icmp_eq(jurisdiction, allowed[0]);
    for k in 1..N_JUR {
        hit = b.bor(hit, b.icmp_eq(jurisdiction, allowed[k]));
    }
    b.assert_true("jurisdiction", hit);

    Wires {
        root,
        nullifier,
        reg_digest,
        epoch,
        today,
        age_threshold,
        required_level,
        allowed,
        birthdate,
        expiry,
        jurisdiction,
        level,
        rho,
        path,
        idx_bits,
    }
}

/// Fill the witness. `root_override`/`nf_override` let a caller publish a
/// statement that does not match the witness, which is how the negative tests
/// check that the circuit actually binds them.
pub fn fill(
    w: &mut WitnessFiller,
    wires: &Wires,
    inp: &Inputs,
    root_override: Option<[u32; 8]>,
    nf_override: Option<[u32; 8]>,
) {
    let put = |w: &mut WitnessFiller, wire: Wire, v: u32| w[wire] = Word(v as u64);

    let root = root_override.unwrap_or_else(|| inp.root());
    let nf = nf_override.unwrap_or_else(|| inp.nullifier());
    for i in 0..8 {
        put(w, wires.root[i], root[i]);
        put(w, wires.nullifier[i], nf[i]);
        put(w, wires.reg_digest[i], inp.reg_digest[i]);
        put(w, wires.rho[i], inp.rho[i]);
    }
    put(w, wires.epoch, inp.epoch);
    put(w, wires.today, inp.today);
    put(w, wires.age_threshold, inp.age_threshold);
    put(w, wires.required_level, inp.required_level);
    for k in 0..N_JUR {
        put(w, wires.allowed[k], inp.allowed[k]);
    }
    put(w, wires.birthdate, inp.birthdate);
    put(w, wires.expiry, inp.expiry);
    put(w, wires.jurisdiction, inp.jurisdiction);
    put(w, wires.level, inp.level);

    for (d, sib) in inp.path.iter().enumerate() {
        for i in 0..8 {
            put(w, wires.path[d][i], sib[i]);
        }
        // MSB set = "I am the right child at this level".
        let bit = (inp.index >> d) & 1 == 1;
        w[wires.idx_bits[d]] = if bit { Word::ALL_ONE } else { Word::ZERO };
    }
}

/// A satisfying instance at the given depth.
pub fn honest_inputs(depth: usize, hash: Hash) -> Inputs {
    let mut allowed = [0u32; N_JUR];
    // The holder's jurisdiction sits at slot 2, as in the shipped fixture.
    allowed[0] = 7;
    allowed[1] = 11;
    allowed[2] = 3;
    for (k, slot) in allowed.iter_mut().enumerate().skip(3) {
        *slot = 100 + k as u32;
    }
    Inputs {
        birthdate: 7377,  // 1990-03-14
        expiry: 20820,    // 2027-01-01
        jurisdiction: 3,
        level: 1,
        rho: [0x1111_1111, 2, 3, 4, 5, 6, 7, 0x8888_8888],
        reg_digest: [0xdead_beef, 1, 2, 3, 4, 5, 6, 0xfeed_face],
        epoch: 688,
        today: 20663,          // 2026-07-29
        age_threshold: 13781,  // 2007-07-29 (18 years before today)
        required_level: 1,
        allowed,
        path: (0..depth).map(|d| [d as u32 + 1; 8]).collect(),
        index: 0x0005_5555,
        hash,
    }
}

/// Build the circuit and a filled witness, ready to prove.
pub fn instance(
    depth: usize,
    inp: &Inputs,
    root_override: Option<[u32; 8]>,
    nf_override: Option<[u32; 8]>,
) -> Result<(binius_core::constraint_system::ConstraintSystem, ValueVec), String> {
    let builder = CircuitBuilder::new();
    let wires = build(&builder, depth, inp.hash);
    let circuit = builder.build();
    let mut w = circuit.new_witness_filler();
    fill(&mut w, &wires, inp, root_override, nf_override);
    circuit
        .populate_wire_witness(&mut w)
        .map_err(|e| format!("{e:?}"))?;
    Ok((circuit.constraint_system().clone(), w.into_value_vec()))
}

pub mod measure;

#[cfg(target_arch = "wasm32")]
mod browser {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(start)]
    pub fn install_panic_hook() {
        std::panic::set_hook(Box::new(|info| {
            web_sys::console::error_1(&format!("RUST PANIC: {info}").into());
        }));
    }

    fn now() -> f64 {
        web_sys::window()
            .and_then(|w| w.performance())
            .map(|p| p.now())
            .unwrap_or(0.0)
    }

    /// Prove + verify the anon-cred statement in the browser.
    /// `hash`/`suite`: "sha256" or "blake3". `width`: "narrow" or "wide".
    ///
    /// `narrow` is what every published Binius64 number uses and what this
    /// spike measured in 2026-08-01. Per `SOUNDNESS.md` it is bound by logUp*
    /// at 2^-112 classical, ~56 bits quantum — not deployable for a PQ target.
    /// `wide` is the GF(2^256)/SHA-512 configuration at 240 classical /
    /// ~120 quantum.
    #[wasm_bindgen]
    pub fn run(
        depth: usize,
        hash: &str,
        suite: &str,
        log_inv_rate: usize,
        width: &str,
    ) -> String {
        use crate::{Hash, measure::{Suite, Width}};
        let h = if hash == "sha256" { Hash::Sha256 } else { Hash::default() };
        let s = if suite == "sha256" { Suite::Sha256 } else { Suite::Blake3 };
        let w = if width == "wide" { Width::Wide } else { Width::Narrow };
        match crate::measure::measure_at(depth, h, s, w, log_inv_rate, &now) {
            Ok(m) => {
                let base = m.to_json(depth, h, s, log_inv_rate);
                // splice the width in rather than change to_json's shape
                format!("{},\"width\":\"{}\"}}", base.trim_end_matches('}'), w.label())
            }
            Err(e) => format!("{{\"error\":\"{e}\",\"width\":\"{}\"}}", w.label()),
        }
    }
}
