//! The honest instance must prove; every dishonest one must fail.
//!
//! These mirror the shipped system's adversarial suite. Each test breaks
//! exactly ONE thing, so a failure names the predicate that caught it.

use binius_anoncred_spike::{Hash, Inputs, honest_inputs, instance};

const DEPTH: usize = 20;
const HASHES: [Hash; 2] = [Hash::Sha256, Hash::Blake3];

fn ok(inp: &Inputs) -> bool {
    instance(DEPTH, inp, None, None).is_ok()
}

/// Run a check under BOTH hashes. A swap that quietly stopped constraining
/// something would otherwise pass unnoticed.
fn for_each_hash(f: impl Fn(Hash)) {
    for h in HASHES {
        f(h);
    }
}

#[test]
fn honest_instance_is_satisfiable() {
    for_each_hash(|h| {
        assert!(ok(&honest_inputs(DEPTH, h)), "the honest witness must satisfy");
    });
}

#[test]
fn underage_is_rejected() {
    for_each_hash(|h| {
        let mut i = honest_inputs(DEPTH, h);
        i.birthdate = i.age_threshold + 1; // born one day too late
        assert!(!ok(&i));
    });
}

#[test]
fn expired_is_rejected() {
    for_each_hash(|h| {
        let mut i = honest_inputs(DEPTH, h);
        i.expiry = i.today; // expiry must be strictly greater
        assert!(!ok(&i));
    });
}

#[test]
fn wrong_assurance_level_is_rejected() {
    for_each_hash(|h| {
        let mut i = honest_inputs(DEPTH, h);
        i.level = 0;
        assert!(!ok(&i));
    });
}

#[test]
fn jurisdiction_not_on_the_allowlist_is_rejected() {
    for_each_hash(|h| {
        let mut i = honest_inputs(DEPTH, h);
        i.jurisdiction = 9; // not in `allowed`
        assert!(!ok(&i));
    });
}

#[test]
fn a_tampered_path_does_not_reach_the_root() {
    for_each_hash(|h| {
        let i = honest_inputs(DEPTH, h);
        let good_root = i.root();
        let mut t = i.clone();
        t.path[7][3] ^= 1;
        // Publish the honest root; the tampered path must not produce it.
        assert!(instance(DEPTH, &t, Some(good_root), None).is_err());
    });
}

#[test]
fn a_wrong_leaf_index_does_not_reach_the_root() {
    for_each_hash(|h| {
        let i = honest_inputs(DEPTH, h);
        let good_root = i.root();
        let mut t = i.clone();
        t.index ^= 1; // flip the side taken at depth 0
        assert!(instance(DEPTH, &t, Some(good_root), None).is_err());
    });
}

#[test]
fn a_forged_nullifier_is_rejected() {
    for_each_hash(|h| {
        let i = honest_inputs(DEPTH, h);
        let mut forged = i.nullifier();
        forged[0] ^= 1;
        assert!(instance(DEPTH, &i, None, Some(forged)).is_err());
    });
}

/// THE POINT OF THE SPIKE. In the shipped lattice system the nullifier's
/// derivation from `rho` is not proven, so a holder can present the same
/// credential under a second, unlinkable nullifier. Here `rho` is bound by
/// both the leaf and the nullifier, so changing it breaks one or the other.
#[test]
fn a_second_nullifier_for_the_same_credential_is_rejected() {
    for_each_hash(|h| {
        let i = honest_inputs(DEPTH, h);
        let good_root = i.root();

        let mut t = i.clone();
        t.rho[0] ^= 0xabcd; // a different rho gives a different nullifier...
        let other_nf = t.nullifier();
        assert_ne!(other_nf, i.nullifier(), "the forgery must be a real attempt");

        // ...but the leaf, and therefore the root, no longer match the registry.
        assert!(
            instance(DEPTH, &t, Some(good_root), Some(other_nf)).is_err(),
            "a credential must not be presentable under a second nullifier"
        );
    });
}
