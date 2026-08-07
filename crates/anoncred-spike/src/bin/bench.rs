//! Narrow against wide on the real credential statement.
//!
//! `SOUNDNESS.md`: narrow is bound by logUp* at 2^-112 classical, i.e. ~56 bits
//! quantum under the square-root Grover heuristic — every published Binius64
//! number is narrow. Wide is 240 classical / ~120 quantum. This measures what
//! the PQ-adequate configuration actually costs on the statement we would ship.

use binius_anoncred_spike::{
    Hash,
    measure::{Suite, Width, measure_at},
};
use std::time::Instant;

fn main() {
    let depth: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(20);
    let t0 = Instant::now();
    let now = move || t0.elapsed().as_secs_f64() * 1000.0;

    println!("depth {depth}, blake3 statement, log_inv_rate 1, native single-thread\n");
    println!(
        "{:>8} {:>9} {:>7} {:>10} {:>10} {:>11}",
        "width", "verified", "and", "prove ms", "verify ms", "proof B"
    );
    for width in [Width::Narrow, Width::Wide] {
        match measure_at(depth, Hash::Blake3, Suite::Blake3, width, 1, &now) {
            Ok(m) => println!(
                "{:>8} {:>9} {:>7} {:>10.1} {:>10.1} {:>11}",
                width.label(),
                m.verified,
                m.n_and,
                m.ms_prove,
                m.ms_verify,
                m.proof_bytes
            ),
            Err(e) => println!("{:>8} ERROR {e}", width.label()),
        }
    }
}
