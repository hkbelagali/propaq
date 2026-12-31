//! Runs a case on the hash partition engine.

use std::time::Duration;

use propaq_core::algebra::kind::BasisKind;
use propaq_core::policy::truncation::ResolvedConfig;
use propaq_propagation::{run as run_engine, Inputs, NoHook, Options};

#[path = "../../crates/propagation/tests/common/mod.rs"]
mod common;

use super::{Case, Pauli};

/// Puts x at bit `2q` and z at bit `2q + 1`.
fn key((x, z): Pauli, words: usize) -> Vec<u64> {
    let mut key = vec![0; words];
    for qubit in 0..64 {
        let letter = (x >> qubit & 1) | (z >> qubit & 1) << 1;
        if letter != 0 {
            key[qubit / 32] |= letter << (2 * (qubit % 32));
        }
    }
    key
}

/// Returns the time of the gates and the number of final terms. The time does
/// not include the distribution of the observable to the partitions.
pub fn run(case: &Case, _threads: usize) -> (Duration, usize) {
    let words = case.n_qubits.div_ceil(32).next_power_of_two();
    let keys: Vec<u64> = case.terms.iter().flat_map(|t| key(t.0, words)).collect();
    let gates = case.gates.iter();
    let layers = [gates
        .map(|&(generator, angle)| common::gate(key(generator, words), angle))
        .collect()];
    let output = run_engine::<f64, _>(
        Inputs {
            algebra: &common::Pauli::new(words),
            kind: BasisKind::Pauli,
            n_units: case.n_qubits,
            keys: &keys,
            coeffs: case.terms.iter().map(|t| t.1).collect(),
            layers: &layers,
            noise: None,
            truncation: &ResolvedConfig {
                weight: case.max_weight,
                ..ResolvedConfig::default()
            },
            options: Options::default(),
        },
        &mut NoHook,
    )
    .unwrap();
    let t = output.times;
    let seconds = t.scatter + t.gather + t.combined + t.truncation + t.balance + t.frame;
    (Duration::from_secs_f64(seconds), output.terms)
}
