//! Runs a case on the structure-of-arrays kernels of the release 0.1.2.

use std::time::{Duration, Instant};

use propaq_core::soa::{kernels, SoaTermSum};
use propaq_core::truncators::ResolvedConfig;
use propaq_pauli::string::PauliBasis;

use super::Case;

/// Returns the time of the gates and the number of final terms. The release
/// merges after each gate by default.
pub fn run(case: &Case, _threads: usize) -> (Duration, usize) {
    let mut terms = SoaTermSum::<f64>::new(case.n_qubits, 1);
    for &((x, z), coefficient) in &case.terms {
        terms.push([&[x], &[z]], coefficient);
    }
    let config = ResolvedConfig {
        weight: case.max_weight,
        ..ResolvedConfig::default()
    };
    let start = Instant::now();
    for &((x, z), angle) in &case.gates {
        if kernels::apply_rotation::<PauliBasis, f64>(&mut terms, [&[x], &[z]], &angle, false) > 0 {
            kernels::merge_and_truncate::<PauliBasis, f64>(&mut terms, Some(&config));
        }
    }
    (start.elapsed(), terms.len())
}
