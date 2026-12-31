//! Runs a case on the partitioned term sum of the releases 0.1.3 to 0.1.8.

use std::time::{Duration, Instant};

use propaq_core::partitioned_termsum::PartitionedTermSum;
use propaq_core::strings::BasisString;
use propaq_core::termsum::EmitCutoff;
use propaq_pauli::algebra::PauliAlgebra;

use super::{Case, Pauli};

/// The width of the inline rows without a weight limit in these releases.
const INLINE_POSITIONS: usize = 24;

/// Puts x at position `2q` and z at position `2q + 1`.
fn key<const W: usize>((x, z): Pauli) -> BasisString<W> {
    BasisString::from_positions((0..64).flat_map(|q| {
        let at = |mask: u64, offset: usize| (mask >> q & 1 == 1).then_some(2 * q + offset);
        at(x, 0).into_iter().chain(at(z, 1))
    }))
}

fn run_width<const W: usize>(case: &Case, partitions: usize) -> (Duration, usize) {
    let mut terms = match case.max_weight {
        Some(weight) => PartitionedTermSum::<f64, u8, W>::with_weight_cutoff(
            case.n_qubits,
            partitions,
            weight as usize,
        ),
        None => PartitionedTermSum::with_inline_positions(
            case.n_qubits,
            partitions,
            INLINE_POSITIONS.min(2 * case.n_qubits),
        ),
    };
    for &(term, coefficient) in &case.terms {
        terms.add(&key(term), coefficient).unwrap();
    }
    let gates: Vec<(BasisString<W>, f64)> = case.gates.iter().map(|g| (key(g.0), g.1)).collect();
    let cutoff = EmitCutoff {
        max_weight: case.max_weight,
        ..EmitCutoff::default()
    };
    let start = Instant::now();
    for (generator, angle) in &gates {
        terms
            .apply_rotation::<PauliAlgebra>(generator, angle, &cutoff)
            .unwrap();
    }
    (start.elapsed(), terms.len())
}

/// Returns the time of the gates and the number of final terms. These releases
/// use one partition for each thread.
pub fn run(case: &Case, threads: usize) -> (Duration, usize) {
    if case.n_qubits <= 32 {
        run_width::<1>(case, threads)
    } else {
        run_width::<2>(case, threads)
    }
}
