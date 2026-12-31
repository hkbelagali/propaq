//! Benchmarks of the contraction of Pauli terms with a matrix product state.

use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num_complex::Complex64;
use propaq_hybrid::contract::{hybrid_expectation_sum, LocalTable};
use propaq_hybrid::mps::{build_environments, Mps, MpsTensor};

const SITES: usize = 32;
const TERMS: usize = 4096;

/// A generator of reproducible random numbers (SplitMix64).
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// A number between -1 and 1.
    fn real(&mut self) -> f64 {
        self.next() as f64 / u64::MAX as f64 * 2.0 - 1.0
    }
}

fn random_mps(bond: usize, random: &mut Random) -> Mps {
    let tensors = (0..SITES)
        .map(|site| {
            let left = if site == 0 { 1 } else { bond };
            let right = if site + 1 == SITES { 1 } else { bond };
            let scale = 1.0 / (bond as f64).sqrt();
            let data = (0..left * 2 * right)
                .map(|_| Complex64::new(random.real(), random.real()) * scale)
                .collect();
            MpsTensor::new(data, left, 2, right)
        })
        .collect();
    Mps::new(tensors).unwrap()
}

/// Random labels on four adjacent sites of each term.
fn random_terms(random: &mut Random) -> Vec<u64> {
    (0..TERMS)
        .map(|_| (random.next() & 0xff) << (2 * (random.next() % (SITES as u64 - 3))))
        .collect()
}

fn benches(c: &mut Criterion) {
    let mut random = Random(11);
    let words = random_terms(&mut random);
    let coeffs = vec![Complex64::new(1.0, 0.0); TERMS];
    let table = LocalTable::pauli();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for bond in [8, 16, 32] {
        let mps = random_mps(bond, &mut random);
        c.benchmark_group("hybrid/environments")
            .bench_function(BenchmarkId::from_parameter(bond), |bench| {
                bench.iter(|| pool.install(|| build_environments(&mps)))
            });
        let env = build_environments(&mps);
        c.benchmark_group("hybrid/terms")
            .throughput(Throughput::Elements(TERMS as u64))
            .bench_function(BenchmarkId::from_parameter(bond), |bench| {
                bench.iter(|| {
                    pool.install(|| {
                        hybrid_expectation_sum(&mps, &env, &table, &words, 1, 2, &coeffs)
                    })
                })
            });
    }
}

criterion_group! {
    name = contraction;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3))
        .sample_size(10)
        .without_plots();
    targets = benches
}
criterion_main!(contraction);
