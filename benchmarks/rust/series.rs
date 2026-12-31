//! Engine benchmarks with the same cases for each release.
//!
//! The module `adapter` connects the cases to the engine of one release. The
//! file `adapter.rs` is for the engine in this repository. The job script puts
//! another adapter beside a copy of this file to measure an older release.

use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

#[path = "adapter.rs"]
mod adapter;

/// A Pauli string on at most 64 qubits as an x mask and a z mask.
pub type Pauli = (u64, u64);

/// One engine run on Pauli strings.
pub struct Case {
    pub n_qubits: usize,
    /// Distinct strings of the observable with their coefficients.
    pub terms: Vec<(Pauli, f64)>,
    /// Generators and angles in Heisenberg order.
    pub gates: Vec<(Pauli, f64)>,
    pub max_weight: Option<u32>,
}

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
}

/// All strings on `support` qubits and random two-qubit rotations on them. The
/// set is closed, so each product merges with a term that exists.
fn closed_set(support: usize, gates: usize) -> Case {
    let mut random = Random(5);
    let side = 1u64 << support;
    let coefficient = |random: &mut Random| random.next() as f64 / u64::MAX as f64 - 0.5;
    let terms = (0..side * side)
        .map(|i| ((i % side, i / side), coefficient(&mut random)))
        .collect();
    let gates = (0..gates)
        .map(|_| {
            let (mut x, mut z) = (0, 0);
            let first = random.next() % support as u64;
            let second = (first + 1 + random.next() % (support as u64 - 1)) % support as u64;
            for qubit in [first, second] {
                let letter = 1 + random.next() % 3;
                x |= (letter & 1) << qubit;
                z |= (letter >> 1) << qubit;
            }
            ((x, z), 0.3)
        })
        .collect();
    Case {
        n_qubits: 32,
        terms,
        gates,
        max_weight: None,
    }
}

/// Trotter steps of the Ising model on a 6 by 6 grid with a weight limit. The
/// number of terms grows from one.
fn ising(steps: usize) -> Case {
    let side = 6;
    let mut step: Vec<(Pauli, f64)> = Vec::new();
    for site in 0..side * side {
        if site % side + 1 < side {
            step.push(((0, 1 << site | 1 << (site + 1)), -0.2));
        }
        if site + side < side * side {
            step.push(((0, 1 << site | 1 << (site + side)), -0.2));
        }
    }
    step.extend((0..side * side).map(|site| ((1 << site, 0), -0.1)));
    step.reverse();
    Case {
        n_qubits: side * side,
        terms: vec![((0, 1 << 17), 1.0)],
        gates: step.repeat(steps),
        max_weight: Some(6),
    }
}

fn threads() -> Vec<usize> {
    let list = std::env::var("BENCH_THREADS").unwrap_or_else(|_| "1".into());
    list.split_whitespace()
        .map(|n| n.parse().expect("BENCH_THREADS is a list of integers"))
        .collect()
}

fn bench_case(c: &mut Criterion, name: &str, case: &Case) {
    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Elements(case.gates.len() as u64));
    for threads in threads() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let (_, final_terms) = pool.install(|| adapter::run(case, threads));
        println!("{name} threads {threads} final terms {final_terms}");
        group.bench_function(BenchmarkId::from_parameter(threads), |bench| {
            bench.iter_custom(|iterations| {
                (0..iterations)
                    .map(|_| pool.install(|| adapter::run(case, threads)).0)
                    .sum()
            })
        });
    }
    group.finish();
}

fn benches(c: &mut Criterion) {
    bench_case(c, "engine/merge_65536", &closed_set(8, 32));
    bench_case(c, "engine/merge_1048576", &closed_set(10, 32));
    bench_case(c, "engine/ising_6", &ising(6));
}

criterion_group! {
    name = series;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(5))
        .sample_size(10)
        .without_plots();
    targets = benches
}
criterion_main!(series);
