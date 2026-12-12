use std::time::Duration;

use criterion::{black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion};
use propaq_core::algebra::bitset::Bitset;
use propaq_core::storage::terms::{TermBasis, TermSum};
use propaq_python::builtin::pauli::string::{PauliCodec, PauliString};
use propaq_python::builtin::pauli::termsum::PauliTermSum;

fn make_pauli(x: u64, z: u64, n: usize) -> PauliString {
    let xb = Bitset::from_le_bytes(&x.to_le_bytes());
    let zb = Bitset::from_le_bytes(&z.to_le_bytes());
    let weight = (&xb | &zb).count_ones();
    PauliString {
        x: xb,
        z: zb,
        n_qubits: n,
        weight,
    }
}

fn build_termsum(n_terms: usize, n_qubits: usize) -> PauliTermSum {
    let stride = PauliCodec::stride_words(n_qubits);
    let mut inner = TermSum::<f64>::new(n_qubits, stride).expect("bench stride is small");
    for i in 0..n_terms {
        let x = 1u64 << (i % n_qubits);
        let z = 1u64 << ((i + 1) % n_qubits);
        let term = make_pauli(x, z ^ x, n_qubits);
        let mut gx = vec![0u64; stride];
        let mut gz = vec![0u64; stride];
        PauliCodec::term_into_planes(&term, n_qubits, [&mut gx, &mut gz]);
        inner.push([&gx, &gz], 1.0 / (i + 1) as f64);
    }
    PauliTermSum::from_store(inner)
}

fn bench_termsum_add(c: &mut Criterion) {
    let mut group = c.benchmark_group("PauliTermSum/add");
    let n_qubits = 64;
    for n_terms in [10usize, 100, 1000] {
        let term = make_pauli(1, 2, n_qubits);
        group.bench_with_input(
            BenchmarkId::from_parameter(n_terms),
            &n_terms,
            |bench, &n| {
                bench.iter_batched(
                    || build_termsum(n, n_qubits),
                    |mut ts| {
                        ts.add(black_box(term.clone()), black_box(0.5)).unwrap();
                        black_box(ts)
                    },
                    BatchSize::SmallInput,
                )
            },
        );
    }
    group.finish();
}

fn bench_termsum_merge(c: &mut Criterion) {
    let mut group = c.benchmark_group("PauliTermSum/merge");
    let n_qubits = 64;
    for n_terms in [10usize, 100, 1000] {
        group.bench_with_input(
            BenchmarkId::from_parameter(n_terms),
            &n_terms,
            |bench, &n| {
                bench.iter_batched(
                    || (build_termsum(n, n_qubits), build_termsum(n, n_qubits)),
                    |(mut ts1, ts2)| {
                        ts1.merge(black_box(&ts2))
                            .expect("benchmark sums have the same basis and dtype");
                        black_box(ts1)
                    },
                    BatchSize::SmallInput,
                )
            },
        );
    }
    group.finish();
}

fn bench_termsum_norm_squared(c: &mut Criterion) {
    let mut group = c.benchmark_group("PauliTermSum/norm_squared");
    let n_qubits = 64;
    for n_terms in [10usize, 100, 1000] {
        let ts = build_termsum(n_terms, n_qubits);
        group.bench_with_input(
            BenchmarkId::from_parameter(n_terms),
            &n_terms,
            |bench, _| bench.iter(|| black_box(ts.norm_squared())),
        );
    }
    group.finish();
}

fn ci_config() -> Criterion {
    Criterion::default()
        .warm_up_time(Duration::from_millis(300))
        .measurement_time(Duration::from_secs(1))
        .sample_size(10)
        .without_plots()
}

criterion_group! {
    name = benches;
    config = ci_config();
    targets =
        bench_termsum_add,
        bench_termsum_merge,
        bench_termsum_norm_squared,
}
criterion_main!(benches);
