//! Benchmarks of the surrogate build and the evaluation of its model.

use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num_complex::Complex64;
use propaq_core::algebra::kind::BasisKind;
use propaq_core::algebra::scalar::Scalar;
use propaq_core::policy::truncation::ResolvedConfig;
use propaq_propagation::{Angle, Gate};
use propaq_surrogate::build::{build, BuildInputs, BuildOutput};

#[path = "../../propagation/tests/common/mod.rs"]
mod common;

use common::{gate, Pauli};

const UNITS: usize = 32;

/// Kicked Ising layers on a chain. All X angles share one parameter, and all
/// ZZ angles share another.
fn layers(steps: usize) -> Vec<Vec<Gate>> {
    let symbolic = |generator, parameter| Gate {
        angle: Angle::Symbol(Scalar::parameter(parameter)),
        ..gate(vec![generator], 0.0)
    };
    let mut layer: Vec<_> = (0..UNITS)
        .map(|unit| symbolic(1 << (2 * unit), 0))
        .collect();
    layer.extend((1..UNITS).map(|unit| symbolic(2 << (2 * unit) | 2 << (2 * unit - 2), 1)));
    vec![layer; steps]
}

fn chain(steps: usize) -> BuildOutput {
    build(BuildInputs {
        algebra: &Pauli::new(1),
        kind: BasisKind::Pauli,
        n_units: UNITS,
        keys: &[2 << UNITS],
        coeffs: &[Complex64::new(1.0, 0.0)],
        layers: &layers(steps),
        noise: None,
        cfg: &ResolvedConfig {
            weight: Some(5),
            ..ResolvedConfig::default()
        },
        initial_state: &[0],
        n_params: 2,
        record: false,
        progress: None,
    })
    .unwrap()
}

fn benches(c: &mut Criterion) {
    let mut group = c.benchmark_group("surrogate/build");
    for steps in [3, 4, 5] {
        group.bench_function(BenchmarkId::from_parameter(steps), |bench| {
            bench.iter(|| chain(steps))
        });
    }
    group.finish();

    let mut group = c.benchmark_group("surrogate/evaluate");
    for steps in [3, 4, 5] {
        let model = chain(steps).model;
        group.throughput(Throughput::Elements(model.n_nodes() as u64));
        group.bench_function(BenchmarkId::from_parameter(steps), |bench| {
            bench.iter(|| model.evaluate(vec![0.3, 0.2]).unwrap())
        });
    }
    group.finish();
}

criterion_group! {
    name = surrogate;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3))
        .sample_size(10)
        .without_plots();
    targets = benches
}
criterion_main!(surrogate);
