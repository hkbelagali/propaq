//! Benchmarks of the engine for each kind of gate, key, and policy.
//!
//! Every benchmark uses one thread.

use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use propaq_core::algebra::kind::BasisKind;
use propaq_core::policy::noise_resolver::ResolvedNoise;
use propaq_core::policy::truncation::ResolvedConfig;
use propaq_propagation::{run, Gate, Inputs, NoHook, Options, Output};

#[path = "../tests/common/mod.rs"]
mod common;

use common::{gate, Pauli, Random};

/// Returns a key with one label on each of the given units.
fn on(units: &[usize], label: u64, words: usize) -> Vec<u64> {
    let mut key = vec![0; words];
    for unit in units {
        key[unit / 32] |= label << (2 * (unit % 32));
    }
    key
}

/// Kicked Ising layers on a chain of `n_units` units with a periodic boundary.
fn kicked_chain(n_units: usize, words: usize, steps: usize, zz_angle: f64) -> Vec<Vec<Gate>> {
    let mut layer: Vec<_> = (0..n_units)
        .map(|unit| gate(on(&[unit], 1, words), 0.6))
        .collect();
    layer.extend(
        (0..n_units).map(|unit| gate(on(&[unit, (unit + 1) % n_units], 2, words), zz_angle)),
    );
    vec![layer; steps]
}

struct Setup {
    algebra: Pauli,
    n_units: usize,
    keys: Vec<u64>,
    layers: Vec<Vec<Gate>>,
    noise: Option<ResolvedNoise>,
    truncation: ResolvedConfig,
}

impl Setup {
    /// A chain with Z on the central unit and a coefficient limit.
    fn chain(n_units: usize, steps: usize, zz_angle: f64, limit: f64) -> Self {
        let words = n_units.div_ceil(32).next_power_of_two();
        Self {
            algebra: Pauli::new(words),
            n_units,
            keys: on(&[n_units / 2], 2, words),
            layers: kicked_chain(n_units, words, steps, zz_angle),
            noise: None,
            truncation: ResolvedConfig {
                coefficient: Some(limit),
                ..ResolvedConfig::default()
            },
        }
    }

    fn run(&self) -> Output<f64> {
        let rows = self.keys.len() / self.algebra.words;
        run(
            Inputs {
                algebra: &self.algebra,
                kind: BasisKind::Pauli,
                n_units: self.n_units,
                keys: &self.keys,
                coeffs: vec![1.0; rows],
                layers: &self.layers,
                noise: self.noise.as_ref(),
                truncation: &self.truncation,
                options: Options {
                    state: Some(&[0]),
                    ..Options::default()
                },
            },
            &mut NoHook,
        )
        .unwrap()
    }
}

/// Measures a run. The throughput is the number of terms that the gates read.
fn bench_setup(c: &mut Criterion, group: &str, label: impl ToString, setup: &Setup) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let mut group = c.benchmark_group(group);
    let visited = pool.install(|| setup.run()).visited;
    group.throughput(Throughput::Elements(visited as u64));
    group.bench_function(BenchmarkId::from_parameter(label.to_string()), |bench| {
        bench.iter(|| pool.install(|| setup.run()))
    });
    group.finish();
}

/// The same circuit with a larger register, so only the key width changes.
fn key_width(c: &mut Criterion) {
    for n_units in [32, 64, 128, 256] {
        let setup = Setup::chain(n_units, 8, 0.5, 1e-5);
        bench_setup(c, "kernels/key_words", setup.algebra.words, &setup);
    }
}

/// Binary rotations against the general action of the same gates.
fn gate_path(c: &mut Criterion) {
    let mut setup = Setup::chain(64, 8, 0.5, 1e-5);
    bench_setup(c, "kernels/action", "binary", &setup);
    setup.algebra.binary = false;
    bench_setup(c, "kernels/action", "general", &setup);
}

/// Clifford gates in the deferred frame against the same gates on the terms.
fn clifford_frame(c: &mut Criterion) {
    let mut setup = Setup::chain(64, 8, std::f64::consts::FRAC_PI_2, 1e-5);
    bench_setup(c, "kernels/clifford", "terms", &setup);
    setup.algebra.frame = true;
    bench_setup(c, "kernels/clifford", "frame", &setup);
}

/// The cost of each policy on one circuit.
fn policies(c: &mut Criterion) {
    let mut setup = Setup::chain(64, 8, 0.5, 1e-5);
    bench_setup(c, "kernels/policy", "coefficient", &setup);
    setup.truncation.weight = Some(8);
    bench_setup(c, "kernels/policy", "coefficient_weight", &setup);
    setup.truncation.weight = None;
    setup.noise = Some(ResolvedNoise::UniformRate(0.01));
    bench_setup(c, "kernels/policy", "coefficient_noise", &setup);
}

/// The distribution of an observable with many terms and one gate.
fn load(c: &mut Criterion) {
    let mut random = Random(3);
    for rows in [1usize << 12, 1 << 16, 1 << 20] {
        let mut setup = Setup::chain(64, 1, 0.5, 0.0);
        setup.layers = vec![vec![setup.layers[0][0].clone()]];
        setup.keys = (0..2 * rows).map(|_| random.next()).collect();
        bench_setup(c, "kernels/load", rows, &setup);
    }
}

criterion_group! {
    name = kernels;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3))
        .sample_size(10)
        .without_plots();
    targets = key_width, gate_path, clifford_frame, policies, load
}
criterion_main!(kernels);
