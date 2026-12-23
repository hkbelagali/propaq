//! The generic run loop on a binary rotation specialization.
//!
//! In this toy algebra, keys are bit sets and two keys anticommute when
//! parity(key & gen) is odd, and the product is `key ^ gen` with phase i.
//! The loop is checked against a per-term dictionary reference, for `f64`
//! and for `Complex64` coefficients, with noise and a coefficient cutoff.

use std::collections::HashMap;

use num_complex::Complex64;

use propaq_core::algebra::basis::{Basis, RotationKernel};
use propaq_core::algebra::coeff::CoeffRepr;
use propaq_core::algebra::kind::BasisKind;
use propaq_core::algebra::strings::BasisString;
use propaq_core::engine::gate::RunGate;
use propaq_core::engine::partition::EmitCutoff;
use propaq_core::engine::run::{run_at_width, RunInputs};
use propaq_core::policy::noise_resolver::ResolvedNoise;

struct Toy;

impl Basis<1> for Toy {
    const BITS_PER_UNIT: usize = 2;
    const KIND: BasisKind = BasisKind::Custom;
    type GenContext = BasisString<1>;
    type Rotation = Self;

    fn generator(ctx: &Self::GenContext) -> &BasisString<1> {
        ctx
    }

    fn weight(m: &BasisString<1>, _n: usize) -> u32 {
        m.count() as u32
    }
    fn trace(_m: &BasisString<1>, _n: usize, _d: &[u64]) -> f64 {
        0.0
    }
}
impl RotationKernel<1> for Toy {
    type Context = BasisString<1>;

    fn make_signed_gen_context(gen: &BasisString<1>, sign: f64) -> Self::Context {
        assert_eq!(sign, 1.0);
        *gen
    }

    fn anticommutes(ctx: &Self::Context, m: &BasisString<1>) -> bool {
        m.parity_and(ctx)
    }
    fn fold_generator(ctx: &Self::Context) -> &BasisString<1> {
        ctx
    }

    fn product(ctx: &Self::Context, m: &BasisString<1>) -> (BasisString<1>, Complex64) {
        (*m ^ *ctx, Complex64::new(0.0, 1.0))
    }
}

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

type Setup = (Vec<(Vec<u64>, f64)>, Vec<Vec<RunGate<f64>>>);

fn setup() -> Setup {
    let mut s = 4u64;
    let mut obs: HashMap<u64, f64> = HashMap::new();
    for _ in 0..5 {
        obs.insert(
            1 + lcg(&mut s) % 255,
            (lcg(&mut s) % 100) as f64 / 50.0 - 1.0,
        );
    }
    let obs = obs.into_iter().map(|(k, c)| (vec![k], c)).collect();
    let layers = (0..3)
        .map(|_| {
            (0..4)
                .map(|i| RunGate {
                    generator_phase: num_complex::Complex64::new(1.0, 0.0),
                    qiskit_gate_idx: Some(i),
                    generator: vec![1 + lcg(&mut s) % 255],
                    angle: 0.3 + 0.1 * (lcg(&mut s) % 6) as f64,
                })
                .collect()
        })
        .collect();
    (obs, layers)
}

fn reference(
    obs: &[(Vec<u64>, f64)],
    layers: &[Vec<RunGate<f64>>],
    table: &[f64],
    min_coeff: f64,
) -> HashMap<u64, f64> {
    let mut map: HashMap<u64, f64> = obs.iter().map(|(k, c)| (k[0], *c)).collect();
    for layer in layers {
        for (k, c) in map.iter_mut() {
            *c *= table[(k.count_ones() as usize).min(table.len() - 1)];
        }
        for g in layer {
            let gen = g.generator[0];
            let (sin, cos) = g.angle.sin_cos();
            let mut next: HashMap<u64, f64> = HashMap::new();
            for (&k, &c) in &map {
                if (k & gen).count_ones() % 2 == 0 {
                    *next.entry(k).or_default() += c;
                } else {
                    *next.entry(k).or_default() += c * cos;
                    // The product phase is +i, so the sine branch has factor -sin.
                    let child = -(c * sin);
                    if child.abs() >= min_coeff {
                        *next.entry(k ^ gen).or_default() += child;
                    }
                }
            }
            map = next;
        }
    }
    map
}

fn run<C: CoeffRepr>(
    obs: &[(Vec<u64>, f64)],
    layers: &[Vec<RunGate<C>>],
    partitions: usize,
    cutoff: &EmitCutoff,
    noise: &ResolvedNoise,
) -> Vec<(Vec<u64>, C)> {
    let obs: Vec<(Vec<u64>, C)> = obs
        .iter()
        .map(|(w, c)| (w.clone(), C::from_real(*c)))
        .collect();
    run_at_width::<Toy, C, 1, u8>(&RunInputs {
        observable: &obs,
        layers,
        n_units: 8,
        partitions,
        cutoff,
        noise: Some(noise),
        collect_counts: false,
        diag_state: None,
        want_terms: true,
        log_gates: false,
        progress: None,
    })
    .unwrap()
    .terms
    .unwrap()
}

#[test]
fn f64_and_complex_loops_match_the_reference() {
    let (obs, layers) = setup();
    let table = vec![1.0, 0.95, 0.9, 0.8];
    let noise = ResolvedNoise::WeightTable(table.clone());
    let cutoff = EmitCutoff {
        min_coeff: Some(1e-3),
        ..EmitCutoff::none()
    };
    let cl: Vec<Vec<RunGate<Complex64>>> = layers
        .iter()
        .map(|l| {
            l.iter()
                .map(|g| RunGate {
                    generator_phase: num_complex::Complex64::new(1.0, 0.0),
                    qiskit_gate_idx: g.qiskit_gate_idx,
                    generator: g.generator.clone(),
                    angle: g.angle,
                })
                .collect()
        })
        .collect();
    for partitions in [1usize, 3] {
        let a = run::<f64>(&obs, &layers, partitions, &cutoff, &noise);
        let b = run::<Complex64>(&obs, &cl, partitions, &cutoff, &noise);
        let want = reference(&obs, &layers, &table, 1e-3);
        let am: HashMap<u64, f64> = a.into_iter().map(|(k, c)| (k[0], c)).collect();
        let bm: HashMap<u64, Complex64> = b.into_iter().map(|(k, c)| (k[0], c)).collect();
        // The cutoff drops tiny branches, so compare the large terms and the term set size loosely.
        for (k, v) in &want {
            if v.abs() > 1e-2 {
                assert!(
                    (am.get(k).copied().unwrap_or(0.0) - v).abs() < 5e-3,
                    "f64 {k}"
                );
                assert!(
                    (bm.get(k).copied().unwrap_or_default().re - v).abs() < 5e-3,
                    "c64 {k}"
                );
            }
        }
        for (k, c) in &am {
            assert!((bm[k].re - c).abs() < 1e-12 && bm[k].im.abs() < 1e-12);
        }
    }
}

#[test]
fn initial_truncation_uses_the_merged_live_term_count() {
    let observable = vec![(vec![3], 0.1), (vec![3], 0.1), (vec![4], 0.0)];
    let noise = ResolvedNoise::UniformRate(0.0);
    let cutoff = EmitCutoff {
        max_weight: Some(0),
        min_coeff: Some(0.5),
        min_terms: Some(2),
        ..EmitCutoff::none()
    };
    let terms = run::<f64>(&observable, &[], 1, &cutoff, &noise);
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0], (vec![3], 0.2));
    let cutoff = EmitCutoff {
        min_terms: Some(1),
        ..cutoff
    };
    assert!(run::<f64>(&observable, &[], 1, &cutoff, &noise).is_empty());
}

#[test]
fn noise_only_layers_preserve_terms_below_the_budget_floor() {
    let cutoff = EmitCutoff {
        max_weight: Some(0),
        min_terms: Some(2),
        ..EmitCutoff::none()
    };
    let terms = run::<f64>(
        &[(vec![3], 1.0)],
        &[vec![]],
        1,
        &cutoff,
        &ResolvedNoise::UniformRate(0.1),
    );
    assert_eq!(terms.len(), 1);
    assert!((terms[0].1 - (-0.2f64).exp()).abs() < 1e-14);
}

#[test]
fn compiled_and_standard_truncation_predicates_compose() {
    struct Accept;
    impl propaq_core::policy::term_kernel::TruncationKernel for Accept {
        fn keep(
            &self,
            _: propaq_core::policy::term_kernel::TermView<'_>,
            _: f64,
        ) -> propaq_core::error::Result<bool> {
            Ok(true)
        }
    }
    let cutoff = EmitCutoff {
        max_weight: Some(1),
        min_coeff: Some(0.5),
        term: Some(std::sync::Arc::new(Accept)),
        ..EmitCutoff::none()
    };
    let input = vec![(vec![1], 1.0), (vec![3], 1.0), (vec![4], 0.1)];
    let initial = run::<f64>(&input, &[], 1, &cutoff, &ResolvedNoise::UniformRate(0.0));
    assert_eq!(initial, vec![(vec![1], 1.0)]);
    let noisy = run::<f64>(
        &input,
        &[vec![]],
        1,
        &cutoff,
        &ResolvedNoise::UniformRate(1.0),
    );
    assert!(noisy.is_empty());
}
