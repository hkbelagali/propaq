//! Comparison of the engine with a dictionary and with dense matrices.

mod common;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use common::*;
use num_complex::Complex64;
use propaq_core::algebra::kind::BasisKind;
use propaq_core::algebra::scalar::Scalar;
use propaq_core::engine::progress::Progress;
use propaq_core::error::{Error, Result};
use propaq_core::policy::noise::KeyedFactors;
use propaq_core::policy::noise_resolver::ResolvedNoise;
use propaq_core::policy::term_kernel::{Depends, NoiseKernel, TermView, TruncationKernel};
use propaq_core::policy::truncation::ResolvedConfig;
use propaq_propagation::*;

struct Case {
    algebra: Pauli,
    units: usize,
    layers: Vec<Vec<Gate>>,
    noise: Option<ResolvedNoise>,
    limits: ResolvedConfig,
}

impl Case {
    fn new(words: usize, units: usize, layers: usize) -> Self {
        Self {
            algebra: Pauli::new(words),
            units,
            layers: random_layers(7, words, units, layers),
            noise: None,
            limits: ResolvedConfig::default(),
        }
    }

    /// Two terms on the last units, and a repeated key.
    fn observable(&self) -> Vec<(Vec<u64>, f64)> {
        let key = |unit: usize, label: u64| {
            let mut key = vec![0; self.algebra.words];
            key[unit / 32] = label << (2 * (unit % 32));
            key
        };
        let last = self.units - 1;
        vec![
            (key(last, 2), 0.75),
            (key(0, 3), -0.5),
            (key(last, 2), 0.25),
        ]
    }

    fn run<C: Coeff + TestCoeff>(&self, threads: usize) -> Output<C> {
        self.try_run(threads, &mut NoHook).unwrap()
    }

    fn try_run<C: Coeff + TestCoeff, H: Hook<C> + Send>(
        &self,
        threads: usize,
        hook: &mut H,
    ) -> Result<Output<C>> {
        let (keys, coeffs): (Vec<_>, Vec<_>) = self.observable().into_iter().unzip();
        let state = vec![0b1011; self.algebra.words];
        let is_real = !matches!(self.noise, Some(ResolvedNoise::BasisAction(_)));
        let inputs = Inputs {
            algebra: &self.algebra,
            kind: BasisKind::Pauli,
            n_units: self.units,
            keys: &keys.concat(),
            coeffs: coeffs.into_iter().map(C::of).collect(),
            layers: &self.layers,
            noise: self.noise.as_ref(),
            truncation: &self.limits,
            options: Options {
                collect_counts: true,
                return_terms: true,
                state: is_real.then_some(&state),
                // The runs with four threads test that this has no other effect.
                measure_load: threads == 4,
                progress: None,
            },
        };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build().unwrap().install(|| run(inputs, hook))
    }

    /// Follows the behavior rules literally. Returns the terms and the counts.
    fn reference(&self) -> (Terms, Vec<usize>) {
        let mut terms = Terms::new();
        for (key, coeff) in self.observable() {
            *terms.entry(key).or_default() += coeff;
        }
        self.limit(&mut terms, 0);
        let mut counts = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            if let Some(noise) = &self.noise {
                terms = self.damp(noise, terms, index as u32);
            }
            self.limit(&mut terms, index as u32);
            for gate in layer {
                let action = Action::Gate {
                    generator: &gate.generator,
                    phase: gate.phase,
                    angle: &gate.angle,
                };
                terms = reference_action(&self.algebra, action, &terms);
                self.limit(&mut terms, index as u32);
                counts.push(terms.len());
            }
        }
        (terms, counts)
    }

    fn limit(&self, terms: &mut Terms, layer: u32) {
        terms.retain(|_, c| *c != Complex64::default());
        if terms.len() < self.limits.min_terms.unwrap_or(0) {
            return;
        }
        let context =
            propaq_core::policy::term_kernel::LayerContext::new(layer, self.layers.len() as u32);
        terms.retain(|key, coeff| {
            self.limits.weight.is_none_or(|limit| weight(key) <= limit)
                && self
                    .limits
                    .coefficient
                    .is_none_or(|limit| coeff.norm() >= limit)
                && (!self.algebra.keep_even || keeps(key))
                && self.limits.compiled.as_ref().is_none_or(|kernel| {
                    let view = TermView {
                        basis_kind: BasisKind::Pauli,
                        words: key,
                        n_units: self.units,
                        weight: weight(key),
                        layer: context,
                    };
                    kernel.keep(view, coeff.norm()).unwrap()
                })
        });
    }

    fn damp(&self, noise: &ResolvedNoise, mut terms: Terms, layer: u32) -> Terms {
        if let ResolvedNoise::BasisAction(strength) = noise {
            let strength = *strength;
            return reference_action(&self.algebra, Action::Noise { strength, layer }, &terms);
        }
        for (key, coeff) in &mut terms {
            let weight = weight(key);
            *coeff *= match noise {
                ResolvedNoise::UniformRate(rate) => (-rate * f64::from(weight)).exp(),
                ResolvedNoise::WeightTable(table) | ResolvedNoise::CompiledWeightTable(table) => {
                    table[weight as usize]
                }
                ResolvedNoise::WeightCallback(callback) => callback(weight).unwrap(),
                ResolvedNoise::TermCallback(callback) => callback(key, weight).unwrap(),
                ResolvedNoise::LayeredWeightTable(kernel) | ResolvedNoise::TermKernel(kernel) => {
                    let context = propaq_core::policy::term_kernel::LayerContext::new(
                        layer,
                        self.layers.len() as u32,
                    );
                    let view = TermView {
                        basis_kind: BasisKind::Pauli,
                        words: key,
                        n_units: self.units,
                        weight,
                        layer: context,
                    };
                    kernel.factor(view).unwrap()
                }
                ResolvedNoise::KeyTable(factors) => {
                    factors.table_for(layer as usize).get(noise_key(key))
                }
                ResolvedNoise::BasisAction(_) => unreachable!("handled above"),
            };
        }
        terms
    }

    /// Compares all thread counts with each other and with the reference.
    /// Returns the final number of terms.
    fn check<C: Coeff + TestCoeff>(&self, tolerance: f64) -> usize {
        let (terms, counts) = self.reference();
        let first = self.run::<C>(1);
        assert_eq!(first.n_terms, counts);
        assert_eq!(
            (first.coeffs.len(), first.terms),
            (terms.len(), terms.len())
        );
        for (key, coeff) in first.keys.chunks(self.algebra.words).zip(&first.coeffs) {
            let error = (coeff.numeric().unwrap() - terms[key]).norm();
            assert!(error < tolerance, "error {error} for {key:?}");
        }
        for threads in [2, 4] {
            let other = self.run::<C>(threads);
            assert_eq!(other.keys, first.keys);
            assert_eq!(other.n_terms, first.n_terms);
            let bits = |o: &Output<C>| -> Vec<_> {
                let values = o.coeffs.iter().map(|c| c.numeric().unwrap());
                values.map(|c| (c.re.to_bits(), c.im.to_bits())).collect()
            };
            assert_eq!(bits(&other), bits(&first));
            assert_eq!(
                other.expectation_value.map(f64::to_bits),
                first.expectation_value.map(f64::to_bits)
            );
        }
        terms.len()
    }
}

/// Conversion of the test coefficients.
trait TestCoeff {
    fn of(value: f64) -> Self;
}
impl TestCoeff for f64 {
    fn of(value: f64) -> Self {
        value
    }
}
impl TestCoeff for f32 {
    fn of(value: f64) -> Self {
        value as f32
    }
}
impl TestCoeff for Complex64 {
    fn of(value: f64) -> Self {
        Complex64::new(value, 0.0)
    }
}

#[test]
fn rotations_match_the_reference_for_every_width() {
    for words in [1, 2, 4, 8, 16, 32, 64] {
        let case = Case::new(words, 6, 3);
        assert!(case.check::<f64>(1e-12) > 100);
        case.check::<Complex64>(1e-12);
    }
    // The terms use units in all words.
    for (words, units) in [(4, 65), (64, 2048)] {
        let mut case = Case::new(words, units, 1);
        case.limits.coefficient = Some(1e-3);
        case.check::<f64>(1e-12);
    }
}

#[test]
fn gates_that_change_few_terms_match_the_reference() {
    let mut case = Case::new(2, 40, 8);
    // Local gates change few terms, and wide gates change about one half.
    let local = random_layers(9, 2, 40, 1).concat();
    let wide: Vec<Gate> = local
        .chunks(20)
        .map(|gates| {
            let mut gate = gates[0].clone();
            for other in &gates[1..] {
                for (word, other) in gate.generator.iter_mut().zip(&other.generator) {
                    *word ^= other;
                }
            }
            gate
        })
        .collect();
    let layer = wide.iter().cycle().take(40).cloned().collect();
    case.layers.insert(4, layer);
    case.limits.coefficient = Some(1e-3);
    assert!(case.check::<f64>(1e-12) > 1000);
}

#[test]
fn blocks_with_mixed_phases_match_the_reference() {
    let mut case = Case::new(2, 40, 6);
    case.algebra.phases = true;
    // A gate with a phase uses the general action. The blocks of 16 gates have
    // no such gate, some of them, or only such gates.
    for (index, gate) in case.layers.iter_mut().flatten().enumerate() {
        let is_mixed = (48..112).contains(&index) && index % 5 == 0;
        if is_mixed || (160..176).contains(&index) {
            gate.phase = Complex64::new(-1.0, 0.0);
        }
    }
    case.limits.coefficient = Some(1e-3);
    assert!(case.check::<f64>(1e-12) > 1000);
}

#[test]
fn many_partitions_match_the_reference() {
    let mut case = Case::new(1, 10, 6);
    case.limits.coefficient = Some(1e-5);
    assert!(case.check::<f64>(1e-12) > 50_000);
}

#[test]
fn a_run_can_measure_the_load_of_each_thread() {
    let mut case = Case::new(1, 10, 8);
    case.limits.min_terms = Some(10);
    let output = case.run::<f64>(4);
    let load = output.load.unwrap();
    for (phase, wall) in [
        (&load.scatter, output.times.scatter),
        (&load.gather, output.times.gather + output.times.truncation),
    ] {
        let total: f64 = phase.busy.iter().sum();
        assert_eq!(phase.busy.len(), 4);
        assert!(total > 0.0 && (phase.mean * 4.0 - total).abs() < 1e-9 * total);
        assert!(phase.mean <= phase.largest && phase.largest <= total);
        assert!(phase.largest <= wall);
    }
    assert_eq!(load.last.terms, output.terms);
    // Each gate reads the terms that the previous gate left.
    let before = &output.n_terms[..output.n_terms.len() - 1];
    assert_eq!(output.visited, 2 + before.iter().sum::<usize>());
    assert_eq!(load.peak.terms, *output.n_terms.iter().max().unwrap());
    assert!(load.peak.partitions > 1 && load.peak.mean() <= load.peak.largest as f64);
    assert_eq!(case.run::<f64>(2).load, None);
}

/// A hook that reads the operator in one mode and not in the other mode.
struct Reader {
    reads: bool,
    sizes: Vec<usize>,
}

impl Hook<f64> for Reader {
    fn reads_operator(&self) -> bool {
        self.reads
    }
    fn after_gate(&mut self, record: &GateRecord, operator: &mut dyn Operator<f64>) -> Result<()> {
        assert_eq!(operator.len(), record.terms);
        self.sizes.push(operator.len());
        if self.reads {
            operator.for_each(&mut |_, _| Ok(()))?;
        }
        Ok(())
    }
}

#[test]
fn combined_passes_give_the_same_coefficients_as_separate_passes() {
    // The operator grows through several partition counts and shrinks again.
    let mut case = Case::new(1, 10, 6);
    case.limits.coefficient = Some(1e-5);
    let mut clifford = Case::new(1, 8, 40);
    clifford.algebra.frame = true;
    for case in [case, with_clifford_gates(clifford)] {
        for threads in [1, 3] {
            let [separate, combined] = [true, false].map(|reads| {
                let sizes = Vec::new();
                let mut hook = Reader { reads, sizes };
                let output = case.try_run::<f64, _>(threads, &mut hook).unwrap();
                assert_eq!(hook.sizes, output.n_terms);
                output
            });
            assert_eq!(separate.times.combined, 0.0);
            assert!(combined.times.combined > 0.0);
            // The partition count can change one gate later, so the order of the
            // rows can differ.
            let terms = |output: &Output<f64>| -> BTreeMap<u64, u64> {
                let bits = output.coeffs.iter().map(|coeff| coeff.to_bits());
                output.keys.iter().copied().zip(bits).collect()
            };
            assert_eq!(terms(&separate), terms(&combined));
            assert_eq!(separate.visited, combined.visited);
            assert_eq!(separate.n_terms, combined.n_terms);
        }
    }
}

#[test]
fn a_hook_cannot_read_an_operator_that_it_did_not_ask_for() {
    struct Wrong;
    impl Hook<f64> for Wrong {
        fn reads_operator(&self) -> bool {
            false
        }
        fn after_gate(&mut self, _: &GateRecord, operator: &mut dyn Operator<f64>) -> Result<()> {
            operator.for_each(&mut |_, _| Ok(()))
        }
    }
    let error = Case::new(1, 6, 2).try_run(2, &mut Wrong).err().unwrap();
    assert!(error.to_string().contains("reads_operator"), "{error}");
}

#[test]
fn a_run_that_shrinks_joins_its_partitions() {
    let mut case = Case::new(1, 8, 8);
    let inverse: Vec<Vec<Gate>> = case
        .layers
        .iter()
        .rev()
        .map(|layer| {
            layer
                .iter()
                .rev()
                .map(|g| {
                    let Angle::Number(angle) = g.angle else {
                        unreachable!()
                    };
                    gate(g.generator.clone(), -angle)
                })
                .collect()
        })
        .collect();
    case.layers.extend(inverse);
    case.limits.coefficient = Some(1e-13);
    let out = case.run::<f64>(4);
    assert!(*out.n_terms.iter().max().unwrap() > 20_000);
    let expected: Terms = [(vec![2 << 14], 1.0), (vec![3], -0.5)]
        .into_iter()
        .map(|(key, c)| (key, Complex64::new(c, 0.0)))
        .collect();
    for (key, coeff) in out.keys.iter().zip(&out.coeffs) {
        let want = expected.get(&vec![*key]).map_or(0.0, |c| c.re);
        assert!((coeff - want).abs() < 1e-10);
    }
}

#[test]
fn all_rotation_paths_agree() {
    let mut case = Case::new(2, 7, 3);
    case.check::<f64>(1e-12);
    case.algebra.mask = false;
    case.check::<f64>(1e-12);
    case.algebra.binary = false;
    case.limits.coefficient = Some(1e-4);
    case.check::<f64>(1e-12);
    case.limits.coefficient = None;
    case.check::<f32>(2e-6);
}

/// Factor and predicate that read the key, the weight and the layer.
struct Kernel(Depends);
impl NoiseKernel for Kernel {
    fn depends(&self) -> Depends {
        self.0
    }
    fn factor(&self, term: TermView<'_>) -> Result<f64> {
        let reads_key = self.0.contains(Depends::KEY);
        let key = if reads_key { term.words[0] & 7 } else { 0 } as f64;
        Ok(1.0 / (1.0 + 0.01 * key + 0.1 * f64::from(term.weight + term.layer.index)))
    }
}
impl TruncationKernel for Kernel {
    fn depends(&self) -> Depends {
        self.0
    }
    fn keep(&self, term: TermView<'_>, magnitude: f64) -> Result<bool> {
        let limit = 1e-3 * f64::from(term.weight) * f64::from(term.layer.index + 1);
        Ok(magnitude >= limit && term.words[0] & 0b1111 != 0b0110)
    }
}

#[test]
fn every_noise_model_matches_the_reference() {
    let kernel = || Arc::new(Kernel(Depends::KEY | Depends::LAYER));
    let table: Vec<f64> = (0..=6).map(|w| 0.9f64.powi(w)).collect();
    let keyed = KeyedFactors::try_new(vec![(0, vec![0.9, 0.8]), (2, vec![0.0])], 0.7).unwrap();
    let models = [
        ResolvedNoise::UniformRate(0.05),
        ResolvedNoise::WeightTable(table.clone()),
        ResolvedNoise::CompiledWeightTable(table),
        ResolvedNoise::WeightCallback(Arc::new(|w| Ok(1.0 / f64::from(w + 1)))),
        ResolvedNoise::LayeredWeightTable(Arc::new(Kernel(Depends::LAYER))),
        ResolvedNoise::TermKernel(kernel()),
        ResolvedNoise::TermCallback(Arc::new(|key, w| {
            Ok(0.5 + 0.1 * (key[0] % 3 + u64::from(w)) as f64 / 9.0)
        })),
        ResolvedNoise::KeyTable(keyed),
        ResolvedNoise::BasisAction(0.1),
    ];
    for model in models {
        let mut case = Case::new(1, 6, 3);
        case.noise = Some(model);
        case.check::<Complex64>(1e-12);
        case.limits.coefficient = Some(2e-3);
        case.limits.weight = Some(4);
        case.check::<Complex64>(1e-12);
    }
}

#[test]
fn a_weight_callback_runs_once_for_each_weight_in_a_layer() {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let mut case = Case::new(1, 6, 3);
    case.noise = Some(ResolvedNoise::WeightCallback(Arc::new(|_| {
        CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(0.9)
    })));
    case.run::<f64>(4);
    assert!(CALLS.load(Ordering::Relaxed) <= 3 * 7);
}

#[test]
fn every_limit_matches_the_reference() {
    let limits = |weight, coefficient, min_terms, compiled| ResolvedConfig {
        weight,
        coefficient,
        min_terms,
        compiled,
        ..ResolvedConfig::default()
    };
    let kernel = |depends| -> Option<Arc<dyn TruncationKernel>> { Some(Arc::new(Kernel(depends))) };
    let reads = Depends::KEY | Depends::LAYER | Depends::COEFFICIENT;
    for (limits, keep_even) in [
        (limits(Some(3), None, None, None), false),
        (limits(None, Some(1e-2), None, None), false),
        (limits(Some(4), Some(1e-3), Some(200), None), false),
        (limits(Some(4), Some(1e-2), Some(100), None), true),
        (limits(None, None, None, kernel(reads)), false),
        (
            limits(Some(5), None, Some(50), kernel(reads | Depends::STATE)),
            false,
        ),
        (limits(None, None, None, None), true),
    ] {
        for binary in [true, false] {
            let mut case = Case::new(1, 7, 4);
            case.limits = limits.clone();
            case.algebra.keep_even = keep_even;
            case.algebra.binary = binary;
            case.check::<f64>(1e-12);
        }
    }
}

#[test]
fn terms_at_a_limit_are_kept() {
    let mut case = Case::new(1, 1, 0);
    case.limits.coefficient = Some(0.5);
    case.limits.weight = Some(1);
    assert_eq!(case.run::<f64>(1).terms, 2);
    case.limits.weight = Some(0);
    assert_eq!(case.run::<f64>(1).terms, 0);
}

fn dense(key: u64, units: usize) -> Vec<Vec<Complex64>> {
    let size = 1usize << units;
    let mut matrix = vec![vec![Complex64::default(); size]; size];
    #[allow(clippy::needless_range_loop)] // Each column sets another row.
    for column in 0..size {
        let (mut row, mut value) = (column, Complex64::new(1.0, 0.0));
        for unit in 0..units {
            let bit = column >> unit & 1;
            let sign = if bit == 1 { -1.0 } else { 1.0 };
            match key >> (2 * unit) & 3 {
                1 => row ^= 1 << unit,
                2 => value *= sign,
                3 => {
                    row ^= 1 << unit;
                    value *= Complex64::new(0.0, sign);
                }
                _ => {}
            }
        }
        matrix[row][column] = value;
    }
    matrix
}

fn product(a: &[Vec<Complex64>], b: &[Vec<Complex64>]) -> Vec<Vec<Complex64>> {
    let entry = |i: usize, j: usize| (0..b.len()).map(|k| a[i][k] * b[k][j]).sum();
    (0..a.len())
        .map(|i| (0..a.len()).map(|j| entry(i, j)).collect())
        .collect()
}

#[test]
fn rotations_match_dense_matrices() {
    let units = 4;
    let size = 1 << units;
    let case = Case::new(1, units, 4);
    let combine = |a: &[Vec<Complex64>], x: Complex64, b: &[Vec<Complex64>], y: Complex64| {
        let entry = |i: usize, j: usize| a[i][j] * x + b[i][j] * y;
        (0..size)
            .map(|i| (0..size).map(|j| entry(i, j)).collect())
            .collect::<Vec<Vec<_>>>()
    };
    let one = Complex64::new(1.0, 0.0);
    let mut exact = vec![vec![Complex64::default(); size]; size];
    for (key, coeff) in case.observable() {
        exact = combine(&exact, one, &dense(key[0], units), one * coeff);
    }
    for gate in case.layers.iter().flatten() {
        let Angle::Number(angle) = gate.angle else {
            unreachable!()
        };
        let (sin, cos) = (angle / 2.0).sin_cos();
        let generator = dense(gate.generator[0], units);
        let rotation = |sign| {
            combine(
                &dense(0, units),
                one * cos,
                &generator,
                Complex64::new(0.0, sign * sin),
            )
        };
        exact = product(&product(&rotation(1.0), &exact), &rotation(-1.0));
    }
    let out = case.run::<f64>(4);
    let mut result = vec![vec![Complex64::default(); size]; size];
    for (key, coeff) in out.keys.iter().zip(&out.coeffs) {
        result = combine(&result, one, &dense(*key, units), one * coeff);
    }
    for (a, b) in exact.iter().flatten().zip(result.iter().flatten()) {
        assert!((a - b).norm() < 1e-12);
    }
    let state = 0b1011;
    let value = out.expectation_value.unwrap();
    assert!((exact[state][state] - value).norm() < 1e-12);
}

#[derive(Clone)]
struct Symbolic(Scalar);
impl Coeff for Symbolic {
    type Multiplier = Scalar;
    const NUMERIC: bool = false;
    fn zero() -> Self {
        Self(Scalar::real(0.0))
    }
    fn multiplier(factor: &Factor) -> Result<Scalar> {
        Ok(match factor {
            Factor::Number(value) => Scalar::constant(*value),
            Factor::Symbol(value) => value.clone(),
        })
    }
    fn times(&self, factor: &Scalar, negative: bool) -> Self {
        let value = self.0.clone() * factor.clone();
        Self(if negative { -value } else { value })
    }
    fn add_assign(&mut self, other: Self) {
        self.0 += other.0;
    }
    fn scale(&mut self, factor: f64) {
        self.0 = self.0.clone() * Scalar::real(factor);
    }
    fn magnitude(&self) -> f64 {
        self.0.bound()
    }
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
    fn numeric(&self) -> Option<Complex64> {
        None
    }
}
impl TestCoeff for Symbolic {
    fn of(value: f64) -> Self {
        Self(Scalar::real(value))
    }
}

/// Counts the calls and reads the operator with each function.
#[derive(Default)]
struct Recorder {
    gates: usize,
    noise: usize,
    finished: usize,
    passes: Vec<TruncationRecord>,
}
impl<C: Coeff> Hook<C> for Recorder {
    fn wants_truncation(&self) -> bool {
        true
    }
    fn on_truncation(&mut self, record: &TruncationRecord) -> Result<()> {
        self.passes.push(*record);
        Ok(())
    }
    fn after_gate(&mut self, record: &GateRecord, operator: &mut dyn Operator<C>) -> Result<()> {
        assert_eq!(
            (record.gate_idx, record.terms),
            (self.gates, operator.len())
        );
        self.gates += 1;
        operator.replace(&mut |all| Ok(all.to_vec()))?;
        operator.update(&|keys, coeffs| {
            assert_eq!(keys.len(), coeffs.len());
            Ok(())
        })
    }
    fn after_noise(&mut self, layer: usize, _operator: &mut dyn Operator<C>) -> Result<()> {
        assert_eq!(layer, self.noise);
        self.noise += 1;
        Ok(())
    }
    fn finish(&mut self, operator: &mut dyn Operator<C>) -> Result<()> {
        self.finished = operator.len();
        operator.retain(&|keys, _, kept| {
            kept.iter_mut()
                .zip(keys)
                .for_each(|(kept, key)| *kept = key % 2 == 0);
            Ok(())
        })
    }
}

#[test]
fn a_symbolic_run_agrees_with_a_numerical_run() {
    let mut case = Case::new(1, 4, 2);
    let numeric = case.run::<f64>(1);
    let mut parameters = Vec::new();
    for gate in case.layers.iter_mut().flatten() {
        let Angle::Number(angle) = gate.angle else {
            unreachable!()
        };
        gate.angle = Angle::Symbol(Scalar::parameter(parameters.len()));
        parameters.push(angle);
    }
    let symbolic = case.run::<Symbolic>(4);
    assert_eq!(symbolic.expectation_value, None);
    let values: Vec<Scalar> = symbolic.coeffs.iter().map(|c| c.0.clone()).collect();
    let values = Scalar::compile(&values).evaluate(&parameters).unwrap();
    let expected: std::collections::HashMap<_, _> =
        numeric.keys.iter().zip(&numeric.coeffs).collect();
    assert_eq!(values.len(), expected.len());
    for (key, value) in symbolic.keys.iter().zip(values) {
        assert!((value - expected[key]).norm() < 1e-12);
    }
    assert!(case.try_run::<f64, _>(1, &mut NoHook).is_err());
}

#[test]
fn a_hook_sees_each_step_and_consistent_records() {
    let mut case = Case::new(1, 6, 3);
    case.limits.coefficient = Some(5e-3);
    case.noise = Some(ResolvedNoise::UniformRate(0.1));
    let mut hook = Recorder::default();
    let out = case.try_run::<f64, _>(2, &mut hook).unwrap();
    assert_eq!((hook.gates, hook.noise), (18, 3));
    assert!(out.terms < hook.finished && out.keys.iter().all(|key| key % 2 == 0));
    let gates: Vec<_> = hook
        .passes
        .iter()
        .filter(|p| p.trigger == Trigger::Gate)
        .collect();
    assert_eq!(
        gates.iter().map(|p| p.terms_after).collect::<Vec<_>>(),
        out.n_terms
    );
    for pass in &hook.passes {
        assert_eq!(pass.terms_before - pass.terms_discarded, pass.terms_after);
        assert!(pass.discarded_max < 5e-3);
        assert!(pass.discarded_l1 >= pass.discarded_max);
    }
    assert!(gates.iter().any(|p| p.terms_discarded > 0));
}

#[test]
fn progress_advances_sum_to_the_number_of_gates() {
    struct Ticks(AtomicU64);
    impl Progress for Ticks {
        fn every(&self) -> usize {
            5
        }
        fn tick(&self, advance: usize, _terms: usize) {
            self.0.fetch_add(advance as u64, Ordering::Relaxed);
        }
    }
    let case = Case::new(1, 4, 3);
    let ticks = Ticks(AtomicU64::new(0));
    let out = run::<f64, _>(
        Inputs {
            algebra: &case.algebra,
            kind: BasisKind::Pauli,
            n_units: 4,
            keys: &[1],
            coeffs: vec![1.0],
            layers: &case.layers,
            noise: None,
            truncation: &case.limits,
            options: Options {
                progress: Some(&ticks),
                ..Options::default()
            },
        },
        &mut NoHook,
    )
    .unwrap();
    assert_eq!(ticks.0.into_inner(), 12);
    assert!(out.keys.is_empty() && out.n_terms.is_empty() && out.terms > 0);
}

#[test]
fn incompatible_inputs_are_errors() {
    let fails = |change: &dyn Fn(&mut Case)| {
        let mut case = Case::new(1, 3, 1);
        change(&mut case);
        assert!(case.try_run::<f64, _>(1, &mut NoHook).is_err());
    };
    fails(&|case| case.algebra.words = 128);
    fails(&|case| case.layers[0][0].generator.push(0));
    fails(&|case| case.layers[0][0].phase = Complex64::new(0.0, 1.0));
    fails(&|case| case.noise = Some(ResolvedNoise::WeightTable(vec![1.0])));
    fails(&|case| {
        case.noise = Some(ResolvedNoise::WeightCallback(Arc::new(|_| {
            Err(Error::Runtime("callback failed".into()))
        })))
    });
    // The action has complex factors, and the coefficients are real.
    fails(&|case| case.noise = Some(ResolvedNoise::BasisAction(0.1)));
    let mut case = Case::new(1, 3, 1);
    case.limits.compiled = Some(Arc::new(Kernel(Depends::NONE)));
    assert!(case.try_run::<Symbolic, _>(1, &mut NoHook).is_err());
}

/// Replaces most angles by multiples of a quarter turn.
fn with_clifford_gates(mut case: Case) -> Case {
    let mut random = Random(3);
    for gate in case.layers.iter_mut().flatten() {
        if random.below(8) != 0 {
            let quarters = random.below(9) as f64 - 4.0;
            gate.angle = Angle::Number(quarters * std::f64::consts::FRAC_PI_2);
        }
    }
    case
}

#[test]
fn the_clifford_frame_agrees_with_the_direct_method() {
    // The last case has more deferred rotations than the frame can hold.
    for (words, units, layers) in [(1, 6, 8), (2, 40, 3), (64, 2000, 1), (1, 5, 300)] {
        let mut case = with_clifford_gates(Case::new(words, units, layers));
        if layers == 300 {
            // Few other gates keep the operator small.
            for gate in case.layers.iter_mut().flatten().skip(40) {
                if quarters_of(gate).is_none() {
                    gate.angle = Angle::Number(std::f64::consts::PI);
                }
            }
        }
        let direct = case.run::<f64>(2);
        case.algebra.frame = true;
        let framed = case.run::<f64>(1);
        let map = |o: &Output<f64>| -> Terms {
            let keys = o.keys.chunks(words).map(<[u64]>::to_vec);
            let values = o.coeffs.iter().map(|&c| Complex64::new(c, 0.0));
            keys.zip(values).collect()
        };
        let (direct_terms, framed_terms) = (map(&direct), map(&framed));
        assert!(framed.terms <= direct.terms);
        for key in direct_terms.keys().chain(framed_terms.keys()) {
            let value = |terms: &Terms| terms.get(key).copied().unwrap_or_default();
            assert!((value(&direct_terms) - value(&framed_terms)).norm() < 1e-11);
        }
        let error = direct.expectation_value.unwrap() - framed.expectation_value.unwrap();
        assert!(error.abs() < 1e-11);
        let threaded = case.run::<f64>(4);
        assert_eq!(
            (threaded.keys, threaded.coeffs),
            (framed.keys, framed.coeffs)
        );
    }
}

/// Returns the angle in quarter turns if it is a multiple of one.
fn quarters_of(gate: &Gate) -> Option<f64> {
    let Angle::Number(angle) = gate.angle else {
        unreachable!()
    };
    let quarters = angle / std::f64::consts::FRAC_PI_2;
    ((quarters - quarters.round()).abs() < 1e-9).then_some(quarters)
}

#[test]
fn a_chain_of_clifford_rotations_keeps_the_term_count_in_the_frame() {
    let mut case = with_clifford_gates(Case::new(1, 6, 10));
    for gate in case.layers.iter_mut().flatten() {
        if quarters_of(gate).is_none() {
            gate.angle = Angle::Number(std::f64::consts::FRAC_PI_2);
        }
    }
    case.algebra.frame = true;
    assert_eq!(case.run::<f64>(2).n_terms, [2; 60]);
}

#[test]
fn the_frame_is_off_in_a_run_with_noise_or_limits() {
    let mut case = with_clifford_gates(Case::new(1, 5, 4));
    case.algebra.frame = true;
    case.limits.weight = Some(3);
    case.check::<f64>(1e-12);
    case.noise = Some(ResolvedNoise::UniformRate(0.1));
    case.check::<f64>(1e-12);
}
