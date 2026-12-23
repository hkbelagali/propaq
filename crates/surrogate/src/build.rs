//! Surrogate construction on the propagation engine.

use std::sync::Mutex;
use std::time::Instant;

use num_complex::Complex64;
use propaq_core::algebra::kind::BasisKind;
use propaq_core::algebra::scalar::Scalar;
use propaq_core::engine::progress::Progress;
use propaq_core::error::{Error, Result};
use propaq_core::policy::noise_resolver::ResolvedNoise;
use propaq_core::policy::truncation::ResolvedConfig;
use propaq_propagation::{
    Coeff, Factor, Gate, GateRecord as EngineGate, Hook, Inputs, KeyAlgebra, Operator, Options,
    Output,
};

use crate::model::ActionModel;
use crate::reporting::{GateRecord, MergeRecord};
use crate::scalar_policy;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// A symbolic complex coefficient.
#[derive(Clone, Default)]
pub struct Coefficient(Scalar);

impl Coeff for Coefficient {
    /// The factor and its negative. The products of all terms share them.
    type Multiplier = [Scalar; 2];
    const NUMERIC: bool = false;

    fn zero() -> Self {
        Self::default()
    }
    fn multiplier(factor: &Factor) -> Result<[Scalar; 2]> {
        let factor = match factor {
            Factor::Number(value) => Scalar::constant(*value),
            Factor::Symbol(value) => value.clone(),
        };
        Ok([factor.clone(), -factor])
    }
    fn times(&self, factor: &[Scalar; 2], negative: bool) -> Self {
        Self(factor[usize::from(negative)].clone() * self.0.clone())
    }
    fn add_assign(&mut self, other: Self) {
        self.0 = std::mem::take(&mut self.0) + other.0;
    }
    fn scale(&mut self, factor: f64) {
        self.0 = Scalar::real(factor) * std::mem::take(&mut self.0);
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

/// Inputs of a surrogate build.
#[derive(Clone, Copy)]
pub struct BuildInputs<'a> {
    /// Algebra of the basis. It must accept symbolic angles. It must not have
    /// a keep rule or a Clifford frame, because the build reads the keys and
    /// controls the truncation.
    pub algebra: &'a dyn KeyAlgebra,
    /// Basis identity.
    pub kind: BasisKind,
    /// System size.
    pub n_units: usize,
    /// Key words of the observable in row order.
    pub keys: &'a [u64],
    /// One coefficient for each key.
    pub coeffs: &'a [Complex64],
    /// Layers in Heisenberg order.
    pub layers: &'a [Vec<Gate>],
    /// Noise model.
    pub noise: Option<&'a ResolvedNoise>,
    /// Truncation settings of the build.
    pub cfg: &'a ResolvedConfig,
    /// Key words of the computational state for the expectation value.
    pub initial_state: &'a [u64],
    /// Number of symbolic circuit parameters.
    pub n_params: usize,
    /// Make the gate and truncation records, and measure the engine load.
    pub record: bool,
    /// Receiver of progress updates.
    pub progress: Option<&'a dyn Progress>,
}

/// Model and records of a surrogate build.
pub struct BuildOutput {
    /// Compiled expectation value.
    pub model: ActionModel,
    /// One record for each gate, if the build makes records.
    pub gates: Vec<GateRecord>,
    /// One record for each truncation pass, if the build makes records.
    pub merges: Vec<MergeRecord>,
    /// Times and sizes that the engine reports. It has no terms.
    pub engine: Output<Coefficient>,
}

/// Position of a truncation pass in the circuit.
#[derive(Clone, Copy)]
struct Position {
    gate_idx: usize,
    layer_idx: usize,
    source_idx: Option<usize>,
    trigger: &'static str,
}

/// Applies the truncation of the build and collects its results.
struct BuildHook<'a> {
    inputs: BuildInputs<'a>,
    /// Index of the next gate.
    next_gate: usize,
    /// Gates since the last progress update.
    unreported: usize,
    /// Monomials after the last pass. It is zero if nothing reads it.
    monomials: u128,
    gates: Vec<GateRecord>,
    merges: Vec<MergeRecord>,
    /// Coefficients at the end, multiplied by the overlaps.
    readout: Vec<Scalar>,
}

fn scalars(coefficients: &[Coefficient]) -> Vec<Scalar> {
    coefficients.iter().map(|c| c.0.clone()).collect()
}

impl BuildHook<'_> {
    fn count_monomials(&self, operator: &mut dyn Operator<Coefficient>) -> Result<u128> {
        if !self.inputs.record && self.inputs.progress.is_none() {
            return Ok(0);
        }
        let total = Mutex::new(0u128);
        // The function changes no coefficient. It gives a parallel read.
        operator.update(&|_, coefficients| {
            let count = scalar_policy::monomials(&scalars(coefficients));
            let mut total = total
                .lock()
                .map_err(|_| Error::Runtime("a worker stopped during a count".into()))?;
            *total = total.saturating_add(count);
            Ok(())
        })?;
        total
            .into_inner()
            .map_err(|_| Error::Runtime("a worker stopped during a count".into()))
    }

    /// Changes the coefficients and removes terms as the settings specify.
    fn truncate(
        &mut self,
        position: Position,
        operator: &mut dyn Operator<Coefficient>,
    ) -> Result<()> {
        let BuildInputs { algebra, cfg, .. } = self.inputs;
        let terms_before = operator.len();
        let monomials_before = self.count_monomials(operator)?;
        let start = Instant::now();
        let lossy = terms_before >= cfg.min_terms.unwrap_or(0);
        let frequency = cfg.frequency.filter(|_| lossy);
        let rewrites = cfg.simplify || frequency.is_some();
        if rewrites {
            operator.replace(&mut |coefficients| {
                let values = scalars(coefficients);
                let values = match frequency {
                    Some(frequency) => scalar_policy::truncate(&values, frequency),
                    None => scalar_policy::simplify(&values),
                };
                Ok(values.into_iter().map(Coefficient).collect())
            })?;
        }
        let weight = cfg.weight.filter(|_| lossy);
        let coefficient = cfg.coefficient.filter(|_| lossy);
        let removes = rewrites || weight.is_some() || coefficient.is_some();
        if removes {
            operator.retain(&|keys, coefficients, keep| {
                if let Some(limit) = weight {
                    let mut weights = vec![0; keep.len()];
                    algebra.weights(keys, &mut weights)?;
                    for (keep, weight) in keep.iter_mut().zip(weights) {
                        *keep = weight <= limit;
                    }
                }
                for (keep, value) in keep.iter_mut().zip(coefficients) {
                    *keep &= !Coeff::is_zero(value)
                        && coefficient.is_none_or(|limit| Coeff::magnitude(value) >= limit);
                }
                Ok(())
            })?;
        }
        self.monomials = if removes {
            self.count_monomials(operator)?
        } else {
            monomials_before
        };
        if self.inputs.record {
            self.merges.push(MergeRecord {
                gate_idx: position.gate_idx,
                layer_idx: position.layer_idx,
                qiskit_gate_idx: position.source_idx,
                trigger: position.trigger,
                terms_before,
                terms_after: operator.len(),
                monomials_before,
                monomials_after: self.monomials,
                frequency: cfg.frequency,
                weight: cfg.weight,
                coefficient: cfg.coefficient,
                elapsed_ms: start.elapsed().as_secs_f64() * 1e3,
            });
        }
        Ok(())
    }

    /// Reports the gates since the last update, if there are any.
    fn report(&mut self, terms: usize) {
        if let Some(progress) = self.inputs.progress.filter(|_| self.unreported > 0) {
            progress.tick_surrogate(self.unreported, terms, self.monomials);
            self.unreported = 0;
        }
    }
}

impl Hook<Coefficient> for BuildHook<'_> {
    fn after_gate(
        &mut self,
        gate: &EngineGate,
        operator: &mut dyn Operator<Coefficient>,
    ) -> Result<()> {
        let position = Position {
            gate_idx: gate.gate_idx,
            layer_idx: gate.layer_idx,
            source_idx: gate.source_idx,
            trigger: "emit",
        };
        self.truncate(position, operator)?;
        if self.inputs.record {
            self.gates.push(GateRecord {
                gate_idx: gate.gate_idx,
                layer_idx: gate.layer_idx,
                qiskit_gate_idx: gate.source_idx,
                terms: operator.len(),
                monomials: self.monomials,
                ms_per_gate: gate.seconds * 1e3,
            });
        }
        self.next_gate = gate.gate_idx + 1;
        self.unreported += 1;
        if let Some(progress) = self.inputs.progress {
            if self.unreported >= progress.every() {
                self.report(operator.len());
            }
        }
        Ok(())
    }

    fn after_noise(
        &mut self,
        layer_idx: usize,
        operator: &mut dyn Operator<Coefficient>,
    ) -> Result<()> {
        let position = Position {
            gate_idx: self.next_gate,
            layer_idx,
            source_idx: None,
            trigger: "noise",
        };
        self.truncate(position, operator)
    }

    fn finish(&mut self, operator: &mut dyn Operator<Coefficient>) -> Result<()> {
        self.report(operator.len());
        let BuildInputs {
            algebra,
            initial_state,
            ..
        } = self.inputs;
        let readout = &mut self.readout;
        operator.for_each(&mut |keys, coefficients| {
            let mut overlaps = vec![ZERO; coefficients.len()];
            algebra.overlaps(initial_state, keys, &mut overlaps)?;
            for (overlap, value) in overlaps.into_iter().zip(coefficients) {
                if overlap != ZERO && !value.0.is_zero() {
                    readout.push(Scalar::constant(overlap) * value.0.clone());
                }
            }
            Ok(())
        })
    }
}

/// Builds a surrogate in the Rayon pool of the caller.
///
/// The model holds only a compiled scalar program and does not need the basis.
///
/// # Errors
///
/// Returns an error if the settings need a function that the basis does not
/// have, or if the engine stops with an error.
pub fn build(inputs: BuildInputs<'_>) -> Result<BuildOutput> {
    let caps = inputs.algebra.caps();
    let refuse = |message: &str| Err(Error::Value(message.into()));
    if inputs.cfg.compiled.is_some() {
        return refuse("compiled truncation predicates require numerical coefficients");
    }
    if caps.keep || caps.clifford_frame {
        return refuse("a surrogate build does not accept a keep rule or a Clifford frame");
    }
    if inputs.cfg.weight.is_some() && !caps.weight {
        return refuse("the truncation needs a weight, and the basis has none");
    }
    if !caps.overlap {
        return refuse("the basis has no overlap with a computational state");
    }
    let mut hook = BuildHook {
        inputs,
        next_gate: 0,
        unreported: 0,
        monomials: 0,
        gates: Vec::new(),
        merges: Vec::new(),
        readout: Vec::new(),
    };
    let engine = propaq_propagation::run(
        Inputs {
            algebra: inputs.algebra,
            kind: inputs.kind,
            n_units: inputs.n_units,
            keys: inputs.keys,
            coeffs: inputs
                .coeffs
                .iter()
                .map(|value| Coefficient(Scalar::constant(*value)))
                .collect(),
            layers: inputs.layers,
            noise: inputs.noise,
            // The hook applies the limits.
            truncation: &ResolvedConfig::default(),
            options: Options {
                measure_load: inputs.record,
                ..Options::default()
            },
        },
        &mut hook,
    )?;
    let n_terms = hook.readout.len();
    let expression = hook
        .readout
        .into_iter()
        .fold(Scalar::default(), |total, value| total + value);
    let expression = scalar_policy::simplify(&[expression])
        .pop()
        .unwrap_or_default();
    Ok(BuildOutput {
        model: ActionModel::from_readout(expression, inputs.n_params, n_terms),
        gates: hook.gates,
        merges: hook.merges,
        engine,
    })
}
