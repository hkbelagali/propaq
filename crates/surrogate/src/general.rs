//! General complex action surrogates on the shared propagation engine.

use std::io::{Read, Write};
use std::sync::{Arc, Mutex};

use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use num_complex::Complex64;
use propaq_core::algebra::basis::Basis;
use propaq_core::algebra::coeff::CoeffRepr;
use propaq_core::algebra::compiled::{CompiledBasis, RuntimeBasis};
use propaq_core::algebra::scalar::{Instruction, Program, Scalar};
use propaq_core::engine::distributed::PartitionedTermSum;
use propaq_core::engine::partition::EmitCutoff;
use propaq_core::engine::progress::Progress;
use propaq_core::engine::run::{hooked_runner_for, GateCtx, GateHook, RunGate, RunInputs};
use propaq_core::error::{Error, Result};
use propaq_core::policy::truncation::ResolvedConfig;
use propaq_core::storage::operator_index::Pos;
use rayon::prelude::*;

use crate::build::{GateRecord, MergeRecord};
use crate::symcoeff::GateParam;

/// A symbolic complex coefficient used by general-action propagation.
#[derive(Clone, Default)]
pub struct Coefficient(Scalar);

impl CoeffRepr for Coefficient {
    const SUPPORTS_COMPLEX: bool = true;
    const SYMBOLIC_ACTION: bool = true;
    type GateParam = GateParam;
    fn from_real(c: f64) -> Self {
        Self(Scalar::real(c))
    }
    fn add_assign(&mut self, rhs: Self) {
        self.0 = self.0.clone() + rhs.0;
    }
    fn apply_rotation(&mut self, _: &GateParam, _: Complex64) -> Self {
        unreachable!("general surrogates use action emission")
    }
    fn scale_real(&mut self, factor: f64) {
        self.0 = Scalar::real(factor) * self.0.clone();
    }
    fn magnitude(&self) -> f64 {
        self.0.bound()
    }
    fn is_nonzero(&self) -> bool {
        !self.0.is_zero()
    }
    fn scaled_complex(&self, factor: Complex64) -> Self {
        Self(Scalar::constant(factor) * self.0.clone())
    }
    fn scaled_symbolic(&self, factor: Scalar) -> Self {
        Self(factor * self.0.clone())
    }
    fn symbolic_angle(param: &GateParam) -> Scalar {
        match param {
            GateParam::Symbolic { param } => Scalar::parameter(*param as usize),
            GateParam::Numeric { angle } => Scalar::real(*angle),
        }
    }
}

struct Hook<'a> {
    config: &'a ResolvedConfig,
    initial_state: &'a [u64],
    state: Mutex<State>,
}
#[derive(Default)]
struct State {
    terms: Vec<Scalar>,
    gates: Vec<GateRecord>,
    merges: Vec<MergeRecord>,
    monomials: u128,
}

fn count_monomials<P: Pos, const W: usize>(op: &mut PartitionedTermSum<Coefficient, P, W>) -> u128 {
    op.map_partitions(|partition, _| {
        let mut values = Vec::new();
        partition.for_each_term_mut(|_, c| values.push(c.0.clone()));
        crate::scalar_policy::monomials(&values)
    })
    .into_iter()
    .fold(0u128, |total, count| total.saturating_add(count))
}

impl Hook<'_> {
    fn after_update<A, P, const W: usize>(
        &self,
        op: &mut PartitionedTermSum<Coefficient, P, W>,
        ctx: &GateCtx,
        trigger: &'static str,
    ) where
        A: Basis<W>,
        P: Pos,
    {
        let before = op.len();
        let before_monomials = count_monomials(op);
        let start = std::time::Instant::now();
        let cfg = self.config;
        let lossy = before >= cfg.min_terms.unwrap_or(0);
        if cfg.simplify || (lossy && cfg.frequency.is_some()) {
            op.with_coeffs_mut(|coefficients| {
                let values: Vec<_> = coefficients.iter().map(|c| c.0.clone()).collect();
                let values = match (lossy, cfg.frequency) {
                    (true, Some(frequency)) => crate::scalar_policy::truncate(&values, frequency),
                    _ => crate::scalar_policy::simplify(&values),
                };
                for (coefficient, value) in coefficients.iter_mut().zip(values) {
                    coefficient.0 = value;
                }
            });
        }
        if lossy {
            if op.has_runtime_basis() {
                op.reclaim_runtime_bounds::<A>(cfg.weight, cfg.coefficient)
                    .expect(
                        "reclaiming rows only removes terms, so the term index cannot overflow",
                    );
            } else {
                let n = op.n_units();
                op.retain::<A>(|key, c| {
                    !c.0.is_zero()
                        && cfg.weight.is_none_or(|w| A::weight(key, n) <= w)
                        && cfg.coefficient.is_none_or(|cutoff| c.0.bound() >= cutoff)
                })
                .expect("retaining rows only removes terms, so the term index cannot overflow");
            }
        }
        let monomials = count_monomials(op);
        let mut state = self
            .state
            .lock()
            .expect("a panicked worker poisoned the general surrogate state");
        state.monomials = monomials;
        if trigger == "emit" {
            state.gates.push(GateRecord {
                gate_idx: ctx.gate_idx,
                layer_idx: ctx.layer_idx,
                qiskit_gate_idx: ctx.qiskit_gate_idx,
                terms: op.len(),
                monomials,
                ms_per_gate: ctx.rotate_ms,
            });
        }
        state.merges.push(MergeRecord {
            gate_idx: ctx.gate_idx,
            layer_idx: ctx.layer_idx,
            qiskit_gate_idx: ctx.qiskit_gate_idx,
            trigger,
            terms_before: before,
            terms_after: op.len(),
            monomials_before: before_monomials,
            monomials_after: monomials,
            frequency: cfg.frequency,
            weight: cfg.weight,
            coefficient: cfg.coefficient,
            elapsed_ms: start.elapsed().as_secs_f64() * 1e3,
        });
    }
}

impl GateHook<Coefficient> for Hook<'_> {
    const MANAGES_TRUNCATION: bool = true;
    fn tick(&self, progress: &dyn Progress, advance: usize, n_terms: usize) {
        let monomials = self
            .state
            .lock()
            .expect("a panicked worker poisoned the general surrogate state")
            .monomials;
        progress.tick_surrogate(advance, n_terms, monomials);
    }
    fn after_gate<A, P, const W: usize>(
        &self,
        op: &mut PartitionedTermSum<Coefficient, P, W>,
        ctx: &GateCtx,
    ) where
        A: Basis<W>,
        P: Pos,
    {
        self.after_update::<A, P, W>(op, ctx, "emit");
    }
    fn after_noise<A, P, const W: usize>(
        &self,
        op: &mut PartitionedTermSum<Coefficient, P, W>,
        ctx: &GateCtx,
    ) where
        A: Basis<W>,
        P: Pos,
    {
        self.after_update::<A, P, W>(op, ctx, "noise");
    }
    fn finish<A, P, const W: usize>(&self, op: &mut PartitionedTermSum<Coefficient, P, W>, n: usize)
    where
        A: Basis<W>,
        P: Pos,
    {
        let shards = op.map_partitions(|partition, _frame| {
            let mut values = Vec::new();
            if partition.has_runtime_basis() {
                match partition.runtime_overlaps(self.initial_state) {
                    Ok(overlaps) => {
                        let mut i = 0;
                        partition.for_each_term_mut(|_, c| {
                            let overlap = overlaps[i];
                            i += 1;
                            if overlap != Complex64::new(0.0, 0.0) && !c.0.is_zero() {
                                values.push(Scalar::constant(overlap) * c.0.clone());
                            }
                        });
                    }
                    Err(_) => partition.mark_runtime_query_failed(),
                }
            } else {
                partition.for_each_term_mut(|key, c| {
                    let overlap = A::overlap(&key, n, self.initial_state);
                    if overlap != Complex64::new(0.0, 0.0) && !c.0.is_zero() {
                        values.push(Scalar::constant(overlap) * c.0.clone());
                    }
                });
            }
            values
        });
        self.state
            .lock()
            .expect("a panicked worker poisoned the general surrogate state")
            .terms = shards.into_iter().flatten().collect();
    }
}

/// An owned scalar tape for a compiled general-action expectation.
pub struct ActionModel {
    program: Program,
    n_params: usize,
    n_terms: usize,
}

fn value_error(message: impl ToString) -> Error {
    Error::Value(message.to_string())
}
fn io_error(error: std::io::Error) -> Error {
    Error::Io(error)
}

impl ActionModel {
    fn checked(&self, parameters: &[f64]) -> Result<Complex64> {
        if parameters.len() < self.n_params || parameters.iter().any(|v| !v.is_finite()) {
            return Err(value_error(
                "parameter values must be finite and cover every angle slot",
            ));
        }
        Ok(self.program.evaluate(parameters).map_err(value_error)?[0])
    }
    fn real(&self, parameters: &[f64]) -> Result<f64> {
        let value = self.checked(parameters)?;
        if value.im.abs() > 1e-9 * value.re.abs().max(1.0) {
            return Err(value_error(
                "expectation requires a real value; use evaluate_complex for a complex observable",
            ));
        }
        Ok(value.re)
    }
}

impl ActionModel {
    /// Evaluate a real expectation value.
    pub fn evaluate(&self, params: Vec<f64>) -> Result<f64> {
        self.real(&params)
    }
    /// Evaluate an observable whose expectation may be complex.
    pub fn evaluate_complex(&self, params: Vec<f64>) -> Result<Complex64> {
        self.checked(&params)
    }
    /// Evaluate independent parameter assignments.
    pub fn evaluate_batch(&self, param_sets: Vec<Vec<f64>>) -> Result<Vec<f64>> {
        param_sets.par_iter().map(|p| self.real(p)).collect()
    }
    /// Evaluate complex expectations for independent parameter assignments.
    pub fn evaluate_complex_batch(&self, param_sets: Vec<Vec<f64>>) -> Result<Vec<Complex64>> {
        param_sets.par_iter().map(|p| self.checked(p)).collect()
    }
    /// Number of parameter slots required by evaluation.
    pub fn n_params(&self) -> usize {
        self.n_params
    }
    /// Number of terms that contribute to the compiled readout.
    pub fn n_terms(&self) -> usize {
        self.n_terms
    }
    /// Number of scalar instructions in the compiled tape.
    pub fn n_nodes(&self) -> usize {
        self.program.instructions.len()
    }
    /// Upper bound on scalar monomials in the compiled readout.
    pub fn n_monomials(&self) -> u128 {
        crate::scalar_policy::program_monomials(&self.program)
    }
    /// Save the compiled tape to a gzip-compressed file.
    pub fn save(&self, path: &str) -> Result<()> {
        self.write(path).map_err(io_error)
    }
    /// Load and validate a saved general-action tape.
    pub fn load(path: &str) -> Result<Self> {
        Self::read(path).map_err(io_error)
    }
}

impl ActionModel {
    fn write(&self, path: &str) -> std::io::Result<()> {
        let mut out = GzEncoder::new(std::fs::File::create(path)?, Compression::default());
        out.write_all(b"PQGA0001")?;
        for v in [
            self.n_params,
            self.n_terms,
            self.program.instructions.len(),
            self.program.roots[0],
        ] {
            out.write_all(&(v as u64).to_le_bytes())?;
        }
        for op in &self.program.instructions {
            let (tag, a, b) = match *op {
                Instruction::Constant(c) => (0, c.re.to_bits(), c.im.to_bits()),
                Instruction::Parameter(i) => (1, i as u64, 0),
                Instruction::Add(a, b) => (2, a as u64, b as u64),
                Instruction::Mul(a, b) => (3, a as u64, b as u64),
                Instruction::Div(a, b) => (4, a as u64, b as u64),
                Instruction::Conj(a) => (5, a as u64, 0),
                Instruction::Sin(a) => (6, a as u64, 0),
                Instruction::Cos(a) => (7, a as u64, 0),
                Instruction::Sqrt(a) => (8, a as u64, 0),
                Instruction::Pow(a, n) => (9, a as u64, n as u64),
            };
            out.write_all(&[tag])?;
            out.write_all(&a.to_le_bytes())?;
            out.write_all(&b.to_le_bytes())?;
        }
        out.finish()?;
        Ok(())
    }
    fn read(path: &str) -> std::io::Result<Self> {
        fn invalid() -> std::io::Error {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid general surrogate tape",
            )
        }
        fn word(input: &mut impl Read) -> std::io::Result<u64> {
            let mut bytes = [0; 8];
            input.read_exact(&mut bytes)?;
            Ok(u64::from_le_bytes(bytes))
        }
        let mut input = GzDecoder::new(std::fs::File::open(path)?);
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        if magic != *b"PQGA0001" {
            return Err(invalid());
        }
        let mut size = || usize::try_from(word(&mut input)?).map_err(|_| invalid());
        let (n_params, n_terms, count, root) = (size()?, size()?, size()?, size()?);
        if root >= count {
            return Err(invalid());
        }
        let mut instructions = Vec::new();
        for i in 0..count {
            let mut tag = [0];
            input.read_exact(&mut tag)?;
            let (a, b) = (word(&mut input)?, word(&mut input)?);
            let index = |v: u64| -> std::io::Result<usize> {
                let v = usize::try_from(v).map_err(|_| invalid())?;
                if v >= i {
                    Err(invalid())
                } else {
                    Ok(v)
                }
            };
            instructions.push(match tag[0] {
                0 => {
                    let c = Complex64::new(f64::from_bits(a), f64::from_bits(b));
                    if !c.re.is_finite() || !c.im.is_finite() {
                        return Err(invalid());
                    }
                    Instruction::Constant(c)
                }
                1 => {
                    let p = usize::try_from(a).map_err(|_| invalid())?;
                    if p >= n_params {
                        return Err(invalid());
                    }
                    Instruction::Parameter(p)
                }
                2 => Instruction::Add(index(a)?, index(b)?),
                3 => Instruction::Mul(index(a)?, index(b)?),
                4 => Instruction::Div(index(a)?, index(b)?),
                5 => Instruction::Conj(index(a)?),
                6 => Instruction::Sin(index(a)?),
                7 => Instruction::Cos(index(a)?),
                8 => Instruction::Sqrt(index(a)?),
                9 => Instruction::Pow(index(a)?, b as i64),
                _ => return Err(invalid()),
            });
        }
        if input.read(&mut [0])? != 0 {
            return Err(invalid());
        }
        Ok(Self {
            program: Program {
                instructions,
                roots: vec![root],
            },
            n_params,
            n_terms,
        })
    }
}

/// Inputs of a general action surrogate build.
#[derive(Clone, Copy)]
pub struct BuildInputs<'a> {
    /// Observable terms as key words and complex coefficients.
    pub observable: &'a [(Vec<u64>, Complex64)],
    /// Gates of the circuit, grouped by layer.
    pub layers: &'a [Vec<RunGate<Coefficient>>],
    /// Number of units (for example qubits) in each key.
    pub n_units: usize,
    /// Key size in bits. It selects the storage width.
    pub bits: usize,
    /// Number of partitions of the term store.
    pub partitions: usize,
    /// Truncation settings of the build.
    pub cfg: &'a ResolvedConfig,
    /// Words of the initial state that the final overlap uses.
    pub initial_state: &'a [u64],
    /// Number of symbolic circuit parameters.
    pub n_params: usize,
    /// Noise model applied before each Heisenberg layer's gates, if any.
    pub noise: Option<&'a propaq_core::policy::noise_resolver::ResolvedNoise>,
    /// Optional progress reporter.
    pub progress: Option<&'a dyn Progress>,
}

/// Builds a general action surrogate for a statically compiled basis.
///
/// Returns `Ok(None)` when the key is wider than the dispatch.
///
/// # Errors
///
/// Returns an error if the run loop fails.
pub fn build<A: propaq_core::engine::run::BasisAll>(
    inputs: &BuildInputs<'_>,
) -> Result<Option<crate::build::BuildOutput<ActionModel>>> {
    build_impl::<A>(inputs, None)
}

/// Builds a general action surrogate for a basis that a runtime descriptor
/// defines.
///
/// `compiled_basis` is the descriptor. The returned model does not keep it.
/// The model holds only a compiled scalar program, so the caller does not
/// need to keep the machine code alive after the call returns.
///
/// Returns `Ok(None)` when the key is wider than the dispatch.
///
/// # Errors
///
/// Returns an error if the run loop fails.
pub fn build_runtime(
    inputs: &BuildInputs<'_>,
    compiled_basis: Arc<CompiledBasis>,
) -> Result<Option<crate::build::BuildOutput<ActionModel>>> {
    build_impl::<RuntimeBasis>(inputs, Some(compiled_basis))
}

fn build_impl<A: propaq_core::engine::run::BasisAll>(
    inputs: &BuildInputs<'_>,
    compiled_basis: Option<Arc<CompiledBasis>>,
) -> Result<Option<crate::build::BuildOutput<ActionModel>>> {
    let BuildInputs {
        observable,
        layers,
        n_units,
        bits,
        partitions,
        cfg,
        initial_state,
        n_params,
        noise,
        progress,
    } = *inputs;
    let Some(run) = hooked_runner_for::<A, Coefficient, Hook<'_>>(bits) else {
        return Ok(None);
    };
    let terms: Vec<_> = observable
        .iter()
        .map(|(w, c)| (w.clone(), Coefficient(Scalar::constant(*c))))
        .collect();
    let hook = Hook {
        config: cfg,
        initial_state,
        state: Mutex::new(State::default()),
    };
    let mut cutoff = EmitCutoff::from(cfg);
    cutoff.runtime_basis = compiled_basis;
    let output = run(
        &RunInputs {
            observable: &terms,
            layers,
            n_units,
            partitions,
            cutoff: &cutoff,
            noise,
            collect_counts: false,
            diag_state: None,
            want_terms: false,
            log_gates: false,
            progress,
        },
        &hook,
    )?;
    let state = hook
        .state
        .into_inner()
        .expect("a panicked worker poisoned the general surrogate state");
    let n_terms = state.terms.len();
    let expression = state
        .terms
        .into_iter()
        .fold(Scalar::default(), |a, b| a + b);
    Ok(Some(crate::build::BuildOutput {
        model: ActionModel {
            program: Scalar::compile(&crate::scalar_policy::simplify(&[expression])),
            n_params,
            n_terms,
        },
        gates: state.gates,
        merges: state.merges,
        phases: output.phases,
    }))
}
