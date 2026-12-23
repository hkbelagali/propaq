//! Symbolic coefficients and surrogate construction on the shared engine.

use std::sync::{Arc, Mutex};

use num_complex::Complex64;
use propaq_core::algebra::basis::Basis;
use propaq_core::algebra::coeff::CoeffRepr;
use propaq_core::algebra::compiled::{CompiledBasis, RuntimeBasis};
use propaq_core::algebra::scalar::Scalar;
use propaq_core::engine::distributed::PartitionedTermSum;
use propaq_core::engine::gate::RunGate;
use propaq_core::engine::partition::EmitCutoff;
use propaq_core::engine::progress::Progress;
use propaq_core::engine::run::{hooked_runner_for, GateCtx, GateHook, RunInputs};
use propaq_core::error::Result;
use propaq_core::policy::truncation::ResolvedConfig;
use propaq_core::storage::operator_index::Pos;

use crate::model::ActionModel;
use crate::reporting::{GateRecord, MergeRecord};
use crate::GateParam;

/// A symbolic complex coefficient used by general-action propagation.
#[derive(Clone, Default)]
pub struct Coefficient(pub(crate) Scalar);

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
            op.reclaim_runtime_bounds::<A>(cfg.weight, cfg.coefficient)
                .expect("reclaiming rows only removes terms, so the term index cannot overflow");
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
    fn finish<A, P, const W: usize>(&self, op: &mut PartitionedTermSum<Coefficient, P, W>, _: usize)
    where
        A: Basis<W>,
        P: Pos,
    {
        let shards = op.map_partitions(|partition, _frame| {
            let mut values = Vec::new();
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
            values
        });
        self.state
            .lock()
            .expect("a panicked worker poisoned the general surrogate state")
            .terms = shards.into_iter().flatten().collect();
    }
}

/// Compiled model and diagnostics from one symbolic propagation run.
pub struct BuildOutput {
    /// Owned scalar tape for repeated evaluation.
    pub model: ActionModel,
    /// Per-gate term and monomial counts.
    pub gates: Vec<GateRecord>,
    /// Recorded truncation passes.
    pub merges: Vec<MergeRecord>,
    /// Aggregate engine timings and counters.
    pub phases: propaq_core::engine::distributed::PhaseStats,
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
) -> Result<Option<BuildOutput>> {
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
    let Some(run) = hooked_runner_for::<RuntimeBasis, Coefficient, Hook<'_>>(bits) else {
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
    cutoff.runtime_basis = Some(compiled_basis);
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
    Ok(Some(BuildOutput {
        model: ActionModel::from_readout(
            crate::scalar_policy::simplify(&[expression])
                .pop()
                .expect("one readout expression"),
            n_params,
            n_terms,
        ),
        gates: state.gates,
        merges: state.merges,
        phases: output.phases,
    }))
}
