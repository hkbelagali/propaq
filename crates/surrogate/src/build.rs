//!
//! Surrogate build on the core run loop.
//!
//! The loop is `propaq_core::engine::run`. This file adds a hook for it. The hook
//! truncates the symbolic coefficients after each gate. It compiles them
//! after the last gate. The build works for any basis `A: Basis<W>` with
//! `BRANCHES == 2`.
//!
use std::sync::Mutex;

use propaq_core::error::{Error, Result};

use propaq_core::algebra::basis::Basis;
use propaq_core::algebra::strings::BasisString;
use propaq_core::engine::distributed::{PartitionedTermSum, PhaseStats};
use propaq_core::engine::partition::EmitCutoff;
use propaq_core::engine::progress::Progress;
use propaq_core::engine::run::{
    hooked_runner_for, BasisAll, GateCtx, GateHook, RunGate, RunInputs,
};
use propaq_core::policy::truncation::ResolvedConfig;
use propaq_core::storage::operator_index::Pos;
use propaq_core::CoeffRepr;

use crate::model::{SurrogateModel, SurrogateTerm};
use crate::symcoeff::{simplify_sharded, CompiledCoeff, SymbolicCoeff};

/// Shards per worker for the coefficient passes.
const SHARD_OVERSUBSCRIPTION: usize = 1;

/// One truncation pass, recorded for the verbose log.
pub struct MergeRecord {
    /// Zero-based gate index in Heisenberg execution order.
    pub gate_idx: usize,
    /// Zero-based layer index in Heisenberg execution order.
    pub layer_idx: usize,
    /// Source instruction index, if framework lowering recorded one.
    pub qiskit_gate_idx: Option<usize>,
    /// Operation that caused this truncation pass.
    pub trigger: &'static str,
    /// Live basis terms before the pass.
    pub terms_before: usize,
    /// Live basis terms after the pass.
    pub terms_after: usize,
    /// Monomial-instance upper bound before the pass.
    pub monomials_before: u128,
    /// Monomial-instance upper bound after the pass.
    pub monomials_after: u128,
    /// Frequency limit active for this pass, if any.
    pub frequency: Option<usize>,
    /// Basis-weight limit active for this pass, if any.
    pub weight: Option<u32>,
    /// Magnitude limit active for this pass, if any.
    pub coefficient: Option<f64>,
    /// Wall time of this pass in milliseconds.
    pub elapsed_ms: f64,
}

/// One gate application, recorded for the verbose log.
pub struct GateRecord {
    /// Zero-based gate index in Heisenberg execution order.
    pub gate_idx: usize,
    /// Zero-based layer index in Heisenberg execution order.
    pub layer_idx: usize,
    /// Source instruction index, if framework lowering recorded one.
    pub qiskit_gate_idx: Option<usize>,
    /// Live basis terms after the gate.
    pub terms: usize,
    /// Monomial-instance upper bound after the gate.
    pub monomials: u128,
    /// Wall time of the rotation in milliseconds.
    pub ms_per_gate: f64,
}

/// Applies the surrogate's truncation pipeline to the whole operator.
/// Returns the monomial count after the pass.
pub fn apply_truncation<A, P, const W: usize>(
    op: &mut PartitionedTermSum<SymbolicCoeff, P, W>,
    cfg: &ResolvedConfig,
    n_units: usize,
) -> u128
where
    A: Basis<W>,
    P: Pos,
{
    let total_before = op.len();
    let apply_lossy = total_before >= cfg.min_terms.unwrap_or(0);

    if cfg.simplify {
        let n_shards = (rayon::current_num_threads() * SHARD_OVERSUBSCRIPTION).max(1);
        op.with_coeffs_mut(|coeffs| simplify_sharded(coeffs, n_shards));
    }

    if apply_lossy {
        let max_frequency = cfg.frequency.map(|f| f.min(u32::MAX as usize) as u32);
        let coefficient = cfg.coefficient;
        op.with_coeffs_mut(|coeffs| {
            for c in coeffs.iter_mut() {
                c.prune(max_frequency, coefficient);
            }
        });
        let weight = cfg.weight;
        op.retain::<A>(|key: &BasisString<W>, c: &SymbolicCoeff| {
            let weight_ok = weight.is_none_or(|w| A::weight(key, n_units) <= w);
            weight_ok && !c.is_empty()
        })
        .expect("retaining rows only removes terms, so the term index cannot overflow");
    }

    op.sum_coeffs(|c| c.monomial_count())
}

/// Compiles the surviving terms into one shared tape.
pub fn compile<A, P, const W: usize>(
    op: &mut PartitionedTermSum<SymbolicCoeff, P, W>,
    n_units: usize,
    initial_state: &[u64],
) -> (CompiledCoeff, Vec<SurrogateTerm>)
where
    A: Basis<W>,
    P: Pos,
{
    let shards: Vec<(CompiledCoeff, Vec<(f64, usize)>)> = op.map_partitions(|part, frame| {
        let mut overlaps: Vec<f64> = Vec::new();
        let mut survivors: Vec<SymbolicCoeff> = Vec::new();
        part.for_each_term_mut(|key, c| {
            let (image, sign) = frame.conjugate::<A>(&key);
            let overlap = sign * A::trace(&image, n_units, initial_state);

            let coeff = std::mem::take(c);
            if overlap.abs() > 1e-15 {
                overlaps.push(overlap);
                survivors.push(coeff);
            }
        });
        let (tape, roots) = SymbolicCoeff::compile_batch(survivors);
        (tape, overlaps.into_iter().zip(roots).collect())
    });

    let (shard_tapes, shard_terms): (Vec<_>, Vec<_>) = shards.into_iter().unzip();
    let (tape, offsets) = CompiledCoeff::merge_shards(shard_tapes);
    let mut raw = Vec::with_capacity(shard_terms.iter().map(|s| s.len()).sum());
    for (terms, offset) in shard_terms.into_iter().zip(offsets) {
        for (overlap, local_root) in terms {
            let root = if local_root == usize::MAX {
                usize::MAX
            } else {
                local_root + offset
            };
            raw.push(SurrogateTerm { overlap, root });
        }
    }
    (tape, raw)
}

/// What the hook collects during a run.
#[derive(Default)]
struct HookState {
    monomials: u128,
    gates: Vec<GateRecord>,
    merges: Vec<MergeRecord>,
    compiled: Option<(CompiledCoeff, Vec<SurrogateTerm>)>,
}

/// The surrogate's hook for the core run loop.
pub struct SurrogateHook<'a> {
    cfg: &'a ResolvedConfig,
    n_units: usize,
    initial_state: &'a [u64],
    state: Mutex<HookState>,
}

impl<'a> SurrogateHook<'a> {
    /// `initial_monomials` is the monomial count of the starting operator.
    pub fn new(
        cfg: &'a ResolvedConfig,
        n_units: usize,
        initial_state: &'a [u64],
        initial_monomials: u128,
    ) -> Self {
        SurrogateHook {
            cfg,
            n_units,
            initial_state,
            state: Mutex::new(HookState {
                monomials: initial_monomials,
                ..HookState::default()
            }),
        }
    }
}

impl GateHook<SymbolicCoeff> for SurrogateHook<'_> {
    fn after_gate<A, P, const W: usize>(
        &self,
        op: &mut PartitionedTermSum<SymbolicCoeff, P, W>,
        ctx: &GateCtx,
    ) where
        A: Basis<W>,
        P: Pos,
    {
        let mut st = self
            .state
            .lock()
            .expect("a panicked worker poisoned the surrogate hook state");
        let (before, mono_before) = (op.len(), st.monomials);
        let t1 = std::time::Instant::now();
        let monomials = apply_truncation::<A, P, W>(op, self.cfg, self.n_units);
        let merge_elapsed_ms = t1.elapsed().as_secs_f64() * 1e3;
        st.monomials = monomials;
        st.gates.push(GateRecord {
            gate_idx: ctx.gate_idx,
            layer_idx: ctx.layer_idx,
            qiskit_gate_idx: ctx.qiskit_gate_idx,
            terms: op.len(),
            monomials,
            ms_per_gate: ctx.rotate_ms,
        });
        st.merges.push(MergeRecord {
            gate_idx: ctx.gate_idx,
            layer_idx: ctx.layer_idx,
            qiskit_gate_idx: ctx.qiskit_gate_idx,
            trigger: "emit",
            terms_before: before,
            terms_after: op.len(),
            monomials_before: mono_before,
            monomials_after: monomials,
            frequency: self.cfg.frequency,
            weight: self.cfg.weight,
            coefficient: self.cfg.coefficient,
            elapsed_ms: merge_elapsed_ms,
        });
    }

    fn finish<A, P, const W: usize>(
        &self,
        op: &mut PartitionedTermSum<SymbolicCoeff, P, W>,
        n_units: usize,
    ) where
        A: Basis<W>,
        P: Pos,
    {
        let compiled = compile::<A, P, W>(op, n_units, self.initial_state);
        self.state
            .lock()
            .expect("a panicked worker poisoned the surrogate hook state")
            .compiled = Some(compiled);
    }

    fn tick(&self, progress: &dyn Progress, advance: usize, n_terms: usize) {
        let monomials = self
            .state
            .lock()
            .expect("a panicked worker poisoned the surrogate hook state")
            .monomials;
        progress.tick_surrogate(advance, n_terms, monomials);
    }
}

/// The result of one surrogate build.
pub struct BuildOutput<M = SurrogateModel> {
    /// Compiled expectation model that owns its coefficient tape.
    pub model: M,
    /// Gate observations collected during construction.
    pub gates: Vec<GateRecord>,
    /// Truncation observations collected during construction.
    pub merges: Vec<MergeRecord>,
    /// Aggregate engine timings and counters.
    pub phases: PhaseStats,
}

/// Why a basis cannot build a surrogate, if it cannot.
pub fn check_supported<A: Basis<1>>() -> Result<()> {
    if <A as Basis<1>>::HAS_ACTION {
        return Err(Error::Value(
            "symbolic propagation requires a compiled rotation specialization".into(),
        ));
    }
    Ok(())
}

/// Inputs of a symbolic surrogate build.
#[derive(Clone, Copy)]
pub struct BuildInputs<'a> {
    /// Observable terms as key words and real coefficients.
    pub observable: &'a [(Vec<u64>, f64)],
    /// Gates of the circuit, grouped by layer.
    pub layers: &'a [Vec<RunGate<SymbolicCoeff>>],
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
    /// Optional progress reporter.
    pub progress: Option<&'a dyn Progress>,
}

/// Builds a surrogate model by running the observable through the layers on
/// the core loop.
///
/// Returns `Ok(None)` when the key is wider than the dispatch.
///
/// # Errors
///
/// Returns an error if the basis does not support symbolic propagation or if
/// the run loop fails.
pub fn build<A: BasisAll>(inputs: &BuildInputs<'_>) -> Result<Option<BuildOutput>> {
    let BuildInputs {
        observable,
        layers,
        n_units,
        bits,
        partitions,
        cfg,
        initial_state,
        n_params,
        progress,
    } = *inputs;
    check_supported::<A>()?;
    let Some(run) = hooked_runner_for::<A, SymbolicCoeff, SurrogateHook<'_>>(bits) else {
        return Ok(None);
    };
    let obs: Vec<(Vec<u64>, SymbolicCoeff)> = observable
        .iter()
        .map(|(w, c)| (w.clone(), <SymbolicCoeff as CoeffRepr>::from_real(*c)))
        .collect();
    let hook = SurrogateHook::new(cfg, n_units, initial_state, obs.len() as u128);
    let cutoff = EmitCutoff::none();
    let out = run(
        &RunInputs {
            observable: &obs,
            layers,
            n_units,
            partitions,
            cutoff: &cutoff,
            noise: None,
            collect_counts: false,
            diag_state: None,
            want_terms: false,
            log_gates: false,
            progress,
        },
        &hook,
    )?;
    let HookState {
        gates,
        merges,
        compiled,
        ..
    } = hook
        .state
        .into_inner()
        .expect("a panicked worker poisoned the surrogate hook state");
    let (tape, raw) = compiled.ok_or_else(|| {
        Error::Runtime("the run loop ended without compiling the surrogate".into())
    })?;
    Ok(Some(BuildOutput {
        model: SurrogateModel::new(raw, tape, n_params),
        gates,
        merges,
        phases: out.phases,
    }))
}
