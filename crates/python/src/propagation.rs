use crate::codec::{BasisCodec, StoreCoeff};
use crate::lowering::extract_layers;
use crate::parameter::ParameterCodec;
use crate::results::PropagationResult;
use crate::run::{run_circuit, GateRecord};
use crate::run_config::RunConfig;
use crate::terms::{pairs_of, term_sum_from_pairs, GenericTermSum, Storage};
use crate::truncators::{resolve_config, ResolvedConfig};
use num_complex::Complex64;
use propaq_core::algebra::bitset::Bitset;
use propaq_core::algebra::traits::AbstractTerm;
use propaq_core::engine::distributed::PhaseStats;
use propaq_core::storage::terms::TermSum;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::io::Write;
use std::sync::Arc;

/// The result of a run with terms as `B::Term`.
pub struct TermRunOutput<T, C> {
    pub result: PropagationResult,
    pub gates: Vec<GateRecord>,
    pub terms: Option<Vec<(T, C)>>,
    pub phases: PhaseStats,
}

/// Runs `observable` through `circuit` on the partitioned engine.
#[allow(clippy::too_many_arguments)]
pub fn run_basis<B: BasisCodec, C: ParameterCodec>(
    py: Python<'_>,
    observable: &[(B::Term, C)],
    circuit: &Bound<'_, PyAny>,
    diag_state: Option<&[u64]>,
    n_units: usize,
    cfg: &ResolvedConfig,
    pool: &rayon::ThreadPool,
    n_threads: Option<usize>,
    noise: Option<&Bound<'_, PyAny>>,
    collect_counts: bool,
    want_terms: bool,
    log_gates: bool,
    progress_bar: bool,
    progress_every: usize,
    batch_kernel: Option<Arc<propaq_core::engine::partition::BatchKernel>>,
) -> PyResult<Option<TermRunOutput<B::Term, C>>>
where
    B::Term: AbstractTerm,
{
    let Some(engine_units) = B::engine_units(n_units) else {
        return Ok(None);
    };
    if engine_units > B::MAX_UNITS {
        return Ok(None);
    }
    let layers = extract_layers::<B, C>(py, circuit)?;
    let obs: Vec<(Vec<u64>, C)> = observable
        .iter()
        .map(|(t, c)| (B::to_words(t), c.clone()))
        .collect();
    let out = run_circuit::<B, C>(
        py,
        &obs,
        &layers,
        diag_state,
        engine_units,
        B::BITS_PER_UNIT,
        cfg,
        pool,
        n_threads,
        noise,
        collect_counts,
        want_terms,
        log_gates,
        progress_bar,
        progress_every,
        batch_kernel,
    )?;
    Ok(out.map(|o| TermRunOutput {
        result: o.result.into(),
        gates: o.gates,
        phases: o.phases,
        terms: o.terms.map(|ts| {
            ts.into_iter()
                .map(|(w, c)| (B::from_words(&w, n_units), c))
                .collect()
        }),
    }))
}

/// Replays a run's per-gate records into the verbose log.
pub fn write_gate_log(
    log_filename: Option<&str>,
    log_every: usize,
    cfg: &ResolvedConfig,
    gates: &[GateRecord],
    phases: &PhaseStats,
) -> PyResult<()> {
    let Some(filename) = log_filename else {
        return Ok(());
    };
    let f = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(filename)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
    let mut log = std::io::BufWriter::new(f);
    let every = log_every.max(1);
    let wc = cfg
        .weight
        .map_or_else(|| "null".to_string(), |w| w.to_string());
    let cc = cfg.coefficient.unwrap_or(0.0);
    for g in gates.iter().filter(|g| g.gate_idx % every == 0) {
        let qki = g
            .qiskit_gate_idx
            .map_or_else(|| "null".to_string(), |v| v.to_string());
        let _ = writeln!(
            log,
            r#"{{"event":"gate","gate_idx":{},"layer_idx":{},"qiskit_gate_idx":{},"terms":{},"ms_per_gate":{:.3e}}}"#,
            g.gate_idx, g.layer_idx, qki, g.terms_after, g.elapsed_ms
        );
        let _ = writeln!(
            log,
            r#"{{"event":"truncation","gate_idx":{},"layer_idx":{},"qiskit_gate_idx":{},"trigger":"emit","truncation_model":"emit_gate","terms_before":{},"terms_after":{},"terms_gained":{},"terms_discarded":{},"discarded_coeff_l1":{:.6e},"discarded_coeff_max":{:.6e},"weight_cutoff":{},"coeff_cutoff":{:.6e},"elapsed_ms":{:.3e}}}"#,
            g.gate_idx,
            g.layer_idx,
            qki,
            g.terms_before,
            g.terms_after,
            g.terms_gained,
            g.declined,
            g.discarded_coeff_l1,
            g.discarded_coeff_max,
            wc,
            cc,
            g.elapsed_ms
        );
    }
    propaq_core::engine::reporting::write_phase_event(&mut log, phases);
    Ok(())
}

fn too_wide<B: BasisCodec>(n_units: usize) -> PyErr
where
    B::Term: AbstractTerm,
{
    PyValueError::new_err(format!(
        "propaq: {} {} exceeds the engine's maximum of {}",
        n_units,
        B::UNIT_NAME,
        B::MAX_UNITS
    ))
}

/// Runs `observable` through `circuit` on one storage type. Returns the
/// evolved terms and the run's records, or `None` if the key is too wide.
#[allow(clippy::type_complexity)]
fn propagate_typed<B: BasisCodec, C: StoreCoeff>(
    config: &RunConfig,
    py: Python<'_>,
    src: &TermSum<C>,
    circuit: &Bound<'_, PyAny>,
    n: usize,
    cfg: &ResolvedConfig,
) -> PyResult<Option<(TermSum<C>, Vec<GateRecord>, PhaseStats)>>
where
    B::Term: AbstractTerm,
{
    let pool = &config.pool;
    let threads = pool.current_num_threads().into();
    let noise = config.noise.as_ref().map(|x| x.bind(py));
    let log = config.log_filename.is_some();
    let terms = pairs_of::<B, C>(src);
    Ok(run_basis::<B, C>(
        py,
        &terms,
        circuit,
        None,
        n,
        cfg,
        pool,
        threads,
        noise,
        false,
        true,
        log,
        config.progress_bar,
        config.progress_every,
        config.batch_kernel.clone(),
    )?
    .and_then(|o| {
        let (recs, phases) = (o.gates, o.phases);
        o.terms
            .map(|t| (term_sum_from_pairs::<B, C>(t, n), recs, phases))
    }))
}

/// `propagate`: back-propagates `observable` through `circuit`.
pub fn propagate<B: BasisCodec>(
    config: &RunConfig,
    py: Python<'_>,
    observable: &GenericTermSum<B>,
    circuit: &Bound<'_, PyAny>,
    filename: Option<String>,
) -> PyResult<GenericTermSum<B>>
where
    B::Term: AbstractTerm,
{
    let cfg = resolve_config(&config.truncators);
    let n = observable.n_units();
    let evolved = match &observable.inner {
        Storage::F64(src) => propagate_typed::<B, f64>(config, py, src, circuit, n, &cfg)?
            .map(|(s, r, p)| (Storage::F64(s), r, p)),
        Storage::F32(src) => propagate_typed::<B, f32>(config, py, src, circuit, n, &cfg)?
            .map(|(s, r, p)| (Storage::F32(s), r, p)),
        Storage::C64(src) => propagate_typed::<B, Complex64>(config, py, src, circuit, n, &cfg)?
            .map(|(s, r, p)| (Storage::C64(s), r, p)),
    };
    let Some((storage, recs, phases)) = evolved else {
        return Err(too_wide::<B>(n));
    };
    write_gate_log(
        config.log_filename.as_deref(),
        config.log_every,
        &cfg,
        &recs,
        &phases,
    )?;
    let evolved = GenericTermSum::<B>::from_storage(storage);
    if let Some(path) = filename.as_deref() {
        evolved.save(path)?;
    }
    Ok(evolved)
}

/// One expectation run on one storage type.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn expectation_typed<B: BasisCodec, C: StoreCoeff>(
    config: &RunConfig,
    py: Python<'_>,
    src: &TermSum<C>,
    circuit: &Bound<'_, PyAny>,
    initial_state: &Bitset,
    n: usize,
    cfg: &ResolvedConfig,
    want_terms: bool,
) -> PyResult<
    Option<(
        PropagationResult,
        Vec<GateRecord>,
        PhaseStats,
        Option<TermSum<C>>,
    )>,
>
where
    B::Term: AbstractTerm,
{
    let pool = &config.pool;
    let threads = pool.current_num_threads().into();
    let log = config.log_filename.is_some();
    let noise = config.noise.as_ref().map(|x| x.bind(py));
    let terms = pairs_of::<B, C>(src);
    Ok(run_basis::<B, C>(
        py,
        &terms,
        circuit,
        Some(initial_state.as_words()),
        n,
        cfg,
        pool,
        threads,
        noise,
        true,
        want_terms,
        log,
        config.progress_bar,
        config.progress_every,
        config.batch_kernel.clone(),
    )?
    .map(|o| {
        (
            o.result,
            o.gates,
            o.phases,
            o.terms.map(|t| term_sum_from_pairs::<B, C>(t, n)),
        )
    }))
}

/// `expectation_value`. For complex storage the value is the real part.
pub fn expectation_value<B: BasisCodec>(
    config: &RunConfig,
    py: Python<'_>,
    observable: &GenericTermSum<B>,
    circuit: &Bound<'_, PyAny>,
    initial_state: Bitset,
    filename: Option<String>,
) -> PyResult<PropagationResult>
where
    B::Term: AbstractTerm,
{
    // `filename` asks for the evolved operator on disk as well as the
    // expectation value, so the run has to hand its terms back for it.
    let want_terms = filename.is_some();
    let cfg = resolve_config(&config.truncators);
    let n = observable.n_units();
    let st = &initial_state;
    let served = match &observable.inner {
        Storage::F64(s) => {
            expectation_typed::<B, f64>(config, py, s, circuit, st, n, &cfg, want_terms)?
                .map(|(r, g, p, t)| (r, g, p, t.map(Storage::F64)))
        }
        Storage::F32(s) => {
            expectation_typed::<B, f32>(config, py, s, circuit, st, n, &cfg, want_terms)?
                .map(|(r, g, p, t)| (r, g, p, t.map(Storage::F32)))
        }
        Storage::C64(s) => {
            expectation_typed::<B, Complex64>(config, py, s, circuit, st, n, &cfg, want_terms)?
                .map(|(r, g, p, t)| (r, g, p, t.map(Storage::C64)))
        }
    };
    if let Some((result, recs, phases, terms)) = served {
        write_gate_log(
            config.log_filename.as_deref(),
            config.log_every,
            &cfg,
            &recs,
            &phases,
        )?;
        if let (Some(path), Some(storage)) = (filename.as_deref(), terms) {
            GenericTermSum::<B>::from_storage(storage).save(path)?;
        }
        return Ok(result);
    }
    Err(too_wide::<B>(n))
}
