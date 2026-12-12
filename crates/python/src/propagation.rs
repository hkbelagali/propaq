use crate::codec::{BasisCodec, StoreCoeff};
use crate::lowering::extract_layers;
use crate::parameter::ParameterCodec;
use crate::results::PropagationResult;
use crate::run::{run_circuit_with_hook, CircuitRun, GateRecord, ProgressSettings, RunOutputs};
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
use std::sync::Mutex;

/// The result of a run with terms as `B::Term`.
pub struct TermRunOutput<T, C> {
    /// Summary values of the completed propagation.
    pub result: PropagationResult,
    /// Collected gate records when logging requested them.
    pub gates: Vec<GateRecord>,
    /// Final decoded terms when the caller requested them.
    pub terms: Option<Vec<(T, C)>>,
    /// Aggregate timings and counters of the engine phases.
    pub phases: PhaseStats,
}

pub(crate) struct GateRecordHook<'a> {
    pub(crate) writer: Option<&'a GateLogWriter>,
}

impl<C: propaq_core::algebra::coeff::CoeffRepr> propaq_core::engine::run::GateHook<C>
    for GateRecordHook<'_>
{
    const ACTIVE: bool = false;

    fn on_gate_record(&self, record: &GateRecord) -> std::io::Result<bool> {
        if let Some(writer) = self.writer {
            writer.write_gate(record)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

/// Typed inputs of one run on the partitioned engine.
///
/// The pool, noise, log, progress, and kernel settings come from the
/// [`RunConfig`] that the caller passes next to this value.
pub(crate) struct BasisRun<'a, 'py, T, C> {
    /// Initial observable.
    pub observable: &'a [(T, C)],
    /// Python circuit object that supplies the gate layers.
    pub circuit: &'a Bound<'py, PyAny>,
    /// Basis state for an expectation value, if one is requested.
    pub diag_state: Option<&'a [u64]>,
    /// Number of units of the system.
    pub n_units: usize,
    /// Outputs and logging switches.
    pub outputs: RunOutputs,
}

/// Runs the observable of `run` through its circuit on the partitioned engine.
///
/// Returns `None` when the key is too wide for the engine.
pub(crate) fn run_basis_with_logger<B: BasisCodec, C: ParameterCodec>(
    py: Python<'_>,
    config: &RunConfig,
    cfg: &ResolvedConfig,
    run: BasisRun<'_, '_, B::Term, C>,
) -> PyResult<Option<TermRunOutput<B::Term, C>>>
where
    B::Term: AbstractTerm,
{
    let n_units = run.n_units;
    let Some(engine_units) = B::engine_units(n_units) else {
        return Ok(None);
    };
    if engine_units > B::MAX_UNITS {
        return Ok(None);
    }
    let layers = extract_layers::<B, C>(py, run.circuit)?;
    let obs: Vec<(Vec<u64>, C)> = run
        .observable
        .iter()
        .map(|(t, c)| (B::to_words(t), c.clone()))
        .collect();
    let gate_log = GateLogWriter::new(config.log_filename.as_deref(), config.log_every, cfg)?;
    let gate_hook = GateRecordHook {
        writer: gate_log.as_ref(),
    };
    let noise = config.noise.as_ref().map(|noise| noise.bind(py));
    let out = run_circuit_with_hook::<B, C, _>(
        py,
        CircuitRun {
            observable: &obs,
            layers: &layers,
            diag_state: run.diag_state,
            n_units: engine_units,
            bits_per_unit: B::BITS_PER_UNIT,
            cfg,
            pool: &config.pool,
            n_threads: Some(config.pool.current_num_threads()),
            noise,
            outputs: run.outputs,
            progress: ProgressSettings {
                enabled: config.progress_bar,
                every: config.progress_every,
            },
            batch_kernel: config.batch_kernel.clone(),
        },
        &gate_hook,
    )?;
    let Some(out) = out else {
        return Ok(None);
    };
    if let Some(writer) = gate_log.as_ref() {
        writer.finish(&out.phases)?;
    }
    Ok(Some(TermRunOutput {
        result: out.result.into(),
        gates: out.gates,
        phases: out.phases,
        terms: out.terms.map(|ts| {
            ts.into_iter()
                .map(|(w, c)| (B::from_words(&w, n_units), c))
                .collect()
        }),
    }))
}

fn write_gate_record(
    log: &mut impl Write,
    gate: &GateRecord,
    weight_cutoff: &str,
    coefficient_cutoff: f64,
) -> std::io::Result<()> {
    let qki = gate
        .qiskit_gate_idx
        .map_or_else(|| "null".to_string(), |v| v.to_string());
    writeln!(
        log,
        r#"{{"event":"gate","gate_idx":{},"layer_idx":{},"qiskit_gate_idx":{},"terms":{},"ms_per_gate":{:.3e}}}"#,
        gate.gate_idx, gate.layer_idx, qki, gate.terms_after, gate.elapsed_ms
    )?;
    writeln!(
        log,
        r#"{{"event":"truncation","gate_idx":{},"layer_idx":{},"qiskit_gate_idx":{},"trigger":"emit","truncation_model":"emit_gate","terms_before":{},"terms_after":{},"terms_gained":{},"terms_discarded":{},"discarded_coeff_l1":{:.6e},"discarded_coeff_max":{:.6e},"weight_cutoff":{},"coeff_cutoff":{:.6e},"elapsed_ms":{:.3e}}}"#,
        gate.gate_idx,
        gate.layer_idx,
        qki,
        gate.terms_before,
        gate.terms_after,
        gate.terms_gained,
        gate.declined,
        gate.discarded_coeff_l1,
        gate.discarded_coeff_max,
        weight_cutoff,
        coefficient_cutoff,
        gate.elapsed_ms
    )
}

/// Writes completed gate events as the engine finishes each gate.
pub(crate) struct GateLogWriter {
    writer: Mutex<std::io::BufWriter<std::fs::File>>,
    every: usize,
    weight_cutoff: String,
    coefficient_cutoff: f64,
}

impl GateLogWriter {
    pub fn new(
        filename: Option<&str>,
        log_every: usize,
        cfg: &ResolvedConfig,
    ) -> PyResult<Option<Self>> {
        let Some(filename) = filename else {
            return Ok(None);
        };
        let file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(filename)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(Some(Self {
            writer: Mutex::new(std::io::BufWriter::new(file)),
            every: log_every.max(1),
            weight_cutoff: cfg
                .weight
                .map_or_else(|| "null".to_string(), |w| w.to_string()),
            coefficient_cutoff: cfg.coefficient.unwrap_or(0.0),
        }))
    }

    pub(crate) fn write_gate(&self, gate: &GateRecord) -> std::io::Result<()> {
        if !gate.gate_idx.is_multiple_of(self.every) {
            return Ok(());
        }
        let mut log = self
            .writer
            .lock()
            .map_err(|error| std::io::Error::other(error.to_string()))?;
        write_gate_record(
            &mut *log,
            gate,
            &self.weight_cutoff,
            self.coefficient_cutoff,
        )?;
        log.flush()
    }

    pub(crate) fn finish(&self, phases: &PhaseStats) -> PyResult<()> {
        let mut log = self
            .writer
            .lock()
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        propaq_core::engine::reporting::write_phase_event(&mut *log, phases)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        log.flush()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }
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
/// evolved terms, or `None` if the key is too wide.
fn propagate_typed<B: BasisCodec, C: StoreCoeff>(
    config: &RunConfig,
    py: Python<'_>,
    src: &TermSum<C>,
    circuit: &Bound<'_, PyAny>,
    n: usize,
    cfg: &ResolvedConfig,
) -> PyResult<Option<TermSum<C>>>
where
    B::Term: AbstractTerm,
{
    let terms = pairs_of::<B, C>(src);
    let output = run_basis_with_logger::<B, C>(
        py,
        config,
        cfg,
        BasisRun {
            observable: &terms,
            circuit,
            diag_state: None,
            n_units: n,
            outputs: RunOutputs {
                collect_counts: false,
                want_terms: true,
                log_gates: config.log_filename.is_some(),
            },
        },
    )?;
    output
        .and_then(|o| o.terms)
        .map(|t| term_sum_from_pairs::<B, C>(t, n))
        .transpose()
}

/// The `propagate` function back-propagates `observable` through `circuit`.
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
        Storage::F64(src) => {
            propagate_typed::<B, f64>(config, py, src, circuit, n, &cfg)?.map(Storage::F64)
        }
        Storage::F32(src) => {
            propagate_typed::<B, f32>(config, py, src, circuit, n, &cfg)?.map(Storage::F32)
        }
        Storage::C64(src) => {
            propagate_typed::<B, Complex64>(config, py, src, circuit, n, &cfg)?.map(Storage::C64)
        }
    };
    let Some(storage) = evolved else {
        return Err(too_wide::<B>(n));
    };
    let evolved = GenericTermSum::<B>::from_storage(storage);
    if let Some(path) = filename.as_deref() {
        evolved.save(path)?;
    }
    Ok(evolved)
}

/// The result of one expectation run and its optional evolved terms.
type ExpectationOutput<C> = (PropagationResult, Option<TermSum<C>>);

/// The settings of one expectation run on one storage type.
struct ExpectationJob<'a, 'py> {
    circuit: &'a Bound<'py, PyAny>,
    initial_state: &'a Bitset,
    n_units: usize,
    want_terms: bool,
}

/// One expectation run on one storage type.
fn expectation_typed<B: BasisCodec, C: StoreCoeff>(
    py: Python<'_>,
    config: &RunConfig,
    cfg: &ResolvedConfig,
    src: &TermSum<C>,
    job: &ExpectationJob<'_, '_>,
) -> PyResult<Option<ExpectationOutput<C>>>
where
    B::Term: AbstractTerm,
{
    let terms = pairs_of::<B, C>(src);
    let n = job.n_units;
    let output = run_basis_with_logger::<B, C>(
        py,
        config,
        cfg,
        BasisRun {
            observable: &terms,
            circuit: job.circuit,
            diag_state: Some(job.initial_state.as_words()),
            n_units: n,
            outputs: RunOutputs {
                collect_counts: true,
                want_terms: job.want_terms,
                log_gates: config.log_filename.is_some(),
            },
        },
    )?;
    output
        .map(|o| {
            let terms = o
                .terms
                .map(|t| term_sum_from_pairs::<B, C>(t, n))
                .transpose()?;
            Ok::<_, PyErr>((o.result, terms))
        })
        .transpose()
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
    let job = ExpectationJob {
        circuit,
        initial_state: &initial_state,
        n_units: n,
        want_terms,
    };
    let served = match &observable.inner {
        Storage::F64(s) => expectation_typed::<B, f64>(py, config, &cfg, s, &job)?
            .map(|(r, t)| (r, t.map(Storage::F64))),
        Storage::F32(s) => expectation_typed::<B, f32>(py, config, &cfg, s, &job)?
            .map(|(r, t)| (r, t.map(Storage::F32))),
        Storage::C64(s) => expectation_typed::<B, Complex64>(py, config, &cfg, s, &job)?
            .map(|(r, t)| (r, t.map(Storage::C64))),
    };
    if let Some((result, terms)) = served {
        if let (Some(path), Some(storage)) = (filename.as_deref(), terms) {
            GenericTermSum::<B>::from_storage(storage).save(path)?;
        }
        return Ok(result);
    }
    Err(too_wide::<B>(n))
}
