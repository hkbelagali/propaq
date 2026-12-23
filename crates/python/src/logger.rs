//! Structured gate logs and Python logger settings.

use propaq_core::engine::distributed::PhaseStats;
use propaq_core::engine::gate::GateRecord;
use pyo3::prelude::*;
use std::io::Write;
use std::sync::Mutex;

use crate::truncators::ResolvedConfig;

/// Structured event logger for propagator runs, writing JSON Lines to a file.
///
/// Arguments:
///     filename: Path to write the JSON Lines event log.
///     log_every: Emit a gate-event record every N gate applications (default 1).
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(module = "propaq._rust_core")]
pub struct Logger {
    /// Destination of the JSON-lines gate log.
    #[pyo3(get)]
    pub filename: String,
    /// Gate interval between selected log records.
    #[pyo3(get)]
    pub log_every: usize,
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl Logger {
    /// Configure verbose logging for a propagator run.
    ///
    /// Events are written as JSON Lines to *filename*. Each gate application
    /// and truncation step produces one record.
    ///
    /// *filename* is overwritten (truncated), not appended to.
    ///
    /// Arguments:
    ///     filename: Path to write the JSON Lines event log. Overwritten if it already exists.
    ///     log_every: Emit a gate-event record every N gate applications (default 1).
    #[new]
    #[pyo3(signature = (filename, log_every=1))]
    pub fn new(filename: String, log_every: usize) -> Self {
        Logger {
            filename,
            log_every: log_every.max(1),
        }
    }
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

    /// Writes the closing event of the hash partition engine.
    pub(crate) fn finish_partition_run<C>(
        &self,
        output: &propaq_propagation::Output<C>,
    ) -> std::io::Result<()> {
        let mut log = self
            .writer
            .lock()
            .map_err(|error| std::io::Error::other(error.to_string()))?;
        write_partition_phases(&mut *log, output)?;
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

/// Writes the closing event of the hash partition engine to a log.
pub(crate) fn write_partition_phases<C>(
    log: &mut impl Write,
    output: &propaq_propagation::Output<C>,
) -> std::io::Result<()> {
    let (times, load) = (&output.times, output.load.clone().unwrap_or_default());
    // The gather phase and a separate truncation share one busy time.
    let gather = times.gather + times.truncation;
    let occupancy = |busy: &[f64], wall: f64| {
        busy.iter().sum::<f64>() / (wall.max(1e-12) * output.workers.max(1) as f64)
    };
    let balance = |phase: &propaq_propagation::PhaseLoad| {
        if phase.largest > 0.0 {
            phase.mean / phase.largest
        } else {
            1.0
        }
    };
    write!(
        log,
        r#"{{"event":"engine_phases","workers":{},"partitions":{},"terms":{},"visited":{},"scatter_s":{:.6e},"gather_s":{:.6e},"truncation_s":{:.6e},"noise_s":{:.6e},"resize_s":{:.6e},"frame_s":{:.6e},"scatter_occupancy":{:.4},"gather_occupancy":{:.4}"#,
        output.workers,
        load.last.partitions,
        output.terms,
        output.visited,
        times.scatter,
        times.gather,
        times.truncation,
        times.noise,
        times.balance,
        times.frame,
        occupancy(&load.scatter.busy, times.scatter),
        occupancy(&load.gather.busy, gather),
    )?;
    // The debug form of a list of finite numbers is valid JSON.
    writeln!(
        log,
        r#","scatter_balance":{:.4},"gather_balance":{:.4},"combined_s":{:.6e},"combined_occupancy":{:.4},"combined_balance":{:.4},"largest_partition":{},"peak_terms":{},"tasks_taken":{},"scatter_busy_s":{:?},"gather_busy_s":{:?},"combined_busy_s":{:?}}}"#,
        balance(&load.scatter),
        balance(&load.gather),
        times.combined,
        occupancy(&load.combined.busy, times.combined),
        balance(&load.combined),
        load.last.largest,
        load.peak.terms.max(output.terms),
        load.taken,
        load.scatter.busy,
        load.gather.busy,
        load.combined.busy,
    )
}
