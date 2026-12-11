//! Logging for the general runtime surrogate builder.

use pyo3::prelude::*;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};

/// Replays collected gate and merge records into the verbose log.
pub(crate) fn write_merge_log(
    log_filename: Option<&str>,
    log_every: usize,
    gates: &[propaq_surrogate::build::GateRecord],
    merges: &[propaq_surrogate::build::MergeRecord],
    phases: &propaq_core::engine::distributed::PhaseStats,
) -> PyResult<()> {
    let Some(filename) = log_filename else {
        return Ok(());
    };
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(filename)
        .map_err(|error| pyo3::exceptions::PyIOError::new_err(error.to_string()))?;
    let mut log = BufWriter::new(file);
    let every = log_every.max(1);
    for gate in gates.iter().filter(|gate| gate.gate_idx % every == 0) {
        let qiskit_gate_idx = gate
            .qiskit_gate_idx
            .map_or_else(|| "null".to_string(), |value| value.to_string());
        let _ = writeln!(
            log,
            r#"{{"event":"gate","gate_idx":{},"layer_idx":{},"qiskit_gate_idx":{},"terms":{},"monomials":{},"ms_per_gate":{:.3e}}}"#,
            gate.gate_idx,
            gate.layer_idx,
            qiskit_gate_idx,
            gate.terms,
            gate.monomials,
            gate.ms_per_gate
        );
    }
    for merge in merges.iter().filter(|merge| merge.gate_idx % every == 0) {
        let terms_discarded = merge.terms_before.saturating_sub(merge.terms_after);
        let monomials_discarded = merge.monomials_before.saturating_sub(merge.monomials_after);
        let qiskit_gate_idx = merge
            .qiskit_gate_idx
            .map_or_else(|| "null".to_string(), |value| value.to_string());
        let frequency = merge
            .frequency
            .map_or_else(|| "null".to_string(), |value| value.to_string());
        let weight = merge
            .weight
            .map_or_else(|| "null".to_string(), |value| value.to_string());
        let coefficient = merge
            .coefficient
            .map_or_else(|| "null".to_string(), |value| format!("{value:.6e}"));
        let _ = writeln!(
            log,
            r#"{{"event":"surrogate_merge","gate_idx":{},"layer_idx":{},"qiskit_gate_idx":{},"trigger":"{}","terms_before":{},"terms_after":{},"terms_discarded":{},"monomials_before":{},"monomials_after":{},"monomials_discarded":{},"frequency":{},"weight":{},"coefficient":{},"elapsed_ms":{:.3e}}}"#,
            merge.gate_idx,
            merge.layer_idx,
            qiskit_gate_idx,
            merge.trigger,
            merge.terms_before,
            merge.terms_after,
            terms_discarded,
            merge.monomials_before,
            merge.monomials_after,
            monomials_discarded,
            frequency,
            weight,
            coefficient,
            merge.elapsed_ms,
        );
    }
    propaq_core::engine::reporting::write_phase_event(&mut log, phases);
    Ok(())
}
