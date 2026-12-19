//! Logging for the general runtime surrogate builder.

use pyo3::prelude::*;
use std::fs::OpenOptions;
use std::io::{self, BufWriter, Write};

/// Replays collected gate and merge records into the verbose log.
pub(crate) fn write_merge_log(
    log_filename: Option<&str>,
    log_every: usize,
    gates: &[propaq_surrogate::reporting::GateRecord],
    merges: &[propaq_surrogate::reporting::MergeRecord],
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
    write_merge_records(&mut log, log_every, gates, merges, phases)
        .map_err(|error| pyo3::exceptions::PyIOError::new_err(error.to_string()))
}

fn write_merge_records<W: Write>(
    log: &mut BufWriter<W>,
    log_every: usize,
    gates: &[propaq_surrogate::reporting::GateRecord],
    merges: &[propaq_surrogate::reporting::MergeRecord],
    phases: &propaq_core::engine::distributed::PhaseStats,
) -> io::Result<()> {
    let every = log_every.max(1);
    for gate in gates.iter().filter(|gate| gate.gate_idx % every == 0) {
        let qiskit_gate_idx = gate
            .qiskit_gate_idx
            .map_or_else(|| "null".to_string(), |value| value.to_string());
        writeln!(
            log,
            r#"{{"event":"gate","gate_idx":{},"layer_idx":{},"qiskit_gate_idx":{},"terms":{},"monomials":{},"ms_per_gate":{:.3e}}}"#,
            gate.gate_idx,
            gate.layer_idx,
            qiskit_gate_idx,
            gate.terms,
            gate.monomials,
            gate.ms_per_gate
        )?;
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
        writeln!(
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
        )?;
    }
    propaq_core::engine::reporting::write_phase_event(log, phases)?;
    log.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FullDevice;

    impl Write for FullDevice {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("no space left on device"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn buffered_log_propagates_flush_errors() {
        let mut log = BufWriter::new(FullDevice);
        let result = write_merge_records(
            &mut log,
            1,
            &[],
            &[],
            &propaq_core::engine::distributed::PhaseStats::default(),
        );
        assert!(result.is_err());
    }
}
