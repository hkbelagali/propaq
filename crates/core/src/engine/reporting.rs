//! Machine-readable phase reports written at the end of a run.

use super::distributed::PhaseStats;
use std::io::Write;

/// Write one engine phase event to a log.
///
/// The event has the fields that all engines share. This engine has no
/// separate time for truncation, noise, frames or changes of the partitions,
/// so those times are zero.
///
/// # Errors
///
/// Returns the log writer error if the event cannot be written.
pub fn write_phase_event(log: &mut impl Write, p: &PhaseStats) -> std::io::Result<()> {
    let occupancy = |busy: f64, wall: f64| busy / (wall.max(1e-12) * p.partitions as f64);
    let gather = p.absorb_seconds + p.claims_seconds;
    writeln!(
        log,
        r#"{{"event":"engine_phases","workers":{},"partitions":{},"terms":{},"visited":{},"scatter_s":{:.6e},"gather_s":{:.6e},"truncation_s":0.0,"noise_s":0.0,"resize_s":0.0,"frame_s":0.0,"scatter_occupancy":{:.4},"gather_occupancy":{:.4}}}"#,
        p.partitions,
        p.partitions,
        p.terms,
        p.visited,
        p.scan_seconds,
        gather,
        occupancy(p.scan_busy_seconds, p.scan_seconds),
        occupancy(p.absorb_busy_seconds + p.claims_busy_seconds, gather),
    )
}
