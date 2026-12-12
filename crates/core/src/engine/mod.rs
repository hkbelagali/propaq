//! Propagation engine. It holds the partitioned term sums, the gate loop and
//! the run results.

pub mod affinity;
pub mod distributed;
pub(crate) mod noise_action;
pub mod partition;
pub mod progress;
pub mod reporting;
pub mod results;
pub mod run;
