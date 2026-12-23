//! Measurement of the division of work between the threads.

use propaq_core::error::Result;

use crate::team::Team;

/// Busy time of the threads in one kind of phase.
///
/// Busy time is the time in the work on partitions. It does not include the
/// time in which a thread waits.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhaseLoad {
    /// Busy time of each thread in seconds, summed over all phases.
    pub busy: Vec<f64>,
    /// Busy time of the busiest thread in each phase, summed over all phases.
    pub largest: f64,
    /// Mean busy time of the threads in each phase, summed over all phases.
    pub mean: f64,
}

impl PhaseLoad {
    /// Adds the load of `work`.
    pub(crate) fn measure<T>(
        &mut self,
        team: &Team,
        work: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        team.take_busy();
        let result = work();
        let busy = team.take_busy();
        self.busy.resize(busy.len(), 0.0);
        for (total, busy) in self.busy.iter_mut().zip(&busy) {
            *total += busy;
        }
        self.largest += busy.iter().copied().fold(0.0, f64::max);
        self.mean += busy.iter().sum::<f64>() / busy.len() as f64;
        result
    }
}

/// Sizes of the partitions at one time.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PartitionSizes {
    /// Number of partitions.
    pub partitions: usize,
    /// Number of terms in all partitions.
    pub terms: usize,
    /// Number of terms in the largest partition.
    pub largest: usize,
}

impl PartitionSizes {
    /// Mean number of terms in a partition.
    pub fn mean(&self) -> f64 {
        self.terms as f64 / self.partitions.max(1) as f64
    }
}

/// Division of the work between the threads in one run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Load {
    /// Application of gates to the terms of each partition.
    pub scatter: PhaseLoad,
    /// Addition of contributions and all truncation passes.
    pub gather: PhaseLoad,
    /// Passes that complete one gate and start the next gate.
    pub combined: PhaseLoad,
    /// Application of deferred Clifford rotations to the terms. Its two steps
    /// count as one phase.
    pub frame: PhaseLoad,
    /// Partition sizes at the end of the run.
    pub last: PartitionSizes,
    /// Partition sizes after the gate with the largest number of terms. The
    /// number of terms is zero if the circuit has no gates.
    pub peak: PartitionSizes,
    /// Partition tasks that a thread did for the home thread of the partition.
    /// All phases of the run count.
    pub taken: usize,
}
