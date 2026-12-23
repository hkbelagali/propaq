//! Hash partition engine for Heisenberg propagation in any operator basis.
//!
//! The operator is a set of unique keys, each with one coefficient. The engine
//! divides the keys between partitions by a hash. One thread at a time owns a
//! partition. A gate has two phases.
//!
//! 1. Each partition reads its terms and puts contributions to other rows into
//!    its outbox, in the order of their destination partitions.
//! 2. Each destination partition adds the contributions that it receives and
//!    applies the truncation limits to merged coefficients.
//!
//! The number of partitions and the order of all additions depend on the
//! operator, and not on the number of threads. The results are thus equal, bit
//! by bit, for all thread counts. Policies with call-order counters are an
//! exception.
//!
//! A basis supplies its algebra through [`KeyAlgebra`]. The entry point is
//! [`run`].
//!
//! # Origin
//!
//! The partition maps, the outboxes and the parallel exchange come from the
//! propaq engine at commit `62cb040c`. The exchange is a radix partition step
//! as in parallel hash joins (Balkesen et al., ICDE 2013).
//! The file `README.md` of this crate lists the origin of each idea.

mod algebra;
mod coeff;
mod engine;
mod exchange;
mod frame;
mod hash;
mod hook;
mod load;
mod noise;
mod partition;
mod prefetch;
mod table;
mod team;
mod truncation;

pub use algebra::{Action, Angle, Caps, Factor, KeyAlgebra, Scratch};
pub use coeff::Coeff;
pub use engine::{run, Gate, Inputs, Options, Output, PhaseTimes};
pub use hook::{
    GateRecord, Hook, NoHook, Operator, Retain, Trigger, TruncationRecord, Update, Visit,
};
pub use load::{Load, PartitionSizes, PhaseLoad};
