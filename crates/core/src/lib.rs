//! Compiled bases, policies, term files and shared types of propaq.
//!
//! The crate does not propagate operators. The crate `propaq-propagation` has
//! the engine, which uses the types of this crate.
//!
//! # Platform support
//!
//! The crate supports 64-bit targets only. Term counts, key widths and file
//! offsets are converted between `u64` and `usize` in many places. A
//! compile-time check below rejects other targets, so these conversions are
//! lossless.

#[cfg(not(target_pointer_width = "64"))]
compile_error!("propaq-core supports 64-bit targets only");

pub mod algebra;
pub mod engine;
pub mod error;
pub mod io;
pub mod policy;
#[cfg(feature = "runtime-profiling")]
pub mod profiling;
pub mod terms;
pub use algebra::kind::BasisKind;
pub use engine::results::PropagationResult;
pub use policy::term_kernel::{NoiseKernel, TermView, TruncationKernel};
