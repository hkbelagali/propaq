//! Basis-independent operator propagation.
//!
//! The engine propagates a sparse sum of basis strings through a circuit of
//! rotations in the Heisenberg picture. A basis is a type that implements
//! [`algebra::basis::Basis`]. The main entry point is
//! [`engine::run::run_at_width`], which applies the gates of a circuit to an
//! observable and returns the final terms or an expectation value. Some of
//! the propagation architecture was adopted from monoprop.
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
pub mod storage;
pub mod terms;
pub use algebra::coeff::CoeffRepr;
pub use algebra::kind::BasisKind;
pub use engine::results::PropagationResult;
pub use policy::term_kernel::{NoiseKernel, TermView, TruncationKernel};
