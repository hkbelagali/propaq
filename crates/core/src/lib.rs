//! Basis-independent operator propagation.
//! Some of the propagation architecture was adopted from monoprop.
pub mod algebra;
pub mod engine;
pub mod error;
pub mod io;
pub mod policy;
pub mod storage;
pub use algebra::basis::BasisKind;
pub use algebra::coeff::CoeffRepr;
pub use engine::results::PropagationResult;
pub use policy::term_kernel::{NoiseKernel, TermView, TruncationKernel};
