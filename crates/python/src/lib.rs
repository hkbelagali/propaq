//! Python-facing adapters for the shared propagation engine.

extern crate self as propaq_python;
/// Built-in term types and native engine adapters.
#[cfg(feature = "builtin")]
pub mod builtin;
/// Basis layouts and coefficient conversions at the Python boundary.
pub mod codec;
pub mod compiled;
/// Bound compiler-produced noise and truncation policies.
pub mod compiled_policy;
/// Preserve and translate errors across Python and Rust.
pub mod error;
pub mod helpers;
#[cfg(feature = "hybrid")]
pub mod hybrid;
/// Python settings for JSON-lines gate logging.
pub mod logger;
/// Read and validate Python circuit rotations.
pub mod lowering;
mod macros;
pub mod noise;
pub mod noise_resolver;
/// Parameter codecs and typed runner selection.
pub mod parameter;
pub mod progress;
/// Native propagation orchestration and streamed gate records.
pub mod propagation;
pub mod raw_basis;
pub mod results;
/// Typed run inputs and shared engine dispatch.
pub mod run;
pub mod run_config;
pub mod runtime;
/// Lazy basis-specific term file readers.
pub mod streamer;
/// Symbolic model bindings and construction.
#[cfg(feature = "surrogate")]
pub mod surrogate;
/// Term file adapters with Python error conversion.
pub mod term_io;
/// Mutable native term containers and their codecs.
pub mod terms;
pub mod truncators;
pub use compiled::CompiledBasis;
pub use compiled_policy::{CompiledNoisePolicy, CompiledTruncationPolicy};
pub use logger::Logger;
pub use noise::{GateNoiseModel, KeyedNoiseModel, UniformNoiseModel};
pub use results::PropagationResult;
pub use runtime::{RuntimePropagator, RuntimeTermStreamer, RuntimeTermSum};
pub use truncators::{
    reject_numerical_only, reject_surrogate_only, resolve_config, resolve_truncation,
    ResolvedConfig,
};
pub use truncators::{
    CoefficientTruncator, FrequencyTruncator, Simplify, TermBudget, TruncationPolicy, Truncator,
    WeightTruncator,
};
