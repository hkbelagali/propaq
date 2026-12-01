#[cfg(feature = "builtin")]
pub mod builtin;
pub mod general;
pub mod model;
pub mod propagator;
pub mod raw;
pub mod truncation;
#[cfg(feature = "builtin")]
pub use builtin::{MajoranaSurrogatePropagator, PauliSurrogatePropagator};
#[cfg(feature = "builtin")]
pub use model::{MajoranaSurrogateModel, PauliSurrogateModel};
pub use propaq_surrogate::build;
pub use truncation::FrequencyTruncationPolicy;
