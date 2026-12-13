//! Truncation settings after resolution to one flat configuration.

/// Truncation settings of a run, collapsed from a pipeline of truncators.
#[derive(Default, Clone)]
pub struct ResolvedConfig {
    /// Highest trigonometric frequency kept in symbolic coefficients.
    pub frequency: Option<usize>,
    /// Smallest coefficient magnitude kept.
    pub coefficient: Option<f64>,
    /// Largest term weight kept.
    pub weight: Option<u32>,
    /// Number of live terms below which no lossy truncation runs.
    pub min_terms: Option<usize>,
    /// Simplifies symbolic coefficients after each truncation step.
    pub simplify: bool,
    /// A per-term predicate that applies with the built-in cutoffs.
    pub compiled: Option<std::sync::Arc<dyn crate::policy::term_kernel::TruncationKernel>>,
}
