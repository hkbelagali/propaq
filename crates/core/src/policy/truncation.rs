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
    /// When set, fully replaces the weight/coefficient cutoff comparison
    /// in `kernels::truncate` with the plugin's own per-term decision.
    pub native: Option<std::sync::Arc<dyn crate::policy::term_kernel::TruncationKernel>>,
}
