#[derive(Default, Clone)]
pub struct ResolvedConfig {
    pub frequency: Option<usize>,
    pub coefficient: Option<f64>,
    pub weight: Option<u32>,
    pub min_terms: Option<usize>,
    pub simplify: bool,
    /// When set, fully replaces the weight/coefficient cutoff comparison
    /// in `kernels::truncate` with the plugin's own per-term decision.
    pub native: Option<std::sync::Arc<dyn crate::policy::term_kernel::TruncationKernel>>,
}
