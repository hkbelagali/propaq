#[derive(Clone, Debug, Default)]
pub struct PropagationResult {
    pub n_terms: Vec<usize>,
    pub expectation_value: f64,
    pub sparse_key_bytes: usize,
    pub terms_below_cutoff: usize,
}
