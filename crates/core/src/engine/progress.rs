//! Progress reporting interface for long runs.

/// Receiver of progress updates during a run.
pub trait Progress: Sync {
    /// Number of gates between two updates. It must not be zero.
    fn every(&self) -> usize;
    /// Reports that `advance` more gates are done and `n_terms` terms are live.
    fn tick(&self, advance: usize, n_terms: usize);
    /// Reports progress of a surrogate build, which also counts monomials.
    ///
    /// The default ignores the monomial count and calls [`Progress::tick`].
    fn tick_surrogate(&self, advance: usize, n_terms: usize, _monomials: u128) {
        self.tick(advance, n_terms);
    }
}
