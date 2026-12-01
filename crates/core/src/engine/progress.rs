pub trait Progress: Sync {
    fn every(&self) -> usize;
    fn tick(&self, advance: usize, n_terms: usize);
    fn tick_surrogate(&self, advance: usize, n_terms: usize, _monomials: u128) {
        self.tick(advance, n_terms);
    }
}
