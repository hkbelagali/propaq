//! Storage for a sum of terms outside a propagation run.

/// Terms with one coefficient each.
///
/// All keys are in one column, in row order. Each key has the same number of
/// words. The layout of the bits belongs to the basis. The sum does not check
/// if two rows have equal keys.
#[derive(Clone, Debug)]
pub struct TermSum<C> {
    n_units: usize,
    width: usize,
    words: Vec<u64>,
    /// One coefficient for each row.
    pub coeffs: Vec<C>,
}

impl<C> TermSum<C> {
    /// Creates an empty sum for keys of `width` words.
    ///
    /// # Panics
    ///
    /// Panics if `width` is zero.
    pub fn new(n_units: usize, width: usize) -> Self {
        assert!(width > 0, "a key has at least one word");
        Self {
            n_units,
            width,
            words: Vec::new(),
            coeffs: Vec::new(),
        }
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        self.coeffs.len()
    }

    /// True if there are no rows.
    pub fn is_empty(&self) -> bool {
        self.coeffs.is_empty()
    }

    /// Size of the system, for example the number of qubits.
    pub fn n_units(&self) -> usize {
        self.n_units
    }

    /// Number of words in one key.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Words of all keys in row order.
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Words of the key in row `row`.
    ///
    /// # Panics
    ///
    /// Panics if there is no such row.
    pub fn key(&self, row: usize) -> &[u64] {
        &self.words[row * self.width..(row + 1) * self.width]
    }

    /// Adds a row. Words that `key` does not have are zero.
    ///
    /// # Panics
    ///
    /// Panics if `key` has more words than the sum permits.
    pub fn push(&mut self, key: &[u64], coeff: C) {
        assert!(key.len() <= self.width, "the key is too wide for the sum");
        self.words.extend_from_slice(key);
        self.coeffs.push(coeff);
        self.words.resize(self.coeffs.len() * self.width, 0);
    }

    /// Bytes that the keys use.
    pub fn key_bytes(&self) -> usize {
        self.words.capacity() * size_of::<u64>()
    }

    /// Returns a sum with the same keys and with converted coefficients.
    pub fn map_coeffs<T>(&self, convert: impl FnMut(&C) -> T) -> TermSum<T> {
        TermSum {
            n_units: self.n_units,
            width: self.width,
            words: self.words.clone(),
            coeffs: self.coeffs.iter().map(convert).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_keep_their_words_and_coefficients() {
        let mut terms = TermSum::new(100, 2);
        terms.push(&[1, 2], 0.5);
        terms.push(&[3], -1.0);
        assert_eq!(
            (terms.len(), terms.key(0), terms.key(1)),
            (2, &[1, 2][..], &[3, 0][..])
        );
        let doubled = terms.map_coeffs(|c| c * 2.0);
        assert_eq!(
            (doubled.words(), &doubled.coeffs[..]),
            (&[1, 2, 3, 0][..], &[1.0, -2.0][..])
        );
    }

    #[test]
    #[should_panic(expected = "too wide")]
    fn a_wide_key_is_refused() {
        TermSum::new(10, 1).push(&[1, 2], 1.0);
    }
}
