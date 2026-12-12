//! Damping factor tables keyed by the noise key of a term.

use std::collections::HashMap;

use crate::error::{Error, Result};

/// Largest key span a dense factor table may cover.
const DENSE_KEY_SPAN: i64 = 1 << 16;

/// Damping factors by noise key for one layer, built by [`KeyedFactors::table_for`].
#[derive(Clone, Debug)]
pub struct KeyTable {
    lo: i64,
    dense: Vec<f64>,
    sparse: HashMap<i64, f64>,
    default: f64,
}

impl KeyTable {
    /// The factor of one key. A key without an entry gets the default.
    #[inline]
    pub fn get(&self, key: i64) -> f64 {
        let i = key.wrapping_sub(self.lo);
        // The dense table holds at most `DENSE_KEY_SPAN + 1` entries, so its
        // length fits in `i64`. The range check makes `i` a valid index.
        if (0..self.dense.len() as i64).contains(&i) {
            return self.dense[i as usize];
        }
        self.sparse.get(&key).copied().unwrap_or(self.default)
    }
}

/// Damping factors by noise key, with one factor per layer.
#[derive(Clone)]
pub struct KeyedFactors {
    /// Pairs of noise key and factors, sorted by key. A factor list holds one
    /// value for all layers or one value per layer. It is not empty.
    entries: Vec<(i64, Vec<f64>)>,
    /// Factor of a key without an entry.
    default: f64,
}
impl KeyedFactors {
    /// Build factors from strictly increasing keys and nonempty layer lists.
    ///
    /// # Errors
    ///
    /// Returns an error for repeated or unsorted keys, or an empty layer list.
    pub fn try_new(entries: Vec<(i64, Vec<f64>)>, default: f64) -> Result<Self> {
        if entries.iter().any(|(_, factors)| factors.is_empty()) {
            return Err(Error::Value("a factor list must not be empty".into()));
        }
        if entries.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
            return Err(Error::Value(
                "noise keys must be unique and sorted in increasing order".into(),
            ));
        }
        Ok(Self { entries, default })
    }

    /// The factor table of one layer.
    pub fn table_for(&self, layer: usize) -> KeyTable {
        let at = |v: &Vec<f64>| v[layer.min(v.len() - 1)];
        let lo = self.entries.first().map_or(0, |e| e.0);
        let hi = self.entries.last().map_or(0, |e| e.0);
        let span = hi.saturating_sub(lo);
        let mut table = KeyTable {
            lo,
            dense: Vec::new(),
            sparse: HashMap::new(),
            default: self.default,
        };
        // `entries` is sorted, so `span` and every `k - lo` are not negative.
        // `span` is below `DENSE_KEY_SPAN` in this branch, so the casts to
        // `usize` are lossless.
        if span < DENSE_KEY_SPAN {
            table.dense = vec![self.default; (span + 1) as usize];
            for (k, v) in &self.entries {
                table.dense[(k - lo) as usize] = at(v);
            }
        } else {
            for (k, v) in &self.entries {
                table.sparse.insert(*k, at(v));
            }
        }
        table
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn construction_rejects_invalid_factor_lists_and_key_order() {
        assert!(KeyedFactors::try_new(vec![(0, vec![])], 1.0).is_err());
        assert!(KeyedFactors::try_new(vec![(2, vec![1.0]), (1, vec![1.0])], 1.0).is_err());
        assert!(KeyedFactors::try_new(vec![(2, vec![1.0]), (2, vec![1.0])], 1.0).is_err());
    }

    #[test]
    fn dense_and_sparse_tables_repeat_the_final_layer() {
        for (low, high) in [(-2, 1), (0, DENSE_KEY_SPAN), (i64::MIN, i64::MAX)] {
            let factors =
                KeyedFactors::try_new(vec![(low, vec![0.1, 0.2]), (high, vec![0.3])], 0.9).unwrap();
            let table = factors.table_for(10);
            assert_eq!(table.get(low), 0.2);
            assert_eq!(table.get(high), 0.3);
            assert_eq!(table.get(high - 1), 0.9);
        }
        assert_eq!(
            KeyedFactors::try_new(vec![], 0.7)
                .unwrap()
                .table_for(0)
                .get(0),
            0.7
        );
    }
}
