use std::collections::HashMap;

/// Largest key span a dense factor table may cover.
const DENSE_KEY_SPAN: i64 = 1 << 16;

/// Damping factors by noise key, for one layer. Built by [`KeyedFactors::table_for`].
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
        if (0..self.dense.len() as i64).contains(&i) {
            return self.dense[i as usize];
        }
        self.sparse.get(&key).copied().unwrap_or(self.default)
    }
}

#[derive(Clone)]
pub struct KeyedFactors {
    pub entries: Vec<(i64, Vec<f64>)>,
    pub default: f64,
}
impl KeyedFactors {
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
