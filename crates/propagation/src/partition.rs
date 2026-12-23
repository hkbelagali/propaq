//! One partition of the operator.

use hashbrown::HashTable;
use propaq_core::error::{Error, Result};

use crate::coeff::Coeff;
use crate::hash::hash;

/// A partition is rebuilt if more than one row in this number is removed.
const REBUILD_FRACTION: usize = 4;

/// Unique keys and coefficients in flat columns, with a table from key to row.
pub(crate) struct Partition<C, const W: usize> {
    keys: Vec<[u64; W]>,
    coeffs: Vec<C>,
    rows: HashTable<u32>,
}

impl<C, const W: usize> Default for Partition<C, W> {
    fn default() -> Self {
        Self {
            keys: Vec::new(),
            coeffs: Vec::new(),
            rows: HashTable::new(),
        }
    }
}

/// Reserves space for `additional` items and at most one eighth more than the
/// new length.
fn reserve<T>(column: &mut Vec<T>, additional: usize) {
    let needed = column.len() + additional;
    if needed > column.capacity() {
        column.reserve_exact(additional + needed / 8);
    }
}

impl<C: Coeff, const W: usize> Partition<C, W> {
    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }

    pub(crate) fn keys(&self) -> &[[u64; W]] {
        &self.keys
    }

    pub(crate) fn coeffs(&self) -> &[C] {
        &self.coeffs
    }

    pub(crate) fn columns_mut(&mut self) -> (&[[u64; W]], &mut [C]) {
        (&self.keys, &mut self.coeffs)
    }

    /// Bytes of the key column and of the table.
    pub(crate) fn key_bytes(&self) -> usize {
        self.keys.capacity() * size_of::<[u64; W]>() + self.rows.allocation_size()
    }

    pub(crate) fn find(&self, hash: u64, key: &[u64; W]) -> Option<usize> {
        self.rows
            .find(hash, |&row| self.keys[row as usize] == *key)
            .map(|&row| row as usize)
    }

    pub(crate) fn reserve(&mut self, additional: usize) {
        reserve(&mut self.keys, additional);
        reserve(&mut self.coeffs, additional);
        let keys = &self.keys;
        self.rows
            .reserve(additional, |&row| hash(&keys[row as usize]));
    }

    /// Adds a key that is not in the partition.
    pub(crate) fn push(&mut self, key_hash: u64, key: [u64; W], coeff: C) -> Result<()> {
        let row = u32::try_from(self.keys.len())
            .map_err(|_| Error::Value("a partition cannot hold more than 2^32 terms".into()))?;
        self.keys.push(key);
        self.coeffs.push(coeff);
        let keys = &self.keys;
        self.rows
            .insert_unique(key_hash, row, |&row| hash(&keys[row as usize]));
        Ok(())
    }

    /// Adds `coeff` to a key. Returns the row and true if the key is new.
    pub(crate) fn add(&mut self, key_hash: u64, key: &[u64; W], coeff: C) -> Result<(usize, bool)> {
        if let Some(row) = self.find(key_hash, key) {
            self.coeffs[row].add_assign(coeff);
            return Ok((row, false));
        }
        self.push(key_hash, *key, coeff)?;
        Ok((self.keys.len() - 1, true))
    }

    /// Removes all terms and keeps the allocated space.
    pub(crate) fn clear(&mut self) {
        self.keys.clear();
        self.coeffs.clear();
        self.rows.clear();
    }

    /// Removes the rows in `dead`, which are unique and in increasing order.
    ///
    /// The new row order depends only on the old order and on `dead`.
    pub(crate) fn remove(&mut self, dead: &[u32]) {
        if dead.len() * REBUILD_FRACTION > self.len() {
            self.compact(dead);
            return;
        }
        for &row in dead.iter().rev() {
            self.forget(row);
            let last = (self.keys.len() - 1) as u32;
            if row != last {
                let moved = hash(&self.keys[last as usize]);
                if let Some(slot) = self.rows.find_mut(moved, |&r| r == last) {
                    *slot = row;
                }
            }
            self.keys.swap_remove(row as usize);
            self.coeffs.swap_remove(row as usize);
        }
    }

    fn forget(&mut self, row: u32) {
        let key_hash = hash(&self.keys[row as usize]);
        if let Ok(entry) = self.rows.find_entry(key_hash, |&r| r == row) {
            entry.remove();
        }
    }

    fn compact(&mut self, dead: &[u32]) {
        let is_live = |dead: &mut std::iter::Peekable<std::slice::Iter<'_, u32>>, row: usize| {
            dead.next_if(|&&d| d as usize == row).is_none()
        };
        let (mut row, mut next) = (0, dead.iter().peekable());
        self.keys.retain(|_| {
            row += 1;
            is_live(&mut next, row - 1)
        });
        (row, next) = (0, dead.iter().peekable());
        self.coeffs.retain(|_| {
            row += 1;
            is_live(&mut next, row - 1)
        });
        self.rows.clear();
        let keys = &self.keys;
        for (row, key) in keys.iter().enumerate() {
            // Every row index was a `u32` before the removal.
            self.rows
                .insert_unique(hash(key), row as u32, |&r| hash(&keys[r as usize]));
        }
    }

    /// Divides the partition by one bit of the hash and keeps the row order.
    pub(crate) fn split(self, bit: impl Fn(u64) -> bool) -> Result<[Self; 2]> {
        let upper: Vec<bool> = self.keys.iter().map(|key| bit(hash(key))).collect();
        let count = upper.iter().filter(|&&side| side).count();
        let mut halves = [Self::default(), Self::default()];
        halves[0].reserve(upper.len() - count);
        halves[1].reserve(count);
        for ((key, coeff), side) in self.keys.iter().zip(self.coeffs).zip(upper) {
            halves[usize::from(side)].push(hash(key), *key, coeff)?;
        }
        Ok(halves)
    }

    /// Adds all terms of a partition with other keys.
    pub(crate) fn append(&mut self, other: Self) -> Result<()> {
        self.reserve(other.len());
        for (key, coeff) in other.keys.iter().zip(other.coeffs) {
            self.push(hash(key), *key, coeff)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn filled(count: u64) -> Partition<f64, 2> {
        let mut part = Partition::default();
        for i in 0..count {
            let key = [i, i.wrapping_mul(0x9e37_79b9_7f4a_7c15)];
            part.push(hash(&key), key, i as f64).unwrap();
        }
        part
    }

    fn check(part: &Partition<f64, 2>, expected: &HashMap<u64, f64>) {
        assert_eq!(part.len(), expected.len());
        assert_eq!(part.rows.len(), expected.len());
        for (row, key) in part.keys.iter().enumerate() {
            assert_eq!(part.find(hash(key), key), Some(row));
            assert_eq!(part.coeffs[row], expected[&key[0]]);
        }
    }

    #[test]
    fn removal_keeps_the_table_and_the_columns_consistent() {
        // The first case moves rows and the second case rebuilds the table.
        for step in [7, 2] {
            let mut part = filled(1000);
            let dead: Vec<u32> = (0..1000).step_by(step).collect();
            part.remove(&dead);
            let live = (0..1000u64)
                .filter(|i| i % step as u64 != 0)
                .map(|i| (i, i as f64))
                .collect();
            check(&part, &live);
        }
        let mut part = filled(8);
        part.remove(&[0, 1, 2, 3, 4, 5, 6, 7]);
        check(&part, &HashMap::new());
    }

    #[test]
    fn a_split_and_an_append_keep_all_terms() {
        let all = (0..500u64).map(|i| (i, i as f64)).collect();
        let [mut low, high] = filled(500).split(|h| h >> 45 & 1 == 1).unwrap();
        assert!(low.len() > 150 && high.len() > 150);
        assert!(high.keys.iter().all(|key| hash(key) >> 45 & 1 == 1));
        low.append(high).unwrap();
        check(&low, &all);
    }

    #[test]
    fn an_added_key_is_merged() {
        let mut part = filled(3);
        let key = part.keys[1];
        assert_eq!(part.add(hash(&key), &key, 0.5).unwrap(), (1, false));
        assert_eq!(part.coeffs[1], 1.5);
        assert_eq!(part.add(hash(&[9, 9]), &[9, 9], 2.0).unwrap(), (3, true));
    }
}
