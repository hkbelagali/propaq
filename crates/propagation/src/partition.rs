//! One partition of the operator.

use propaq_core::error::{Error, Result};

use crate::coeff::Coeff;
use crate::exchange::{Arrival, Parcel, RowSet};
use crate::flags::{Block, Flags};
use crate::hash::hash;
use crate::prefetch::prefetch;
use crate::table::Table;

/// The table is rebuilt if more than one row in this number is removed.
const REBUILD_FRACTION: usize = 4;

/// Keys whose memory accesses overlap in time.
///
/// Searches and insertions use group prefetching. They do one step for all
/// keys of a group and load the memory of the next step into the cache. The
/// method is from S. Chen, A. Ailamaki, P. B. Gibbons and T. C. Mowry,
/// "Improving Hash Join Performance through Prefetching", Proceedings of the
/// 20th International Conference on Data Engineering (ICDE 2004), section 4.
/// See <https://www.pdl.cmu.edu/ftp/Database/icde04.pdf>.
const GROUP: usize = 32;

/// Unique keys and coefficients in flat columns, with a table from key to row.
pub(crate) struct Partition<C, const W: usize> {
    keys: Vec<[u64; W]>,
    coeffs: Vec<C>,
    table: Table,
    /// Commutation flags of each row. The list is empty without a block.
    flags: Vec<Flags>,
    /// Index of the block of the flags.
    block: Option<usize>,
}

impl<C, const W: usize> Default for Partition<C, W> {
    fn default() -> Self {
        Self {
            keys: Vec::new(),
            coeffs: Vec::new(),
            table: Table::default(),
            flags: Vec::new(),
            block: None,
        }
    }
}

/// Makes space for `additional` items and at most one eighth more than the
/// new length.
///
/// The new space comes from the memory pool of the current thread. A
/// reallocation keeps the pool of the first thread, and other threads then
/// wait for its lock.
fn reserve<T>(column: &mut Vec<T>, additional: usize) {
    let needed = column.len() + additional;
    if needed > column.capacity() {
        let mut larger = Vec::with_capacity(needed + needed / 8);
        larger.append(column);
        *column = larger;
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

    /// Returns the keys, the coefficients, and the flags.
    pub(crate) fn flagged_columns_mut(&mut self) -> (&[[u64; W]], &mut [C], &[Flags]) {
        (&self.keys, &mut self.coeffs, &self.flags)
    }

    /// Returns the index of the block of the flags.
    pub(crate) fn block(&self) -> Option<usize> {
        self.block
    }

    /// Computes the flags for `block` if the partition does not have them. The
    /// function removes the flags if there is no block.
    ///
    /// The function compares only the indices of the blocks.
    pub(crate) fn follow(&mut self, block: Option<&Block<W>>) {
        let index = block.map(Block::index);
        if self.block == index {
            return;
        }
        self.flags.clear();
        if let Some(block) = block {
            reserve(&mut self.flags, self.keys.len());
            self.flags
                .extend(self.keys.iter().map(|key| block.flags(key)));
        }
        self.block = index;
    }

    /// Bytes of the key column and of the table.
    pub(crate) fn key_bytes(&self) -> usize {
        self.keys.capacity() * size_of::<[u64; W]>() + self.table.bytes()
    }

    fn find(&self, hash: u64, key: &[u64; W]) -> Option<usize> {
        self.table.find(hash, |row| self.keys[row] == *key)
    }

    /// Makes space for `additional` new keys.
    fn reserve(&mut self, additional: usize) -> Result<()> {
        self.reserve_columns(additional)?;
        if !self.table.has_space(additional) {
            self.rebuild(self.keys.len() + additional);
        }
        Ok(())
    }

    /// Builds a table with space for `rows` rows from the key column.
    fn rebuild(&mut self, rows: usize) {
        self.table.reset(rows);
        self.index(0);
    }

    fn reserve_columns(&mut self, additional: usize) -> Result<()> {
        let rows = self.keys.len() + additional;
        // The table has at most 2^32 slots.
        if rows > 1 << 31 {
            return Err(Error::Value(
                "a partition cannot hold more than 2^31 terms".into(),
            ));
        }
        reserve(&mut self.keys, additional);
        reserve(&mut self.coeffs, additional);
        if self.block.is_some() {
            reserve(&mut self.flags, additional);
        }
        Ok(())
    }

    /// Adds the rows from `first` to the table, which must have space.
    fn index(&mut self, first: usize) {
        let mut hashes = [0; GROUP];
        // `reserve_columns` limits the number of rows to 2^31.
        for (group, start) in self.keys[first..]
            .chunks(GROUP)
            .zip((first as u32..).step_by(GROUP))
        {
            for (key, hash_of) in group.iter().zip(&mut hashes) {
                *hash_of = hash(key);
                self.table.prefetch(*hash_of);
            }
            for (&hash_of, row) in hashes[..group.len()].iter().zip(start..) {
                self.table.insert(hash_of, row);
            }
        }
    }

    /// Adds `coeff` to a key. A new key removes the flags of the partition.
    pub(crate) fn add(&mut self, key: &[u64; W], coeff: C) -> Result<()> {
        let key_hash = hash(key);
        if let Some(row) = self.find(key_hash, key) {
            self.coeffs[row].add_assign(coeff);
            return Ok(());
        }
        self.follow(None);
        self.reserve(1)?;
        self.table.insert(key_hash, self.keys.len() as u32);
        self.keys.push(*key);
        self.coeffs.push(coeff);
        Ok(())
    }

    /// Adds contributions to the terms and records the rows that changed.
    ///
    /// If `arrivals` is a list, all keys in `parcels` are different, and the
    /// contributions with new keys go to the list. Otherwise the function adds
    /// a row for each new key.
    pub(crate) fn merge<'p>(
        &mut self,
        parcels: impl Iterator<Item = (&'p Parcel<C, W>, &'p Flags)>,
        changed: &mut RowSet,
        mut arrivals: Option<&mut Vec<Arrival<C, W>>>,
    ) -> Result<()> {
        let mut parcels = parcels.inspect(|(parcel, _)| prefetch(std::slice::from_ref(*parcel), 0));
        let mut hashes = [0; GROUP];
        let mut candidates = [None; GROUP];
        while let Some(first) = parcels.next() {
            let mut group = [first; GROUP];
            let mut count = 1;
            for (place, parcel) in group[1..].iter_mut().zip(&mut parcels) {
                *place = parcel;
                count += 1;
            }
            let group = &group[..count];
            for ((parcel, _), hash_of) in group.iter().zip(&mut hashes) {
                *hash_of = hash(&parcel.key);
                self.table.prefetch(*hash_of);
            }
            for (candidate, &hash_of) in candidates.iter_mut().zip(&hashes[..group.len()]) {
                *candidate = self.table.find(hash_of, |_| true);
                if let Some(row) = *candidate {
                    prefetch(&self.keys, row);
                    prefetch(&self.coeffs, row);
                }
            }
            let mut inserted = false;
            for ((&(parcel, flags), &hash_of), &candidate) in
                group.iter().zip(&hashes).zip(&candidates)
            {
                let row = match candidate {
                    Some(row) if self.keys[row] == parcel.key => Some(row),
                    None if !inserted => None,
                    // Another row has the same tag, or the group added a row.
                    _ => self.find(hash_of, &parcel.key),
                };
                if let Some(row) = row {
                    self.coeffs[row].add_assign(parcel.coeff.clone());
                    changed.insert(row);
                } else if let Some(arrivals) = &mut arrivals {
                    if !parcel.coeff.is_zero() {
                        arrivals.push(Arrival {
                            key: parcel.key,
                            coeff: parcel.coeff.clone(),
                            flags: *flags,
                        });
                    }
                } else {
                    changed.insert(self.keys.len());
                    self.add(&parcel.key, parcel.coeff.clone())?;
                    inserted = true;
                }
            }
        }
        Ok(())
    }

    /// Removes all terms and keeps the allocated space.
    pub(crate) fn clear(&mut self) {
        self.keys.clear();
        self.follow(None);
        self.coeffs.clear();
        self.table.reset(0);
    }

    /// Removes the rows in `dead`, which are unique and in increasing order,
    /// and adds the terms in `arrivals`, whose keys are new.
    ///
    /// New terms use the rows of removed terms first. The new row order
    /// depends only on the old order and on the arguments.
    pub(crate) fn replace(
        &mut self,
        dead: &[u32],
        arrivals: &mut Vec<Arrival<C, W>>,
    ) -> Result<()> {
        if dead.len() * REBUILD_FRACTION > self.len() {
            self.compact(dead);
            self.reserve_columns(arrivals.len())?;
            self.extend(arrivals.drain(..));
            self.rebuild(self.keys.len());
            return Ok(());
        }
        self.reserve(arrivals.len())?;
        let shared = dead.len().min(arrivals.len());
        let (reused, dead) = dead.split_at(shared);
        let mut arrivals = arrivals.drain(..);
        let mut hashes = [(0, 0); GROUP];
        for rows in reused.chunks(GROUP) {
            for ((&row, arrival), hashes) in rows.iter().zip(arrivals.as_slice()).zip(&mut hashes) {
                *hashes = (hash(&self.keys[row as usize]), hash(&arrival.key));
                self.table.prefetch(hashes.0);
                self.table.prefetch(hashes.1);
            }
            for ((&row, arrival), &(old, new)) in rows.iter().zip(&mut arrivals).zip(&hashes) {
                self.table.remove(old, row);
                self.table.insert(new, row);
                self.keys[row as usize] = arrival.key;
                if self.block.is_some() {
                    self.flags[row as usize] = arrival.flags;
                }
                self.coeffs[row as usize] = arrival.coeff;
            }
        }
        let first = self.keys.len();
        self.extend(arrivals);
        self.index(first);
        self.remove(dead);
        Ok(())
    }

    fn extend(&mut self, terms: impl Iterator<Item = Arrival<C, W>>) {
        for term in terms {
            if self.block.is_some() {
                self.flags.push(term.flags);
            }
            self.keys.push(term.key);
            self.coeffs.push(term.coeff);
        }
    }

    /// Moves the last rows into the rows in `dead`.
    fn remove(&mut self, dead: &[u32]) {
        for &row in dead.iter().rev() {
            self.table.remove(hash(&self.keys[row as usize]), row);
            let last = (self.keys.len() - 1) as u32;
            if row != last {
                let moved = hash(&self.keys[last as usize]);
                self.table.renumber(moved, last, row);
            }
            if self.block.is_some() {
                self.flags.swap_remove(row as usize);
            }
            self.keys.swap_remove(row as usize);
            self.coeffs.swap_remove(row as usize);
        }
    }

    /// Removes rows from the columns and does not change the table.
    fn compact(&mut self, dead: &[u32]) {
        let is_live = |dead: &mut std::iter::Peekable<std::slice::Iter<'_, u32>>, row: usize| {
            dead.next_if(|&&d| d as usize == row).is_none()
        };
        let (mut row, mut next) = (0, dead.iter().peekable());
        self.flags.retain(|_| {
            row += 1;
            is_live(&mut next, row - 1)
        });
        (row, next) = (0, dead.iter().peekable());
        self.keys.retain(|_| {
            row += 1;
            is_live(&mut next, row - 1)
        });
        (row, next) = (0, dead.iter().peekable());
        self.coeffs.retain(|_| {
            row += 1;
            is_live(&mut next, row - 1)
        });
    }

    /// Divides the partition by one bit of the hash and keeps the row order.
    pub(crate) fn split(self, bit: impl Fn(u64) -> bool) -> Result<[Self; 2]> {
        let upper: Vec<bool> = self.keys.iter().map(|key| bit(hash(key))).collect();
        let count = upper.iter().filter(|&&side| side).count();
        let mut halves = [Self::default(), Self::default()];
        halves[0].reserve(upper.len() - count)?;
        halves[1].reserve(count)?;
        for ((key, coeff), side) in self.keys.into_iter().zip(self.coeffs).zip(upper) {
            halves[usize::from(side)].keys.push(key);
            halves[usize::from(side)].coeffs.push(coeff);
        }
        halves.iter_mut().for_each(|half| half.index(0));
        Ok(halves)
    }

    /// Adds all terms of a partition with other keys and removes the flags.
    pub(crate) fn append(&mut self, mut other: Self) -> Result<()> {
        self.follow(None);
        self.reserve(other.len())?;
        let first = self.keys.len();
        self.keys.append(&mut other.keys);
        self.coeffs.append(&mut other.coeffs);
        self.index(first);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn key(i: u64) -> [u64; 2] {
        [i, i.wrapping_mul(0x9e37_79b9_7f4a_7c15)]
    }

    fn parcel(i: u64, coeff: f64) -> Parcel<f64, 2> {
        Parcel { key: key(i), coeff }
    }

    fn block() -> Block<2> {
        Block::new(3, &[key(1), key(2), key(77), key(1000)])
    }

    fn arrival(i: u64, coeff: f64) -> Arrival<f64, 2> {
        Arrival {
            key: key(i),
            coeff,
            flags: block().flags(&key(i)),
        }
    }

    fn filled(count: u64) -> Partition<f64, 2> {
        let mut part = Partition::default();
        for i in 0..count {
            part.add(&key(i), i as f64).unwrap();
        }
        part
    }

    fn check(part: &Partition<f64, 2>, expected: &HashMap<u64, f64>) {
        assert_eq!(part.len(), expected.len());
        assert_eq!(part.coeffs.len(), expected.len());
        assert_eq!(part.table.len(), expected.len());
        for (row, key) in part.keys.iter().enumerate() {
            assert_eq!(part.find(hash(key), key), Some(row));
            assert_eq!(part.coeffs[row], expected[&key[0]]);
        }
        let flags = part.keys.iter().map(|key| block().flags(key));
        match part.block() {
            Some(_) => assert!(part.flags.iter().copied().eq(flags)),
            None => assert!(part.flags.is_empty()),
        }
    }

    #[test]
    fn replacement_keeps_the_table_and_the_columns_consistent() {
        // The cases have more removals, more arrivals, a rebuild and no change.
        for flagged in [false, true] {
            for (step, count) in [(7, 20), (50, 900), (2, 100), (2000, 0), (1, 0)] {
                let mut part = filled(1000);
                part.follow(flagged.then(block).as_ref());
                let dead: Vec<u32> = (0..1000).step_by(step).collect();
                let dead = if step == 2000 { &[][..] } else { &dead };
                let mut arrivals = (2000..2000 + count).map(|i| arrival(i, 0.5)).collect();
                part.replace(dead, &mut arrivals).unwrap();
                assert!(arrivals.is_empty());
                let expected = (0..1000u64)
                    .filter(|&i| !dead.contains(&(i as u32)))
                    .map(|i| (i, i as f64))
                    .chain((2000..2000 + count).map(|i| (i, 0.5)))
                    .collect();
                check(&part, &expected);
                assert_eq!(part.block().is_some(), flagged);
            }
        }
    }

    #[test]
    fn repeated_replacement_does_not_fill_the_table_with_markers() {
        let mut part = filled(1000);
        for round in 0..200u64 {
            let dead: Vec<u32> = (0..100).map(|i| i * 10).collect();
            let first = 1000 + round * 100;
            let mut arrivals = (first..first + 100).map(|i| arrival(i, 1.0)).collect();
            part.replace(&dead, &mut arrivals).unwrap();
        }
        assert_eq!((part.len(), part.table.len()), (1000, 1000));
        assert!(part.key_bytes() < 1000 * 16 * 2);
        for (row, key) in part.keys.iter().enumerate() {
            assert_eq!(part.find(hash(key), key), Some(row));
        }
    }

    #[test]
    fn a_partition_has_the_flags_of_the_last_block() {
        let mut part = filled(100);
        part.follow(Some(&Block::new(2, &[key(5)])));
        part.follow(Some(&block()));
        let expected = (0..100u64).map(|i| (i, i as f64)).collect();
        check(&part, &expected);
        assert_eq!(part.block(), Some(3));
        // An added row has no flags.
        part.add(&key(200), 1.0).unwrap();
        assert_eq!((part.block(), part.flags.len()), (None, 0));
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
    fn a_merge_adds_equal_keys_or_returns_new_keys() {
        let mut part = filled(3);
        let (mut changed, mut arrivals) = (RowSet::default(), Vec::new());
        let parcels = [parcel(1, 0.5), parcel(9, 2.0), parcel(8, 0.0)];
        part.merge(
            parcels.iter().zip(&[1, 2, 3]),
            &mut changed,
            Some(&mut arrivals),
        )
        .unwrap();
        assert_eq!(part.coeffs, [0.0, 1.5, 2.0]);
        assert_eq!((arrivals.len(), arrivals[0].key), (1, key(9)));
        assert_eq!(arrivals[0].flags, 2);

        // The repeated new keys are in one group.
        let parcels = [parcel(9, 2.0), parcel(1, 1.0), parcel(9, 0.5)];
        part.merge(parcels.iter().zip(&[1, 2, 3]), &mut changed, None)
            .unwrap();
        assert_eq!(part.coeffs, [0.0, 2.5, 2.0, 2.5]);
        assert_eq!(changed.iter().collect::<Vec<_>>(), [1, 3]);
    }
}
