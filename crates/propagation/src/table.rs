//! Hash table from keys to rows with 32-bit slots.

use crate::prefetch::prefetch;

/// A slot that never held a row since the last rebuild.
const EMPTY: u32 = u32::MAX;

/// A slot whose row was removed.
const REMOVED: u32 = u32::MAX - 1;

/// Smallest number of slots.
const MIN_SLOTS: usize = 8;

/// Open addressing table with linear probing.
///
/// The number of slots is a power of two. The low bits of a slot hold the row
/// and the other bits hold a tag, which is a part of the hash. The table does
/// not hold keys. The caller compares the key of each row that has the tag.
///
/// Rows must be less than the number of rows for which the caller reserved
/// space. At most three quarters of the slots are in use, so a row is always
/// less than the row bits of [`EMPTY`] and [`REMOVED`].
pub(crate) struct Table {
    slots: Vec<u32>,
    /// Slots that are not [`EMPTY`].
    used: usize,
}

impl Default for Table {
    fn default() -> Self {
        Self {
            slots: vec![EMPTY; MIN_SLOTS],
            used: 0,
        }
    }
}

impl Table {
    pub(crate) fn bytes(&self) -> usize {
        self.slots.capacity() * size_of::<u32>()
    }

    /// Mask of the row bits. The number of slots is at most 2^32.
    fn mask(&self) -> u32 {
        (self.slots.len() - 1) as u32
    }

    /// Returns the first slot index and the tag of a hash.
    fn home(&self, hash: u64) -> (usize, u32) {
        let mask = self.mask();
        (hash as usize & mask as usize, (hash >> 32) as u32 & !mask)
    }

    /// Loads the first slot of a hash into the cache.
    #[inline]
    pub(crate) fn prefetch(&self, hash: u64) {
        prefetch(&self.slots, self.home(hash).0);
    }

    /// Returns the first row with the tag of `hash` that `matches` accepts.
    #[inline]
    pub(crate) fn find(&self, hash: u64, mut matches: impl FnMut(usize) -> bool) -> Option<usize> {
        let mask = self.mask();
        let (mut index, tag) = self.home(hash);
        loop {
            let slot = self.slots[index];
            if slot == EMPTY {
                return None;
            }
            if slot & !mask == tag && slot != REMOVED {
                let row = (slot & mask) as usize;
                if matches(row) {
                    return Some(row);
                }
            }
            index = (index + 1) & mask as usize;
        }
    }

    /// True if the table has space for `additional` rows.
    pub(crate) fn has_space(&self, additional: usize) -> bool {
        self.used + additional <= self.slots.len() / 4 * 3
    }

    /// Removes all rows and makes space for `rows` rows.
    ///
    /// The size changes only if it is too small or more than four times too
    /// large. The new size leaves a margin before the next rebuild.
    pub(crate) fn reset(&mut self, rows: usize) {
        let wanted = (rows + rows / 2 + rows / 8)
            .next_power_of_two()
            .max(MIN_SLOTS);
        let count = self.slots.len();
        if wanted > count || wanted * 4 < count {
            self.slots = vec![EMPTY; wanted];
        } else if self.used > 0 {
            self.slots.fill(EMPTY);
        }
        self.used = 0;
    }

    /// Adds a row whose key is not in the table. The table must have space.
    #[inline]
    pub(crate) fn insert(&mut self, hash: u64, row: u32) {
        debug_assert!(row < self.mask() - 1);
        let (mut index, tag) = self.home(hash);
        while self.slots[index] < REMOVED {
            index = (index + 1) & (self.slots.len() - 1);
        }
        self.used += usize::from(self.slots[index] == EMPTY);
        self.slots[index] = tag | row;
    }

    /// Removes a row. The row must be in the table with this hash.
    #[inline]
    pub(crate) fn remove(&mut self, hash: u64, row: u32) {
        let index = self.position(hash, row);
        let next = (index + 1) & (self.slots.len() - 1);
        if self.slots[next] == EMPTY {
            // No search continues past this slot.
            self.slots[index] = EMPTY;
            self.used -= 1;
        } else {
            self.slots[index] = REMOVED;
        }
    }

    /// Changes the row of a key from `old` to `new`.
    pub(crate) fn renumber(&mut self, hash: u64, old: u32, new: u32) {
        let index = self.position(hash, old);
        self.slots[index] = self.home(hash).1 | new;
    }

    fn position(&self, hash: u64, row: u32) -> usize {
        let (mut index, tag) = self.home(hash);
        while self.slots[index] != tag | row {
            assert!(self.slots[index] != EMPTY, "the row is in the table");
            index = (index + 1) & (self.slots.len() - 1);
        }
        index
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.slots.iter().filter(|&&slot| slot < REMOVED).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hashes that give long probe sequences and equal tags.
    fn poor_hash(key: u64) -> u64 {
        (key % 5) << 40 | (key % 7)
    }

    #[test]
    fn a_table_with_many_collisions_agrees_with_a_list() {
        let mut table = Table::default();
        let mut rows: Vec<u64> = Vec::new();
        table.reset(300);
        let slots = table.slots.len();
        for key in 0..300u64 {
            assert!(table.has_space(1));
            table.insert(poor_hash(key), rows.len() as u32);
            rows.push(key);
        }
        // Remove every third row and move the last row into its place.
        for row in (0..300).step_by(3).rev() {
            table.remove(poor_hash(rows[row]), row as u32);
            let last = rows.len() - 1;
            if row != last {
                table.renumber(poor_hash(rows[last]), last as u32, row as u32);
            }
            rows.swap_remove(row);
        }
        assert_eq!((table.len(), table.slots.len()), (200, slots));
        for key in 0..300 {
            let found = table.find(poor_hash(key), |row| rows[row] == key);
            assert_eq!(found, rows.iter().position(|&k| k == key));
        }
        table.reset(1);
        assert_eq!((table.len(), table.slots.len()), (0, MIN_SLOTS));
    }

    #[test]
    fn insertion_uses_a_removed_slot() {
        let mut table = Table::default();
        for row in 0..3 {
            table.insert(0, row);
        }
        table.remove(0, 0);
        assert_eq!((table.used, table.len()), (3, 2));
        table.insert(0, 4);
        assert_eq!((table.used, table.len()), (3, 3));
        table.remove(0, 2);
        assert_eq!((table.used, table.len()), (2, 2));
    }
}
