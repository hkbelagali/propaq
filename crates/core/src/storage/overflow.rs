//! Adaptive storage for rows that exceed the inline position capacity.

use std::collections::HashMap;

use crate::algebra::strings::BasisString;

const MIN_DENSE_ROWS: usize = 256;

pub(crate) enum OverflowRows<const W: usize> {
    Sparse(HashMap<usize, BasisString<W>>),
    Dense {
        keys: Vec<BasisString<W>>,
        count: usize,
    },
}

impl<const W: usize> OverflowRows<W> {
    pub fn new() -> Self {
        Self::Sparse(HashMap::new())
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Sparse(rows) => rows.len(),
            Self::Dense { count, .. } => *count,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub fn key(&self, index: usize) -> &BasisString<W> {
        match self {
            Self::Sparse(rows) => &rows[&index],
            Self::Dense { keys, .. } => {
                debug_assert!(!keys[index].is_zero());
                &keys[index]
            }
        }
    }

    pub fn insert(&mut self, index: usize, key: BasisString<W>, rows: usize) {
        debug_assert!(index < rows && !key.is_zero());
        if matches!(self, Self::Dense { count, .. } if (*count + 1) * 4 < rows) {
            self.demote();
        }
        match self {
            Self::Sparse(values) => {
                values.insert(index, key);
                if rows >= MIN_DENSE_ROWS && values.len() * 4 >= rows * 3 {
                    self.promote(rows);
                }
            }
            Self::Dense { keys, count } => {
                if index >= keys.len() {
                    keys.resize(index, BasisString::zero());
                    keys.push(key);
                    *count += 1;
                } else {
                    if keys[index].is_zero() {
                        *count += 1;
                    }
                    keys[index] = key;
                }
            }
        }
    }

    pub fn remove(&mut self, index: usize, rows: usize) {
        match self {
            Self::Sparse(values) => {
                values.remove(&index);
            }
            Self::Dense { keys, count } => {
                if let Some(key) = keys.get_mut(index) {
                    if !key.is_zero() {
                        *key = BasisString::zero();
                        *count -= 1;
                    }
                }
                if *count * 4 < rows {
                    self.demote();
                }
            }
        }
    }

    fn promote(&mut self, rows: usize) {
        let Self::Sparse(values) = self else { return };
        let values = std::mem::take(values);
        let count = values.len();
        // Zero keys occupy sparse slots; an overflowed key is always nonzero.
        let mut keys = vec![BasisString::zero(); rows];
        for (index, key) in values {
            keys[index] = key;
        }
        *self = Self::Dense { keys, count };
    }

    fn demote(&mut self) {
        let Self::Dense { keys, count } = self else {
            return;
        };
        let mut values = HashMap::with_capacity(*count);
        for (index, key) in keys.iter().copied().enumerate() {
            if !key.is_zero() {
                values.insert(index, key);
            }
        }
        *self = Self::Sparse(values);
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Sparse(values) => {
                values.len()
                    * (std::mem::size_of::<BasisString<W>>() + std::mem::size_of::<usize>() + 24)
            }
            Self::Dense { keys, .. } => keys.capacity() * std::mem::size_of::<BasisString<W>>(),
        }
    }
}
