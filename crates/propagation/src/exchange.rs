//! Partition map and the exchange of terms between partitions.

use std::sync::{Mutex, PoisonError};

use num_complex::Complex64;
use propaq_core::error::{Error, Result};
use rayon::prelude::*;

use crate::algebra::{Action, Angle, Factor, KeyAlgebra, Scratch};
use crate::coeff::Coeff;
use crate::frame::Frame;
use crate::hash::{hash, owner};
use crate::partition::Partition;

/// Rows in one call to the algebra.
pub(crate) const BATCH: usize = 1024;

/// Mean number of terms in a partition above which all partitions split. A
/// table of 16384 slots holds this number with a margin.
const SPLIT_ABOVE: usize = 12_288;

/// Mean number of terms in a partition below which partitions join.
const JOIN_BELOW: usize = 2048;

/// Largest number of partitions. The number of outboxes is its square.
const MAX_PARTITIONS: usize = 256;

/// A contribution on its way to the partition that owns its key.
struct Parcel<C, const W: usize> {
    hash: u64,
    key: [u64; W],
    coeff: C,
}

/// Set of rows.
#[derive(Default)]
pub(crate) struct RowSet(Vec<u64>);

impl RowSet {
    fn reset(&mut self, rows: usize) {
        self.0.clear();
        self.0.resize(rows.div_ceil(64), 0);
    }
    fn insert(&mut self, row: usize) {
        if row / 64 >= self.0.len() {
            self.0.resize(row / 64 + 1, 0);
        }
        self.0[row / 64] |= 1 << (row % 64);
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(index, &word)| {
            std::iter::successors((word != 0).then_some(word), |w| {
                let rest = w & (w - 1);
                (rest != 0).then_some(rest)
            })
            .map(move |w| index * 64 + w.trailing_zeros() as usize)
        })
    }
}

/// Terms of a partition that an operation changed.
pub(crate) struct Changes<C, const W: usize> {
    /// Rows with a new coefficient.
    pub(crate) rows: RowSet,
    /// New keys with final coefficients that are not in the partition yet.
    pub(crate) arrivals: Vec<(u64, [u64; W], C)>,
    /// True if the last operation replaced all terms.
    pub(crate) replaced: bool,
    /// Changed rows that are exactly zero.
    pub(crate) zeros: usize,
}

impl<C, const W: usize> Default for Changes<C, W> {
    fn default() -> Self {
        Self {
            rows: RowSet::default(),
            arrivals: Vec::new(),
            replaced: false,
            zeros: 0,
        }
    }
}

/// One [`Scratch`] for each worker.
pub(crate) struct Workers(Vec<Mutex<Scratch>>);

impl Workers {
    pub(crate) fn new() -> Self {
        let count = rayon::current_num_threads().max(1);
        Self((0..count).map(|_| Mutex::default()).collect())
    }

    fn with<T>(&self, work: impl FnOnce(&mut Scratch) -> T) -> T {
        let index = rayon::current_thread_index().unwrap_or(0) % self.0.len();
        // A worker holds only its own lock, and an algebra starts no tasks.
        // The lock is thus free.
        let mut scratch = self.0[index].lock().unwrap_or_else(PoisonError::into_inner);
        work(&mut scratch)
    }
}

/// The operator, divided by the hash of the keys.
pub(crate) struct Exchange<C, const W: usize> {
    pub(crate) parts: Vec<Partition<C, W>>,
    pub(crate) changes: Vec<Changes<C, W>>,
    /// Contributions by source partition, then by destination partition.
    outboxes: Vec<Vec<Vec<Parcel<C, W>>>>,
}

/// Views a slice of keys as contiguous words.
pub(crate) fn flat<const W: usize>(keys: &[[u64; W]]) -> &[u64] {
    keys.as_flattened()
}

impl<C: Coeff, const W: usize> Exchange<C, W> {
    /// Builds the operator from canonical keys. Equal keys are merged.
    pub(crate) fn new(words: &[u64], coeffs: Vec<C>) -> Result<Self> {
        let mut first = Partition::default();
        for (words, coeff) in words.chunks_exact(W).zip(coeffs) {
            let mut key = [0; W];
            key.copy_from_slice(words);
            first.add(hash(&key), &key, coeff)?;
        }
        let mut exchange = Self {
            parts: vec![first],
            changes: Vec::new(),
            outboxes: Vec::new(),
        };
        exchange.resize_buffers();
        exchange.balance()?;
        Ok(exchange)
    }

    pub(crate) fn len(&self) -> usize {
        self.parts.iter().map(Partition::len).sum()
    }

    pub(crate) fn key_bytes(&self) -> usize {
        self.parts.iter().map(Partition::key_bytes).sum()
    }

    fn resize_buffers(&mut self) {
        let count = self.parts.len();
        self.changes.resize_with(count, Changes::default);
        self.outboxes = (0..count)
            .map(|_| (0..count).map(|_| Vec::new()).collect())
            .collect();
    }

    /// Changes the number of partitions if the mean size is out of range.
    ///
    /// The rule reads only the number of terms. The layout is thus the same
    /// for all thread counts.
    pub(crate) fn balance(&mut self) -> Result<()> {
        let terms = self.len();
        let before = self.parts.len();
        while self.parts.len() < MAX_PARTITIONS && terms > SPLIT_ABOVE * self.parts.len() {
            let count = self.parts.len();
            let halves = std::mem::take(&mut self.parts)
                .into_par_iter()
                .map(|part| part.split(|hash| owner(hash, 2 * count) >= count))
                .collect::<Result<Vec<_>>>()?;
            let (low, high): (Vec<_>, Vec<_>) = halves.into_iter().map(|[a, b]| (a, b)).unzip();
            self.parts = low;
            self.parts.extend(high);
        }
        while self.parts.len() > 1 && terms < JOIN_BELOW * self.parts.len() {
            let high = self.parts.split_off(self.parts.len() / 2);
            self.parts
                .par_iter_mut()
                .zip(high)
                .try_for_each(|(low, high)| low.append(high))?;
        }
        if self.parts.len() != before {
            self.resize_buffers();
        }
        Ok(())
    }

    /// Applies a binary rotation to the rows and fills the outboxes.
    pub(crate) fn scatter_rotation(
        &mut self,
        algebra: &dyn KeyAlgebra,
        generator: &[u64; W],
        angle: &Angle,
    ) -> Result<()> {
        let (cos, sin) = angle.cos_sin();
        let (cos, sin) = (C::multiplier(&cos)?, C::multiplier(&sin)?);
        let mut mask = [0; W];
        let has_mask = algebra.commutation_mask(generator, &mut mask)?;
        let count = self.parts.len();
        self.parts
            .par_iter_mut()
            .zip(&mut self.outboxes)
            .zip(&mut self.changes)
            .try_for_each(|((part, outbox), changes)| {
                changes.rows.reset(part.len());
                let (keys, coeffs) = part.columns_mut();
                let mut selected: Vec<u32> = Vec::with_capacity(BATCH);
                let mut gathered: Vec<[u64; W]> = Vec::with_capacity(BATCH);
                let mut signs = [0i8; BATCH];
                for (batch, (keys, coeffs)) in
                    keys.chunks(BATCH).zip(coeffs.chunks_mut(BATCH)).enumerate()
                {
                    if has_mask {
                        select(keys, &mask, &mut selected);
                        if selected.is_empty() {
                            continue;
                        }
                        gathered.clear();
                        gathered.extend(selected.iter().map(|&row| keys[row as usize]));
                    } else {
                        selected.clear();
                        // A batch has at most 1024 rows.
                        selected.extend(0..keys.len() as u32);
                        gathered.clear();
                        gathered.extend_from_slice(keys);
                    }
                    let signs = &mut signs[..gathered.len()];
                    algebra.rotation_signs(generator, flat(&gathered), signs)?;
                    for ((&row, key), &sign) in selected.iter().zip(&gathered).zip(signs.iter()) {
                        if sign == 0 {
                            continue;
                        }
                        let coeff = &mut coeffs[row as usize];
                        let moved = coeff.times(&sin, sign < 0);
                        *coeff = coeff.times(&cos, false);
                        changes.rows.insert(batch * BATCH + row as usize);
                        if moved.is_zero() {
                            continue;
                        }
                        let mut target = *key;
                        for (word, other) in target.iter_mut().zip(generator) {
                            *word ^= other;
                        }
                        let target_hash = hash(&target);
                        outbox[owner(target_hash, count)].push(Parcel {
                            hash: target_hash,
                            key: target,
                            coeff: moved,
                        });
                    }
                }
                Ok(())
            })
    }

    /// Replaces every term by the output of `action` in the outboxes.
    pub(crate) fn scatter_action(
        &mut self,
        algebra: &dyn KeyAlgebra,
        action: Action<'_>,
        workers: &Workers,
    ) -> Result<()> {
        let count = self.parts.len();
        self.parts
            .par_iter_mut()
            .zip(&mut self.outboxes)
            .zip(&mut self.changes)
            .try_for_each(|((part, outbox), changes)| {
                let mut failure = None;
                for (keys, coeffs) in part.keys().chunks(BATCH).zip(part.coeffs().chunks(BATCH)) {
                    let mut emit = |row: usize, words: &[u64], factor: Factor| {
                        let (Some(coeff), Ok(key)) = (coeffs.get(row), <[u64; W]>::try_from(words))
                        else {
                            failure = Some(Error::Runtime(
                                "an action emitted an invalid row or key".into(),
                            ));
                            return;
                        };
                        match C::multiplier(&factor) {
                            Ok(factor) => {
                                let coeff = coeff.times(&factor, false);
                                if !coeff.is_zero() {
                                    let hash = hash(&key);
                                    outbox[owner(hash, count)].push(Parcel { hash, key, coeff });
                                }
                            }
                            Err(error) => failure = Some(error),
                        }
                    };
                    workers.with(|scratch| algebra.act(action, flat(keys), scratch, &mut emit))?;
                }
                part.clear();
                changes.rows.reset(0);
                failure.map_or(Ok(()), Err)
            })
    }

    /// Replaces every stored key by the physical key of `frame`.
    pub(crate) fn materialize(&mut self, algebra: &dyn KeyAlgebra, frame: &Frame<W>) -> Result<()> {
        let one = C::multiplier(&Factor::Number(Complex64::new(1.0, 0.0)))?;
        let count = self.parts.len();
        self.parts
            .par_iter_mut()
            .zip(&mut self.outboxes)
            .zip(&mut self.changes)
            .try_for_each(|((part, outbox), changes)| {
                let mut physical = Vec::with_capacity(BATCH);
                let mut negative = [false; BATCH];
                for (keys, coeffs) in part.keys().chunks(BATCH).zip(part.coeffs().chunks(BATCH)) {
                    physical.clear();
                    physical.extend_from_slice(keys);
                    let negative = &mut negative[..keys.len()];
                    frame.push(algebra, &mut physical, negative)?;
                    for ((&key, coeff), &negative) in physical.iter().zip(coeffs).zip(&*negative) {
                        let hash = hash(&key);
                        let coeff = coeff.times(&one, negative);
                        outbox[owner(hash, count)].push(Parcel { hash, key, coeff });
                    }
                }
                part.clear();
                changes.rows.reset(0);
                Ok::<_, Error>(())
            })?;
        self.gather(false)
    }

    /// Adds the contributions in the outboxes to their partitions.
    ///
    /// Each destination reads its sources in partition order. If `unique` is
    /// true, a key gets at most one contribution. A new key then stays in
    /// [`Changes::arrivals`], and the caller can reject it without an insert.
    pub(crate) fn gather(&mut self, unique: bool) -> Result<()> {
        let outboxes = &self.outboxes;
        self.parts
            .par_iter_mut()
            .zip(&mut self.changes)
            .enumerate()
            .try_for_each(|(owner, (part, changes))| {
                changes.arrivals.clear();
                changes.replaced = !unique;
                for row in outboxes {
                    for parcel in &row[owner] {
                        if unique {
                            match part.find(parcel.hash, &parcel.key) {
                                Some(row) => {
                                    part.columns_mut().1[row].add_assign(parcel.coeff.clone());
                                    changes.rows.insert(row);
                                }
                                None => changes.arrivals.push((
                                    parcel.hash,
                                    parcel.key,
                                    parcel.coeff.clone(),
                                )),
                            }
                        } else {
                            let (row, _) =
                                part.add(parcel.hash, &parcel.key, parcel.coeff.clone())?;
                            changes.rows.insert(row);
                        }
                    }
                }
                let coeffs = part.coeffs();
                changes.zeros = changes.rows.iter().filter(|&r| coeffs[r].is_zero()).count();
                Ok::<_, Error>(())
            })?;
        self.outboxes
            .par_iter_mut()
            .for_each(|row| row.iter_mut().for_each(Vec::clear));
        Ok(())
    }

    /// Returns the sum of each coefficient times the overlap of its key, or
    /// `None` for a symbolic coefficient type.
    pub(crate) fn expectation(
        &self,
        algebra: &dyn KeyAlgebra,
        state: &[u64],
    ) -> Result<Option<Complex64>> {
        if !C::NUMERIC {
            return Ok(None);
        }
        let sums = self
            .parts
            .par_iter()
            .map(|part| {
                let mut overlaps = [Complex64::default(); BATCH];
                let mut sum = Complex64::default();
                for (keys, coeffs) in part.keys().chunks(BATCH).zip(part.coeffs().chunks(BATCH)) {
                    let overlaps = &mut overlaps[..keys.len()];
                    algebra.overlaps(state, flat(keys), overlaps)?;
                    for (coeff, overlap) in coeffs.iter().zip(overlaps.iter()) {
                        sum += coeff.numeric().unwrap_or_default() * *overlap;
                    }
                }
                Ok(sum)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(sums.into_iter().sum()))
    }
}

/// Writes the rows for which `popcount(key & mask)` is odd.
fn select<const W: usize>(keys: &[[u64; W]], mask: &[u64; W], rows: &mut Vec<u32>) {
    rows.clear();
    for (block, keys) in keys.chunks(64).enumerate() {
        let mut bits = 0u64;
        for (index, key) in keys.iter().enumerate() {
            let folded = key.iter().zip(mask).fold(0, |acc, (k, m)| acc ^ (k & m));
            bits |= u64::from(folded.count_ones() & 1) << index;
        }
        while bits != 0 {
            // A batch has at most 1024 rows.
            rows.push((block * 64) as u32 + bits.trailing_zeros());
            bits &= bits - 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_set_returns_its_rows_in_order() {
        let mut rows = RowSet::default();
        rows.reset(10);
        for row in [200, 3, 64, 3, 63] {
            rows.insert(row);
        }
        assert_eq!(rows.iter().collect::<Vec<_>>(), [3, 63, 64, 200]);
    }

    #[test]
    fn partitions_follow_the_number_of_terms() {
        let words: Vec<u64> = (0..50_000).collect();
        let mut exchange = Exchange::<f64, 1>::new(&words, vec![1.0; 50_000]).unwrap();
        assert_eq!(exchange.parts.len(), 8);
        assert_eq!(exchange.len(), 50_000);
        for (index, part) in exchange.parts.iter().enumerate() {
            assert!(part.keys().iter().all(|key| owner(hash(key), 8) == index));
        }
        for part in &mut exchange.parts {
            let dead: Vec<u32> = (10..part.len() as u32).collect();
            part.remove(&dead);
        }
        exchange.balance().unwrap();
        assert_eq!((exchange.parts.len(), exchange.len()), (1, 80));
    }
}
