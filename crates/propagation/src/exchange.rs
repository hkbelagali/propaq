//! Partition map and the exchange of terms between partitions.

use std::sync::{Mutex, PoisonError};

use num_complex::Complex64;
use propaq_core::error::{Error, Result};

use crate::algebra::{Action, Angle, Factor, KeyAlgebra, Scratch};
use crate::coeff::Coeff;
use crate::frame::Frame;
use crate::hash::{hash, owner};
use crate::load::PartitionSizes;
use crate::partition::Partition;
use crate::prefetch::parity;
use crate::team::Team;

/// Rows in one call to the algebra.
pub(crate) const BATCH: usize = 1024;

/// Largest mean number of terms in a partition if all gates are binary
/// rotations. A table of 16384 slots holds this number.
pub(crate) const LIGHT_ROWS: usize = 12_288;

/// Largest mean number of terms in a partition for general actions. The cost
/// of a row is much larger, so small operators need more tasks.
pub(crate) const HEAVY_ROWS: usize = 768;

/// Partitions join if the mean size is less than this part of the largest
/// mean size.
const JOIN_FRACTION: usize = 6;

/// Largest number of partitions. The number of outboxes is its square.
const MAX_PARTITIONS: usize = 256;

/// A contribution on its way to the partition that owns its key.
#[derive(Clone)]
pub(crate) struct Parcel<C, const W: usize> {
    pub(crate) key: [u64; W],
    pub(crate) coeff: C,
}

/// A row that sends a contribution.
#[derive(Clone, Copy)]
struct Mark {
    row: u32,
    owner: u16,
    negative: bool,
}

/// Contributions of one source partition in the order of their destinations.
struct Outbox<C, const W: usize> {
    /// The list never becomes shorter. `starts` gives the part in use.
    parcels: Vec<Parcel<C, W>>,
    /// First parcel of each destination, then the number of parcels.
    starts: Vec<usize>,
    /// Rows that send, for a rotation.
    marks: Vec<Mark>,
    /// Contributions that are not in order yet, for an action.
    staged: Vec<Parcel<C, W>>,
    owners: Vec<u16>,
}

impl<C: Coeff, const W: usize> Outbox<C, W> {
    fn new(partitions: usize) -> Self {
        Self {
            parcels: Vec::new(),
            starts: vec![0; partitions + 1],
            marks: Vec::new(),
            staged: Vec::new(),
            owners: Vec::new(),
        }
    }

    /// Removes all contributions.
    fn reset(&mut self) {
        self.starts.fill(0);
        self.marks.clear();
        self.staged.clear();
        self.owners.clear();
    }

    fn stage(&mut self, key: [u64; W], coeff: C) {
        let partitions = self.starts.len() - 1;
        let owner = owner(hash(&key), partitions);
        // There are at most `MAX_PARTITIONS` owners.
        self.owners.push(owner as u16);
        self.staged.push(Parcel { key, coeff });
    }

    /// Makes space for one parcel for each of `owners` and returns the next
    /// free position of each destination.
    fn allocate(&mut self, owners: impl Iterator<Item = u16>) -> Vec<usize> {
        for owner in owners {
            self.starts[usize::from(owner) + 1] += 1;
        }
        for index in 1..self.starts.len() {
            self.starts[index] += self.starts[index - 1];
        }
        let total = self.starts[self.starts.len() - 1];
        if total > self.parcels.capacity() {
            // The old parcels are not in use. Do not copy them.
            self.parcels = Vec::with_capacity(total + total / 8);
        }
        if total > self.parcels.len() {
            let filler = Parcel {
                key: [0; W],
                coeff: C::zero(),
            };
            self.parcels.resize(total, filler);
        }
        self.starts.clone()
    }

    /// Puts the staged contributions in order.
    fn deliver(&mut self) {
        let owners = std::mem::take(&mut self.owners);
        let mut next = self.allocate(owners.iter().copied());
        for (parcel, &owner) in self.staged.drain(..).zip(&owners) {
            let position = &mut next[usize::from(owner)];
            self.parcels[*position] = parcel;
            *position += 1;
        }
        self.owners = owners;
    }

    fn for_owner(&self, owner: usize) -> &[Parcel<C, W>] {
        &self.parcels[self.starts[owner]..self.starts[owner + 1]]
    }
}

/// Set of rows.
#[derive(Default)]
pub(crate) struct RowSet(Vec<u64>);

impl RowSet {
    fn reset(&mut self, rows: usize) {
        self.0.clear();
        self.0.resize(rows.div_ceil(64), 0);
    }
    pub(crate) fn insert(&mut self, row: usize) {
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
    pub(crate) arrivals: Vec<Parcel<C, W>>,
    /// True if the last operation can have added rows.
    pub(crate) grown: bool,
}

impl<C, const W: usize> Default for Changes<C, W> {
    fn default() -> Self {
        Self {
            rows: RowSet::default(),
            arrivals: Vec::new(),
            grown: false,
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
    /// Contributions by source partition.
    outboxes: Vec<Outbox<C, W>>,
    /// Largest mean number of terms in a partition below the largest number of
    /// partitions.
    rows: usize,
}

/// Views a slice of keys as contiguous words.
pub(crate) fn flat<const W: usize>(keys: &[[u64; W]]) -> &[u64] {
    keys.as_flattened()
}

impl<C: Coeff, const W: usize> Exchange<C, W> {
    /// Builds the operator from canonical keys. Equal keys are merged.
    ///
    /// `rows` is the mean number of terms in a partition above which all
    /// partitions split.
    pub(crate) fn new(team: &Team, words: &[u64], coeffs: Vec<C>, rows: usize) -> Result<Self> {
        let mut first = Partition::default();
        for (words, coeff) in words.chunks_exact(W).zip(coeffs) {
            let mut key = [0; W];
            key.copy_from_slice(words);
            first.add(&key, coeff)?;
        }
        let mut exchange = Self {
            parts: vec![first],
            changes: Vec::new(),
            outboxes: Vec::new(),
            rows,
        };
        exchange.resize_buffers();
        exchange.balance(team)?;
        Ok(exchange)
    }

    pub(crate) fn len(&self) -> usize {
        self.parts.iter().map(Partition::len).sum()
    }

    pub(crate) fn sizes(&self) -> PartitionSizes {
        PartitionSizes {
            partitions: self.parts.len(),
            terms: self.len(),
            largest: self.parts.iter().map(Partition::len).max().unwrap_or(0),
        }
    }

    pub(crate) fn key_bytes(&self) -> usize {
        self.parts.iter().map(Partition::key_bytes).sum()
    }

    fn resize_buffers(&mut self) {
        let count = self.parts.len();
        self.changes.resize_with(count, Changes::default);
        self.outboxes = (0..count).map(|_| Outbox::new(count)).collect();
    }

    /// Changes the number of partitions if the mean size is out of range.
    ///
    /// The rule reads only the number of terms. The layout is thus the same
    /// for all thread counts.
    pub(crate) fn balance(&mut self, team: &Team) -> Result<()> {
        let terms = self.len();
        let before = self.parts.len();
        while self.parts.len() < MAX_PARTITIONS && terms > self.rows * self.parts.len() {
            let count = self.parts.len();
            let parts = std::mem::take(&mut self.parts);
            let halves = team.each(parts.into_iter(), |_, part| {
                part.split(|hash| owner(hash, 2 * count) >= count)
            })?;
            let (low, high): (Vec<_>, Vec<_>) = halves.into_iter().map(|[a, b]| (a, b)).unzip();
            self.parts = low;
            self.parts.extend(high);
        }
        while self.parts.len() > 1 && terms < self.rows * self.parts.len() / JOIN_FRACTION {
            let high = self.parts.split_off(self.parts.len() / 2);
            team.each(self.parts.iter_mut().zip(high), |_, (low, high)| {
                low.append(high)
            })?;
        }
        if self.parts.len() != before {
            self.resize_buffers();
        }
        Ok(())
    }

    /// Applies a binary rotation to the rows and fills the outboxes.
    pub(crate) fn scatter_rotation(
        &mut self,
        team: &Team,
        algebra: &dyn KeyAlgebra,
        generator: &[u64; W],
        angle: &Angle,
    ) -> Result<()> {
        let (cos, sin) = angle.cos_sin();
        let sends = !matches!(sin, Factor::Number(value) if value == Complex64::ZERO);
        let (cos, sin) = (C::multiplier(&cos)?, C::multiplier(&sin)?);
        let mut mask = [0; W];
        let has_mask = algebra.commutation_mask(generator, &mut mask)?;
        let count = self.parts.len();
        let sources = self
            .parts
            .iter_mut()
            .zip(&mut self.outboxes)
            .zip(&mut self.changes);
        team.each(sources, |_, ((part, outbox), changes)| {
            outbox.reset();
            changes.rows.reset(part.len());
            let (keys, coeffs) = part.columns_mut();
            let mut selected: Vec<u32> = Vec::with_capacity(BATCH);
            let mut gathered: Vec<[u64; W]> = Vec::with_capacity(BATCH);
            let mut signs = [0i8; BATCH];
            // A partition has at most 2^31 rows.
            for (keys, first) in keys.chunks(BATCH).zip((0u32..).step_by(BATCH)) {
                selected.clear();
                gathered.clear();
                if has_mask {
                    select(keys, &mask, &mut selected);
                    gathered.extend(selected.iter().map(|&row| keys[row as usize]));
                } else {
                    selected.extend(0..keys.len() as u32);
                    gathered.extend_from_slice(keys);
                }
                if selected.is_empty() {
                    continue;
                }
                let signs = &mut signs[..gathered.len()];
                algebra.rotation_signs(generator, flat(&gathered), signs)?;
                for ((&row, key), &sign) in selected.iter().zip(&gathered).zip(signs.iter()) {
                    if sign != 0 {
                        let owner = owner(hash(&product(key, generator)), count);
                        outbox.marks.push(Mark {
                            row: first + row,
                            // There are at most `MAX_PARTITIONS` owners.
                            owner: owner as u16,
                            negative: sign < 0,
                        });
                    }
                }
            }
            let marks = std::mem::take(&mut outbox.marks);
            if sends {
                let mut next = outbox.allocate(marks.iter().map(|mark| mark.owner));
                for mark in &marks {
                    let row = mark.row as usize;
                    let position = &mut next[usize::from(mark.owner)];
                    outbox.parcels[*position] = Parcel {
                        key: product(&keys[row], generator),
                        coeff: coeffs[row].times(&sin, mark.negative),
                    };
                    *position += 1;
                    coeffs[row] = coeffs[row].times(&cos, false);
                    changes.rows.insert(row);
                }
            } else {
                for mark in &marks {
                    let row = mark.row as usize;
                    coeffs[row] = coeffs[row].times(&cos, false);
                    changes.rows.insert(row);
                }
            }
            outbox.marks = marks;
            Ok(())
        })?;
        Ok(())
    }

    /// Applies `action` to every term.
    ///
    /// A contribution to the key of its own row stays in the row. The other
    /// contributions go to the outboxes.
    pub(crate) fn scatter_action(
        &mut self,
        team: &Team,
        algebra: &dyn KeyAlgebra,
        action: Action<'_>,
        workers: &Workers,
    ) -> Result<()> {
        let sources = self
            .parts
            .iter_mut()
            .zip(&mut self.outboxes)
            .zip(&mut self.changes);
        team.each(sources, |_, ((part, outbox), changes)| {
            outbox.reset();
            changes.rows.reset(part.len());
            let mut failure = None;
            let (keys, coeffs) = part.columns_mut();
            let mut kept: Vec<Kept<C>> = Vec::with_capacity(BATCH);
            for (batch, (keys, coeffs)) in
                keys.chunks(BATCH).zip(coeffs.chunks_mut(BATCH)).enumerate()
            {
                kept.clear();
                kept.resize(keys.len(), Kept::Nothing);
                let mut emit = |row: usize, words: &[u64], factor: Factor| {
                    let (Some(source), Ok(key)) = (keys.get(row), <[u64; W]>::try_from(words))
                    else {
                        failure = Some(Error::Runtime(
                            "an action emitted an invalid row or key".into(),
                        ));
                        return;
                    };
                    let own = key == *source;
                    if own && factor.is_one() && matches!(kept[row], Kept::Nothing) {
                        kept[row] = Kept::Unchanged;
                        return;
                    }
                    let coeff = match C::multiplier(&factor) {
                        Ok(factor) => coeffs[row].times(&factor, false),
                        Err(error) => {
                            failure = Some(error);
                            return;
                        }
                    };
                    if own {
                        let mut sum = match std::mem::replace(&mut kept[row], Kept::Nothing) {
                            Kept::Nothing => C::zero(),
                            Kept::Unchanged => coeffs[row].clone(),
                            Kept::Changed(sum) => sum,
                        };
                        sum.add_assign(coeff);
                        kept[row] = Kept::Changed(sum);
                    } else if !coeff.is_zero() {
                        outbox.stage(key, coeff);
                    }
                };
                workers.with(|scratch| algebra.act(action, flat(keys), scratch, &mut emit))?;
                for (index, (coeff, kept)) in coeffs.iter_mut().zip(kept.drain(..)).enumerate() {
                    *coeff = match kept {
                        Kept::Unchanged => continue,
                        Kept::Changed(sum) => sum,
                        Kept::Nothing => C::zero(),
                    };
                    changes.rows.insert(batch * BATCH + index);
                }
            }
            outbox.deliver();
            failure.map_or(Ok(()), Err)
        })?;
        Ok(())
    }

    /// Replaces every stored key by the physical key of `frame`.
    pub(crate) fn materialize(
        &mut self,
        team: &Team,
        algebra: &dyn KeyAlgebra,
        frame: &Frame<W>,
    ) -> Result<()> {
        let one = C::multiplier(&Factor::Number(Complex64::ONE))?;
        let sources = self
            .parts
            .iter_mut()
            .zip(&mut self.outboxes)
            .zip(&mut self.changes);
        team.each(sources, |_, ((part, outbox), changes)| {
            outbox.reset();
            let mut physical = Vec::with_capacity(BATCH);
            let mut negative = [false; BATCH];
            for (keys, coeffs) in part.keys().chunks(BATCH).zip(part.coeffs().chunks(BATCH)) {
                physical.clear();
                physical.extend_from_slice(keys);
                let negative = &mut negative[..keys.len()];
                frame.push(algebra, &mut physical, negative)?;
                for ((&key, coeff), &negative) in physical.iter().zip(coeffs).zip(&*negative) {
                    outbox.stage(key, coeff.times(&one, negative));
                }
            }
            part.clear();
            changes.rows.reset(0);
            outbox.deliver();
            Ok::<_, Error>(())
        })?;
        self.gather(team, false, |_, _| Ok(()))?;
        Ok(())
    }

    /// Adds the contributions in the outboxes to their partitions, then calls
    /// `finish` for each partition.
    ///
    /// Each destination reads its sources in partition order. If `unique` is
    /// true, a key gets at most one contribution. A new key then stays in
    /// [`Changes::arrivals`], and the caller can reject it without an insert.
    pub(crate) fn gather<T: Send>(
        &mut self,
        team: &Team,
        unique: bool,
        finish: impl Fn(&mut Partition<C, W>, &mut Changes<C, W>) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let outboxes = &self.outboxes;
        team.each(
            self.parts.iter_mut().zip(&mut self.changes),
            |owner, (part, changes)| {
                changes.arrivals.clear();
                changes.grown = !unique;
                let parcels = outboxes.iter().flat_map(|outbox| outbox.for_owner(owner));
                let arrivals = unique.then_some(&mut changes.arrivals);
                part.merge(parcels, &mut changes.rows, arrivals)?;
                finish(part, changes)
            },
        )
    }

    /// Returns the sum of each coefficient times the overlap of its key, or
    /// `None` for a symbolic coefficient type.
    pub(crate) fn expectation(
        &self,
        team: &Team,
        algebra: &dyn KeyAlgebra,
        state: &[u64],
    ) -> Result<Option<Complex64>> {
        if !C::NUMERIC {
            return Ok(None);
        }
        let sums = team.each(self.parts.iter(), |_, part| {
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
        })?;
        Ok(Some(sums.into_iter().sum()))
    }
}

/// Own contribution of a row in an action.
#[derive(Clone)]
enum Kept<C> {
    /// The action gave no contribution with the key of the row.
    Nothing,
    /// The coefficient stays as it is.
    Unchanged,
    /// New coefficient.
    Changed(C),
}

/// Key of the product of two binary terms.
#[inline]
fn product<const W: usize>(key: &[u64; W], generator: &[u64; W]) -> [u64; W] {
    let mut product = *key;
    for (word, other) in product.iter_mut().zip(generator) {
        *word ^= other;
    }
    product
}

/// Adds the rows for which `popcount(key & mask)` is odd.
fn select<const W: usize>(keys: &[[u64; W]], mask: &[u64; W], rows: &mut Vec<u32>) {
    // A batch has at most 1024 rows.
    for (keys, first) in keys.chunks(64).zip((0u32..).step_by(64)) {
        let mut bits = parity(keys, mask);
        while bits != 0 {
            rows.push(first + bits.trailing_zeros());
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
        Team::run(false, |team| {
            let mut exchange =
                Exchange::<f64, 1>::new(team, &words, vec![1.0; 50_000], LIGHT_ROWS).unwrap();
            assert_eq!(exchange.parts.len(), 8);
            assert_eq!(exchange.len(), 50_000);
            for (index, part) in exchange.parts.iter().enumerate() {
                assert!(part.keys().iter().all(|key| owner(hash(key), 8) == index));
            }
            for part in &mut exchange.parts {
                let dead: Vec<u32> = (10..part.len() as u32).collect();
                part.replace(&dead, &mut Vec::new()).unwrap();
            }
            exchange.balance(team).unwrap();
            assert_eq!((exchange.parts.len(), exchange.len()), (1, 80));
        });
    }
}
