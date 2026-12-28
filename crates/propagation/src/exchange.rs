//! Partition map and the exchange of terms between partitions.

use std::sync::{Mutex, MutexGuard, PoisonError};

use num_complex::Complex64;
use propaq_core::error::{Error, Result};

use crate::algebra::{Action, Angle, Factor, KeyAlgebra, Scratch};
use crate::coeff::Coeff;
use crate::flags::{self, Block, FlaggedGate, Flags};
use crate::frame::Frame;
use crate::hash::{hash, owner};
use crate::load::PartitionSizes;
use crate::partition::Partition;
use crate::prefetch::parity;
use crate::team::Team;
use crate::truncation::Buffers;

/// Rows in one call to the algebra.
pub(crate) const BATCH: usize = 1024;

/// Largest mean number of terms in a partition if all gates are binary
/// rotations and there are fewer than [`MANY_PARTITIONS`]. A table of 16384
/// slots holds this number.
pub(crate) const LIGHT_ROWS: usize = 12_288;

/// Largest mean number of terms in a partition for general actions, if there
/// are fewer than [`MANY_PARTITIONS`]. The cost of a row is much larger, so
/// small operators need more tasks.
pub(crate) const HEAVY_ROWS: usize = 768;

/// Partitions join if the mean size is less than this part of the largest mean
/// size below [`MANY_PARTITIONS`].
const JOIN_FRACTION: usize = 6;

/// Number of partitions from which [`LARGE_ROWS`] is the largest mean size.
const MANY_PARTITIONS: usize = 256;

/// Largest mean number of terms in a partition from [`MANY_PARTITIONS`]. The
/// cost of more outboxes is then larger than the cost of the cache misses in
/// larger partitions.
const LARGE_ROWS: usize = 65_536;

/// Largest number of partitions. The number of outboxes is its square.
const MAX_PARTITIONS: usize = 1024;

/// A contribution on its way to the partition that owns its key.
#[derive(Clone)]
pub(crate) struct Parcel<C, const W: usize> {
    pub(crate) key: [u64; W],
    pub(crate) coeff: C,
}

/// A contribution with a key that is not in the partition yet.
pub(crate) struct Arrival<C, const W: usize> {
    pub(crate) key: [u64; W],
    pub(crate) coeff: C,
    /// Flags of the key, if the partition has flags.
    pub(crate) flags: Flags,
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
    /// Flags of each parcel for `block`. They have no meaning without a block.
    flags: Vec<Flags>,
    /// Index of the block of the flags.
    block: Option<usize>,
    /// First parcel of each destination, then the number of parcels.
    starts: Vec<usize>,
    /// Next free position of each destination.
    next: Vec<usize>,
    /// Contributions that are not in order yet, for an action.
    staged: Vec<Parcel<C, W>>,
    owners: Vec<u16>,
}

impl<C: Coeff, const W: usize> Outbox<C, W> {
    fn new(partitions: usize) -> Self {
        Self {
            parcels: Vec::new(),
            flags: Vec::new(),
            block: None,
            starts: vec![0; partitions + 1],
            next: Vec::with_capacity(partitions + 1),
            staged: Vec::new(),
            owners: Vec::new(),
        }
    }

    /// Removes all contributions.
    fn reset(&mut self) {
        self.starts.fill(0);
        self.block = None;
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

    /// Makes space for one parcel for each of `owners` and sets `next`.
    // The comment before `mark` gives the reason for the separate function.
    #[inline(never)]
    fn allocate(&mut self, owners: impl Iterator<Item = u16>) {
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
            self.flags = Vec::with_capacity(total + total / 8);
        }
        if total > self.parcels.len() {
            let filler = Parcel {
                key: [0; W],
                coeff: C::zero(),
            };
            self.parcels.resize(total, filler);
            self.flags.resize(total, 0);
        }
        self.next.clone_from(&self.starts);
    }

    /// Puts a parcel at the next position of its destination and returns the
    /// position.
    fn put(&mut self, owner: u16, parcel: Parcel<C, W>) -> usize {
        let next = &mut self.next[usize::from(owner)];
        let position = *next;
        self.parcels[position] = parcel;
        *next += 1;
        position
    }

    /// Puts the staged contributions in order.
    fn deliver(&mut self) {
        let owners = std::mem::take(&mut self.owners);
        let mut staged = std::mem::take(&mut self.staged);
        self.allocate(owners.iter().copied());
        for (parcel, &owner) in staged.drain(..).zip(&owners) {
            self.put(owner, parcel);
        }
        (self.owners, self.staged) = (owners, staged);
    }

    fn for_owner(&self, owner: usize) -> impl Iterator<Item = (&Parcel<C, W>, &Flags)> {
        let range = self.starts[owner]..self.starts[owner + 1];
        self.parcels[range.clone()].iter().zip(&self.flags[range])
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
    pub(crate) arrivals: Vec<Arrival<C, W>>,
    /// True if the last operation can have added rows.
    pub(crate) grown: bool,
    /// Rows that the rotations read and changed since
    /// [`Exchange::take_activity`].
    activity: Activity,
}

/// Number of rows that rotations read, and that they changed.
#[derive(Clone, Copy, Default)]
pub(crate) struct Activity {
    pub(crate) read: usize,
    pub(crate) changed: usize,
}

impl<C, const W: usize> Default for Changes<C, W> {
    fn default() -> Self {
        Self {
            rows: RowSet::default(),
            arrivals: Vec::new(),
            grown: false,
            activity: Activity::default(),
        }
    }
}

/// Buffers of one thread. They keep their space between gates, because an
/// allocation can make threads wait for each other.
pub(crate) struct Workspace<C, const W: usize> {
    scratch: Scratch,
    /// Rows of a batch that a gate changes.
    selected: Vec<u32>,
    /// Keys of a batch.
    pub(crate) gathered: Vec<[u64; W]>,
    /// Rows of a partition that send, for a rotation.
    marks: Vec<Mark>,
    kept: Vec<Kept<C>>,
    /// Empty list with the space of the last [`Changes::arrivals`].
    arrivals: Vec<Arrival<C, W>>,
    pub(crate) limits: Buffers,
}

impl<C, const W: usize> Default for Workspace<C, W> {
    fn default() -> Self {
        Self {
            scratch: Scratch::default(),
            selected: Vec::new(),
            gathered: Vec::new(),
            marks: Vec::new(),
            kept: Vec::new(),
            arrivals: Vec::new(),
            limits: Buffers::default(),
        }
    }
}

/// One [`Workspace`] for each thread. The alignment keeps the locks of two
/// threads on separate cache lines.
#[repr(align(128))]
struct Worker<C, const W: usize>(Mutex<Workspace<C, W>>);

pub(crate) struct Workers<C, const W: usize>(Vec<Worker<C, W>>);

impl<C, const W: usize> Workers<C, W> {
    fn new() -> Self {
        let count = rayon::current_num_threads().max(1);
        Self((0..count).map(|_| Worker(Mutex::default())).collect())
    }

    /// Returns the workspace of the current thread.
    ///
    /// A task holds only the workspace of its thread, and it starts no other
    /// tasks. The lock is thus free.
    pub(crate) fn lock(&self) -> MutexGuard<'_, Workspace<C, W>> {
        let index = rayon::current_thread_index().unwrap_or(0) % self.0.len();
        let workspace = self.0[index].0.lock();
        workspace.unwrap_or_else(PoisonError::into_inner)
    }
}

/// A binary rotation that is ready for all partitions.
pub(crate) struct Rotation<'a, C: Coeff, const W: usize> {
    algebra: &'a dyn KeyAlgebra,
    generator: [u64; W],
    /// Commutation mask, if the basis has one.
    mask: Option<[u64; W]>,
    /// The gate in its block, if it uses commutation flags.
    flagged: Option<FlaggedGate<W>>,
    cos: C::Multiplier,
    /// The sine, or `None` if it is zero.
    sin: Option<C::Multiplier>,
}

impl<'a, C: Coeff, const W: usize> Rotation<'a, C, W> {
    pub(crate) fn new(
        algebra: &'a dyn KeyAlgebra,
        generator: [u64; W],
        angle: &Angle,
        flagged: Option<FlaggedGate<W>>,
    ) -> Result<Self> {
        let (cos, sin) = angle.cos_sin();
        let is_zero = matches!(sin, Factor::Number(value) if value == Complex64::ZERO);
        let mut mask = [0; W];
        let has_mask = algebra.commutation_mask(&generator, &mut mask)?;
        Ok(Self {
            algebra,
            generator,
            mask: has_mask.then_some(mask),
            flagged,
            cos: C::multiplier(&cos)?,
            sin: (!is_zero).then(|| C::multiplier(&sin)).transpose()?,
        })
    }

    /// Applies the rotation to one partition and fills its outbox.
    fn scatter(
        &self,
        part: &mut Partition<C, W>,
        outbox: &mut Outbox<C, W>,
        changes: &mut Changes<C, W>,
        workspace: &mut Workspace<C, W>,
    ) -> Result<()> {
        let generator = &self.generator;
        let count = outbox.starts.len() - 1;
        outbox.reset();
        let changed = &mut changes.rows;
        changed.reset(part.len());
        let block = self.flagged.as_ref().map(|gate| &*gate.block);
        part.follow(block);
        let (keys, coeffs, flags) = part.flagged_columns_mut();
        let Workspace {
            selected,
            gathered,
            marks,
            ..
        } = workspace;
        marks.clear();
        let mut signs = [0i8; BATCH];
        // A partition has at most 2^31 rows.
        for (keys, first) in keys.chunks(BATCH).zip((0u32..).step_by(BATCH)) {
            selected.clear();
            gathered.clear();
            if let Some(gate) = &self.flagged {
                let flags = &flags[first as usize..][..keys.len()];
                flags::select(flags, gate.position, keys, selected);
                gathered.extend(selected.iter().map(|&row| keys[row as usize]));
            } else if let Some(mask) = &self.mask {
                select(keys, mask, selected);
                gathered.extend(selected.iter().map(|&row| keys[row as usize]));
            } else {
                selected.extend(0..keys.len() as u32);
                gathered.extend_from_slice(keys);
            }
            if selected.is_empty() {
                continue;
            }
            let signs = &mut signs[..gathered.len()];
            self.algebra
                .rotation_signs(generator, flat(gathered), signs)?;
            mark(first, selected, gathered, signs, generator, count, marks);
        }
        changes.activity.read += keys.len();
        changes.activity.changed += marks.len();
        outbox.block = block.map(Block::index);
        if let Some(sin) = &self.sin {
            outbox.allocate(marks.iter().map(|mark| mark.owner));
            let sender = Sender {
                marks,
                generator,
                sin,
                cos: &self.cos,
            };
            match block {
                Some(block) => {
                    // The flags of a product are the exclusive or of the flags.
                    let step = block.flags(generator);
                    sender.run(keys, coeffs, outbox, changed, |outbox, row, position| {
                        outbox.flags[position] = flags[row] ^ step;
                    });
                }
                None => sender.run(keys, coeffs, outbox, changed, |_, _, _| ()),
            }
        } else {
            for mark in marks.iter() {
                let row = mark.row as usize;
                coeffs[row] = coeffs[row].times(&self.cos, false);
                changed.insert(row);
            }
        }
        Ok(())
    }
}

/// The operator, divided by the hash of the keys.
pub(crate) struct Exchange<C, const W: usize> {
    pub(crate) parts: Vec<Partition<C, W>>,
    pub(crate) changes: Vec<Changes<C, W>>,
    /// Contributions by source partition. A pass can read the first set and
    /// fill the second set, and then exchange the two.
    outboxes: [Vec<Outbox<C, W>>; 2],
    pub(crate) workers: Workers<C, W>,
    /// Largest mean number of terms in a partition below [`MANY_PARTITIONS`].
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
    /// partitions split. From [`MANY_PARTITIONS`], [`LARGE_ROWS`] replaces it.
    pub(crate) fn new(team: &Team, words: &[u64], coeffs: Vec<C>, rows: usize) -> Result<Self> {
        let mut first = Partition::default();
        for (words, coeff) in words.as_chunks::<W>().0.iter().zip(coeffs) {
            let mut key = [0; W];
            key.copy_from_slice(words);
            first.add(&key, coeff)?;
        }
        let mut exchange = Self {
            parts: vec![first],
            changes: Vec::new(),
            outboxes: [Vec::new(), Vec::new()],
            workers: Workers::new(),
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
        for outboxes in &mut self.outboxes {
            *outboxes = (0..count).map(|_| Outbox::new(count)).collect();
        }
    }

    fn is_too_small(&self, terms: usize) -> bool {
        let count = self.parts.len();
        let rows = if count < MANY_PARTITIONS {
            self.rows
        } else {
            LARGE_ROWS
        };
        count < MAX_PARTITIONS && terms > rows * count
    }

    fn is_too_large(&self, terms: usize) -> bool {
        self.parts.len() > 1 && terms < self.rows * self.parts.len() / JOIN_FRACTION
    }

    /// True if [`Self::balance`] does not change the number of partitions.
    pub(crate) fn is_balanced(&self) -> bool {
        let terms = self.len();
        !self.is_too_small(terms) && !self.is_too_large(terms)
    }

    /// Changes the number of partitions if the mean size is out of range.
    ///
    /// The rule reads only the number of terms. The layout is thus the same
    /// for all thread counts.
    pub(crate) fn balance(&mut self, team: &Team) -> Result<()> {
        let terms = self.len();
        let before = self.parts.len();
        while self.is_too_small(terms) {
            let count = self.parts.len();
            let parts = std::mem::take(&mut self.parts);
            let halves = team.each(parts.into_iter(), |_, part| {
                part.split(|hash| owner(hash, 2 * count) >= count)
            })?;
            let (low, high): (Vec<_>, Vec<_>) = halves.into_iter().map(|[a, b]| (a, b)).unzip();
            self.parts = low;
            self.parts.extend(high);
        }
        while self.is_too_large(terms) {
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

    /// Returns the rows that the rotations read and changed since the last call.
    ///
    /// The numbers are the same for all thread counts.
    pub(crate) fn take_activity(&mut self) -> Activity {
        let mut total = Activity::default();
        for changes in &mut self.changes {
            let part = std::mem::take(&mut changes.activity);
            total.read += part.read;
            total.changed += part.changed;
        }
        total
    }

    /// Applies a rotation to the rows and fills the outboxes.
    pub(crate) fn scatter_rotation(
        &mut self,
        team: &Team,
        rotation: &Rotation<'_, C, W>,
    ) -> Result<()> {
        let workers = &self.workers;
        let sources = self
            .parts
            .iter_mut()
            .zip(&mut self.outboxes[0])
            .zip(&mut self.changes);
        team.each(sources, |_, ((part, outbox), changes)| {
            rotation.scatter(part, outbox, changes, &mut workers.lock())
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
    ) -> Result<()> {
        let workers = &self.workers;
        let sources = self
            .parts
            .iter_mut()
            .zip(&mut self.outboxes[0])
            .zip(&mut self.changes);
        team.each(sources, |_, ((part, outbox), changes)| {
            outbox.reset();
            changes.rows.reset(part.len());
            let mut failure = None;
            let (keys, coeffs) = part.columns_mut();
            let mut workspace = workers.lock();
            let Workspace { scratch, kept, .. } = &mut *workspace;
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
                algebra.act(action, flat(keys), scratch, &mut emit)?;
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
        let workers = &self.workers;
        let sources = self
            .parts
            .iter_mut()
            .zip(&mut self.outboxes[0])
            .zip(&mut self.changes);
        team.each(sources, |_, ((part, outbox), changes)| {
            outbox.reset();
            let physical = &mut workers.lock().gathered;
            let mut negative = [false; BATCH];
            for (keys, coeffs) in part.keys().chunks(BATCH).zip(part.coeffs().chunks(BATCH)) {
                physical.clear();
                physical.extend_from_slice(keys);
                let negative = &mut negative[..keys.len()];
                frame.push(algebra, physical, negative)?;
                for ((&key, coeff), &negative) in physical.iter().zip(coeffs).zip(&*negative) {
                    outbox.stage(key, coeff.times(&one, negative));
                }
            }
            part.clear();
            changes.rows.reset(0);
            outbox.deliver();
            Ok::<_, Error>(())
        })?;
        self.gather(team, false, None, |_, _, _| Ok(()))?;
        Ok(())
    }

    /// Adds the contributions in the outboxes to their partitions, then calls
    /// `finish` for each partition.
    ///
    /// Each destination reads its sources in partition order. If `unique` is
    /// true, a key gets at most one contribution. A new key then stays in
    /// [`Changes::arrivals`], and the caller can reject it without an insert.
    ///
    /// If `next` is a rotation, each partition applies it after `finish`. The
    /// outboxes then have the contributions of that rotation.
    pub(crate) fn gather<T: Send>(
        &mut self,
        team: &Team,
        unique: bool,
        next: Option<&Rotation<'_, C, W>>,
        finish: impl Fn(&mut Partition<C, W>, &mut Changes<C, W>, &mut Workspace<C, W>) -> Result<T>
            + Sync,
    ) -> Result<Vec<T>> {
        let workers = &self.workers;
        let [sources, outboxes] = &mut self.outboxes;
        let sources = &*sources;
        let parts = self.parts.iter_mut().zip(outboxes).zip(&mut self.changes);
        let results = team.each(parts, |owner, ((part, outbox), changes)| {
            let workspace = &mut workers.lock();
            if changes.arrivals.capacity() == 0 {
                changes.arrivals = std::mem::take(&mut workspace.arrivals);
            }
            changes.arrivals.clear();
            changes.grown = !unique;
            let parcels = sources.iter().flat_map(|source| source.for_owner(owner));
            let arrivals = unique.then_some(&mut changes.arrivals);
            // All sources have the same block. A partition with another block
            // cannot use the flags of the arrivals.
            if sources.first().and_then(|source| source.block) != part.block() {
                part.follow(None);
            }
            part.merge(parcels, &mut changes.rows, arrivals)?;
            let result = finish(part, changes, workspace)?;
            if changes.arrivals.is_empty() {
                // The next partition of this thread uses the same space.
                workspace.arrivals = std::mem::take(&mut changes.arrivals);
            }
            if let Some(next) = next {
                next.scatter(part, outbox, changes, workspace)?;
            }
            Ok(result)
        })?;
        if next.is_some() {
            self.outboxes.swap(0, 1);
        }
        Ok(results)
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

// The loops of `Rotation::scatter` are separate functions. In one function they
// need more registers than the processor has.

/// Adds a mark for each row that sends. `keys` and `signs` belong to `rows`,
/// and `first` is the row at the start of the batch.
#[inline(never)]
fn mark<const W: usize>(
    first: u32,
    rows: &[u32],
    keys: &[[u64; W]],
    signs: &[i8],
    generator: &[u64; W],
    count: usize,
    marks: &mut Vec<Mark>,
) {
    let generator = *generator;
    for ((&row, key), &sign) in rows.iter().zip(keys).zip(signs) {
        if sign != 0 {
            let owner = owner(hash(&product(key, &generator)), count);
            marks.push(Mark {
                row: first + row,
                // There are at most `MAX_PARTITIONS` owners.
                owner: owner as u16,
                negative: sign < 0,
            });
        }
    }
}

/// The rows that a rotation changes, and the values that it needs for them.
struct Sender<'a, C: Coeff, const W: usize> {
    marks: &'a [Mark],
    generator: &'a [u64; W],
    sin: &'a C::Multiplier,
    cos: &'a C::Multiplier,
}

impl<C: Coeff, const W: usize> Sender<'_, C, W> {
    /// Changes the rows and puts their contributions in the outbox.
    ///
    /// `sent` gets the row and the position in the outbox of each contribution.
    #[inline(never)]
    fn run(
        &self,
        keys: &[[u64; W]],
        coeffs: &mut [C],
        outbox: &mut Outbox<C, W>,
        changed: &mut RowSet,
        sent: impl Fn(&mut Outbox<C, W>, usize, usize),
    ) {
        let generator = *self.generator;
        for mark in self.marks {
            let row = mark.row as usize;
            let parcel = Parcel {
                key: product(&keys[row], &generator),
                coeff: coeffs[row].times(self.sin, mark.negative),
            };
            let position = outbox.put(mark.owner, parcel);
            sent(outbox, row, position);
            coeffs[row] = coeffs[row].times(self.cos, false);
            changed.insert(row);
        }
    }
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

    #[test]
    fn many_partitions_split_at_a_larger_mean_size() {
        Team::run(false, |team| {
            let mut exchange = Exchange::<f64, 1>::new(team, &[1], vec![1.0], LIGHT_ROWS).unwrap();
            for (count, largest) in [
                (128, 128 * LIGHT_ROWS),
                (256, 256 * LARGE_ROWS),
                (512, 512 * LARGE_ROWS),
                (1024, usize::MAX),
            ] {
                exchange.parts.resize_with(count, Partition::default);
                assert!(!exchange.is_too_small(largest));
                assert_eq!(
                    exchange.is_too_small(largest.saturating_add(1)),
                    count < 1024
                );
            }
        });
    }
}
