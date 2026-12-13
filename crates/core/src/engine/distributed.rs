//!
//! A term sum partitioned over `S` workers, each with a pinned hash partition.
//! Each worker processes its own terms, identifies terms that belong to other
//! workers, and routes them to the appropriate worker after each
//! rotation.
//!
//! Propaq had a similar partitioning idea before [2]. The current version was adopted from monoprop [1].
//!
//! [1]: <https://github.com/Algorithmiq/monoprop>
//!
//! Copyright and license from [1].
//!
//! Copyright 2026 Algorithmiq
//!
//! Licensed under the Apache License, Version 2.0 (the "License");
//! you may not use this file except in compliance with the License.
//! You may obtain a copy of the License at
//!
//! <http://www.apache.org/licenses/LICENSE-2.0>
//!
//! Unless required by applicable law or agreed to in writing, software
//! distributed under the License is distributed on an "AS IS" BASIS,
//! WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//! See the License for the specific language governing permissions and
//! limitations under the License.
//!
//! [2]: <https://github.com/hkbelagali/propaq/commit/36e8a779d3ad6e85f6cb46eef6e1abd62ae76661>
//!

use num_complex::Complex64;
use rayon::prelude::*;

use crate::algebra::basis::{Basis, RotationKernel};
use crate::algebra::coeff::CoeffRepr;
use crate::algebra::compiled::{CompiledBasis, RuntimeScalar, ACTION_NOISE, ACTION_ROTATION};
use crate::algebra::strings::BasisString;
use crate::algebra::tableau::CliffordTableau;
use crate::engine::noise_action::NoiseAction;
use crate::engine::partition::{partition_of, ActionGate, EmitCutoff, Outbox, Routed, TermSum};
use crate::error::Result as EngineResult;
use crate::policy::term_kernel::{LayerContext, NoiseKernel};
use crate::storage::operator_index::{Pos, TermIndexCeilingReached};

/// Tolerance for treating `sin(theta)` as zero when classifying a rotation.
const PHASE_ONLY_EPS: f64 = 1e-9;

/// Keys prefetched together before any of them is probed.
/// This is to promote cache locality.
const PREFETCH_GROUP: usize = 16;

/// Disjoint mutable access to a slice, one element per broadcast worker.
///
/// The lifetime ties the value to the mutable borrow of the slice. The slice
/// stays exclusively borrowed while any `WorkerSlots` exists.
struct WorkerSlots<'a, T> {
    ptr: *mut T,
    len: usize,
    _slice: std::marker::PhantomData<&'a mut [T]>,
}

// SAFETY: `WorkerSlots` only hands out `&mut T` to distinct elements, as
// required by the contract of `take`. `T: Send` lets those exclusive
// references move to other threads. Sharing `&WorkerSlots` is then no more
// permissive than sharing disjoint `&mut T`.
unsafe impl<T: Send> Sync for WorkerSlots<'_, T> {}
// SAFETY: the raw pointer is the only field that blocks `Send`. It points into
// a slice of `T: Send` that stays mutably borrowed for `'a`.
unsafe impl<T: Send> Send for WorkerSlots<'_, T> {}

impl<'a, T> WorkerSlots<'a, T> {
    fn new(slice: &'a mut [T]) -> Self {
        WorkerSlots {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
            _slice: std::marker::PhantomData,
        }
    }

    /// Exclusive reference to element `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index` is not below the slice length.
    ///
    /// # Safety
    ///
    /// No other reference to element `index` may exist while the returned
    /// reference is live. Callers on different threads must use different
    /// indices. The returned reference must not outlive the work item that
    /// took it.
    #[allow(
        clippy::mut_from_ref,
        reason = "callers on different threads take disjoint indices, see the Safety section"
    )]
    unsafe fn take(&self, index: usize) -> &mut T {
        assert!(index < self.len, "worker index out of range");
        // SAFETY: `ptr` and `len` come from one live `&'a mut [T]`, and the
        // assert above puts `index` inside it. The caller guarantees that no
        // other reference to this element exists (see `# Safety`).
        unsafe { &mut *self.ptr.add(index) }
    }
}

/// Generation context and rescue outboxes that the absorb phase drains claims into.
///
/// The slice holds one row of buckets for each partition.
type DrainTarget<'a, Ctx, C, const W: usize> = (&'a Ctx, &'a mut [Vec<Vec<Routed<C, W>>>]);

/// True when partitions and pool workers correspond one to one.
fn broadcast_applies(n_partitions: usize) -> bool {
    n_partitions > 1 && rayon::current_num_threads() == n_partitions
}

/// A run's phase timings and kernel counters, for the verbose log.
#[derive(Clone, Copy, Debug, Default)]
pub struct PhaseStats {
    /// Partitions the run used, which is also its worker count.
    pub partitions: usize,
    /// Wall seconds in the scan phase.
    pub scan_seconds: f64,
    /// Wall seconds in the absorb phase.
    pub absorb_seconds: f64,
    /// Wall seconds in the pair rule's rescue round.
    pub claims_seconds: f64,
    /// Per-worker seconds summed over the scan phase.
    pub scan_busy_seconds: f64,
    /// Per-worker seconds summed over the absorb phase.
    pub absorb_busy_seconds: f64,
    /// Per-worker seconds summed over the pair rule's rescue round.
    pub claims_busy_seconds: f64,
    /// Live terms at the end of the run.
    pub terms: usize,
    /// Inline position capacity the store settled on.
    pub inline_positions: usize,
    /// Rows whose keys spilled past the inline capacity.
    pub overflow_rows: usize,
    /// Rows the scan read.
    pub visited: u64,
    /// Branches the scan emitted.
    pub emitted: u64,
    /// Branches the emit gate refused.
    pub declined: u64,
    /// Emitted branches that landed on a key the destination already held.
    pub exchange_hits: u64,
}

/// A term sum spread across `S` hash partitions.
pub struct PartitionedTermSum<C: CoeffRepr, P: Pos, const W: usize> {
    partitions: Vec<TermSum<C, P, W>>,
    /// Scratch routing buffers indexed `[source][destination]`, reused across gates so
    /// a gate does not allocate.
    outboxes: Vec<Vec<Vec<Routed<C, W>>>>,
    /// Routing buffers for the pair rule's rescues, kept separate from
    /// `outboxes` rather than reusing them. Absorbing terms from an inbox
    /// right after a partition writes terms to outboxes, so this could cause
    /// race conditions if we have the same buffer for both.
    rescue_outboxes: Vec<Vec<Vec<Routed<C, W>>>>,
    /// Tableau for Clifford deferral
    frame: CliffordTableau<W>,
    /// Whether or not to use Clifford deferral.
    /// This is disabled when we're using a term-aware noise/truncation kernel.
    defer_cliffords: bool,
    /// Cumulative seconds in the scan phase and the absorb phase.
    scan_seconds: f64,
    absorb_seconds: f64,
    /// Summed per-worker time inside the two phases
    scan_busy_nanos: std::sync::atomic::AtomicU64,
    absorb_busy_nanos: std::sync::atomic::AtomicU64,
    /// Wall seconds for claims
    claims_seconds: f64,
    /// Wall seconds in the post-gate action reclaim.
    reclaim_action_seconds: f64,
    /// Summed per-worker time inside the pair rule's rescue round
    claims_busy_nanos: std::sync::atomic::AtomicU64,
    n_units: usize,
    runtime_basis: Option<std::sync::Arc<CompiledBasis>>,
}

impl<C: CoeffRepr, P: Pos, const W: usize> PartitionedTermSum<C, P, W> {
    /// Creates an empty term sum over `n_partitions` partitions.
    pub fn new(n_units: usize, n_partitions: usize) -> Self {
        let s = n_partitions.max(1);
        PartitionedTermSum {
            partitions: (0..s).map(|_| TermSum::new(n_units)).collect(),
            outboxes: (0..s)
                .map(|_| (0..s).map(|_| Vec::new()).collect())
                .collect(),
            rescue_outboxes: (0..s)
                .map(|_| (0..s).map(|_| Vec::new()).collect())
                .collect(),
            // The basis is not known yet. A runtime descriptor replaces this
            // identity frame with its exact width before any conjugation.
            frame: CliffordTableau::with_bits(
                n_units.saturating_mul(2).min(BasisString::<W>::num_bits()),
            ),
            defer_cliffords: true,
            scan_seconds: 0.0,
            absorb_seconds: 0.0,
            scan_busy_nanos: std::sync::atomic::AtomicU64::new(0),
            absorb_busy_nanos: std::sync::atomic::AtomicU64::new(0),
            claims_seconds: 0.0,
            reclaim_action_seconds: 0.0,
            claims_busy_nanos: std::sync::atomic::AtomicU64::new(0),
            n_units,
            runtime_basis: None,
        }
    }

    /// Creates an empty term sum holding `width` positions inline per row.
    pub fn with_inline_positions(n_units: usize, n_partitions: usize, width: usize) -> Self {
        let s = n_partitions.max(1);
        PartitionedTermSum {
            partitions: (0..s)
                .map(|_| TermSum::with_inline_positions(n_units, width))
                .collect(),
            outboxes: (0..s)
                .map(|_| (0..s).map(|_| Vec::new()).collect())
                .collect(),
            rescue_outboxes: (0..s)
                .map(|_| (0..s).map(|_| Vec::new()).collect())
                .collect(),
            // One-bit bases can have more units than half the storage width.
            // The runtime descriptor sets their exact frame width later.
            frame: CliffordTableau::with_bits(
                n_units.saturating_mul(2).min(BasisString::<W>::num_bits()),
            ),
            defer_cliffords: true,
            scan_seconds: 0.0,
            absorb_seconds: 0.0,
            scan_busy_nanos: std::sync::atomic::AtomicU64::new(0),
            absorb_busy_nanos: std::sync::atomic::AtomicU64::new(0),
            claims_seconds: 0.0,
            reclaim_action_seconds: 0.0,
            claims_busy_nanos: std::sync::atomic::AtomicU64::new(0),
            n_units,
            runtime_basis: None,
        }
    }

    /// Install a descriptor and reset the frame to its basis-defined identity.
    ///
    /// # Panics
    ///
    /// Panics if the descriptor key width exceeds this store's width.
    pub fn set_runtime_basis(
        &mut self,
        basis: Option<std::sync::Arc<CompiledBasis>>,
        query_failed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) {
        if let Some(compiled) = basis.as_ref() {
            self.frame = CliffordTableau::with_bits(compiled.n_units() * compiled.bits_per_unit());
        }
        self.runtime_basis = basis.clone();
        for partition in &mut self.partitions {
            partition.set_runtime_basis(basis.clone(), query_failed.clone());
        }
    }

    /// Returns true if the term sum holds a compiled basis descriptor.
    pub fn has_runtime_basis(&self) -> bool {
        self.runtime_basis.is_some()
    }

    /// Returns the compiled basis descriptor, if the term sum holds one.
    pub fn runtime_basis(&self) -> Option<&std::sync::Arc<CompiledBasis>> {
        self.runtime_basis.as_ref()
    }

    fn conjugate_key<A: Basis<W>>(
        &self,
        key: &BasisString<W>,
        inverse: bool,
    ) -> (BasisString<W>, f64) {
        if let Some(basis) = self.runtime_basis.as_ref() {
            match self.frame.conjugate_with(key, inverse, &|left, right| {
                basis.tableau_product(left, right)
            }) {
                Ok(value) => value,
                Err(_) => {
                    for partition in &self.partitions {
                        partition.mark_runtime_query_failed();
                    }
                    (*key, 1.0)
                }
            }
        } else if inverse {
            self.frame.conjugate_generator::<A>(key)
        } else {
            self.frame.conjugate::<A>(key)
        }
    }

    /// Drops the terms above `max_weight` or below `min_coeff` in magnitude,
    /// with the weight query of the compiled basis.
    ///
    /// Returns the number of dropped terms. A term sum without a compiled
    /// basis drops nothing.
    ///
    /// # Errors
    ///
    /// Returns [`TermIndexCeilingReached`] if a partition cannot rebuild its
    /// index for the kept terms.
    pub fn reclaim_runtime_bounds<A: Basis<W>>(
        &mut self,
        max_weight: Option<u32>,
        min_coeff: Option<f64>,
    ) -> Result<usize, crate::engine::partition::PropagationError> {
        let Some(basis) = self.runtime_basis.clone() else {
            return Ok(0);
        };
        let mut cutoff = EmitCutoff::none();
        cutoff.max_weight = max_weight;
        cutoff.min_coeff = min_coeff;
        cutoff.use_keep = false;
        cutoff.runtime_basis = Some(basis);
        if let Some(partition) = self.partitions.first() {
            cutoff.runtime_query_failed = partition.runtime_query_failed.clone();
        }
        self.reclaim::<A>(&cutoff)
    }

    /// Number of qubits or modes this term sum is sized for.
    #[inline]
    pub fn n_units(&self) -> usize {
        self.n_units
    }

    /// Total live terms across every partition.
    pub fn len(&self) -> usize {
        self.partitions.iter().map(|p| p.len()).sum()
    }

    /// True if no partition holds a term.
    pub fn is_empty(&self) -> bool {
        self.partitions.iter().all(|p| p.is_empty())
    }

    /// Rows whose positions spilled out of their inline width
    pub fn overflow_rows(&self) -> usize {
        self.partitions
            .iter()
            .map(|p| p.store().overflow_len())
            .sum()
    }

    /// Children routed and children that landed on an existing row
    /// across partitions
    pub fn exchange_counts(&self) -> (u64, u64) {
        self.partitions
            .iter()
            .map(|p| p.exchange_counts())
            .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    }

    /// Anticommuting rows the scan reached and branches it declined, summed
    /// across partitions.
    pub fn scan_counts(&self) -> (u64, u64) {
        self.partitions
            .iter()
            .map(|p| p.scan_counts())
            .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    }

    /// Returns the cumulative sum and the maximum of the discarded
    /// coefficient magnitudes across all partitions.
    pub fn discard_stats(&self) -> (f64, f64) {
        self.partitions
            .iter()
            .map(|p| p.discard_stats())
            .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1.max(b.1)))
    }

    /// Bytes of resident key storage across every partition.
    pub fn key_bytes(&self) -> usize {
        self.partitions.iter().map(|p| p.key_bytes()).sum()
    }

    /// Adds `coeff` to `key`'s term, routing it to the owning partition.
    ///
    /// # Errors
    ///
    /// Returns [`TermIndexCeilingReached`] if a new term does not fit in the
    /// owning partition.
    pub fn add(&mut self, key: &BasisString<W>, coeff: C) -> Result<(), TermIndexCeilingReached> {
        let owner = partition_of(key, self.partitions.len());
        self.partitions[owner].add(key, coeff)
    }

    /// Load initial rows on their owning workers, preserving per-key sum order.
    ///
    /// Staging uses temporary storage proportional to the input size. Small
    /// inputs keep the serial path to avoid a pool phase and staging buffers.
    pub(crate) fn add_many(
        &mut self,
        inputs: impl Iterator<Item = (BasisString<W>, C)>,
    ) -> Result<(), TermIndexCeilingReached> {
        let size = self.partitions.len();
        if size == 1 || inputs.size_hint().1.is_some_and(|count| count < 4096) {
            for (key, coefficient) in inputs {
                self.add(&key, coefficient)?;
            }
            return Ok(());
        }
        let mut groups: Vec<Vec<(BasisString<W>, C)>> = (0..size).map(|_| Vec::new()).collect();
        for (key, coefficient) in inputs {
            groups[partition_of(&key, size)].push((key, coefficient));
        }
        let load = |partition: &mut TermSum<C, P, W>, rows: &mut Vec<(BasisString<W>, C)>| {
            for (key, coefficient) in rows.drain(..) {
                partition.add(&key, coefficient)?;
            }
            Ok(())
        };
        if broadcast_applies(size) {
            let partitions = WorkerSlots::new(&mut self.partitions);
            let groups = WorkerSlots::new(&mut groups);
            let results = rayon::broadcast(|worker| {
                let index = worker.index();
                // SAFETY: Broadcast invokes each worker index once. Both
                // slices remain exclusively borrowed until all workers return.
                // Each invocation accesses only its own partition and row list.
                let (partition, rows) = unsafe { (partitions.take(index), groups.take(index)) };
                load(partition, rows)
            });
            for result in results {
                result?;
            }
            return Ok(());
        }
        self.partitions
            .par_iter_mut()
            .zip(groups.par_iter_mut())
            .try_for_each(|(partition, rows)| load(partition, rows))
    }

    /// Every live term with the deferred tableau applied, partition by partition.
    pub fn iter<A: Basis<W>>(&self) -> impl Iterator<Item = (BasisString<W>, f64, &C)> + '_ {
        self.partitions.iter().flat_map(move |p| {
            p.iter().map(move |(key, c)| {
                let (image, sign) = self.conjugate_key::<A>(&key, false);
                (image, sign, c)
            })
        })
    }

    /// Applies the rotation generated by `gen`, returning the number of new
    /// terms created across all partitions.
    ///
    /// # Errors
    ///
    /// Returns a [`PropagationError`](crate::engine::partition::PropagationError)
    /// if a compiled numeric action gets no real angle, if a gate produces a
    /// complex factor for real coefficients, if a batch kernel fails, or if a
    /// new term does not fit in a partition.
    pub fn apply_rotation<A: Basis<W>>(
        &mut self,
        gen: &BasisString<W>,
        param: &C::GateParam,
        cutoff: &EmitCutoff,
    ) -> Result<usize, crate::engine::partition::PropagationError> {
        self.apply_phased_rotation::<A>(gen, param, Complex64::new(1.0, 0.0), cutoff)
    }

    /// Apply a rotation with an explicit generator phase.
    ///
    /// # Errors
    ///
    /// Returns a propagation error for a failed kernel, an invalid coefficient
    /// representation or a full partition index.
    pub fn apply_phased_rotation<A: Basis<W>>(
        &mut self,
        gen: &BasisString<W>,
        param: &C::GateParam,
        phase: Complex64,
        cutoff: &EmitCutoff,
    ) -> Result<usize, crate::engine::partition::PropagationError> {
        if self.is_empty() {
            return Ok(0);
        }
        if let Some(kernel) = cutoff.batch_kernel.as_ref() {
            if !A::HAS_ACTION
                || (cutoff.batch_kernel.is_some() && C::SYMBOLIC_ACTION)
                || kernel.n_units() != self.n_units
                || kernel.words() != W
                || phase != Complex64::new(1.0, 0.0)
                || (!C::SYMBOLIC_ACTION
                    && C::real_angle(param).is_none_or(|theta| !theta.is_finite()))
            {
                return Err(crate::engine::partition::PropagationError::BatchKernelFailure);
            }
        }
        if let Some(runtime) = cutoff.runtime_basis.as_ref() {
            if runtime.n_units() != self.n_units
                || runtime.word_count() != W
                || (C::SYMBOLIC_ACTION && runtime.symbolic_action.is_none())
                || (!C::SYMBOLIC_ACTION
                    && runtime.dynamic_action.is_none()
                    && runtime.fixed_action.is_none())
                || (phase != Complex64::new(1.0, 0.0)
                    && !runtime.has_flag(crate::algebra::compiled::FLAG_HAS_GENERATOR_PHASE))
            {
                return Err(crate::engine::partition::PropagationError::BatchKernelFailure);
            }
        }
        let effective = cutoff.at_size(self.len());
        let cutoff: &EmitCutoff = &effective;

        if self.defer_cliffords {
            if let Some(basis) = self
                .runtime_basis
                .as_ref()
                .filter(|basis| basis.has_flag(crate::algebra::compiled::FLAG_SUPPORTS_FRAME))
            {
                if let Some(angle) = C::real_angle(param) {
                    let step = CliffordTableau::for_compiled_rotation(
                        basis,
                        gen,
                        angle,
                        phase,
                        PHASE_ONLY_EPS,
                    )
                    .map_err(|_| crate::engine::partition::PropagationError::BatchKernelFailure)?;
                    if let Some(step) = step {
                        if cutoff.max_weight.is_none() {
                            self.frame
                                .compose_with(&step, &|left, right| {
                                    basis.tableau_product(left, right)
                                })
                                .map_err(|_| {
                                    crate::engine::partition::PropagationError::BatchKernelFailure
                                })?;
                            return Ok(0);
                        }
                    }
                }
            }
        }

        if self.defer_cliffords && A::SUPPORTS_FRAME && !A::HAS_ACTION {
            if let Some(step) =
                CliffordTableau::<W>::for_rotation::<A, C>(self.n_units, gen, param, PHASE_ONLY_EPS)
            {
                if cutoff.max_weight.is_none() || !step.changes_weight() {
                    self.frame.compose::<A>(&step);
                    return Ok(0);
                }
            }
        }

        let (gen, sign) = self.conjugate_key::<A>(gen, true);
        let ctx = if A::HAS_ACTION {
            let angle = if C::SYMBOLIC_ACTION && A::HAS_SYMBOLIC_ACTION {
                0.0
            } else {
                C::real_angle(param)
                    .ok_or(crate::engine::partition::PropagationError::MissingRealAngle)?
            };
            A::prepare_phased_action(&gen, self.n_units, angle, self.len(), phase)
        } else {
            A::Rotation::make_sized_gen_context(&gen, sign, self.n_units)
        };
        if let Some(cos_t) = C::phase_only_scale(param, PHASE_ONLY_EPS).filter(|_| !A::HAS_ACTION) {
            self.partitions
                .par_iter_mut()
                .for_each(|p| p.scale_anticommuting::<A>(&ctx, cos_t));
            return Ok(0);
        }

        let runtime_angle = if C::SYMBOLIC_ACTION {
            let angle = C::symbolic_angle(param);
            Some(RuntimeScalar::Symbolic(
                if self.runtime_basis.is_some() && sign != 1.0 {
                    crate::algebra::scalar::Scalar::real(sign) * angle
                } else {
                    angle
                },
            ))
        } else {
            C::real_angle(param).map(|angle| {
                RuntimeScalar::Numeric(Complex64::new(
                    if self.runtime_basis.is_some() {
                        angle * sign
                    } else {
                        angle
                    },
                    0.0,
                ))
            })
        };
        self.apply_prepared::<A>(
            &ctx,
            Some(param),
            cutoff,
            runtime_angle,
            phase,
            ACTION_ROTATION,
        )
    }

    pub(crate) fn apply_noise_action<A: Basis<W>>(
        &mut self,
        strength: f64,
        cutoff: &EmitCutoff,
    ) -> Result<usize, crate::engine::partition::PropagationError> {
        if self.is_empty() {
            return Ok(0);
        }
        let mut cutoff = cutoff.clone();
        cutoff.batch_kernel = None;
        let cutoff = cutoff.at_size(self.len());
        let ctx = A::prepare_noise_action(self.n_units, strength);
        self.apply_prepared::<NoiseAction<A>>(
            &ctx,
            None,
            &cutoff,
            Some(RuntimeScalar::Numeric(Complex64::new(strength, 0.0))),
            Complex64::new(1.0, 0.0),
            ACTION_NOISE,
        )
    }

    fn apply_prepared<A: Basis<W>>(
        &mut self,
        ctx: &A::GenContext,
        param: Option<&C::GateParam>,
        cutoff: &EmitCutoff,
        runtime_angle: Option<RuntimeScalar>,
        phase: Complex64,
        action_kind: u32,
    ) -> Result<usize, crate::engine::partition::PropagationError> {
        let s = self.partitions.len();

        // The compiled fold depends only on the gate, not on the partition.
        let mut prepared;
        let cutoff = if action_kind == ACTION_ROTATION && !C::SYMBOLIC_ACTION {
            if let Some(basis) = cutoff.runtime_basis.as_ref().filter(|basis| {
                // A direct binary rotation needs its fold even on small stores
                // so declined branches can avoid the sign call and key read.
                // The previous threshold amortized one query per partition.
                // this query is now shared once for the entire gate.
                (basis.rotation_sign.is_some()
                    && basis.has_flag(crate::algebra::compiled::FLAG_BINARY_ROTATION)
                    && phase == Complex64::new(1.0, 0.0)
                    && cutoff.batch_kernel.is_none())
                    || self.partitions.iter().any(|p| {
                        p.len()
                            >= basis
                                .bits_per_unit()
                                .saturating_mul(self.n_units)
                                .saturating_mul(2)
                    })
            }) {
                let fold = basis
                    .action_fold(A::generator(ctx))
                    .map_err(|_| crate::engine::partition::PropagationError::BatchKernelFailure)?;
                prepared = cutoff.clone();
                prepared.prepared_fold = Some(fold.map(|f| f.masks[0].words().to_vec()));
                &prepared
            } else {
                cutoff
            }
        } else {
            cutoff
        };

        let mut outboxes = std::mem::take(&mut self.outboxes);
        let scan_busy = &self.scan_busy_nanos;
        let t_scan = std::time::Instant::now();
        let gate = ActionGate {
            angle: runtime_angle,
            phase,
            kind: action_kind,
        };
        let scanned = Self::scan_phase::<A>(
            &mut self.partitions,
            &mut outboxes,
            ctx,
            param,
            cutoff,
            &gate,
            scan_busy,
        );
        self.scan_seconds += t_scan.elapsed().as_secs_f64();
        if let Err(error) = scanned {
            self.outboxes = outboxes;
            return Err(error.into());
        }
        if !C::SUPPORTS_COMPLEX
            && (A::HAS_ACTION)
            && self.partitions.iter().any(TermSum::action_failed)
        {
            self.outboxes = outboxes;
            return Err(crate::engine::partition::PropagationError::NonRealFactor);
        }
        if (cutoff.batch_kernel.is_some() || cutoff.runtime_basis.is_some())
            && self.partitions.iter().any(TermSum::batch_failed)
        {
            self.outboxes = outboxes;
            return Err(crate::engine::partition::PropagationError::BatchKernelFailure);
        }

        let mut rescues = std::mem::take(&mut self.rescue_outboxes);
        let t_absorb = std::time::Instant::now();
        let mut added = Self::absorb_exchange::<A>(
            &mut self.partitions,
            &outboxes,
            s,
            &self.absorb_busy_nanos,
            Some((ctx, &mut rescues[..])),
        )?;
        self.absorb_seconds += t_absorb.elapsed().as_secs_f64();

        if rescues.iter().any(|row| row.iter().any(|b| !b.is_empty())) {
            let t_claims = std::time::Instant::now();
            added += Self::absorb_exchange::<A>(
                &mut self.partitions,
                &rescues,
                s,
                &self.claims_busy_nanos,
                None,
            )?;
            self.claims_seconds += t_claims.elapsed().as_secs_f64();
        }

        self.rescue_outboxes = rescues;
        self.outboxes = outboxes;
        if (cutoff.batch_kernel.is_some() || cutoff.runtime_basis.is_some())
            && self.partitions.iter().any(TermSum::batch_failed)
        {
            return Err(crate::engine::partition::PropagationError::BatchKernelFailure);
        }
        // These rows already use native rotation emission/claim semantics.
        // reclaim_action is a no-op unless cosine is exactly zero. Avoid a
        // third worker-pool synchronization for that no-op on every gate.
        let direct_binary = !C::SYMBOLIC_ACTION
            && action_kind == ACTION_ROTATION
            && phase == Complex64::new(1.0, 0.0)
            && cutoff.batch_kernel.is_none()
            && cutoff.runtime_basis.as_ref().is_some_and(|basis| {
                basis.rotation_sign.is_some()
                    && basis.has_flag(crate::algebra::compiled::FLAG_BINARY_ROTATION)
            })
            && matches!(&gate.angle, Some(RuntimeScalar::Numeric(z))
                if z.im == 0.0 && z.re.is_finite() && z.re.cos() != 0.0);
        if A::HAS_ACTION && !direct_binary {
            let t_reclaim = std::time::Instant::now();
            self.partitions
                .par_iter_mut()
                .try_for_each(|p| p.reclaim_action::<A>(cutoff).map(|_| ()))?;
            self.reclaim_action_seconds += t_reclaim.elapsed().as_secs_f64();
        }
        Ok(added)
    }

    fn scan_phase<A: Basis<W>>(
        partitions: &mut [TermSum<C, P, W>],
        outboxes: &mut [Vec<Vec<Routed<C, W>>>],
        ctx: &A::GenContext,
        param: Option<&C::GateParam>,
        cutoff: &EmitCutoff,
        gate: &ActionGate,
        busy_nanos: &std::sync::atomic::AtomicU64,
    ) -> EngineResult<()> {
        let s = partitions.len();
        let body = |partition: &mut TermSum<C, P, W>, outbox: &mut Vec<Vec<Routed<C, W>>>| {
            let t = std::time::Instant::now();
            let input_rows = partition.len();
            let emitted_before = partition.exchange_counts().0;
            for bucket in outbox.iter_mut() {
                bucket.clear();
            }
            if A::HAS_ACTION {
                partition.scan_action_into::<A>(
                    ctx,
                    param,
                    cutoff,
                    gate.clone(),
                    &mut Outbox::new(s, outbox),
                )?;
            } else {
                let param = param.expect(
                    "only noise actions pass no parameter, and they always take the action path",
                );
                partition.scan_into::<A>(ctx, param, cutoff, s, outbox)?;
            }
            let elapsed = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
            busy_nanos.fetch_add(elapsed, std::sync::atomic::Ordering::Relaxed);
            let emitted = partition.exchange_counts().0 - emitted_before;
            if let Some(timings) = &mut partition.worker_timings {
                timings.scan_ns.push(elapsed);
                timings.input_rows.push(input_rows);
                timings.output_branches.push(emitted);
            }
            Ok(())
        };

        if broadcast_applies(partitions.len()) {
            let (ps, obs) = (WorkerSlots::new(partitions), WorkerSlots::new(outboxes));
            let results = rayon::broadcast(|worker| {
                let i = worker.index();
                // SAFETY: `rayon::broadcast` runs this closure once per pool thread and `i`
                // is the unique `worker.index()`. No other invocation takes index `i` from
                // `ps` or `obs`. `take` checks the bound. The mutable borrows behind `ps`
                // and `obs` last until the broadcast returns.
                let (partition, outbox) = unsafe { (ps.take(i), obs.take(i)) };
                body(partition, outbox)
            });
            for result in results {
                result?;
            }
            return Ok(());
        }
        partitions
            .par_iter_mut()
            .zip(outboxes.par_iter_mut())
            .try_for_each(|(p, o)| body(p, o))
    }

    fn absorb_exchange<A: Basis<W>>(
        partitions: &mut [TermSum<C, P, W>],
        outboxes: &[Vec<Vec<Routed<C, W>>>],
        s: usize,
        busy_nanos: &std::sync::atomic::AtomicU64,
        drain_into: Option<DrainTarget<'_, A::GenContext, C, W>>,
    ) -> Result<usize, TermIndexCeilingReached> {
        let drain = drain_into.map(|(ctx, rows)| (ctx, WorkerSlots::new(rows)));
        let body = |dst: usize,
                    partition: &mut TermSum<C, P, W>|
         -> Result<usize, TermIndexCeilingReached> {
            let t = std::time::Instant::now();
            let mut added = 0usize;

            let stream = || (0..s).flat_map(|src| outboxes[src][dst].iter());
            let mut ahead = stream();
            for msg in ahead.by_ref().take(PREFETCH_GROUP) {
                partition.prefetch(msg.hash);
            }
            for msg in stream() {
                if let Some(next) = ahead.next() {
                    partition.prefetch(next.hash);
                }
                if partition.absorb_routed(msg)? {
                    added += 1;
                }
            }
            if let Some((ctx, rows)) = &drain {
                // SAFETY: each call of `body` uses its own `dst`. The broadcast path passes
                // the unique worker index. The fallback path passes the enumeration index of
                // one partition. So no other call takes row `dst`. `take` checks the bound.
                let outbox = unsafe { rows.take(dst) };
                for bucket in outbox.iter_mut() {
                    bucket.clear();
                }
                partition.drain_claims::<A>(ctx, s, outbox);
            }
            let elapsed = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
            busy_nanos.fetch_add(elapsed, std::sync::atomic::Ordering::Relaxed);
            if let Some(timings) = &mut partition.worker_timings {
                timings.absorb_ns.push(elapsed);
            }
            Ok(added)
        };

        if broadcast_applies(partitions.len()) {
            let ps = WorkerSlots::new(partitions);
            let counts = rayon::broadcast(|worker| {
                let dst = worker.index();

                // SAFETY: `rayon::broadcast` runs this closure once per pool thread and
                // `worker.index()` is unique per thread. No other invocation takes this
                // index. `take` checks the bound. The mutable borrow behind `ps` lasts until
                // the broadcast returns.
                body(dst, unsafe { ps.take(dst) })
            });
            let mut total = 0usize;
            for count in counts {
                total += count?;
            }
            return Ok(total);
        }

        let counts: Result<Vec<usize>, TermIndexCeilingReached> = partitions
            .par_iter_mut()
            .enumerate()
            .map(|(dst, p)| body(dst, p))
            .collect();
        Ok(counts?.into_iter().sum())
    }

    /// Widens the inline row when too many rows have spilled into the overflow
    /// map, returning the new width if it changed.
    pub fn repack_if_overflowing(&mut self, threshold: f64) -> Option<usize> {
        let live = self.len();
        if live == 0 {
            return None;
        }
        let overflow = self.overflow_rows() as f64 / live as f64;
        if overflow < threshold {
            return None;
        }
        // Enough headroom that the next repack is not immediate.
        let width = (self.partitions[0].inline_width() * 2)
            .min(crate::storage::operator_index::MAX_INLINE_POSITIONS);
        if width <= self.partitions[0].inline_width() {
            return None;
        }
        for partition in self.partitions.iter_mut() {
            if partition.repack(width).is_err() {
                return None;
            }
        }
        Some(width)
    }

    /// Scales every coefficient by `factor(weight)`, across every partition.
    pub fn scale_by_weight<A: Basis<W>>(&mut self, factor: impl Fn(u32) -> f64 + Sync) {
        let body = |partition: &mut TermSum<C, P, W>| partition.scale_by_weight::<A>(&factor);
        if broadcast_applies(self.partitions.len()) {
            let ps = WorkerSlots::new(&mut self.partitions);
            rayon::broadcast(|worker| {
                // SAFETY: `rayon::broadcast` runs this closure once per pool thread and
                // `worker.index()` is unique per thread. No other invocation takes this
                // index. `take` checks the bound. The mutable borrow behind `ps` lasts until
                // the broadcast returns.
                body(unsafe { ps.take(worker.index()) })
            });
            return;
        }
        self.partitions.par_iter_mut().for_each(body);
    }

    /// [`PartitionedTermSum::scale_by_weight`] for a factor that can fail.
    pub fn try_scale_by_weight<A: Basis<W>, E>(
        &mut self,
        mut factor: impl FnMut(u32) -> Result<f64, E>,
    ) -> Result<(), E> {
        for partition in self.partitions.iter_mut() {
            partition.try_scale_by_weight::<A, E>(&mut factor)?;
        }
        Ok(())
    }

    /// Scales every coefficient by a kernel's factor, across every partition.
    ///
    /// # Errors
    ///
    /// Returns an error if the kernel or the basis weight query fails.
    pub fn scale_by_key<A: Basis<W>>(
        &mut self,
        kernel: &dyn NoiseKernel,
        layer: LayerContext,
    ) -> EngineResult<()> {
        self.try_scale_partitions(|partition| partition.scale_by_key::<A>(kernel, layer))
    }

    pub(crate) fn scale_by_weight_table<A: Basis<W>>(&mut self, table: &[f64]) -> EngineResult<()> {
        self.try_scale_partitions(|partition| partition.scale_by_weight_table::<A>(table))
    }

    fn try_scale_partitions(
        &mut self,
        body: impl Fn(&mut TermSum<C, P, W>) -> EngineResult<()> + Sync + Send,
    ) -> EngineResult<()> {
        if broadcast_applies(self.partitions.len()) {
            let ps = WorkerSlots::new(&mut self.partitions);
            let results = rayon::broadcast(|worker| {
                // SAFETY: `rayon::broadcast` runs this closure once per pool thread and
                // `worker.index()` is unique per thread. No other invocation takes this
                // index. `take` checks the bound. The mutable borrow behind `ps` lasts until
                // the broadcast returns.
                body(unsafe { ps.take(worker.index()) })
            });
            for result in results {
                result?;
            }
            return Ok(());
        }
        self.partitions.par_iter_mut().try_for_each(body)
    }

    /// [`PartitionedTermSum::scale_by_key`] for a factor that can fail.
    pub fn try_scale_by_key<A: Basis<W>, E>(
        &mut self,
        mut factor: impl FnMut(&BasisString<W>, u32) -> Result<f64, E>,
    ) -> Result<(), E> {
        for partition in self.partitions.iter_mut() {
            partition.try_scale_by_key::<A, E>(&mut factor)?;
        }
        Ok(())
    }

    /// Maps every partition in parallel, returning one value each in order.
    pub fn map_partitions<R: Send>(
        &mut self,
        f: impl Fn(&mut TermSum<C, P, W>, &CliffordTableau<W>) -> R + Sync + Send,
    ) -> Vec<R> {
        let PartitionedTermSum {
            partitions, frame, ..
        } = self;
        partitions.par_iter_mut().map(|p| f(p, frame)).collect()
    }

    /// Hands each partition's coefficient column to `f`, on the pinned dispatch.
    pub fn with_coeffs_mut(&mut self, f: impl Fn(&mut [C]) + Sync) {
        let body = |partition: &mut TermSum<C, P, W>| partition.with_coeffs_mut(&f);
        if broadcast_applies(self.partitions.len()) {
            let ps = WorkerSlots::new(&mut self.partitions);
            rayon::broadcast(|worker| {
                // SAFETY: `rayon::broadcast` runs this closure once per pool thread and
                // `worker.index()` is unique per thread. No other invocation takes this
                // index. `take` checks the bound. The mutable borrow behind `ps` lasts until
                // the broadcast returns.
                body(unsafe { ps.take(worker.index()) })
            });
            return;
        }
        self.partitions.par_iter_mut().for_each(body);
    }

    /// Sums `measure` over every live coefficient in all partitions.
    pub fn sum_coeffs(&self, measure: impl Fn(&C) -> u128 + Sync) -> u128 {
        self.partitions
            .par_iter()
            .map(|p| p.sum_coeffs(&measure))
            .sum()
    }

    /// Drops every term `keep` rejects, returning how many went.
    ///
    /// # Errors
    ///
    /// Returns [`TermIndexCeilingReached`] if a partition cannot rebuild its
    /// index for the kept terms.
    pub fn retain<A: Basis<W>>(
        &mut self,
        keep: impl Fn(&BasisString<W>, &C) -> bool + Sync,
    ) -> Result<usize, TermIndexCeilingReached> {
        self.try_retain(|key, coeff| Ok(keep(key, coeff)))
    }

    pub(crate) fn try_retain<E: From<TermIndexCeilingReached> + Send>(
        &mut self,
        keep: impl Fn(&BasisString<W>, &C) -> Result<bool, E> + Sync,
    ) -> Result<usize, E> {
        let body = |partition: &mut TermSum<C, P, W>| partition.try_reclaim(&keep);
        if broadcast_applies(self.partitions.len()) {
            let ps = WorkerSlots::new(&mut self.partitions);
            let counts = rayon::broadcast(|worker| {
                // SAFETY: `rayon::broadcast` runs this closure once per pool thread and
                // `worker.index()` is unique per thread. No other invocation takes this
                // index. `take` checks the bound. The mutable borrow behind `ps` lasts until
                // the broadcast returns.
                body(unsafe { ps.take(worker.index()) })
            });
            let mut total = 0usize;
            for c in counts {
                total += c?;
            }
            return Ok(total);
        }
        let counts: Result<Vec<usize>, E> = self.partitions.par_iter_mut().map(body).collect();
        Ok(counts?.into_iter().sum())
    }

    /// Drops every term the cutoff no longer admits, across every partition.
    ///
    /// Returns the number of dropped terms.
    ///
    /// # Errors
    ///
    /// Returns an error if a predicate fails or the term index cannot rebuild.
    pub fn reclaim<A: Basis<W>>(
        &mut self,
        cutoff: &EmitCutoff,
    ) -> Result<usize, crate::engine::partition::PropagationError> {
        let effective = cutoff.at_size(self.len());
        let cutoff = &*effective;
        if cutoff.max_weight.is_none()
            && cutoff.min_coeff.is_none()
            && cutoff.term.is_none()
            && !(A::HAS_KEEP && cutoff.use_keep)
        {
            return Ok(0);
        }
        let n_units = self.n_units;

        let body = |partition: &mut TermSum<C, P, W>| {
            if cutoff.runtime_basis.is_some() {
                return partition.reclaim_with_cutoff::<A>(cutoff);
            }
            match &cutoff.term {
                Some(kernel) => {
                    let compiled =
                        partition.reclaim_by_kernel::<A>(kernel.as_ref(), cutoff.layer)?;
                    let standard = partition.reclaim(|key, coefficient| {
                        cutoff.admits_key::<A, W>(key, n_units) && cutoff.admits_coeff(coefficient)
                    })?;
                    Ok(compiled + standard)
                }
                None => partition.try_reclaim(|key, coeff| {
                    Ok(cutoff.admits_initial::<A, C, W>(key, coeff, n_units)?)
                }),
            }
        };

        if broadcast_applies(self.partitions.len()) {
            let ps = WorkerSlots::new(&mut self.partitions);
            let counts = rayon::broadcast(|worker| {
                // SAFETY: `rayon::broadcast` runs this closure once per pool thread and
                // `worker.index()` is unique per thread. No other invocation takes this
                // index. `take` checks the bound. The mutable borrow behind `ps` lasts until
                // the broadcast returns.
                body(unsafe { ps.take(worker.index()) })
            });
            let mut total = 0usize;
            for c in counts {
                total += c?;
            }
            return Ok(total);
        }
        let counts: Result<Vec<usize>, crate::engine::partition::PropagationError> =
            self.partitions.par_iter_mut().map(body).collect();
        Ok(counts?.into_iter().sum())
    }

    /// Live terms whose magnitude has fallen below `threshold`.
    pub fn terms_below(&self, threshold: f64) -> usize {
        self.partitions
            .par_iter()
            .map(|p| p.iter().filter(|(_, c)| c.magnitude() < threshold).count())
            .sum()
    }

    /// Cumulative seconds spent in the scan phase and the absorb phase.
    pub fn phase_seconds(&self) -> (f64, f64) {
        (self.scan_seconds, self.absorb_seconds)
    }

    /// Everything the kernel already counted, gathered for the run's log.
    pub fn phase_stats(&self, inline_positions: usize) -> PhaseStats {
        for (index, partition) in self.partitions.iter().enumerate() {
            if let Some(timings) = &partition.worker_timings {
                eprintln!(
                    "{{\"propaq_worker_stats\":{{\"partition\":{index},\"terms\":{},\"scan_ns\":{:?},\"absorb_ns\":{:?},\"input_rows\":{:?},\"output_branches\":{:?}}}}}",
                    partition.len(), timings.scan_ns, timings.absorb_ns,
                    timings.input_rows, timings.output_branches,
                );
            }
        }
        // `PROPAQ_ENGINE_DEBUG` is a documented diagnostic interface (see
        // docs/architecture/compiler.md). It writes one JSON line to stderr.
        if std::env::var_os("PROPAQ_ENGINE_DEBUG").is_some() {
            let (folded, unfolded) = self
                .partitions
                .iter()
                .map(TermSum::fold_gate_counts)
                .fold((0, 0), |(a, b), (c, d)| (a + c, b + d));
            let claimed: u64 = self.partitions.iter().map(TermSum::claimed_count).sum();
            eprintln!(
                "{{\"propaq_engine_debug\":{{\"folded_partition_gates\":{folded},\"unfolded_partition_gates\":{unfolded},\"claimed_rows\":{claimed},\"reclaim_action_s\":{:.6}}}}}",
                self.reclaim_action_seconds
            );
        }
        let (scan_seconds, absorb_seconds) = self.phase_seconds();
        let (scan_busy_seconds, absorb_busy_seconds, claims_busy_seconds) =
            self.phase_busy_seconds();
        let (emitted, exchange_hits) = self.exchange_counts();
        let (visited, declined) = self.scan_counts();
        PhaseStats {
            partitions: self.partitions.len(),
            scan_seconds,
            absorb_seconds,
            claims_seconds: self.claims_seconds(),
            scan_busy_seconds,
            absorb_busy_seconds,
            claims_busy_seconds,
            terms: self.len(),
            inline_positions,
            overflow_rows: self.overflow_rows(),
            visited,
            emitted,
            declined,
            exchange_hits,
        }
    }

    /// Wall seconds in the claim.
    pub fn claims_seconds(&self) -> f64 {
        self.claims_seconds
    }

    /// Summed per-worker seconds inside the scan, absorb, and claims phases.
    pub fn phase_busy_seconds(&self) -> (f64, f64, f64) {
        let load = |a: &std::sync::atomic::AtomicU64| {
            a.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9
        };
        (
            load(&self.scan_busy_nanos),
            load(&self.absorb_busy_nanos),
            load(&self.claims_busy_nanos),
        )
    }

    /// Turns Clifford deferral on or off.
    pub fn set_defer_cliffords(&mut self, on: bool) {
        self.defer_cliffords = on;
    }

    /// Expectation value against a computational basis state.
    pub fn expectation<A: Basis<W>>(&self, diag_state: &[u64]) -> f64 {
        if self.runtime_basis.is_some() {
            return self.expectation_complex::<A>(diag_state).re;
        }
        if !self.frame.is_identity() {
            let frame = &self.frame;
            let n_units = self.n_units;
            return self
                .partitions
                .par_iter()
                .map(|p| {
                    p.iter()
                        .map(|(key, c)| {
                            let (image, sign) = frame.conjugate::<A>(&key);
                            c.to_f64() * sign * A::trace(&image, n_units, diag_state)
                        })
                        .sum::<f64>()
                })
                .sum();
        }
        self.partitions
            .par_iter()
            .map(|p| p.expectation::<A>(diag_state))
            .sum()
    }

    /// Sum complex overlaps with a computational state across all partitions.
    ///
    /// Compiled-query failures set the shared runtime failure flag.
    pub fn expectation_complex<A: Basis<W>>(&self, state: &[u64]) -> num_complex::Complex64 {
        if let Some(basis) = self.runtime_basis.as_ref() {
            let result = self
                .partitions
                .par_iter()
                .map(|partition| {
                    if self.frame.is_identity() {
                        return partition.runtime_expectation_complex(state);
                    }
                    let mut keys = Vec::with_capacity(partition.len() * W);
                    let mut coefficients = Vec::with_capacity(partition.len());
                    for (key, coefficient) in partition.iter() {
                        let (image, sign) = self.conjugate_key::<A>(&key, false);
                        keys.extend_from_slice(image.words());
                        coefficients.push(coefficient.complex_value() * sign);
                    }
                    let overlaps = basis.overlap_batch(&keys, coefficients.len(), state)?;
                    Ok(coefficients
                        .into_iter()
                        .zip(overlaps)
                        .map(|(coefficient, overlap)| coefficient * overlap)
                        .sum())
                })
                .try_reduce(|| Complex64::new(0.0, 0.0), |left, right| Ok(left + right));
            return result.unwrap_or_else(|_: &'static str| {
                for partition in &self.partitions {
                    partition.mark_runtime_query_failed();
                }
                Complex64::new(f64::NAN, f64::NAN)
            });
        }
        if !self.frame.is_identity() {
            return self
                .partitions
                .par_iter()
                .map(|p| {
                    p.iter()
                        .map(|(key, c)| {
                            let (image, sign) = self.frame.conjugate::<A>(&key);
                            c.complex_value() * sign * A::overlap(&image, self.n_units, state)
                        })
                        .sum::<num_complex::Complex64>()
                })
                .sum();
        }
        self.partitions
            .par_iter()
            .map(|p| p.expectation_complex::<A>(state))
            .sum()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine/partitioned_termsum.rs"]
mod tests;
