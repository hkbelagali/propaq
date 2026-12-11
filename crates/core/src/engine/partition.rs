//!
//! Sparse representation of \(\sum_i c_i B_i\) where \(B_i\) is
//! a basis element represented by a `BasisString<W>`, and
//! \(c_i\) is a coefficient represented by a `CoeffRepr`.
//!
//! While Propaq had a similar partitioning idea before [2], this current version was adopted from monoprop [1].
//!
//! [1]: https://github.com/Algorithmiq/monoprop
//!
//! Copyright and license from [1]:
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
//! [2] https://github.com/hkbelagali/propaq/commit/36e8a779d3ad6e85f6cb46eef6e1abd62ae76661
//!

use std::sync::Arc;

use num_complex::Complex64;

use crate::algebra::basis::{Basis, RotationKernel};
use crate::algebra::coeff::CoeffRepr;
use crate::algebra::compiled::{
    CompiledBasis, FixedActionFn, RuntimeArena, RuntimeScalar, RuntimeTermWithRow, ACTION_ROTATION,
};
use crate::algebra::strings::BasisString;
use crate::policy::term_kernel::{
    LayerContext, NoiseKernel, TermView, TruncationKernel, KERNEL_BATCH,
};
use crate::policy::truncation::ResolvedConfig;
use crate::storage::inverted_index::{for_each_set_bit, InvertedIndex};
use crate::storage::operator_index::{OperatorIndex, Pos, TermIndexCeilingReached};

/// Tolerance for treating `\(\sin(\theta)\)` as zero when classifying a rotation.
const PHASE_ONLY_EPS: f64 = 1e-9;

/// Truncation predicates for the emit gate.
#[derive(Clone, Default)]
pub struct EmitCutoff {
    /// Structural weight bound. A child above it is never created.
    pub max_weight: Option<u32>,
    /// Magnitude bound on the emitted branch. A child below it is never created.
    pub min_coeff: Option<f64>,
    /// A loaded truncation plugin.
    pub term: Option<Arc<dyn TruncationKernel>>,
    /// Live-term floor, from `TermBudget::min_terms`. Lossy truncation is
    /// inhibited until the operator has at least this many terms.
    pub min_terms: Option<usize>,
    /// Where in the circuit the gate loop currently is.
    pub layer: LayerContext,
    /// Apply the basis `keep` program. `lossless()` clears it, so the
    /// `min_terms` floor suppresses it like any other lossy cutoff.
    pub use_keep: bool,
    /// Optional fixed-capacity batch action kernel.
    pub batch_kernel: Option<Arc<BatchKernel>>,
    /// Per-run dynamic basis programs.
    pub runtime_basis: Option<Arc<CompiledBasis>>,
    /// Shared failure status for compiled queries.
    pub runtime_query_failed: Arc<std::sync::atomic::AtomicBool>,
}

/// Validated metadata for an external batched action.
///
/// The runtime configuration separately retains the JIT owner for at least
/// as long as this metadata can be used.
pub struct BatchKernel {
    address: usize,
    words: usize,
    n_units: usize,
    max_branches: usize,
    batch_size: usize,
}

/// A rotation gate applied through a compiled binary XOR rotation kernel.
///
/// Held-back sine branches are resolved with the same kernel when a partner
/// claims them, because a runtime basis has no static rotation kernel.
#[derive(Clone)]
struct BinaryGate<const W: usize> {
    kernel: Arc<BatchKernel>,
    generator: BasisString<W>,
    angle: f64,
    /// Sine factor the precheck used to scale held-back branches, or zero.
    sin: f64,
}

#[derive(Default)]
struct BatchScratch {
    keys: Vec<u64>,
    out_keys: Vec<u64>,
    factors: Vec<f64>,
    counts: Vec<u32>,
}

impl BatchKernel {
    pub(crate) fn from_compiled(
        action: FixedActionFn,
        words: usize,
        n_units: usize,
        max_branches: usize,
        batch_size: usize,
    ) -> Self {
        Self {
            address: action as *const () as usize,
            words,
            n_units,
            max_branches,
            batch_size,
        }
    }

    /// Creates metadata for an external batch kernel.
    ///
    /// # Safety
    ///
    /// `address` must identify a live function with the ABI used by
    /// [`Self::call`]. Its implementation must obey the stated input/output
    /// layouts and the supplied metadata. The caller must retain the JIT
    /// executable allocation for as long as this value may be used.
    pub unsafe fn new(
        address: usize,
        words: usize,
        n_units: usize,
        max_branches: usize,
        batch_size: usize,
    ) -> Self {
        Self {
            address,
            words,
            n_units,
            max_branches,
            batch_size,
        }
    }

    pub fn words(&self) -> usize {
        self.words
    }

    pub fn n_units(&self) -> usize {
        self.n_units
    }

    /// Calls the validated C ABI.
    ///
    /// # Safety
    ///
    /// `address` must identify a live function with the declared ABI. The
    /// input pointers must reference `rows * words` readable words and one
    /// readable generator of `words` words. The output pointers must reference
    /// `rows * max_branches * words` writable key words,
    /// `rows * max_branches * 2` writable factors, and `rows` writable counts.
    /// The JIT allocation must remain live for the duration of the call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn call(
        &self,
        keys: *const u64,
        rows: usize,
        generator: *const u64,
        angle: f64,
        out_keys: *mut u64,
        out_factors: *mut f64,
        out_counts: *mut u32,
    ) -> i32 {
        type Kernel = unsafe extern "C" fn(
            *const u64,
            usize,
            *const u64,
            f64,
            *mut u64,
            *mut f64,
            *mut u32,
        ) -> i32;
        // SAFETY: construction requires the caller to establish the pointer's
        // ABI and lifetime; this call receives correctly sized scratch buffers.
        unsafe {
            let function: Kernel = std::mem::transmute(self.address);
            function(
                keys,
                rows,
                generator,
                angle,
                out_keys,
                out_factors,
                out_counts,
            )
        }
    }
}

impl EmitCutoff {
    pub fn lossless(&self) -> Self {
        EmitCutoff {
            min_terms: self.min_terms,
            layer: self.layer,
            batch_kernel: self.batch_kernel.clone(),
            runtime_basis: self.runtime_basis.clone(),
            runtime_query_failed: self.runtime_query_failed.clone(),
            ..Default::default()
        }
    }

    /// Apply cutoff to a term sum with `n_live` terms.
    pub fn at_size(&self, n_live: usize) -> std::borrow::Cow<'_, Self> {
        match self.min_terms {
            Some(floor) if n_live < floor => std::borrow::Cow::Owned(self.lossless()),
            _ => std::borrow::Cow::Borrowed(self),
        }
    }
}

impl std::fmt::Debug for EmitCutoff {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmitCutoff")
            .field("max_weight", &self.max_weight)
            .field("min_coeff", &self.min_coeff)
            .field("term", &self.term.is_some())
            .field("min_terms", &self.min_terms)
            .finish()
    }
}

/// The cutoff a resolved truncation pipeline asks the emit gate for.
impl From<&ResolvedConfig> for EmitCutoff {
    fn from(cfg: &ResolvedConfig) -> Self {
        EmitCutoff {
            max_weight: cfg.weight,
            min_coeff: cfg.coefficient,
            term: cfg.native.clone(),
            min_terms: cfg.min_terms,
            layer: LayerContext::default(),
            use_keep: true,
            batch_kernel: None,
            runtime_basis: None,
            runtime_query_failed: Arc::default(),
        }
    }
}

impl EmitCutoff {
    /// No truncation at all.
    pub fn none() -> Self {
        Self::default()
    }

    /// True if the truncation plugin reads term keys
    pub fn depends_on_key(&self) -> bool {
        self.term.as_ref().is_some_and(|k| k.depends().key())
    }

    /// True if a child with this key may be created at all.
    #[inline]
    pub(crate) fn admits_key<A: Basis<W>, const W: usize>(
        &self,
        key: &BasisString<W>,
        n_units: usize,
    ) -> bool {
        let runtime = self.runtime_basis.as_ref();
        let has_keep = runtime.map_or(A::HAS_KEEP, |basis| {
            basis.has_flag(crate::algebra::compiled::FLAG_HAS_KEEP)
        });
        if has_keep && self.use_keep {
            let kept = if let Some(basis) = runtime {
                basis
                    .integer_query_batch(key.words(), 1, false)
                    .map(|value| value[0])
                    .unwrap_or_else(|_| {
                        self.runtime_query_failed
                            .store(true, std::sync::atomic::Ordering::Relaxed);
                        0
                    })
            } else {
                A::keep(key, n_units)
            };
            if kept == 0 {
                return false;
            }
        }
        match self.max_weight {
            Some(w) => {
                let weight = if let Some(basis) = runtime {
                    basis
                        .weight_batch(key.words(), 1)
                        .map(|value| value[0])
                        .unwrap_or_else(|_| {
                            self.runtime_query_failed
                                .store(true, std::sync::atomic::Ordering::Relaxed);
                            u32::MAX
                        })
                } else {
                    A::weight(key, n_units)
                };
                weight <= w
            }
            None => true,
        }
    }

    #[inline]
    pub(crate) fn admits_child<A: Basis<W>, C: CoeffRepr, const W: usize>(
        &self,
        key: &BasisString<W>,
        coeff: &C,
        n_units: usize,
    ) -> bool {
        if !self.admits_coeff(coeff) {
            return false;
        }
        if let Some(kernel) = &self.term {
            return kernel.keep(
                TermView {
                    basis_kind: self
                        .runtime_basis
                        .as_ref()
                        .map_or(A::KIND, |basis| basis.kind()),
                    words: key.words(),
                    n_units,
                    weight: self.runtime_basis.as_ref().map_or_else(
                        || A::weight(key, n_units),
                        |basis| {
                            basis.weight_batch(key.words(), 1).map_or_else(
                                |_| {
                                    self.runtime_query_failed
                                        .store(true, std::sync::atomic::Ordering::Relaxed);
                                    u32::MAX
                                },
                                |value| value[0],
                            )
                        },
                    ),
                    layer: self.layer,
                },
                coeff.magnitude(),
            );
        }
        self.admits_coeff(coeff)
    }

    /// True if a term belongs in the term sum.
    pub fn admits_initial<A: Basis<W>, C: CoeffRepr, const W: usize>(
        &self,
        key: &BasisString<W>,
        coeff: &C,
        n_units: usize,
    ) -> bool {
        self.admits_key::<A, W>(key, n_units) && self.admits_child::<A, C, W>(key, coeff, n_units)
    }

    /// True if a branch of this magnitude is worth carrying.
    #[inline]
    pub(crate) fn admits_coeff<C: CoeffRepr>(&self, coeff: &C) -> bool {
        match self.min_coeff {
            Some(c) => coeff.magnitude() >= c,
            None => true,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct EmitPrecheck {
    sin: f64,
    cos: f64,
    min_coeff: f64,
}

impl EmitPrecheck {
    pub(crate) fn for_gate(factors: Option<(f64, f64)>, cutoff: &EmitCutoff) -> Option<Self> {
        if cutoff.term.is_some() {
            return None;
        }
        let min_coeff = cutoff.min_coeff?;
        let (sin, cos) = factors?;
        Some(EmitPrecheck {
            sin,
            cos,
            min_coeff,
        })
    }

    /// True when this source cannot produce a branch that survives the cutoff.
    #[inline]
    fn declines<C: CoeffRepr>(&self, coeff: &C) -> bool {
        coeff.sin_branch_magnitude(self.sin) < self.min_coeff
    }
}

#[derive(Debug)]
pub enum PropagationError {
    Capacity(TermIndexCeilingReached),
    NonRealFactor,
    BatchKernelFailure,
}

impl From<TermIndexCeilingReached> for PropagationError {
    fn from(error: TermIndexCeilingReached) -> Self {
        Self::Capacity(error)
    }
}

impl std::fmt::Display for PropagationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Capacity(error) => error.fmt(f),
            Self::NonRealFactor => write!(
                f,
                "complex propagation coefficients require complex128 storage"
            ),
            Self::BatchKernelFailure => {
                write!(f, "batched action kernel failed or returned invalid output")
            }
        }
    }
}

impl std::error::Error for PropagationError {}

/// A routed child term, with its key, hash, and coefficient.
#[derive(Clone)]
pub struct Routed<C, const W: usize> {
    pub key: BasisString<W>,
    pub hash: u64,
    pub coeff: C,
}

/// Represent a sum of terms.
pub struct TermSum<C: CoeffRepr, P: Pos, const W: usize> {
    store: OperatorIndex<P, W>,
    coeffs: Vec<C>,
    /// Transposed view of the term sum.
    inverted: InvertedIndex,
    scan_bitmap: Vec<u64>,
    /// High bit plane of the character for M = 4 folds.
    scan_hi: Vec<u64>,
    scan_rows: Vec<usize>,
    pending_slot: Vec<u32>,
    pending_rows: Vec<u32>,
    pending_vals: Vec<C>,
    claimed_rows: Vec<u32>,
    /// True when the pending rows need a phase factor applied, relevant for the sin branch.
    pending_needs_phase: bool,
    emitted: u64,
    hits: u64,
    visited: u64,
    declined: u64,
    /// Sum of |coeff| over every held-back branch never claimed by a partner,
    /// cumulative across the whole run.
    discarded_coeff_l1: f64,
    /// Largest |coeff| among branches discarded by the most recent
    /// `drain_claims` call (i.e. this gate). Reset at the top of each call,
    /// not cumulative.
    discarded_coeff_max: f64,
    n_units: usize,
    action_failed: bool,
    batch_failed: bool,
    batch_scratch: BatchScratch,
    runtime_basis: Option<Arc<CompiledBasis>>,
    runtime_arena: RuntimeArena,
    runtime_output: Vec<RuntimeTermWithRow>,
    /// Shared failure status for compiled queries.
    pub runtime_query_failed: Arc<std::sync::atomic::AtomicBool>,
    /// Set while the current gate uses a compiled binary XOR rotation.
    binary_gate: Option<BinaryGate<W>>,
    /// Rows whose sine branch the binary rotation path sends to the kernel.
    binary_rows: Vec<usize>,
    /// Gates whose rows were selected through a linear fold.
    folded_gates: u64,
    /// Gates that scanned every row.
    unfolded_gates: u64,
}

impl<C: CoeffRepr, P: Pos, const W: usize> TermSum<C, P, W> {
    /// Creates an empty operator over `n_units` qubits or modes.
    pub fn new(n_units: usize) -> Self {
        TermSum {
            store: OperatorIndex::with_default_width(),
            coeffs: Vec::new(),
            inverted: InvertedIndex::new(BasisString::<W>::num_bits()),
            scan_bitmap: Vec::new(),
            scan_hi: Vec::new(),
            scan_rows: Vec::new(),
            pending_slot: Vec::new(),
            pending_rows: Vec::new(),
            pending_vals: Vec::new(),
            claimed_rows: Vec::new(),
            pending_needs_phase: false,
            emitted: 0,
            hits: 0,
            visited: 0,
            declined: 0,
            discarded_coeff_l1: 0.0,
            discarded_coeff_max: 0.0,
            n_units,
            action_failed: false,
            batch_failed: false,
            batch_scratch: BatchScratch::default(),
            runtime_basis: None,
            runtime_arena: RuntimeArena::empty(W, 0),
            runtime_output: Vec::new(),
            runtime_query_failed: Arc::default(),
            binary_gate: None,
            binary_rows: Vec::new(),
            folded_gates: 0,
            unfolded_gates: 0,
        }
    }

    /// Creates an empty operator holding `width` positions inline per row.
    pub fn with_inline_positions(n_units: usize, width: usize) -> Self {
        TermSum {
            store: OperatorIndex::new(width),
            coeffs: Vec::new(),
            inverted: InvertedIndex::new(BasisString::<W>::num_bits()),
            scan_bitmap: Vec::new(),
            scan_hi: Vec::new(),
            scan_rows: Vec::new(),
            pending_slot: Vec::new(),
            pending_rows: Vec::new(),
            pending_vals: Vec::new(),
            claimed_rows: Vec::new(),
            pending_needs_phase: false,
            emitted: 0,
            hits: 0,
            visited: 0,
            declined: 0,
            discarded_coeff_l1: 0.0,
            discarded_coeff_max: 0.0,
            n_units,
            action_failed: false,
            batch_failed: false,
            batch_scratch: BatchScratch::default(),
            runtime_basis: None,
            runtime_arena: RuntimeArena::empty(W, 0),
            runtime_output: Vec::new(),
            runtime_query_failed: Arc::default(),
            binary_gate: None,
            binary_rows: Vec::new(),
            folded_gates: 0,
            unfolded_gates: 0,
        }
    }

    pub(crate) fn set_runtime_basis(
        &mut self,
        basis: Option<Arc<CompiledBasis>>,
        query_failed: Arc<std::sync::atomic::AtomicBool>,
    ) {
        self.runtime_basis = basis;
        self.runtime_query_failed = query_failed;
    }

    /// Number of live terms.
    #[inline]
    /// Rebuilds the store at a wider inline row, keeping every term.
    pub fn repack(&mut self, inline_width: usize) -> Result<(), TermIndexCeilingReached> {
        let mut store = OperatorIndex::<P, W>::new(inline_width);
        store.reserve(self.store.len());
        for i in 0..self.store.len() {
            let key = self.store.row(i);
            let row = store.push(&key)?;
            store.insert_absent_with_hash(row, OperatorIndex::<P, W>::hash_of(&key))?;
        }
        self.store = store;
        self.inverted.reset();
        self.pending_slot.clear();
        self.pending_rows.clear();
        self.pending_vals.clear();
        self.claimed_rows.clear();
        Ok(())
    }

    /// Positions held inline per row.
    pub fn inline_width(&self) -> usize {
        self.store.inline_width()
    }

    /// Rows whose positions spilled past the inline width.
    pub fn overflow_len(&self) -> usize {
        self.store.overflow_len()
    }

    fn runtime_weights<A: Basis<W>>(&self, keys: &[u64], rows: usize) -> Vec<u32> {
        if let Some(basis) = &self.runtime_basis {
            match basis.weight_batch(keys, rows) {
                Ok(weights) => weights,
                Err(_) => {
                    self.runtime_query_failed
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    vec![u32::MAX; rows]
                }
            }
        } else {
            (0..rows)
                .map(|row| {
                    let start = row * W;
                    let key = BasisString::from_words(
                        keys[start..start + W].try_into().expect("fixed key width"),
                    );
                    A::weight(&key, self.n_units)
                })
                .collect()
        }
    }

    /// Scales every coefficient by `factor(weight)`.
    pub fn scale_by_weight<A: Basis<W>>(&mut self, factor: impl Fn(u32) -> f64) {
        let n = self.store.len();
        let mut keys = Vec::with_capacity(n * W);
        for i in 0..n {
            keys.extend_from_slice(self.store.row(i).words());
        }
        let weights = self.runtime_weights::<A>(&keys, n);
        for (i, w) in weights.into_iter().enumerate() {
            self.coeffs[i].scale_real(factor(w));
        }
    }

    pub fn try_scale_by_weight<A: Basis<W>, E>(
        &mut self,
        mut factor: impl FnMut(u32) -> Result<f64, E>,
    ) -> Result<(), E> {
        let n = self.store.len();
        let mut keys = Vec::with_capacity(n * W);
        for i in 0..n {
            keys.extend_from_slice(self.store.row(i).words());
        }
        let weights = self.runtime_weights::<A>(&keys, n);
        for (i, w) in weights.into_iter().enumerate() {
            self.coeffs[i].scale_real(factor(w)?);
        }
        Ok(())
    }

    /// Scales every coefficient by a kernel's factor for that term's key.
    pub fn scale_by_key<A: Basis<W>>(&mut self, kernel: &dyn NoiseKernel, layer: LayerContext) {
        let n = self.store.len();
        if n == 0 {
            return;
        }
        let chunk = KERNEL_BATCH.min(n);
        let mut words = vec![0u64; chunk * W];
        let mut weights = vec![0u32; chunk];
        let mut factors = vec![0f64; chunk];
        let mut start = 0usize;
        while start < n {
            let len = chunk.min(n - start);
            for j in 0..len {
                let key = self.store.row(start + j);
                words[j * W..(j + 1) * W].copy_from_slice(key.words());
            }
            weights[..len].copy_from_slice(&self.runtime_weights::<A>(&words[..len * W], len));
            let basis_kind = self
                .runtime_basis
                .as_ref()
                .map_or(A::KIND, |basis| basis.kind());
            kernel.factor_batch(
                basis_kind,
                &words[..len * W],
                W,
                &weights[..len],
                self.n_units,
                layer,
                &mut factors[..len],
            );
            for (j, &factor) in factors[..len].iter().enumerate() {
                self.coeffs[start + j].scale_real(factor);
            }
            start += len;
        }
    }

    /// [`TermSum::scale_by_key`] for a factor that can fail.
    pub fn try_scale_by_key<A: Basis<W>, E>(
        &mut self,
        mut factor: impl FnMut(&BasisString<W>, u32) -> Result<f64, E>,
    ) -> Result<(), E> {
        let n = self.store.len();
        let mut words = Vec::with_capacity(n * W);
        for i in 0..n {
            words.extend_from_slice(self.store.row(i).words());
        }
        let weights = self.runtime_weights::<A>(&words, n);
        for (i, w) in weights.into_iter().enumerate() {
            let key = self.store.row(i);
            self.coeffs[i].scale_real(factor(&key, w)?);
        }
        Ok(())
    }

    /// Batched reclaim of terms by a kernel.
    pub fn reclaim_by_kernel<A: Basis<W>>(
        &mut self,
        kernel: &dyn TruncationKernel,
        layer: LayerContext,
    ) -> Result<usize, TermIndexCeilingReached> {
        let n = self.store.len();
        if n == 0 {
            return Ok(0);
        }
        let chunk = KERNEL_BATCH.min(n);
        let mut words = vec![0u64; chunk * W];
        let mut weights = vec![0u32; chunk];
        let mut magnitudes = vec![0f64; chunk];
        let mut decided = vec![0u8; chunk];
        let mut flags = Vec::with_capacity(n);
        let n_units = self.n_units;
        let mut start = 0usize;
        while start < n {
            let len = chunk.min(n - start);
            for j in 0..len {
                let key = self.store.row(start + j);
                words[j * W..(j + 1) * W].copy_from_slice(key.words());
                magnitudes[j] = self.coeffs[start + j].magnitude();
            }
            weights[..len].copy_from_slice(&self.runtime_weights::<A>(&words[..len * W], len));
            let basis_kind = self
                .runtime_basis
                .as_ref()
                .map_or(A::KIND, |basis| basis.kind());
            let batched = kernel.keep_batch(
                basis_kind,
                &words[..len * W],
                W,
                &weights[..len],
                n_units,
                &magnitudes[..len],
                layer,
                &mut decided[..len],
            );
            if batched {
                flags.extend(decided[..len].iter().map(|&k| k != 0));
            } else {
                for j in 0..len {
                    flags.push(kernel.keep(
                        TermView {
                            basis_kind,
                            words: &words[j * W..(j + 1) * W],
                            n_units,
                            weight: weights[j],
                            layer,
                        },
                        magnitudes[j],
                    ));
                }
            }
            start += len;
        }

        let mut i = 0usize;
        self.reclaim(|_, _| {
            let keep = flags[i];
            i += 1;
            keep
        })
    }

    /// Visits every live term as `(key, &mut coefficient)`, in row order.
    pub fn for_each_term_mut(&mut self, mut f: impl FnMut(BasisString<W>, &mut C)) {
        for i in 0..self.store.len() {
            let key = self.store.row(i);
            f(key, &mut self.coeffs[i]);
        }
    }

    /// Hands this partition's whole coefficient column to `f`.
    pub fn with_coeffs_mut(&mut self, f: impl FnOnce(&mut [C])) {
        let n = self.store.len();
        f(&mut self.coeffs[..n]);
    }

    /// Sums `measure` over every live coefficient.
    pub fn sum_coeffs(&self, measure: impl Fn(&C) -> u128) -> u128 {
        (0..self.store.len())
            .map(|i| measure(&self.coeffs[i]))
            .sum()
    }

    /// Rebuilds the term sum from the admitted terms.
    /// Returns the number of terms that were dropped.
    pub fn reclaim(
        &mut self,
        mut keep: impl FnMut(&BasisString<W>, &C) -> bool,
    ) -> Result<usize, TermIndexCeilingReached> {
        let before = self.store.len();
        let mut removed: Vec<u32> = Vec::new();
        for i in 0..before {
            if !keep(&self.store.row(i), &self.coeffs[i]) {
                removed.push(i as u32);
            }
        }
        if removed.is_empty() {
            return Ok(0);
        }
        if removed.len() <= before / 4 {
            // Few rows go: remove them in place. The hash table and the
            // transposed index stay valid, so nothing is rebuilt.
            for &row in removed.iter().rev() {
                let row = row as usize;
                let last = self.store.len() - 1;
                let removed_key = self.store.row(row);
                let moved_key = self.store.row(last);
                self.inverted
                    .swap_remove(row, last, &removed_key, &moved_key);
                self.store.swap_remove(row);
                self.coeffs.swap_remove(row);
            }
        } else {
            let mut store = OperatorIndex::<P, W>::new(self.store.inline_width());
            let mut coeffs = Vec::with_capacity(self.coeffs.len());
            store.reserve(before - removed.len());
            let mut next = removed.iter().copied().peekable();
            for i in 0..before {
                if next.peek() == Some(&(i as u32)) {
                    next.next();
                    continue;
                }
                let key = self.store.row(i);
                let row = store.push(&key)?;
                store.insert_absent_with_hash(row, OperatorIndex::<P, W>::hash_of(&key))?;
                coeffs.push(std::mem::take(&mut self.coeffs[i]));
            }
            self.store = store;
            self.coeffs = coeffs;
            self.inverted.reset();
        }
        self.pending_slot.clear();
        self.pending_rows.clear();
        self.pending_vals.clear();
        self.claimed_rows.clear();
        Ok(removed.len())
    }

    pub(crate) fn reclaim_with_cutoff<A: Basis<W>>(
        &mut self,
        cutoff: &EmitCutoff,
    ) -> Result<usize, TermIndexCeilingReached> {
        self.reclaim_with_cutoff_impl::<A>(cutoff, false)
    }

    fn reclaim_with_cutoff_impl<A: Basis<W>>(
        &mut self,
        cutoff: &EmitCutoff,
        record_stats: bool,
    ) -> Result<usize, TermIndexCeilingReached> {
        let Some(basis) = cutoff.runtime_basis.as_ref() else {
            let mut declined = 0;
            let mut l1 = 0.0;
            let mut maximum = 0.0f64;
            let n_units = self.n_units;
            let removed = self.reclaim(|key, coeff| {
                let keep = cutoff.admits_initial::<A, C, W>(key, coeff, n_units);
                if record_stats && !keep && coeff.magnitude() > 0.0 {
                    declined += 1;
                    l1 += coeff.magnitude();
                    maximum = maximum.max(coeff.magnitude());
                }
                keep
            })?;
            if record_stats {
                self.declined += declined;
                self.discarded_coeff_l1 += l1;
                self.discarded_coeff_max = maximum;
            }
            return Ok(removed);
        };
        let n = self.store.len();
        if n == 0 {
            return Ok(0);
        }
        let active_keep =
            cutoff.use_keep && basis.has_flag(crate::algebra::compiled::FLAG_HAS_KEEP);
        if cutoff.max_weight.is_none() && cutoff.term.is_none() && !active_keep {
            if self.coeffs[..n]
                .iter()
                .all(|coeff| coeff.is_nonzero() && cutoff.admits_coeff(coeff))
            {
                return Ok(0);
            }
            let mut declined = 0;
            let mut l1 = 0.0;
            let mut maximum = 0.0f64;
            let removed = self.reclaim(|_, coeff| {
                let keep = coeff.is_nonzero() && cutoff.admits_coeff(coeff);
                if record_stats && !keep && coeff.magnitude() > 0.0 {
                    declined += 1;
                    l1 += coeff.magnitude();
                    maximum = maximum.max(coeff.magnitude());
                }
                keep
            })?;
            if record_stats {
                self.declined += declined;
                self.discarded_coeff_l1 += l1;
                self.discarded_coeff_max = maximum;
            }
            return Ok(removed);
        }
        let mut keys = Vec::with_capacity(n * W);
        for row in 0..n {
            keys.extend_from_slice(self.store.row(row).words());
        }
        let need_weight = cutoff.max_weight.is_some() || cutoff.term.is_some();
        let weights = if need_weight {
            match basis.weight_batch(&keys, n) {
                Ok(weights) => weights,
                Err(_) => {
                    cutoff
                        .runtime_query_failed
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    vec![u32::MAX; n]
                }
            }
        } else {
            vec![0; n]
        };
        let keeps = if cutoff.use_keep && basis.has_flag(crate::algebra::compiled::FLAG_HAS_KEEP) {
            match basis.integer_query_batch(&keys, n, false) {
                Ok(keeps) => keeps,
                Err(_) => {
                    cutoff
                        .runtime_query_failed
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    vec![0; n]
                }
            }
        } else {
            vec![1; n]
        };
        let mut native_decisions = vec![1u8; n];
        if let Some(kernel) = &cutoff.term {
            let magnitudes: Vec<_> = self.coeffs[..n].iter().map(C::magnitude).collect();
            let batched = kernel.keep_batch(
                basis.kind(),
                &keys,
                W,
                &weights,
                self.n_units,
                &magnitudes,
                cutoff.layer,
                &mut native_decisions,
            );
            if !batched {
                for row in 0..n {
                    native_decisions[row] = u8::from(kernel.keep(
                        TermView {
                            basis_kind: basis.kind(),
                            words: &keys[row * W..(row + 1) * W],
                            n_units: self.n_units,
                            weight: weights[row],
                            layer: cutoff.layer,
                        },
                        magnitudes[row],
                    ));
                }
            }
        }
        let mut row = 0usize;
        let mut declined = 0;
        let mut l1 = 0.0;
        let mut maximum = 0.0f64;
        let removed = self.reclaim(|_, coeff| {
            let index = row;
            row += 1;
            let keep = coeff.is_nonzero()
                && keeps[index] != 0
                && cutoff
                    .max_weight
                    .is_none_or(|maximum| weights[index] <= maximum)
                && native_decisions[index] != 0
                && cutoff.admits_coeff(coeff);
            if record_stats && !keep && coeff.magnitude() > 0.0 {
                declined += 1;
                l1 += coeff.magnitude();
                maximum = maximum.max(coeff.magnitude());
            }
            keep
        })?;
        if record_stats {
            self.declined += declined;
            self.discarded_coeff_l1 += l1;
            self.discarded_coeff_max = maximum;
        }
        Ok(removed)
    }

    pub fn len(&self) -> usize {
        self.store.len()
    }

    /// True if the operator has no terms.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }

    /// Number of qubits or modes this operator is sized for.
    #[inline]
    pub fn n_units(&self) -> usize {
        self.n_units
    }

    /// Row `i`'s key.
    #[inline]
    pub fn key(&self, i: usize) -> BasisString<W> {
        self.store.row(i)
    }

    /// Row `i`'s coefficient.
    #[inline]
    pub fn coeff(&self, i: usize) -> &C {
        &self.coeffs[i]
    }

    /// The underlying store
    #[inline]
    pub fn store(&self) -> &OperatorIndex<P, W> {
        &self.store
    }

    /// Adds `coeff` to `key`'s term, creating the term if it is absent.
    pub fn add(&mut self, key: &BasisString<W>, coeff: C) -> Result<(), TermIndexCeilingReached> {
        if let Some(row) = self.store.find(key) {
            self.coeffs[row].add_assign(coeff);
            return Ok(());
        }
        let row = self.store.push(key)?;
        self.store.insert_absent(key, row)?;
        debug_assert_eq!(self.coeffs.len(), row);
        self.coeffs.push(coeff);
        Ok(())
    }

    pub fn key_bytes(&self) -> usize {
        self.store.memory_bytes() + self.store.index_memory_bytes()
    }

    /// Scales every anticommuting term by `factor`
    pub fn scale_anticommuting<A: Basis<W>>(&mut self, ctx: &A::GenContext, factor: f64) {
        for i in 0..self.store.len() {
            if A::Rotation::anticommutes(ctx, &self.store.row(i)) {
                self.coeffs[i].scale_real(factor);
            }
        }
    }

    /// Rotates every source into its cosine branch and routes the sine branches
    /// into `outbox`, bucketed by the owner partition
    pub fn scan_into<A: Basis<W>>(
        &mut self,
        ctx: &A::GenContext,
        param: &C::GateParam,
        cutoff: &EmitCutoff,
        n_partitions: usize,
        outbox: &mut [Vec<Routed<C, W>>],
    ) {
        if A::HAS_ACTION {
            let runtime_angle = if C::SYMBOLIC_ACTION {
                Some(RuntimeScalar::Symbolic(C::symbolic_angle(param)))
            } else {
                C::real_angle(param).map(|angle| RuntimeScalar::Numeric(Complex64::new(angle, 0.0)))
            };
            self.scan_action_into::<A>(
                ctx,
                Some(param),
                cutoff,
                runtime_angle,
                Complex64::new(1.0, 0.0),
                ACTION_ROTATION,
                n_partitions,
                outbox,
            );
            return;
        }
        self.reset_pending();
        self.action_failed = false;
        self.batch_failed = false;
        let factors = C::rotation_factors(param);
        let precheck = EmitPrecheck::for_gate(factors, cutoff);
        self.pending_needs_phase = precheck.is_some();

        self.inverted.sync_to(&self.store);
        let mut bitmap = std::mem::take(&mut self.scan_bitmap);
        let mut hi = std::mem::take(&mut self.scan_hi);
        let evaluated = match A::Rotation::linear_fold(ctx) {
            Some(fold) => self.inverted.eval_fold(&fold, &mut bitmap, &mut hi),
            None => false,
        };

        let mut rows = std::mem::take(&mut self.scan_rows);
        rows.clear();
        if !evaluated {
            // No linear fold: ask the basis row by row.
            for r in 0..self.store.len() {
                if A::Rotation::anticommutes(ctx, &self.store.row(r)) {
                    rows.push(r);
                }
            }
        } else if hi.is_empty() {
            for_each_set_bit(&bitmap, |r| rows.push(r));
        } else {
            for (w, (&l, &h)) in bitmap.iter().zip(hi.iter()).enumerate() {
                let mut bits = l | h;
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    rows.push(w * 64 + b);
                }
            }
        }

        for &i in rows.iter() {
            self.emit_from_row::<A>(
                i,
                ctx,
                param,
                cutoff,
                n_partitions,
                outbox,
                precheck,
                factors,
            );
        }

        self.scan_bitmap = bitmap;
        self.scan_hi = hi;
        self.scan_rows = rows;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scan_action_into<A: Basis<W>>(
        &mut self,
        ctx: &A::GenContext,
        param: Option<&C::GateParam>,
        cutoff: &EmitCutoff,
        runtime_angle: Option<RuntimeScalar>,
        phase: Complex64,
        action_kind: u32,
        n_partitions: usize,
        outbox: &mut [Vec<Routed<C, W>>],
    ) {
        self.reset_pending();
        self.binary_gate = None;
        self.pending_needs_phase = false;
        self.action_failed = false;
        self.batch_failed = false;
        self.discarded_coeff_max = 0.0;
        let mut bitmap = std::mem::take(&mut self.scan_bitmap);
        let mut hi = std::mem::take(&mut self.scan_hi);
        let angle = if C::SYMBOLIC_ACTION && A::HAS_SYMBOLIC_ACTION {
            Some(C::symbolic_angle(
                param.expect("a symbolic action needs a gate parameter"),
            ))
        } else {
            None
        };
        let runtime_fold = if angle.is_none()
            && action_kind == ACTION_ROTATION
            && cutoff.runtime_basis.as_ref().is_some_and(|basis| {
                self.store.len()
                    >= basis
                        .bits_per_unit()
                        .saturating_mul(self.n_units)
                        .saturating_mul(2)
            }) {
            match cutoff
                .runtime_basis
                .as_ref()
                .expect("runtime fold has a descriptor")
                .action_fold(A::generator(ctx))
            {
                Ok(fold) => fold,
                Err(_) => {
                    self.batch_failed = true;
                    self.scan_bitmap = bitmap;
                    self.scan_hi = hi;
                    return;
                }
            }
        } else {
            None
        };
        let fold = runtime_fold.as_ref().or_else(|| A::action_fold(ctx));
        let folded = angle.is_none()
            && action_kind == ACTION_ROTATION
            && fold.is_some_and(|fold| {
                self.inverted.sync_to(&self.store);
                self.inverted.eval_fold(fold, &mut bitmap, &mut hi)
            });
        if let Some(kernel) = cutoff.batch_kernel.as_ref() {
            let generator = A::generator(ctx);
            let theta = runtime_angle
                .as_ref()
                .and_then(RuntimeScalar::numeric_value)
                .map(|angle| angle.re)
                .or_else(|| param.and_then(C::real_angle))
                .expect("batch action requires a numeric angle");
            let mut rows = std::mem::take(&mut self.scan_rows);
            rows.clear();
            if folded {
                self.folded_gates += 1;
                for_each_set_bit(&bitmap, |i| rows.push(i));
            } else {
                self.unfolded_gates += 1;
                rows.extend(0..self.store.len());
            }
            let binary_rotation = action_kind == ACTION_ROTATION
                && angle.is_none()
                && self.runtime_basis.as_ref().is_some_and(|basis| {
                    basis.has_flag(crate::algebra::compiled::FLAG_BINARY_ROTATION)
                });
            if binary_rotation {
                let factors = param.and_then(C::rotation_factors).map(|_| theta.sin_cos());
                self.apply_binary_rotation_rows::<A>(
                    kernel,
                    &rows,
                    folded,
                    generator,
                    theta,
                    factors,
                    cutoff,
                    n_partitions,
                    outbox,
                );
            } else {
                self.apply_batch_rows(kernel, &rows, generator, theta, n_partitions, outbox);
            }
            self.scan_rows = rows;
            self.scan_bitmap = bitmap;
            self.scan_hi = hi;
            return;
        }
        if let Some(runtime) = cutoff.runtime_basis.as_ref() {
            let mut rows = std::mem::take(&mut self.scan_rows);
            rows.clear();
            if folded {
                self.folded_gates += 1;
                for_each_set_bit(&bitmap, |i| rows.push(i));
            } else {
                self.unfolded_gates += 1;
                rows.extend(0..self.store.len());
            }
            let binary_theta = runtime_angle.as_ref().and_then(|value| match value {
                RuntimeScalar::Numeric(z) if z.im == 0.0 => Some(z.re),
                _ => None,
            });
            let binary_rotation = action_kind == ACTION_ROTATION
                && angle.is_none()
                && !C::SYMBOLIC_ACTION
                && phase == Complex64::new(1.0, 0.0)
                && runtime.fixed_action.is_some()
                && runtime.has_flag(crate::algebra::compiled::FLAG_BINARY_ROTATION)
                && binary_theta.is_some();
            if binary_rotation {
                // The compiled fixed action of a binary XOR rotation. Apply it
                // with the native emission rule, not the generic batch rule.
                let kernel = Arc::new(BatchKernel::from_compiled(
                    runtime.fixed_action.expect("checked fixed action"),
                    runtime.word_count(),
                    runtime.n_units(),
                    runtime.max_fixed_branches,
                    256,
                ));
                let theta = binary_theta.expect("checked numeric angle");
                // The precheck must use the angle the kernel applies.
                let factors = param.and_then(C::rotation_factors).map(|_| theta.sin_cos());
                self.apply_binary_rotation_rows::<A>(
                    &kernel,
                    &rows,
                    folded,
                    A::generator(ctx),
                    binary_theta.expect("checked numeric angle"),
                    factors,
                    cutoff,
                    n_partitions,
                    outbox,
                );
                self.scan_rows = rows;
                self.scan_bitmap = bitmap;
                self.scan_hi = hi;
                return;
            }
            if let Some(angle) = runtime_angle {
                self.apply_runtime_rows(
                    runtime,
                    &rows,
                    A::generator(ctx),
                    angle,
                    phase,
                    action_kind,
                    n_partitions,
                    outbox,
                );
            } else {
                self.batch_failed = true;
            }
            self.scan_rows = rows;
            self.scan_bitmap = bitmap;
            self.scan_hi = hi;
            return;
        }
        if folded {
            debug_assert!(hi.is_empty());
            for_each_set_bit(&bitmap, {
                #[inline(always)]
                |i| self.apply_action_row::<A>(i, ctx, angle.as_ref(), n_partitions, outbox, true)
            });
        } else {
            for i in 0..self.store.len() {
                self.apply_action_row::<A>(i, ctx, angle.as_ref(), n_partitions, outbox, false);
            }
        }
        self.scan_bitmap = bitmap;
        self.scan_hi = hi;
    }

    pub(crate) fn batch_failed(&self) -> bool {
        self.batch_failed
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_runtime_rows(
        &mut self,
        basis: &CompiledBasis,
        rows: &[usize],
        generator: &BasisString<W>,
        angle: RuntimeScalar,
        phase: Complex64,
        action_kind: u32,
        n_partitions: usize,
        outbox: &mut [Vec<Routed<C, W>>],
    ) {
        if rows.is_empty() {
            return;
        }
        let numeric_angle = angle.numeric_value().map(|value| value.re);
        let phase_only_rotation = action_kind == ACTION_ROTATION
            && phase == Complex64::new(1.0, 0.0)
            && basis.has_flag(crate::algebra::compiled::FLAG_BINARY_ROTATION)
            && matches!(&angle, RuntimeScalar::Numeric(value) if value.im == 0.0 && value.re.sin().abs() < PHASE_ONLY_EPS);
        let fixed_eligible = action_kind == ACTION_ROTATION
            && !C::SYMBOLIC_ACTION
            && phase == Complex64::new(1.0, 0.0)
            && basis.fixed_action.is_some();
        if fixed_eligible {
            let Some(theta) = numeric_angle else {
                self.batch_failed = true;
                return;
            };
            let kernel = BatchKernel::from_compiled(
                basis.fixed_action.expect("checked fixed action"),
                basis.word_count(),
                basis.n_units(),
                basis.max_fixed_branches,
                256,
            );
            self.apply_batch_rows(&kernel, rows, generator, theta, n_partitions, outbox);
            return;
        }
        let mut keys = std::mem::take(&mut self.batch_scratch.keys);
        keys.clear();
        for &i in rows {
            keys.extend_from_slice(self.store.row(i).words());
        }
        if basis
            .invoke_action_into(
                &mut self.runtime_arena,
                &keys,
                rows.len(),
                generator.words(),
                angle,
                phase,
                action_kind,
                C::SYMBOLIC_ACTION,
            )
            .is_err()
        {
            self.batch_failed = true;
            self.batch_scratch.keys = keys;
            return;
        }
        self.runtime_arena
            .drain_emitted_into(&mut self.runtime_output);
        let branches = &self.runtime_output;
        let canonical_keys = if basis.canonical.is_some() && !branches.is_empty() {
            let mut keys = Vec::with_capacity(branches.len().saturating_mul(W));
            for branch in branches {
                if branch.term.key.len() != W {
                    self.batch_failed = true;
                    self.batch_scratch.keys = keys;
                    return;
                }
                keys.extend_from_slice(&branch.term.key);
            }
            match basis.canonical_batch(&keys, branches.len()) {
                Ok(keys) => Some(keys),
                Err(_) => {
                    self.batch_failed = true;
                    self.batch_scratch.keys = keys;
                    return;
                }
            }
        } else {
            None
        };
        let mut previous_row = 0usize;
        let mut first = true;
        for branch in branches {
            if branch.row >= rows.len()
                || branch.term.key.len() != W
                || (!first && branch.row < previous_row)
            {
                self.batch_failed = true;
                self.batch_scratch.keys = keys;
                return;
            }
            first = false;
            previous_row = branch.row;
            match &branch.term.factor {
                RuntimeScalar::Numeric(value)
                    if value.re.is_nan()
                        || value.im.is_nan()
                        || (!C::SUPPORTS_COMPLEX && value.im != 0.0) =>
                {
                    if !C::SUPPORTS_COMPLEX && value.im != 0.0 {
                        self.action_failed = true;
                    } else {
                        self.batch_failed = true;
                    }
                    self.batch_scratch.keys = keys;
                    return;
                }
                RuntimeScalar::Symbolic(_) if !C::SYMBOLIC_ACTION => {
                    self.batch_failed = true;
                    self.batch_scratch.keys = keys;
                    return;
                }
                _ => {}
            }
        }

        let mut branch_index = 0usize;
        for (local_row, &i) in rows.iter().enumerate() {
            let key_start = local_row * W;
            let key = BasisString::from_words(
                keys[key_start..key_start + W]
                    .try_into()
                    .expect("fixed runtime key width"),
            );
            let source = std::mem::take(&mut self.coeffs[i]);
            let mut retained = C::zero();
            while branch_index < branches.len() && branches[branch_index].row == local_row {
                let term = &branches[branch_index].term;
                let child_words = canonical_keys.as_ref().map_or(term.key.as_slice(), |keys| {
                    &keys[branch_index * W..(branch_index + 1) * W]
                });
                let child = BasisString::from_words(
                    child_words.try_into().expect("fixed runtime key width"),
                );
                if phase_only_rotation && child != key {
                    branch_index += 1;
                    continue;
                }
                let coeff = match &term.factor {
                    RuntimeScalar::Numeric(factor) => source.scaled_complex(*factor),
                    RuntimeScalar::Symbolic(factor) => source.scaled_symbolic(factor.clone()),
                };
                if term.factor.numeric_value() == Some(Complex64::new(0.0, 0.0)) {
                    branch_index += 1;
                    continue;
                }
                if child == key {
                    retained.add_assign(coeff);
                } else {
                    let hash = OperatorIndex::<P, W>::hash_of(&child);
                    self.emitted += 1;
                    outbox[partition_from_hash(hash, n_partitions)].push(Routed {
                        key: child,
                        hash,
                        coeff,
                    });
                }
                branch_index += 1;
            }
            self.coeffs[i] = retained;
            self.visited += 1;
        }
        self.batch_scratch.keys = keys;
    }

    fn apply_batch_rows(
        &mut self,
        kernel: &BatchKernel,
        rows: &[usize],
        generator: &BasisString<W>,
        angle: f64,
        n_partitions: usize,
        outbox: &mut [Vec<Routed<C, W>>],
    ) {
        if kernel.words != W
            || kernel.n_units != self.n_units
            || kernel.batch_size == 0
            || kernel.max_branches == 0
            || !angle.is_finite()
        {
            self.batch_failed = true;
            return;
        }
        let chunk_size = kernel.batch_size.clamp(1, 1024);
        let branches = kernel.max_branches;
        let phase_only_rotation = self.runtime_basis.as_ref().is_some_and(|basis| {
            basis.has_flag(crate::algebra::compiled::FLAG_BINARY_ROTATION)
                && angle.sin().abs() < PHASE_ONLY_EPS
        });
        let mut scratch = std::mem::take(&mut self.batch_scratch);
        for chunk in rows.chunks(chunk_size) {
            let n = chunk.len();
            scratch.keys.clear();
            for &i in chunk {
                scratch.keys.extend_from_slice(self.store.row(i).words());
            }
            scratch.out_keys.resize(n * branches * W, 0);
            scratch.factors.resize(n * branches * 2, 0.0);
            scratch.counts.resize(n, 0);
            scratch.counts.fill(0);
            let status = unsafe {
                kernel.call(
                    scratch.keys.as_ptr(),
                    n,
                    generator.words().as_ptr(),
                    angle,
                    scratch.out_keys.as_mut_ptr(),
                    scratch.factors.as_mut_ptr(),
                    scratch.counts.as_mut_ptr(),
                )
            };
            if status != 0
                || scratch
                    .counts
                    .iter()
                    .any(|&count| count as usize > branches)
                || scratch.counts.iter().enumerate().any(|(row, &count)| {
                    (0..count as usize).any(|branch| {
                        let factor = (row * branches + branch) * 2;
                        scratch.factors[factor].is_nan() || scratch.factors[factor + 1].is_nan()
                    })
                })
            {
                self.batch_failed = true;
                self.batch_scratch = scratch;
                return;
            }
            for (row, &i) in chunk.iter().enumerate() {
                let start_key = row * W;
                let key = BasisString::from_words(
                    scratch.keys[start_key..start_key + W]
                        .try_into()
                        .expect("fixed key width"),
                );
                let source = std::mem::take(&mut self.coeffs[i]);
                let mut retained = C::zero();
                for branch in 0..scratch.counts[row] as usize {
                    let slot = row * branches + branch;
                    let re = scratch.factors[slot * 2];
                    let im = scratch.factors[slot * 2 + 1];
                    if re == 0.0 && im == 0.0 {
                        continue;
                    }
                    if !C::SUPPORTS_COMPLEX && im != 0.0 {
                        self.action_failed = true;
                        continue;
                    }
                    let start = slot * W;
                    let child = BasisString::from_words(
                        scratch.out_keys[start..start + W]
                            .try_into()
                            .expect("fixed key width"),
                    );
                    if phase_only_rotation && child != key {
                        continue;
                    }
                    let coeff = source.scaled_complex(Complex64::new(re, im));
                    if child == key {
                        retained.add_assign(coeff);
                    } else {
                        let hash = OperatorIndex::<P, W>::hash_of(&child);
                        self.emitted += 1;
                        outbox[partition_from_hash(hash, n_partitions)].push(Routed {
                            key: child,
                            hash,
                            coeff,
                        });
                    }
                }
                self.coeffs[i] = retained;
                self.visited += 1;
            }
        }
        self.batch_scratch = scratch;
    }

    /// Applies a compiled binary XOR rotation with the native emission rule.
    ///
    /// Rows selected by a proven fold anticommute with the generator. For these
    /// rows the sine branch is checked against the coefficient cutoff before
    /// the kernel runs. A declined row keeps its cosine branch in place and
    /// holds its sine branch back for a partner to claim, as in
    /// [`Self::emit_from_row`]. Unselected rows are sent to the kernel, which
    /// leaves commuting rows unchanged.
    #[allow(clippy::too_many_arguments)]
    fn apply_binary_rotation_rows<A: Basis<W>>(
        &mut self,
        kernel: &Arc<BatchKernel>,
        rows: &[usize],
        folded: bool,
        generator: &BasisString<W>,
        angle: f64,
        factors: Option<(f64, f64)>,
        cutoff: &EmitCutoff,
        n_partitions: usize,
        outbox: &mut [Vec<Routed<C, W>>],
    ) {
        if kernel.words != W
            || kernel.n_units != self.n_units
            || kernel.batch_size == 0
            || kernel.max_branches == 0
            || !angle.is_finite()
        {
            self.batch_failed = true;
            return;
        }
        let precheck = if folded {
            EmitPrecheck::for_gate(factors, cutoff)
        } else {
            None
        };
        let sin = precheck.map_or(0.0, |pre| pre.sin);
        self.pending_needs_phase = precheck.is_some();
        self.binary_gate = Some(BinaryGate {
            kernel: kernel.clone(),
            generator: *generator,
            angle,
            sin,
        });
        let phase_only = angle.sin().abs() < PHASE_ONLY_EPS;

        let mut work = std::mem::take(&mut self.binary_rows);
        work.clear();
        for &i in rows {
            self.visited += 1;
            if let Some(pre) = precheck {
                if pre.declines(&self.coeffs[i]) {
                    self.declined += 1;
                    let mut held = self.coeffs[i].clone();
                    held.scale_real(pre.sin);
                    self.hold_back(i, held);
                    self.coeffs[i].scale_real(pre.cos);
                    continue;
                }
            }
            work.push(i);
        }

        let chunk_size = kernel.batch_size.clamp(1, 1024);
        let branches = kernel.max_branches;
        let mut scratch = std::mem::take(&mut self.batch_scratch);
        for chunk in work.chunks(chunk_size) {
            if !self.call_kernel_chunk(kernel, &mut scratch, chunk, generator, angle) {
                self.batch_failed = true;
                break;
            }
            for (row, &i) in chunk.iter().enumerate() {
                let key = self.store.row(i);
                let source = std::mem::take(&mut self.coeffs[i]);
                let mut retained = C::zero();
                for branch in 0..scratch.counts[row] as usize {
                    let slot = row * branches + branch;
                    let factor =
                        Complex64::new(scratch.factors[slot * 2], scratch.factors[slot * 2 + 1]);
                    if factor.re == 0.0 && factor.im == 0.0 {
                        continue;
                    }
                    if !C::SUPPORTS_COMPLEX && factor.im != 0.0 {
                        self.action_failed = true;
                        continue;
                    }
                    let start = slot * W;
                    let child = BasisString::from_words(
                        scratch.out_keys[start..start + W]
                            .try_into()
                            .expect("fixed key width"),
                    );
                    if child == key {
                        retained.add_assign(source.scaled_complex(factor));
                        continue;
                    }
                    if phase_only {
                        continue;
                    }
                    let sin_branch = source.scaled_complex(factor);
                    if !cutoff.admits_key::<A, W>(&child, self.n_units) {
                        continue;
                    }
                    if !cutoff.admits_child::<A, C, W>(&child, &sin_branch, self.n_units) {
                        self.declined += 1;
                        if self.pending_needs_phase {
                            let mut held = source.clone();
                            held.scale_real(sin);
                            self.hold_back(i, held);
                        } else {
                            self.hold_back(i, sin_branch);
                        }
                        continue;
                    }
                    let hash = OperatorIndex::<P, W>::hash_of(&child);
                    self.emitted += 1;
                    outbox[partition_from_hash(hash, n_partitions)].push(Routed {
                        key: child,
                        hash,
                        coeff: sin_branch,
                    });
                }
                self.coeffs[i] = retained;
            }
        }
        self.batch_scratch = scratch;
        self.binary_rows = work;
    }

    /// Runs the batch kernel on `rows` and checks its output.
    fn call_kernel_chunk(
        &self,
        kernel: &BatchKernel,
        scratch: &mut BatchScratch,
        rows: &[usize],
        generator: &BasisString<W>,
        angle: f64,
    ) -> bool {
        let n = rows.len();
        let branches = kernel.max_branches;
        scratch.keys.clear();
        for &i in rows {
            scratch.keys.extend_from_slice(self.store.row(i).words());
        }
        scratch.out_keys.resize(n * branches * W, 0);
        scratch.factors.resize(n * branches * 2, 0.0);
        scratch.counts.resize(n, 0);
        scratch.counts.fill(0);
        let status = unsafe {
            kernel.call(
                scratch.keys.as_ptr(),
                n,
                generator.words().as_ptr(),
                angle,
                scratch.out_keys.as_mut_ptr(),
                scratch.factors.as_mut_ptr(),
                scratch.counts.as_mut_ptr(),
            )
        };
        status == 0
            && scratch.counts[..n]
                .iter()
                .all(|&count| count as usize <= branches)
            && scratch.counts[..n].iter().enumerate().all(|(row, &count)| {
                (0..count as usize).all(|branch| {
                    let factor = (row * branches + branch) * 2;
                    !scratch.factors[factor].is_nan() && !scratch.factors[factor + 1].is_nan()
                })
            })
    }

    /// Routes the claimed held-back branches of a compiled binary rotation.
    fn drain_binary_claims(
        &mut self,
        gate: &BinaryGate<W>,
        n_partitions: usize,
        outbox: &mut [Vec<Routed<C, W>>],
    ) {
        let claims = std::mem::take(&mut self.claimed_rows);
        self.discarded_coeff_max = 0.0;
        if claims.len() != self.pending_rows.len() {
            let claimed: std::collections::HashSet<u32> = claims.iter().copied().collect();
            for (&row, val) in self.pending_rows.iter().zip(self.pending_vals.iter()) {
                if !claimed.contains(&row) {
                    let mag = val.magnitude();
                    self.discarded_coeff_l1 += mag;
                    if mag > self.discarded_coeff_max {
                        self.discarded_coeff_max = mag;
                    }
                }
            }
        }
        if !claims.is_empty() {
            let rows: Vec<usize> = claims.iter().map(|&row| row as usize).collect();
            let branches = gate.kernel.max_branches;
            let chunk_size = gate.kernel.batch_size.clamp(1, 1024);
            let mut scratch = std::mem::take(&mut self.batch_scratch);
            'chunks: for chunk in rows.chunks(chunk_size) {
                if !self.call_kernel_chunk(
                    &gate.kernel,
                    &mut scratch,
                    chunk,
                    &gate.generator,
                    gate.angle,
                ) {
                    self.batch_failed = true;
                    break;
                }
                for (row, &i) in chunk.iter().enumerate() {
                    let key = self.store.row(i);
                    let slot = self
                        .pending_slot_of(i)
                        .expect("a claimed row holds a branch");
                    let mut routed = false;
                    for branch in 0..scratch.counts[row] as usize {
                        let out = row * branches + branch;
                        let start = out * W;
                        let child = BasisString::from_words(
                            scratch.out_keys[start..start + W]
                                .try_into()
                                .expect("fixed key width"),
                        );
                        if child == key {
                            continue;
                        }
                        let factor =
                            Complex64::new(scratch.factors[out * 2], scratch.factors[out * 2 + 1]);
                        let mut coeff = self.pending_vals[slot].clone();
                        if self.pending_needs_phase {
                            if gate.sin == 0.0 || factor.im != 0.0 {
                                self.batch_failed = true;
                                break 'chunks;
                            }
                            coeff.scale_real(factor.re / gate.sin);
                        }
                        let hash = OperatorIndex::<P, W>::hash_of(&child);
                        self.emitted += 1;
                        outbox[partition_from_hash(hash, n_partitions)].push(Routed {
                            key: child,
                            hash,
                            coeff,
                        });
                        routed = true;
                        break;
                    }
                    if !routed {
                        self.batch_failed = true;
                        break 'chunks;
                    }
                }
            }
            self.batch_scratch = scratch;
        }
        self.claimed_rows = claims;
        self.claimed_rows.clear();
    }

    /// Gates scanned through a linear fold and gates that scanned every row.
    pub fn fold_gate_counts(&self) -> (u64, u64) {
        (self.folded_gates, self.unfolded_gates)
    }

    #[inline(always)]
    fn apply_action_row<A: Basis<W>>(
        &mut self,
        i: usize,
        ctx: &A::GenContext,
        angle: Option<&crate::algebra::scalar::Scalar>,
        n_partitions: usize,
        outbox: &mut [Vec<Routed<C, W>>],
        selected: bool,
    ) {
        let source = std::mem::take(&mut self.coeffs[i]);
        let key = self.store.row(i);
        let mut retained = C::zero();
        self.visited += 1;
        if let Some(angle) = angle {
            A::symbolic_action(ctx, angle, &key, |child, factor| {
                if factor.is_zero() {
                    return;
                }
                let coeff = source.scaled_symbolic(factor);
                if child == key {
                    retained.add_assign(coeff);
                    return;
                }
                let hash = OperatorIndex::<P, W>::hash_of(&child);
                self.emitted += 1;
                outbox[partition_from_hash(hash, n_partitions)].push(Routed {
                    key: child,
                    hash,
                    coeff,
                });
            });
            self.coeffs[i] = retained;
            return;
        }
        let emit = {
            #[inline(always)]
            |child, factor: Complex64| {
                if factor == Complex64::new(0.0, 0.0) {
                    return;
                }
                if !C::SUPPORTS_COMPLEX && factor.im != 0.0 {
                    self.action_failed = true;
                    return;
                }
                let coeff = source.scaled_complex(factor);
                if child == key {
                    retained.add_assign(coeff);
                    return;
                }
                let hash = OperatorIndex::<P, W>::hash_of(&child);
                self.emitted += 1;
                outbox[partition_from_hash(hash, n_partitions)].push(Routed {
                    key: child,
                    hash,
                    coeff,
                });
            }
        };
        if selected {
            A::selected_action(ctx, &key, emit);
        } else {
            A::action(ctx, &key, emit);
        }
        self.coeffs[i] = retained;
    }

    /// Drain the claimed branches into `outbox`.
    pub fn drain_claims<A: Basis<W>>(
        &mut self,
        ctx: &A::GenContext,
        n_partitions: usize,
        outbox: &mut [Vec<Routed<C, W>>],
    ) {
        if let Some(gate) = self.binary_gate.clone() {
            self.drain_binary_claims(&gate, n_partitions, outbox);
            return;
        }
        let claims = std::mem::take(&mut self.claimed_rows);
        // Every branch held back this gate that no partner claimed is about to
        // be dropped for good (the next gate's `reset_pending` clears it with
        // no further trace), so this is the one place a per-gate discard total
        // can be computed without double-counting a branch that gets rescued.
        self.discarded_coeff_max = 0.0;
        if claims.len() != self.pending_rows.len() {
            let claimed: std::collections::HashSet<u32> = claims.iter().copied().collect();
            for (&row, val) in self.pending_rows.iter().zip(self.pending_vals.iter()) {
                if !claimed.contains(&row) {
                    let mag = val.magnitude();
                    self.discarded_coeff_l1 += mag;
                    if mag > self.discarded_coeff_max {
                        self.discarded_coeff_max = mag;
                    }
                }
            }
        }
        for &row in claims.iter() {
            let slot = self
                .pending_slot_of(row as usize)
                .expect("a claimed row holds a branch");
            let (child, phase) = A::Rotation::action_product(ctx, &self.store.row(row as usize));
            let hash = OperatorIndex::<P, W>::hash_of(&child);
            let mut coeff = self.pending_vals[slot].clone();
            if self.pending_needs_phase {
                coeff.scale_real(-phase.im);
            }
            self.emitted += 1;
            outbox[partition_from_hash(hash, n_partitions)].push(Routed {
                key: child,
                hash,
                coeff,
            });
        }
        self.claimed_rows = claims;
        self.claimed_rows.clear();
    }

    /// True if a partner has paid for a held-back branch this gate.
    #[inline]
    pub fn has_claims(&self) -> bool {
        !self.claimed_rows.is_empty()
    }

    /// The entry a row's held-back branch sits in
    #[inline]
    fn pending_slot_of(&self, row: usize) -> Option<usize> {
        match self.pending_slot.get(row) {
            Some(&slot) if slot != u32::MAX => Some(slot as usize),
            _ => None,
        }
    }

    /// Clears the previous gate's held-back branches and
    /// resize the pending slot.
    fn reset_pending(&mut self) {
        for &row in &self.pending_rows {
            self.pending_slot[row as usize] = u32::MAX;
        }
        self.pending_rows.clear();
        self.pending_vals.clear();
        self.claimed_rows.clear();
        if self.pending_slot.len() < self.store.len() {
            self.pending_slot.resize(self.store.len(), u32::MAX);
        }
    }

    /// Holds row `row`'s branch back for its partner to claim.
    #[inline]
    fn hold_back(&mut self, row: usize, coeff: C) {
        let Some(slot) = self.pending_slot.get_mut(row) else {
            return;
        };
        *slot = self.pending_rows.len() as u32;
        self.pending_rows.push(row as u32);
        self.pending_vals.push(coeff);
    }

    /// Notes that a partner has paid for row `row`'s held-back branch.
    #[inline]
    fn claim(&mut self, row: usize) {
        if self.pending_slot_of(row).is_some() {
            self.claimed_rows.push(row as u32);
        }
    }

    /// Rotates row `i` into its cosine branch and either routes the sine branch
    /// or holds it back for the partner to claim.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_from_row<A: Basis<W>>(
        &mut self,
        i: usize,
        ctx: &A::GenContext,
        param: &C::GateParam,
        cutoff: &EmitCutoff,
        n_partitions: usize,
        outbox: &mut [Vec<Routed<C, W>>],
        precheck: Option<EmitPrecheck>,
        factors: Option<(f64, f64)>,
    ) {
        self.visited += 1;
        if let Some(pre) = precheck {
            if pre.declines(&self.coeffs[i]) {
                self.declined += 1;
                let mut held = self.coeffs[i].clone();
                held.scale_real(pre.sin);
                self.hold_back(i, held);
                self.coeffs[i].scale_real(pre.cos);
                return;
            }
        }
        let mono = self.store.row(i);
        debug_assert!(
            A::Rotation::anticommutes(ctx, &mono),
            "a selected row must anticommute"
        );
        let (child, phase) = A::Rotation::action_product(ctx, &mono);
        debug_assert!(
            phase.re.abs() < 1e-9,
            "an anticommuting product must be purely imaginary"
        );
        let sin_branch = self.coeffs[i].apply_rotation_with(param, factors, phase);

        if !cutoff.admits_key::<A, W>(&child, self.n_units) {
            return;
        }
        if !cutoff.admits_child::<A, C, W>(&child, &sin_branch, self.n_units) {
            self.hold_back(i, sin_branch);
            self.declined += 1;
            return;
        }

        let hash = OperatorIndex::<P, W>::hash_of(&child);
        self.emitted += 1;
        outbox[partition_from_hash(hash, n_partitions)].push(Routed {
            key: child,
            hash,
            coeff: sin_branch,
        });
    }

    /// Issues a prefetch for the table slot `hash` will probe.
    #[inline]
    pub fn prefetch(&self, hash: u64) {
        self.store.prefetch_for_hash(hash);
    }

    pub fn absorb_routed(&mut self, msg: &Routed<C, W>) -> Result<bool, TermIndexCeilingReached> {
        if let Some(row) = self.store.find_with_hash(&msg.key, msg.hash) {
            self.hits += 1;
            self.coeffs[row].add_assign(msg.coeff.clone());
            self.claim(row);
            return Ok(false);
        }
        let row = self.store.push(&msg.key)?;
        self.store.insert_absent_with_hash(row, msg.hash)?;
        debug_assert_eq!(self.coeffs.len(), row);
        self.coeffs.push(msg.coeff.clone());
        Ok(true)
    }

    pub fn exchange_counts(&self) -> (u64, u64) {
        (self.emitted, self.hits)
    }

    pub fn scan_counts(&self) -> (u64, u64) {
        (self.visited, self.declined)
    }

    pub(crate) fn action_failed(&self) -> bool {
        self.action_failed
    }

    /// `(cumulative discarded |coeff| sum
    pub fn discard_stats(&self) -> (f64, f64) {
        (self.discarded_coeff_l1, self.discarded_coeff_max)
    }

    pub fn apply_rotation<A: Basis<W>>(
        &mut self,
        gen: &BasisString<W>,
        param: &C::GateParam,
        cutoff: &EmitCutoff,
    ) -> Result<usize, PropagationError> {
        if self.store.is_empty() {
            return Ok(0);
        }
        let ctx = if A::HAS_ACTION {
            A::prepare_action(
                gen,
                self.n_units,
                if C::SYMBOLIC_ACTION && A::HAS_SYMBOLIC_ACTION {
                    0.0
                } else {
                    C::real_angle(param).expect("a compiled action needs a numerical angle")
                },
                self.store.len(),
            )
        } else {
            A::Rotation::make_sized_gen_context(gen, 1.0, self.n_units)
        };

        if let Some(cos_t) = C::phase_only_scale(param, PHASE_ONLY_EPS).filter(|_| !A::HAS_ACTION) {
            self.scale_anticommuting::<A>(&ctx, cos_t);
            return Ok(0);
        }

        let mut outbox = [Vec::new()];
        self.scan_into::<A>(&ctx, param, cutoff, 1, &mut outbox);
        if self.action_failed {
            return Err(PropagationError::NonRealFactor);
        }
        if self.batch_failed {
            return Err(PropagationError::BatchKernelFailure);
        }
        let mut added = 0usize;
        for msg in std::mem::take(&mut outbox[0]) {
            if self.absorb_routed(&msg)? {
                added += 1;
            }
        }
        if self.has_claims() {
            self.drain_claims::<A>(&ctx, 1, &mut outbox);
            for msg in std::mem::take(&mut outbox[0]) {
                let created = self.absorb_routed(&msg)?;
                debug_assert!(!created, "a claimed branch lands on a row of this gate");
            }
        }
        Ok(added)
    }

    /// Expectation value against a computational basis state.
    pub fn expectation<A: Basis<W>>(&self, diag_state: &[u64]) -> f64 {
        if self.runtime_basis.is_some() {
            return match self.runtime_expectation_complex(diag_state) {
                Ok(value) => value.re,
                Err(_) => {
                    self.runtime_query_failed
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    f64::NAN
                }
            };
        }
        (0..self.store.len())
            .map(|i| {
                self.coeffs[i].to_f64() * A::trace(&self.store.row(i), self.n_units, diag_state)
            })
            .sum()
    }

    pub fn expectation_complex<A: Basis<W>>(&self, state: &[u64]) -> Complex64 {
        if self.runtime_basis.is_some() {
            return match self.runtime_expectation_complex(state) {
                Ok(value) => value,
                Err(_) => {
                    self.runtime_query_failed
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    Complex64::new(f64::NAN, f64::NAN)
                }
            };
        }
        (0..self.store.len())
            .map(|i| {
                self.coeffs[i].complex_value() * A::overlap(&self.store.row(i), self.n_units, state)
            })
            .sum()
    }

    pub(crate) fn runtime_expectation_complex(
        &self,
        state: &[u64],
    ) -> Result<Complex64, &'static str> {
        let Some(basis) = &self.runtime_basis else {
            return Err("runtime basis descriptor is missing");
        };
        let len = self.store.len();
        let mut keys = Vec::with_capacity(len * W);
        for i in 0..len {
            keys.extend_from_slice(self.store.row(i).words());
        }
        let overlaps = basis.overlap_batch(&keys, len, state)?;
        Ok(overlaps
            .iter()
            .enumerate()
            .map(|(i, overlap)| self.coeffs[i].complex_value() * overlap)
            .sum())
    }

    pub fn runtime_overlaps(&self, state: &[u64]) -> Result<Vec<Complex64>, &'static str> {
        let Some(basis) = &self.runtime_basis else {
            return Err("runtime basis descriptor is missing");
        };
        let len = self.store.len();
        let mut keys = Vec::with_capacity(len * W);
        for i in 0..len {
            keys.extend_from_slice(self.store.row(i).words());
        }
        basis.overlap_batch(&keys, len, state)
    }

    pub fn mark_runtime_query_failed(&self) {
        self.runtime_query_failed
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn has_runtime_basis(&self) -> bool {
        self.runtime_basis.is_some()
    }

    pub fn reclaim_action<A: Basis<W>>(
        &mut self,
        cutoff: &EmitCutoff,
    ) -> Result<usize, TermIndexCeilingReached> {
        if self.binary_gate.is_some() {
            // A binary rotation applies the cutoff when it emits, like the
            // native rotation path. Only a gate whose cosine is exactly zero
            // leaves zero coefficients behind.
            let zero_cos = self
                .binary_gate
                .as_ref()
                .is_some_and(|gate| gate.angle.cos() == 0.0);
            if zero_cos && !self.coeffs.iter().all(C::is_nonzero) {
                return self.reclaim(|_, coeff| coeff.is_nonzero());
            }
            return Ok(0);
        }
        let has_keep = cutoff.runtime_basis.as_ref().map_or(A::HAS_KEEP, |basis| {
            basis.has_flag(crate::algebra::compiled::FLAG_HAS_KEEP)
        });
        let lossless = cutoff.max_weight.is_none()
            && cutoff.min_coeff.is_none()
            && cutoff.term.is_none()
            && !(has_keep && cutoff.use_keep);
        if lossless {
            if self.coeffs.iter().all(C::is_nonzero) {
                return Ok(0);
            }
            self.discarded_coeff_max = 0.0;
            return self.reclaim(|_, coeff| coeff.is_nonzero());
        }
        if cutoff.runtime_basis.is_some() {
            return self.reclaim_with_cutoff_impl::<A>(cutoff, true);
        }
        let n = self.n_units;
        let mut declined = 0;
        let mut l1 = 0.0;
        let mut maximum = 0.0f64;
        let removed = self.reclaim(|key, coeff| {
            let magnitude = coeff.magnitude();
            let keep = magnitude > 0.0 && cutoff.admits_initial::<A, C, W>(key, coeff, n);
            if !keep && magnitude > 0.0 {
                declined += 1;
                l1 += magnitude;
                maximum = maximum.max(magnitude);
            }
            keep
        })?;
        self.declined += declined;
        self.discarded_coeff_l1 += l1;
        self.discarded_coeff_max = maximum;
        Ok(removed)
    }

    /// Every live term as a key and coefficient pair.
    pub fn iter(&self) -> impl Iterator<Item = (BasisString<W>, &C)> + '_ {
        (0..self.store.len()).map(move |i| (self.store.row(i), &self.coeffs[i]))
    }
}

/// The partition that owns `key`.
#[inline]
pub fn partition_of<const W: usize>(key: &BasisString<W>, n_partitions: usize) -> usize {
    partition_from_hash(key.hash_value(), n_partitions)
}

/// [`partition_of`] with the key's hash already computed.
#[inline]
pub fn partition_from_hash(hash: u64, n_partitions: usize) -> usize {
    if n_partitions <= 1 {
        return 0;
    }
    ((hash >> 32) % n_partitions as u64) as usize
}

#[cfg(test)]
#[path = "../../tests/unit/engine/termsum.rs"]
mod tests;
