//! Dynamically loaded truncation policies.
//!
//! Lets a user supply a per-term keep or discard predicate as a shared
//! library compiled from C, Rust, or AOT-compiled Julia.
//!
//! ## ABI contract
//!
//! The plugin declares what it reads through `propaq_truncator_depends`. See
//! [`propaq_core::policy::term_kernel::Depends`]. The noise counterpart is in
//! [`crate::native_noise`].
//!
//! ```c
//! uint32_t propaq_truncator_abi_version(void);                 // required, must equal 1
//! uint32_t propaq_truncator_depends(void);                     // optional, absent => 0
//! void*    propaq_truncator_create(const char* config_json);   // optional
//! void     propaq_truncator_destroy(void* ctx);                // required iff create is present
//!
//! int32_t  propaq_truncator_keep(void* ctx, uint32_t basis_kind,
//!                                const uint64_t* words, size_t n_words,
//!                                uint32_t n_units, uint32_t weight,
//!                                double coeff_magnitude,
//!                                uint32_t layer_index, uint32_t n_layers);
//!                                                              // required, nonzero = keep
//!
//! int32_t  propaq_truncator_keep_batch(void* ctx, uint32_t basis_kind,
//!                                      const uint64_t* words, size_t n_words_per_term,
//!                                      uint32_t n_units, const uint32_t* weights,
//!                                      const double* coeff_magnitudes,
//!                                      uint32_t layer_index, uint32_t n_layers,
//!                                      uint8_t* out_keep, size_t n_terms);
//!                                                              // optional, returns 0 on success
//! ```
//!
//! **`words` is `NULL` for a plugin that did not declare `PROPAQ_DEPENDS_KEY`.**
//!
//! The batch form is only reachable from the reclaim sweep that follows noise.
//! An emit-time decision is taken inside the branching loop, one child at a
//! time, so there is nothing to batch there and the scalar entry point carries
//! it.
//!
//! ## Safety contract
//!
//! Loading and calling a native plugin runs arbitrary code without a sandbox.
//! Keep callbacks can run concurrently on rayon worker threads with the same
//! `ctx` pointer. The plugin author must make callback access to `ctx` safe
//! under concurrent use. The plugin must not panic, unwind, or longjmp across
//! the FFI boundary. The shared loading steps and their `unsafe` operations
//! live in the private `plugin` module.

use std::ffi::c_void;
use std::sync::Arc;

use pyo3::prelude::*;

use propaq_core::policy::term_kernel::{
    BatchView, Depends, LayerContext, TermView, TruncationKernel,
};

use crate::plugin::{
    basis_kind_from_u32, callback_units, checked_plugin_units, PluginContext, PluginFamily,
    PluginLibrary,
};

/// The only ABI version.
pub const PROPAQ_TRUNCATOR_ABI_VERSION: u32 = 1;

const FAMILY: PluginFamily = PluginFamily {
    kind: "truncator",
    symbol_prefix: "propaq_truncator_",
    abi_version: PROPAQ_TRUNCATOR_ABI_VERSION,
};

type KeepFn =
    unsafe extern "C" fn(*mut c_void, u32, *const u64, usize, u32, u32, f64, u32, u32) -> i32;
type KeepBatchFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const u64,
    usize,
    u32,
    *const u32,
    *const f64,
    u32,
    u32,
    *mut u8,
    usize,
) -> i32;

/// Owns the plugin context and the entry points resolved from its library.
struct NativeTruncatorInner {
    /// Owns the library, so every function pointer below stays valid while
    /// this value lives.
    context: PluginContext,
    /// What the plugin declared it reads.
    depends: Depends,
    keep_fn: KeepFn,
    keep_batch_fn: Option<KeepBatchFn>,
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use propaq_core::algebra::basis::BasisKind;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn keep_even_weight(
        _ctx: *mut c_void,
        _basis_kind: u32,
        _words: *const u64,
        _n_words: usize,
        _n_units: u32,
        weight: u32,
        _coeff_magnitude: f64,
        _layer_index: u32,
        _n_layers: u32,
    ) -> i32 {
        i32::from(weight.is_multiple_of(2))
    }

    unsafe extern "C" fn test_destroy(_ctx: *mut c_void) {
        DESTROY_CALLS.fetch_add(1, Ordering::SeqCst);
    }

    fn handle(destroy: Option<unsafe extern "C" fn(*mut c_void)>) -> NativeTruncator {
        NativeTruncator {
            inner: Arc::new(NativeTruncatorInner {
                context: PluginContext::for_test(std::ptr::null_mut(), destroy),
                depends: Depends::NONE,
                keep_fn: keep_even_weight,
                keep_batch_fn: None,
            }),
        }
    }

    fn view(weight: u32) -> TermView<'static> {
        TermView {
            basis_kind: BasisKind::Pauli,
            words: &[],
            n_units: 1,
            weight,
            layer: LayerContext::default(),
        }
    }

    #[test]
    fn scalar_entry_point_reports_the_plugin_decision() {
        let truncator = handle(None);
        assert!(truncator.keep(view(2), 1.0));
        assert!(!truncator.keep(view(3), 1.0));
    }

    #[test]
    fn clone_keeps_the_context_alive_and_destroys_it_once() {
        let before = DESTROY_CALLS.load(Ordering::SeqCst);
        let first = handle(Some(test_destroy));
        let second = first.clone();
        drop(first);
        assert_eq!(DESTROY_CALLS.load(Ordering::SeqCst), before);
        drop(second);
        assert_eq!(DESTROY_CALLS.load(Ordering::SeqCst), before + 1);
    }

    #[test]
    fn batch_without_batch_entry_point_asks_for_the_scalar_path() {
        let mut out = [0u8; 2];
        let batch = BatchView::new(
            BasisKind::Pauli,
            &[],
            0,
            &[1, 2],
            1,
            LayerContext::default(),
        );
        let handled = handle(None).keep_batch(&batch, &[1.0, 1.0], &mut out);
        assert!(!handled);
    }

    #[test]
    #[should_panic(expected = "batch output length")]
    fn batch_rejects_an_output_buffer_of_the_wrong_length() {
        let mut out = [0u8; 1];
        let truncator = NativeTruncator {
            inner: Arc::new(NativeTruncatorInner {
                context: PluginContext::for_test(std::ptr::null_mut(), None),
                depends: Depends::NONE,
                keep_fn: keep_even_weight,
                keep_batch_fn: Some(never_called_batch),
            }),
        };
        let batch = BatchView::new(
            BasisKind::Pauli,
            &[],
            0,
            &[1, 2],
            1,
            LayerContext::default(),
        );
        truncator.keep_batch(&batch, &[1.0, 1.0], &mut out);
    }

    unsafe extern "C" fn never_called_batch(
        _ctx: *mut c_void,
        _basis_kind: u32,
        _words: *const u64,
        _n_words: usize,
        _n_units: u32,
        _weights: *const u32,
        _coeff_magnitudes: *const f64,
        _layer_index: u32,
        _n_layers: u32,
        _out_keep: *mut u8,
        _n_terms: usize,
    ) -> i32 {
        unreachable!("the length checks must reject the call first")
    }
}

/// Truncation policy backed by a native plugin library.
///
/// The plugin is a shared library built from C, Rust, or AOT-compiled Julia.
/// Loading it runs its code in this process with no sandbox. Load only
/// trusted libraries. Propagation can call the plugin from several threads at
/// the same time.
///
/// Arguments:
///     path: Path to the plugin shared library (.so, .dylib, or .dll).
///     config: Optional JSON string. The constructor passes it once to
///         `propaq_truncator_create`. The plugin ignores it when it does not
///         export that function.
///
/// Raises:
///     OSError: The library cannot be loaded.
///     ValueError: The library does not follow the plugin ABI, or `config`
///         contains a NUL character.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(subclass, module = "propaq._rust_core")]
#[derive(Clone)]
pub struct NativeTruncator {
    inner: Arc<NativeTruncatorInner>,
}

impl NativeTruncator {
    /// What the plugin declared it reads.
    #[inline]
    pub fn depends(&self) -> Depends {
        self.inner.depends
    }

    /// This policy as the engine's term kernel. Every plugin uses this type.
    /// The declaration decides what data the engine passes to it.
    pub fn as_term_kernel(&self) -> Arc<dyn TruncationKernel> {
        Arc::new(self.clone()) as Arc<dyn TruncationKernel>
    }

    /// The key pointer passed to the plugin is real only when it declared that it reads
    /// keys, `NULL` otherwise.
    #[inline]
    fn key_ptr(&self, words: &[u64]) -> (*const u64, usize) {
        if self.inner.depends.key() {
            (words.as_ptr(), words.len())
        } else {
            (std::ptr::null(), 0)
        }
    }
}

impl TruncationKernel for NativeTruncator {
    #[inline]
    fn depends(&self) -> Depends {
        self.inner.depends
    }

    #[inline]
    fn keep(&self, term: TermView<'_>, coeff_magnitude: f64) -> bool {
        let (words, n_words) = self.key_ptr(term.words);
        // SAFETY: `keep_fn` was resolved as `KeepFn` from the library that
        // `inner.context` owns, so the code stays loaded during the call.
        // `words` is null or points into `term.words`, with `n_words` as its
        // length. Both outlive the call. The ABI allows concurrent calls.
        unsafe {
            (self.inner.keep_fn)(
                self.inner.context.as_ptr(),
                term.basis_kind.as_u32(),
                words,
                n_words,
                callback_units(term.n_units),
                term.weight,
                coeff_magnitude,
                term.layer.index,
                term.layer.total,
            ) != 0
        }
    }

    fn keep_batch(&self, batch: &BatchView<'_>, coeff_magnitudes: &[f64], out: &mut [u8]) -> bool {
        let Some(batch_fn) = self.inner.keep_batch_fn else {
            return false;
        };
        let n = batch.len();
        // `BatchView::new` checked the key buffer length. These checks guard
        // the raw pointers below, so they must hold in release builds. They
        // run once per batch.
        assert_eq!(coeff_magnitudes.len(), n, "batch magnitude length");
        assert_eq!(out.len(), n, "batch output length");
        let (wptr, wstride) = if self.inner.depends.key() {
            (batch.words().as_ptr(), batch.stride())
        } else {
            (std::ptr::null(), 0)
        };
        // SAFETY: `batch_fn` was resolved as `KeepBatchFn` from the library
        // that `inner.context` owns. `BatchView` shows that `words` holds `n`
        // keys of `stride` words and that `weights` holds `n` items. The
        // asserts above show that `coeff_magnitudes` and `out` hold `n`
        // items. When the key pointer
        // is null the stride passed is zero. The slices outlive the call and
        // `out` is exclusively borrowed, so the plugin writes only to it.
        let rc = unsafe {
            batch_fn(
                self.inner.context.as_ptr(),
                batch.basis_kind().as_u32(),
                wptr,
                wstride,
                callback_units(batch.n_units()),
                batch.weights().as_ptr(),
                coeff_magnitudes.as_ptr(),
                batch.layer().index,
                batch.layer().total,
                out.as_mut_ptr(),
                n,
            )
        };
        rc == 0
    }
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl NativeTruncator {
    #[new]
    #[pyo3(signature = (path, config=None))]
    fn new(path: String, config: Option<String>) -> PyResult<Self> {
        let plugin = PluginLibrary::open(&path, FAMILY)?;
        plugin.check_abi_version()?;
        let depends = plugin.depends()?;
        // SAFETY: The ABI defines `propaq_truncator_keep` with the signature
        // of `KeepFn`. The pointer is stored next to the context that owns the
        // library, so the library stays loaded while the pointer is in use.
        let keep_fn = unsafe { plugin.required::<KeepFn>("keep") }?;
        // SAFETY: The ABI defines `propaq_truncator_keep_batch` with the
        // signature of `KeepBatchFn`. The same ownership argument applies.
        let keep_batch_fn = unsafe { plugin.optional::<KeepBatchFn>("keep_batch") };
        let context = plugin.into_context(config.as_deref())?;
        Ok(NativeTruncator {
            inner: Arc::new(NativeTruncatorInner {
                context,
                depends,
                keep_fn,
                keep_batch_fn,
            }),
        })
    }

    /// The ABI version the loaded plugin declared.
    #[getter(abi_version)]
    fn get_abi_version(&self) -> u32 {
        PROPAQ_TRUNCATOR_ABI_VERSION
    }

    /// The dependency bitmask of the plugin.
    ///
    /// Bit value 1 means the plugin reads the term key. Bit value 2 means it
    /// reads the layer index. The value 0 means the decision depends on the
    /// weight and the coefficient magnitude alone.
    #[getter(depends)]
    fn get_depends(&self) -> u32 {
        self.inner.depends.bits()
    }

    /// Call `propaq_truncator_keep` of the plugin for one term.
    ///
    /// Use this method to test a plugin from Python without a circuit.
    /// Propagation calls the same entry point from the worker pool.
    ///
    /// Arguments:
    ///     basis_kind: 0 for Pauli, 1 for Majorana, and 2 for a custom basis.
    ///     words: The raw key words in the basis's declared layout.
    ///         The call passes NULL instead when the plugin does not read keys.
    ///     n_units: Number of basis units. Each Majorana unit has two Majorana operators.
    ///     weight: Weight of the term.
    ///     coeff_magnitude: Magnitude of the coefficient of the term.
    ///     layer_index: Zero-based circuit layer.
    ///     n_layers: Number of layers in the circuit.
    ///
    /// Returns:
    ///     True when the plugin keeps the term.
    ///
    /// Raises:
    ///     ValueError: `basis_kind` is unknown or `n_units` exceeds the ABI limit.
    #[pyo3(signature = (basis_kind, words, n_units, weight, coeff_magnitude, layer_index=0, n_layers=0))]
    #[allow(
        clippy::too_many_arguments,
        reason = "the Python signature is public API and callers pass these arguments by name"
    )]
    fn keep_term(
        &self,
        basis_kind: u32,
        words: Vec<u64>,
        n_units: usize,
        weight: u32,
        coeff_magnitude: f64,
        layer_index: u32,
        n_layers: u32,
    ) -> PyResult<bool> {
        checked_plugin_units(n_units)?;
        Ok(TruncationKernel::keep(
            self,
            TermView {
                basis_kind: basis_kind_from_u32(basis_kind)?,
                words: &words,
                n_units,
                weight,
                layer: LayerContext::new(layer_index, n_layers),
            },
            coeff_magnitude,
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "NativeTruncator(<native plugin, depends={}>)",
            self.inner.depends.bits()
        )
    }
}
