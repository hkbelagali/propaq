//!
//! Dynamically loaded noise models.
//!
//! Lets a user supply a noise model compiled from C, Rust, or (AOT-compiled)
//! Julia as a shared library.
//!
//! ## ABI contract
//!
//! The ABI has required version and factor entry points. A plugin can also
//! declare what it reads through `propaq_noise_depends`. That declaration
//! selects the engine's evaluation strategy.
//!
//! ```c
//! uint32_t propaq_noise_abi_version(void);                 // required, must equal 1
//! uint32_t propaq_noise_depends(void);                     // optional, absent => 0
//! void*    propaq_noise_create(const char* config_json);   // optional
//! void     propaq_noise_destroy(void* ctx);                // required iff create is present
//!
//! double   propaq_noise_factor(void* ctx, uint32_t basis_kind,
//!                              const uint64_t* words, size_t n_words,
//!                              uint32_t n_units, uint32_t weight,
//!                              uint32_t layer_index, uint32_t n_layers);   // required
//!
//! int32_t  propaq_noise_factor_batch(void* ctx, uint32_t basis_kind,
//!                                    const uint64_t* words, size_t n_words_per_term,
//!                                    uint32_t n_units, const uint32_t* weights,
//!                                    uint32_t layer_index, uint32_t n_layers,
//!                                    double* out, size_t n_terms);          // optional
//! ```
//!
//! `depends` is a bitmask. `PROPAQ_DEPENDS_KEY` (1) means the model reads `words`.
//! `PROPAQ_DEPENDS_LAYER` (2) means it reads the circuit position. Declaring
//! nothing means "a function of weight alone", which lets the engine collapse
//! the model into a table indexed by weight and never call it again. See
//! [`propaq_core::policy::term_kernel::Depends`].
//!
//! `basis_kind` uses `0` for Pauli, `1` for Majorana, and `2` for a custom basis.
//! Built-in bases use two interleaved bits per unit. A custom basis uses its
//! declared key layout, which the plugin must know. In a batch, terms are
//! contiguous, with `n_words_per_term` words each.
//!
//! **`words` is `NULL` for a plugin that did not declare `PROPAQ_DEPENDS_KEY`.**
//!
//! The batch entry point is an optional performance path. If present, the
//! damping pass calls it once per chunk instead of once per term, which lets
//! performance-sensitive plugin authors amortize the FFI boundary cost across
//! many terms.
//!
//! ## Safety contract
//! Loading and calling a native plugin runs arbitrary code without a sandbox.
//! Factor callbacks can run concurrently on rayon worker threads with the
//! same `ctx` pointer. The plugin author must make callback access to `ctx`
//! safe under concurrent use. The plugin must not panic, unwind, or longjmp
//! across the FFI boundary.
//! The shared loading steps and their `unsafe` operations live in
//! the private `plugin` module.

use std::ffi::c_void;

use pyo3::prelude::*;

use crate::plugin::{
    basis_kind_from_u32, callback_units, checked_plugin_units, PluginContext, PluginFamily,
    PluginLibrary,
};
use propaq_core::policy::term_kernel::{BatchView, Depends, LayerContext, NoiseKernel, TermView};

/// The only ABI version.
pub const PROPAQ_NOISE_ABI_VERSION: u32 = 1;

const FAMILY: PluginFamily = PluginFamily {
    kind: "noise",
    symbol_prefix: "propaq_noise_",
    abi_version: PROPAQ_NOISE_ABI_VERSION,
};

type FactorFn =
    unsafe extern "C" fn(*mut c_void, u32, *const u64, usize, u32, u32, u32, u32) -> f64;
type FactorBatchFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const u64,
    usize,
    u32,
    *const u32,
    u32,
    u32,
    *mut f64,
    usize,
) -> i32;

/// Owns the plugin context and the entry points resolved from its library.
struct NativeNoiseInner {
    /// Owns the library, so every function pointer below stays valid while
    /// this value lives.
    context: PluginContext,
    /// What the plugin declared it reads.
    depends: Depends,
    factor_fn: FactorFn,
    factor_batch_fn: Option<FactorBatchFn>,
}

/// Keeps native noise callbacks and their plugin owner alive together.
#[derive(Clone)]
pub struct NativeNoiseHandle {
    inner: std::sync::Arc<NativeNoiseInner>,
}

impl NativeNoiseHandle {
    /// What the plugin declared it reads.
    #[inline]
    pub fn depends(&self) -> Depends {
        self.inner.depends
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

impl NoiseKernel for NativeNoiseHandle {
    #[inline]
    fn depends(&self) -> Depends {
        self.inner.depends
    }

    #[inline]
    fn factor(&self, term: TermView<'_>) -> f64 {
        let (words, n_words) = self.key_ptr(term.words);
        // SAFETY: `factor_fn` was resolved as `FactorFn` from the library that
        // `inner.context` owns, so the code stays loaded during the call.
        // `words` is null or points into `term.words`, with `n_words` as its
        // length. Both outlive the call. The ABI allows concurrent calls.
        unsafe {
            (self.inner.factor_fn)(
                self.inner.context.as_ptr(),
                term.basis_kind.as_u32(),
                words,
                n_words,
                callback_units(term.n_units),
                term.weight,
                term.layer.index,
                term.layer.total,
            )
        }
    }

    fn factor_batch(&self, batch: &BatchView<'_>, out: &mut [f64]) {
        let n = batch.len();
        // `BatchView::new` checked the key buffer length. This check guards
        // the output pointer below, so it must hold in release builds. It
        // runs once per batch.
        assert_eq!(out.len(), n, "batch output length");
        let (basis_kind, words, stride) = (batch.basis_kind(), batch.words(), batch.stride());
        let (weights, n_units, layer) = (batch.weights(), batch.n_units(), batch.layer());
        if let Some(batch_fn) = self.inner.factor_batch_fn {
            let (wptr, wstride) = if self.inner.depends.key() {
                (words.as_ptr(), stride)
            } else {
                (std::ptr::null(), 0)
            };
            // SAFETY: `batch_fn` was resolved as `FactorBatchFn` from the
            // library that `inner.context` owns. `BatchView` shows that
            // `words` holds `n` keys of `stride` words and that `weights`
            // holds `n` items. The assert above shows that `out` holds `n`
            // items. When the key pointer is null the stride
            // passed is zero. The slices outlive the call and `out` is
            // exclusively borrowed, so the plugin writes only to it.
            let rc = unsafe {
                batch_fn(
                    self.inner.context.as_ptr(),
                    basis_kind.as_u32(),
                    wptr,
                    wstride,
                    callback_units(n_units),
                    weights.as_ptr(),
                    layer.index,
                    layer.total,
                    out.as_mut_ptr(),
                    n,
                )
            };
            if rc == 0 {
                return;
            }
        }
        // The plugin has no batch entry point or reported a failure, so the
        // scalar entry point computes every factor.
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.factor(batch.term(i));
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use propaq_core::algebra::basis::BasisKind;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn test_factor(
        _ctx: *mut c_void,
        _basis_kind: u32,
        _words: *const u64,
        _n_words: usize,
        _n_units: u32,
        _weight: u32,
        _layer_index: u32,
        _n_layers: u32,
    ) -> f64 {
        2.5
    }

    unsafe extern "C" fn test_destroy(_ctx: *mut c_void) {
        DESTROY_CALLS.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn cloned_handle_keeps_plugin_loaded_and_destroys_context_once() {
        let before = DESTROY_CALLS.load(Ordering::SeqCst);
        let model_handle = NativeNoiseHandle {
            inner: std::sync::Arc::new(NativeNoiseInner {
                context: PluginContext::for_test(std::ptr::null_mut(), Some(test_destroy)),
                depends: Depends::NONE,
                factor_fn: test_factor,
                factor_batch_fn: None,
            }),
        };
        let retained_handle = model_handle.clone();
        drop(model_handle);

        assert_eq!(
            retained_handle.factor(TermView {
                basis_kind: BasisKind::Pauli,
                words: &[],
                n_units: 1,
                weight: 1,
                layer: LayerContext::default(),
            }),
            2.5
        );
        assert_eq!(DESTROY_CALLS.load(Ordering::SeqCst), before);

        drop(retained_handle);
        assert_eq!(DESTROY_CALLS.load(Ordering::SeqCst), before + 1);
    }

    fn scalar_only_handle() -> NativeNoiseHandle {
        NativeNoiseHandle {
            inner: std::sync::Arc::new(NativeNoiseInner {
                context: PluginContext::for_test(std::ptr::null_mut(), None),
                depends: Depends::NONE,
                factor_fn: test_factor,
                factor_batch_fn: None,
            }),
        }
    }

    #[test]
    fn batch_without_batch_entry_point_uses_the_scalar_entry_point() {
        let mut out = [0.0; 3];
        let batch = BatchView::new(
            BasisKind::Pauli,
            &[],
            0,
            &[1, 2, 3],
            1,
            LayerContext::default(),
        );
        scalar_only_handle().factor_batch(&batch, &mut out);
        assert_eq!(out, [2.5; 3]);
    }

    #[test]
    #[should_panic(expected = "batch output length")]
    fn batch_rejects_an_output_buffer_of_the_wrong_length() {
        let mut out = [0.0; 2];
        let batch = BatchView::new(
            BasisKind::Pauli,
            &[],
            0,
            &[1, 2, 3],
            1,
            LayerContext::default(),
        );
        scalar_only_handle().factor_batch(&batch, &mut out);
    }
}

/// Noise model backed by a native plugin library.
///
/// The plugin is a shared library built from C, Rust, or AOT-compiled Julia.
/// Loading it runs its code in this process with no sandbox. Load only
/// trusted libraries. Propagation can call the plugin from several threads at
/// the same time.
///
/// Arguments:
///     path: Path to the plugin shared library (.so, .dylib, or .dll).
///     config: Optional JSON string. The constructor passes it once to
///         `propaq_noise_create`. The plugin ignores it when it does not
///         export that function.
///
/// Raises:
///     OSError: The library cannot be loaded.
///     ValueError: The library does not follow the plugin ABI, or `config`
///         contains a NUL character.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(subclass, module = "propaq._rust_core")]
pub struct NativeNoiseModel {
    handle: NativeNoiseHandle,
}

impl NativeNoiseModel {
    /// Borrow the plugin handle. Clone it to retain independent ownership.
    pub fn handle(&self) -> &NativeNoiseHandle {
        &self.handle
    }
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl NativeNoiseModel {
    #[new]
    #[pyo3(signature = (path, config=None))]
    fn new(path: String, config: Option<String>) -> PyResult<Self> {
        let plugin = PluginLibrary::open(&path, FAMILY)?;
        plugin.check_abi_version()?;
        let depends = plugin.depends()?;
        // SAFETY: The ABI defines `propaq_noise_factor` with the signature of
        // `FactorFn`. The pointer is stored next to the context that owns the
        // library, so the library stays loaded while the pointer is in use.
        let factor_fn = unsafe { plugin.required::<FactorFn>("factor") }?;
        // SAFETY: The ABI defines `propaq_noise_factor_batch` with the
        // signature of `FactorBatchFn`. The same ownership argument applies.
        let factor_batch_fn = unsafe { plugin.optional::<FactorBatchFn>("factor_batch") };
        let context = plugin.into_context(config.as_deref())?;
        Ok(NativeNoiseModel {
            handle: NativeNoiseHandle {
                inner: std::sync::Arc::new(NativeNoiseInner {
                    context,
                    depends,
                    factor_fn,
                    factor_batch_fn,
                }),
            },
        })
    }

    /// The ABI version the loaded plugin declared.
    #[getter(abi_version)]
    fn get_abi_version(&self) -> u32 {
        PROPAQ_NOISE_ABI_VERSION
    }

    /// The dependency bitmask of the plugin.
    ///
    /// Bit value 1 means the plugin reads the term key. Bit value 2 means it
    /// reads the layer index. The value 0 means the factor depends on the
    /// weight alone.
    #[getter(depends)]
    fn get_depends(&self) -> u32 {
        self.handle.inner.depends.bits()
    }

    /// Call `propaq_noise_factor` of the plugin for one term.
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
    ///     layer_index: Zero-based circuit layer.
    ///     n_layers: Number of layers in the circuit.
    ///
    /// Returns:
    ///     The damping factor that the plugin returns.
    ///
    /// Raises:
    ///     ValueError: `basis_kind` is unknown or `n_units` exceeds the ABI limit.
    #[pyo3(signature = (basis_kind, words, n_units, weight, layer_index=0, n_layers=0))]
    fn factor_term(
        &self,
        basis_kind: u32,
        words: Vec<u64>,
        n_units: usize,
        weight: u32,
        layer_index: u32,
        n_layers: u32,
    ) -> PyResult<f64> {
        checked_plugin_units(n_units)?;
        Ok(self.handle.factor(TermView {
            basis_kind: basis_kind_from_u32(basis_kind)?,
            words: &words,
            n_units,
            weight,
            layer: LayerContext::new(layer_index, n_layers),
        }))
    }

    fn __repr__(&self) -> String {
        format!(
            "NativeNoiseModel(<native plugin, depends={}>)",
            self.handle.inner.depends.bits()
        )
    }
}
