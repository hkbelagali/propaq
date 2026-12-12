//! Shared loader for native plugin libraries.
//!
//! Noise models and truncation policies load shared libraries with the same
//! steps. This module holds those steps and every `unsafe` operation they need.
//! A plugin family supplies its symbol prefix and ABI version through
//! [`PluginFamily`].

use std::ffi::{c_void, CString};
use std::os::raw::c_char;

use libloading::Library;
use propaq_core::algebra::basis::BasisKind;
use propaq_core::policy::term_kernel::Depends;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;

type AbiVersionFn = unsafe extern "C" fn() -> u32;
type DependsFn = unsafe extern "C" fn() -> u32;
type CreateFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type DestroyFn = unsafe extern "C" fn(*mut c_void);

/// Names that identify one plugin family.
#[derive(Clone, Copy)]
pub(crate) struct PluginFamily {
    /// Word that appears in error messages, for example `noise`.
    pub kind: &'static str,
    /// Prefix of every exported symbol, for example `propaq_noise_`.
    pub symbol_prefix: &'static str,
    /// The only ABI version that this build accepts.
    pub abi_version: u32,
}

/// A loaded shared library that is not yet bound to a plugin context.
pub(crate) struct PluginLibrary {
    lib: Library,
    path: String,
    family: PluginFamily,
}

impl PluginLibrary {
    /// Loads the shared library at `path`.
    ///
    /// Loading runs the initialization code of the library. The Python caller
    /// opts into this by choosing the path.
    pub(crate) fn open(path: &str, family: PluginFamily) -> PyResult<Self> {
        // SAFETY: Loading a library runs its initialization routines in this
        // process. The caller of the Python constructor selects the path and so
        // accepts that the library is trusted code. No Rust state is shared
        // with those routines.
        let lib = unsafe { Library::new(path) }.map_err(|e| {
            PyOSError::new_err(format!(
                "failed to load {} plugin '{path}': {e}",
                family.kind
            ))
        })?;
        Ok(Self {
            lib,
            path: path.to_owned(),
            family,
        })
    }

    /// Returns the full symbol name for `name`, for example `propaq_noise_factor`.
    fn symbol_name(&self, name: &str) -> String {
        format!("{}{name}", self.family.symbol_prefix)
    }

    /// Looks up a symbol and copies it out of the library.
    ///
    /// # Safety
    ///
    /// `T` must be the `extern "C"` function pointer type that the plugin ABI
    /// defines for the symbol. The caller must keep the library loaded for as
    /// long as it calls the returned pointer.
    unsafe fn lookup<T: Copy>(&self, name: &str) -> Result<T, libloading::Error> {
        // SAFETY: The caller guarantees that `T` matches the ABI type of the
        // symbol. `T` is `Copy`, so the copy does not outlive a borrow of `lib`.
        // The caller keeps the library loaded for the life of the copy.
        unsafe { self.lib.get::<T>(self.symbol_name(name).as_bytes()) }.map(|symbol| *symbol)
    }

    /// Resolves a symbol that the ABI requires.
    ///
    /// # Safety
    ///
    /// Same obligations as `lookup`.
    pub(crate) unsafe fn required<T: Copy>(&self, name: &str) -> PyResult<T> {
        // SAFETY: Forwarded from the caller of this function.
        unsafe { self.lookup::<T>(name) }.map_err(|e| {
            PyValueError::new_err(format!(
                "{} plugin '{}' does not export {}: {e}",
                self.family.kind,
                self.path,
                self.symbol_name(name)
            ))
        })
    }

    /// Resolves a symbol that the ABI marks as optional.
    ///
    /// # Safety
    ///
    /// Same obligations as `lookup`.
    pub(crate) unsafe fn optional<T: Copy>(&self, name: &str) -> Option<T> {
        // SAFETY: Forwarded from the caller of this function.
        unsafe { self.lookup::<T>(name) }.ok()
    }

    /// Checks that the plugin reports the ABI version of this build.
    pub(crate) fn check_abi_version(&self) -> PyResult<()> {
        // SAFETY: The ABI defines `<prefix>abi_version` as `uint32_t (void)`,
        // which is `AbiVersionFn`. The library stays loaded because `self`
        // owns it for the whole call.
        let abi_version = unsafe { self.required::<AbiVersionFn>("abi_version") }?;
        // SAFETY: The pointer comes from the library owned by `self`. The ABI
        // allows a call with no arguments at any time after loading.
        let version = unsafe { abi_version() };
        if version == self.family.abi_version {
            return Ok(());
        }
        Err(PyValueError::new_err(format!(
            "{} plugin '{}' targets ABI version {version}, expected {}",
            self.family.kind, self.path, self.family.abi_version
        )))
    }

    /// Reads the dependency mask. A missing symbol means no dependencies.
    pub(crate) fn depends(&self) -> PyResult<Depends> {
        // SAFETY: The ABI defines `<prefix>depends` as `uint32_t (void)`,
        // which is `DependsFn`.
        let Some(depends) = (unsafe { self.optional::<DependsFn>("depends") }) else {
            return Ok(Depends::NONE);
        };
        // SAFETY: The pointer comes from the library owned by `self`. The ABI
        // allows a call with no arguments at any time after loading.
        let bits = unsafe { depends() };
        depends_from_bits(bits, self.family.kind, &self.path)
    }

    /// Creates the plugin context and binds it to the library.
    ///
    /// The plugin may export `create` and `destroy`. It must export both or
    /// neither. `config` reaches `create` as a C string. A plugin without
    /// `create` ignores `config`.
    pub(crate) fn into_context(self, config: Option<&str>) -> PyResult<PluginContext> {
        // SAFETY: The ABI defines `<prefix>create` as
        // `void* (const char*)`, which is `CreateFn`.
        let create = unsafe { self.optional::<CreateFn>("create") };
        // SAFETY: The ABI defines `<prefix>destroy` as `void (void*)`, which
        // is `DestroyFn`.
        let destroy = unsafe { self.optional::<DestroyFn>("destroy") };
        if create.is_some() != destroy.is_some() {
            return Err(PyValueError::new_err(format!(
                "{kind} plugin '{path}' must export both {prefix}create and {prefix}destroy, or neither",
                kind = self.family.kind,
                path = self.path,
                prefix = self.family.symbol_prefix,
            )));
        }
        let ctx = match create {
            Some(create) => {
                let config = config
                    .map(CString::new)
                    .transpose()
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                let config_ptr = config.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
                // SAFETY: `create` has the ABI type and its library is loaded.
                // `config_ptr` is null or points to a NUL-terminated string
                // that `config` owns until the end of this block.
                unsafe { create(config_ptr) }
            }
            None => std::ptr::null_mut(),
        };
        Ok(PluginContext {
            ctx,
            destroy,
            _lib: self.lib,
        })
    }
}

/// Owns a plugin context together with the library that created it.
///
/// The destructor of the plugin runs when this value drops. The library
/// unloads after that.
pub(crate) struct PluginContext {
    ctx: *mut c_void,
    destroy: Option<DestroyFn>,
    /// Declared last so that the library outlives the destructor call.
    _lib: Library,
}

// SAFETY: `ctx` is an opaque pointer that only the plugin dereferences. The
// plugin ABI requires every entry point to accept concurrent calls with the
// same `ctx` from several threads. `Library` is `Send` and `Sync`, and the
// function pointers that depend on it are plain code addresses.
unsafe impl Send for PluginContext {}
// SAFETY: See the `Send` implementation. Shared access only passes `ctx` back
// to the plugin, which the ABI requires to be thread safe.
unsafe impl Sync for PluginContext {}

impl PluginContext {
    /// The opaque context pointer to pass as the first argument of each call.
    #[inline]
    pub(crate) fn as_ptr(&self) -> *mut c_void {
        self.ctx
    }

    /// Builds a context from the current process image for unit tests.
    #[cfg(all(test, unix))]
    pub(crate) fn for_test(ctx: *mut c_void, destroy: Option<DestroyFn>) -> Self {
        Self {
            ctx,
            destroy,
            _lib: libloading::os::unix::Library::this().into(),
        }
    }
}

impl Drop for PluginContext {
    fn drop(&mut self) {
        if let Some(destroy) = self.destroy {
            // SAFETY: `ctx` came from the `create` function of the same
            // plugin, or is null when there was no `create`. `destroy` is the
            // matching function and `_lib` is still loaded. The context drops
            // once, so the plugin sees one destroy call per create call.
            unsafe { destroy(self.ctx) };
        }
    }
}

/// Converts the unit count of a Python call to the ABI type.
pub(crate) fn checked_plugin_units(n_units: usize) -> PyResult<u32> {
    u32::try_from(n_units)
        .map_err(|_| PyValueError::new_err("n_units exceeds the native plugin ABI limit"))
}

/// Converts the unit count of an engine call to the ABI type.
///
/// The engine rejects runs wider than `MAX_DISPATCH_BITS` bits before any
/// callback runs. Each unit uses at least one bit, so the count always fits.
pub(crate) fn callback_units(n_units: usize) -> u32 {
    u32::try_from(n_units)
        .expect("engine unit count is bounded by the dispatch width and fits the plugin ABI")
}

/// The ABI's basis encoding, checked.
pub(crate) fn basis_kind_from_u32(kind: u32) -> PyResult<BasisKind> {
    match kind {
        0 => Ok(BasisKind::Pauli),
        1 => Ok(BasisKind::Majorana),
        2 => Ok(BasisKind::Custom),
        other => Err(PyValueError::new_err(format!(
            "basis_kind must be 0 (Pauli), 1 (Majorana), or 2 (custom), got {other}"
        ))),
    }
}

/// The ABI's dependency bitmask, checked.
fn depends_from_bits(bits: u32, kind: &str, path: &str) -> PyResult<Depends> {
    Depends::from_bits(bits).ok_or_else(|| {
        PyValueError::new_err(format!(
            "{kind} plugin '{path}' declares unknown dependency bits {bits:#x} \
             (this build understands {:#x}). It was likely built against a newer propaq.",
            Depends::KNOWN
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plugin_unit_limit_rejects_values_outside_the_abi() {
        assert_eq!(checked_plugin_units(u32::MAX as usize).unwrap(), u32::MAX);
        assert!(checked_plugin_units(u32::MAX as usize + 1).is_err());
    }

    #[test]
    fn basis_kind_matches_builtin_and_compiled_dispatch() {
        assert!(basis_kind_from_u32(0).is_ok());
        assert!(basis_kind_from_u32(1).is_ok());
        assert!(basis_kind_from_u32(2).is_ok());
        assert!(basis_kind_from_u32(3).is_err());
    }

    #[test]
    fn missing_library_maps_to_os_error() {
        let family = PluginFamily {
            kind: "noise",
            symbol_prefix: "propaq_noise_",
            abi_version: 1,
        };
        Python::initialize();
        Python::attach(|py| {
            let error = PluginLibrary::open("/nonexistent/propaq-plugin.so", family)
                .err()
                .expect("the path does not exist");
            assert!(error.is_instance_of::<PyOSError>(py));
        });
    }
}
