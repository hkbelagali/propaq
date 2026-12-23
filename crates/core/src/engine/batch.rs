//! Compiled kernels that apply one gate to many terms in one call.

use crate::algebra::compiled::FixedActionFn;

/// Validated metadata for an external batched action.
///
/// The runtime configuration separately retains the JIT owner for at least
/// as long as this metadata can be used.
#[derive(Clone)]
pub struct BatchKernel {
    address: usize,
    words: usize,
    n_units: usize,
    max_branches: usize,
    batch_size: usize,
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
    /// The function rejects a null or misaligned address and layout values
    /// outside the supported ranges. It cannot check that the address is a
    /// kernel with the declared layout.
    ///
    /// # Errors
    ///
    /// Returns [`BatchKernelError`] when `address` is null or not aligned to
    /// a pointer, when `words` is not a power of two from 1 to 64, when
    /// `n_units` is zero, when `max_branches` is not in 1 to 32, or when
    /// `batch_size` is not in 1 to 1024.
    ///
    /// # Safety
    ///
    /// `address` must identify a live function with the ABI used by
    /// [`Self::call`]. `words`, `n_units`, `max_branches`, and `batch_size`
    /// must match the function's compiled input and output layouts. The
    /// function must obey those layouts on every call. The caller must retain
    /// the JIT executable allocation for as long as this value may be used.
    /// This trust assumption remains after the checks above, because Rust
    /// cannot inspect machine code.
    pub unsafe fn try_new(
        address: usize,
        words: usize,
        n_units: usize,
        max_branches: usize,
        batch_size: usize,
    ) -> Result<Self, BatchKernelError> {
        if address == 0 || !address.is_multiple_of(std::mem::align_of::<usize>()) {
            return Err(BatchKernelError::BadAddress);
        }
        if !matches!(words, 1 | 2 | 4 | 8 | 16 | 32 | 64)
            || n_units == 0
            || max_branches == 0
            || max_branches > MAX_BATCH_BRANCHES
            || batch_size == 0
            || batch_size > MAX_BATCH_SIZE
        {
            return Err(BatchKernelError::InvalidLayout);
        }
        Ok(Self {
            address,
            words,
            n_units,
            max_branches,
            batch_size,
        })
    }

    /// Returns the number of 64-bit words in one key.
    pub fn words(&self) -> usize {
        self.words
    }

    /// Returns the number of units in the system.
    pub fn n_units(&self) -> usize {
        self.n_units
    }

    /// Returns the largest number of branches of one row.
    pub fn max_branches(&self) -> usize {
        self.max_branches
    }

    /// Returns the number of rows that one call should have.
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Calls the kernel on `counts.len()` rows of keys.
    ///
    /// `keys` holds the key words of all rows in row order. The kernel writes
    /// its branches for row `r` to `out_keys` and `out_factors` at branch slot
    /// `r * max_branches + b`, and the number of branches of row `r` to
    /// `counts[r]`. Returns the status the kernel reports, where zero means
    /// success.
    ///
    /// # Errors
    ///
    /// Returns [`BatchLayoutError`] without calling the kernel if one buffer
    /// is too short for the declared layout.
    pub fn call(
        &self,
        keys: &[u64],
        generator: &[u64],
        angle: f64,
        out_keys: &mut [u64],
        out_factors: &mut [f64],
        counts: &mut [u32],
    ) -> Result<i32, BatchLayoutError> {
        type Kernel = unsafe extern "C" fn(
            *const u64,
            usize,
            *const u64,
            f64,
            *mut u64,
            *mut f64,
            *mut u32,
        ) -> i32;
        let rows = counts.len();
        let slots = rows
            .checked_mul(self.max_branches)
            .ok_or(BatchLayoutError)?;
        if keys.len() != rows.checked_mul(self.words).ok_or(BatchLayoutError)?
            || generator.len() != self.words
            || out_keys.len() < slots.checked_mul(self.words).ok_or(BatchLayoutError)?
            || out_factors.len() < slots.checked_mul(2).ok_or(BatchLayoutError)?
        {
            return Err(BatchLayoutError);
        }
        // SAFETY: `address` is a live function with this ABI. `new` requires
        // that from its caller, and `from_compiled` takes a typed function
        // pointer. The checks above give `rows * words` readable key words,
        // `words` readable generator words, `rows * max_branches * words`
        // writable key words, `rows * max_branches * 2` writable factors and
        // `rows` writable counts. These are the layouts the kernel declares.
        // All pointers come from distinct slices, so no buffer aliases another.
        let status = unsafe {
            let function: Kernel = std::mem::transmute(self.address);
            function(
                keys.as_ptr(),
                rows,
                generator.as_ptr(),
                angle,
                out_keys.as_mut_ptr(),
                out_factors.as_mut_ptr(),
                counts.as_mut_ptr(),
            )
        };
        Ok(status)
    }
}

/// Largest branch count per row that a batch kernel may declare.
const MAX_BATCH_BRANCHES: usize = 32;
/// Largest row count per call that a batch kernel may declare.
const MAX_BATCH_SIZE: usize = 1_024;

/// Metadata given to [`BatchKernel::try_new`] failed a check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BatchKernelError {
    /// The address is null or not aligned to a pointer.
    BadAddress,
    /// A layout value is outside its supported range.
    InvalidLayout,
}

impl std::fmt::Display for BatchKernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("invalid LLVM batch kernel metadata")
    }
}

impl std::error::Error for BatchKernelError {}

/// A buffer given to [`BatchKernel::call`] does not match the kernel layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchLayoutError;

impl std::fmt::Display for BatchLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a batch kernel buffer is too short for the declared layout")
    }
}

impl std::error::Error for BatchLayoutError {}
