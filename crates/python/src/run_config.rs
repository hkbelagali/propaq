//!
//! Parse frontend objects into a runtime configuration for the propagator.
//!

use std::sync::Arc;

use pyo3::prelude::*;

use crate::logger::Logger;
use crate::truncators::Truncator;

/// Pool and settings for a propagator.
pub struct RunConfig {
    /// One worker per partition, pinned unless the caller opted out.
    pub pool: Arc<rayon::ThreadPool>,
    /// The noise model, as the Python object
    pub noise: Option<Py<PyAny>>,
    /// The truncation pipeline
    pub truncators: Vec<Truncator>,
    /// Where verbose events go, if anywhere.
    pub log_filename: Option<String>,
    /// Emit one record every this many gates.
    pub log_every: usize,
    /// Draw a tqdm bar over the gate loop.
    pub progress_bar: bool,
    /// Gates between bar ticks.
    pub progress_every: usize,
    /// Optional compiled LLVM action and its JIT lifetime owner.
    pub batch_kernel: Option<Arc<propaq_core::engine::partition::BatchKernel>>,
    /// Python owner that keeps the compiled batch kernel executable.
    pub batch_owner: Option<Py<PyAny>>,
}

impl RunConfig {
    /// Builds the pool and resolves the logger.
    pub fn new(
        noise: Option<Py<PyAny>>,
        truncators: Vec<Truncator>,
        n_threads: Option<usize>,
        logger: Option<Py<PyAny>>,
        pin_threads: bool,
        progress_bar: bool,
        progress_every: usize,
    ) -> PyResult<Self> {
        let mut builder = rayon::ThreadPoolBuilder::new();
        if let Some(n) = n_threads {
            builder = builder.num_threads(n);
        }
        if pin_threads {
            let cpus = propaq_core::engine::affinity::available_cpus();
            if !cpus.is_empty() {
                builder = builder.start_handler(move |index| {
                    if let Some(cpu) = propaq_core::engine::affinity::cpu_for_worker(index, &cpus) {
                        propaq_core::engine::affinity::pin_current_thread(cpu);
                    }
                });
            }
        }
        let pool = Arc::new(
            builder
                .build()
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?,
        );
        let (log_filename, log_every) = match logger {
            Some(ref obj) => Python::attach(|py| -> PyResult<_> {
                let lg = obj.bind(py).extract::<PyRef<Logger>>()?;
                Ok((Some(lg.filename.clone()), lg.log_every))
            })?,
            None => (None, 1),
        };
        Ok(RunConfig {
            pool,
            noise,
            truncators,
            log_filename,
            log_every,
            progress_bar,
            progress_every: progress_every.max(1),
            batch_kernel: None,
            batch_owner: None,
        })
    }

    /// Installs a compiled batch kernel.
    ///
    /// The checks in this function cover metadata only. They cannot show that
    /// `address` is a kernel with the declared layout.
    ///
    /// # Errors
    ///
    /// Returns `ValueError` when the metadata fails the checks of
    /// [`propaq_core::engine::partition::BatchKernel::try_new`].
    ///
    /// # Safety
    ///
    /// `address` must identify a live batch kernel that matches `words`,
    /// `n_units`, `max_branches`, and `batch_size`, as
    /// [`propaq_core::engine::partition::BatchKernel::try_new`] requires. The
    /// machine code must stay mapped for as long as this configuration or
    /// any clone of its kernel is used. `owner` must be the object that keeps
    /// that machine code alive.
    pub unsafe fn set_batch_kernel(
        &mut self,
        address: usize,
        words: usize,
        n_units: usize,
        max_branches: usize,
        owner: Py<PyAny>,
        batch_size: usize,
    ) -> PyResult<()> {
        // SAFETY: The caller of this function upholds the contract of
        // `BatchKernel::try_new`, as the `# Safety` section requires. The code
        // stays mapped because this configuration stores `owner` in
        // `batch_owner` and the configuration outlives every run that uses the
        // kernel.
        let kernel = unsafe {
            propaq_core::engine::partition::BatchKernel::try_new(
                address,
                words,
                n_units,
                max_branches,
                batch_size,
            )
        }
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        self.batch_kernel = Some(Arc::new(kernel));
        self.batch_owner = Some(owner);
        Ok(())
    }
}
