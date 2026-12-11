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

    pub fn set_batch_kernel(
        &mut self,
        address: usize,
        words: usize,
        n_units: usize,
        max_branches: usize,
        owner: Py<PyAny>,
        batch_size: usize,
    ) -> PyResult<()> {
        if address == 0
            || !address.is_multiple_of(std::mem::align_of::<usize>())
            || !matches!(words, 1 | 2 | 4 | 8 | 16 | 32 | 64)
            || n_units == 0
            || max_branches == 0
            || max_branches > 32
            || batch_size == 0
            || batch_size > 1_024
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "invalid LLVM batch kernel metadata",
            ));
        }
        // SAFETY: the supported caller is LLVMPropagator, which supplies the
        // address and ABI metadata from its CompiledBatch and retains that
        // batch as `batch_owner` for the lifetime of this configuration.
        self.batch_kernel = Some(Arc::new(unsafe {
            propaq_core::engine::partition::BatchKernel::new(
                address,
                words,
                n_units,
                max_branches,
                batch_size,
            )
        }));
        self.batch_owner = Some(owner);
        Ok(())
    }
}
