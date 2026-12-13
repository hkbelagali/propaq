//! Retained LLVM buffer programs for the adaptive-frame example.

mod state;

use propaq_core::error::{Error, Result};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use state::{FrameKernel, FrameState, LocalFrameKernels};

#[repr(C)]
struct BufferDescriptor {
    pointer: *const f64,
    length: i64,
    writable: i64,
}

type Kernel = unsafe extern "C" fn(*const BufferDescriptor, i64) -> i64;

struct CompiledKernels {
    entries: [Kernel; 6],
    // The retained Python program owns all six MCJIT function addresses.
    _owner: Py<PyAny>,
}

impl LocalFrameKernels for CompiledKernels {
    fn run(
        &self,
        kernel: FrameKernel,
        inputs: &[&[f64]],
        outputs: &mut [&mut [f64]],
        count: usize,
    ) -> Result<()> {
        let count = i64::try_from(count)
            .map_err(|_| Error::Value("frame block count exceeds the native ABI".into()))?;
        let mut buffers = Vec::with_capacity(inputs.len() + outputs.len());
        for values in inputs {
            buffers.push(BufferDescriptor {
                pointer: values.as_ptr(),
                length: i64::try_from(values.len())
                    .map_err(|_| Error::Value("frame buffer exceeds the native ABI".into()))?,
                writable: 0,
            });
        }
        for values in outputs.iter_mut() {
            buffers.push(BufferDescriptor {
                pointer: values.as_mut_ptr(),
                length: i64::try_from(values.len())
                    .map_err(|_| Error::Value("frame buffer exceeds the native ABI".into()))?,
                writable: 1,
            });
        }
        // SAFETY: The private compiler constructor supplies matching buffer ABI
        // entry points. The owner retains their code. Descriptors borrow live,
        // disjoint output slices for this synchronous call. Generated code
        // checks all indices and rejects writes through input descriptors.
        let status = unsafe { (self.entries[kernel as usize])(buffers.as_ptr(), count) };
        if status != 0 {
            return Err(Error::Runtime(format!(
                "adaptive frame kernel {} returned status {status}",
                kernel as usize
            )));
        }
        if outputs
            .iter()
            .any(|values| values.iter().any(|value| !value.is_finite()))
        {
            return Err(Error::Runtime(
                "nonfinite adaptive frame kernel output".into(),
            ));
        }
        Ok(())
    }
}

/// Experimental sparse state driven by compiler-produced local-frame kernels.
///
/// Construction is internal to the example's compiler adapter. Propagation
/// detaches from Python and calls only Rust and LLVM code. It is serial.
#[pyclass(module = "_adaptive_frames_native")]
pub struct AdaptiveFrameState {
    state: FrameState,
    kernels: CompiledKernels,
}

#[pymethods]
impl AdaptiveFrameState {
    /// Bind the six trusted buffer-compiler entry points and retain their owner.
    ///
    /// Addresses must use the buffer ABI in Gram, Compose, Polarization,
    /// Eigenframe, Merge, Apply order. This is an internal compiler entry point.
    #[staticmethod]
    fn _from_compiler(
        abi_version: u32,
        addresses: Vec<usize>,
        owner: Py<PyAny>,
        n_units: usize,
        keys: Vec<Vec<u64>>,
        coefficients: Vec<f64>,
    ) -> PyResult<Self> {
        if abi_version != 1 || addresses.len() != 6 || addresses.contains(&0) {
            return Err(PyValueError::new_err(
                "invalid adaptive frame compiler descriptor",
            ));
        }
        let state = FrameState::new(n_units, keys, coefficients).map_err(into_py)?;
        let entries = std::array::from_fn(|index| {
            // SAFETY: This private entry point accepts only retained executable
            // addresses from the numeric buffer compiler with ABI version 1.
            unsafe { std::mem::transmute::<usize, Kernel>(addresses[index]) }
        });
        Ok(Self {
            state,
            kernels: CompiledKernels {
                entries,
                _owner: owner,
            },
        })
    }

    /// Apply gates in the supplied Heisenberg order without Python callbacks.
    ///
    /// Each gate contains two sites and a row-major 16 by 16 orthogonal transfer
    /// matrix. Successful gates remain committed if a later gate fails.
    #[pyo3(signature = (gates, *, budget=None, adapt=true))]
    fn propagate(
        &mut self,
        py: Python<'_>,
        gates: Vec<(usize, usize, Vec<f64>)>,
        budget: Option<usize>,
        adapt: bool,
    ) -> PyResult<()> {
        if budget == Some(0) {
            return Err(PyValueError::new_err(
                "coefficient budgets must be positive",
            ));
        }
        let gates: Vec<_> = gates
            .into_iter()
            .map(|(first, second, transfer)| {
                let transfer: [f64; 256] = transfer
                    .try_into()
                    .map_err(|_| PyValueError::new_err("transfer matrices require 256 entries"))?;
                for row in 0..16 {
                    for column in 0..16 {
                        let product: f64 = (0..16)
                            .map(|inner| transfer[inner * 16 + row] * transfer[inner * 16 + column])
                            .sum();
                        let expected = if row == column { 1.0 } else { 0.0 };
                        if !product.is_finite() || (product - expected).abs() > 1e-10 {
                            return Err(PyValueError::new_err(
                                "transfer matrices must be orthogonal",
                            ));
                        }
                    }
                }
                Ok((first, second, transfer))
            })
            .collect::<PyResult<_>>()?;
        py.detach(|| {
            for (first, second, transfer) in gates {
                self.state
                    .step(&self.kernels, (first, second), &transfer, budget, adapt)?;
            }
            Ok(())
        })
        .map_err(into_py)
    }

    /// Return the retained moving-frame term count.
    #[getter]
    fn term_count(&self) -> usize {
        self.state.term_count()
    }

    /// Return the accumulated normalized Hilbert-Schmidt truncation bound.
    #[getter]
    fn discarded_bound(&self) -> f64 {
        self.state.discarded_bound()
    }

    /// Evaluate a product state in Rust with laboratory XYZ Bloch vectors.
    fn product_expectation(&self, py: Python<'_>, vectors: Vec<Vec<f64>>) -> PyResult<f64> {
        let vectors: Vec<[f64; 3]> = vectors
            .into_iter()
            .map(|vector| {
                vector
                    .try_into()
                    .map_err(|_| PyValueError::new_err("Bloch vectors need three entries"))
            })
            .collect::<PyResult<_>>()?;
        py.detach(|| self.state.product_expectation(&vectors))
            .map_err(into_py)
    }

    /// Copy terms and frames to Python for explicit dense reference inspection.
    fn snapshot(&self) -> (Vec<Vec<u64>>, Vec<f64>, Vec<Vec<f64>>) {
        (
            self.state.terms().keys().cloned().collect(),
            self.state.terms().values().copied().collect(),
            self.state
                .frames()
                .iter()
                .map(|frame| frame.to_vec())
                .collect(),
        )
    }
}

fn into_py(error: Error) -> PyErr {
    match error {
        Error::Value(message) => PyValueError::new_err(message),
        other => pyo3::exceptions::PyRuntimeError::new_err(other.to_string()),
    }
}

#[pymodule]
fn _adaptive_frames_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<AdaptiveFrameState>()
}
