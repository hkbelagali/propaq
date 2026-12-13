//! Python extension module `propaq._rust_core`.
//!
//! The module exports the native classes and functions of `propaq-python`
//! through PyO3. The `stub_gen` binary writes the type stub for the module.

use pyo3::prelude::*;
use pyo3_stub_gen::{derive::gen_stub_pyfunction, Result as StubResult, StubInfo};
use std::collections::HashSet;

use propaq_python::builtin::majorana::{MajoranaMonomial, MajoranaTermStreamer, MajoranaTermSum};
use propaq_python::builtin::pauli::{PauliString, PauliTermStreamer, PauliTermSum};
use propaq_python::hybrid::{hybrid_expectation, hybrid_expectation_raw};
use propaq_python::raw_basis::RawKey;
use propaq_python::surrogate::general::ActionModel;
use propaq_python::surrogate::FrequencyTruncationPolicy;
use propaq_python::truncators::{
    CoefficientTruncator, FrequencyTruncator, Simplify, TermBudget, WeightTruncator,
};
use propaq_python::{
    CompiledBasis, CompiledNoisePolicy, CompiledTruncationPolicy, GateNoiseModel, KeyedNoiseModel,
    Logger, PropagationResult, RuntimePropagator, RuntimeTermStreamer, RuntimeTermSum,
    TruncationPolicy, UniformNoiseModel,
};

/// Report whether the native extension is available.
///
/// Returns:
///     Always True. The function exists only in the compiled module.
#[gen_stub_pyfunction(module = "propaq._rust_core")]
#[pyfunction]
fn rust_available() -> bool {
    true
}

#[pymodule]
fn _rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rust_available, m)?)?;
    m.add_class::<MajoranaMonomial>()?;
    m.add_class::<PauliString>()?;
    m.add_class::<RawKey>()?;
    m.add_class::<CompiledBasis>()?;
    m.add_class::<RuntimeTermSum>()?;
    m.add_class::<RuntimeTermStreamer>()?;
    m.add_class::<RuntimePropagator>()?;
    m.add_function(wrap_pyfunction!(
        propaq_python::compiled::compiled_runtime_abi,
        m
    )?)?;
    m.add_class::<MajoranaTermSum>()?;
    m.add_class::<MajoranaTermStreamer>()?;
    m.add_class::<PauliTermSum>()?;
    m.add_class::<PauliTermStreamer>()?;
    m.add_class::<TruncationPolicy>()?;
    m.add_class::<UniformNoiseModel>()?;
    m.add_class::<GateNoiseModel>()?;
    m.add_class::<KeyedNoiseModel>()?;
    m.add_class::<CompiledNoisePolicy>()?;
    m.add_class::<PropagationResult>()?;
    m.add_class::<Logger>()?;
    m.add_class::<FrequencyTruncationPolicy>()?;
    m.add_class::<FrequencyTruncator>()?;
    m.add_class::<CoefficientTruncator>()?;
    m.add_class::<WeightTruncator>()?;
    m.add_class::<TermBudget>()?;
    m.add_class::<CompiledTruncationPolicy>()?;
    m.add_class::<Simplify>()?;
    m.add_class::<ActionModel>()?;
    m.add_function(wrap_pyfunction!(hybrid_expectation, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_expectation_raw, m)?)?;
    Ok(())
}

/// Collects the type stub information for the module.
///
/// The function drops classes that the module does not export under the same name.
pub fn stub_info() -> StubResult<StubInfo> {
    let manifest_dir: &std::path::Path = env!("CARGO_MANIFEST_DIR").as_ref();
    let mut stub = StubInfo::from_pyproject_toml(manifest_dir.join("../../pyproject.toml"))?;
    Python::initialize();
    let exported = Python::attach(|py| -> PyResult<HashSet<String>> {
        let module = pyo3::wrap_pymodule!(crate::_rust_core)(py);
        let names: Vec<String> = module.bind(py).dict().keys().extract()?;
        Ok(names.into_iter().collect())
    })?;
    if let Some(module) = stub.modules.get_mut("propaq._rust_core") {
        module
            .class
            .retain(|_, class| exported.contains(class.name));
    }
    Ok(stub)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_stubs_include_compiled_runtime_classes() {
        let stub = stub_info().unwrap();
        let module = &stub.modules["propaq._rust_core"];
        let names: HashSet<_> = module.class.values().map(|class| class.name).collect();
        assert_eq!(names.len(), module.class.len());
        assert!(names.contains("CompiledBasis"));
        assert!(names.contains("CompiledNoisePolicy"));
        assert!(names.contains("CompiledTruncationPolicy"));
        assert!(names.contains("RuntimePropagator"));
        assert!(names.contains("RuntimeTermSum"));
        assert!(names.contains("RuntimeTermStreamer"));
        assert!(names.contains("SurrogateModel"));
        assert!(names.contains("Term"));
        assert!(!names.contains("PauliSurrogateModel"));
        assert!(!names.contains("MajoranaSurrogateModel"));
    }
}
