use crate::parameter::ParameterCodec;
use crate::term_io::BasisId;
use num_complex::Complex64;
use propaq_core::algebra::traits::AbstractTerm;
use propaq_core::engine::run::{hooked_runner_for, BasisAll, GateHook, HookRunner};
use propaq_core::storage::terms::TermBasis;
use pyo3::prelude::*;
use pyo3_stub_gen::{PyStubType, TypeInfo};

/// How one basis meets Python. Implemented once per basis crate.
pub trait BasisCodec: TermBasis + Sized
where
    Self::Term: AbstractTerm,
{
    /// The engine algebra, available at every dispatched width.
    type Alg: BasisAll;

    /// Name used in the "too wide" error, e.g. "qubits".
    const UNIT_NAME: &'static str;
    /// Widest unit count the engine takes (the error message shows it).
    const MAX_UNITS: usize;
    /// Bits per engine unit, for width dispatch.
    const BITS_PER_UNIT: usize = 2;
    /// What the engine calls a unit, given the term's own size.
    /// `None` means the engine cannot run that size.
    fn engine_units(n_units: usize) -> Option<usize>;

    /// Select the real f64 runner, or `None` for an unsupported width.
    fn runner_f64(bits: usize) -> Option<propaq_core::engine::run::Runner<f64>> {
        propaq_core::engine::run::runner_for::<Self::Alg, f64>(bits)
    }
    /// Select the real f32 runner, or `None` for an unsupported width.
    fn runner_f32(bits: usize) -> Option<propaq_core::engine::run::Runner<f32>> {
        propaq_core::engine::run::runner_for::<Self::Alg, f32>(bits)
    }
    /// Select the complex f64 runner, or `None` for an unsupported width.
    fn runner_c64(bits: usize) -> Option<propaq_core::engine::run::Runner<Complex64>> {
        propaq_core::engine::run::runner_for::<Self::Alg, Complex64>(bits)
    }

    /// Select a hooked runner for a supported key width.
    fn hooked_runner<C, H>(bits: usize) -> Option<HookRunner<C, H>>
    where
        C: propaq_core::algebra::coeff::CoeffRepr,
        H: GateHook<C>,
    {
        hooked_runner_for::<Self::Alg, C, H>(bits)
    }

    /// Number of bits needed to label a computational state.
    fn state_bits(n_units: usize) -> usize {
        n_units
    }

    /// Reads one term from a Python object.
    fn extract_term(obj: &Bound<'_, PyAny>) -> PyResult<Self::Term>;
    /// A term as raw words in the engine layout.
    fn to_words(term: &Self::Term) -> Vec<u64>;
    /// Which basis term files of this codec belong to (term file format v2).
    ///
    /// The default is the kind of `Alg`, no IR hash, `BITS_PER_UNIT` bits.
    /// A built-in basis must return its own kind (Pauli or Majorana) and a
    /// zero hash, also when `Alg` is a traced program. A traced copy of the
    /// built-in program maps to the built-in id through `BasisId::normalized`.
    fn file_identity() -> BasisId {
        BasisId::new(
            <Self::Alg as propaq_core::algebra::basis::Basis<1>>::KIND,
            Self::BITS_PER_UNIT,
        )
    }
    /// The term size (`system_size`) of a term that has `n_units` engine units.
    /// This is the inverse of `engine_units`. The default tries `n_units`, then
    /// `2 * n_units` for Majorana, where modes equal twice the site count.
    fn size_of_units(n_units: usize) -> Option<usize> {
        [n_units, 2 * n_units]
            .into_iter()
            .find(|&s| Self::engine_units(s) == Some(n_units))
    }
    /// A term from raw engine words.
    fn from_words(words: &[u64], n_units: usize) -> Self::Term;
}

// ------------------------------------------------------------ coefficients

/// A coefficient type a `TermSum` can store, seen from the Python boundary.
pub trait StoreCoeff: ParameterCodec {
    /// True if the type holds a complex value.
    const IS_COMPLEX: bool;
    /// The value as a complex number.
    fn to_complex(&self) -> Complex64;
    /// A coefficient from a complex number. Real types keep the real part.
    fn from_complex(z: Complex64) -> Self;
}

impl StoreCoeff for f64 {
    const IS_COMPLEX: bool = false;
    fn to_complex(&self) -> Complex64 {
        Complex64::new(*self, 0.0)
    }
    fn from_complex(z: Complex64) -> Self {
        z.re
    }
}

impl StoreCoeff for f32 {
    const IS_COMPLEX: bool = false;
    fn to_complex(&self) -> Complex64 {
        Complex64::new(f64::from(*self), 0.0)
    }
    fn from_complex(z: Complex64) -> Self {
        z.re as f32
    }
}

impl StoreCoeff for Complex64 {
    const IS_COMPLEX: bool = true;
    fn to_complex(&self) -> Complex64 {
        *self
    }
    fn from_complex(z: Complex64) -> Self {
        z
    }
}

/// The Python type of a term sum's coefficients, either `f64` or `Cx`.
pub trait PyCoeff:
    Copy + Send + 'static + for<'a, 'py> FromPyObject<'a, 'py> + for<'py> IntoPyObject<'py> + PyStubType
{
    /// True if the module stores complex coefficients.
    const COMPLEX: bool;
    /// Widen a Python-facing coefficient to its complex representation.
    fn py_to_complex(self) -> Complex64;
    /// Convert a complex value. Real implementations keep its real part.
    fn py_from_complex(z: Complex64) -> Self;
}

impl PyCoeff for f64 {
    const COMPLEX: bool = false;
    /// Widen a Python-facing coefficient to its complex representation.
    fn py_to_complex(self) -> Complex64 {
        Complex64::new(self, 0.0)
    }
    /// Convert a complex value. Real implementations keep its real part.
    fn py_from_complex(z: Complex64) -> Self {
        z.re
    }
}

/// A complex coefficient as a Python `complex`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cx(pub Complex64);

impl<'a, 'py> FromPyObject<'a, 'py> for Cx {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        obj.extract::<Complex64>().map(Cx)
    }
}

impl<'py> IntoPyObject<'py> for Cx {
    type Target = pyo3::types::PyComplex;
    type Output = Bound<'py, pyo3::types::PyComplex>;
    type Error = std::convert::Infallible;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        self.0.into_pyobject(py)
    }
}

impl PyStubType for Cx {
    fn type_output() -> TypeInfo {
        TypeInfo::builtin("complex")
    }
    fn type_input() -> TypeInfo {
        TypeInfo::builtin("complex")
    }
}

impl PyCoeff for Cx {
    const COMPLEX: bool = true;
    /// Widen a Python-facing coefficient to its complex representation.
    fn py_to_complex(self) -> Complex64 {
        self.0
    }
    /// Convert a complex value. Real implementations keep its real part.
    fn py_from_complex(z: Complex64) -> Self {
        Cx(z)
    }
}
