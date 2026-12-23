//! Interface between the engine and the algebra of a basis.

use std::any::Any;

use num_complex::Complex64;
use propaq_core::algebra::scalar::Scalar;
use propaq_core::error::Result;

/// Operations that a basis supports at one system size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Caps {
    /// A gate maps a key to itself and to the key xor the generator, with the
    /// factors of a real rotation. [`KeyAlgebra::rotation_signs`] is valid.
    pub binary_rotation: bool,
    /// Gates can have a generator phase that is not one.
    pub generator_phase: bool,
    /// [`KeyAlgebra::act`] accepts [`Action::Noise`].
    pub noise_action: bool,
    /// The basis has a keep rule.
    pub keep: bool,
    /// The basis has an integer noise key.
    pub noise_key: bool,
    /// The basis has an overlap with a computational state.
    pub overlap: bool,
    /// The basis has a weight.
    pub weight: bool,
    /// The engine can defer rotations by multiples of a quarter turn. The
    /// keys must be Hermitian operators, and binary rotations must preserve
    /// their products. The engine ignores this field in a run with noise, with
    /// a truncation limit or without `binary_rotation`.
    pub clifford_frame: bool,
}

/// Factor of one output term of an action.
#[derive(Clone)]
pub enum Factor {
    /// A number.
    Number(Complex64),
    /// An expression in the circuit parameters.
    Symbol(Scalar),
}

impl Factor {
    /// True if the factor is the number one.
    pub(crate) fn is_one(&self) -> bool {
        matches!(self, Self::Number(value) if *value == Complex64::ONE)
    }
}

/// Largest sine that counts as zero in a binary rotation.
///
/// A rotation by a multiple of pi must not create terms from roundoff.
pub(crate) const ZERO_SINE: f64 = 1e-9;

/// Angle of a gate.
#[derive(Clone)]
pub enum Angle {
    /// A fixed angle in radians.
    Number(f64),
    /// An expression in the circuit parameters.
    Symbol(Scalar),
}

impl Angle {
    /// Returns the angle, or its negative if `negative` is true.
    pub(crate) fn signed(&self, negative: bool) -> Self {
        match self {
            _ if !negative => self.clone(),
            Self::Number(angle) => Self::Number(-angle),
            Self::Symbol(angle) => Self::Symbol(-angle.clone()),
        }
    }

    /// Returns the cosine and the sine of the angle.
    pub(crate) fn cos_sin(&self) -> (Factor, Factor) {
        match self {
            Self::Number(angle) => {
                let (sin, cos) = angle.sin_cos();
                let sin = if sin.abs() < ZERO_SINE { 0.0 } else { sin };
                (
                    Factor::Number(Complex64::new(cos, 0.0)),
                    Factor::Number(Complex64::new(sin, 0.0)),
                )
            }
            Self::Symbol(angle) => (
                Factor::Symbol(angle.clone().cos()),
                Factor::Symbol(angle.clone().sin()),
            ),
        }
    }
}

/// A linear map that the engine applies to every term.
#[derive(Clone, Copy)]
pub enum Action<'a> {
    /// Heisenberg conjugation by a gate.
    Gate {
        /// Key words of the generator.
        generator: &'a [u64],
        /// Phase of the generator.
        phase: Complex64,
        /// Rotation angle.
        angle: &'a Angle,
    },
    /// The noise action of the basis.
    Noise {
        /// Strength that the noise model gives.
        strength: f64,
        /// Zero-based layer index in Heisenberg order.
        layer: u32,
    },
}

/// Storage that an algebra keeps between calls on one worker.
///
/// The engine creates an empty value. It never reads the content.
#[derive(Default)]
pub struct Scratch(pub Option<Box<dyn Any + Send>>);

/// Algebra of one basis at one system size.
///
/// A key array holds `rows * words()` words in row order. The engine calls
/// these functions from many threads at the same time. An implementation must
/// not start Rayon tasks.
///
/// The engine calls an optional function only if the related field of
/// [`Caps`] is set.
pub trait KeyAlgebra: Sync {
    /// Words in one key. The value is a power of two from 1 to 64.
    fn words(&self) -> usize;

    /// Operations that this basis supports.
    fn caps(&self) -> Caps;

    /// Writes the commutation mask of `generator`.
    ///
    /// If the function returns true, a key is unchanged exactly when
    /// `popcount(key & mask)` is even. It returns false if no mask exists.
    ///
    /// # Errors
    ///
    /// Returns an error if the compiled function fails.
    fn commutation_mask(&self, generator: &[u64], mask: &mut [u64]) -> Result<bool>;

    /// Writes the rotation sign of each key.
    ///
    /// The sign is 0 if the gate does not change the key. Otherwise it is the
    /// sign `s` in `cos(t) * P + s * sin(t) * (P ^ G)`.
    ///
    /// # Errors
    ///
    /// Returns an error if the compiled function fails.
    fn rotation_signs(&self, generator: &[u64], keys: &[u64], signs: &mut [i8]) -> Result<()>;

    /// Calls `emit(row, key, factor)` for each output term of each row.
    ///
    /// The emitted terms replace the input term. The keys must be canonical.
    ///
    /// # Errors
    ///
    /// Returns an error if the compiled function fails.
    fn act(
        &self,
        action: Action<'_>,
        keys: &[u64],
        scratch: &mut Scratch,
        emit: &mut dyn FnMut(usize, &[u64], Factor),
    ) -> Result<()>;

    /// Writes the weight of each key.
    ///
    /// # Errors
    ///
    /// Returns an error if the compiled function fails.
    fn weights(&self, keys: &[u64], out: &mut [u32]) -> Result<()>;

    /// Writes the overlap of each key with a computational state.
    ///
    /// # Errors
    ///
    /// Returns an error if the compiled function fails.
    fn overlaps(&self, state: &[u64], keys: &[u64], out: &mut [Complex64]) -> Result<()>;

    /// Replaces each key of the observable by its canonical key.
    ///
    /// # Errors
    ///
    /// Returns an error if a key is not valid in the basis.
    fn canonicalize(&self, keys: &mut [u64]) -> Result<()>;

    /// Writes the result of the keep rule for each key.
    ///
    /// # Errors
    ///
    /// Returns an error if the compiled function fails.
    fn keep(&self, keys: &[u64], out: &mut [bool]) -> Result<()>;

    /// Writes the noise key of each key.
    ///
    /// # Errors
    ///
    /// Returns an error if the compiled function fails.
    fn noise_keys(&self, keys: &[u64], out: &mut [i64]) -> Result<()>;
}
