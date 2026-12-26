//! Coefficient types.

use num_complex::Complex64;
use propaq_core::error::{Error, Result};

use crate::algebra::Factor;

/// Largest imaginary part of a factor that a real coefficient type ignores,
/// relative to the larger of 1 and the real part.
const REAL_FACTOR_TOLERANCE: f64 = 1e-12;

/// Coefficient of a term.
///
/// The crate implements the trait for `f64`, `f32` and [`Complex64`].
pub trait Coeff: Clone + Send + Sync + 'static {
    /// Factor in the form that multiplies this type.
    type Multiplier: Clone + Send + Sync;

    /// True if the type holds numbers. Compiled truncation predicates need
    /// numbers.
    const NUMERIC: bool;

    /// Returns zero.
    fn zero() -> Self;

    /// Converts a factor once, before the engine uses it for many terms.
    ///
    /// # Errors
    ///
    /// Returns an error if the type cannot represent the factor.
    fn multiplier(factor: &Factor) -> Result<Self::Multiplier>;

    /// Returns `self * factor`, or `-self * factor` if `negative` is true.
    fn times(&self, factor: &Self::Multiplier, negative: bool) -> Self;

    /// Adds `other` to the coefficient.
    fn add_assign(&mut self, other: Self);

    /// Multiplies the coefficient by a real number.
    fn scale(&mut self, factor: f64);

    /// Magnitude that the coefficient limit reads.
    fn magnitude(&self) -> f64;

    /// True if the coefficient is exactly zero.
    fn is_zero(&self) -> bool;

    /// Value of the coefficient, or `None` for a symbolic type.
    fn numeric(&self) -> Option<Complex64>;
}

fn number(factor: &Factor) -> Result<Complex64> {
    match factor {
        Factor::Number(value) => Ok(*value),
        Factor::Symbol(value) => value.value().ok_or_else(|| {
            Error::Value("a symbolic angle requires a symbolic coefficient type".into())
        }),
    }
}

macro_rules! real_coeff {
    ($type:ty) => {
        impl Coeff for $type {
            type Multiplier = $type;
            const NUMERIC: bool = true;

            fn zero() -> Self {
                0.0
            }
            fn multiplier(factor: &Factor) -> Result<$type> {
                let value = number(factor)?;
                if value.im.abs() > REAL_FACTOR_TOLERANCE * value.re.abs().max(1.0) {
                    return Err(Error::Runtime(
                        "complex propagation coefficients require complex128 storage".into(),
                    ));
                }
                Ok(value.re as $type)
            }
            #[inline]
            fn times(&self, factor: &$type, negative: bool) -> Self {
                let value = self * factor;
                if negative {
                    -value
                } else {
                    value
                }
            }
            #[inline]
            fn add_assign(&mut self, other: Self) {
                *self += other;
            }
            #[inline]
            fn scale(&mut self, factor: f64) {
                *self = (f64::from(*self) * factor) as $type;
            }
            #[inline]
            fn magnitude(&self) -> f64 {
                f64::from(self.abs())
            }
            #[inline]
            fn is_zero(&self) -> bool {
                *self == 0.0
            }
            fn numeric(&self) -> Option<Complex64> {
                Some(Complex64::new(f64::from(*self), 0.0))
            }
        }
    };
}
real_coeff!(f64);
real_coeff!(f32);

impl Coeff for Complex64 {
    type Multiplier = Complex64;
    const NUMERIC: bool = true;

    fn zero() -> Self {
        Complex64::ZERO
    }
    fn multiplier(factor: &Factor) -> Result<Complex64> {
        number(factor)
    }
    #[inline]
    fn times(&self, factor: &Complex64, negative: bool) -> Self {
        let value = self * factor;
        if negative {
            -value
        } else {
            value
        }
    }
    #[inline]
    fn add_assign(&mut self, other: Self) {
        *self += other;
    }
    #[inline]
    fn scale(&mut self, factor: f64) {
        *self *= factor;
    }
    #[inline]
    fn magnitude(&self) -> f64 {
        self.norm()
    }
    #[inline]
    fn is_zero(&self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }
    fn numeric(&self) -> Option<Complex64> {
        Some(*self)
    }
}
