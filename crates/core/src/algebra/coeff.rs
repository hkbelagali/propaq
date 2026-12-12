//!
//! Coefficient representation trait and implementations for basis strings.
//! A generic trait `CoeffRepr` represents numerical coefficients of varying
//! precisions, as well as symbolic coefficients. Many functions are
//! inlined to invoke zero-cost abstractions for performance.
//!

use num_complex::Complex64;

/// Coefficient of a term in a term sum.
///
/// `Default` must be the additive identity, zero.
pub trait CoeffRepr: Clone + Send + Sync + Default + 'static {
    /// True if the type can hold complex values.
    const SUPPORTS_COMPLEX: bool = false;
    /// True if gates with this coefficient type use the symbolic action of a
    /// compiled basis.
    const SYMBOLIC_ACTION: bool = false;
    /// Gate parameters use `f64` angles in numerical mode and
    /// `u32` (parameter index) for surrogate mode.
    type GateParam: Clone + Send + Sync;

    /// The additive identity matches `Default::default()` by convention.
    #[inline]
    fn zero() -> Self {
        Default::default()
    }

    /// Returns true if the magnitude is greater than zero.
    #[inline]
    fn is_nonzero(&self) -> bool {
        self.magnitude() > 0.0
    }

    /// Convert a real coefficient into this internal representation.
    /// For `f64`, this just returns itself, and for
    /// `SymbolicCoeff`,  this wraps it in a monomial's scalar field.
    fn from_real(c: f64) -> Self;

    /// The additive merge uses `self += other`. Duplicate terms fold into
    /// the same store row.
    fn add_assign(&mut self, other: Self);

    /// Apply a non-commuting rotation.
    ///
    /// Modifies `self` in-place for the cos branch and returns a new value for
    /// the sin branch. `phase` contains the product phase from `Basis::product`.
    fn apply_rotation(&mut self, param: &Self::GateParam, phase: Complex64) -> Self;

    /// `(sin(theta), cos(theta))` for this gate. This avoids recomputing
    /// the same trig functions for every term in the pool.
    /// Returns `None` if the representation does not support this optimization,
    /// which is the default behavior.
    #[inline]
    fn rotation_factors(_param: &Self::GateParam) -> Option<(f64, f64)> {
        None
    }

    /// The magnitude the sine branch will carry, without forming it.
    #[inline]
    fn sin_branch_magnitude(&self, _sin: f64) -> f64 {
        f64::INFINITY
    }

    /// Apply a rotation with memoized trig factors.
    #[inline]
    fn apply_rotation_with(
        &mut self,
        param: &Self::GateParam,
        _factors: Option<(f64, f64)>,
        phase: Complex64,
    ) -> Self {
        self.apply_rotation(param, phase)
    }

    /// Multiply all scalar components by a real noise damping factor.
    fn scale_real(&mut self, factor: f64);

    /// Returns true if the coefficient survives a magnitude cutoff of
    /// `cutoff`. The default keeps every coefficient.
    #[inline]
    fn passes_coeff_cutoff(&self, _cutoff: f64) -> bool {
        true
    }

    /// The coefficient's absolute value.
    #[inline]
    fn magnitude(&self) -> f64 {
        0.0
    }

    /// Widen this coefficient to its real f64 value
    #[inline]
    fn to_f64(&self) -> f64 {
        self.magnitude()
    }

    /// Returns the coefficient as a complex number.
    fn complex_value(&self) -> Complex64 {
        Complex64::new(self.to_f64(), 0.0)
    }

    /// Whether or not we can use the Clifford fast path.
    #[inline]
    fn is_clifford_param(_param: &Self::GateParam, _eps: f64) -> bool {
        false
    }

    /// Returns `cos(theta)` if `|sin(theta)|` is below `eps`, so that the gate
    /// only scales the anticommuting terms. The default returns `None`.
    #[inline]
    fn phase_only_scale(_param: &Self::GateParam, _eps: f64) -> Option<f64> {
        None
    }

    /// Returns the sign factor of the sine branch for a Clifford angle, if
    /// the type supports Clifford deferral. The default returns `None`.
    #[inline]
    fn clifford_branch_sign(_param: &Self::GateParam, _phase: Complex64) -> Option<f64> {
        None
    }

    /// The rotation angle as a real number, when the parameter is one.
    /// General actions read it to prepare a gate.
    #[inline]
    fn real_angle(_param: &Self::GateParam) -> Option<f64> {
        None
    }

    /// `self * z`. Real representations require a real factor.
    ///
    /// # Panics
    ///
    /// The default implementation always panics. Types that can hold complex
    /// values override it.
    #[inline]
    fn scaled_complex(&self, _z: Complex64) -> Self {
        unimplemented!("this coefficient type cannot hold complex values")
    }

    /// The rotation angle as a symbolic scalar.
    ///
    /// # Panics
    ///
    /// The default implementation always panics. Types with
    /// `SYMBOLIC_ACTION` set override it.
    fn symbolic_angle(_param: &Self::GateParam) -> crate::algebra::scalar::Scalar {
        unreachable!("this coefficient type has no symbolic angle")
    }

    /// `self` times a symbolic scalar.
    ///
    /// # Panics
    ///
    /// The default implementation always panics. Types with
    /// `SYMBOLIC_ACTION` set override it.
    fn scaled_symbolic(&self, _factor: crate::algebra::scalar::Scalar) -> Self {
        unreachable!("this coefficient type has no symbolic factors")
    }
}

/// Implementation for the numerical coefficient representation.
impl CoeffRepr for f64 {
    type GateParam = f64;

    #[inline]
    fn from_real(c: f64) -> Self {
        c
    }

    #[inline]
    fn scaled_complex(&self, z: Complex64) -> Self {
        assert_eq!(z.im, 0.0, "a real coefficient requires a real factor");
        *self * z.re
    }

    #[inline]
    fn add_assign(&mut self, other: Self) {
        *self += other;
    }

    #[inline]
    fn apply_rotation(&mut self, angle: &f64, phase: Complex64) -> Self {
        let (sin_t, cos_t) = angle.sin_cos();
        debug_assert!(
            phase.re.abs() < 1e-9,
            "rotation phase must be +- i for real coefficients"
        );
        let sin_branch = *self * sin_t * (-phase.im);
        *self *= cos_t;
        sin_branch
    }

    #[inline]
    fn rotation_factors(param: &f64) -> Option<(f64, f64)> {
        Some(param.sin_cos())
    }

    #[inline]
    fn sin_branch_magnitude(&self, sin: f64) -> f64 {
        (*self * sin).abs()
    }

    #[inline]
    fn apply_rotation_with(
        &mut self,
        param: &f64,
        factors: Option<(f64, f64)>,
        phase: Complex64,
    ) -> Self {
        let (sin_t, cos_t) = match factors {
            Some(f) => f,
            None => param.sin_cos(),
        };
        debug_assert!(
            phase.re.abs() < 1e-9,
            "rotation phase must be +- i for real coefficients"
        );
        let sin_branch = *self * sin_t * (-phase.im);
        *self *= cos_t;
        sin_branch
    }

    #[inline]
    fn scale_real(&mut self, factor: f64) {
        *self *= factor;
    }

    #[inline]
    fn real_angle(angle: &f64) -> Option<f64> {
        Some(*angle)
    }

    #[inline]
    fn passes_coeff_cutoff(&self, cutoff: f64) -> bool {
        self.abs() >= cutoff
    }

    #[inline]
    fn magnitude(&self) -> f64 {
        self.abs()
    }

    #[inline]
    fn to_f64(&self) -> f64 {
        *self
    }

    #[inline]
    fn is_clifford_param(angle: &f64, eps: f64) -> bool {
        angle.cos().abs() < eps
    }

    #[inline]
    fn phase_only_scale(angle: &f64, eps: f64) -> Option<f64> {
        let (sin_t, cos_t) = angle.sin_cos();
        (sin_t.abs() < eps).then_some(cos_t)
    }

    #[inline]
    fn clifford_branch_sign(angle: &f64, phase: Complex64) -> Option<f64> {
        Some(angle.sin() * (-phase.im))
    }
}

/// Single-precision numerical coefficient.
///
/// The `as f32` casts in this implementation round to single precision on
/// purpose. This is the documented behavior of `float32` storage.
impl CoeffRepr for f32 {
    type GateParam = f64;

    #[inline]
    fn real_angle(angle: &f64) -> Option<f64> {
        Some(*angle)
    }

    #[inline]
    fn from_real(c: f64) -> Self {
        c as f32
    }

    #[inline]
    fn scaled_complex(&self, z: Complex64) -> Self {
        assert_eq!(z.im, 0.0, "a real coefficient requires a real factor");
        *self * z.re as f32
    }

    #[inline]
    fn add_assign(&mut self, other: Self) {
        *self += other;
    }

    #[inline]
    fn apply_rotation(&mut self, angle: &f64, phase: Complex64) -> Self {
        let (sin_t, cos_t) = angle.sin_cos();
        debug_assert!(
            phase.re.abs() < 1e-9,
            "rotation phase must be +- i for real coefficients"
        );
        let sin_branch = *self * (sin_t as f32) * (-phase.im as f32);
        *self *= cos_t as f32;
        sin_branch
    }

    #[inline]
    fn rotation_factors(param: &f64) -> Option<(f64, f64)> {
        Some(param.sin_cos())
    }

    #[inline]
    fn sin_branch_magnitude(&self, sin: f64) -> f64 {
        // Narrowed and multiplied exactly where the branch is, then widened.
        ((*self * (sin as f32)) as f64).abs()
    }

    #[inline]
    fn apply_rotation_with(
        &mut self,
        param: &f64,
        factors: Option<(f64, f64)>,
        phase: Complex64,
    ) -> Self {
        let (sin_t, cos_t) = match factors {
            Some(f) => f,
            None => param.sin_cos(),
        };
        debug_assert!(
            phase.re.abs() < 1e-9,
            "rotation phase must be +- i for real coefficients"
        );
        // Narrowed exactly where `apply_rotation` narrows, so the two paths
        // round identically and the precheck stays exact.
        let sin_branch = *self * (sin_t as f32) * (-phase.im as f32);
        *self *= cos_t as f32;
        sin_branch
    }

    #[inline]
    fn scale_real(&mut self, factor: f64) {
        *self *= factor as f32;
    }

    #[inline]
    fn passes_coeff_cutoff(&self, cutoff: f64) -> bool {
        (*self as f64).abs() >= cutoff
    }

    #[inline]
    fn magnitude(&self) -> f64 {
        (*self as f64).abs()
    }

    #[inline]
    fn to_f64(&self) -> f64 {
        *self as f64
    }

    #[inline]
    fn is_clifford_param(angle: &f64, eps: f64) -> bool {
        angle.cos().abs() < eps
    }

    #[inline]
    fn phase_only_scale(angle: &f64, eps: f64) -> Option<f64> {
        let (sin_t, cos_t) = angle.sin_cos();
        (sin_t.abs() < eps).then_some(cos_t)
    }

    #[inline]
    fn clifford_branch_sign(angle: &f64, phase: Complex64) -> Option<f64> {
        Some(angle.sin() * (-phase.im))
    }
}

/// Complex coefficient, for bases with complex phases or more than two branches.
/// For a +-1 basis it rotates exactly like `f64`, with a complex value.
impl CoeffRepr for Complex64 {
    const SUPPORTS_COMPLEX: bool = true;
    type GateParam = f64;

    #[inline]
    fn from_real(c: f64) -> Self {
        Complex64::new(c, 0.0)
    }

    #[inline]
    fn is_nonzero(&self) -> bool {
        if self.re.is_nan() || self.im.is_nan() {
            self.norm() > 0.0
        } else {
            self.re != 0.0 || self.im != 0.0
        }
    }

    #[inline]
    fn add_assign(&mut self, other: Self) {
        *self += other;
    }

    #[inline]
    fn apply_rotation(&mut self, angle: &f64, phase: Complex64) -> Self {
        self.apply_rotation_with(angle, None, phase)
    }

    #[inline]
    fn apply_rotation_with(
        &mut self,
        angle: &f64,
        factors: Option<(f64, f64)>,
        phase: Complex64,
    ) -> Self {
        let (sin_t, cos_t) = factors.unwrap_or_else(|| angle.sin_cos());
        let sin_branch = *self * (sin_t * -phase.im);
        *self *= cos_t;
        sin_branch
    }

    #[inline]
    fn rotation_factors(param: &f64) -> Option<(f64, f64)> {
        Some(param.sin_cos())
    }

    #[inline]
    fn sin_branch_magnitude(&self, sin: f64) -> f64 {
        self.norm() * sin.abs()
    }

    #[inline]
    fn scale_real(&mut self, factor: f64) {
        *self *= factor;
    }

    #[inline]
    fn passes_coeff_cutoff(&self, cutoff: f64) -> bool {
        self.norm() >= cutoff
    }

    #[inline]
    fn magnitude(&self) -> f64 {
        self.norm()
    }

    /// The real part. The imaginary part is dropped.
    #[inline]
    fn to_f64(&self) -> f64 {
        self.re
    }

    fn complex_value(&self) -> Complex64 {
        *self
    }

    #[inline]
    fn real_angle(angle: &f64) -> Option<f64> {
        Some(*angle)
    }

    #[inline]
    fn is_clifford_param(angle: &f64, eps: f64) -> bool {
        angle.cos().abs() < eps
    }

    #[inline]
    fn phase_only_scale(angle: &f64, eps: f64) -> Option<f64> {
        let (sin, cos) = angle.sin_cos();
        (sin.abs() < eps).then_some(cos)
    }

    #[inline]
    fn clifford_branch_sign(angle: &f64, phase: Complex64) -> Option<f64> {
        Some(angle.sin() * -phase.im)
    }

    #[inline]
    fn scaled_complex(&self, z: Complex64) -> Self {
        *self * z
    }
}

#[cfg(test)]
#[path = "../../tests/unit/algebra/coeff.rs"]
mod tests;
