//! Linear combinations of compiled terms and the operations on them.

use super::action::Term;
use super::scalar::Scalar;
use num_complex::Complex64;

/// Linear combination of compiled terms with coefficients of type `C`.
pub type Expansion<C, const W: usize> = Vec<(Term<W>, C)>;

/// Coefficient type of an [`Expansion`].
pub trait Factor: Clone + std::ops::AddAssign + std::ops::Mul<Output = Self> {
    /// Returns the multiplicative identity.
    fn one() -> Self;
    /// Returns true if the value is exactly zero.
    fn is_zero(&self) -> bool;
    /// Returns the complex conjugate.
    fn conjugate(self) -> Self;
}
impl Factor for Complex64 {
    fn one() -> Self {
        Self::new(1.0, 0.0)
    }
    fn is_zero(&self) -> bool {
        *self == Self::new(0.0, 0.0)
    }
    fn conjugate(self) -> Self {
        self.conj()
    }
}
impl Factor for Scalar {
    fn one() -> Self {
        Self::real(1.0)
    }
    fn is_zero(&self) -> bool {
        self.is_zero()
    }
    fn conjugate(self) -> Self {
        self.conj()
    }
}

struct Accumulator<C, F, const W: usize> {
    values: Vec<(Term<W>, C)>,
    index: Option<rustc_hash::FxHashMap<Term<W>, usize>>,
    zero: F,
}

impl<C: std::ops::AddAssign, F: Fn(&C) -> bool, const W: usize> Accumulator<C, F, W> {
    fn new(values: Vec<(Term<W>, C)>, zero: F) -> Self {
        let mut result = Self {
            values: Vec::with_capacity(values.len()),
            index: None,
            zero,
        };
        for (key, coefficient) in values {
            result.push(key, coefficient);
        }
        result
    }
    fn push(&mut self, key: Term<W>, coefficient: C) {
        if (self.zero)(&coefficient) {
            return;
        }
        if self.index.is_none() && self.values.len() >= 32 {
            self.index = Some(
                self.values
                    .iter()
                    .enumerate()
                    .map(|(i, (key, _))| (*key, i))
                    .collect(),
            );
        }
        let found = match &self.index {
            Some(index) => index.get(&key).copied(),
            None => self.values.iter().position(|(term, _)| *term == key),
        };
        if let Some(i) = found {
            self.values[i].1 += coefficient;
        } else {
            if let Some(index) = self.index.as_mut() {
                index.insert(key, self.values.len());
            }
            self.values.push((key, coefficient));
        }
    }
    fn finish(mut self) -> Vec<(Term<W>, C)> {
        self.values
            .retain(|(_, coefficient)| !(self.zero)(coefficient));
        self.values
    }
}

/// Returns the expansion that holds `value` with coefficient one.
pub fn term<C: Factor, const W: usize>(value: Term<W>) -> Expansion<C, W> {
    vec![(value, C::one())]
}
/// Multiplies every coefficient by `factor` and drops the zero terms.
pub fn scale<C: Factor, const W: usize>(factor: C, mut terms: Expansion<C, W>) -> Expansion<C, W> {
    for (_, coefficient) in &mut terms {
        *coefficient = factor.clone() * coefficient.clone();
    }
    terms.retain(|(_, c)| !c.is_zero());
    terms
}
/// Returns the sum of two expansions, with equal terms merged and zero terms
/// dropped.
pub fn add<C: Factor, const W: usize>(
    lhs: Expansion<C, W>,
    rhs: Expansion<C, W>,
) -> Expansion<C, W> {
    let mut result = Accumulator::new(lhs, C::is_zero);
    for (key, coefficient) in rhs {
        result.push(key, coefficient);
    }
    result.finish()
}
/// Returns the product of two expansions.
///
/// `multiply` gives the product of two single terms. Equal terms in the
/// result are merged and zero terms are dropped.
pub fn product<C: Factor, const W: usize>(
    lhs: Expansion<C, W>,
    rhs: Expansion<C, W>,
    multiply: impl Fn(Term<W>, Term<W>) -> Expansion<C, W>,
) -> Expansion<C, W> {
    let mut result = Accumulator::new(Vec::new(), C::is_zero);
    for (a, ca) in lhs {
        for (b, cb) in &rhs {
            for (key, coefficient) in multiply(a, *b) {
                result.push(key, ca.clone() * cb.clone() * coefficient);
            }
        }
    }
    result.finish()
}
/// Returns the adjoint of an expansion.
///
/// `dagger` gives the adjoint of one term. Each coefficient is conjugated.
/// Equal terms in the result are merged and zero terms are dropped.
pub fn adjoint<C: Factor, const W: usize>(
    terms: Expansion<C, W>,
    dagger: impl Fn(Term<W>) -> Expansion<C, W>,
) -> Expansion<C, W> {
    let mut result = Accumulator::new(Vec::new(), C::is_zero);
    for (key, coefficient) in terms {
        for (child, phase) in dagger(key) {
            result.push(child, coefficient.clone().conjugate() * phase);
        }
    }
    result.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::action::Mask;

    fn key(bits: u64) -> Term<1> {
        Term {
            bits: Mask::new([bits], 6),
            n_units: 3,
        }
    }

    #[test]
    fn addition_merges_duplicates_in_either_input_and_removes_cancellation() {
        let one = Complex64::new(1.0, 0.0);
        let lhs = vec![(key(1), one), (key(1), one)];
        let rhs = vec![(key(1), -one), (key(1), -one)];
        assert!(add(lhs, rhs).is_empty());

        let lhs = (0..40)
            .flat_map(|bits| [(key(bits), one), (key(bits), one)])
            .collect();
        let actual = add(lhs, Vec::new());
        assert_eq!(actual.len(), 40);
        for (bits, (term, coefficient)) in actual.into_iter().enumerate() {
            assert!(term == key(bits as u64));
            assert_eq!(coefficient, one + one);
        }
    }
}
