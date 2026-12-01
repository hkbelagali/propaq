use super::action::Term;
use super::scalar::Scalar;
use num_complex::Complex64;

pub type Expansion<C, const W: usize> = Vec<(Term<W>, C)>;
pub trait Factor: Clone + std::ops::AddAssign + std::ops::Mul<Output = Self> {
    fn one() -> Self;
    fn is_zero(&self) -> bool;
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
        Self {
            values,
            index: None,
            zero,
        }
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

pub fn term<C: Factor, const W: usize>(value: Term<W>) -> Expansion<C, W> {
    vec![(value, C::one())]
}
pub fn scale<C: Factor, const W: usize>(factor: C, mut terms: Expansion<C, W>) -> Expansion<C, W> {
    for (_, coefficient) in &mut terms {
        *coefficient = factor.clone() * coefficient.clone();
    }
    terms.retain(|(_, c)| !c.is_zero());
    terms
}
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
