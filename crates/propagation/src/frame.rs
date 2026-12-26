//! Deferred Clifford rotations.
//!
//! A rotation by a multiple of a quarter turn maps each key to one key. The
//! engine can keep such rotations in a list and leave the terms unchanged. Let
//! `D` be the product of the deferred rotations, in execution order. The
//! physical operator is `D(S)` for the stored operator `S`. A later rotation
//! with the generator `G` then acts on `S` with the generator `D^-1(G)`.
//!
//! The basis gives the sign of each step through
//! [`KeyAlgebra::rotation_signs`], so the list needs no phase table. This
//! commutation of Clifford rotations and other rotations is a known method in
//! circuit compilation (Litinski, Quantum 3, 128, 2019).

use std::f64::consts::FRAC_PI_2;

use propaq_core::error::Result;

use crate::algebra::{Angle, KeyAlgebra, ZERO_SINE};

/// Largest number of deferred rotations. A longer list would make each later
/// generator expensive.
const CAPACITY: usize = 1024;

/// Largest cosine that counts as zero in the frame.
const ZERO_COSINE: f64 = 1e-12;

/// Rotation by one, two or three quarter turns.
struct Turn<const W: usize> {
    generator: [u64; W],
    quarters: u8,
}

/// List of deferred rotations in execution order.
pub(crate) struct Frame<const W: usize>(Vec<Turn<W>>);

/// Returns the number of quarter turns, modulo four, of a Clifford angle.
pub(crate) fn quarter_turns(angle: &Angle) -> Option<u8> {
    let Angle::Number(angle) = angle else {
        return None;
    };
    let (sin, cos) = angle.sin_cos();
    // The comparison is false for an angle that is not finite.
    if sin.abs() < ZERO_SINE || cos.abs() < ZERO_COSINE {
        // The remainder is close to 0, 1, 2, 3 or 4.
        Some((angle / FRAC_PI_2).rem_euclid(4.0).round() as u8 % 4)
    } else {
        None
    }
}

impl<const W: usize> Turn<W> {
    /// Applies the rotation, or its inverse, to one key with a known sign.
    /// Returns true if the coefficient changes its sign.
    fn apply(&self, key: &mut [u64; W], sign: i8, inverse: bool) -> bool {
        if sign == 0 {
            return false;
        }
        if self.quarters == 2 {
            return true;
        }
        for (word, other) in key.iter_mut().zip(&self.generator) {
            *word ^= other;
        }
        // The sine is 1 for one quarter turn and -1 for three.
        (sign < 0) ^ (self.quarters == 3) ^ inverse
    }
}

impl<const W: usize> Frame<W> {
    pub(crate) fn new() -> Self {
        Self(Vec::new())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn is_full(&self) -> bool {
        self.0.len() >= CAPACITY
    }

    pub(crate) fn defer(&mut self, generator: [u64; W], quarters: u8) {
        if quarters != 0 {
            self.0.push(Turn {
                generator,
                quarters,
            });
        }
    }

    /// Returns the generator that acts on the stored terms, and true if its
    /// sign is negative.
    pub(crate) fn pull(
        &self,
        algebra: &dyn KeyAlgebra,
        mut generator: [u64; W],
    ) -> Result<([u64; W], bool)> {
        let mut negative = false;
        for turn in self.0.iter().rev() {
            let mut sign = [0];
            algebra.rotation_signs(&turn.generator, &generator, &mut sign)?;
            negative ^= turn.apply(&mut generator, sign[0], true);
        }
        Ok((generator, negative))
    }

    /// Changes stored keys to physical keys. Writes true for each coefficient
    /// that changes its sign.
    pub(crate) fn push(
        &self,
        algebra: &dyn KeyAlgebra,
        keys: &mut [[u64; W]],
        negative: &mut [bool],
    ) -> Result<()> {
        negative.fill(false);
        let mut signs = vec![0; keys.len()];
        for turn in &self.0 {
            algebra.rotation_signs(&turn.generator, keys.as_flattened(), &mut signs)?;
            for ((key, sign), negative) in keys.iter_mut().zip(&signs).zip(negative.iter_mut()) {
                *negative ^= turn.apply(key, *sign, false);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarter_turns_need_a_multiple_of_a_right_angle() {
        for (turns, expected) in [
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 3),
            (4, 0),
            (-1, 3),
            (-6, 2),
            (401, 1),
        ] {
            let angle = Angle::Number(f64::from(turns) * FRAC_PI_2);
            assert_eq!(quarter_turns(&angle), Some(expected));
        }
        assert_eq!(quarter_turns(&Angle::Number(-1e-12)), Some(0));
        assert_eq!(quarter_turns(&Angle::Number(0.3)), None);
        assert_eq!(quarter_turns(&Angle::Number(f64::NAN)), None);
    }
}
