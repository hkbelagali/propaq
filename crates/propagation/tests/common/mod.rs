//! A Pauli algebra and a dictionary model that follows the behavior rules.
#![allow(dead_code)]

use std::collections::BTreeMap;

use num_complex::Complex64;
use propaq_core::error::Result;
use propaq_propagation::{Action, Angle, Caps, Factor, Gate, KeyAlgebra, Scratch};

const X_BITS: u64 = 0x5555_5555_5555_5555;

/// Pauli strings with x at bit `2q` and z at bit `2q + 1`.
pub struct Pauli {
    pub words: usize,
    /// Report a commutation mask.
    pub mask: bool,
    /// Report binary rotations. Otherwise the engine uses the general action.
    pub binary: bool,
    /// Keep only the terms with an even number of set bits.
    pub keep_even: bool,
    /// Permit the Clifford frame.
    pub frame: bool,
    /// Permit generators with a phase.
    pub phases: bool,
}

impl Pauli {
    pub fn new(words: usize) -> Self {
        Self {
            words,
            mask: true,
            binary: true,
            keep_even: false,
            frame: false,
            phases: false,
        }
    }

    /// Returns the sign of `i G P` relative to the string `G ^ P`, or 0 if the
    /// strings commute.
    fn sign(generator: &[u64], key: &[u64]) -> i8 {
        let (mut odd, mut twos) = (0, 0);
        for (g, p) in generator.iter().zip(key) {
            let (x1, z1, x2, z2) = (g & X_BITS, g >> 1 & X_BITS, p & X_BITS, p >> 1 & X_BITS);
            let anti = (x1 & z2) ^ (z1 & x2);
            odd += anti.count_ones();
            twos += ((x1 ^ x2 ^ z1 ^ z2 ^ (x1 & z2)) & anti).count_ones();
        }
        // The product is `i^(odd + 2 * twos)` times the string.
        match (odd + 2 * twos + 1) % 4 {
            0 => 1,
            2 => -1,
            _ => 0,
        }
    }
}

pub fn weight(key: &[u64]) -> u32 {
    key.iter()
        .map(|w| ((w | w >> 1) & X_BITS).count_ones())
        .sum()
}

impl KeyAlgebra for Pauli {
    fn words(&self) -> usize {
        self.words
    }
    fn caps(&self) -> Caps {
        Caps {
            binary_rotation: self.binary,
            generator_phase: self.phases,
            noise_action: true,
            keep: self.keep_even,
            noise_key: true,
            overlap: true,
            weight: true,
            clifford_frame: self.frame,
        }
    }
    fn commutation_mask(&self, generator: &[u64], mask: &mut [u64]) -> Result<bool> {
        for (mask, g) in mask.iter_mut().zip(generator) {
            *mask = (g & X_BITS) << 1 | (g >> 1 & X_BITS);
        }
        Ok(self.mask)
    }
    fn rotation_signs(&self, generator: &[u64], keys: &[u64], signs: &mut [i8]) -> Result<()> {
        for (key, sign) in keys.chunks_exact(self.words).zip(signs) {
            *sign = Self::sign(generator, key);
        }
        Ok(())
    }
    fn act(
        &self,
        action: Action<'_>,
        keys: &[u64],
        _scratch: &mut Scratch,
        emit: &mut dyn FnMut(usize, &[u64], Factor),
    ) -> Result<()> {
        let number = |re, im| Factor::Number(Complex64::new(re, im));
        for (row, key) in keys.chunks_exact(self.words).enumerate() {
            match action {
                Action::Gate {
                    generator,
                    phase,
                    angle,
                } => {
                    let sign = f64::from(Self::sign(generator, key));
                    let Angle::Number(angle) = angle else {
                        unreachable!("the tests use numbers in this action")
                    };
                    if sign == 0.0 {
                        emit(row, key, number(1.0, 0.0));
                        continue;
                    }
                    let other: Vec<u64> = key.iter().zip(generator).map(|(a, b)| a ^ b).collect();
                    emit(row, key, number(angle.cos(), 0.0));
                    // The rule for a rotation by a multiple of pi.
                    let sin = if angle.sin().abs() < 1e-9 {
                        0.0
                    } else {
                        angle.sin()
                    };
                    emit(row, &other, Factor::Number(phase * sign * sin));
                }
                // An artificial map with three outputs and complex factors.
                Action::Noise { strength, .. } => {
                    let mut shifted = key.to_vec();
                    shifted[0] = (shifted[0] & !0xff) | (shifted[0].wrapping_add(3) & 0xff);
                    let mut flipped = key.to_vec();
                    flipped[self.words - 1] ^= 1;
                    emit(row, key, number(1.0 - strength, 0.0));
                    emit(row, &shifted, number(0.0, strength));
                    emit(row, &flipped, number(strength / 2.0, -strength));
                }
            }
        }
        Ok(())
    }
    fn weights(&self, keys: &[u64], out: &mut [u32]) -> Result<()> {
        for (key, out) in keys.chunks_exact(self.words).zip(out) {
            *out = weight(key);
        }
        Ok(())
    }
    fn overlaps(&self, state: &[u64], keys: &[u64], out: &mut [Complex64]) -> Result<()> {
        for (key, out) in keys.chunks_exact(self.words).zip(out) {
            let diagonal = key.iter().all(|w| w & X_BITS == 0);
            let odd: u32 = (0..self.words * 32)
                .filter(|q| state.get(q / 64).is_some_and(|w| w >> (q % 64) & 1 == 1))
                .map(|q| (key[q / 32] >> (2 * (q % 32) + 1) & 1) as u32)
                .sum();
            let value = if odd.is_multiple_of(2) { 1.0 } else { -1.0 };
            *out = Complex64::new(if diagonal { value } else { 0.0 }, 0.0);
        }
        Ok(())
    }
    fn canonicalize(&self, _keys: &mut [u64]) -> Result<()> {
        Ok(())
    }
    fn keep(&self, keys: &[u64], out: &mut [bool]) -> Result<()> {
        for (key, out) in keys.chunks_exact(self.words).zip(out) {
            *out = keeps(key);
        }
        Ok(())
    }
    fn noise_keys(&self, keys: &[u64], out: &mut [i64]) -> Result<()> {
        for (key, out) in keys.chunks_exact(self.words).zip(out) {
            *out = noise_key(key);
        }
        Ok(())
    }
}

pub fn keeps(key: &[u64]) -> bool {
    key.iter()
        .map(|w| w.count_ones())
        .sum::<u32>()
        .is_multiple_of(2)
}

pub fn noise_key(key: &[u64]) -> i64 {
    (key[0] & 3) as i64
}

pub type Terms = BTreeMap<Vec<u64>, Complex64>;

/// Applies one action to a dictionary.
pub fn reference_action(algebra: &Pauli, action: Action<'_>, terms: &Terms) -> Terms {
    let mut out = Terms::new();
    for (key, coeff) in terms {
        algebra
            .act(
                action,
                key,
                &mut Scratch::default(),
                &mut |_, key, factor| {
                    let Factor::Number(factor) = factor else {
                        unreachable!("the action gives numbers")
                    };
                    *out.entry(key.to_vec()).or_default() += coeff * factor;
                },
            )
            .unwrap();
    }
    out.retain(|_, c| *c != Complex64::default());
    out
}

/// A generator of reproducible random numbers (SplitMix64).
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

pub fn gate(generator: Vec<u64>, angle: f64) -> Gate {
    Gate {
        generator,
        phase: Complex64::new(1.0, 0.0),
        angle: Angle::Number(angle),
        source_idx: None,
    }
}

/// Returns layers of random one-unit and two-unit gates on `units` units.
pub fn random_layers(seed: u64, words: usize, units: usize, layers: usize) -> Vec<Vec<Gate>> {
    let mut random = Random(seed);
    (0..layers)
        .map(|_| {
            (0..units)
                .map(|_| {
                    let mut generator = vec![0u64; words];
                    for _ in 0..1 + random.below(2) {
                        let unit = random.below(units);
                        generator[unit / 32] |= (1 + random.below(3) as u64) << (2 * (unit % 32));
                    }
                    gate(generator, 0.2 + random.below(1000) as f64 / 900.0)
                })
                .collect()
        })
        .collect()
}
