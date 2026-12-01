//! Values used by compiled operator actions.

use num_complex::Complex64;

#[inline]
fn compact_even(value: u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        unsafe { core::arch::x86_64::_pext_u64(value, 0x5555_5555_5555_5555) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let mut value = value & 0x5555_5555_5555_5555;
        value = (value | (value >> 1)) & 0x3333_3333_3333_3333;
        value = (value | (value >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
        value = (value | (value >> 4)) & 0x00ff_00ff_00ff_00ff;
        value = (value | (value >> 8)) & 0x0000_ffff_0000_ffff;
        (value | (value >> 16)) & 0x0000_0000_ffff_ffff
    }
}

#[inline]
fn spread_even(value: u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        unsafe { core::arch::x86_64::_pdep_u64(value, 0x5555_5555_5555_5555) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let mut value = value & 0x0000_0000_ffff_ffff;
        value = (value | (value << 16)) & 0x0000_ffff_0000_ffff;
        value = (value | (value << 8)) & 0x00ff_00ff_00ff_00ff;
        value = (value | (value << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
        value = (value | (value << 2)) & 0x3333_3333_3333_3333;
        (value | (value << 1)) & 0x5555_5555_5555_5555
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Mask<const W: usize> {
    /// Bits above `n_bits` are zero.
    pub words: [u64; W],
    pub n_bits: usize,
}

impl<const W: usize> Mask<W> {
    #[inline(always)]
    pub fn new(mut words: [u64; W], n_bits: usize) -> Self {
        assert!(n_bits <= W * 64);
        for (i, word) in words.iter_mut().enumerate() {
            let remaining = n_bits.saturating_sub(i * 64);
            if remaining < 64 {
                *word &= if remaining == 0 {
                    0
                } else {
                    (1u64 << remaining) - 1
                };
            }
        }
        Self { words, n_bits }
    }

    #[inline(always)]
    pub fn scalar(value: i64, n_bits: i64) -> Self {
        assert!(value >= 0 && n_bits >= 0);
        let mut words = [0; W];
        words[0] = value as u64;
        Self::new(words, n_bits as usize)
    }

    #[inline(always)]
    pub fn bit(&self, index: i64) -> i64 {
        assert!(index >= 0 && (index as usize) < self.n_bits);
        ((self.words[index as usize / 64] >> (index as usize % 64)) & 1) as i64
    }

    #[inline(always)]
    pub fn slice(&self, start: i64, stop: i64, step: i64) -> Self {
        assert!(step > 0);
        let bound = |v: i64| if v < 0 { (self.n_bits as i64 + v).max(0) } else { v.min(self.n_bits as i64) } as usize;
        let (start, stop, step) = (bound(start), bound(stop), step as usize);
        let n_bits = stop.saturating_sub(start).div_ceil(step);
        let mut words = [0; W];
        if step == 1 {
            let (whole, part) = (start / 64, start % 64);
            for (i, word) in words.iter_mut().enumerate().take(n_bits.div_ceil(64)) {
                *word = self.words[whole + i] >> part;
                if part != 0 && whole + i + 1 < W {
                    *word |= self.words[whole + i + 1] << (64 - part);
                }
            }
            let tail = n_bits % 64;
            if tail != 0 {
                words[n_bits / 64] &= (1u64 << tail) - 1;
            }
            return Self { words, n_bits };
        }
        if step == 2 && start < 2 && stop == self.n_bits {
            for (i, word) in self.words.iter().enumerate() {
                words[i / 2] |= compact_even(word >> start) << (32 * (i % 2));
            }
            return Self { words, n_bits };
        }
        for (i, p) in (start..stop).step_by(step).enumerate() {
            words[i / 64] |= ((self.words[p / 64] >> (p % 64)) & 1) << (i % 64);
        }
        Self { words, n_bits }
    }

    #[inline(always)]
    pub fn and(self, rhs: Self) -> Self {
        assert_eq!(self.n_bits, rhs.n_bits);
        Self {
            words: std::array::from_fn(|i| self.words[i] & rhs.words[i]),
            n_bits: self.n_bits,
        }
    }

    #[inline(always)]
    pub fn or(self, rhs: Self) -> Self {
        assert_eq!(self.n_bits, rhs.n_bits);
        Self {
            words: std::array::from_fn(|i| self.words[i] | rhs.words[i]),
            n_bits: self.n_bits,
        }
    }

    #[inline(always)]
    pub fn xor(self, rhs: Self) -> Self {
        assert_eq!(self.n_bits, rhs.n_bits);
        Self {
            words: std::array::from_fn(|i| self.words[i] ^ rhs.words[i]),
            n_bits: self.n_bits,
        }
    }

    #[inline(always)]
    pub fn invert(self) -> Self {
        Self::new(self.words.map(|word| !word), self.n_bits)
    }

    #[inline(always)]
    pub fn shift(self, count: i64, left: bool) -> Self {
        assert!(count >= 0);
        let count = count as usize;
        let mut words = [0; W];
        if count >= self.n_bits {
            return Self {
                words,
                n_bits: self.n_bits,
            };
        }
        let (whole, part) = (count / 64, count % 64);
        for (i, word) in words.iter_mut().enumerate() {
            if left && i >= whole {
                *word = self.words[i - whole] << part;
                if part > 0 && i > whole {
                    *word |= self.words[i - whole - 1] >> (64 - part);
                }
            } else if !left && i + whole < W {
                *word = self.words[i + whole] >> part;
                if part > 0 && i + whole + 1 < W {
                    *word |= self.words[i + whole + 1] << (64 - part);
                }
            }
        }
        if left {
            Self::new(words, self.n_bits)
        } else {
            Self {
                words,
                n_bits: self.n_bits,
            }
        }
    }

    #[inline(always)]
    pub fn count(self) -> i64 {
        self.words.iter().map(|word| word.count_ones() as i64).sum()
    }

    #[inline(always)]
    pub fn count_stride(self, start: i64, step: i64) -> i64 {
        if step == 2 && (0..2).contains(&start) {
            let select = 0x5555_5555_5555_5555u64 << start;
            return self
                .words
                .iter()
                .map(|word| (word & select).count_ones() as i64)
                .sum();
        }
        self.slice(start, self.n_bits as i64, step).count()
    }

    #[inline(always)]
    pub fn any(self) -> bool {
        self.words.iter().any(|&word| word != 0)
    }

    #[inline(always)]
    pub fn any_stride(self, start: i64, step: i64) -> bool {
        if step == 2 && (0..2).contains(&start) {
            let select = 0x5555_5555_5555_5555u64 << start;
            return self.words.iter().any(|word| word & select != 0);
        }
        self.slice(start, self.n_bits as i64, step).any()
    }

    #[inline(always)]
    pub fn integer(self) -> i64 {
        assert!(self.words[1..].iter().all(|&word| word == 0) && self.words[0] <= i64::MAX as u64);
        self.words[0] as i64
    }

    #[inline(always)]
    pub fn prefix_parity(self) -> Self {
        let mut words = [0; W];
        let mut carry = 0;
        for (i, word) in self
            .words
            .iter()
            .copied()
            .enumerate()
            .take(self.n_bits.div_ceil(64))
        {
            let mut v = word;
            for shift in [1, 2, 4, 8, 16, 32] {
                v ^= v << shift;
            }
            words[i] = (v << 1) ^ carry;
            carry ^= 0u64.wrapping_sub(word.count_ones() as u64 & 1);
        }
        let tail = self.n_bits % 64;
        if tail != 0 {
            words[self.n_bits / 64] &= (1u64 << tail) - 1;
        }
        Self {
            words,
            n_bits: self.n_bits,
        }
    }

    pub fn subsets(self) -> Subsets<W> {
        Subsets {
            mask: self,
            next: Some(self),
        }
    }

    #[inline(always)]
    pub fn interleave(self, other: Self) -> Self {
        assert_eq!(self.n_bits, other.n_bits);
        assert!(self.n_bits * 2 <= W * 64);
        let mut words = [0; W];
        for (i, word) in words
            .iter_mut()
            .enumerate()
            .take((self.n_bits * 2).div_ceil(64))
        {
            let shift = 32 * (i % 2);
            let a = (self.words[i / 2] >> shift) & 0xffff_ffff;
            let b = (other.words[i / 2] >> shift) & 0xffff_ffff;
            *word = spread_even(a) | (spread_even(b) << 1);
        }
        Self {
            words,
            n_bits: self.n_bits * 2,
        }
    }
}

pub struct Subsets<const W: usize> {
    mask: Mask<W>,
    next: Option<Mask<W>>,
}

impl<const W: usize> Iterator for Subsets<W> {
    type Item = Mask<W>;

    fn next(&mut self) -> Option<Self::Item> {
        let value = self.next?;
        if !value.any() {
            self.next = None;
        } else {
            let mut words = value.words;
            for word in &mut words {
                let (v, borrow) = word.overflowing_sub(1);
                *word = v;
                if !borrow {
                    break;
                }
            }
            self.next = Some(Mask::new(words, value.n_bits).and(self.mask));
        }
        Some(value)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Term<const W: usize> {
    pub bits: Mask<W>,
    pub n_units: i64,
}

impl<const W: usize> Term<W> {
    #[inline(always)]
    pub fn with_bits(self, bits: Mask<W>) -> Self {
        assert_eq!(bits.n_bits, self.bits.n_bits);
        Self { bits, ..self }
    }
}

pub type Expansion<const W: usize> = super::expansion::Expansion<Complex64, W>;
pub use super::expansion::{add, adjoint, product, scale, term};

#[cfg(test)]
#[path = "../../tests/unit/algebra/action.rs"]
mod tests;
