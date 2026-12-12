//!
//! A stabilizer tableau implementation [1] for deferred generator conjugation.
//!
//! If we have many Clifford gates to apply to a term pool, rather than scanning
//! each partition and conjugating, we can store the action of the Clifford gate
//! in a tableau. A non-Clifford generator can be pushed through the inverse
//! tableau before the normal rotation path runs. In this way, the tableau acts
//! as a lookup table for generator conjugation, and can save us some time
//! for circuits dominated by Clifford gates.
//!
//! [1]: <https://en.wikipedia.org/wiki/Stabilizer_formalism>
//!

use num_complex::Complex64;

use crate::algebra::basis::{Basis, RotationKernel};
use crate::algebra::coeff::CoeffRepr;
use crate::algebra::compiled::{
    ActionCall, CompiledBasis, RuntimeScalar, ACTION_PRODUCT, ACTION_ROTATION,
};
use crate::algebra::strings::BasisString;

/// Where one Pauli generator maps, and with what sign.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row<const W: usize> {
    /// Image of the generator under the Clifford.
    pub image: BasisString<W>,
    /// Sign of the image, +1 or -1.
    pub sign: f64,
}

/// A deferred Clifford of arbitrary support.
#[derive(Clone, Debug)]
pub struct CliffordTableau<const W: usize> {
    /// The readout map \(P \mapsto C^\dagger P C\)
    readout: Vec<Row<W>>,

    /// The generator map \(P \mapsto C P C^\dagger\), the inverse of `readout`.
    generator: Vec<Row<W>>,
    identity: bool,
}

impl<const W: usize> CliffordTableau<W> {
    /// Try to construct a Clifford tableau from a compiled rotation.
    ///
    /// Returns `None` when the action does not map generators to signed keys.
    ///
    /// # Errors
    ///
    /// Returns an error if the action fails or returns incompatible key widths.
    pub fn for_compiled_rotation(
        basis: &CompiledBasis,
        generator: &BasisString<W>,
        angle: f64,
        phase: Complex64,
        eps: f64,
    ) -> crate::error::Result<Option<Self>> {
        let quarters = angle / std::f64::consts::FRAC_PI_2;
        if !quarters.is_finite() || (quarters - quarters.round()).abs() > eps {
            return Ok(None);
        }
        let count = basis.n_units() * basis.bits_per_unit();
        let mut keys = Vec::with_capacity(count * W);
        for position in 0..count {
            let mut key = BasisString::<W>::zero();
            key.set(position);
            keys.extend_from_slice(key.words());
        }
        let mut images = Vec::with_capacity(2);
        for theta in [angle, -angle] {
            let output = basis
                .invoke_action(ActionCall {
                    keys: &keys,
                    rows: count,
                    generator: generator.words(),
                    angle: RuntimeScalar::Numeric(Complex64::new(theta, 0.0)),
                    phase,
                    kind: ACTION_ROTATION,
                    symbolic: false,
                })
                .map_err(|message| crate::error::Error::Runtime(message.into()))?;
            let mut rows = vec![None; count];
            for branch in output {
                let Some(factor) = branch.term.factor.numeric_value() else {
                    return Ok(None);
                };
                if factor.norm() < eps {
                    continue;
                }
                if branch.row >= count
                    || rows[branch.row].is_some()
                    || factor.im.abs() > eps
                    || (factor.re.abs() - 1.0).abs() > eps
                {
                    return Ok(None);
                }
                let words: [u64; W] = branch.term.key.try_into().map_err(|_| {
                    crate::error::Error::Value("tableau action returned the wrong key width".into())
                })?;
                rows[branch.row] = Some(Row {
                    image: BasisString::from_words(words),
                    sign: if factor.re >= 0.0 { 1.0 } else { -1.0 },
                });
            }
            let Some(rows) = rows.into_iter().collect::<Option<Vec<_>>>() else {
                return Ok(None);
            };
            images.push(rows);
        }
        let inverse = images
            .pop()
            .expect("the loop pushes the forward and the inverse image or returns early");
        let forward = images
            .pop()
            .expect("the loop pushes the forward and the inverse image or returns early");
        Self::from_rows(forward, inverse).map(Some)
    }
    /// The tableau that conjugates nothing.
    ///
    /// # Panics
    ///
    /// Panics if two bits per unit exceed the basis string width.
    pub fn new(n_units: usize) -> Self {
        assert!(n_units <= BasisString::<W>::num_bits() / 2);
        Self::with_bits(2 * n_units)
    }

    /// The tableau that conjugates nothing, for keys of `n_bits` bits.
    ///
    /// # Panics
    ///
    /// Panics if `n_bits` exceeds the basis string width.
    pub fn with_bits(n_bits: usize) -> Self {
        assert!(n_bits <= BasisString::<W>::num_bits());
        let rows: Vec<Row<W>> = (0..n_bits)
            .map(|p| {
                let mut image = BasisString::<W>::zero();
                image.set(p);
                Row { image, sign: 1.0 }
            })
            .collect();
        CliffordTableau {
            readout: rows.clone(),
            generator: rows,
            identity: true,
        }
    }

    /// True if this tableau is still the identity.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.identity
    }

    /// Number of generator rows, which is twice the qubit count.
    #[inline]
    pub fn len(&self) -> usize {
        self.readout.len()
    }

    /// True if the tableau covers no qubits.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.readout.is_empty()
    }

    /// The readout image of the generator at bit position `p`.
    #[inline]
    pub fn row(&self, p: usize) -> Row<W> {
        self.readout[p]
    }

    /// Recomputes the identity flag after the rows change.
    fn refresh_identity(&mut self) {
        self.identity = self.readout.iter().enumerate().all(|(p, r)| {
            let mut want = BasisString::<W>::zero();
            if p < BasisString::<W>::num_bits() {
                want.set(p);
            }
            r.image == want && r.sign == 1.0
        });
    }

    /// Applies this tableau to a basis string, returning the image and its sign.
    pub fn conjugate<A: Basis<W>>(&self, mono: &BasisString<W>) -> (BasisString<W>, f64) {
        if self.identity {
            return (*mono, 1.0);
        }
        Self::apply_rows::<A>(&self.readout, mono)
    }

    /// Pushes a later gate's generator through the tableau, \(P \mapsto C P C^\dagger\).
    pub fn conjugate_generator<A: Basis<W>>(&self, mono: &BasisString<W>) -> (BasisString<W>, f64) {
        if self.identity {
            return (*mono, 1.0);
        }
        Self::apply_rows::<A>(&self.generator, mono)
    }

    /// Folds the rows selected by `mono` together.
    fn apply_rows<A: Basis<W>>(rows: &[Row<W>], mono: &BasisString<W>) -> (BasisString<W>, f64) {
        Self::apply_rows_with(rows, mono, &|left, right| {
            Ok(A::Rotation::product(
                &A::Rotation::make_sized_gen_context(left, 1.0, rows.len() / 2),
                right,
            ))
        })
        .expect("a declared Clifford basis must preserve Hermitian signs")
    }

    fn apply_rows_with(
        rows: &[Row<W>],
        mono: &BasisString<W>,
        product: &impl Fn(
            &BasisString<W>,
            &BasisString<W>,
        ) -> crate::error::Result<(BasisString<W>, Complex64)>,
    ) -> crate::error::Result<(BasisString<W>, f64)> {
        let one = Complex64::new(1.0, 0.0);
        let mut source = BasisString::<W>::zero();
        let mut source_phase = one;
        let mut image = BasisString::<W>::zero();
        let mut image_phase = one;

        for p in mono.positions() {
            if p >= rows.len() {
                continue;
            }
            let row = rows[p];

            let mut generator = BasisString::<W>::zero();
            generator.set(p);
            let (next_source, phase) = product(&generator, &source)?;
            source = next_source;
            source_phase *= phase;

            let (next_image, phase) = product(&row.image, &image)?;
            image = next_image;
            image_phase *= phase * row.sign;
        }

        if source != *mono || source_phase.norm() < 1e-12 {
            return Err(crate::error::Error::Value(
                "basis product cannot reconstruct a tableau key".into(),
            ));
        }
        let ratio = image_phase / source_phase;
        if ratio.im.abs() > 1e-9 || (ratio.re.abs() - 1.0).abs() > 1e-9 {
            return Err(crate::error::Error::Value(
                "tableau conjugation must preserve real unit signs".into(),
            ));
        }
        Ok((image, if ratio.re >= 0.0 { 1.0 } else { -1.0 }))
    }

    /// Conjugate a key through the forward or inverse frame using `product`.
    ///
    /// # Errors
    ///
    /// Returns a product error or an error for a non-Hermitian generator image.
    pub fn conjugate_with(
        &self,
        mono: &BasisString<W>,
        inverse: bool,
        product: &impl Fn(
            &BasisString<W>,
            &BasisString<W>,
        ) -> crate::error::Result<(BasisString<W>, Complex64)>,
    ) -> crate::error::Result<(BasisString<W>, f64)> {
        if self.identity {
            return Ok((*mono, 1.0));
        }
        Self::apply_rows_with(
            if inverse {
                &self.generator
            } else {
                &self.readout
            },
            mono,
            product,
        )
    }

    /// Compose frames through a checked basis-product operation.
    ///
    /// The original frame is unchanged on failure.
    ///
    /// # Errors
    ///
    /// Returns an error if a product fails or an image has an invalid phase.
    pub fn compose_with(
        &mut self,
        next: &Self,
        product: &impl Fn(
            &BasisString<W>,
            &BasisString<W>,
        ) -> crate::error::Result<(BasisString<W>, Complex64)>,
    ) -> crate::error::Result<()> {
        let readout = self
            .readout
            .iter()
            .map(|row| {
                let (image, sign) = Self::apply_rows_with(&next.readout, &row.image, product)?;
                Ok(Row {
                    image,
                    sign: sign * row.sign,
                })
            })
            .collect::<crate::error::Result<Vec<_>>>()?;
        let generator = next
            .generator
            .iter()
            .map(|row| {
                let (image, sign) = Self::apply_rows_with(&self.generator, &row.image, product)?;
                Ok(Row {
                    image,
                    sign: sign * row.sign,
                })
            })
            .collect::<crate::error::Result<Vec<_>>>()?;
        self.readout = readout;
        self.generator = generator;
        self.refresh_identity();
        Ok(())
    }

    /// Construct a frame from forward and inverse generator rows.
    ///
    /// The caller supplies matching inverse maps with real unit signs.
    ///
    /// # Errors
    ///
    /// Returns an error if row counts differ or exceed the key width.
    pub fn from_rows(readout: Vec<Row<W>>, generator: Vec<Row<W>>) -> crate::error::Result<Self> {
        if readout.len() != generator.len() || readout.len() > W * 64 {
            return Err(crate::error::Error::Value(
                "tableau rows have incompatible widths".into(),
            ));
        }
        let mut tableau = Self {
            readout,
            generator,
            identity: false,
        };
        tableau.refresh_identity();
        Ok(tableau)
    }

    /// Composes `next` after this tableau, both expressed as conjugations.
    pub fn compose<A: Basis<W>>(&mut self, next: &CliffordTableau<W>) {
        if next.identity {
            return;
        }
        // Readout composes as "this one, then next" with R_new = S_read . T_read.
        let readout: Vec<Row<W>> = self
            .readout
            .iter()
            .map(|r| {
                let (image, sign) = Self::apply_rows::<A>(&next.readout, &r.image);
                Row {
                    image,
                    sign: sign * r.sign,
                }
            })
            .collect();
        // The generator direction is the inverse, $G_{new} = T_{gen} \cdot S_{gen}$,
        let generator: Vec<Row<W>> = next
            .generator
            .iter()
            .map(|r| {
                let (image, sign) = Self::apply_rows::<A>(&self.generator, &r.image);
                Row {
                    image,
                    sign: sign * r.sign,
                }
            })
            .collect();
        self.readout = readout;
        self.generator = generator;
        self.refresh_identity();
    }

    /// Builds the tableau for conjugation by one Clifford rotation.
    pub fn for_rotation<A, C>(
        n_units: usize,
        gen: &BasisString<W>,
        param: &C::GateParam,
        eps: f64,
    ) -> Option<Self>
    where
        A: Basis<W>,
        C: CoeffRepr,
    {
        if !C::is_clifford_param(param, eps) {
            return None;
        }
        let ctx = A::Rotation::make_sized_gen_context(gen, 1.0, n_units);
        let mut tableau = CliffordTableau::<W>::new(n_units);
        for p in 0..tableau.readout.len().min(BasisString::<W>::num_bits()) {
            let mut generator = BasisString::<W>::zero();
            generator.set(p);
            // A commuting generator is untouched by a rotation about `gen`.
            if !A::Rotation::anticommutes(&ctx, &generator) {
                continue;
            }
            let (image, phase) = A::Rotation::action_product(&ctx, &generator);
            let sign = C::clifford_branch_sign(param, phase)?;
            tableau.readout[p] = Row { image, sign };
            tableau.generator[p] = Row { image, sign: -sign };
        }
        tableau.refresh_identity();
        Some(tableau)
    }

    /// True if applying this tableau can change a term's weight.
    /// This matters for weight truncation, but not for
    /// coefficient cutoff since a Clifford gate
    /// only changes the phase of a term, not its magnitude.
    pub fn changes_weight(&self) -> bool {
        self.readout.iter().enumerate().any(|(p, r)| {
            let mut origin = BasisString::<W>::zero();
            if p < BasisString::<W>::num_bits() {
                origin.set(p);
            }
            r.image.support() != origin.support()
        })
    }
}

impl CompiledBasis {
    /// Evaluate a single-term numeric basis product for tableau operations.
    ///
    /// # Errors
    ///
    /// Returns an error if the compiled product fails or does not yield one numeric term.
    pub fn tableau_product<const W: usize>(
        &self,
        left: &BasisString<W>,
        right: &BasisString<W>,
    ) -> crate::error::Result<(BasisString<W>, Complex64)> {
        let mut output = self
            .invoke_action(ActionCall {
                keys: left.words(),
                rows: 1,
                generator: right.words(),
                angle: RuntimeScalar::Numeric(Complex64::new(0.0, 0.0)),
                phase: Complex64::new(1.0, 0.0),
                kind: ACTION_PRODUCT,
                symbolic: false,
            })
            .map_err(|message| crate::error::Error::Runtime(message.into()))?;
        output.retain(|branch| {
            branch
                .term
                .factor
                .numeric_value()
                .is_some_and(|value| value.norm() > 1e-12)
        });
        if output.len() != 1 {
            return Err(crate::error::Error::Value(
                "tableau deferral requires single-term basis products".into(),
            ));
        }
        let branch = output
            .pop()
            .expect("the length check above leaves exactly one product");
        let factor = branch.term.factor.numeric_value().ok_or_else(|| {
            crate::error::Error::Value("tableau products must have numeric phases".into())
        })?;
        let words: [u64; W] = branch.term.key.try_into().map_err(|_| {
            crate::error::Error::Value("tableau product returned the wrong key width".into())
        })?;
        Ok((BasisString::from_words(words), factor))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/algebra/tableau.rs"]
mod tests;
