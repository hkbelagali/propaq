//! Concrete numerical runners shared by native Python adapters.

macro_rules! runners {
    ($module:ident, $basis:ty) => {
        pub mod $module {
            use propaq_core::engine::run::{runner_for, Runner};
            #[inline(never)]
            pub fn float64(bits: usize) -> Option<Runner<f64>> {
                runner_for::<$basis, f64>(bits)
            }
            #[inline(never)]
            pub fn float32(bits: usize) -> Option<Runner<f32>> {
                runner_for::<$basis, f32>(bits)
            }
            #[inline(never)]
            pub fn complex128(bits: usize) -> Option<Runner<num_complex::Complex64>> {
                runner_for::<$basis, num_complex::Complex64>(bits)
            }
        }
    };
}
runners!(pauli, crate::pauli::Pauli);
runners!(majorana, crate::majorana::Majorana);
