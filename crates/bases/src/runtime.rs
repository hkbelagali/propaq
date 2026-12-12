//! Concrete numerical runners shared by native Python adapters.
//!
//! Each module below fixes one built-in basis. Its functions select the run
//! loop for a coefficient type and a key width.

macro_rules! runners {
    ($module:ident, $basis:ty) => {
        /// Width-dispatched numerical runners for one built-in basis.
        pub mod $module {
            use propaq_core::algebra::coeff::CoeffRepr;
            use propaq_core::engine::run::{
                hooked_runner_for, runner_for, GateHook, HookRunner, Runner,
            };
            /// Selects the `f64` runner for a key of `bits` bits.
            ///
            /// Returns `None` when `bits` exceeds the widest supported key.
            #[inline(never)]
            pub fn float64(bits: usize) -> Option<Runner<f64>> {
                runner_for::<$basis, f64>(bits)
            }
            /// Selects the `f32` runner for a key of `bits` bits.
            ///
            /// Returns `None` when `bits` exceeds the widest supported key.
            #[inline(never)]
            pub fn float32(bits: usize) -> Option<Runner<f32>> {
                runner_for::<$basis, f32>(bits)
            }
            /// Selects the complex `f64` runner for a key of `bits` bits.
            ///
            /// Returns `None` when `bits` exceeds the widest supported key.
            #[inline(never)]
            pub fn complex128(bits: usize) -> Option<Runner<num_complex::Complex64>> {
                runner_for::<$basis, num_complex::Complex64>(bits)
            }
            /// Selects a runner that calls `H` after each gate.
            ///
            /// Returns `None` when `bits` exceeds the widest supported key.
            pub fn hooked<C, H>(bits: usize) -> Option<HookRunner<C, H>>
            where
                C: CoeffRepr,
                H: GateHook<C>,
            {
                hooked_runner_for::<$basis, C, H>(bits)
            }
        }
    };
}
runners!(pauli, crate::pauli::Pauli);
runners!(majorana, crate::majorana::Majorana);
