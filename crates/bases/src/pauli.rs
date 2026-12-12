// Machine-generated straight-line code from the traced basis program.
// The allowed lints name the shapes of that output, such as unused SSA
// temporaries and redundant returns. A hand fix is lost on regeneration.
#![allow(
    dead_code,
    non_snake_case,
    unused_mut,
    unused_parens,
    unused_variables,
    clippy::identity_op,
    clippy::let_and_return,
    clippy::needless_else,
    clippy::needless_return,
    clippy::too_many_arguments,
    clippy::unnecessary_cast,
    reason = "machine-generated code from the traced basis program, a hand fix is lost on regeneration"
)]
use num_complex::Complex64;
use propaq_core::algebra::action::{self, Expansion, Mask, Term};
use propaq_core::algebra::basis::{Basis, BasisKind, NoRotation, RotationKernel};
use propaq_core::algebra::fold::LinearFold;
use propaq_core::algebra::strings::BasisString;

#[inline(always)]
fn basis_x<const W: usize>(v_self: Term<W>) -> Mask<W> {
    let v_0 = (v_self).bits;
    let v_1 = 0i64;
    let v_2 = (v_self).n_units;
    let v_3 = 2i64;
    let v_4 = ((v_2) * (2i64));
    let v_5 = 2i64;
    let v_6 = (v_0).slice(0i64, v_4, 2i64);
    return v_6;
}

#[inline(always)]
fn basis_z<const W: usize>(v_self: Term<W>) -> Mask<W> {
    let v_0 = (v_self).bits;
    let v_1 = 1i64;
    let v_2 = (v_self).n_units;
    let v_3 = 2i64;
    let v_4 = ((v_2) * (2i64));
    let v_5 = 2i64;
    let v_6 = (v_0).slice(1i64, v_4, 2i64);
    return v_6;
}

#[inline(always)]
fn basis__phase_exponent<const W: usize>(v_self: Term<W>, v_other: Term<W>) -> i64 {
    let v_0 = (v_self).bits;
    let v_1 = (v_self).bits;
    let v_2 = 1i64;
    let v_3 = (v_1).shift(1i64, false);
    let v_4 = (v_0).and(v_3);
    let v_5 = 0i64;
    let v_6 = 2i64;
    let v_7 = (v_4).count_stride(0i64, 2i64);
    let v_8 = (v_other).bits;
    let v_9 = (v_other).bits;
    let v_10 = 1i64;
    let v_11 = (v_9).shift(1i64, false);
    let v_12 = (v_8).and(v_11);
    let v_13 = 0i64;
    let v_14 = 2i64;
    let v_15 = (v_12).count_stride(0i64, 2i64);
    let v_16 = ((v_7) + (v_15));
    let v_17 = (v_self).bits;
    let v_18 = (v_other).bits;
    let v_19 = (v_17).xor(v_18);
    let v_20 = (v_self).bits;
    let v_21 = 1i64;
    let v_22 = (v_20).shift(1i64, false);
    let v_23 = (v_other).bits;
    let v_24 = 1i64;
    let v_25 = (v_23).shift(1i64, false);
    let v_26 = (v_22).xor(v_25);
    let v_27 = (v_19).and(v_26);
    let v_28 = 0i64;
    let v_29 = 2i64;
    let v_30 = (v_27).count_stride(0i64, 2i64);
    let v_31 = ((v_16) - (v_30));
    let v_32 = 2i64;
    let v_33 = (v_self).bits;
    let v_34 = 1i64;
    let v_35 = (v_33).shift(1i64, false);
    let v_36 = (v_other).bits;
    let v_37 = (v_35).and(v_36);
    let v_38 = 0i64;
    let v_39 = 2i64;
    let v_40 = (v_37).count_stride(0i64, 2i64);
    let v_41 = ((2i64) * (v_40));
    let v_42 = ((v_31) + (v_41));
    return v_42;
}

#[inline]
fn basis_product<const W: usize>(v_self: Term<W>, v_other: Term<W>) -> Expansion<W> {
    let v_0 = Complex64::new(0.0, 1.0);
    let v_1 = (v_self).bits;
    let v_2 = (v_self).bits;
    let v_3 = 1i64;
    let v_4 = (v_2).shift(1i64, false);
    let v_5 = (v_1).and(v_4);
    let v_6 = 0i64;
    let v_7 = 2i64;
    let v_8 = (v_5).count_stride(0i64, 2i64);
    let v_9 = (v_other).bits;
    let v_10 = (v_other).bits;
    let v_11 = 1i64;
    let v_12 = (v_10).shift(1i64, false);
    let v_13 = (v_9).and(v_12);
    let v_14 = 0i64;
    let v_15 = 2i64;
    let v_16 = (v_13).count_stride(0i64, 2i64);
    let v_17 = ((v_8) + (v_16));
    let v_18 = (v_self).bits;
    let v_19 = (v_other).bits;
    let v_20 = (v_18).xor(v_19);
    let v_21 = (v_self).bits;
    let v_22 = 1i64;
    let v_23 = (v_21).shift(1i64, false);
    let v_24 = (v_other).bits;
    let v_25 = 1i64;
    let v_26 = (v_24).shift(1i64, false);
    let v_27 = (v_23).xor(v_26);
    let v_28 = (v_20).and(v_27);
    let v_29 = 0i64;
    let v_30 = 2i64;
    let v_31 = (v_28).count_stride(0i64, 2i64);
    let v_32 = ((v_17) - (v_31));
    let v_33 = 2i64;
    let v_34 = (v_self).bits;
    let v_35 = 1i64;
    let v_36 = (v_34).shift(1i64, false);
    let v_37 = (v_other).bits;
    let v_38 = (v_36).and(v_37);
    let v_39 = 0i64;
    let v_40 = 2i64;
    let v_41 = (v_38).count_stride(0i64, 2i64);
    let v_42 = ((2i64) * (v_41));
    let v_43 = ((v_32) + (v_42));
    let v_44 = 4i64;
    let v_45 = (v_43).rem_euclid(4i64);
    let v_46 = ([
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 1.0),
        Complex64::new(-1.0, 0.0),
        Complex64::new(-0.0, -1.0),
    ])[((v_45).rem_euclid(4)) as usize];
    let v_47 = (v_self).bits;
    let v_48 = (v_other).bits;
    let v_49 = (v_47).xor(v_48);
    let v_50 = (v_self).with_bits(v_49);
    let v_51 = action::term(v_50);
    let v_52 = action::scale(v_46, v_51.clone());
    return v_52.clone();
}

#[inline]
fn basis_adjoint<const W: usize>(v_self: Term<W>) -> Expansion<W> {
    let v_0 = action::term(v_self);
    return v_0.clone();
}

#[inline(always)]
fn basis_weight<const W: usize>(v_self: Term<W>) -> i64 {
    let v_0 = (v_self).bits;
    let v_1 = (v_self).bits;
    let v_2 = 1i64;
    let v_3 = (v_1).shift(1i64, false);
    let v_4 = (v_0).or(v_3);
    let v_5 = 0i64;
    let v_6 = 2i64;
    let v_7 = (v_4).count_stride(0i64, 2i64);
    return v_7;
}

#[inline(always)]
fn basis_overlap<const W: usize>(v_self: Term<W>, v_state: Mask<W>) -> Complex64 {
    let v_0 = (v_self).bits;
    let v_1 = 0i64;
    let v_2 = 2i64;
    let v_3 = (v_0).any_stride(0i64, 2i64);
    if v_3 {
        let v_4 = 0i64;
        let v_5 = Complex64::new((0i64) as f64, 0.0);
        return v_5;
    } else {
    }
    let v_6 = 1i64;
    let v_7 = (-(1i64));
    let v_8 = (v_self).bits;
    let v_9 = 1i64;
    let v_10 = (v_self).n_units;
    let v_11 = 2i64;
    let v_12 = ((v_10) * (2i64));
    let v_13 = 2i64;
    let v_14 = (v_8).slice(1i64, v_12, 2i64);
    let v_15 = (v_14).and(v_state);
    let v_16 = (v_15).count();
    let v_17 =
        ([Complex64::new(1.0, 0.0), Complex64::new(-1.0, -0.0)])[((v_16).rem_euclid(2)) as usize];
    return v_17;
}

#[inline(always)]
fn basis_commutes<const W: usize>(v_self: Term<W>, v_other: Term<W>) -> bool {
    let v_0 = (v_self).bits;
    let v_1 = (v_other).bits;
    let v_2 = 1i64;
    let v_3 = (v_1).shift(1i64, false);
    let v_4 = (v_0).and(v_3);
    let v_5 = 0i64;
    let v_6 = 2i64;
    let v_7 = (v_4).count_stride(0i64, 2i64);
    let v_8 = (v_self).bits;
    let v_9 = 1i64;
    let v_10 = (v_8).shift(1i64, false);
    let v_11 = (v_other).bits;
    let v_12 = (v_10).and(v_11);
    let v_13 = 0i64;
    let v_14 = 2i64;
    let v_15 = (v_12).count_stride(0i64, 2i64);
    let v_16 = ((v_7) + (v_15));
    let v_17 = 2i64;
    let v_18 = (v_16).rem_euclid(2i64);
    let v_19 = 0i64;
    let v_20 = ((v_18) == (0i64));
    return v_20;
}

#[inline]
fn basis_conjugate<const W: usize>(
    v_self: Term<W>,
    v_generator: Term<W>,
    v_angle: f64,
) -> Expansion<W> {
    let v_0 = (v_self).bits;
    let v_1 = (v_generator).bits;
    let v_2 = 1i64;
    let v_3 = (v_1).shift(1i64, false);
    let v_4 = (v_0).and(v_3);
    let v_5 = 0i64;
    let v_6 = 2i64;
    let v_7 = (v_4).count_stride(0i64, 2i64);
    let v_8 = (v_self).bits;
    let v_9 = 1i64;
    let v_10 = (v_8).shift(1i64, false);
    let v_11 = (v_generator).bits;
    let v_12 = (v_10).and(v_11);
    let v_13 = 0i64;
    let v_14 = 2i64;
    let v_15 = (v_12).count_stride(0i64, 2i64);
    let v_16 = ((v_7) + (v_15));
    let v_17 = 2i64;
    let v_18 = (v_16).rem_euclid(2i64);
    let v_19 = 0i64;
    let v_20 = ((v_18) == (0i64));
    if v_20 {
        let v_21 = action::term(v_self);
        return v_21.clone();
    } else {
    }
    let v_22 = (v_angle).cos();
    let v_23 = Complex64::new((v_22) as f64, 0.0);
    let v_24 = action::term(v_self);
    let v_25 = action::scale(v_23, v_24.clone());
    let v_26 = 1i64;
    let v_27 = 2i64;
    let v_28 = (v_self).bits;
    let v_29 = (v_self).bits;
    let v_30 = 1i64;
    let v_31 = (v_29).shift(1i64, false);
    let v_32 = (v_28).and(v_31);
    let v_33 = 0i64;
    let v_34 = 2i64;
    let v_35 = (v_32).count_stride(0i64, 2i64);
    let v_36 = (v_generator).bits;
    let v_37 = (v_generator).bits;
    let v_38 = 1i64;
    let v_39 = (v_37).shift(1i64, false);
    let v_40 = (v_36).and(v_39);
    let v_41 = 0i64;
    let v_42 = 2i64;
    let v_43 = (v_40).count_stride(0i64, 2i64);
    let v_44 = ((v_35) + (v_43));
    let v_45 = (v_self).bits;
    let v_46 = (v_generator).bits;
    let v_47 = (v_45).xor(v_46);
    let v_48 = (v_self).bits;
    let v_49 = 1i64;
    let v_50 = (v_48).shift(1i64, false);
    let v_51 = (v_generator).bits;
    let v_52 = 1i64;
    let v_53 = (v_51).shift(1i64, false);
    let v_54 = (v_50).xor(v_53);
    let v_55 = (v_47).and(v_54);
    let v_56 = 0i64;
    let v_57 = 2i64;
    let v_58 = (v_55).count_stride(0i64, 2i64);
    let v_59 = ((v_44) - (v_58));
    let v_60 = 2i64;
    let v_61 = (v_self).bits;
    let v_62 = 1i64;
    let v_63 = (v_61).shift(1i64, false);
    let v_64 = (v_generator).bits;
    let v_65 = (v_63).and(v_64);
    let v_66 = 0i64;
    let v_67 = 2i64;
    let v_68 = (v_65).count_stride(0i64, 2i64);
    let v_69 = ((2i64) * (v_68));
    let v_70 = ((v_59) + (v_69));
    let v_71 = 1i64;
    let v_72 = ((v_70) - (1i64));
    let v_73 = 1i64;
    let v_74 = ((v_72) >> (1i64));
    let v_75 = 1i64;
    let v_76 = ((v_74) & (1i64));
    let v_77 = ((2i64) * (v_76));
    let v_78 = ((1i64) - (v_77));
    let v_79 = (v_angle).sin();
    let v_80 = (((v_78) as f64) * (v_79));
    let v_81 = Complex64::new((v_80) as f64, 0.0);
    let v_82 = (v_self).bits;
    let v_83 = (v_generator).bits;
    let v_84 = (v_82).xor(v_83);
    let v_85 = (v_self).with_bits(v_84);
    let v_86 = action::term(v_85);
    let v_87 = action::scale(v_81, v_86.clone());
    let v_88 = action::add(v_25.clone(), v_87.clone());
    return v_88.clone();
}

#[inline(always)]
fn basis_product_emit<const W: usize>(
    v_self: Term<W>,
    v_other: Term<W>,
    mut emit: impl FnMut(Term<W>, Complex64),
) {
    let v_0 = Complex64::new(0.0, 1.0);
    let v_1 = (v_self).bits;
    let v_2 = (v_self).bits;
    let v_3 = 1i64;
    let v_4 = (v_2).shift(1i64, false);
    let v_5 = (v_1).and(v_4);
    let v_6 = 0i64;
    let v_7 = 2i64;
    let v_8 = (v_5).count_stride(0i64, 2i64);
    let v_9 = (v_other).bits;
    let v_10 = (v_other).bits;
    let v_11 = 1i64;
    let v_12 = (v_10).shift(1i64, false);
    let v_13 = (v_9).and(v_12);
    let v_14 = 0i64;
    let v_15 = 2i64;
    let v_16 = (v_13).count_stride(0i64, 2i64);
    let v_17 = ((v_8) + (v_16));
    let v_18 = (v_self).bits;
    let v_19 = (v_other).bits;
    let v_20 = (v_18).xor(v_19);
    let v_21 = (v_self).bits;
    let v_22 = 1i64;
    let v_23 = (v_21).shift(1i64, false);
    let v_24 = (v_other).bits;
    let v_25 = 1i64;
    let v_26 = (v_24).shift(1i64, false);
    let v_27 = (v_23).xor(v_26);
    let v_28 = (v_20).and(v_27);
    let v_29 = 0i64;
    let v_30 = 2i64;
    let v_31 = (v_28).count_stride(0i64, 2i64);
    let v_32 = ((v_17) - (v_31));
    let v_33 = 2i64;
    let v_34 = (v_self).bits;
    let v_35 = 1i64;
    let v_36 = (v_34).shift(1i64, false);
    let v_37 = (v_other).bits;
    let v_38 = (v_36).and(v_37);
    let v_39 = 0i64;
    let v_40 = 2i64;
    let v_41 = (v_38).count_stride(0i64, 2i64);
    let v_42 = ((2i64) * (v_41));
    let v_43 = ((v_32) + (v_42));
    let v_44 = 4i64;
    let v_45 = (v_43).rem_euclid(4i64);
    let v_46 = ([
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 1.0),
        Complex64::new(-1.0, 0.0),
        Complex64::new(-0.0, -1.0),
    ])[((v_45).rem_euclid(4)) as usize];
    let v_47 = (v_self).bits;
    let v_48 = (v_other).bits;
    let v_49 = (v_47).xor(v_48);
    let v_50 = (v_self).with_bits(v_49);
    emit(v_50, v_46);
    return;
}

#[inline(always)]
fn basis_adjoint_emit<const W: usize>(v_self: Term<W>, mut emit: impl FnMut(Term<W>, Complex64)) {
    emit(v_self, Complex64::new(1.0, 0.0));
    return;
}

#[inline(always)]
fn basis_conjugate_emit<const W: usize>(
    v_self: Term<W>,
    v_generator: Term<W>,
    v_angle: f64,
    v__gate0: f64,
    v__gate1: Mask<W>,
    v__gate2: i64,
    v__gate3: f64,
    mut emit: impl FnMut(Term<W>, Complex64),
) {
    let v_0 = (v_self).bits;
    let v_1 = (v_generator).bits;
    let v_2 = 1i64;
    let v_3 = (v_0).and(v__gate1);
    let v_4 = 0i64;
    let v_5 = 2i64;
    let v_6 = (v_3).count_stride(0i64, 2i64);
    let v_7 = (v_self).bits;
    let v_8 = 1i64;
    let v_9 = (v_7).shift(1i64, false);
    let v_10 = (v_generator).bits;
    let v_11 = (v_9).and(v_10);
    let v_12 = 0i64;
    let v_13 = 2i64;
    let v_14 = (v_11).count_stride(0i64, 2i64);
    let v_15 = ((v_6) + (v_14));
    let v_16 = 2i64;
    let v_17 = (v_15).rem_euclid(2i64);
    let v_18 = 0i64;
    let v_19 = ((v_17) == (0i64));
    if v_19 {
        emit(v_self, Complex64::new(1.0, 0.0));
        return;
    } else {
    }
    let v_21 = Complex64::new((v__gate3) as f64, 0.0);
    let v_24 = 1i64;
    let v_25 = 2i64;
    let v_26 = (v_self).bits;
    let v_27 = (v_self).bits;
    let v_28 = 1i64;
    let v_29 = (v_27).shift(1i64, false);
    let v_30 = (v_26).and(v_29);
    let v_31 = 0i64;
    let v_32 = 2i64;
    let v_33 = (v_30).count_stride(0i64, 2i64);
    let v_34 = (v_generator).bits;
    let v_35 = (v_generator).bits;
    let v_36 = 1i64;
    let v_37 = ((v_33) + (v__gate2));
    let v_38 = (v_self).bits;
    let v_39 = (v_generator).bits;
    let v_40 = (v_38).xor(v_39);
    let v_41 = (v_self).bits;
    let v_42 = 1i64;
    let v_43 = (v_41).shift(1i64, false);
    let v_44 = (v_generator).bits;
    let v_45 = 1i64;
    let v_46 = (v_43).xor(v__gate1);
    let v_47 = (v_40).and(v_46);
    let v_48 = 0i64;
    let v_49 = 2i64;
    let v_50 = (v_47).count_stride(0i64, 2i64);
    let v_51 = ((v_37) - (v_50));
    let v_52 = 2i64;
    let v_53 = (v_self).bits;
    let v_54 = 1i64;
    let v_55 = (v_53).shift(1i64, false);
    let v_56 = (v_generator).bits;
    let v_57 = (v_55).and(v_56);
    let v_58 = 0i64;
    let v_59 = 2i64;
    let v_60 = (v_57).count_stride(0i64, 2i64);
    let v_61 = ((2i64) * (v_60));
    let v_62 = ((v_51) + (v_61));
    let v_63 = 1i64;
    let v_64 = ((v_62) - (1i64));
    let v_65 = 1i64;
    let v_66 = ((v_64) >> (1i64));
    let v_67 = 1i64;
    let v_68 = ((v_66) & (1i64));
    let v_69 = ((2i64) * (v_68));
    let v_70 = ((1i64) - (v_69));
    let v_71 = (((v_70) as f64) * (v__gate0));
    let v_72 = Complex64::new((v_71) as f64, 0.0);
    let v_73 = (v_self).bits;
    let v_74 = (v_generator).bits;
    let v_75 = (v_73).xor(v_74);
    let v_76 = (v_self).with_bits(v_75);
    emit(v_self, v_21);
    emit(v_76, v_72);
    return;
}

#[inline(always)]
fn basis_selected_conjugate_emit<const W: usize>(
    v_self: Term<W>,
    v_generator: Term<W>,
    v_angle: f64,
    v__gate0: f64,
    v__gate1: Mask<W>,
    v__gate2: i64,
    v__gate3: f64,
    mut emit: impl FnMut(Term<W>, Complex64),
) {
    let v_0 = (v_generator).bits;
    let v_1 = 1i64;
    let v_2 = Complex64::new((v__gate3) as f64, 0.0);
    let v_5 = 1i64;
    let v_6 = 2i64;
    let v_7 = (v_self).bits;
    let v_8 = (v_self).bits;
    let v_9 = 1i64;
    let v_10 = (v_8).shift(1i64, false);
    let v_11 = (v_7).and(v_10);
    let v_12 = 0i64;
    let v_13 = 2i64;
    let v_14 = (v_11).count_stride(0i64, 2i64);
    let v_15 = (v_generator).bits;
    let v_16 = (v_generator).bits;
    let v_17 = 1i64;
    let v_18 = ((v_14) + (v__gate2));
    let v_19 = (v_self).bits;
    let v_20 = (v_generator).bits;
    let v_21 = (v_19).xor(v_20);
    let v_22 = (v_self).bits;
    let v_23 = 1i64;
    let v_24 = (v_22).shift(1i64, false);
    let v_25 = (v_generator).bits;
    let v_26 = 1i64;
    let v_27 = (v_24).xor(v__gate1);
    let v_28 = (v_21).and(v_27);
    let v_29 = 0i64;
    let v_30 = 2i64;
    let v_31 = (v_28).count_stride(0i64, 2i64);
    let v_32 = ((v_18) - (v_31));
    let v_33 = 2i64;
    let v_34 = (v_self).bits;
    let v_35 = 1i64;
    let v_36 = (v_34).shift(1i64, false);
    let v_37 = (v_generator).bits;
    let v_38 = (v_36).and(v_37);
    let v_39 = 0i64;
    let v_40 = 2i64;
    let v_41 = (v_38).count_stride(0i64, 2i64);
    let v_42 = ((2i64) * (v_41));
    let v_43 = ((v_32) + (v_42));
    let v_44 = 1i64;
    let v_45 = ((v_43) - (1i64));
    let v_46 = 1i64;
    let v_47 = ((v_45) >> (1i64));
    let v_48 = 1i64;
    let v_49 = ((v_47) & (1i64));
    let v_50 = ((2i64) * (v_49));
    let v_51 = ((1i64) - (v_50));
    let v_52 = (((v_51) as f64) * (v__gate0));
    let v_53 = Complex64::new((v_52) as f64, 0.0);
    let v_54 = (v_self).bits;
    let v_55 = (v_generator).bits;
    let v_56 = (v_54).xor(v_55);
    let v_57 = (v_self).with_bits(v_56);
    emit(v_self, v_2);
    emit(v_57, v_53);
    return;
}

#[inline(always)]
fn make_term<const W: usize>(words: [u64; W], n: usize) -> Term<W> {
    Term {
        bits: Mask::new(words, n * 2),
        n_units: n as i64,
    }
}

#[inline(always)]
fn row_term<const W: usize>(key: &BasisString<W>, ctx: &ActionContext<W>) -> Term<W> {
    Term {
        bits: Mask {
            words: *key.words(),
            n_bits: ctx.term.bits.n_bits,
        },
        n_units: ctx.term.n_units,
    }
}

/// Generated eager general-action implementation of the basis.
pub struct Compiled;
/// Prepared generator, angle and derived gate values for one action.
pub struct ActionContext<const W: usize> {
    generator: BasisString<W>,
    term: Term<W>,
    angle: f64,

    fold: Option<LinearFold<W>>,
    _gate0: f64,
    _gate1: Mask<W>,
    _gate2: i64,
    _gate3: f64,
}

impl<const W: usize> Basis<W> for Compiled {
    const BITS_PER_UNIT: usize = 2;
    const MAX_POSITIONS_PER_WEIGHT: Option<usize> = Some(2);
    const KIND: BasisKind = BasisKind::Pauli;
    const HAS_GENERATOR_PHASE: bool = false;
    #[inline(always)]
    fn canonical_key(t: &BasisString<W>, n: usize) -> BasisString<W> {
        BasisString::from_words(Mask::new(*t.words(), n * 2).words)
    }
    type GenContext = ActionContext<W>;
    type Rotation = NoRotation<ActionContext<W>>;

    fn prepare_action(
        g: &BasisString<W>,
        n: usize,
        theta: f64,
        n_terms: usize,
    ) -> Self::GenContext {
        let mut v_self = make_term([0; W], n);
        let v_generator = make_term(*g.words(), n);
        let v_angle = theta;
        let fold = if n_terms >= n * 2 * 2 && basis_commutes::<W>(v_self, v_generator) {
            let mut mask = ((Mask::<W>::new([0x5555_5555_5555_5555u64; W], n * 2 + 0))
                .and(((v_generator).bits).shift(1i64, false)))
            .xor(
                ((Mask::<W>::new([0x5555_5555_5555_5555u64; W], n * 2 + 0))
                    .and((v_generator).bits))
                .shift(1i64, true),
            );
            let parity = mask.count() as usize > n * 2 / 2;
            if parity {
                mask = mask.invert();
            }
            Some(LinearFold::z2(BasisString::from_words(mask.words), parity))
        } else {
            None
        };
        ActionContext {
            generator: *g,
            term: v_generator,
            angle: theta,

            fold,
            _gate0: (v_angle).sin(),
            _gate1: ((v_generator).bits).shift(1i64, false),
            _gate2: (((v_generator).bits).and(((v_generator).bits).shift(1i64, false)))
                .count_stride(0i64, 2i64),
            _gate3: (v_angle).cos(),
        }
    }
    fn action_fold(ctx: &Self::GenContext) -> Option<&LinearFold<W>> {
        ctx.fold.as_ref()
    }
    fn generator(ctx: &Self::GenContext) -> &BasisString<W> {
        &ctx.generator
    }

    #[inline(always)]
    fn weight(t: &BasisString<W>, n: usize) -> u32 {
        basis_weight(make_term(*t.words(), n)) as u32
    }
    #[inline(always)]
    fn trace(t: &BasisString<W>, n: usize, state: &[u64]) -> f64 {
        Self::overlap(t, n, state).re
    }
    #[inline(always)]
    fn overlap(t: &BasisString<W>, n: usize, state: &[u64]) -> Complex64 {
        let mut words = [0; W];
        let len = state.len().min(W);
        words[..len].copy_from_slice(&state[..len]);
        basis_overlap(make_term(*t.words(), n), Mask::new(words, n))
    }
    #[inline(always)]
    fn action(
        ctx: &Self::GenContext,
        t: &BasisString<W>,
        mut emit: impl FnMut(BasisString<W>, Complex64),
    ) {
        basis_conjugate_emit(
            row_term(t, ctx),
            ctx.term,
            ctx.angle,
            ctx._gate0,
            ctx._gate1,
            ctx._gate2,
            ctx._gate3,
            |term, factor| {
                emit(BasisString::from_words(term.bits.words), factor);
            },
        );
    }

    #[inline(always)]
    fn selected_action(
        ctx: &Self::GenContext,
        t: &BasisString<W>,
        mut emit: impl FnMut(BasisString<W>, Complex64),
    ) {
        basis_selected_conjugate_emit(
            row_term(t, ctx),
            ctx.term,
            ctx.angle,
            ctx._gate0,
            ctx._gate1,
            ctx._gate2,
            ctx._gate3,
            |term, factor| {
                emit(BasisString::from_words(term.bits.words), factor);
            },
        );
    }
}

/// Generated two-branch rotation implementation for the same algebra.
pub mod rotation_specialization {
    use super::*;

    #[inline(always)]
    fn basis_rotation_sign<const W: usize>(
        v_self: Term<W>,
        v_generator: Term<W>,
        v__gate0: Mask<W>,
        v__gate1: i64,
    ) -> i64 {
        let v_0 = 1i64;
        let v_1 = 2i64;
        let v_2 = (v_self).bits;
        let v_3 = (v_self).bits;
        let v_4 = 1i64;
        let v_5 = (v_3).shift(1i64, false);
        let v_6 = (v_2).and(v_5);
        let v_7 = 0i64;
        let v_8 = 2i64;
        let v_9 = (v_6).count_stride(0i64, 2i64);
        let v_10 = ((v_9) + (v__gate1));
        let v_11 = (v_self).bits;
        let v_12 = (v_generator).bits;
        let v_13 = (v_11).xor(v_12);
        let v_14 = (v_self).bits;
        let v_15 = 1i64;
        let v_16 = (v_14).shift(1i64, false);
        let v_17 = (v_16).xor(v__gate0);
        let v_18 = (v_13).and(v_17);
        let v_19 = 0i64;
        let v_20 = 2i64;
        let v_21 = (v_18).count_stride(0i64, 2i64);
        let v_22 = ((v_10) - (v_21));
        let v_23 = 2i64;
        let v_24 = (v_self).bits;
        let v_25 = 1i64;
        let v_26 = (v_24).shift(1i64, false);
        let v_27 = (v_generator).bits;
        let v_28 = (v_26).and(v_27);
        let v_29 = 0i64;
        let v_30 = 2i64;
        let v_31 = (v_28).count_stride(0i64, 2i64);
        let v_32 = ((2i64) * (v_31));
        let v_33 = ((v_22) + (v_32));
        let v_34 = 1i64;
        let v_35 = ((v_33) - (1i64));
        let v_36 = 1i64;
        let v_37 = ((v_35) >> (1i64));
        let v_38 = 1i64;
        let v_39 = ((v_37) & (1i64));
        let v_40 = ((2i64) * (v_39));
        let v_41 = ((1i64) - (v_40));
        return v_41;
    }
    #[inline(always)]
    fn basis_rotation_unchanged<const W: usize>(v_self: Term<W>, v_generator: Term<W>) -> bool {
        let v_0 = (v_self).bits;
        let v_1 = (v_generator).bits;
        let v_2 = 1i64;
        let v_3 = (v_1).shift(1i64, false);
        let v_4 = (v_0).and(v_3);
        let v_5 = 0i64;
        let v_6 = 2i64;
        let v_7 = (v_4).count_stride(0i64, 2i64);
        let v_8 = (v_self).bits;
        let v_9 = 1i64;
        let v_10 = (v_8).shift(1i64, false);
        let v_11 = (v_generator).bits;
        let v_12 = (v_10).and(v_11);
        let v_13 = 0i64;
        let v_14 = 2i64;
        let v_15 = (v_12).count_stride(0i64, 2i64);
        let v_16 = ((v_7) + (v_15));
        let v_17 = 2i64;
        let v_18 = (v_16).rem_euclid(2i64);
        let v_19 = 0i64;
        let v_20 = ((v_18) == (0i64));
        return v_20;
    }

    /// Rotation-specialized basis marker used by native term operations.
    pub struct Rotation;
    /// Prepared rotation action with a retained generator sign.
    pub struct Context<const W: usize> {
        inner: ActionContext<W>,
        sign: f64,
        _gate0: Mask<W>,
        _gate1: i64,
    }

    impl<const W: usize> Basis<W> for Rotation {
        const BITS_PER_UNIT: usize = <Compiled as Basis<W>>::BITS_PER_UNIT;
        const MAX_POSITIONS_PER_WEIGHT: Option<usize> =
            <Compiled as Basis<W>>::MAX_POSITIONS_PER_WEIGHT;
        const KIND: BasisKind = <Compiled as Basis<W>>::KIND;
        const STATE_BITS_PER_UNIT: usize = <Compiled as Basis<W>>::STATE_BITS_PER_UNIT;
        const HAS_KEEP: bool = <Compiled as Basis<W>>::HAS_KEEP;
        const HAS_NOISE_KEY: bool = <Compiled as Basis<W>>::HAS_NOISE_KEY;
        const HAS_NOISE_ACTION: bool = <Compiled as Basis<W>>::HAS_NOISE_ACTION;
        type GenContext = Context<W>;
        type Rotation = Self;

        fn canonical_key(t: &BasisString<W>, n: usize) -> BasisString<W> {
            Compiled::canonical_key(t, n)
        }

        fn prepare_action(
            g: &BasisString<W>,
            n: usize,
            theta: f64,
            count: usize,
        ) -> Self::GenContext {
            let mut ctx = Self::make_sized_gen_context(g, 1.0, n);
            ctx.inner = Compiled::prepare_action(g, n, theta, count);
            ctx
        }

        fn generator(ctx: &Self::GenContext) -> &BasisString<W> {
            &ctx.inner.generator
        }

        #[inline(always)]
        fn weight(t: &BasisString<W>, n: usize) -> u32 {
            Compiled::weight(t, n)
        }
        fn trace(t: &BasisString<W>, n: usize, state: &[u64]) -> f64 {
            Compiled::trace(t, n, state)
        }
        fn overlap(t: &BasisString<W>, n: usize, state: &[u64]) -> Complex64 {
            Compiled::overlap(t, n, state)
        }
        fn keep(t: &BasisString<W>, n: usize) -> i64 {
            Compiled::keep(t, n)
        }
        fn noise_key(t: &BasisString<W>, n: usize) -> i64 {
            Compiled::noise_key(t, n)
        }
        fn noise_action(
            ctx: &Self::GenContext,
            t: &BasisString<W>,
            emit: impl FnMut(BasisString<W>, Complex64),
        ) {
            Compiled::noise_action(&ctx.inner, t, emit)
        }
    }
    impl<const W: usize> RotationKernel<W> for Rotation {
        type Context = Context<W>;
        const SUPPORTS_FRAME: bool = true;

        fn make_signed_gen_context(g: &BasisString<W>, sign: f64) -> Self::Context {
            Self::make_sized_gen_context(g, sign, W * 64 / 2)
        }
        fn make_sized_gen_context(g: &BasisString<W>, sign: f64, n: usize) -> Self::Context {
            let v_self = make_term([0; W], n);
            let v_generator = make_term(*g.words(), n);
            Context {
                inner: Compiled::prepare_action(g, n, 0.0, usize::MAX),
                sign,
                _gate0: ((v_generator).bits).shift(1i64, false),
                _gate1: (((v_generator).bits).and(((v_generator).bits).shift(1i64, false)))
                    .count_stride(0i64, 2i64),
            }
        }
        #[inline(always)]
        fn anticommutes(ctx: &Self::Context, t: &BasisString<W>) -> bool {
            !basis_rotation_unchanged(row_term(t, &ctx.inner), ctx.inner.term)
        }
        fn fold_generator(ctx: &Self::Context) -> &BasisString<W> {
            &ctx.inner.generator
        }

        #[inline(always)]
        fn product(ctx: &Self::Context, t: &BasisString<W>) -> (BasisString<W>, Complex64) {
            let mut result = (BasisString::zero(), Complex64::new(0.0, 0.0));
            basis_product_emit(ctx.inner.term, row_term(t, &ctx.inner), |term, factor| {
                result = (BasisString::from_words(term.bits.words), factor * ctx.sign);
            });
            result
        }
        #[inline(always)]
        fn action_product(ctx: &Self::Context, t: &BasisString<W>) -> (BasisString<W>, Complex64) {
            let sign = basis_rotation_sign(
                row_term(t, &ctx.inner),
                ctx.inner.term,
                ctx._gate0,
                ctx._gate1,
            ) as f64;
            let key = BasisString::from_words(std::array::from_fn(|i| {
                t.words()[i] ^ ctx.inner.generator.words()[i]
            }));
            (key, Complex64::new(0.0, -sign * ctx.sign))
        }
        fn linear_fold(ctx: &Self::Context) -> Option<LinearFold<W>> {
            ctx.inner.fold.clone()
        }
    }
}
pub use rotation_specialization::Rotation;

/// Built-in basis alias with the generated rotation specialization.
pub type Pauli = Rotation;
