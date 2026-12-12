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
fn basis__phase_exponent<const W: usize>(v_self: Term<W>, v_other: Term<W>) -> i64 {
    let v_0 = (v_self).bits;
    let v_1 = (v_0).count();
    let v_2 = 1i64;
    let v_3 = ((v_1) >> (1i64));
    let v_4 = 1i64;
    let v_5 = ((v_3) & (1i64));
    let v_6 = (v_other).bits;
    let v_7 = (v_6).count();
    let v_8 = 1i64;
    let v_9 = ((v_7) >> (1i64));
    let v_10 = 1i64;
    let v_11 = ((v_9) & (1i64));
    let v_12 = ((v_5) + (v_11));
    let v_13 = (v_self).bits;
    let v_14 = (v_other).bits;
    let v_15 = (v_13).xor(v_14);
    let v_16 = (v_15).count();
    let v_17 = 1i64;
    let v_18 = ((v_16) >> (1i64));
    let v_19 = 1i64;
    let v_20 = ((v_18) & (1i64));
    let v_21 = ((v_12) - (v_20));
    let v_22 = 2i64;
    let v_23 = (v_self).bits;
    let v_24 = (v_other).bits;
    let v_25 = (v_24).prefix_parity();
    let v_26 = (v_23).and(v_25);
    let v_27 = (v_26).count();
    let v_28 = ((2i64) * (v_27));
    let v_29 = ((v_21) + (v_28));
    return v_29;
}

#[inline]
fn basis_product<const W: usize>(v_self: Term<W>, v_other: Term<W>) -> Expansion<W> {
    let v_0 = Complex64::new(0.0, 1.0);
    let v_1 = (v_self).bits;
    let v_2 = (v_1).count();
    let v_3 = 1i64;
    let v_4 = ((v_2) >> (1i64));
    let v_5 = 1i64;
    let v_6 = ((v_4) & (1i64));
    let v_7 = (v_other).bits;
    let v_8 = (v_7).count();
    let v_9 = 1i64;
    let v_10 = ((v_8) >> (1i64));
    let v_11 = 1i64;
    let v_12 = ((v_10) & (1i64));
    let v_13 = ((v_6) + (v_12));
    let v_14 = (v_self).bits;
    let v_15 = (v_other).bits;
    let v_16 = (v_14).xor(v_15);
    let v_17 = (v_16).count();
    let v_18 = 1i64;
    let v_19 = ((v_17) >> (1i64));
    let v_20 = 1i64;
    let v_21 = ((v_19) & (1i64));
    let v_22 = ((v_13) - (v_21));
    let v_23 = 2i64;
    let v_24 = (v_self).bits;
    let v_25 = (v_other).bits;
    let v_26 = (v_25).prefix_parity();
    let v_27 = (v_24).and(v_26);
    let v_28 = (v_27).count();
    let v_29 = ((2i64) * (v_28));
    let v_30 = ((v_22) + (v_29));
    let v_31 = 4i64;
    let v_32 = (v_30).rem_euclid(4i64);
    let v_33 = ([
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 1.0),
        Complex64::new(-1.0, 0.0),
        Complex64::new(-0.0, -1.0),
    ])[((v_32).rem_euclid(4)) as usize];
    let v_34 = (v_self).bits;
    let v_35 = (v_other).bits;
    let v_36 = (v_34).xor(v_35);
    let v_37 = (v_self).with_bits(v_36);
    let v_38 = action::term(v_37);
    let v_39 = action::scale(v_33, v_38.clone());
    return v_39.clone();
}

#[inline]
fn basis_adjoint<const W: usize>(v_self: Term<W>) -> Expansion<W> {
    let v_0 = action::term(v_self);
    return v_0.clone();
}

#[inline(always)]
fn basis_weight<const W: usize>(v_self: Term<W>) -> i64 {
    let v_0 = (v_self).bits;
    let v_1 = 0i64;
    let v_2 = (v_self).n_units;
    let v_3 = 2i64;
    let v_4 = ((v_2) * (2i64));
    let v_5 = 2i64;
    let v_6 = (v_0).slice(0i64, v_4, 2i64);
    let v_7 = (v_self).bits;
    let v_8 = 1i64;
    let v_9 = (v_self).n_units;
    let v_10 = 2i64;
    let v_11 = ((v_9) * (2i64));
    let v_12 = 2i64;
    let v_13 = (v_7).slice(1i64, v_11, 2i64);
    let v_14 = (v_6).xor(v_13);
    let v_15 = (v_14).prefix_parity();
    let v_16 = (v_self).bits;
    let v_17 = 0i64;
    let v_18 = (v_self).n_units;
    let v_19 = 2i64;
    let v_20 = ((v_18) * (2i64));
    let v_21 = 2i64;
    let v_22 = (v_16).slice(0i64, v_20, 2i64);
    let v_23 = (v_self).bits;
    let v_24 = 1i64;
    let v_25 = (v_self).n_units;
    let v_26 = 2i64;
    let v_27 = ((v_25) * (2i64));
    let v_28 = 2i64;
    let v_29 = (v_23).slice(1i64, v_27, 2i64);
    let v_30 = (v_22).xor(v_29);
    let v_31 = (v_15).xor(v_30);
    let v_32 = (v_self).bits;
    let v_33 = (v_self).bits;
    let v_34 = 1i64;
    let v_35 = (v_33).shift(1i64, false);
    let v_36 = (v_32).xor(v_35);
    let v_37 = 0i64;
    let v_38 = 2i64;
    let v_39 = (v_36).count_stride(0i64, 2i64);
    let v_40 = 2i64;
    let v_41 = (v_39).rem_euclid(2i64);
    let v_42 = 1i64;
    let v_43 = ((v_41) == (1i64));
    let (v_44) = if v_43 {
        let v_45 = (v_self).bits;
        let v_46 = 0i64;
        let v_47 = (v_self).n_units;
        let v_48 = 2i64;
        let v_49 = ((v_47) * (2i64));
        let v_50 = 2i64;
        let v_51 = (v_45).slice(0i64, v_49, 2i64);
        let v_52 = (v_self).bits;
        let v_53 = 1i64;
        let v_54 = (v_self).n_units;
        let v_55 = 2i64;
        let v_56 = ((v_54) * (2i64));
        let v_57 = 2i64;
        let v_58 = (v_52).slice(1i64, v_56, 2i64);
        let v_59 = (v_51).xor(v_58);
        let v_60 = (v_59).prefix_parity();
        let v_61 = (v_self).bits;
        let v_62 = 0i64;
        let v_63 = (v_self).n_units;
        let v_64 = 2i64;
        let v_65 = ((v_63) * (2i64));
        let v_66 = 2i64;
        let v_67 = (v_61).slice(0i64, v_65, 2i64);
        let v_68 = (v_self).bits;
        let v_69 = 1i64;
        let v_70 = (v_self).n_units;
        let v_71 = 2i64;
        let v_72 = ((v_70) * (2i64));
        let v_73 = 2i64;
        let v_74 = (v_68).slice(1i64, v_72, 2i64);
        let v_75 = (v_67).xor(v_74);
        let v_76 = (v_60).xor(v_75);
        let v_77 = (v_76).invert();
        v_77
    } else {
        v_31
    };
    let v_78 = (v_self).bits;
    let v_79 = 0i64;
    let v_80 = (v_self).n_units;
    let v_81 = 2i64;
    let v_82 = ((v_80) * (2i64));
    let v_83 = 2i64;
    let v_84 = (v_78).slice(0i64, v_82, 2i64);
    let v_85 = (v_self).bits;
    let v_86 = 1i64;
    let v_87 = (v_self).n_units;
    let v_88 = 2i64;
    let v_89 = ((v_87) * (2i64));
    let v_90 = 2i64;
    let v_91 = (v_85).slice(1i64, v_89, 2i64);
    let v_92 = (v_84).xor(v_91);
    let v_93 = (v_self).bits;
    let v_94 = 0i64;
    let v_95 = (v_self).n_units;
    let v_96 = 2i64;
    let v_97 = ((v_95) * (2i64));
    let v_98 = 2i64;
    let v_99 = (v_93).slice(0i64, v_97, 2i64);
    let v_100 = (v_self).bits;
    let v_101 = 1i64;
    let v_102 = (v_self).n_units;
    let v_103 = 2i64;
    let v_104 = ((v_102) * (2i64));
    let v_105 = 2i64;
    let v_106 = (v_100).slice(1i64, v_104, 2i64);
    let v_107 = (v_99).or(v_106);
    let v_108 = (v_107).xor(v_44);
    let v_109 = (v_92).or(v_108);
    let v_110 = (v_109).count();
    return v_110;
}

#[inline(always)]
fn basis_overlap<const W: usize>(v_self: Term<W>, v_state: Mask<W>) -> Complex64 {
    let v_0 = (v_self).bits;
    let v_1 = (v_self).bits;
    let v_2 = 1i64;
    let v_3 = (v_1).shift(1i64, false);
    let v_4 = (v_0).xor(v_3);
    let v_5 = 0i64;
    let v_6 = 2i64;
    let v_7 = (v_4).any_stride(0i64, 2i64);
    if v_7 {
        let v_8 = 0i64;
        let v_9 = Complex64::new((0i64) as f64, 0.0);
        return v_9;
    } else {
    }
    let v_10 = 1i64;
    let v_11 = (-(1i64));
    let v_12 = (v_self).bits;
    let v_13 = (v_self).bits;
    let v_14 = 1i64;
    let v_15 = (v_13).shift(1i64, false);
    let v_16 = (v_12).and(v_15);
    let v_17 = 0i64;
    let v_18 = 2i64;
    let v_19 = (v_16).count_stride(0i64, 2i64);
    let v_20 = 1i64;
    let v_21 = ((v_19) >> (1i64));
    let v_22 = (v_self).bits;
    let v_23 = 0i64;
    let v_24 = (v_self).n_units;
    let v_25 = 2i64;
    let v_26 = ((v_24) * (2i64));
    let v_27 = 2i64;
    let v_28 = (v_22).slice(0i64, v_26, 2i64);
    let v_29 = (v_self).bits;
    let v_30 = 1i64;
    let v_31 = (v_self).n_units;
    let v_32 = 2i64;
    let v_33 = ((v_31) * (2i64));
    let v_34 = 2i64;
    let v_35 = (v_29).slice(1i64, v_33, 2i64);
    let v_36 = (v_28).and(v_35);
    let v_37 = (v_state).invert();
    let v_38 = (v_36).and(v_37);
    let v_39 = (v_38).count();
    let v_40 = ((v_21) + (v_39));
    let v_41 =
        ([Complex64::new(1.0, 0.0), Complex64::new(-1.0, -0.0)])[((v_40).rem_euclid(2)) as usize];
    return v_41;
}

#[inline(always)]
fn basis_commutes<const W: usize>(v_self: Term<W>, v_other: Term<W>) -> bool {
    let v_0 = (v_self).bits;
    let v_1 = (v_0).count();
    let v_2 = (v_other).bits;
    let v_3 = (v_2).count();
    let v_4 = ((v_1) * (v_3));
    let v_5 = (v_self).bits;
    let v_6 = (v_other).bits;
    let v_7 = (v_5).and(v_6);
    let v_8 = (v_7).count();
    let v_9 = ((v_4) + (v_8));
    let v_10 = 2i64;
    let v_11 = (v_9).rem_euclid(2i64);
    let v_12 = 0i64;
    let v_13 = ((v_11) == (0i64));
    return v_13;
}

#[inline]
fn basis_conjugate<const W: usize>(
    v_self: Term<W>,
    v_generator: Term<W>,
    v_angle: f64,
) -> Expansion<W> {
    let v_0 = (v_self).bits;
    let v_1 = (v_0).count();
    let v_2 = (v_generator).bits;
    let v_3 = (v_2).count();
    let v_4 = ((v_1) * (v_3));
    let v_5 = (v_self).bits;
    let v_6 = (v_generator).bits;
    let v_7 = (v_5).and(v_6);
    let v_8 = (v_7).count();
    let v_9 = ((v_4) + (v_8));
    let v_10 = 2i64;
    let v_11 = (v_9).rem_euclid(2i64);
    let v_12 = 0i64;
    let v_13 = ((v_11) == (0i64));
    if v_13 {
        let v_14 = action::term(v_self);
        return v_14.clone();
    } else {
    }
    let v_15 = (v_angle).cos();
    let v_16 = Complex64::new((v_15) as f64, 0.0);
    let v_17 = action::term(v_self);
    let v_18 = action::scale(v_16, v_17.clone());
    let v_19 = 1i64;
    let v_20 = 2i64;
    let v_21 = (v_self).bits;
    let v_22 = (v_21).count();
    let v_23 = 1i64;
    let v_24 = ((v_22) >> (1i64));
    let v_25 = 1i64;
    let v_26 = ((v_24) & (1i64));
    let v_27 = (v_generator).bits;
    let v_28 = (v_27).count();
    let v_29 = 1i64;
    let v_30 = ((v_28) >> (1i64));
    let v_31 = 1i64;
    let v_32 = ((v_30) & (1i64));
    let v_33 = ((v_26) + (v_32));
    let v_34 = (v_self).bits;
    let v_35 = (v_generator).bits;
    let v_36 = (v_34).xor(v_35);
    let v_37 = (v_36).count();
    let v_38 = 1i64;
    let v_39 = ((v_37) >> (1i64));
    let v_40 = 1i64;
    let v_41 = ((v_39) & (1i64));
    let v_42 = ((v_33) - (v_41));
    let v_43 = 2i64;
    let v_44 = (v_self).bits;
    let v_45 = (v_generator).bits;
    let v_46 = (v_45).prefix_parity();
    let v_47 = (v_44).and(v_46);
    let v_48 = (v_47).count();
    let v_49 = ((2i64) * (v_48));
    let v_50 = ((v_42) + (v_49));
    let v_51 = 1i64;
    let v_52 = ((v_50) - (1i64));
    let v_53 = 1i64;
    let v_54 = ((v_52) >> (1i64));
    let v_55 = 1i64;
    let v_56 = ((v_54) & (1i64));
    let v_57 = ((2i64) * (v_56));
    let v_58 = ((1i64) - (v_57));
    let v_59 = (v_angle).sin();
    let v_60 = (((v_58) as f64) * (v_59));
    let v_61 = Complex64::new((v_60) as f64, 0.0);
    let v_62 = (v_self).bits;
    let v_63 = (v_generator).bits;
    let v_64 = (v_62).xor(v_63);
    let v_65 = (v_self).with_bits(v_64);
    let v_66 = action::term(v_65);
    let v_67 = action::scale(v_61, v_66.clone());
    let v_68 = action::add(v_18.clone(), v_67.clone());
    return v_68.clone();
}

#[inline(always)]
fn basis_product_emit<const W: usize>(
    v_self: Term<W>,
    v_other: Term<W>,
    mut emit: impl FnMut(Term<W>, Complex64),
) {
    let v_0 = Complex64::new(0.0, 1.0);
    let v_1 = (v_self).bits;
    let v_2 = (v_1).count();
    let v_3 = 1i64;
    let v_4 = ((v_2) >> (1i64));
    let v_5 = 1i64;
    let v_6 = ((v_4) & (1i64));
    let v_7 = (v_other).bits;
    let v_8 = (v_7).count();
    let v_9 = 1i64;
    let v_10 = ((v_8) >> (1i64));
    let v_11 = 1i64;
    let v_12 = ((v_10) & (1i64));
    let v_13 = ((v_6) + (v_12));
    let v_14 = (v_self).bits;
    let v_15 = (v_other).bits;
    let v_16 = (v_14).xor(v_15);
    let v_17 = (v_16).count();
    let v_18 = 1i64;
    let v_19 = ((v_17) >> (1i64));
    let v_20 = 1i64;
    let v_21 = ((v_19) & (1i64));
    let v_22 = ((v_13) - (v_21));
    let v_23 = 2i64;
    let v_24 = (v_self).bits;
    let v_25 = (v_other).bits;
    let v_26 = (v_25).prefix_parity();
    let v_27 = (v_24).and(v_26);
    let v_28 = (v_27).count();
    let v_29 = ((2i64) * (v_28));
    let v_30 = ((v_22) + (v_29));
    let v_31 = 4i64;
    let v_32 = (v_30).rem_euclid(4i64);
    let v_33 = ([
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 1.0),
        Complex64::new(-1.0, 0.0),
        Complex64::new(-0.0, -1.0),
    ])[((v_32).rem_euclid(4)) as usize];
    let v_34 = (v_self).bits;
    let v_35 = (v_other).bits;
    let v_36 = (v_34).xor(v_35);
    let v_37 = (v_self).with_bits(v_36);
    emit(v_37, v_33);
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
    v__gate4: i64,
    mut emit: impl FnMut(Term<W>, Complex64),
) {
    let v_0 = (v_self).bits;
    let v_1 = (v_0).count();
    let v_2 = ((v_1) * (v__gate4));
    let v_3 = (v_self).bits;
    let v_4 = (v_generator).bits;
    let v_5 = (v_3).and(v_4);
    let v_6 = (v_5).count();
    let v_7 = ((v_2) + (v_6));
    let v_8 = 2i64;
    let v_9 = (v_7).rem_euclid(2i64);
    let v_10 = 0i64;
    let v_11 = ((v_9) == (0i64));
    if v_11 {
        emit(v_self, Complex64::new(1.0, 0.0));
        return;
    } else {
    }
    let v_13 = Complex64::new((v__gate3) as f64, 0.0);
    let v_16 = 1i64;
    let v_17 = 2i64;
    let v_18 = (v_self).bits;
    let v_19 = (v_18).count();
    let v_20 = 1i64;
    let v_21 = ((v_19) >> (1i64));
    let v_22 = 1i64;
    let v_23 = ((v_21) & (1i64));
    let v_24 = ((v_23) + (v__gate2));
    let v_25 = (v_self).bits;
    let v_26 = (v_generator).bits;
    let v_27 = (v_25).xor(v_26);
    let v_28 = (v_27).count();
    let v_29 = 1i64;
    let v_30 = ((v_28) >> (1i64));
    let v_31 = 1i64;
    let v_32 = ((v_30) & (1i64));
    let v_33 = ((v_24) - (v_32));
    let v_34 = 2i64;
    let v_35 = (v_self).bits;
    let v_36 = (v_35).and(v__gate1);
    let v_37 = (v_36).count();
    let v_38 = ((2i64) * (v_37));
    let v_39 = ((v_33) + (v_38));
    let v_40 = 1i64;
    let v_41 = ((v_39) - (1i64));
    let v_42 = 1i64;
    let v_43 = ((v_41) >> (1i64));
    let v_44 = 1i64;
    let v_45 = ((v_43) & (1i64));
    let v_46 = ((2i64) * (v_45));
    let v_47 = ((1i64) - (v_46));
    let v_48 = (((v_47) as f64) * (v__gate0));
    let v_49 = Complex64::new((v_48) as f64, 0.0);
    let v_50 = (v_self).bits;
    let v_51 = (v_generator).bits;
    let v_52 = (v_50).xor(v_51);
    let v_53 = (v_self).with_bits(v_52);
    emit(v_self, v_13);
    emit(v_53, v_49);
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
    v__gate4: i64,
    mut emit: impl FnMut(Term<W>, Complex64),
) {
    let v_0 = Complex64::new((v__gate3) as f64, 0.0);
    let v_3 = 1i64;
    let v_4 = 2i64;
    let v_5 = (v_self).bits;
    let v_6 = (v_5).count();
    let v_7 = 1i64;
    let v_8 = ((v_6) >> (1i64));
    let v_9 = 1i64;
    let v_10 = ((v_8) & (1i64));
    let v_11 = ((v_10) + (v__gate2));
    let v_12 = (v_self).bits;
    let v_13 = (v_generator).bits;
    let v_14 = (v_12).xor(v_13);
    let v_15 = (v_14).count();
    let v_16 = 1i64;
    let v_17 = ((v_15) >> (1i64));
    let v_18 = 1i64;
    let v_19 = ((v_17) & (1i64));
    let v_20 = ((v_11) - (v_19));
    let v_21 = 2i64;
    let v_22 = (v_self).bits;
    let v_23 = (v_22).and(v__gate1);
    let v_24 = (v_23).count();
    let v_25 = ((2i64) * (v_24));
    let v_26 = ((v_20) + (v_25));
    let v_27 = 1i64;
    let v_28 = ((v_26) - (1i64));
    let v_29 = 1i64;
    let v_30 = ((v_28) >> (1i64));
    let v_31 = 1i64;
    let v_32 = ((v_30) & (1i64));
    let v_33 = ((2i64) * (v_32));
    let v_34 = ((1i64) - (v_33));
    let v_35 = (((v_34) as f64) * (v__gate0));
    let v_36 = Complex64::new((v_35) as f64, 0.0);
    let v_37 = (v_self).bits;
    let v_38 = (v_generator).bits;
    let v_39 = (v_37).xor(v_38);
    let v_40 = (v_self).with_bits(v_39);
    emit(v_self, v_0);
    emit(v_40, v_36);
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
    _gate4: i64,
}

impl<const W: usize> Basis<W> for Compiled {
    const BITS_PER_UNIT: usize = 2;
    const MAX_POSITIONS_PER_WEIGHT: Option<usize> = None;
    const KIND: BasisKind = BasisKind::Majorana;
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
            let mut mask = (if (((v_generator).bits).count()) & 1 == 1 {
                Mask::<W>::new([u64::MAX; W], n * 2 + 0)
            } else {
                Mask::<W>::new([0; W], n * 2)
            })
            .xor((Mask::<W>::new([u64::MAX; W], n * 2 + 0)).and((v_generator).bits));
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
            _gate1: ((v_generator).bits).prefix_parity(),
            _gate2: (((((v_generator).bits).count()) >> (1i64)) & (1i64)),
            _gate3: (v_angle).cos(),
            _gate4: ((v_generator).bits).count(),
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
            ctx._gate4,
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
            ctx._gate4,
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
        let v_3 = (v_2).count();
        let v_4 = 1i64;
        let v_5 = ((v_3) >> (1i64));
        let v_6 = 1i64;
        let v_7 = ((v_5) & (1i64));
        let v_8 = ((v_7) + (v__gate1));
        let v_9 = (v_self).bits;
        let v_10 = (v_generator).bits;
        let v_11 = (v_9).xor(v_10);
        let v_12 = (v_11).count();
        let v_13 = 1i64;
        let v_14 = ((v_12) >> (1i64));
        let v_15 = 1i64;
        let v_16 = ((v_14) & (1i64));
        let v_17 = ((v_8) - (v_16));
        let v_18 = 2i64;
        let v_19 = (v_self).bits;
        let v_20 = (v_19).and(v__gate0);
        let v_21 = (v_20).count();
        let v_22 = ((2i64) * (v_21));
        let v_23 = ((v_17) + (v_22));
        let v_24 = 1i64;
        let v_25 = ((v_23) - (1i64));
        let v_26 = 1i64;
        let v_27 = ((v_25) >> (1i64));
        let v_28 = 1i64;
        let v_29 = ((v_27) & (1i64));
        let v_30 = ((2i64) * (v_29));
        let v_31 = ((1i64) - (v_30));
        return v_31;
    }
    #[inline(always)]
    fn basis_rotation_unchanged<const W: usize>(v_self: Term<W>, v_generator: Term<W>) -> bool {
        let v_0 = (v_self).bits;
        let v_1 = (v_0).count();
        let v_2 = (v_generator).bits;
        let v_3 = (v_2).count();
        let v_4 = ((v_1) * (v_3));
        let v_5 = (v_self).bits;
        let v_6 = (v_generator).bits;
        let v_7 = (v_5).and(v_6);
        let v_8 = (v_7).count();
        let v_9 = ((v_4) + (v_8));
        let v_10 = 2i64;
        let v_11 = (v_9).rem_euclid(2i64);
        let v_12 = 0i64;
        let v_13 = ((v_11) == (0i64));
        return v_13;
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
                _gate0: ((v_generator).bits).prefix_parity(),
                _gate1: (((((v_generator).bits).count()) >> (1i64)) & (1i64)),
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
pub type Majorana = Rotation;
