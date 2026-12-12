define noundef range(i32 0, 2) i32 @propaq_fold_mask(ptr readonly captures(none) %.1, ptr readnone captures(none) %.2, ptr readnone captures(none) %.3, ptr writeonly captures(none) initializes((0, 16)) %.4) local_unnamed_addr #6 {
common.ret:
  %.7 = load i64, ptr %.1, align 4
  %.8 = getelementptr inbounds nuw i8, ptr %.1, i64 8
  %.9 = load i64, ptr %.8, align 4
  %.178.i = lshr i64 %.9, 1
  %.187.i = and i64 %.178.i, 85
  %.354.i = shl i64 %.9, 1
  %.414.i = and i64 %.354.i, 170
  %.458.i = or disjoint i64 %.187.i, %.414.i
  %.177.i = lshr i64 %.7, 1
  %.186.i = and i64 %.177.i, 6148914691236517205
  %.353.i = shl i64 %.7, 1
  %.400.i = and i64 %.353.i, -6148914691236517206
  %.457.i = or disjoint i64 %.186.i, %.400.i
  store i64 %.457.i, ptr %.4, align 4
  %.35 = getelementptr i8, ptr %.4, i64 8
  store i64 %.458.i, ptr %.35, align 4
  ret i32 0
}
