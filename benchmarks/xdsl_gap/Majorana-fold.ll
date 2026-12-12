define noundef range(i32 0, 2) i32 @propaq_fold_mask(ptr readonly captures(none) %.1, ptr readnone captures(none) %.2, ptr readnone captures(none) %.3, ptr writeonly captures(none) initializes((0, 16)) %.4) local_unnamed_addr #6 {
common.ret:
  %.7 = load i64, ptr %.1, align 4
  %.8 = getelementptr inbounds nuw i8, ptr %.1, i64 8
  %.9 = load i64, ptr %.8, align 4
  %.19.i = tail call range(i64 0, 65) i64 @llvm.ctpop.i64(i64 %.7)
  %.21.i = tail call range(i64 0, 65) i64 @llvm.ctpop.i64(i64 %.9)
  %.47.i = add nuw nsw i64 %.21.i, %.19.i
  %.48.i = and i64 %.47.i, 1
  %.49.not.i = icmp ne i64 %.48.i, 0
  %.124.i = select i1 %.49.not.i, i64 255, i64 0
  %.123.i = sext i1 %.49.not.i to i64
  %.227.i = xor i64 %.7, %.123.i
  %.14.masked.i = and i64 %.9, 255
  %.256.i = xor i64 %.124.i, %.14.masked.i
  store i64 %.227.i, ptr %.4, align 4
  %.35 = getelementptr i8, ptr %.4, i64 8
  store i64 %.256.i, ptr %.35, align 4
  ret i32 0
}
