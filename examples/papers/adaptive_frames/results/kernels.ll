; ModuleID = "propaq.buffer_kernels"
target triple = "x86_64-unknown-linux-gnu"
target datalayout = ""

declare i64 @"llvm.ctpop.i64"(i64 %".1")

declare double @"llvm.sin.f64"(double %".1")

declare double @"llvm.cos.f64"(double %".1")

define internal i64 @"_gram"({double*, i64, i64} %".1", {double*, i64, i64} %".2", i64 %".3", i64 %".4", i64 %".5")
{
entry:
  br label %"loop.header"
loop.header:
  %"loop.i" = phi  i64 [0, %"entry"], [%".21", %"loop.body.endif.endif"]
  %".8" = icmp slt i64 %"loop.i", 256
  br i1 %".8", label %"loop.body", label %"loop.exit"
loop.body:
  %".10" = extractvalue {double*, i64, i64} %".2", 1
  %".11" = icmp uge i64 %"loop.i", %".10"
  br i1 %".11", label %"loop.body.if", label %"loop.body.endif"
loop.exit:
  br label %"loop.header.1"
loop.body.if:
  ret i64 1
loop.body.endif:
  %".14" = extractvalue {double*, i64, i64} %".2", 0
  %".15" = getelementptr double, double* %".14", i64 %"loop.i"
  %".16" = extractvalue {double*, i64, i64} %".2", 2
  %".17" = icmp eq i64 %".16", 0
  br i1 %".17", label %"loop.body.endif.if", label %"loop.body.endif.endif"
loop.body.endif.if:
  ret i64 1
loop.body.endif.endif:
  store double              0x0, double* %".15"
  %".21" = add i64 %"loop.i", 1
  br label %"loop.header"
loop.header.1:
  %"loop.i.1" = phi  i64 [0, %"loop.exit"], [%".76", %"loop.exit.2"]
  %".24" = icmp slt i64 %"loop.i.1", %".3"
  br i1 %".24", label %"loop.body.1", label %"loop.exit.1"
loop.body.1:
  br label %"loop.header.2"
loop.exit.1:
  ret i64 0
loop.header.2:
  %"loop.i.2" = phi  i64 [0, %"loop.body.1"], [%".74", %"loop.exit.3"]
  %".27" = icmp slt i64 %"loop.i.2", 16
  br i1 %".27", label %"loop.body.2", label %"loop.exit.2"
loop.body.2:
  br label %"loop.header.3"
loop.exit.2:
  %".76" = add i64 %"loop.i.1", 1
  br label %"loop.header.1"
loop.header.3:
  %"loop.i.3" = phi  i64 [0, %"loop.body.2"], [%".72", %"loop.body.3.endif.endif.endif.endif.endif"]
  %".30" = icmp slt i64 %"loop.i.3", 16
  br i1 %".30", label %"loop.body.3", label %"loop.exit.3"
loop.body.3:
  %".32" = mul i64 %"loop.i.2", 16
  %".33" = add i64 %".32", %"loop.i.3"
  %".34" = extractvalue {double*, i64, i64} %".2", 1
  %".35" = icmp uge i64 %".33", %".34"
  br i1 %".35", label %"loop.body.3.if", label %"loop.body.3.endif"
loop.exit.3:
  %".74" = add i64 %"loop.i.2", 1
  br label %"loop.header.2"
loop.body.3.if:
  ret i64 1
loop.body.3.endif:
  %".38" = extractvalue {double*, i64, i64} %".2", 0
  %".39" = getelementptr double, double* %".38", i64 %".33"
  %".40" = load double, double* %".39"
  %".41" = mul i64 %"loop.i.1", 16
  %".42" = add i64 %".41", %"loop.i.2"
  %".43" = extractvalue {double*, i64, i64} %".1", 1
  %".44" = icmp uge i64 %".42", %".43"
  br i1 %".44", label %"loop.body.3.endif.if", label %"loop.body.3.endif.endif"
loop.body.3.endif.if:
  ret i64 1
loop.body.3.endif.endif:
  %".47" = extractvalue {double*, i64, i64} %".1", 0
  %".48" = getelementptr double, double* %".47", i64 %".42"
  %".49" = load double, double* %".48"
  %".50" = mul i64 %"loop.i.1", 16
  %".51" = add i64 %".50", %"loop.i.3"
  %".52" = extractvalue {double*, i64, i64} %".1", 1
  %".53" = icmp uge i64 %".51", %".52"
  br i1 %".53", label %"loop.body.3.endif.endif.if", label %"loop.body.3.endif.endif.endif"
loop.body.3.endif.endif.if:
  ret i64 1
loop.body.3.endif.endif.endif:
  %".56" = extractvalue {double*, i64, i64} %".1", 0
  %".57" = getelementptr double, double* %".56", i64 %".51"
  %".58" = load double, double* %".57"
  %".59" = fmul double %".49", %".58"
  %".60" = fadd double %".40", %".59"
  %".61" = extractvalue {double*, i64, i64} %".2", 1
  %".62" = icmp uge i64 %".33", %".61"
  br i1 %".62", label %"loop.body.3.endif.endif.endif.if", label %"loop.body.3.endif.endif.endif.endif"
loop.body.3.endif.endif.endif.if:
  ret i64 1
loop.body.3.endif.endif.endif.endif:
  %".65" = extractvalue {double*, i64, i64} %".2", 0
  %".66" = getelementptr double, double* %".65", i64 %".33"
  %".67" = extractvalue {double*, i64, i64} %".2", 2
  %".68" = icmp eq i64 %".67", 0
  br i1 %".68", label %"loop.body.3.endif.endif.endif.endif.if", label %"loop.body.3.endif.endif.endif.endif.endif"
loop.body.3.endif.endif.endif.endif.if:
  ret i64 1
loop.body.3.endif.endif.endif.endif.endif:
  store double %".60", double* %".66"
  %".72" = add i64 %"loop.i.3", 1
  br label %"loop.header.3"
}

define i64 @"gram"({double*, i64, i64}* %".1", i64 %".2")
{
entry:
  %".4" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 0
  %".5" = load {double*, i64, i64}, {double*, i64, i64}* %".4"
  %".6" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 1
  %".7" = load {double*, i64, i64}, {double*, i64, i64}* %".6"
  %".8" = call i64 @"_gram"({double*, i64, i64} %".5", {double*, i64, i64} %".7", i64 %".2", i64 0, i64 0)
  ret i64 %".8"
}

define internal i64 @"_compose"({double*, i64, i64} %".1", {double*, i64, i64} %".2", {double*, i64, i64} %".3", {double*, i64, i64} %".4", i64 %".5", i64 %".6")
{
entry:
  br label %"loop.header"
loop.header:
  %"loop.i" = phi  i64 [0, %"entry"], [%".132", %"loop.exit.1"]
  %".9" = icmp slt i64 %"loop.i", 16
  br i1 %".9", label %"loop.body", label %"loop.exit"
loop.body:
  br label %"loop.header.1"
loop.exit:
  ret i64 0
loop.header.1:
  %"loop.i.1" = phi  i64 [0, %"loop.body"], [%".130", %"loop.exit.2.endif.endif"]
  %".12" = icmp slt i64 %"loop.i.1", 16
  br i1 %".12", label %"loop.body.1", label %"loop.exit.1"
loop.body.1:
  br label %"loop.header.2"
loop.exit.1:
  %".132" = add i64 %"loop.i", 1
  br label %"loop.header"
loop.header.2:
  %"loop.i.2" = phi  i64 [0, %"loop.body.1"], [%".115", %"loop.body.2.endif.endif.endif.endif.endif.endif.endif"]
  %"loop.carry0" = phi  double [             0x0, %"loop.body.1"], [%".114", %"loop.body.2.endif.endif.endif.endif.endif.endif.endif"]
  %".15" = icmp slt i64 %"loop.i.2", 16
  br i1 %".15", label %"loop.body.2", label %"loop.exit.2"
loop.body.2:
  %".17" = mul i64 %"loop.i", 16
  %".18" = add i64 %".17", %"loop.i.2"
  %".19" = extractvalue {double*, i64, i64} %".1", 1
  %".20" = icmp uge i64 %".18", %".19"
  br i1 %".20", label %"loop.body.2.if", label %"loop.body.2.endif"
loop.exit.2:
  %"loop.exit.3" = phi  double [%"loop.carry0", %"loop.header.2"]
  %".117" = mul i64 %"loop.i", 16
  %".118" = add i64 %".117", %"loop.i.1"
  %".119" = extractvalue {double*, i64, i64} %".4", 1
  %".120" = icmp uge i64 %".118", %".119"
  br i1 %".120", label %"loop.exit.2.if", label %"loop.exit.2.endif"
loop.body.2.if:
  ret i64 1
loop.body.2.endif:
  %".23" = extractvalue {double*, i64, i64} %".1", 0
  %".24" = getelementptr double, double* %".23", i64 %".18"
  %".25" = load double, double* %".24"
  %".26" = icmp eq i64 4, 0
  %".27" = icmp eq i64 %"loop.i.2", -9223372036854775808
  %".28" = icmp eq i64 4, -1
  %".29" = and i1 %".27", %".28"
  %".30" = or i1 %".26", %".29"
  br i1 %".30", label %"loop.body.2.endif.if", label %"loop.body.2.endif.endif"
loop.body.2.endif.if:
  ret i64 1
loop.body.2.endif.endif:
  %".33" = select  i1 %".29", i64 0, i64 %"loop.i.2"
  %".34" = select  i1 %".30", i64 1, i64 4
  %".35" = sdiv i64 %".33", %".34"
  %".36" = srem i64 %".33", %".34"
  %".37" = icmp ne i64 %".36", 0
  %".38" = xor i64 %".33", %".34"
  %".39" = icmp slt i64 %".38", 0
  %".40" = and i1 %".37", %".39"
  %".41" = add i64 %".36", %".34"
  %".42" = select  i1 %".40", i64 %".41", i64 %".36"
  %".43" = mul i64 %".42", 4
  %".44" = icmp eq i64 4, 0
  %".45" = icmp eq i64 %"loop.i.1", -9223372036854775808
  %".46" = icmp eq i64 4, -1
  %".47" = and i1 %".45", %".46"
  %".48" = or i1 %".44", %".47"
  br i1 %".48", label %"loop.body.2.endif.endif.if", label %"loop.body.2.endif.endif.endif"
loop.body.2.endif.endif.if:
  ret i64 1
loop.body.2.endif.endif.endif:
  %".51" = select  i1 %".47", i64 0, i64 %"loop.i.1"
  %".52" = select  i1 %".48", i64 1, i64 4
  %".53" = sdiv i64 %".51", %".52"
  %".54" = srem i64 %".51", %".52"
  %".55" = icmp ne i64 %".54", 0
  %".56" = xor i64 %".51", %".52"
  %".57" = icmp slt i64 %".56", 0
  %".58" = and i1 %".55", %".57"
  %".59" = add i64 %".54", %".52"
  %".60" = select  i1 %".58", i64 %".59", i64 %".54"
  %".61" = add i64 %".43", %".60"
  %".62" = extractvalue {double*, i64, i64} %".2", 1
  %".63" = icmp uge i64 %".61", %".62"
  br i1 %".63", label %"loop.body.2.endif.endif.endif.if", label %"loop.body.2.endif.endif.endif.endif"
loop.body.2.endif.endif.endif.if:
  ret i64 1
loop.body.2.endif.endif.endif.endif:
  %".66" = extractvalue {double*, i64, i64} %".2", 0
  %".67" = getelementptr double, double* %".66", i64 %".61"
  %".68" = load double, double* %".67"
  %".69" = fmul double %".25", %".68"
  %".70" = icmp eq i64 4, 0
  %".71" = icmp eq i64 %"loop.i.2", -9223372036854775808
  %".72" = icmp eq i64 4, -1
  %".73" = and i1 %".71", %".72"
  %".74" = or i1 %".70", %".73"
  br i1 %".74", label %"loop.body.2.endif.endif.endif.endif.if", label %"loop.body.2.endif.endif.endif.endif.endif"
loop.body.2.endif.endif.endif.endif.if:
  ret i64 1
loop.body.2.endif.endif.endif.endif.endif:
  %".77" = select  i1 %".73", i64 0, i64 %"loop.i.2"
  %".78" = select  i1 %".74", i64 1, i64 4
  %".79" = sdiv i64 %".77", %".78"
  %".80" = srem i64 %".77", %".78"
  %".81" = icmp ne i64 %".80", 0
  %".82" = xor i64 %".77", %".78"
  %".83" = icmp slt i64 %".82", 0
  %".84" = and i1 %".81", %".83"
  %".85" = sub i64 %".79", 1
  %".86" = select  i1 %".84", i64 %".85", i64 %".79"
  %".87" = mul i64 %".86", 4
  %".88" = icmp eq i64 4, 0
  %".89" = icmp eq i64 %"loop.i.1", -9223372036854775808
  %".90" = icmp eq i64 4, -1
  %".91" = and i1 %".89", %".90"
  %".92" = or i1 %".88", %".91"
  br i1 %".92", label %"loop.body.2.endif.endif.endif.endif.endif.if", label %"loop.body.2.endif.endif.endif.endif.endif.endif"
loop.body.2.endif.endif.endif.endif.endif.if:
  ret i64 1
loop.body.2.endif.endif.endif.endif.endif.endif:
  %".95" = select  i1 %".91", i64 0, i64 %"loop.i.1"
  %".96" = select  i1 %".92", i64 1, i64 4
  %".97" = sdiv i64 %".95", %".96"
  %".98" = srem i64 %".95", %".96"
  %".99" = icmp ne i64 %".98", 0
  %".100" = xor i64 %".95", %".96"
  %".101" = icmp slt i64 %".100", 0
  %".102" = and i1 %".99", %".101"
  %".103" = sub i64 %".97", 1
  %".104" = select  i1 %".102", i64 %".103", i64 %".97"
  %".105" = add i64 %".87", %".104"
  %".106" = extractvalue {double*, i64, i64} %".3", 1
  %".107" = icmp uge i64 %".105", %".106"
  br i1 %".107", label %"loop.body.2.endif.endif.endif.endif.endif.endif.if", label %"loop.body.2.endif.endif.endif.endif.endif.endif.endif"
loop.body.2.endif.endif.endif.endif.endif.endif.if:
  ret i64 1
loop.body.2.endif.endif.endif.endif.endif.endif.endif:
  %".110" = extractvalue {double*, i64, i64} %".3", 0
  %".111" = getelementptr double, double* %".110", i64 %".105"
  %".112" = load double, double* %".111"
  %".113" = fmul double %".69", %".112"
  %".114" = fadd double %"loop.carry0", %".113"
  %".115" = add i64 %"loop.i.2", 1
  br label %"loop.header.2"
loop.exit.2.if:
  ret i64 1
loop.exit.2.endif:
  %".123" = extractvalue {double*, i64, i64} %".4", 0
  %".124" = getelementptr double, double* %".123", i64 %".118"
  %".125" = extractvalue {double*, i64, i64} %".4", 2
  %".126" = icmp eq i64 %".125", 0
  br i1 %".126", label %"loop.exit.2.endif.if", label %"loop.exit.2.endif.endif"
loop.exit.2.endif.if:
  ret i64 1
loop.exit.2.endif.endif:
  store double %"loop.exit.3", double* %".124"
  %".130" = add i64 %"loop.i.1", 1
  br label %"loop.header.1"
}

define i64 @"compose"({double*, i64, i64}* %".1", i64 %".2")
{
entry:
  %".4" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 0
  %".5" = load {double*, i64, i64}, {double*, i64, i64}* %".4"
  %".6" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 1
  %".7" = load {double*, i64, i64}, {double*, i64, i64}* %".6"
  %".8" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 2
  %".9" = load {double*, i64, i64}, {double*, i64, i64}* %".8"
  %".10" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 3
  %".11" = load {double*, i64, i64}, {double*, i64, i64}* %".10"
  %".12" = call i64 @"_compose"({double*, i64, i64} %".5", {double*, i64, i64} %".7", {double*, i64, i64} %".9", {double*, i64, i64} %".11", i64 0, i64 0)
  ret i64 %".12"
}

define internal i64 @"_polarization"({double*, i64, i64} %".1", {double*, i64, i64} %".2", {double*, i64, i64} %".3", {double*, i64, i64} %".4", {double*, i64, i64} %".5", i64 %".6", i64 %".7")
{
entry:
  br label %"loop.header"
loop.header:
  %"loop.i" = phi  i64 [0, %"entry"], [%".55", %"loop.exit.1"]
  %".10" = icmp slt i64 %"loop.i", 16
  br i1 %".10", label %"loop.body", label %"loop.exit"
loop.body:
  br label %"loop.header.1"
loop.exit:
  br label %"loop.header.3"
loop.header.1:
  %"loop.i.1" = phi  i64 [0, %"loop.body"], [%".53", %"loop.exit.2.endif.endif"]
  %".13" = icmp slt i64 %"loop.i.1", 16
  br i1 %".13", label %"loop.body.1", label %"loop.exit.1"
loop.body.1:
  br label %"loop.header.2"
loop.exit.1:
  %".55" = add i64 %"loop.i", 1
  br label %"loop.header"
loop.header.2:
  %"loop.i.2" = phi  i64 [0, %"loop.body.1"], [%".38", %"loop.body.2.endif.endif"]
  %"loop.carry0" = phi  double [             0x0, %"loop.body.1"], [%".37", %"loop.body.2.endif.endif"]
  %".16" = icmp slt i64 %"loop.i.2", 16
  br i1 %".16", label %"loop.body.2", label %"loop.exit.2"
loop.body.2:
  %".18" = mul i64 %"loop.i", 16
  %".19" = add i64 %".18", %"loop.i.2"
  %".20" = extractvalue {double*, i64, i64} %".1", 1
  %".21" = icmp uge i64 %".19", %".20"
  br i1 %".21", label %"loop.body.2.if", label %"loop.body.2.endif"
loop.exit.2:
  %"loop.exit.3" = phi  double [%"loop.carry0", %"loop.header.2"]
  %".40" = mul i64 %"loop.i", 16
  %".41" = add i64 %".40", %"loop.i.1"
  %".42" = extractvalue {double*, i64, i64} %".5", 1
  %".43" = icmp uge i64 %".41", %".42"
  br i1 %".43", label %"loop.exit.2.if", label %"loop.exit.2.endif"
loop.body.2.if:
  ret i64 1
loop.body.2.endif:
  %".24" = extractvalue {double*, i64, i64} %".1", 0
  %".25" = getelementptr double, double* %".24", i64 %".19"
  %".26" = load double, double* %".25"
  %".27" = mul i64 %"loop.i.2", 16
  %".28" = add i64 %".27", %"loop.i.1"
  %".29" = extractvalue {double*, i64, i64} %".2", 1
  %".30" = icmp uge i64 %".28", %".29"
  br i1 %".30", label %"loop.body.2.endif.if", label %"loop.body.2.endif.endif"
loop.body.2.endif.if:
  ret i64 1
loop.body.2.endif.endif:
  %".33" = extractvalue {double*, i64, i64} %".2", 0
  %".34" = getelementptr double, double* %".33", i64 %".28"
  %".35" = load double, double* %".34"
  %".36" = fmul double %".26", %".35"
  %".37" = fadd double %"loop.carry0", %".36"
  %".38" = add i64 %"loop.i.2", 1
  br label %"loop.header.2"
loop.exit.2.if:
  ret i64 1
loop.exit.2.endif:
  %".46" = extractvalue {double*, i64, i64} %".5", 0
  %".47" = getelementptr double, double* %".46", i64 %".41"
  %".48" = extractvalue {double*, i64, i64} %".5", 2
  %".49" = icmp eq i64 %".48", 0
  br i1 %".49", label %"loop.exit.2.endif.if", label %"loop.exit.2.endif.endif"
loop.exit.2.endif.if:
  ret i64 1
loop.exit.2.endif.endif:
  store double %"loop.exit.3", double* %".47"
  %".53" = add i64 %"loop.i.1", 1
  br label %"loop.header.1"
loop.header.3:
  %"loop.i.3" = phi  i64 [0, %"loop.exit"], [%".104", %"loop.exit.5"]
  %".58" = icmp slt i64 %"loop.i.3", 16
  br i1 %".58", label %"loop.body.3", label %"loop.exit.4"
loop.body.3:
  br label %"loop.header.4"
loop.exit.4:
  br label %"loop.header.6"
loop.header.4:
  %"loop.i.4" = phi  i64 [0, %"loop.body.3"], [%".102", %"loop.exit.6.endif.endif"]
  %".61" = icmp slt i64 %"loop.i.4", 16
  br i1 %".61", label %"loop.body.4", label %"loop.exit.5"
loop.body.4:
  br label %"loop.header.5"
loop.exit.5:
  %".104" = add i64 %"loop.i.3", 1
  br label %"loop.header.3"
loop.header.5:
  %"loop.i.5" = phi  i64 [0, %"loop.body.4"], [%".86", %"loop.body.5.endif.endif"]
  %"loop.carry0.1" = phi  double [             0x0, %"loop.body.4"], [%".85", %"loop.body.5.endif.endif"]
  %".64" = icmp slt i64 %"loop.i.5", 16
  br i1 %".64", label %"loop.body.5", label %"loop.exit.6"
loop.body.5:
  %".66" = mul i64 %"loop.i.3", 16
  %".67" = add i64 %".66", %"loop.i.5"
  %".68" = extractvalue {double*, i64, i64} %".5", 1
  %".69" = icmp uge i64 %".67", %".68"
  br i1 %".69", label %"loop.body.5.if", label %"loop.body.5.endif"
loop.exit.6:
  %"loop.exit.7" = phi  double [%"loop.carry0.1", %"loop.header.5"]
  %".88" = mul i64 %"loop.i.3", 16
  %".89" = add i64 256, %".88"
  %".90" = add i64 %".89", %"loop.i.4"
  %".91" = extractvalue {double*, i64, i64} %".5", 1
  %".92" = icmp uge i64 %".90", %".91"
  br i1 %".92", label %"loop.exit.6.if", label %"loop.exit.6.endif"
loop.body.5.if:
  ret i64 1
loop.body.5.endif:
  %".72" = extractvalue {double*, i64, i64} %".5", 0
  %".73" = getelementptr double, double* %".72", i64 %".67"
  %".74" = load double, double* %".73"
  %".75" = mul i64 %"loop.i.4", 16
  %".76" = add i64 %".75", %"loop.i.5"
  %".77" = extractvalue {double*, i64, i64} %".1", 1
  %".78" = icmp uge i64 %".76", %".77"
  br i1 %".78", label %"loop.body.5.endif.if", label %"loop.body.5.endif.endif"
loop.body.5.endif.if:
  ret i64 1
loop.body.5.endif.endif:
  %".81" = extractvalue {double*, i64, i64} %".1", 0
  %".82" = getelementptr double, double* %".81", i64 %".76"
  %".83" = load double, double* %".82"
  %".84" = fmul double %".74", %".83"
  %".85" = fadd double %"loop.carry0.1", %".84"
  %".86" = add i64 %"loop.i.5", 1
  br label %"loop.header.5"
loop.exit.6.if:
  ret i64 1
loop.exit.6.endif:
  %".95" = extractvalue {double*, i64, i64} %".5", 0
  %".96" = getelementptr double, double* %".95", i64 %".90"
  %".97" = extractvalue {double*, i64, i64} %".5", 2
  %".98" = icmp eq i64 %".97", 0
  br i1 %".98", label %"loop.exit.6.endif.if", label %"loop.exit.6.endif.endif"
loop.exit.6.endif.if:
  ret i64 1
loop.exit.6.endif.endif:
  store double %"loop.exit.7", double* %".96"
  %".102" = add i64 %"loop.i.4", 1
  br label %"loop.header.4"
loop.header.6:
  %"loop.i.6" = phi  i64 [0, %"loop.exit.4"], [%".179", %"loop.exit.9"]
  %".107" = icmp slt i64 %"loop.i.6", 3
  br i1 %".107", label %"loop.body.6", label %"loop.exit.8"
loop.body.6:
  br label %"loop.header.7"
loop.exit.8:
  ret i64 0
loop.header.7:
  %"loop.i.7" = phi  i64 [0, %"loop.body.6"], [%".177", %"loop.exit.10.endif.endif.endif.endif"]
  %".110" = icmp slt i64 %"loop.i.7", 3
  br i1 %".110", label %"loop.body.7", label %"loop.exit.9"
loop.body.7:
  br label %"loop.header.8"
loop.exit.9:
  %".179" = add i64 %"loop.i.6", 1
  br label %"loop.header.6"
loop.header.8:
  %"loop.i.8" = phi  i64 [0, %"loop.body.7"], [%".149", %"loop.body.8.endif.endif"]
  %"loop.carry0.2" = phi  double [             0x0, %"loop.body.7"], [%".131", %"loop.body.8.endif.endif"]
  %"loop.carry1" = phi  double [             0x0, %"loop.body.7"], [%".148", %"loop.body.8.endif.endif"]
  %".113" = icmp slt i64 %"loop.i.8", 4
  br i1 %".113", label %"loop.body.8", label %"loop.exit.10"
loop.body.8:
  %".115" = add i64 %"loop.i.6", 1
  %".116" = mul i64 4, %"loop.i.8"
  %".117" = add i64 %".115", %".116"
  %".118" = mul i64 %".117", 16
  %".119" = add i64 256, %".118"
  %".120" = add i64 %".119", %"loop.i.7"
  %".121" = add i64 %".120", 1
  %".122" = mul i64 4, %"loop.i.8"
  %".123" = add i64 %".121", %".122"
  %".124" = extractvalue {double*, i64, i64} %".5", 1
  %".125" = icmp uge i64 %".123", %".124"
  br i1 %".125", label %"loop.body.8.if", label %"loop.body.8.endif"
loop.exit.10:
  %"loop.exit.11" = phi  double [%"loop.carry0.2", %"loop.header.8"]
  %"loop.exit.12" = phi  double [%"loop.carry1", %"loop.header.8"]
  %".151" = mul i64 %"loop.i.6", 3
  %".152" = add i64 %".151", %"loop.i.7"
  %".153" = extractvalue {double*, i64, i64} %".3", 1
  %".154" = icmp uge i64 %".152", %".153"
  br i1 %".154", label %"loop.exit.10.if", label %"loop.exit.10.endif"
loop.body.8.if:
  ret i64 1
loop.body.8.endif:
  %".128" = extractvalue {double*, i64, i64} %".5", 0
  %".129" = getelementptr double, double* %".128", i64 %".123"
  %".130" = load double, double* %".129"
  %".131" = fadd double %"loop.carry0.2", %".130"
  %".132" = add i64 %"loop.i.6", 1
  %".133" = mul i64 4, %".132"
  %".134" = add i64 %"loop.i.8", %".133"
  %".135" = mul i64 %".134", 16
  %".136" = add i64 256, %".135"
  %".137" = add i64 %".136", %"loop.i.8"
  %".138" = add i64 %"loop.i.7", 1
  %".139" = mul i64 4, %".138"
  %".140" = add i64 %".137", %".139"
  %".141" = extractvalue {double*, i64, i64} %".5", 1
  %".142" = icmp uge i64 %".140", %".141"
  br i1 %".142", label %"loop.body.8.endif.if", label %"loop.body.8.endif.endif"
loop.body.8.endif.if:
  ret i64 1
loop.body.8.endif.endif:
  %".145" = extractvalue {double*, i64, i64} %".5", 0
  %".146" = getelementptr double, double* %".145", i64 %".140"
  %".147" = load double, double* %".146"
  %".148" = fadd double %"loop.carry1", %".147"
  %".149" = add i64 %"loop.i.8", 1
  br label %"loop.header.8"
loop.exit.10.if:
  ret i64 1
loop.exit.10.endif:
  %".157" = extractvalue {double*, i64, i64} %".3", 0
  %".158" = getelementptr double, double* %".157", i64 %".152"
  %".159" = extractvalue {double*, i64, i64} %".3", 2
  %".160" = icmp eq i64 %".159", 0
  br i1 %".160", label %"loop.exit.10.endif.if", label %"loop.exit.10.endif.endif"
loop.exit.10.endif.if:
  ret i64 1
loop.exit.10.endif.endif:
  store double %"loop.exit.11", double* %".158"
  %".164" = mul i64 %"loop.i.6", 3
  %".165" = add i64 %".164", %"loop.i.7"
  %".166" = extractvalue {double*, i64, i64} %".4", 1
  %".167" = icmp uge i64 %".165", %".166"
  br i1 %".167", label %"loop.exit.10.endif.endif.if", label %"loop.exit.10.endif.endif.endif"
loop.exit.10.endif.endif.if:
  ret i64 1
loop.exit.10.endif.endif.endif:
  %".170" = extractvalue {double*, i64, i64} %".4", 0
  %".171" = getelementptr double, double* %".170", i64 %".165"
  %".172" = extractvalue {double*, i64, i64} %".4", 2
  %".173" = icmp eq i64 %".172", 0
  br i1 %".173", label %"loop.exit.10.endif.endif.endif.if", label %"loop.exit.10.endif.endif.endif.endif"
loop.exit.10.endif.endif.endif.if:
  ret i64 1
loop.exit.10.endif.endif.endif.endif:
  store double %"loop.exit.12", double* %".171"
  %".177" = add i64 %"loop.i.7", 1
  br label %"loop.header.7"
}

define i64 @"polarization"({double*, i64, i64}* %".1", i64 %".2")
{
entry:
  %".4" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 0
  %".5" = load {double*, i64, i64}, {double*, i64, i64}* %".4"
  %".6" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 1
  %".7" = load {double*, i64, i64}, {double*, i64, i64}* %".6"
  %".8" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 2
  %".9" = load {double*, i64, i64}, {double*, i64, i64}* %".8"
  %".10" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 3
  %".11" = load {double*, i64, i64}, {double*, i64, i64}* %".10"
  %".12" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 4
  %".13" = load {double*, i64, i64}, {double*, i64, i64}* %".12"
  %".14" = call i64 @"_polarization"({double*, i64, i64} %".5", {double*, i64, i64} %".7", {double*, i64, i64} %".9", {double*, i64, i64} %".11", {double*, i64, i64} %".13", i64 0, i64 0)
  ret i64 %".14"
}

define internal i64 @"_eigenframe"({double*, i64, i64} %".1", {double*, i64, i64} %".2", {double*, i64, i64} %".3", {double*, i64, i64} %".4", i64 %".5", i64 %".6")
{
entry:
  br label %"loop.header"
loop.header:
  %"loop.i" = phi  i64 [0, %"entry"], [%".29", %"loop.body.endif.endif.endif"]
  %".9" = icmp slt i64 %"loop.i", 16
  br i1 %".9", label %"loop.body", label %"loop.exit"
loop.body:
  %".11" = extractvalue {double*, i64, i64} %".2", 1
  %".12" = icmp uge i64 %"loop.i", %".11"
  br i1 %".12", label %"loop.body.if", label %"loop.body.endif"
loop.exit:
  %".31" = extractvalue {double*, i64, i64} %".1", 1
  %".32" = icmp uge i64 0, %".31"
  br i1 %".32", label %"loop.exit.if", label %"loop.exit.endif"
loop.body.if:
  ret i64 1
loop.body.endif:
  %".15" = extractvalue {double*, i64, i64} %".2", 0
  %".16" = getelementptr double, double* %".15", i64 %"loop.i"
  %".17" = load double, double* %".16"
  %".18" = extractvalue {double*, i64, i64} %".3", 1
  %".19" = icmp uge i64 %"loop.i", %".18"
  br i1 %".19", label %"loop.body.endif.if", label %"loop.body.endif.endif"
loop.body.endif.if:
  ret i64 1
loop.body.endif.endif:
  %".22" = extractvalue {double*, i64, i64} %".3", 0
  %".23" = getelementptr double, double* %".22", i64 %"loop.i"
  %".24" = extractvalue {double*, i64, i64} %".3", 2
  %".25" = icmp eq i64 %".24", 0
  br i1 %".25", label %"loop.body.endif.endif.if", label %"loop.body.endif.endif.endif"
loop.body.endif.endif.if:
  ret i64 1
loop.body.endif.endif.endif:
  store double %".17", double* %".23"
  %".29" = add i64 %"loop.i", 1
  br label %"loop.header"
loop.exit.if:
  ret i64 1
loop.exit.endif:
  %".35" = extractvalue {double*, i64, i64} %".1", 0
  %".36" = getelementptr double, double* %".35", i64 0
  %".37" = load double, double* %".36"
  %".38" = extractvalue {double*, i64, i64} %".1", 1
  %".39" = icmp uge i64 4, %".38"
  br i1 %".39", label %"loop.exit.endif.if", label %"loop.exit.endif.endif"
loop.exit.endif.if:
  ret i64 1
loop.exit.endif.endif:
  %".42" = extractvalue {double*, i64, i64} %".1", 0
  %".43" = getelementptr double, double* %".42", i64 4
  %".44" = load double, double* %".43"
  %".45" = fadd double %".37", %".44"
  %".46" = extractvalue {double*, i64, i64} %".1", 1
  %".47" = icmp uge i64 8, %".46"
  br i1 %".47", label %"loop.exit.endif.endif.if", label %"loop.exit.endif.endif.endif"
loop.exit.endif.endif.if:
  ret i64 1
loop.exit.endif.endif.endif:
  %".50" = extractvalue {double*, i64, i64} %".1", 0
  %".51" = getelementptr double, double* %".50", i64 8
  %".52" = load double, double* %".51"
  %".53" = fadd double %".45", %".52"
  %".54" = fcmp oge double %".53", 0x3d06849b86a12b9b
  br i1 %".54", label %"if.then", label %"if.else"
if.then:
  br label %"loop.header.1"
if.else:
  br label %"if.merge"
if.merge:
  ret i64 0
loop.header.1:
  %"loop.i.1" = phi  i64 [0, %"if.then"], [%".119", %"loop.exit.2"]
  %".57" = icmp slt i64 %"loop.i.1", 3
  br i1 %".57", label %"loop.body.1", label %"loop.exit.1"
loop.body.1:
  br label %"loop.header.2"
loop.exit.1:
  br label %"loop.header.3"
loop.header.2:
  %"loop.i.2" = phi  i64 [0, %"loop.body.1"], [%".117", %"if.merge.1.endif.endif"]
  %".60" = icmp slt i64 %"loop.i.2", 3
  br i1 %".60", label %"loop.body.2", label %"loop.exit.2"
loop.body.2:
  %".62" = mul i64 %"loop.i.1", 3
  %".63" = add i64 %".62", %"loop.i.2"
  %".64" = mul i64 %"loop.i.1", 3
  %".65" = add i64 %".64", %"loop.i.2"
  %".66" = extractvalue {double*, i64, i64} %".1", 1
  %".67" = icmp uge i64 %".65", %".66"
  br i1 %".67", label %"loop.body.2.if", label %"loop.body.2.endif"
loop.exit.2:
  %".119" = add i64 %"loop.i.1", 1
  br label %"loop.header.1"
loop.body.2.if:
  ret i64 1
loop.body.2.endif:
  %".70" = extractvalue {double*, i64, i64} %".1", 0
  %".71" = getelementptr double, double* %".70", i64 %".65"
  %".72" = load double, double* %".71"
  %".73" = mul i64 %"loop.i.2", 3
  %".74" = add i64 %".73", %"loop.i.1"
  %".75" = extractvalue {double*, i64, i64} %".1", 1
  %".76" = icmp uge i64 %".74", %".75"
  br i1 %".76", label %"loop.body.2.endif.if", label %"loop.body.2.endif.endif"
loop.body.2.endif.if:
  ret i64 1
loop.body.2.endif.endif:
  %".79" = extractvalue {double*, i64, i64} %".1", 0
  %".80" = getelementptr double, double* %".79", i64 %".74"
  %".81" = load double, double* %".80"
  %".82" = fadd double %".72", %".81"
  %".83" = fmul double 0x4000000000000000, %".53"
  %".84" = fcmp oeq double %".83",              0x0
  br i1 %".84", label %"loop.body.2.endif.endif.if", label %"loop.body.2.endif.endif.endif"
loop.body.2.endif.endif.if:
  ret i64 1
loop.body.2.endif.endif.endif:
  %".87" = fdiv double %".82", %".83"
  %".88" = extractvalue {double*, i64, i64} %".4", 1
  %".89" = icmp uge i64 %".63", %".88"
  br i1 %".89", label %"loop.body.2.endif.endif.endif.if", label %"loop.body.2.endif.endif.endif.endif"
loop.body.2.endif.endif.endif.if:
  ret i64 1
loop.body.2.endif.endif.endif.endif:
  %".92" = extractvalue {double*, i64, i64} %".4", 0
  %".93" = getelementptr double, double* %".92", i64 %".63"
  %".94" = extractvalue {double*, i64, i64} %".4", 2
  %".95" = icmp eq i64 %".94", 0
  br i1 %".95", label %"loop.body.2.endif.endif.endif.endif.if", label %"loop.body.2.endif.endif.endif.endif.endif"
loop.body.2.endif.endif.endif.endif.if:
  ret i64 1
loop.body.2.endif.endif.endif.endif.endif:
  store double %".87", double* %".93"
  %".99" = icmp eq i64 %"loop.i.1", %"loop.i.2"
  br i1 %".99", label %"if.then.1", label %"if.else.1"
if.then.1:
  br label %"if.merge.1"
if.else.1:
  br label %"if.merge.1"
if.merge.1:
  %"if0" = phi  double [0x3ff0000000000000, %"if.then.1"], [             0x0, %"if.else.1"]
  %".103" = mul i64 %"loop.i.1", 3
  %".104" = add i64 9, %".103"
  %".105" = add i64 %".104", %"loop.i.2"
  %".106" = extractvalue {double*, i64, i64} %".4", 1
  %".107" = icmp uge i64 %".105", %".106"
  br i1 %".107", label %"if.merge.1.if", label %"if.merge.1.endif"
if.merge.1.if:
  ret i64 1
if.merge.1.endif:
  %".110" = extractvalue {double*, i64, i64} %".4", 0
  %".111" = getelementptr double, double* %".110", i64 %".105"
  %".112" = extractvalue {double*, i64, i64} %".4", 2
  %".113" = icmp eq i64 %".112", 0
  br i1 %".113", label %"if.merge.1.endif.if", label %"if.merge.1.endif.endif"
if.merge.1.endif.if:
  ret i64 1
if.merge.1.endif.endif:
  store double %"if0", double* %".111"
  %".117" = add i64 %"loop.i.2", 1
  br label %"loop.header.2"
loop.header.3:
  %"loop.i.3" = phi  i64 [0, %"loop.exit.1"], [%".420", %"loop.exit.4"]
  %".122" = icmp slt i64 %"loop.i.3", 40
  br i1 %".122", label %"loop.body.3", label %"loop.exit.3"
loop.body.3:
  br label %"loop.header.4"
loop.exit.3:
  %".422" = extractvalue {double*, i64, i64} %".4", 1
  %".423" = icmp uge i64 1, %".422"
  br i1 %".423", label %"loop.exit.3.if", label %"loop.exit.3.endif"
loop.header.4:
  %"loop.i.4" = phi  i64 [0, %"loop.body.3"], [%".418", %"if.merge.5"]
  %".125" = icmp slt i64 %"loop.i.4", 3
  br i1 %".125", label %"loop.body.4", label %"loop.exit.4"
loop.body.4:
  %".127" = icmp eq i64 %"loop.i.4", 1
  br i1 %".127", label %"if.then.2", label %"if.else.2"
loop.exit.4:
  %".420" = add i64 %"loop.i.3", 1
  br label %"loop.header.3"
if.then.2:
  br label %"if.merge.2"
if.else.2:
  br label %"if.merge.2"
if.merge.2:
  %"if0.1" = phi  i64 [2, %"if.then.2"], [1, %"if.else.2"]
  %".131" = icmp eq i64 %"loop.i.4", 2
  br i1 %".131", label %"if.then.3", label %"if.else.3"
if.then.3:
  br label %"if.merge.3"
if.else.3:
  br label %"if.merge.3"
if.merge.3:
  %"if0.2" = phi  i64 [1, %"if.then.3"], [0, %"if.else.3"]
  %"if1" = phi  i64 [2, %"if.then.3"], [%"if0.1", %"if.else.3"]
  %".135" = mul i64 %"if0.2", 3
  %".136" = add i64 %".135", %"if1"
  %".137" = extractvalue {double*, i64, i64} %".4", 1
  %".138" = icmp uge i64 %".136", %".137"
  br i1 %".138", label %"if.merge.3.if", label %"if.merge.3.endif"
if.merge.3.if:
  ret i64 1
if.merge.3.endif:
  %".141" = extractvalue {double*, i64, i64} %".4", 0
  %".142" = getelementptr double, double* %".141", i64 %".136"
  %".143" = load double, double* %".142"
  %".144" = fcmp ogt double %".143", 0x3cd203af9ee75616
  br i1 %".144", label %"if.then.4", label %"if.else.4"
if.then.4:
  br label %"if.merge.4"
if.else.4:
  %".147" = fneg double 0x3cd203af9ee75616
  %".148" = fcmp olt double %".143", %".147"
  br label %"if.merge.4"
if.merge.4:
  %"if0.3" = phi  i1 [%".144", %"if.then.4"], [%".148", %"if.else.4"]
  br i1 %"if0.3", label %"if.then.5", label %"if.else.5"
if.then.5:
  %".151" = mul i64 %"if1", 3
  %".152" = add i64 %".151", %"if1"
  %".153" = extractvalue {double*, i64, i64} %".4", 1
  %".154" = icmp uge i64 %".152", %".153"
  br i1 %".154", label %"if.then.5.if", label %"if.then.5.endif"
if.else.5:
  br label %"if.merge.5"
if.merge.5:
  %".418" = add i64 %"loop.i.4", 1
  br label %"loop.header.4"
if.then.5.if:
  ret i64 1
if.then.5.endif:
  %".157" = extractvalue {double*, i64, i64} %".4", 0
  %".158" = getelementptr double, double* %".157", i64 %".152"
  %".159" = load double, double* %".158"
  %".160" = mul i64 %"if0.2", 3
  %".161" = add i64 %".160", %"if0.2"
  %".162" = extractvalue {double*, i64, i64} %".4", 1
  %".163" = icmp uge i64 %".161", %".162"
  br i1 %".163", label %"if.then.5.endif.if", label %"if.then.5.endif.endif"
if.then.5.endif.if:
  ret i64 1
if.then.5.endif.endif:
  %".166" = extractvalue {double*, i64, i64} %".4", 0
  %".167" = getelementptr double, double* %".166", i64 %".161"
  %".168" = load double, double* %".167"
  %".169" = fsub double %".159", %".168"
  %".170" = fmul double 0x4000000000000000, %".143"
  %".171" = fcmp oeq double %".170",              0x0
  br i1 %".171", label %"if.then.5.endif.endif.if", label %"if.then.5.endif.endif.endif"
if.then.5.endif.endif.if:
  ret i64 1
if.then.5.endif.endif.endif:
  %".174" = fdiv double %".169", %".170"
  %".175" = fcmp olt double %".174",              0x0
  br i1 %".175", label %"if.then.6", label %"if.else.6"
if.then.6:
  %".177" = fneg double %".174"
  %".178" = fneg double 0x3ff0000000000000
  br label %"if.merge.6"
if.else.6:
  br label %"if.merge.6"
if.merge.6:
  %"if0.4" = phi  double [%".177", %"if.then.6"], [%".174", %"if.else.6"]
  %"if1.1" = phi  double [%".178", %"if.then.6"], [0x3ff0000000000000, %"if.else.6"]
  %".181" = fmul double %".174", %".174"
  %".182" = fadd double 0x3ff0000000000000, %".181"
  %".183" = call double @"llvm.sqrt.f64"(double %".182")
  %".184" = fadd double %"if0.4", %".183"
  %".185" = fcmp oeq double %".184",              0x0
  br i1 %".185", label %"if.merge.6.if", label %"if.merge.6.endif"
if.merge.6.if:
  ret i64 1
if.merge.6.endif:
  %".188" = fdiv double %"if1.1", %".184"
  %".189" = fmul double %".188", %".188"
  %".190" = fadd double 0x3ff0000000000000, %".189"
  %".191" = call double @"llvm.sqrt.f64"(double %".190")
  %".192" = fcmp oeq double %".191",              0x0
  br i1 %".192", label %"if.merge.6.endif.if", label %"if.merge.6.endif.endif"
if.merge.6.endif.if:
  ret i64 1
if.merge.6.endif.endif:
  %".195" = fdiv double 0x3ff0000000000000, %".191"
  %".196" = fmul double %".188", %".195"
  %".197" = mul i64 %"if0.2", 3
  %".198" = add i64 %".197", %"if0.2"
  %".199" = mul i64 %"if0.2", 3
  %".200" = add i64 %".199", %"if0.2"
  %".201" = extractvalue {double*, i64, i64} %".4", 1
  %".202" = icmp uge i64 %".200", %".201"
  br i1 %".202", label %"if.merge.6.endif.endif.if", label %"if.merge.6.endif.endif.endif"
if.merge.6.endif.endif.if:
  ret i64 1
if.merge.6.endif.endif.endif:
  %".205" = extractvalue {double*, i64, i64} %".4", 0
  %".206" = getelementptr double, double* %".205", i64 %".200"
  %".207" = load double, double* %".206"
  %".208" = fmul double %".188", %".143"
  %".209" = fsub double %".207", %".208"
  %".210" = extractvalue {double*, i64, i64} %".4", 1
  %".211" = icmp uge i64 %".198", %".210"
  br i1 %".211", label %"if.merge.6.endif.endif.endif.if", label %"if.merge.6.endif.endif.endif.endif"
if.merge.6.endif.endif.endif.if:
  ret i64 1
if.merge.6.endif.endif.endif.endif:
  %".214" = extractvalue {double*, i64, i64} %".4", 0
  %".215" = getelementptr double, double* %".214", i64 %".198"
  %".216" = extractvalue {double*, i64, i64} %".4", 2
  %".217" = icmp eq i64 %".216", 0
  br i1 %".217", label %"if.merge.6.endif.endif.endif.endif.if", label %"if.merge.6.endif.endif.endif.endif.endif"
if.merge.6.endif.endif.endif.endif.if:
  ret i64 1
if.merge.6.endif.endif.endif.endif.endif:
  store double %".209", double* %".215"
  %".221" = mul i64 %"if1", 3
  %".222" = add i64 %".221", %"if1"
  %".223" = mul i64 %"if1", 3
  %".224" = add i64 %".223", %"if1"
  %".225" = extractvalue {double*, i64, i64} %".4", 1
  %".226" = icmp uge i64 %".224", %".225"
  br i1 %".226", label %"if.merge.6.endif.endif.endif.endif.endif.if", label %"if.merge.6.endif.endif.endif.endif.endif.endif"
if.merge.6.endif.endif.endif.endif.endif.if:
  ret i64 1
if.merge.6.endif.endif.endif.endif.endif.endif:
  %".229" = extractvalue {double*, i64, i64} %".4", 0
  %".230" = getelementptr double, double* %".229", i64 %".224"
  %".231" = load double, double* %".230"
  %".232" = fmul double %".188", %".143"
  %".233" = fadd double %".231", %".232"
  %".234" = extractvalue {double*, i64, i64} %".4", 1
  %".235" = icmp uge i64 %".222", %".234"
  br i1 %".235", label %"if.merge.6.endif.endif.endif.endif.endif.endif.if", label %"if.merge.6.endif.endif.endif.endif.endif.endif.endif"
if.merge.6.endif.endif.endif.endif.endif.endif.if:
  ret i64 1
if.merge.6.endif.endif.endif.endif.endif.endif.endif:
  %".238" = extractvalue {double*, i64, i64} %".4", 0
  %".239" = getelementptr double, double* %".238", i64 %".222"
  %".240" = extractvalue {double*, i64, i64} %".4", 2
  %".241" = icmp eq i64 %".240", 0
  br i1 %".241", label %"if.merge.6.endif.endif.en...if", label %"if.merge.6.endif.endif.en...endif"
if.merge.6.endif.endif.en...if:
  ret i64 1
if.merge.6.endif.endif.en...endif:
  store double %".233", double* %".239"
  %".245" = mul i64 %"if0.2", 3
  %".246" = add i64 %".245", %"if1"
  %".247" = extractvalue {double*, i64, i64} %".4", 1
  %".248" = icmp uge i64 %".246", %".247"
  br i1 %".248", label %"if.merge.6.endif.endif.en...endif.if", label %"if.merge.6.endif.endif.en...endif.endif"
if.merge.6.endif.endif.en...endif.if:
  ret i64 1
if.merge.6.endif.endif.en...endif.endif:
  %".251" = extractvalue {double*, i64, i64} %".4", 0
  %".252" = getelementptr double, double* %".251", i64 %".246"
  %".253" = extractvalue {double*, i64, i64} %".4", 2
  %".254" = icmp eq i64 %".253", 0
  br i1 %".254", label %"if.merge.6.endif.endif.en...endif.endif.if", label %"if.merge.6.endif.endif.en...endif.endif.endif"
if.merge.6.endif.endif.en...endif.endif.if:
  ret i64 1
if.merge.6.endif.endif.en...endif.endif.endif:
  store double              0x0, double* %".252"
  %".258" = mul i64 %"if1", 3
  %".259" = add i64 %".258", %"if0.2"
  %".260" = extractvalue {double*, i64, i64} %".4", 1
  %".261" = icmp uge i64 %".259", %".260"
  br i1 %".261", label %"if.merge.6.endif.endif.en...endif.endif.endif.if", label %"if.merge.6.endif.endif.en...endif.endif.endif.endif"
if.merge.6.endif.endif.en...endif.endif.endif.if:
  ret i64 1
if.merge.6.endif.endif.en...endif.endif.endif.endif:
  %".264" = extractvalue {double*, i64, i64} %".4", 0
  %".265" = getelementptr double, double* %".264", i64 %".259"
  %".266" = extractvalue {double*, i64, i64} %".4", 2
  %".267" = icmp eq i64 %".266", 0
  br i1 %".267", label %"if.merge.6.endif.endif.en...if.1", label %"if.merge.6.endif.endif.en...endif.1"
if.merge.6.endif.endif.en...if.1:
  ret i64 1
if.merge.6.endif.endif.en...endif.1:
  store double              0x0, double* %".265"
  br label %"loop.header.5"
loop.header.5:
  %"loop.i.5" = phi  i64 [0, %"if.merge.6.endif.endif.en...endif.1"], [%".414", %"if.merge.8.endif.endif.endif.endif.endif.endif"]
  %".272" = icmp slt i64 %"loop.i.5", 3
  br i1 %".272", label %"loop.body.5", label %"loop.exit.5"
loop.body.5:
  %".274" = icmp eq i64 %"loop.i.5", %"if0.2"
  %".275" = xor i1 %".274", -1
  br i1 %".275", label %"if.then.7", label %"if.else.7"
loop.exit.5:
  br label %"if.merge.5"
if.then.7:
  %".277" = icmp eq i64 %"loop.i.5", %"if1"
  %".278" = xor i1 %".277", -1
  br label %"if.merge.7"
if.else.7:
  br label %"if.merge.7"
if.merge.7:
  %"if0.5" = phi  i1 [%".278", %"if.then.7"], [%".275", %"if.else.7"]
  br i1 %"if0.5", label %"if.then.8", label %"if.else.8"
if.then.8:
  %".282" = mul i64 %"loop.i.5", 3
  %".283" = add i64 %".282", %"if0.2"
  %".284" = extractvalue {double*, i64, i64} %".4", 1
  %".285" = icmp uge i64 %".283", %".284"
  br i1 %".285", label %"if.then.8.if", label %"if.then.8.endif"
if.else.8:
  br label %"if.merge.8"
if.merge.8:
  %".360" = mul i64 %"loop.i.5", 3
  %".361" = add i64 9, %".360"
  %".362" = add i64 %".361", %"if0.2"
  %".363" = extractvalue {double*, i64, i64} %".4", 1
  %".364" = icmp uge i64 %".362", %".363"
  br i1 %".364", label %"if.merge.8.if", label %"if.merge.8.endif"
if.then.8.if:
  ret i64 1
if.then.8.endif:
  %".288" = extractvalue {double*, i64, i64} %".4", 0
  %".289" = getelementptr double, double* %".288", i64 %".283"
  %".290" = load double, double* %".289"
  %".291" = mul i64 %"loop.i.5", 3
  %".292" = add i64 %".291", %"if1"
  %".293" = extractvalue {double*, i64, i64} %".4", 1
  %".294" = icmp uge i64 %".292", %".293"
  br i1 %".294", label %"if.then.8.endif.if", label %"if.then.8.endif.endif"
if.then.8.endif.if:
  ret i64 1
if.then.8.endif.endif:
  %".297" = extractvalue {double*, i64, i64} %".4", 0
  %".298" = getelementptr double, double* %".297", i64 %".292"
  %".299" = load double, double* %".298"
  %".300" = fmul double %".195", %".290"
  %".301" = fmul double %".196", %".299"
  %".302" = fsub double %".300", %".301"
  %".303" = fmul double %".196", %".290"
  %".304" = fmul double %".195", %".299"
  %".305" = fadd double %".303", %".304"
  %".306" = mul i64 %"loop.i.5", 3
  %".307" = add i64 %".306", %"if0.2"
  %".308" = extractvalue {double*, i64, i64} %".4", 1
  %".309" = icmp uge i64 %".307", %".308"
  br i1 %".309", label %"if.then.8.endif.endif.if", label %"if.then.8.endif.endif.endif"
if.then.8.endif.endif.if:
  ret i64 1
if.then.8.endif.endif.endif:
  %".312" = extractvalue {double*, i64, i64} %".4", 0
  %".313" = getelementptr double, double* %".312", i64 %".307"
  %".314" = extractvalue {double*, i64, i64} %".4", 2
  %".315" = icmp eq i64 %".314", 0
  br i1 %".315", label %"if.then.8.endif.endif.endif.if", label %"if.then.8.endif.endif.endif.endif"
if.then.8.endif.endif.endif.if:
  ret i64 1
if.then.8.endif.endif.endif.endif:
  store double %".302", double* %".313"
  %".319" = mul i64 %"if0.2", 3
  %".320" = add i64 %".319", %"loop.i.5"
  %".321" = extractvalue {double*, i64, i64} %".4", 1
  %".322" = icmp uge i64 %".320", %".321"
  br i1 %".322", label %"if.then.8.endif.endif.endif.endif.if", label %"if.then.8.endif.endif.endif.endif.endif"
if.then.8.endif.endif.endif.endif.if:
  ret i64 1
if.then.8.endif.endif.endif.endif.endif:
  %".325" = extractvalue {double*, i64, i64} %".4", 0
  %".326" = getelementptr double, double* %".325", i64 %".320"
  %".327" = extractvalue {double*, i64, i64} %".4", 2
  %".328" = icmp eq i64 %".327", 0
  br i1 %".328", label %"if.then.8.endif.endif.endif.endif.endif.if", label %"if.then.8.endif.endif.endif.endif.endif.endif"
if.then.8.endif.endif.endif.endif.endif.if:
  ret i64 1
if.then.8.endif.endif.endif.endif.endif.endif:
  store double %".302", double* %".326"
  %".332" = mul i64 %"loop.i.5", 3
  %".333" = add i64 %".332", %"if1"
  %".334" = extractvalue {double*, i64, i64} %".4", 1
  %".335" = icmp uge i64 %".333", %".334"
  br i1 %".335", label %"if.then.8.endif.endif.endif.endif.endif.endif.if", label %"if.then.8.endif.endif.endif.endif.endif.endif.endif"
if.then.8.endif.endif.endif.endif.endif.endif.if:
  ret i64 1
if.then.8.endif.endif.endif.endif.endif.endif.endif:
  %".338" = extractvalue {double*, i64, i64} %".4", 0
  %".339" = getelementptr double, double* %".338", i64 %".333"
  %".340" = extractvalue {double*, i64, i64} %".4", 2
  %".341" = icmp eq i64 %".340", 0
  br i1 %".341", label %"if.then.8.endif.endif.end...if", label %"if.then.8.endif.endif.end...endif"
if.then.8.endif.endif.end...if:
  ret i64 1
if.then.8.endif.endif.end...endif:
  store double %".305", double* %".339"
  %".345" = mul i64 %"if1", 3
  %".346" = add i64 %".345", %"loop.i.5"
  %".347" = extractvalue {double*, i64, i64} %".4", 1
  %".348" = icmp uge i64 %".346", %".347"
  br i1 %".348", label %"if.then.8.endif.endif.end...endif.if", label %"if.then.8.endif.endif.end...endif.endif"
if.then.8.endif.endif.end...endif.if:
  ret i64 1
if.then.8.endif.endif.end...endif.endif:
  %".351" = extractvalue {double*, i64, i64} %".4", 0
  %".352" = getelementptr double, double* %".351", i64 %".346"
  %".353" = extractvalue {double*, i64, i64} %".4", 2
  %".354" = icmp eq i64 %".353", 0
  br i1 %".354", label %"if.then.8.endif.endif.end...endif.endif.if", label %"if.then.8.endif.endif.end...endif.endif.endif"
if.then.8.endif.endif.end...endif.endif.if:
  ret i64 1
if.then.8.endif.endif.end...endif.endif.endif:
  store double %".305", double* %".352"
  br label %"if.merge.8"
if.merge.8.if:
  ret i64 1
if.merge.8.endif:
  %".367" = extractvalue {double*, i64, i64} %".4", 0
  %".368" = getelementptr double, double* %".367", i64 %".362"
  %".369" = load double, double* %".368"
  %".370" = mul i64 %"loop.i.5", 3
  %".371" = add i64 9, %".370"
  %".372" = add i64 %".371", %"if1"
  %".373" = extractvalue {double*, i64, i64} %".4", 1
  %".374" = icmp uge i64 %".372", %".373"
  br i1 %".374", label %"if.merge.8.endif.if", label %"if.merge.8.endif.endif"
if.merge.8.endif.if:
  ret i64 1
if.merge.8.endif.endif:
  %".377" = extractvalue {double*, i64, i64} %".4", 0
  %".378" = getelementptr double, double* %".377", i64 %".372"
  %".379" = load double, double* %".378"
  %".380" = mul i64 %"loop.i.5", 3
  %".381" = add i64 9, %".380"
  %".382" = add i64 %".381", %"if0.2"
  %".383" = fmul double %".195", %".369"
  %".384" = fmul double %".196", %".379"
  %".385" = fsub double %".383", %".384"
  %".386" = extractvalue {double*, i64, i64} %".4", 1
  %".387" = icmp uge i64 %".382", %".386"
  br i1 %".387", label %"if.merge.8.endif.endif.if", label %"if.merge.8.endif.endif.endif"
if.merge.8.endif.endif.if:
  ret i64 1
if.merge.8.endif.endif.endif:
  %".390" = extractvalue {double*, i64, i64} %".4", 0
  %".391" = getelementptr double, double* %".390", i64 %".382"
  %".392" = extractvalue {double*, i64, i64} %".4", 2
  %".393" = icmp eq i64 %".392", 0
  br i1 %".393", label %"if.merge.8.endif.endif.endif.if", label %"if.merge.8.endif.endif.endif.endif"
if.merge.8.endif.endif.endif.if:
  ret i64 1
if.merge.8.endif.endif.endif.endif:
  store double %".385", double* %".391"
  %".397" = mul i64 %"loop.i.5", 3
  %".398" = add i64 9, %".397"
  %".399" = add i64 %".398", %"if1"
  %".400" = fmul double %".196", %".369"
  %".401" = fmul double %".195", %".379"
  %".402" = fadd double %".400", %".401"
  %".403" = extractvalue {double*, i64, i64} %".4", 1
  %".404" = icmp uge i64 %".399", %".403"
  br i1 %".404", label %"if.merge.8.endif.endif.endif.endif.if", label %"if.merge.8.endif.endif.endif.endif.endif"
if.merge.8.endif.endif.endif.endif.if:
  ret i64 1
if.merge.8.endif.endif.endif.endif.endif:
  %".407" = extractvalue {double*, i64, i64} %".4", 0
  %".408" = getelementptr double, double* %".407", i64 %".399"
  %".409" = extractvalue {double*, i64, i64} %".4", 2
  %".410" = icmp eq i64 %".409", 0
  br i1 %".410", label %"if.merge.8.endif.endif.endif.endif.endif.if", label %"if.merge.8.endif.endif.endif.endif.endif.endif"
if.merge.8.endif.endif.endif.endif.endif.if:
  ret i64 1
if.merge.8.endif.endif.endif.endif.endif.endif:
  store double %".402", double* %".408"
  %".414" = add i64 %"loop.i.5", 1
  br label %"loop.header.5"
loop.exit.3.if:
  ret i64 1
loop.exit.3.endif:
  %".426" = extractvalue {double*, i64, i64} %".4", 0
  %".427" = getelementptr double, double* %".426", i64 1
  %".428" = load double, double* %".427"
  %".429" = extractvalue {double*, i64, i64} %".4", 1
  %".430" = icmp uge i64 1, %".429"
  br i1 %".430", label %"loop.exit.3.endif.if", label %"loop.exit.3.endif.endif"
loop.exit.3.endif.if:
  ret i64 1
loop.exit.3.endif.endif:
  %".433" = extractvalue {double*, i64, i64} %".4", 0
  %".434" = getelementptr double, double* %".433", i64 1
  %".435" = load double, double* %".434"
  %".436" = fmul double %".428", %".435"
  %".437" = extractvalue {double*, i64, i64} %".4", 1
  %".438" = icmp uge i64 2, %".437"
  br i1 %".438", label %"loop.exit.3.endif.endif.if", label %"loop.exit.3.endif.endif.endif"
loop.exit.3.endif.endif.if:
  ret i64 1
loop.exit.3.endif.endif.endif:
  %".441" = extractvalue {double*, i64, i64} %".4", 0
  %".442" = getelementptr double, double* %".441", i64 2
  %".443" = load double, double* %".442"
  %".444" = extractvalue {double*, i64, i64} %".4", 1
  %".445" = icmp uge i64 2, %".444"
  br i1 %".445", label %"loop.exit.3.endif.endif.endif.if", label %"loop.exit.3.endif.endif.endif.endif"
loop.exit.3.endif.endif.endif.if:
  ret i64 1
loop.exit.3.endif.endif.endif.endif:
  %".448" = extractvalue {double*, i64, i64} %".4", 0
  %".449" = getelementptr double, double* %".448", i64 2
  %".450" = load double, double* %".449"
  %".451" = fmul double %".443", %".450"
  %".452" = fadd double %".436", %".451"
  %".453" = extractvalue {double*, i64, i64} %".4", 1
  %".454" = icmp uge i64 5, %".453"
  br i1 %".454", label %"loop.exit.3.endif.endif.endif.endif.if", label %"loop.exit.3.endif.endif.endif.endif.endif"
loop.exit.3.endif.endif.endif.endif.if:
  ret i64 1
loop.exit.3.endif.endif.endif.endif.endif:
  %".457" = extractvalue {double*, i64, i64} %".4", 0
  %".458" = getelementptr double, double* %".457", i64 5
  %".459" = load double, double* %".458"
  %".460" = extractvalue {double*, i64, i64} %".4", 1
  %".461" = icmp uge i64 5, %".460"
  br i1 %".461", label %"loop.exit.3.endif.endif.endif.endif.endif.if", label %"loop.exit.3.endif.endif.endif.endif.endif.endif"
loop.exit.3.endif.endif.endif.endif.endif.if:
  ret i64 1
loop.exit.3.endif.endif.endif.endif.endif.endif:
  %".464" = extractvalue {double*, i64, i64} %".4", 0
  %".465" = getelementptr double, double* %".464", i64 5
  %".466" = load double, double* %".465"
  %".467" = fmul double %".459", %".466"
  %".468" = fadd double %".452", %".467"
  %".469" = fcmp ogt double %".468", 0x3af357c299a88ea7
  br i1 %".469", label %"if.then.9", label %"if.else.9"
if.then.9:
  ret i64 2
if.else.9:
  br label %"if.merge.9"
if.merge.9:
  br label %"loop.header.6"
loop.header.6:
  %"loop.i.6" = phi  i64 [0, %"if.merge.9"], [%".601", %"loop.exit.7"]
  %".474" = icmp slt i64 %"loop.i.6", 3
  br i1 %".474", label %"loop.body.6", label %"loop.exit.6"
loop.body.6:
  br label %"loop.header.7"
loop.exit.6:
  br label %"loop.header.9"
loop.header.7:
  %"loop.i.7" = phi  i64 [0, %"loop.body.6"], [%".599", %"if.merge.10"]
  %".477" = icmp slt i64 %"loop.i.7", 2
  br i1 %".477", label %"loop.body.7", label %"loop.exit.7"
loop.body.7:
  %".479" = add i64 %"loop.i.7", 1
  %".480" = mul i64 %"loop.i.7", 3
  %".481" = add i64 %".480", %"loop.i.7"
  %".482" = extractvalue {double*, i64, i64} %".4", 1
  %".483" = icmp uge i64 %".481", %".482"
  br i1 %".483", label %"loop.body.7.if", label %"loop.body.7.endif"
loop.exit.7:
  %".601" = add i64 %"loop.i.6", 1
  br label %"loop.header.6"
loop.body.7.if:
  ret i64 1
loop.body.7.endif:
  %".486" = extractvalue {double*, i64, i64} %".4", 0
  %".487" = getelementptr double, double* %".486", i64 %".481"
  %".488" = load double, double* %".487"
  %".489" = mul i64 %".479", 3
  %".490" = add i64 %".489", %".479"
  %".491" = extractvalue {double*, i64, i64} %".4", 1
  %".492" = icmp uge i64 %".490", %".491"
  br i1 %".492", label %"loop.body.7.endif.if", label %"loop.body.7.endif.endif"
loop.body.7.endif.if:
  ret i64 1
loop.body.7.endif.endif:
  %".495" = extractvalue {double*, i64, i64} %".4", 0
  %".496" = getelementptr double, double* %".495", i64 %".490"
  %".497" = load double, double* %".496"
  %".498" = fcmp ogt double %".488", %".497"
  br i1 %".498", label %"if.then.10", label %"if.else.10"
if.then.10:
  %".500" = mul i64 %"loop.i.7", 3
  %".501" = add i64 %".500", %"loop.i.7"
  %".502" = extractvalue {double*, i64, i64} %".4", 1
  %".503" = icmp uge i64 %".501", %".502"
  br i1 %".503", label %"if.then.10.if", label %"if.then.10.endif"
if.else.10:
  br label %"if.merge.10"
if.merge.10:
  %".599" = add i64 %"loop.i.7", 1
  br label %"loop.header.7"
if.then.10.if:
  ret i64 1
if.then.10.endif:
  %".506" = extractvalue {double*, i64, i64} %".4", 0
  %".507" = getelementptr double, double* %".506", i64 %".501"
  %".508" = load double, double* %".507"
  %".509" = mul i64 %"loop.i.7", 3
  %".510" = add i64 %".509", %"loop.i.7"
  %".511" = mul i64 %".479", 3
  %".512" = add i64 %".511", %".479"
  %".513" = extractvalue {double*, i64, i64} %".4", 1
  %".514" = icmp uge i64 %".512", %".513"
  br i1 %".514", label %"if.then.10.endif.if", label %"if.then.10.endif.endif"
if.then.10.endif.if:
  ret i64 1
if.then.10.endif.endif:
  %".517" = extractvalue {double*, i64, i64} %".4", 0
  %".518" = getelementptr double, double* %".517", i64 %".512"
  %".519" = load double, double* %".518"
  %".520" = extractvalue {double*, i64, i64} %".4", 1
  %".521" = icmp uge i64 %".510", %".520"
  br i1 %".521", label %"if.then.10.endif.endif.if", label %"if.then.10.endif.endif.endif"
if.then.10.endif.endif.if:
  ret i64 1
if.then.10.endif.endif.endif:
  %".524" = extractvalue {double*, i64, i64} %".4", 0
  %".525" = getelementptr double, double* %".524", i64 %".510"
  %".526" = extractvalue {double*, i64, i64} %".4", 2
  %".527" = icmp eq i64 %".526", 0
  br i1 %".527", label %"if.then.10.endif.endif.endif.if", label %"if.then.10.endif.endif.endif.endif"
if.then.10.endif.endif.endif.if:
  ret i64 1
if.then.10.endif.endif.endif.endif:
  store double %".519", double* %".525"
  %".531" = mul i64 %".479", 3
  %".532" = add i64 %".531", %".479"
  %".533" = extractvalue {double*, i64, i64} %".4", 1
  %".534" = icmp uge i64 %".532", %".533"
  br i1 %".534", label %"if.then.10.endif.endif.endif.endif.if", label %"if.then.10.endif.endif.endif.endif.endif"
if.then.10.endif.endif.endif.endif.if:
  ret i64 1
if.then.10.endif.endif.endif.endif.endif:
  %".537" = extractvalue {double*, i64, i64} %".4", 0
  %".538" = getelementptr double, double* %".537", i64 %".532"
  %".539" = extractvalue {double*, i64, i64} %".4", 2
  %".540" = icmp eq i64 %".539", 0
  br i1 %".540", label %"if.then.10.endif.endif.endif.endif.endif.if", label %"if.then.10.endif.endif.endif.endif.endif.endif"
if.then.10.endif.endif.endif.endif.endif.if:
  ret i64 1
if.then.10.endif.endif.endif.endif.endif.endif:
  store double %".508", double* %".538"
  br label %"loop.header.8"
loop.header.8:
  %"loop.i.8" = phi  i64 [0, %"if.then.10.endif.endif.endif.endif.endif.endif"], [%".595", %"loop.body.8.endif.endif.endif.endif.endif.endif"]
  %"loop.carry0" = phi  double [%".508", %"if.then.10.endif.endif.endif.endif.endif.endif"], [%".556", %"loop.body.8.endif.endif.endif.endif.endif.endif"]
  %".545" = icmp slt i64 %"loop.i.8", 3
  br i1 %".545", label %"loop.body.8", label %"loop.exit.8"
loop.body.8:
  %".547" = mul i64 %"loop.i.8", 3
  %".548" = add i64 9, %".547"
  %".549" = add i64 %".548", %"loop.i.7"
  %".550" = extractvalue {double*, i64, i64} %".4", 1
  %".551" = icmp uge i64 %".549", %".550"
  br i1 %".551", label %"loop.body.8.if", label %"loop.body.8.endif"
loop.exit.8:
  %"loop.exit.9" = phi  double [%"loop.carry0", %"loop.header.8"]
  br label %"if.merge.10"
loop.body.8.if:
  ret i64 1
loop.body.8.endif:
  %".554" = extractvalue {double*, i64, i64} %".4", 0
  %".555" = getelementptr double, double* %".554", i64 %".549"
  %".556" = load double, double* %".555"
  %".557" = mul i64 %"loop.i.8", 3
  %".558" = add i64 9, %".557"
  %".559" = add i64 %".558", %"loop.i.7"
  %".560" = mul i64 %"loop.i.8", 3
  %".561" = add i64 9, %".560"
  %".562" = add i64 %".561", %".479"
  %".563" = extractvalue {double*, i64, i64} %".4", 1
  %".564" = icmp uge i64 %".562", %".563"
  br i1 %".564", label %"loop.body.8.endif.if", label %"loop.body.8.endif.endif"
loop.body.8.endif.if:
  ret i64 1
loop.body.8.endif.endif:
  %".567" = extractvalue {double*, i64, i64} %".4", 0
  %".568" = getelementptr double, double* %".567", i64 %".562"
  %".569" = load double, double* %".568"
  %".570" = extractvalue {double*, i64, i64} %".4", 1
  %".571" = icmp uge i64 %".559", %".570"
  br i1 %".571", label %"loop.body.8.endif.endif.if", label %"loop.body.8.endif.endif.endif"
loop.body.8.endif.endif.if:
  ret i64 1
loop.body.8.endif.endif.endif:
  %".574" = extractvalue {double*, i64, i64} %".4", 0
  %".575" = getelementptr double, double* %".574", i64 %".559"
  %".576" = extractvalue {double*, i64, i64} %".4", 2
  %".577" = icmp eq i64 %".576", 0
  br i1 %".577", label %"loop.body.8.endif.endif.endif.if", label %"loop.body.8.endif.endif.endif.endif"
loop.body.8.endif.endif.endif.if:
  ret i64 1
loop.body.8.endif.endif.endif.endif:
  store double %".569", double* %".575"
  %".581" = mul i64 %"loop.i.8", 3
  %".582" = add i64 9, %".581"
  %".583" = add i64 %".582", %".479"
  %".584" = extractvalue {double*, i64, i64} %".4", 1
  %".585" = icmp uge i64 %".583", %".584"
  br i1 %".585", label %"loop.body.8.endif.endif.endif.endif.if", label %"loop.body.8.endif.endif.endif.endif.endif"
loop.body.8.endif.endif.endif.endif.if:
  ret i64 1
loop.body.8.endif.endif.endif.endif.endif:
  %".588" = extractvalue {double*, i64, i64} %".4", 0
  %".589" = getelementptr double, double* %".588", i64 %".583"
  %".590" = extractvalue {double*, i64, i64} %".4", 2
  %".591" = icmp eq i64 %".590", 0
  br i1 %".591", label %"loop.body.8.endif.endif.endif.endif.endif.if", label %"loop.body.8.endif.endif.endif.endif.endif.endif"
loop.body.8.endif.endif.endif.endif.endif.if:
  ret i64 1
loop.body.8.endif.endif.endif.endif.endif.endif:
  store double %".556", double* %".589"
  %".595" = add i64 %"loop.i.8", 1
  br label %"loop.header.8"
loop.header.9:
  %"loop.i.9" = phi  i64 [0, %"loop.exit.6"], [%".617", %"loop.body.9.endif.endif"]
  %".604" = icmp slt i64 %"loop.i.9", 16
  br i1 %".604", label %"loop.body.9", label %"loop.exit.10"
loop.body.9:
  %".606" = extractvalue {double*, i64, i64} %".3", 1
  %".607" = icmp uge i64 %"loop.i.9", %".606"
  br i1 %".607", label %"loop.body.9.if", label %"loop.body.9.endif"
loop.exit.10:
  %".619" = extractvalue {double*, i64, i64} %".3", 1
  %".620" = icmp uge i64 0, %".619"
  br i1 %".620", label %"loop.exit.10.if", label %"loop.exit.10.endif"
loop.body.9.if:
  ret i64 1
loop.body.9.endif:
  %".610" = extractvalue {double*, i64, i64} %".3", 0
  %".611" = getelementptr double, double* %".610", i64 %"loop.i.9"
  %".612" = extractvalue {double*, i64, i64} %".3", 2
  %".613" = icmp eq i64 %".612", 0
  br i1 %".613", label %"loop.body.9.endif.if", label %"loop.body.9.endif.endif"
loop.body.9.endif.if:
  ret i64 1
loop.body.9.endif.endif:
  store double              0x0, double* %".611"
  %".617" = add i64 %"loop.i.9", 1
  br label %"loop.header.9"
loop.exit.10.if:
  ret i64 1
loop.exit.10.endif:
  %".623" = extractvalue {double*, i64, i64} %".3", 0
  %".624" = getelementptr double, double* %".623", i64 0
  %".625" = extractvalue {double*, i64, i64} %".3", 2
  %".626" = icmp eq i64 %".625", 0
  br i1 %".626", label %"loop.exit.10.endif.if", label %"loop.exit.10.endif.endif"
loop.exit.10.endif.if:
  ret i64 1
loop.exit.10.endif.endif:
  store double 0x3ff0000000000000, double* %".624"
  br label %"loop.header.10"
loop.header.10:
  %"loop.i.10" = phi  i64 [0, %"loop.exit.10.endif.endif"], [%".702", %"loop.body.10.endif.endif....endif.endif"]
  %".631" = icmp slt i64 %"loop.i.10", 3
  br i1 %".631", label %"loop.body.10", label %"loop.exit.11"
loop.body.10:
  %".633" = add i64 %"loop.i.10", 1
  %".634" = mul i64 %".633", 4
  %".635" = add i64 %".634", 1
  %".636" = mul i64 %"loop.i.10", 3
  %".637" = add i64 9, %".636"
  %".638" = extractvalue {double*, i64, i64} %".4", 1
  %".639" = icmp uge i64 %".637", %".638"
  br i1 %".639", label %"loop.body.10.if", label %"loop.body.10.endif"
loop.exit.11:
  %".704" = extractvalue {double*, i64, i64} %".3", 1
  %".705" = icmp uge i64 5, %".704"
  br i1 %".705", label %"loop.exit.11.if", label %"loop.exit.11.endif"
loop.body.10.if:
  ret i64 1
loop.body.10.endif:
  %".642" = extractvalue {double*, i64, i64} %".4", 0
  %".643" = getelementptr double, double* %".642", i64 %".637"
  %".644" = load double, double* %".643"
  %".645" = extractvalue {double*, i64, i64} %".3", 1
  %".646" = icmp uge i64 %".635", %".645"
  br i1 %".646", label %"loop.body.10.endif.if", label %"loop.body.10.endif.endif"
loop.body.10.endif.if:
  ret i64 1
loop.body.10.endif.endif:
  %".649" = extractvalue {double*, i64, i64} %".3", 0
  %".650" = getelementptr double, double* %".649", i64 %".635"
  %".651" = extractvalue {double*, i64, i64} %".3", 2
  %".652" = icmp eq i64 %".651", 0
  br i1 %".652", label %"loop.body.10.endif.endif.if", label %"loop.body.10.endif.endif.endif"
loop.body.10.endif.endif.if:
  ret i64 1
loop.body.10.endif.endif.endif:
  store double %".644", double* %".650"
  %".656" = add i64 %"loop.i.10", 1
  %".657" = mul i64 %".656", 4
  %".658" = add i64 %".657", 2
  %".659" = mul i64 %"loop.i.10", 3
  %".660" = add i64 11, %".659"
  %".661" = extractvalue {double*, i64, i64} %".4", 1
  %".662" = icmp uge i64 %".660", %".661"
  br i1 %".662", label %"loop.body.10.endif.endif.endif.if", label %"loop.body.10.endif.endif.endif.endif"
loop.body.10.endif.endif.endif.if:
  ret i64 1
loop.body.10.endif.endif.endif.endif:
  %".665" = extractvalue {double*, i64, i64} %".4", 0
  %".666" = getelementptr double, double* %".665", i64 %".660"
  %".667" = load double, double* %".666"
  %".668" = extractvalue {double*, i64, i64} %".3", 1
  %".669" = icmp uge i64 %".658", %".668"
  br i1 %".669", label %"loop.body.10.endif.endif.endif.endif.if", label %"loop.body.10.endif.endif.endif.endif.endif"
loop.body.10.endif.endif.endif.endif.if:
  ret i64 1
loop.body.10.endif.endif.endif.endif.endif:
  %".672" = extractvalue {double*, i64, i64} %".3", 0
  %".673" = getelementptr double, double* %".672", i64 %".658"
  %".674" = extractvalue {double*, i64, i64} %".3", 2
  %".675" = icmp eq i64 %".674", 0
  br i1 %".675", label %"loop.body.10.endif.endif.endif.endif.endif.if", label %"loop.body.10.endif.endif.endif.endif.endif.endif"
loop.body.10.endif.endif.endif.endif.endif.if:
  ret i64 1
loop.body.10.endif.endif.endif.endif.endif.endif:
  store double %".667", double* %".673"
  %".679" = add i64 %"loop.i.10", 1
  %".680" = mul i64 %".679", 4
  %".681" = add i64 %".680", 3
  %".682" = mul i64 %"loop.i.10", 3
  %".683" = add i64 10, %".682"
  %".684" = extractvalue {double*, i64, i64} %".4", 1
  %".685" = icmp uge i64 %".683", %".684"
  br i1 %".685", label %"loop.body.10.endif.endif.endif.endif.endif.endif.if", label %"loop.body.10.endif.endif.endif.endif.endif.endif.endif"
loop.body.10.endif.endif.endif.endif.endif.endif.if:
  ret i64 1
loop.body.10.endif.endif.endif.endif.endif.endif.endif:
  %".688" = extractvalue {double*, i64, i64} %".4", 0
  %".689" = getelementptr double, double* %".688", i64 %".683"
  %".690" = load double, double* %".689"
  %".691" = extractvalue {double*, i64, i64} %".3", 1
  %".692" = icmp uge i64 %".681", %".691"
  br i1 %".692", label %"loop.body.10.endif.endif....if", label %"loop.body.10.endif.endif....endif"
loop.body.10.endif.endif....if:
  ret i64 1
loop.body.10.endif.endif....endif:
  %".695" = extractvalue {double*, i64, i64} %".3", 0
  %".696" = getelementptr double, double* %".695", i64 %".681"
  %".697" = extractvalue {double*, i64, i64} %".3", 2
  %".698" = icmp eq i64 %".697", 0
  br i1 %".698", label %"loop.body.10.endif.endif....endif.if", label %"loop.body.10.endif.endif....endif.endif"
loop.body.10.endif.endif....endif.if:
  ret i64 1
loop.body.10.endif.endif....endif.endif:
  store double %".690", double* %".696"
  %".702" = add i64 %"loop.i.10", 1
  br label %"loop.header.10"
loop.exit.11.if:
  ret i64 1
loop.exit.11.endif:
  %".708" = extractvalue {double*, i64, i64} %".3", 0
  %".709" = getelementptr double, double* %".708", i64 5
  %".710" = load double, double* %".709"
  %".711" = extractvalue {double*, i64, i64} %".3", 1
  %".712" = icmp uge i64 10, %".711"
  br i1 %".712", label %"loop.exit.11.endif.if", label %"loop.exit.11.endif.endif"
loop.exit.11.endif.if:
  ret i64 1
loop.exit.11.endif.endif:
  %".715" = extractvalue {double*, i64, i64} %".3", 0
  %".716" = getelementptr double, double* %".715", i64 10
  %".717" = load double, double* %".716"
  %".718" = extractvalue {double*, i64, i64} %".3", 1
  %".719" = icmp uge i64 15, %".718"
  br i1 %".719", label %"loop.exit.11.endif.endif.if", label %"loop.exit.11.endif.endif.endif"
loop.exit.11.endif.endif.if:
  ret i64 1
loop.exit.11.endif.endif.endif:
  %".722" = extractvalue {double*, i64, i64} %".3", 0
  %".723" = getelementptr double, double* %".722", i64 15
  %".724" = load double, double* %".723"
  %".725" = fmul double %".717", %".724"
  %".726" = extractvalue {double*, i64, i64} %".3", 1
  %".727" = icmp uge i64 11, %".726"
  br i1 %".727", label %"loop.exit.11.endif.endif.endif.if", label %"loop.exit.11.endif.endif.endif.endif"
loop.exit.11.endif.endif.endif.if:
  ret i64 1
loop.exit.11.endif.endif.endif.endif:
  %".730" = extractvalue {double*, i64, i64} %".3", 0
  %".731" = getelementptr double, double* %".730", i64 11
  %".732" = load double, double* %".731"
  %".733" = extractvalue {double*, i64, i64} %".3", 1
  %".734" = icmp uge i64 14, %".733"
  br i1 %".734", label %"loop.exit.11.endif.endif.endif.endif.if", label %"loop.exit.11.endif.endif.endif.endif.endif"
loop.exit.11.endif.endif.endif.endif.if:
  ret i64 1
loop.exit.11.endif.endif.endif.endif.endif:
  %".737" = extractvalue {double*, i64, i64} %".3", 0
  %".738" = getelementptr double, double* %".737", i64 14
  %".739" = load double, double* %".738"
  %".740" = fmul double %".732", %".739"
  %".741" = fsub double %".725", %".740"
  %".742" = fmul double %".710", %".741"
  %".743" = extractvalue {double*, i64, i64} %".3", 1
  %".744" = icmp uge i64 6, %".743"
  br i1 %".744", label %"loop.exit.11.endif.endif.endif.endif.endif.if", label %"loop.exit.11.endif.endif.endif.endif.endif.endif"
loop.exit.11.endif.endif.endif.endif.endif.if:
  ret i64 1
loop.exit.11.endif.endif.endif.endif.endif.endif:
  %".747" = extractvalue {double*, i64, i64} %".3", 0
  %".748" = getelementptr double, double* %".747", i64 6
  %".749" = load double, double* %".748"
  %".750" = extractvalue {double*, i64, i64} %".3", 1
  %".751" = icmp uge i64 9, %".750"
  br i1 %".751", label %"loop.exit.11.endif.endif.endif.endif.endif.endif.if", label %"loop.exit.11.endif.endif.endif.endif.endif.endif.endif"
loop.exit.11.endif.endif.endif.endif.endif.endif.if:
  ret i64 1
loop.exit.11.endif.endif.endif.endif.endif.endif.endif:
  %".754" = extractvalue {double*, i64, i64} %".3", 0
  %".755" = getelementptr double, double* %".754", i64 9
  %".756" = load double, double* %".755"
  %".757" = extractvalue {double*, i64, i64} %".3", 1
  %".758" = icmp uge i64 15, %".757"
  br i1 %".758", label %"loop.exit.11.endif.endif....if", label %"loop.exit.11.endif.endif....endif"
loop.exit.11.endif.endif....if:
  ret i64 1
loop.exit.11.endif.endif....endif:
  %".761" = extractvalue {double*, i64, i64} %".3", 0
  %".762" = getelementptr double, double* %".761", i64 15
  %".763" = load double, double* %".762"
  %".764" = fmul double %".756", %".763"
  %".765" = extractvalue {double*, i64, i64} %".3", 1
  %".766" = icmp uge i64 11, %".765"
  br i1 %".766", label %"loop.exit.11.endif.endif....endif.if", label %"loop.exit.11.endif.endif....endif.endif"
loop.exit.11.endif.endif....endif.if:
  ret i64 1
loop.exit.11.endif.endif....endif.endif:
  %".769" = extractvalue {double*, i64, i64} %".3", 0
  %".770" = getelementptr double, double* %".769", i64 11
  %".771" = load double, double* %".770"
  %".772" = extractvalue {double*, i64, i64} %".3", 1
  %".773" = icmp uge i64 13, %".772"
  br i1 %".773", label %"loop.exit.11.endif.endif....endif.endif.if", label %"loop.exit.11.endif.endif....endif.endif.endif"
loop.exit.11.endif.endif....endif.endif.if:
  ret i64 1
loop.exit.11.endif.endif....endif.endif.endif:
  %".776" = extractvalue {double*, i64, i64} %".3", 0
  %".777" = getelementptr double, double* %".776", i64 13
  %".778" = load double, double* %".777"
  %".779" = fmul double %".771", %".778"
  %".780" = fsub double %".764", %".779"
  %".781" = fmul double %".749", %".780"
  %".782" = fsub double %".742", %".781"
  %".783" = extractvalue {double*, i64, i64} %".3", 1
  %".784" = icmp uge i64 7, %".783"
  br i1 %".784", label %"loop.exit.11.endif.endif....endif.endif.endif.if", label %"loop.exit.11.endif.endif....endif.endif.endif.endif"
loop.exit.11.endif.endif....endif.endif.endif.if:
  ret i64 1
loop.exit.11.endif.endif....endif.endif.endif.endif:
  %".787" = extractvalue {double*, i64, i64} %".3", 0
  %".788" = getelementptr double, double* %".787", i64 7
  %".789" = load double, double* %".788"
  %".790" = extractvalue {double*, i64, i64} %".3", 1
  %".791" = icmp uge i64 9, %".790"
  br i1 %".791", label %"loop.exit.11.endif.endif....if.1", label %"loop.exit.11.endif.endif....endif.1"
loop.exit.11.endif.endif....if.1:
  ret i64 1
loop.exit.11.endif.endif....endif.1:
  %".794" = extractvalue {double*, i64, i64} %".3", 0
  %".795" = getelementptr double, double* %".794", i64 9
  %".796" = load double, double* %".795"
  %".797" = extractvalue {double*, i64, i64} %".3", 1
  %".798" = icmp uge i64 14, %".797"
  br i1 %".798", label %"loop.exit.11.endif.endif....endif.1.if", label %"loop.exit.11.endif.endif....endif.1.endif"
loop.exit.11.endif.endif....endif.1.if:
  ret i64 1
loop.exit.11.endif.endif....endif.1.endif:
  %".801" = extractvalue {double*, i64, i64} %".3", 0
  %".802" = getelementptr double, double* %".801", i64 14
  %".803" = load double, double* %".802"
  %".804" = fmul double %".796", %".803"
  %".805" = extractvalue {double*, i64, i64} %".3", 1
  %".806" = icmp uge i64 10, %".805"
  br i1 %".806", label %"loop.exit.11.endif.endif....endif.1.endif.if", label %"loop.exit.11.endif.endif....endif.1.endif.endif"
loop.exit.11.endif.endif....endif.1.endif.if:
  ret i64 1
loop.exit.11.endif.endif....endif.1.endif.endif:
  %".809" = extractvalue {double*, i64, i64} %".3", 0
  %".810" = getelementptr double, double* %".809", i64 10
  %".811" = load double, double* %".810"
  %".812" = extractvalue {double*, i64, i64} %".3", 1
  %".813" = icmp uge i64 13, %".812"
  br i1 %".813", label %"loop.exit.11.endif.endif....endif.1.endif.endif.if", label %"loop.exit.11.endif.endif....endif.1.endif.endif.endif"
loop.exit.11.endif.endif....endif.1.endif.endif.if:
  ret i64 1
loop.exit.11.endif.endif....endif.1.endif.endif.endif:
  %".816" = extractvalue {double*, i64, i64} %".3", 0
  %".817" = getelementptr double, double* %".816", i64 13
  %".818" = load double, double* %".817"
  %".819" = fmul double %".811", %".818"
  %".820" = fsub double %".804", %".819"
  %".821" = fmul double %".789", %".820"
  %".822" = fadd double %".782", %".821"
  %".823" = fcmp olt double %".822",              0x0
  br i1 %".823", label %"if.then.11", label %"if.else.11"
if.then.11:
  br label %"loop.header.11"
if.else.11:
  br label %"if.merge.11"
if.merge.11:
  br label %"if.merge"
loop.header.11:
  %"loop.i.11" = phi  i64 [0, %"if.then.11"], [%".850", %"loop.body.11.endif.endif.endif"]
  %".826" = icmp slt i64 %"loop.i.11", 3
  br i1 %".826", label %"loop.body.11", label %"loop.exit.12"
loop.body.11:
  %".828" = add i64 %"loop.i.11", 1
  %".829" = mul i64 %".828", 4
  %".830" = add i64 %".829", 1
  %".831" = extractvalue {double*, i64, i64} %".3", 1
  %".832" = icmp uge i64 %".830", %".831"
  br i1 %".832", label %"loop.body.11.if", label %"loop.body.11.endif"
loop.exit.12:
  br label %"if.merge.11"
loop.body.11.if:
  ret i64 1
loop.body.11.endif:
  %".835" = extractvalue {double*, i64, i64} %".3", 0
  %".836" = getelementptr double, double* %".835", i64 %".830"
  %".837" = load double, double* %".836"
  %".838" = fneg double %".837"
  %".839" = extractvalue {double*, i64, i64} %".3", 1
  %".840" = icmp uge i64 %".830", %".839"
  br i1 %".840", label %"loop.body.11.endif.if", label %"loop.body.11.endif.endif"
loop.body.11.endif.if:
  ret i64 1
loop.body.11.endif.endif:
  %".843" = extractvalue {double*, i64, i64} %".3", 0
  %".844" = getelementptr double, double* %".843", i64 %".830"
  %".845" = extractvalue {double*, i64, i64} %".3", 2
  %".846" = icmp eq i64 %".845", 0
  br i1 %".846", label %"loop.body.11.endif.endif.if", label %"loop.body.11.endif.endif.endif"
loop.body.11.endif.endif.if:
  ret i64 1
loop.body.11.endif.endif.endif:
  store double %".838", double* %".844"
  %".850" = add i64 %"loop.i.11", 1
  br label %"loop.header.11"
}

declare double @"llvm.sqrt.f64"(double %".1")

define i64 @"eigenframe"({double*, i64, i64}* %".1", i64 %".2")
{
entry:
  %".4" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 0
  %".5" = load {double*, i64, i64}, {double*, i64, i64}* %".4"
  %".6" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 1
  %".7" = load {double*, i64, i64}, {double*, i64, i64}* %".6"
  %".8" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 2
  %".9" = load {double*, i64, i64}, {double*, i64, i64}* %".8"
  %".10" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 3
  %".11" = load {double*, i64, i64}, {double*, i64, i64}* %".10"
  %".12" = call i64 @"_eigenframe"({double*, i64, i64} %".5", {double*, i64, i64} %".7", {double*, i64, i64} %".9", {double*, i64, i64} %".11", i64 0, i64 0)
  ret i64 %".12"
}

define internal i64 @"_merge"({double*, i64, i64} %".1", {double*, i64, i64} %".2", {double*, i64, i64} %".3", {double*, i64, i64} %".4", i64 %".5", i64 %".6")
{
entry:
  br label %"loop.header"
loop.header:
  %"loop.i" = phi  i64 [0, %"entry"], [%".132", %"loop.exit.1"]
  %".9" = icmp slt i64 %"loop.i", 16
  br i1 %".9", label %"loop.body", label %"loop.exit"
loop.body:
  br label %"loop.header.1"
loop.exit:
  ret i64 0
loop.header.1:
  %"loop.i.1" = phi  i64 [0, %"loop.body"], [%".130", %"loop.exit.2.endif.endif"]
  %".12" = icmp slt i64 %"loop.i.1", 16
  br i1 %".12", label %"loop.body.1", label %"loop.exit.1"
loop.body.1:
  br label %"loop.header.2"
loop.exit.1:
  %".132" = add i64 %"loop.i", 1
  br label %"loop.header"
loop.header.2:
  %"loop.i.2" = phi  i64 [0, %"loop.body.1"], [%".115", %"loop.body.2.endif.endif.endif.endif.endif.endif.endif"]
  %"loop.carry0" = phi  double [             0x0, %"loop.body.1"], [%".114", %"loop.body.2.endif.endif.endif.endif.endif.endif.endif"]
  %".15" = icmp slt i64 %"loop.i.2", 16
  br i1 %".15", label %"loop.body.2", label %"loop.exit.2"
loop.body.2:
  %".17" = icmp eq i64 4, 0
  %".18" = icmp eq i64 %"loop.i.2", -9223372036854775808
  %".19" = icmp eq i64 4, -1
  %".20" = and i1 %".18", %".19"
  %".21" = or i1 %".17", %".20"
  br i1 %".21", label %"loop.body.2.if", label %"loop.body.2.endif"
loop.exit.2:
  %"loop.exit.3" = phi  double [%"loop.carry0", %"loop.header.2"]
  %".117" = mul i64 %"loop.i", 16
  %".118" = add i64 %".117", %"loop.i.1"
  %".119" = extractvalue {double*, i64, i64} %".4", 1
  %".120" = icmp uge i64 %".118", %".119"
  br i1 %".120", label %"loop.exit.2.if", label %"loop.exit.2.endif"
loop.body.2.if:
  ret i64 1
loop.body.2.endif:
  %".24" = select  i1 %".20", i64 0, i64 %"loop.i.2"
  %".25" = select  i1 %".21", i64 1, i64 4
  %".26" = sdiv i64 %".24", %".25"
  %".27" = srem i64 %".24", %".25"
  %".28" = icmp ne i64 %".27", 0
  %".29" = xor i64 %".24", %".25"
  %".30" = icmp slt i64 %".29", 0
  %".31" = and i1 %".28", %".30"
  %".32" = add i64 %".27", %".25"
  %".33" = select  i1 %".31", i64 %".32", i64 %".27"
  %".34" = mul i64 %".33", 4
  %".35" = icmp eq i64 4, 0
  %".36" = icmp eq i64 %"loop.i", -9223372036854775808
  %".37" = icmp eq i64 4, -1
  %".38" = and i1 %".36", %".37"
  %".39" = or i1 %".35", %".38"
  br i1 %".39", label %"loop.body.2.endif.if", label %"loop.body.2.endif.endif"
loop.body.2.endif.if:
  ret i64 1
loop.body.2.endif.endif:
  %".42" = select  i1 %".38", i64 0, i64 %"loop.i"
  %".43" = select  i1 %".39", i64 1, i64 4
  %".44" = sdiv i64 %".42", %".43"
  %".45" = srem i64 %".42", %".43"
  %".46" = icmp ne i64 %".45", 0
  %".47" = xor i64 %".42", %".43"
  %".48" = icmp slt i64 %".47", 0
  %".49" = and i1 %".46", %".48"
  %".50" = add i64 %".45", %".43"
  %".51" = select  i1 %".49", i64 %".50", i64 %".45"
  %".52" = add i64 %".34", %".51"
  %".53" = extractvalue {double*, i64, i64} %".1", 1
  %".54" = icmp uge i64 %".52", %".53"
  br i1 %".54", label %"loop.body.2.endif.endif.if", label %"loop.body.2.endif.endif.endif"
loop.body.2.endif.endif.if:
  ret i64 1
loop.body.2.endif.endif.endif:
  %".57" = extractvalue {double*, i64, i64} %".1", 0
  %".58" = getelementptr double, double* %".57", i64 %".52"
  %".59" = load double, double* %".58"
  %".60" = icmp eq i64 4, 0
  %".61" = icmp eq i64 %"loop.i.2", -9223372036854775808
  %".62" = icmp eq i64 4, -1
  %".63" = and i1 %".61", %".62"
  %".64" = or i1 %".60", %".63"
  br i1 %".64", label %"loop.body.2.endif.endif.endif.if", label %"loop.body.2.endif.endif.endif.endif"
loop.body.2.endif.endif.endif.if:
  ret i64 1
loop.body.2.endif.endif.endif.endif:
  %".67" = select  i1 %".63", i64 0, i64 %"loop.i.2"
  %".68" = select  i1 %".64", i64 1, i64 4
  %".69" = sdiv i64 %".67", %".68"
  %".70" = srem i64 %".67", %".68"
  %".71" = icmp ne i64 %".70", 0
  %".72" = xor i64 %".67", %".68"
  %".73" = icmp slt i64 %".72", 0
  %".74" = and i1 %".71", %".73"
  %".75" = sub i64 %".69", 1
  %".76" = select  i1 %".74", i64 %".75", i64 %".69"
  %".77" = mul i64 %".76", 4
  %".78" = icmp eq i64 4, 0
  %".79" = icmp eq i64 %"loop.i", -9223372036854775808
  %".80" = icmp eq i64 4, -1
  %".81" = and i1 %".79", %".80"
  %".82" = or i1 %".78", %".81"
  br i1 %".82", label %"loop.body.2.endif.endif.endif.endif.if", label %"loop.body.2.endif.endif.endif.endif.endif"
loop.body.2.endif.endif.endif.endif.if:
  ret i64 1
loop.body.2.endif.endif.endif.endif.endif:
  %".85" = select  i1 %".81", i64 0, i64 %"loop.i"
  %".86" = select  i1 %".82", i64 1, i64 4
  %".87" = sdiv i64 %".85", %".86"
  %".88" = srem i64 %".85", %".86"
  %".89" = icmp ne i64 %".88", 0
  %".90" = xor i64 %".85", %".86"
  %".91" = icmp slt i64 %".90", 0
  %".92" = and i1 %".89", %".91"
  %".93" = sub i64 %".87", 1
  %".94" = select  i1 %".92", i64 %".93", i64 %".87"
  %".95" = add i64 %".77", %".94"
  %".96" = extractvalue {double*, i64, i64} %".2", 1
  %".97" = icmp uge i64 %".95", %".96"
  br i1 %".97", label %"loop.body.2.endif.endif.endif.endif.endif.if", label %"loop.body.2.endif.endif.endif.endif.endif.endif"
loop.body.2.endif.endif.endif.endif.endif.if:
  ret i64 1
loop.body.2.endif.endif.endif.endif.endif.endif:
  %".100" = extractvalue {double*, i64, i64} %".2", 0
  %".101" = getelementptr double, double* %".100", i64 %".95"
  %".102" = load double, double* %".101"
  %".103" = fmul double %".59", %".102"
  %".104" = mul i64 %"loop.i.2", 16
  %".105" = add i64 %".104", %"loop.i.1"
  %".106" = extractvalue {double*, i64, i64} %".3", 1
  %".107" = icmp uge i64 %".105", %".106"
  br i1 %".107", label %"loop.body.2.endif.endif.endif.endif.endif.endif.if", label %"loop.body.2.endif.endif.endif.endif.endif.endif.endif"
loop.body.2.endif.endif.endif.endif.endif.endif.if:
  ret i64 1
loop.body.2.endif.endif.endif.endif.endif.endif.endif:
  %".110" = extractvalue {double*, i64, i64} %".3", 0
  %".111" = getelementptr double, double* %".110", i64 %".105"
  %".112" = load double, double* %".111"
  %".113" = fmul double %".103", %".112"
  %".114" = fadd double %"loop.carry0", %".113"
  %".115" = add i64 %"loop.i.2", 1
  br label %"loop.header.2"
loop.exit.2.if:
  ret i64 1
loop.exit.2.endif:
  %".123" = extractvalue {double*, i64, i64} %".4", 0
  %".124" = getelementptr double, double* %".123", i64 %".118"
  %".125" = extractvalue {double*, i64, i64} %".4", 2
  %".126" = icmp eq i64 %".125", 0
  br i1 %".126", label %"loop.exit.2.endif.if", label %"loop.exit.2.endif.endif"
loop.exit.2.endif.if:
  ret i64 1
loop.exit.2.endif.endif:
  store double %"loop.exit.3", double* %".124"
  %".130" = add i64 %"loop.i.1", 1
  br label %"loop.header.1"
}

define i64 @"merge"({double*, i64, i64}* %".1", i64 %".2")
{
entry:
  %".4" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 0
  %".5" = load {double*, i64, i64}, {double*, i64, i64}* %".4"
  %".6" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 1
  %".7" = load {double*, i64, i64}, {double*, i64, i64}* %".6"
  %".8" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 2
  %".9" = load {double*, i64, i64}, {double*, i64, i64}* %".8"
  %".10" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 3
  %".11" = load {double*, i64, i64}, {double*, i64, i64}* %".10"
  %".12" = call i64 @"_merge"({double*, i64, i64} %".5", {double*, i64, i64} %".7", {double*, i64, i64} %".9", {double*, i64, i64} %".11", i64 0, i64 0)
  ret i64 %".12"
}

define internal i64 @"_apply"({double*, i64, i64} %".1", {double*, i64, i64} %".2", {double*, i64, i64} %".3", i64 %".4", i64 %".5", i64 %".6")
{
entry:
  br label %"loop.header"
loop.header:
  %"loop.i" = phi  i64 [0, %"entry"], [%".54", %"loop.exit.1"]
  %".9" = icmp slt i64 %"loop.i", %".4"
  br i1 %".9", label %"loop.body", label %"loop.exit"
loop.body:
  br label %"loop.header.1"
loop.exit:
  ret i64 0
loop.header.1:
  %"loop.i.1" = phi  i64 [0, %"loop.body"], [%".52", %"loop.exit.2.endif.endif"]
  %".12" = icmp slt i64 %"loop.i.1", 16
  br i1 %".12", label %"loop.body.1", label %"loop.exit.1"
loop.body.1:
  br label %"loop.header.2"
loop.exit.1:
  %".54" = add i64 %"loop.i", 1
  br label %"loop.header"
loop.header.2:
  %"loop.i.2" = phi  i64 [0, %"loop.body.1"], [%".37", %"loop.body.2.endif.endif"]
  %"loop.carry0" = phi  double [             0x0, %"loop.body.1"], [%".36", %"loop.body.2.endif.endif"]
  %".15" = icmp slt i64 %"loop.i.2", 16
  br i1 %".15", label %"loop.body.2", label %"loop.exit.2"
loop.body.2:
  %".17" = mul i64 %"loop.i.1", 16
  %".18" = add i64 %".17", %"loop.i.2"
  %".19" = extractvalue {double*, i64, i64} %".2", 1
  %".20" = icmp uge i64 %".18", %".19"
  br i1 %".20", label %"loop.body.2.if", label %"loop.body.2.endif"
loop.exit.2:
  %"loop.exit.3" = phi  double [%"loop.carry0", %"loop.header.2"]
  %".39" = mul i64 %"loop.i", 16
  %".40" = add i64 %".39", %"loop.i.1"
  %".41" = extractvalue {double*, i64, i64} %".3", 1
  %".42" = icmp uge i64 %".40", %".41"
  br i1 %".42", label %"loop.exit.2.if", label %"loop.exit.2.endif"
loop.body.2.if:
  ret i64 1
loop.body.2.endif:
  %".23" = extractvalue {double*, i64, i64} %".2", 0
  %".24" = getelementptr double, double* %".23", i64 %".18"
  %".25" = load double, double* %".24"
  %".26" = mul i64 %"loop.i", 16
  %".27" = add i64 %".26", %"loop.i.2"
  %".28" = extractvalue {double*, i64, i64} %".1", 1
  %".29" = icmp uge i64 %".27", %".28"
  br i1 %".29", label %"loop.body.2.endif.if", label %"loop.body.2.endif.endif"
loop.body.2.endif.if:
  ret i64 1
loop.body.2.endif.endif:
  %".32" = extractvalue {double*, i64, i64} %".1", 0
  %".33" = getelementptr double, double* %".32", i64 %".27"
  %".34" = load double, double* %".33"
  %".35" = fmul double %".25", %".34"
  %".36" = fadd double %"loop.carry0", %".35"
  %".37" = add i64 %"loop.i.2", 1
  br label %"loop.header.2"
loop.exit.2.if:
  ret i64 1
loop.exit.2.endif:
  %".45" = extractvalue {double*, i64, i64} %".3", 0
  %".46" = getelementptr double, double* %".45", i64 %".40"
  %".47" = extractvalue {double*, i64, i64} %".3", 2
  %".48" = icmp eq i64 %".47", 0
  br i1 %".48", label %"loop.exit.2.endif.if", label %"loop.exit.2.endif.endif"
loop.exit.2.endif.if:
  ret i64 1
loop.exit.2.endif.endif:
  store double %"loop.exit.3", double* %".46"
  %".52" = add i64 %"loop.i.1", 1
  br label %"loop.header.1"
}

define i64 @"apply"({double*, i64, i64}* %".1", i64 %".2")
{
entry:
  %".4" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 0
  %".5" = load {double*, i64, i64}, {double*, i64, i64}* %".4"
  %".6" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 1
  %".7" = load {double*, i64, i64}, {double*, i64, i64}* %".6"
  %".8" = getelementptr {double*, i64, i64}, {double*, i64, i64}* %".1", i64 2
  %".9" = load {double*, i64, i64}, {double*, i64, i64}* %".8"
  %".10" = call i64 @"_apply"({double*, i64, i64} %".5", {double*, i64, i64} %".7", {double*, i64, i64} %".9", i64 %".2", i64 0, i64 0)
  ret i64 %".10"
}
