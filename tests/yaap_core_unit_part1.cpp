#include "yaap_core_unit_common.hpp"

void
TestTypesAndRegistry()
{
	static_assert(sizeof(LogicalType) == 16);
	static_assert(std::is_trivially_copyable_v<LogicalType>);

	TypeRegistry reg;
	LogicalType name1 = reg.RegisterExternal(
		"pg.name", PhysicalType::FIXED_BYTES, 64,
		kCapPassThroughSafe | kCapByteHashEq | kCapByteOrderable, 0, 0, 19, -1);
	LogicalType name2 = reg.RegisterExternal(
		"pg.name", PhysicalType::FIXED_BYTES, 64,
		kCapPassThroughSafe | kCapByteHashEq | kCapByteOrderable, 0, 0, 19, -1);
	assert(name1.ext_handle >= 100);
	assert(name1.ext_handle == name2.ext_handle);
	assert(name1.physical_type == PhysicalType::FIXED_BYTES);
	assert(name1.IsPassThroughSafe() && name1.SupportsByteHashEq() && name1.SupportsByteOrder());

	LogicalType jsonb = reg.RegisterExternal(
		"pg.jsonb", PhysicalType::VAR_BYTES, 0, kCapPassThroughSafe, 0, 0, 3802, -1);
	assert(jsonb.ext_handle != name1.ext_handle);
	assert(jsonb.IsPassThroughSafe() && !jsonb.SupportsByteHashEq() && !jsonb.SupportsByteOrder());

	const ExternalTypeDescriptor *desc = reg.Find(jsonb.ext_handle);
	assert(desc != nullptr && desc->name == "pg.jsonb" && desc->host_type_tag == 3802);

	int64_t r64 = 0;
	assert(RescaleInt64Constant(1234, 2, 4, r64) && r64 == 123400);
	assert(FormatWideIntDecimal(WideIntFromInt64(-105), 2) == "-1.05");

	const FunctionRegistry &freg = FunctionRegistry::Instance();
	for (size_t id = 1; id < static_cast<size_t>(NativeKernelId::kCount); ++id)
	{
		const NativeKernelId kid = static_cast<NativeKernelId>(id);
		const NativeKernelMeta *k = freg.ResolveKernel(kid);
		assert(k != nullptr);
		assert(k->fn != nullptr);
	}

	assert(LogicalType::Decimal(15, 2) == LogicalType::Decimal(15, 2));
	assert(LogicalType::Decimal(15, 2).physical_type == PhysicalType::INT64);
	assert(LogicalType::Decimal(30, 6) == LogicalType::Decimal(30, 6));
	assert(LogicalType::Decimal(30, 6).physical_type == PhysicalType::INT128);
	assert(LogicalType::Decimal(15, 2) != LogicalType::Decimal(30, 6));

	const LogicalType dec8_2 = LogicalType::Decimal(8, 2);
	const LogicalType dec15_2 = LogicalType::Decimal(15, 2);
	const LogicalType dec18_2 = LogicalType::Decimal(18, 2);
	const LogicalType dec18_0 = LogicalType::Decimal(18, 0);
	const LogicalType dec30_6 = LogicalType::Decimal(30, 6);
	const LogicalType mul_small = yaap::ComputeDecimalBinaryResultType(
		NativeKernelId::kMulDec, dec8_2, dec8_2, false);
	assert(mul_small == LogicalType::Decimal(18, 4));
	assert(mul_small.physical_type == PhysicalType::INT64);
	const LogicalType mul_res = yaap::ComputeDecimalBinaryResultType(
		NativeKernelId::kMulDec, dec15_2, dec15_2, false);
	assert(mul_res == LogicalType::Decimal(38, 4));
	assert(mul_res.physical_type == PhysicalType::INT128);
	const LogicalType mul_18_2 = yaap::ComputeDecimalBinaryResultType(
		NativeKernelId::kMulDec, dec18_2, dec18_2, false);
	assert(mul_18_2 == LogicalType::Decimal(38, 4));
	assert(mul_18_2.physical_type == PhysicalType::INT128);
	const LogicalType add_18_0 = yaap::ComputeDecimalBinaryResultType(
		NativeKernelId::kAddDec, dec18_0, dec18_0, false);
	assert(add_18_0 == LogicalType::Decimal(38, 0));
	assert(add_18_0.physical_type == PhysicalType::INT128);
	const LogicalType div_small = yaap::ComputeDecimalBinaryResultType(
		NativeKernelId::kDivDec, dec8_2, dec8_2, true);
	assert(div_small == LogicalType::Decimal(18, 6));
	assert(div_small.physical_type == PhysicalType::INT64);
	const LogicalType div_const = yaap::ComputeDecimalBinaryResultType(
		NativeKernelId::kDivDec, dec15_2, dec15_2, true);
	assert(div_const == LogicalType::Decimal(38, 6));
	assert(div_const.physical_type == PhysicalType::INT128);
	const LogicalType add_wide = yaap::ComputeDecimalBinaryResultType(
		NativeKernelId::kAddDec, dec15_2, dec30_6, false);
	assert(add_wide == LogicalType::Decimal(38, 6));
	assert(add_wide.physical_type == PhysicalType::INT128);

	yaap::SynthesizedBinaryBinding cmp_bind{};
	assert(yaap::TryResolveComparisonBinding("=", LogicalType::Invalid(), LogicalType::Integer(), cmp_bind));
	assert(cmp_bind.bound_fn.native_kernel_id == NativeKernelId::kCmpI32);
	assert(yaap::TryResolveComparisonBinding("=", LogicalType::Uuid(), LogicalType::Uuid(), cmp_bind));
	assert(cmp_bind.bound_fn.native_kernel_id == NativeKernelId::kCmpBytesEqNe);
	assert(yaap::TryResolveComparisonBinding("<", LogicalType::Varbinary(), LogicalType::Varbinary(), cmp_bind));
	assert(cmp_bind.bound_fn.native_kernel_id == NativeKernelId::kCmpBytesOrder);
	assert(!yaap::TryResolveComparisonBinding("=", jsonb, jsonb, cmp_bind));
	assert(!yaap::TryResolveComparisonBinding("<", jsonb, jsonb, cmp_bind));
	LogicalType ext_eq = reg.RegisterExternal(
		"pg.enum_test", PhysicalType::UINT32, 4,
		kCapPassThroughSafe | kCapByteHashEq, 0, 0, 99999, -1);
	assert(yaap::TryResolveComparisonBinding("=", ext_eq, ext_eq, cmp_bind));
	assert(cmp_bind.bound_fn.native_kernel_id == NativeKernelId::kCmpU32);
	assert(!yaap::TryResolveComparisonBinding("<", ext_eq, ext_eq, cmp_bind));
	assert(yaap::TryResolveComparisonBinding("=", name1, name2, cmp_bind));
	assert(cmp_bind.bound_fn.native_kernel_id == NativeKernelId::kCmpBytesEqNe);
	assert(yaap::TryResolveComparisonBinding("<", name1, name2, cmp_bind));
	assert(cmp_bind.bound_fn.native_kernel_id == NativeKernelId::kCmpBytesOrder);

	yaap::SynthesizedBinaryBinding arith_bind{};
	assert(yaap::TryResolveBinaryArithBinding("+", LogicalType::Integer(), dec15_2, false, arith_bind));
	assert(arith_bind.bound_fn.native_kernel_id == NativeKernelId::kAddDec);
	assert(arith_bind.lhs_cast_kernel == NativeKernelId::kCastIntToDec);
	assert(arith_bind.rhs_cast_kernel == NativeKernelId::kNone);
	assert(arith_bind.return_type == LogicalType::Decimal(18, 2));
}

void
TestArithmeticAndNanComparisons()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	TestEvalBatchArena arena;
	arena.phys_count = 4;
	EvalBatch batch{};
	batch.physical_count = 4;
	batch.arena = &arena;
	EvalCtx ctx{};

	/* 1. Overflow in int32 add_checked */
	int32_t *a = arena.EnsureInt32Slot(0);
	EvalValidityMask *av = arena.EnsureValiditySlot(0);
	int32_t *b = arena.EnsureInt32Slot(1);
	arena.EnsureValiditySlot(1);
	a[0] = 10; b[0] = 20;
	a[1] = std::numeric_limits<int32_t>::max(); b[1] = 1;
	a[2] = -5; b[2] = 5;
	av->set_null(3); b[3] = 9;

	ExprProgram prog;
	uint16_t fn_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kAddI32Checked, "add_checked",
		{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer()));
	SerializedExprStep step{};
	step.kind = StepKind::CALL_SCALAR;
	step.func_binding_idx = fn_add;
	step.out = MakeStepOperand(2, LogicalType::Integer());
	std::vector<StepOperand> add_args{
		MakeStepOperand(0, LogicalType::Integer()),
		MakeStepOperand(1, LogicalType::Integer()),
	};
	prog.AppendStep(step, &add_args);
	BoundExprDesc desc{0, 1, 2, 0, 0};
	prog.exprs.push_back(desc);
	prog.ResolveBindings();

	bool caught_overflow = false;
	try
	{
		ExprExecutor::Execute(ctx, batch, prog);
	}
	catch (const CoreEvalError &e)
	{
		assert(e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE);
		caught_overflow = true;
	}
	assert(caught_overflow);

	/* 2. IEEE-754 NaN comparisons (NaN == NaN, NaN > 100) under -ffast-math */
	double *da = arena.EnsureDoubleSlot(3);
	arena.EnsureValiditySlot(3);
	double *db = arena.EnsureDoubleSlot(4);
	arena.EnsureValiditySlot(4);
	uint64_t qnan_bits = 0x7FF8000000000000ULL;
	double qnan = 0.0;
	std::memcpy(&qnan, &qnan_bits, sizeof(qnan));
	da[0] = qnan; db[0] = qnan;
	da[1] = qnan; db[1] = 100.0;
	da[2] = -0.0; db[2] = 0.0;
	da[3] = 2.5;  db[3] = 3.0;

	ExprProgram cmp_prog;
	uint16_t fn_eq = cmp_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpF64, "eq",
		{LogicalType::Double(), LogicalType::Double()}, LogicalType::Boolean(),
		KernelBindData::Cmp(CmpKind::EQ)));
	uint16_t fn_gt = cmp_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpF64, "gt",
		{LogicalType::Double(), LogicalType::Double()}, LogicalType::Boolean(),
		KernelBindData::Cmp(CmpKind::GT)));
	std::vector<StepOperand> dargs{
		MakeStepOperand(3, LogicalType::Double()),
		MakeStepOperand(4, LogicalType::Double()),
	};
	SerializedExprStep ceq{};
	ceq.kind = StepKind::CALL_SCALAR;
	ceq.func_binding_idx = fn_eq;
	ceq.bind_data = KernelBindData::Cmp(CmpKind::EQ);
	ceq.out = MakeStepOperand(5, LogicalType::Boolean());
	cmp_prog.AppendStep(ceq, &dargs);
	SerializedExprStep cgt = ceq;
	cgt.func_binding_idx = fn_gt;
	cgt.bind_data = KernelBindData::Cmp(CmpKind::GT);
	cgt.out = MakeStepOperand(6, LogicalType::Boolean());
	cmp_prog.AppendStep(cgt, &dargs);
	cmp_prog.exprs.push_back(BoundExprDesc{0, 1, 5, 0, 0});
	cmp_prog.exprs.push_back(BoundExprDesc{1, 1, 6, 0, 0});
	cmp_prog.ResolveBindings();
	ExprExecutor::Execute(ctx, batch, cmp_prog);

	const uint8_t *eq_out = arena.TryUInt8Slot(5);
	const uint8_t *gt_out = arena.TryUInt8Slot(6);
	assert(eq_out[0] == 1 && gt_out[0] == 0);  /* NaN == NaN */
	assert(eq_out[1] == 0 && gt_out[1] == 1);  /* NaN > 100.0 */
	assert(eq_out[2] == 1 && gt_out[2] == 0);  /* -0.0 == 0.0 */
	assert(eq_out[3] == 0 && gt_out[3] == 0);  /* 2.5 < 3.0 */
}

void
TestDatetimeCastsAndStrings()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	TestEvalBatchArena arena;
	arena.phys_count = 3;
	EvalBatch batch{};
	batch.physical_count = 3;
	batch.arena = &arena;
	EvalCtx ctx{};

	/* PG date 0 == 2000-01-01 (Saturday), 1970-01-01 -> unix epoch 0 on 1970-01-01 */
	int32_t *dates = arena.EnsureInt32Slot(0);
	arena.EnsureValiditySlot(0);
	dates[0] = 0;       /* 2000-01-01 (Saturday = dow 6, doy 1) */
	dates[1] = 366;     /* 2001-01-01 (2000 was leap year!) */
	dates[2] = -10957;  /* 1970-01-01 -> epoch 0 */

	ExprProgram prog;
	uint16_t fn_yr = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kExtractDateField, "extract_date",
		{LogicalType::Date()}, LogicalType::Bigint(),
		KernelBindData::Datetime(DatetimeField::YEAR)));
	uint16_t fn_ep = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kExtractDateField, "extract_date",
		{LogicalType::Date()}, LogicalType::Bigint(),
		KernelBindData::Datetime(DatetimeField::EPOCH)));
	std::vector<StepOperand> dargs{MakeStepOperand(0, LogicalType::Date())};

	SerializedExprStep s1{};
	s1.kind = StepKind::CALL_SCALAR;
	s1.func_binding_idx = fn_yr;
	s1.bind_data = KernelBindData::Datetime(DatetimeField::YEAR);
	s1.out = MakeStepOperand(1, LogicalType::Bigint());
	prog.AppendStep(s1, &dargs);

	SerializedExprStep s2 = s1;
	s2.func_binding_idx = fn_ep;
	s2.bind_data = KernelBindData::Datetime(DatetimeField::EPOCH);
	s2.out = MakeStepOperand(2, LogicalType::Bigint());
	prog.AppendStep(s2, &dargs);

	prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
	prog.exprs.push_back(BoundExprDesc{1, 1, 2, 0, 0});
	prog.ResolveBindings();
	ExprExecutor::Execute(ctx, batch, prog);

	const int64_t *yrs = arena.TryInt64Slot(1);
	const int64_t *eps = arena.TryInt64Slot(2);
	assert(yrs[0] == 2000);
	assert(yrs[1] == 2001);
	assert(yrs[2] == 1970 && eps[2] == 0);

	/* Cast decimal(2) -> integer (PG half-away-from-zero: 1.50->2, -1.50->-2, 2.49->2) */
	int64_t *dec = arena.EnsureInt64Slot(3);
	arena.EnsureValiditySlot(3);
	dec[0] = 150;
	dec[1] = -150;
	dec[2] = 249;

	ExprProgram cprog;
	uint16_t fn_d2i = cprog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCastDecToInt, "cast",
		{LogicalType::Decimal(10, 2)}, LogicalType::Integer()));
	std::vector<StepOperand> cargs{MakeStepOperand(3, LogicalType::Decimal(10, 2))};
	SerializedExprStep sc{};
	sc.kind = StepKind::CALL_SCALAR;
	sc.func_binding_idx = fn_d2i;
	sc.out = MakeStepOperand(4, LogicalType::Integer());
	cprog.AppendStep(sc, &cargs);

	/* Cast int64 -> string */
	uint16_t fn_i2s = cprog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCastIntToStr, "cast",
		{LogicalType::Bigint()}, LogicalType::Varchar()));
	std::vector<StepOperand> iargs{MakeStepOperand(1, LogicalType::Bigint())};
	SerializedExprStep si{};
	si.kind = StepKind::CALL_SCALAR;
	si.func_binding_idx = fn_i2s;
	si.out = MakeStepOperand(5, LogicalType::Varchar());
	cprog.AppendStep(si, &iargs);

	cprog.exprs.push_back(BoundExprDesc{0, 1, 4, 0, 0});
	cprog.exprs.push_back(BoundExprDesc{1, 1, 5, 0, 0});
	cprog.ResolveBindings();
	ExprExecutor::Execute(ctx, batch, cprog);

	const int32_t *iout = arena.TryInt32Slot(4);
	assert(iout[0] == 2 && iout[1] == -2 && iout[2] == 2);
	assert(ReadStr(arena, batch, 5, 0) == "2000");
	assert(ReadStr(arena, batch, 5, 2) == "1970");
}

void
TestMaskedCaseShortCircuit()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	TestEvalBatchArena arena;
	arena.phys_count = 4;
	EvalBatch batch{};
	batch.physical_count = 4;
	batch.arena = &arena;
	EvalCtx ctx{};

	/* cond_col (slot 0): [2, 0, NULL, 5] */
	int32_t *c = arena.EnsureInt32Slot(0);
	EvalValidityMask *cv = arena.EnsureValiditySlot(0);
	c[0] = 2; c[1] = 0; cv->set_null(2); c[3] = 5;

	/* Query expression: CASE WHEN c > 0 THEN 100 / c ELSE -1 END
	 * Div-by-zero on row 1 (c=0) MUST NOT execute because MASK_CASE_THEN masks it out! */
	ExprProgram prog;
	uint16_t fn_gt = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpI32, "gt",
		{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
		KernelBindData::Cmp(CmpKind::GT)));
	uint16_t fn_div = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kDivI32Checked, "divide_checked",
		{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer()));

	StepOperand op_c = MakeStepOperand(0, LogicalType::Integer());
	StepOperand op_zero = MakeStepOperand(1, LogicalType::Integer());
	StepOperand op_cond = MakeStepOperand(2, LogicalType::Boolean());
	StepOperand op_100 = MakeStepOperand(3, LogicalType::Integer());
	StepOperand op_div = MakeStepOperand(4, LogicalType::Integer());
	StepOperand op_m1 = MakeStepOperand(5, LogicalType::Integer());
	StepOperand op_out = MakeStepOperand(6, LogicalType::Integer());

	/* step 0: MASK_CASE_BEGIN -> out slot 6 */
	SerializedExprStep s0{};
	s0.kind = StepKind::MASK_CASE_BEGIN;
	s0.out = op_out;
	prog.AppendStep(s0);

	/* step 1: op_zero = 0 */
	SerializedExprStep s1{};
	s1.kind = StepKind::CONST_INT32;
	s1.imm_u64 = 0;
	s1.out = op_zero;
	prog.AppendStep(s1);

	/* step 2: op_cond = (op_c > 0) */
	SerializedExprStep s2{};
	s2.kind = StepKind::CALL_SCALAR;
	s2.func_binding_idx = fn_gt;
	s2.bind_data = KernelBindData::Cmp(CmpKind::GT);
	s2.out = op_cond;
	std::vector<StepOperand> gt_args{op_c, op_zero};
	prog.AppendStep(s2, &gt_args);

	/* step 3: MASK_CASE_THEN(cond=op_cond, skip_offset=3 steps -> jump to step 6 if taken==0) */
	SerializedExprStep s3{};
	s3.kind = StepKind::MASK_CASE_THEN;
	s3.imm_u64 = 3;  /* skip s4, s5, s6 */
	s3.out = op_out;
	std::vector<StepOperand> then_args{op_cond};
	prog.AppendStep(s3, &then_args);

	/* step 4: op_100 = 100 */
	SerializedExprStep s4{};
	s4.kind = StepKind::CONST_INT32;
	s4.imm_u64 = 100;
	s4.out = op_100;
	prog.AppendStep(s4);

	/* step 5: op_div = 100 / op_c */
	SerializedExprStep s5{};
	s5.kind = StepKind::CALL_SCALAR;
	s5.func_binding_idx = fn_div;
	s5.out = op_div;
	std::vector<StepOperand> div_args{op_100, op_c};
	prog.AppendStep(s5, &div_args);

	/* step 6: MASK_CASE_COMMIT_BRANCH(val=op_div) -> out */
	SerializedExprStep s6{};
	s6.kind = StepKind::MASK_CASE_COMMIT_BRANCH;
	s6.imm_u64 = 2;  /* if remaining==0 skip ELSE steps s7, s8 */
	s6.out = op_out;
	std::vector<StepOperand> commit_args{op_div};
	prog.AppendStep(s6, &commit_args);

	/* step 7: op_m1 = -1 */
	SerializedExprStep s7{};
	s7.kind = StepKind::CONST_INT32;
	s7.imm_u64 = static_cast<uint64_t>(static_cast<int64_t>(-1));
	s7.out = op_m1;
	prog.AppendStep(s7);

	/* step 8: MASK_CASE_COMMIT_BRANCH(val=op_m1) -> out */
	SerializedExprStep s8{};
	s8.kind = StepKind::MASK_CASE_COMMIT_BRANCH;
	s8.imm_u64 = 0;
	s8.out = op_out;
	std::vector<StepOperand> else_args{op_m1};
	prog.AppendStep(s8, &else_args);

	/* step 9: MASK_CASE_END */
	SerializedExprStep s9{};
	s9.kind = StepKind::MASK_CASE_END;
	s9.out = op_out;
	prog.AppendStep(s9);

	prog.exprs.push_back(BoundExprDesc{0, static_cast<uint16_t>(prog.steps.size()), op_out.slot, 0, 0});
	prog.ResolveBindings();
	ExprExecutor::Execute(ctx, batch, prog);

	const int32_t *out = arena.TryInt32Slot(op_out.slot);
	const EvalValidityMask *ov = arena.TryValiditySlot(op_out.slot);
	assert((ov == nullptr || ov->row_is_valid(0)) && out[0] == 50);
	assert((ov == nullptr || ov->row_is_valid(1)) && out[1] == -1);
	assert((ov == nullptr || ov->row_is_valid(2)) && out[2] == -1);
	assert((ov == nullptr || ov->row_is_valid(3)) && out[3] == 20);
}

void
TestThreeValuedBoolean()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	TestEvalBatchArena arena;
	arena.phys_count = 3;
	EvalBatch batch{};
	batch.physical_count = 3;
	batch.arena = &arena;
	EvalCtx ctx{};

	uint8_t *a = arena.EnsureUInt8Slot(0);
	arena.EnsureValiditySlot(0);
	uint8_t *b = arena.EnsureUInt8Slot(1);
	EvalValidityMask *bv = arena.EnsureValiditySlot(1);
	/* row0: FALSE AND NULL -> FALSE; row1: TRUE AND NULL -> NULL; row2: TRUE AND TRUE -> TRUE */
	a[0] = 0; bv->set_null(0);
	a[1] = 1; bv->set_null(1);
	a[2] = 1; b[2] = 1;

	ExprProgram prog;
	uint16_t fn_and = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kBoolAnd, "bool_and",
		{LogicalType::Boolean(), LogicalType::Boolean()}, LogicalType::Boolean()));
	SerializedExprStep s{};
	s.kind = StepKind::CALL_SCALAR;
	s.func_binding_idx = fn_and;
	s.out = MakeStepOperand(2, LogicalType::Boolean());
	std::vector<StepOperand> args{
		MakeStepOperand(0, LogicalType::Boolean()),
		MakeStepOperand(1, LogicalType::Boolean()),
	};
	prog.AppendStep(s, &args);
	prog.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
	prog.ResolveBindings();
	ExprExecutor::Execute(ctx, batch, prog);

	const uint8_t *out = arena.TryUInt8Slot(2);
	const EvalValidityMask *ov = arena.TryValiditySlot(2);
	assert(ov != nullptr);
	assert(ov->row_is_valid(0) && out[0] == 0);
	assert(ov->row_is_null(1));
	assert(ov->row_is_valid(2) && out[2] == 1);
}

void
TestIntegerOverflowAndAliasing()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	auto make_bin_prog = [&](NativeKernelId kid, const char *name, LogicalTypeId /*tid*/, PhysicalType bank) {
		LogicalType lt = LogicalType::Bigint();
		switch (bank)
		{
			case PhysicalType::INT16:   lt = LogicalType::Smallint(); break;
			case PhysicalType::INT32:   lt = LogicalType::Integer(); break;
			case PhysicalType::UINT32:  lt = LogicalType::UInteger(); break;
			case PhysicalType::INT64:   lt = LogicalType::Bigint(); break;
			case PhysicalType::FLOAT32: lt = LogicalType::Real(); break;
			case PhysicalType::FLOAT64: lt = LogicalType::Double(); break;
			default:                    lt = LogicalType::Bigint(); break;
		}
		ExprProgram p;
		uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(kid, name, {lt, lt}, lt));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
		s.out = MakeStepOperand(2, lt);
		std::vector<StepOperand> args{
			MakeStepOperand(0, lt),
			MakeStepOperand(1, lt),
		};
		p.AppendStep(s, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		p.ResolveBindings();
		return p;
	};

	auto expect_throw = [&](NativeKernelId kid, const char *name, LogicalTypeId tid, PhysicalType bank,
							int64_t lv, int64_t rv, CoreErrorCode code) {
		TestEvalBatchArena arena;
		arena.phys_count = 4;
		EvalBatch batch{};
		batch.physical_count = 4;
		batch.arena = &arena;
		EvalCtx ctx{};
		if (bank == PhysicalType::INT16)
		{
			auto *a = arena.EnsureInt16Slot(0);
			auto *b = arena.EnsureInt16Slot(1);
			arena.EnsureValiditySlot(0);
			arena.EnsureValiditySlot(1);
			a[0] = 1; b[0] = 1;
			a[1] = static_cast<int16_t>(lv); b[1] = static_cast<int16_t>(rv);
		}
		else if (bank == PhysicalType::INT32)
		{
			auto *a = arena.EnsureInt32Slot(0);
			auto *b = arena.EnsureInt32Slot(1);
			arena.EnsureValiditySlot(0);
			arena.EnsureValiditySlot(1);
			a[0] = 1; b[0] = 1;
			a[1] = static_cast<int32_t>(lv); b[1] = static_cast<int32_t>(rv);
		}
		else
		{
			auto *a = arena.EnsureInt64Slot(0);
			auto *b = arena.EnsureInt64Slot(1);
			arena.EnsureValiditySlot(0);
			arena.EnsureValiditySlot(1);
			a[0] = 1; b[0] = 1;
			a[1] = lv; b[1] = rv;
		}
		ExprProgram p = make_bin_prog(kid, name, tid, bank);
		bool caught = false;
		try { ExprExecutor::Execute(ctx, batch, p); }
		catch (const CoreEvalError &e) { assert(e.code() == code); caught = true; }
		assert(caught);
	};

	expect_throw(NativeKernelId::kAddI32Checked, "add", LogicalTypeId::INTEGER, PhysicalType::INT32,
				 std::numeric_limits<int32_t>::max(), 1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kSubI32Checked, "sub", LogicalTypeId::INTEGER, PhysicalType::INT32,
				 std::numeric_limits<int32_t>::min(), 1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kMulI32Checked, "mul", LogicalTypeId::INTEGER, PhysicalType::INT32,
				 std::numeric_limits<int32_t>::min(), -1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kDivI32Checked, "div", LogicalTypeId::INTEGER, PhysicalType::INT32,
				 std::numeric_limits<int32_t>::min(), -1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kDivI32Checked, "div", LogicalTypeId::INTEGER, PhysicalType::INT32,
				 10, 0, CoreErrorCode::DIVISION_BY_ZERO);
	expect_throw(NativeKernelId::kModI32Checked, "mod", LogicalTypeId::INTEGER, PhysicalType::INT32,
				 10, 0, CoreErrorCode::DIVISION_BY_ZERO);

	expect_throw(NativeKernelId::kAddI64Checked, "add", LogicalTypeId::BIGINT, PhysicalType::INT64,
				 std::numeric_limits<int64_t>::max(), 1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kSubI64Checked, "sub", LogicalTypeId::BIGINT, PhysicalType::INT64,
				 std::numeric_limits<int64_t>::min(), 1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kMulI64Checked, "mul", LogicalTypeId::BIGINT, PhysicalType::INT64,
				 std::numeric_limits<int64_t>::min(), -1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kDivI64Checked, "div", LogicalTypeId::BIGINT, PhysicalType::INT64,
				 std::numeric_limits<int64_t>::min(), -1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kDivI64Checked, "div", LogicalTypeId::BIGINT, PhysicalType::INT64,
				 10, 0, CoreErrorCode::DIVISION_BY_ZERO);

	/* MOD(INT_MIN, -1) == 0 for both int32 and int64 */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 2;
		EvalBatch batch{2, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		auto *a32 = arena.EnsureInt32Slot(0);
		auto *b32 = arena.EnsureInt32Slot(1);
		a32[0] = std::numeric_limits<int32_t>::min(); b32[0] = -1;
		a32[1] = -7; b32[1] = 3;
		ExprProgram p32 = make_bin_prog(NativeKernelId::kModI32Checked, "mod", LogicalTypeId::INTEGER, PhysicalType::INT32);
		ExprExecutor::Execute(ctx, batch, p32);
		assert(!SlotIsNull(arena, 2, 0) && arena.TryInt32Slot(2)[0] == 0);
		assert(arena.TryInt32Slot(2)[1] == -1);

		auto *a64 = arena.EnsureInt64Slot(0);
		auto *b64 = arena.EnsureInt64Slot(1);
		a64[0] = std::numeric_limits<int64_t>::min(); b64[0] = -1;
		a64[1] = 17; b64[1] = 5;
		ExprProgram p64 = make_bin_prog(NativeKernelId::kModI64Checked, "mod", LogicalTypeId::BIGINT, PhysicalType::INT64);
		ExprExecutor::Execute(ctx, batch, p64);
		assert(!SlotIsNull(arena, 2, 0) && arena.TryInt64Slot(2)[0] == 0);
		assert(arena.TryInt64Slot(2)[1] == 2);
	}

	/* Unary NEG / ABS overflow and inactive/null non-throw + DivideByZero Float */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 4;
		EvalBatch batch{4, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		auto *a32 = arena.EnsureInt32Slot(0);
		auto *av = arena.EnsureValiditySlot(0);
		a32[0] = std::numeric_limits<int32_t>::min(); av->set_null(0); /* NULL row must not throw */
		a32[1] = std::numeric_limits<int32_t>::min(); /* Filtered out row must not throw */
		a32[2] = -42;
		a32[3] = 10;
		uint16_t sel[3] = {0, 2, 3}; /* 75% selected -> IsDenseForArithmetic is true! */
		batch.has_selection = true;
		batch.sel_rows = sel;
		batch.sel_count = 3;

		ExprProgram pneg;
		uint16_t fn_neg = pneg.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kNegI32Checked, "neg", {LogicalType::Integer()}, LogicalType::Integer()));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fn_neg;
		s.out = MakeStepOperand(1, LogicalType::Integer());
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Integer())};
		pneg.AppendStep(s, &args);
		pneg.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		pneg.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, pneg);
		assert(SlotIsNull(arena, 1, 0));
		assert(arena.TryInt32Slot(1)[2] == 42 && arena.TryInt32Slot(1)[3] == -10);

		/* Now activate row 1 with ABS(INT32_MIN) -> must throw */
		ExprProgram pabs;
		SerializedExprStep s_abs = s;
		s_abs.func_binding_idx = pabs.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAbsI32Checked, "abs", {LogicalType::Integer()}, LogicalType::Integer()));
		pabs.AppendStep(s_abs, &args);
		pabs.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		pabs.ResolveBindings();
		batch.has_selection = false;
		bool caught_abs = false;
		try { ExprExecutor::Execute(ctx, batch, pabs); }
		catch (const CoreEvalError &e) { assert(e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE); caught_abs = true; }
		assert(caught_abs);
	}

	/* DivF64 by zero throws, inactive/NULL does not */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 4;
		EvalBatch batch{4, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		auto *da = arena.EnsureDoubleSlot(0);
		auto *db = arena.EnsureDoubleSlot(1);
		auto *bv = arena.EnsureValiditySlot(1);
		da[0] = 10.0; db[0] = 2.0;
		da[1] = 10.0; db[1] = 0.0; bv->set_null(1); /* NULL denominator -> NULL, no throw */
		da[2] = 10.0; db[2] = 0.0; /* Inactive -> no throw */
		da[3] = 9.0;  db[3] = 3.0;
		uint16_t sel[2] = {0, 1};
		batch.has_selection = true;
		batch.sel_rows = sel;
		batch.sel_count = 2;
		ExprProgram pf = make_bin_prog(NativeKernelId::kDivF64, "div", LogicalTypeId::DOUBLE, PhysicalType::FLOAT64);
		ExprExecutor::Execute(ctx, batch, pf);
		assert(arena.TryDoubleSlot(2)[0] == 5.0);
		assert(SlotIsNull(arena, 2, 1));

		batch.has_selection = false;
		bool caught_fdiv = false;
		try { ExprExecutor::Execute(ctx, batch, pf); }
		catch (const CoreEvalError &e) { assert(e.code() == CoreErrorCode::DIVISION_BY_ZERO); caught_fdiv = true; }
		assert(caught_fdiv);
	}

	/* In-place aliasing (out == lhs, out == rhs, out == both) + overflow check */
	{
		const uint16_t N = 128;
		TestEvalBatchArena arena;
		arena.phys_count = N;
		EvalBatch batch{N, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		auto *a = arena.EnsureInt32Slot(0);
		auto *b = arena.EnsureInt32Slot(1);
		auto *av = arena.EnsureValiditySlot(0);
		auto *bv = arena.EnsureValiditySlot(1);
		for (uint16_t i = 0; i < N; ++i)
		{
			a[i] = static_cast<int32_t>(i * 10);
			b[i] = static_cast<int32_t>(i + 5);
			if (i == 3) av->set_null(i);
			if (i == 9) bv->set_null(i);
		}
		auto run_inplace = [&](uint8_t out_slot, uint8_t l_slot, uint8_t r_slot) {
			ExprProgram p;
			uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kAddI32Checked, "add", {LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer()));
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = fid;
			s.out = MakeStepOperand(out_slot, LogicalType::Integer());
			std::vector<StepOperand> args{
				MakeStepOperand(l_slot, LogicalType::Integer()),
				MakeStepOperand(r_slot, LogicalType::Integer()),
			};
			p.AppendStep(s, &args);
			p.exprs.push_back(BoundExprDesc{0, 1, out_slot, 0, 0});
			p.ResolveBindings();
			ExprExecutor::Execute(ctx, batch, p);
		};
		run_inplace(0, 0, 1); /* out == lhs */
		for (uint16_t i = 0; i < N; ++i)
		{
			if (i == 3 || i == 9) assert(SlotIsNull(arena, 0, i));
			else assert(!SlotIsNull(arena, 0, i) && arena.TryInt32Slot(0)[i] == static_cast<int32_t>(i * 10 + i + 5));
		}
		/* Overflow on in-place out == both */
		a[50] = 1 << 30;
		av->set_valid(50);
		bool caught_ip = false;
		try { run_inplace(0, 0, 0); }
		catch (const CoreEvalError &e) { assert(e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE); caught_ip = true; }
		assert(caught_ip);
	}

	/* Inactive / Null overflow under 80% selection (dense path -> stage1 + stage2 recheck) for ColxConst and ConstxCol */
	{
		const uint16_t N = 100;
		TestEvalBatchArena arena;
		arena.phys_count = N;
		EvalBatch batch{N, true, nullptr, 0, &arena};
		uint16_t sel[80];
		for (uint16_t i = 0; i < 80; ++i) sel[i] = i;
		batch.sel_rows = sel;
		batch.sel_count = 80;
		auto *a = arena.EnsureInt64Slot(0);
		auto *av = arena.EnsureValiditySlot(0);
		for (uint16_t i = 0; i < N; ++i)
			a[i] = static_cast<int64_t>(i);
		av->set_null(5);
		a[5] = std::numeric_limits<int64_t>::max();  /* NULL active row */
		a[95] = std::numeric_limits<int64_t>::max(); /* Inactive row */
		arena.SetInt64Constant(1, 10, false);

		EvalCtx ctx{};
		ExprProgram pcc = make_bin_prog(NativeKernelId::kMulI64Checked, "mul", LogicalTypeId::BIGINT, PhysicalType::INT64);
		ExprExecutor::Execute(ctx, batch, pcc);
		assert(SlotIsNull(arena, 2, 5));
		assert(arena.TryInt64Slot(2)[10] == 100);
	}
}

void
TestNanEdgeCasesAndU32AndLengths()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* DOUBLE NaN edge cases: Inf, NaN on NULL row, ColxConst, ConstxCol, sparse */
	{
		uint64_t qnan_bits = 0x7FF8000000000000ULL;
		double qnan = 0.0;
		std::memcpy(&qnan, &qnan_bits, sizeof(qnan));
		const double pos_inf = std::numeric_limits<double>::infinity();
		const double neg_inf = -std::numeric_limits<double>::infinity();

		TestEvalBatchArena arena;
		arena.phys_count = 5;
		EvalBatch batch{5, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		auto *da = arena.EnsureDoubleSlot(0);
		auto *db = arena.EnsureDoubleSlot(1);
		auto *av = arena.EnsureValiditySlot(0);
		arena.EnsureValiditySlot(1);
		da[0] = qnan;    db[0] = pos_inf; /* NaN > +Inf */
		da[1] = qnan;    db[1] = qnan;    av->set_null(1); /* NULL row with NaN -> NULL */
		da[2] = neg_inf; db[2] = pos_inf; /* -Inf < +Inf */
		da[3] = -0.0;    db[3] = 0.0;     /* -0.0 == +0.0 */
		da[4] = qnan;    db[4] = 0.0;     /* NaN != 0.0 */

		auto run_cmp = [&](CmpKind kind, uint8_t lslot, uint8_t rslot, uint8_t oslot) {
			ExprProgram p;
			uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpF64, "cmp", {LogicalType::Double(), LogicalType::Double()}, LogicalType::Boolean(),
				KernelBindData::Cmp(kind)));
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = fid;
			s.bind_data = KernelBindData::Cmp(kind);
			s.out = MakeStepOperand(oslot, LogicalType::Boolean());
			std::vector<StepOperand> args{
				MakeStepOperand(lslot, LogicalType::Double()),
				MakeStepOperand(rslot, LogicalType::Double()),
			};
			p.AppendStep(s, &args);
			p.exprs.push_back(BoundExprDesc{0, 1, oslot, 0, 0});
			p.ResolveBindings();
			ExprExecutor::Execute(ctx, batch, p);
		};

		run_cmp(CmpKind::GT, 0, 1, 2);
		assert(!SlotIsNull(arena, 2, 0) && arena.TryUInt8Slot(2)[0] == 1);
		assert(SlotIsNull(arena, 2, 1));
		assert(arena.TryUInt8Slot(2)[2] == 0 && arena.TryUInt8Slot(2)[4] == 1);

		run_cmp(CmpKind::NE, 0, 0, 2);
		assert(!SlotIsNull(arena, 2, 0) && arena.TryUInt8Slot(2)[0] == 0); /* NaN != NaN -> false */

		/* ColxConst with NaN rhs and ConstxCol with NaN lhs, plus sparse selection */
		arena.SetDoubleConstant(3, qnan, false);
		run_cmp(CmpKind::EQ, 0, 3, 2);
		assert(arena.TryUInt8Slot(2)[0] == 1 && SlotIsNull(arena, 2, 1) && arena.TryUInt8Slot(2)[2] == 0);
		run_cmp(CmpKind::GT, 3, 0, 2);
		assert(arena.TryUInt8Slot(2)[0] == 0 && arena.TryUInt8Slot(2)[2] == 1);

		uint16_t sparse[2] = {0, 3};
		batch.has_selection = true;
		batch.sel_rows = sparse;
		batch.sel_count = 2;
		run_cmp(CmpKind::EQ, 0, 1, 2);
		assert(arena.TryUInt8Slot(2)[0] == 0 && arena.TryUInt8Slot(2)[3] == 1);
	}

	/* Unsigned UINT32 comparison: 0x80000001u > 1u */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		auto *u32 = arena.EnsureUInt32Slot(0);
		auto *v32 = arena.EnsureUInt32Slot(1);
		arena.EnsureValiditySlot(0);
		arena.EnsureValiditySlot(1);
		u32[0] = 0x80000001u; v32[0] = 1u;
		u32[1] = 0xFFFFFFFFu; v32[1] = 0u;
		u32[2] = 5u; v32[2] = 5u;

		ExprProgram p;
		uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpU32, "gt", {LogicalType::UInteger(), LogicalType::UInteger()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::GT)));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
		s.bind_data = KernelBindData::Cmp(CmpKind::GT);
		s.out = MakeStepOperand(2, LogicalType::Boolean());
		std::vector<StepOperand> args{
			MakeStepOperand(0, LogicalType::UInteger()),
			MakeStepOperand(1, LogicalType::UInteger()),
		};
		p.AppendStep(s, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		p.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p);
		assert(arena.TryUInt8Slot(2)[0] == 1 && arena.TryUInt8Slot(2)[1] == 1 && arena.TryUInt8Slot(2)[2] == 0);
	}

	/* Boundary lengths 0, 1, 7, 15, 16, 63, 64, 2047, 2048 across arithmetic, cmp, cast */
	const uint16_t lengths[] = {0, 1, 7, 15, 16, 63, 64, 2047, 2048};
	for (uint16_t n : lengths)
	{
		TestEvalBatchArena arena;
		arena.phys_count = n;
		EvalBatch batch{n, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		auto *a = arena.EnsureInt32Slot(0);
		auto *b = arena.EnsureInt32Slot(1);
		auto *av = arena.EnsureValiditySlot(0);
		arena.EnsureValiditySlot(1);
		for (uint16_t i = 0; i < n; ++i)
		{
			a[i] = static_cast<int32_t>(i * 3 - 500);
			b[i] = static_cast<int32_t>(i - 200);
			if (i % 19 == 0) av->set_null(i);
		}
		ExprProgram p;
		uint16_t f_add = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "add", {LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer()));
		uint16_t f_cmp = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "lt", {LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::LT)));
		uint16_t f_cast = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastIntToInt, "cast", {LogicalType::Integer()}, LogicalType::Bigint()));

		StepOperand oa = MakeStepOperand(0, LogicalType::Integer());
		StepOperand ob = MakeStepOperand(1, LogicalType::Integer());
		StepOperand oadd = MakeStepOperand(2, LogicalType::Integer());
		StepOperand ocmp = MakeStepOperand(3, LogicalType::Boolean());
		StepOperand ocast = MakeStepOperand(4, LogicalType::Bigint());

		SerializedExprStep s0{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, oadd, 0, 0, 0};
		std::vector<StepOperand> ab{oa, ob};
		p.AppendStep(s0, &ab);
		SerializedExprStep s1{StepKind::CALL_SCALAR, 0, f_cmp, {}, 0, 0, ocmp, 0, 0, 0, KernelBindData::Cmp(CmpKind::LT)};
		std::vector<StepOperand> ac{oadd, ob};
		p.AppendStep(s1, &ac);
		SerializedExprStep s2{StepKind::CALL_SCALAR, 0, f_cast, {}, 0, 0, ocast, 0, 0, 0};
		std::vector<StepOperand> acast{oadd};
		p.AppendStep(s2, &acast);
		p.exprs.push_back(BoundExprDesc{0, 2, 3, 0, 0});
		p.exprs.push_back(BoundExprDesc{2, 1, 4, 0, 0});
		p.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p);

		for (uint16_t i = 0; i < n; ++i)
		{
			if (i % 19 == 0)
			{
				assert(SlotIsNull(arena, 3, i) && SlotIsNull(arena, 4, i));
			}
			else
			{
				const int32_t sum = static_cast<int32_t>(a[i] + b[i]);
				assert(!SlotIsNull(arena, 3, i) && arena.TryUInt8Slot(3)[i] == (sum < b[i] ? 1 : 0));
				assert(!SlotIsNull(arena, 4, i) && arena.TryInt64Slot(4)[i] == static_cast<int64_t>(sum));
			}
		}
	}

	/* Const x Const and Const NULL under active_rows_override keep inactive rows untouched */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 4;
		EvalBatch batch{4, false, nullptr, 0, &arena};
		auto *out = arena.EnsureInt32Slot(2);
		arena.EnsureValiditySlot(2)->set_all_valid();
		for (int i = 0; i < 4; ++i) out[i] = 777;
		arena.SetInt32Constant(0, 10, false);
		arena.SetInt32Constant(1, 25, false);

		uint16_t active[2] = {1, 3};
		EvalCtx ctx{};
		ctx.active_rows_override = active;
		ctx.active_count_override = 2;

		ExprProgram p;
		uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "add", {LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer()));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
		s.out = MakeStepOperand(2, LogicalType::Integer());
		std::vector<StepOperand> args{
			MakeStepOperand(0, LogicalType::Integer()),
			MakeStepOperand(1, LogicalType::Integer()),
		};
		p.AppendStep(s, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		p.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p);
		assert(!arena.IsConstant(2));
		assert(out[0] == 777 && out[1] == 35 && out[2] == 777 && out[3] == 35);
		assert(!SlotIsNull(arena, 2, 0) && !SlotIsNull(arena, 2, 1) && !SlotIsNull(arena, 2, 2) && !SlotIsNull(arena, 2, 3));

		arena.SetInt32Constant(1, 0, true);
		ExprExecutor::Execute(ctx, batch, p);
		assert(!SlotIsNull(arena, 2, 0) && SlotIsNull(arena, 2, 1) && !SlotIsNull(arena, 2, 2) && SlotIsNull(arena, 2, 3));
	}
}

void
TestDatetimeEdgeCasesAndBooleanAndLike()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* Date <-> Timestamp overflow & negative timestamps, DateAddInt, DateSubDate */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		auto *ts = arena.EnsureInt64Slot(0);
		arena.EnsureValiditySlot(0);
		ts[0] = -1LL;               /* -1 us -> day -1 */
		ts[1] = -86400000000LL;     /* -1 day -> day -1 */
		ts[2] = -86400000001LL;     /* -1 day - 1 us -> day -2 */

		ExprProgram p;
		uint16_t f_t2d = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastTimestampToDate, "date", {LogicalType::Timestamp()}, LogicalType::Date()));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = f_t2d;
		s.out = MakeStepOperand(1, LogicalType::Date());
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Timestamp())};
		p.AppendStep(s, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		p.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p);
		assert(arena.TryInt32Slot(1)[0] == -1 && arena.TryInt32Slot(1)[1] == -1 && arena.TryInt32Slot(1)[2] == -2);

		/* CastDateToTimestamp & CastTimestampToDate: +/-infinity sentinels preserved, finite edges, PG range overflow */
		{
			TestEvalBatchArena cast_arena;
			cast_arena.phys_count = 3;
			EvalBatch cast_batch{3, false, nullptr, 0, &cast_arena};
			EvalCtx cast_ctx{};

			cast_arena.SetInt32Constant(0, std::numeric_limits<int32_t>::max(), false);
			ExprProgram p2;
			uint16_t f_d2t = p2.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCastDateToTimestamp, "timestamp", {LogicalType::Date()}, LogicalType::Timestamp()));
			SerializedExprStep s2{StepKind::CALL_SCALAR, 0, f_d2t, {}, 0, 0, MakeStepOperand(1, LogicalType::Timestamp()), 0, 0, 0};
			std::vector<StepOperand> a2{MakeStepOperand(0, LogicalType::Date())};
			p2.AppendStep(s2, &a2);
			p2.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
			p2.ResolveBindings();
			ExprExecutor::Execute(cast_ctx, cast_batch, p2);
			assert(cast_arena.IsConstant(1) && cast_arena.ConstantInt64(1) == std::numeric_limits<int64_t>::max());

			cast_arena.SetInt32Constant(0, std::numeric_limits<int32_t>::min(), false);
			ExprExecutor::Execute(cast_ctx, cast_batch, p2);
			assert(cast_arena.IsConstant(1) && cast_arena.ConstantInt64(1) == std::numeric_limits<int64_t>::min());

			cast_arena.SetInt32Constant(0, -2451545, false);
			ExprExecutor::Execute(cast_ctx, cast_batch, p2);
			assert(cast_arena.IsConstant(1) && cast_arena.ConstantInt64(1) == int64_t{-2451545} * 86400000000LL);

			cast_arena.SetInt32Constant(0, 106751982, false);
			ExprExecutor::Execute(cast_ctx, cast_batch, p2);
			assert(cast_arena.IsConstant(1) && cast_arena.ConstantInt64(1) == int64_t{106751982} * 86400000000LL);

			cast_arena.SetInt32Constant(0, 106751983, false);
			bool caught_dt_ov = false;
			try { ExprExecutor::Execute(cast_ctx, cast_batch, p2); }
			catch (const CoreEvalError &e) { assert(e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE); caught_dt_ov = true; }
			assert(caught_dt_ov);

			auto *dvec = cast_arena.EnsureInt32Slot(2);
			cast_arena.EnsureValiditySlot(2);
			dvec[0] = std::numeric_limits<int32_t>::max();
			dvec[1] = std::numeric_limits<int32_t>::min();
			dvec[2] = 0;
			ExprProgram p2v;
			uint16_t f_d2tv = p2v.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCastDateToTimestamp, "timestamp", {LogicalType::Date()}, LogicalType::Timestamp()));
			SerializedExprStep s2v{StepKind::CALL_SCALAR, 0, f_d2tv, {}, 0, 0, MakeStepOperand(3, LogicalType::Timestamp()), 0, 0, 0};
			std::vector<StepOperand> a2v{MakeStepOperand(2, LogicalType::Date())};
			p2v.AppendStep(s2v, &a2v);
			p2v.exprs.push_back(BoundExprDesc{0, 1, 3, 0, 0});
			p2v.ResolveBindings();
			ExprExecutor::Execute(cast_ctx, cast_batch, p2v);
			assert(cast_arena.TryInt64Slot(3)[0] == std::numeric_limits<int64_t>::max());
			assert(cast_arena.TryInt64Slot(3)[1] == std::numeric_limits<int64_t>::min());
			assert(cast_arena.TryInt64Slot(3)[2] == 0);

			cast_arena.SetInt64Constant(4, std::numeric_limits<int64_t>::max(), false);
			ExprProgram p2b;
			uint16_t f_t2d_inf = p2b.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCastTimestampToDate, "date", {LogicalType::Timestamp()}, LogicalType::Date()));
			SerializedExprStep s2b{StepKind::CALL_SCALAR, 0, f_t2d_inf, {}, 0, 0, MakeStepOperand(5, LogicalType::Date()), 0, 0, 0};
			std::vector<StepOperand> a2b{MakeStepOperand(4, LogicalType::Timestamp())};
			p2b.AppendStep(s2b, &a2b);
			p2b.exprs.push_back(BoundExprDesc{0, 1, 5, 0, 0});
			p2b.ResolveBindings();
			ExprExecutor::Execute(cast_ctx, cast_batch, p2b);
			assert(cast_arena.IsConstant(5) && cast_arena.ConstantInt32(5) == std::numeric_limits<int32_t>::max());

			cast_arena.SetInt64Constant(4, std::numeric_limits<int64_t>::min(), false);
			ExprExecutor::Execute(cast_ctx, cast_batch, p2b);
			assert(cast_arena.IsConstant(5) && cast_arena.ConstantInt32(5) == std::numeric_limits<int32_t>::min());

			auto *tvec = cast_arena.EnsureInt64Slot(6);
			cast_arena.EnsureValiditySlot(6);
			tvec[0] = std::numeric_limits<int64_t>::max();
			tvec[1] = std::numeric_limits<int64_t>::min();
			tvec[2] = -1LL;
			ExprProgram p2bv;
			uint16_t f_t2dv = p2bv.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCastTimestampToDate, "date", {LogicalType::Timestamp()}, LogicalType::Date()));
			SerializedExprStep s2bv{StepKind::CALL_SCALAR, 0, f_t2dv, {}, 0, 0, MakeStepOperand(7, LogicalType::Date()), 0, 0, 0};
			std::vector<StepOperand> a2bv{MakeStepOperand(6, LogicalType::Timestamp())};
			p2bv.AppendStep(s2bv, &a2bv);
			p2bv.exprs.push_back(BoundExprDesc{0, 1, 7, 0, 0});
			p2bv.ResolveBindings();
			ExprExecutor::Execute(cast_ctx, cast_batch, p2bv);
			assert(cast_arena.TryInt32Slot(7)[0] == std::numeric_limits<int32_t>::max());
			assert(cast_arena.TryInt32Slot(7)[1] == std::numeric_limits<int32_t>::min());
			assert(cast_arena.TryInt32Slot(7)[2] == -1);
		}

		/* DateAddDays & DateSubDays */
		auto *d1 = arena.EnsureInt32Slot(4);
		auto *d2 = arena.EnsureInt32Slot(5);
		d1[0] = 100; d2[0] = 5;
		d1[1] = -10; d2[1] = 20;
		d1[2] = 0;   d2[2] = -3;
		ExprProgram p3;
		uint16_t f_dadd = p3.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDateAddDays, "date_pli", {LogicalType::Date(), LogicalType::Integer()}, LogicalType::Date()));
		uint16_t f_dsub = p3.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDateSubDays, "date_mii", {LogicalType::Date(), LogicalType::Integer()}, LogicalType::Date()));
		StepOperand od1 = MakeStepOperand(4, LogicalType::Date());
		StepOperand od2 = MakeStepOperand(5, LogicalType::Integer());
		StepOperand oadd = MakeStepOperand(6, LogicalType::Date());
		StepOperand osub = MakeStepOperand(7, LogicalType::Date());
		SerializedExprStep s3{StepKind::CALL_SCALAR, 0, f_dadd, {}, 0, 0, oadd, 0, 0, 0};
		std::vector<StepOperand> a3{od1, od2};
		p3.AppendStep(s3, &a3);
		SerializedExprStep s4{StepKind::CALL_SCALAR, 0, f_dsub, {}, 0, 0, osub, 0, 0, 0};
		std::vector<StepOperand> a4{oadd, od2};
		p3.AppendStep(s4, &a4);
		p3.exprs.push_back(BoundExprDesc{0, 2, 7, 0, 0});
		p3.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p3);
		assert(arena.TryInt32Slot(6)[0] == 105 && arena.TryInt32Slot(6)[1] == 10 && arena.TryInt32Slot(6)[2] == -3);
		assert(arena.TryInt32Slot(7)[0] == 100 && arena.TryInt32Slot(7)[1] == -10 && arena.TryInt32Slot(7)[2] == 0);
	}

	/* Dense 128-row BoolAnd/BoolOr/BoolNot/IsNull/IsNotNull incl. in-place IsNull */
	{
		const uint16_t N = 128;
		TestEvalBatchArena arena;
		arena.phys_count = N;
		EvalBatch batch{N, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		auto *a = arena.EnsureUInt8Slot(0);
		auto *b = arena.EnsureUInt8Slot(1);
		auto *av = arena.EnsureValiditySlot(0);
		auto *bv = arena.EnsureValiditySlot(1);
		for (uint16_t i = 0; i < N; ++i)
		{
			const uint16_t la = static_cast<uint16_t>(i % 3);
			const uint16_t lb = static_cast<uint16_t>((i / 3) % 3);
			if (la == 2)
				av->set_null(i);
			a[i] = (la == 1) ? 1 : 0;
			if (lb == 2)
				bv->set_null(i);
			b[i] = (lb == 1) ? 1 : 0;
		}
		ExprProgram p;
		uint16_t f_and = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolAnd, "and", {LogicalType::Boolean(), LogicalType::Boolean()}, LogicalType::Boolean()));
		uint16_t f_or = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolOr, "or", {LogicalType::Boolean(), LogicalType::Boolean()}, LogicalType::Boolean()));
		uint16_t f_not = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolNot, "not", {LogicalType::Boolean()}, LogicalType::Boolean()));
		uint16_t f_isn = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kIsNull, "isnull", {LogicalType::Boolean()}, LogicalType::Boolean()));
		uint16_t f_inn = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kIsNotNull, "isnotnull", {LogicalType::Boolean()}, LogicalType::Boolean()));

		StepOperand oa = MakeStepOperand(0, LogicalType::Boolean());
		StepOperand ob = MakeStepOperand(1, LogicalType::Boolean());
		StepOperand oand = MakeStepOperand(2, LogicalType::Boolean());
		StepOperand oor = MakeStepOperand(3, LogicalType::Boolean());
		StepOperand onot = MakeStepOperand(4, LogicalType::Boolean());
		StepOperand oinn = MakeStepOperand(5, LogicalType::Boolean());
		std::vector<StepOperand> ab{oa, ob};
		SerializedExprStep s0{StepKind::CALL_SCALAR, 0, f_and, {}, 0, 0, oand, 0, 0, 0};
		SerializedExprStep s1{StepKind::CALL_SCALAR, 0, f_or, {}, 0, 0, oor, 0, 0, 0};
		SerializedExprStep s2{StepKind::CALL_SCALAR, 0, f_not, {}, 0, 0, onot, 0, 0, 0};
		SerializedExprStep s3{StepKind::CALL_SCALAR, 0, f_inn, {}, 0, 0, oinn, 0, 0, 0};
		SerializedExprStep s4{StepKind::CALL_SCALAR, 0, f_isn, {}, 0, 0, oa, 0, 0, 0}; /* in-place out == in! */
		std::vector<StepOperand> just_a{oa};
		p.AppendStep(s0, &ab);
		p.AppendStep(s1, &ab);
		p.AppendStep(s2, &just_a);
		p.AppendStep(s3, &just_a);
		p.AppendStep(s4, &just_a);
		p.exprs.push_back(BoundExprDesc{0, 5, 0, 0, 0});
		p.ResolveBindings();
		const EvalValidityMask orig_av = *av;
		std::vector<uint8_t> orig_a(a, a + N);
		ExprExecutor::Execute(ctx, batch, p);

		for (uint16_t i = 0; i < N; ++i)
		{
			const bool ln = orig_av.row_is_null(i), rn = bv->row_is_null(i);
			const bool lv = orig_a[i] != 0, rv = b[i] != 0;
			if ((!ln && !lv) || (!rn && !rv))
				assert(!SlotIsNull(arena, 2, i) && arena.TryUInt8Slot(2)[i] == 0);
			else if (ln || rn)
				assert(SlotIsNull(arena, 2, i));
			else
				assert(!SlotIsNull(arena, 2, i) && arena.TryUInt8Slot(2)[i] == 1);

			if ((!ln && lv) || (!rn && rv))
				assert(!SlotIsNull(arena, 3, i) && arena.TryUInt8Slot(3)[i] == 1);
			else if (ln || rn)
				assert(SlotIsNull(arena, 3, i));
			else
				assert(!SlotIsNull(arena, 3, i) && arena.TryUInt8Slot(3)[i] == 0);

			if (ln) assert(SlotIsNull(arena, 4, i));
			else assert(!SlotIsNull(arena, 4, i) && arena.TryUInt8Slot(4)[i] == (!lv ? 1 : 0));

			assert(!SlotIsNull(arena, 5, i) && arena.TryUInt8Slot(5)[i] == (ln ? 0 : 1));
			assert(!SlotIsNull(arena, 0, i) && arena.TryUInt8Slot(0)[i] == (ln ? 1 : 0));
		}
	}

	/* CompiledSqlLikePattern & MatchSqlLikePattern edge cases (incl. fixed latent literal bug) */
	auto test_like = [](const char *s, const char *pat, bool ci, bool expected) {
		const uint32_t sl = static_cast<uint32_t>(std::strlen(s));
		const uint32_t pl = static_cast<uint32_t>(std::strlen(pat));
		assert(kernels::MatchSqlLikePattern(s, sl, pat, pl, ci) == expected);
		kernels::CompiledSqlLikePattern cp;
		cp.Init(pat, pl, ci);
		assert(cp.Match(s, sl) == expected);
	};
	test_like("abc_def_abc", "abc", false, false);
	test_like("abc", "abc", false, true);
	test_like("ab", "ab%ab", false, false);
	test_like("abab", "ab%ab", false, true);
	test_like("abXXab", "ab%ab", false, true);
	test_like("", "", false, true);
	test_like("", "%", false, true);
	test_like("a", "", false, false);
	test_like("a%b_c\\", "a\\%b\\_c\\\\", false, true);
	test_like("aXb_c\\", "a\\%b\\_c\\\\", false, false);
	test_like("a\xC3\xA9" "b", "a_b", false, true);       /* UTF-8 2-byte 'é' matched by single '_' */
	test_like("a\xE4\xB8\xAD" "b", "a_b", false, true);  /* UTF-8 3-byte '中' matched by single '_' */
	test_like("HelloWORLD", "hElLo%world", true, true);
	test_like("0123456789abcdefghij", "0%1%2%3%4%5%6%7%8%9%a%b%c%d%e%f%g%h%i%j", false, true);
	test_like("0123456789abcdefghix", "0%1%2%3%4%5%6%7%8%9%a%b%c%d%e%f%g%h%i%j", false, false);
}

void
TestPhase1ATypesConjunctionInt128AndSparse()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* T3: LogicalType::operator== ignores traits; Traits()/ExactEquals() expose/check them */
	{
		static_assert(sizeof(LogicalType) == 16);
		static_assert(std::is_trivially_copyable_v<LogicalType>);

		LogicalType a = LogicalType::Varchar();
		LogicalType b = a;
		b.collation_tag = 77;
		b.flags |= 0x40;
		b.capabilities = 0;

		assert(a == b);
		assert(!(a != b));
		assert(!a.ExactEquals(b));
		assert(b.ExactEquals(b));

		const TypeTraits ta = a.Traits();
		const TypeTraits tb = b.Traits();
		assert(ta.collation_tag != tb.collation_tag && tb.collation_tag == 77);
		assert(tb.flags == b.flags && tb.capabilities == 0);

		assert(LogicalType::Decimal(18, 2) != LogicalType::Decimal(18, 3));
		assert(LogicalType::Decimal(18, 2) != LogicalType::Decimal(19, 2));
		LogicalType fx1 = LogicalType::Varchar();
		fx1.id = LogicalTypeId::VARCHAR;
		fx1.fixed_byte_len = 8;
		LogicalType fx2 = fx1;
		fx2.fixed_byte_len = 16;
		assert(fx1 != fx2);
	}

	/* E2: ConjunctionKind enum replaces raw ints */
	{
		assert(std::strcmp(yaap::ConjunctionKindName(yaap::ConjunctionKind::AND), "and") == 0);
		assert(std::strcmp(yaap::ConjunctionKindName(yaap::ConjunctionKind::OR), "or") == 0);
		assert(std::strcmp(yaap::ConjunctionKindName(yaap::ConjunctionKind::NOT), "not") == 0);

		auto make_conj = [](yaap::ConjunctionKind kind, bool val) {
			auto conj = std::make_unique<yaap::BoundConjunctionExpression>(kind);
			auto c = std::make_unique<yaap::BoundConstantExpression>(
				val ? "t" : "f", false, LogicalType::Boolean());
			auto c_clone = c->Clone();
			assert(c_clone->Text() == c->Text() && c_clone->return_type == LogicalType::Boolean() &&
				   c_clone->Equals(*c));
			conj->children.push_back(std::move(c));
			return conj;
		};
		auto and_e = make_conj(yaap::ConjunctionKind::AND, true);
		auto or_e = make_conj(yaap::ConjunctionKind::OR, true);
		auto not_e = make_conj(yaap::ConjunctionKind::NOT, false);
		assert(and_e->conjunction_kind == yaap::ConjunctionKind::AND);
		assert(or_e->conjunction_kind == yaap::ConjunctionKind::OR);
		assert(not_e->conjunction_kind == yaap::ConjunctionKind::NOT);
		assert(and_e->conjunction_kind != or_e->conjunction_kind);
		assert(and_e->children.size() == 1 && or_e->children.size() == 1);
	}

	/* V5: First-class INT128 wide decimal buffers + arithmetic/cmp/cast/copy */
	{
		const uint16_t N = 4;
		TestEvalBatchArena arena;
		arena.phys_count = N;
		EvalBatch batch{N, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		const LogicalType dec2 = LogicalType::Decimal(38, 2);
		const LogicalType dec4 = LogicalType::Decimal(38, 4);

		NumericWideInt *a128 = arena.EnsureInt128Slot(0);
		NumericWideInt *b128 = arena.EnsureInt128Slot(1);
		EvalValidityMask *av = arena.EnsureValiditySlot(0);
		arena.EnsureValiditySlot(1);
		const int64_t big = std::numeric_limits<int64_t>::max() - 10;
		a128[0] = WideIntFromInt64(150); b128[0] = WideIntFromInt64(250);
		a128[1] = WideIntFromInt64(300); b128[1] = WideIntFromInt64(-50);
		a128[2] = WideIntFromInt64(big); b128[2] = WideIntFromInt64(big);
		a128[3] = WideIntFromInt64(999); b128[3] = WideIntFromInt64(1); av->set_null(3);

		ExprProgram prog;
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddDec, "add", {dec2, dec2}, dec2));
		const uint16_t f_neg = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kNegDec, "neg", {dec2}, dec2));
		const uint16_t f_gt = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpDec, "gt", {dec2, dec2}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::GT)));
		const uint16_t f_cast4 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastDecToDec, "cast_dec", {dec2}, dec4));
		const uint16_t f_sub = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kSubDec, "sub", {dec2, dec2}, dec2));

		StepOperand oa = MakeStepOperand(0, dec2);
		StepOperand ob = MakeStepOperand(1, dec2);
		StepOperand oadd = MakeStepOperand(2, dec2);
		StepOperand oneg = MakeStepOperand(3, dec2);
		StepOperand ogt = MakeStepOperand(4, LogicalType::Boolean());
		StepOperand ocast = MakeStepOperand(5, dec4);
		StepOperand ocopy = MakeStepOperand(6, dec2);
		StepOperand osub = MakeStepOperand(7, dec2);

		std::vector<StepOperand> add_args{oa, ob};
		std::vector<StepOperand> neg_args{oadd};
		std::vector<StepOperand> gt_args{oadd, oa};
		std::vector<StepOperand> cast_args{oadd};
		std::vector<StepOperand> copy_args{oadd};
		std::vector<StepOperand> sub_args{oadd, oa};

		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, oadd, 0, 0, 0}, &add_args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_neg, {}, 0, 0, oneg, 0, 0, 0}, &neg_args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_gt, {}, 0, 0, ogt, 0, 0, 0, KernelBindData::Cmp(CmpKind::GT)}, &gt_args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_cast4, {}, 0, 0, ocast, 0, 0, 0}, &cast_args);
		prog.AppendStep(SerializedExprStep{StepKind::COPY_SLOT, 0, 0, {}, 0, 0, ocopy, 0, 0, 0}, &copy_args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_sub, {}, 0, 0, osub, 0, 0, 0}, &sub_args);
		prog.exprs.push_back(BoundExprDesc{0, 6, 7, 2, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);

		const NumericWideInt expected2 = WideIntFromInt64(big) + WideIntFromInt64(big);
		const NumericWideInt *w2 = arena.TryInt128Slot(2);
		const NumericWideInt *w3 = arena.TryInt128Slot(3);
		const NumericWideInt *w5 = arena.TryInt128Slot(5);
		const NumericWideInt *w6 = arena.TryInt128Slot(6);
		const NumericWideInt *w7 = arena.TryInt128Slot(7);
		assert(w2 != nullptr && w3 != nullptr && w5 != nullptr && w6 != nullptr && w7 != nullptr);

		assert(!SlotIsNull(arena, 2, 0) && w2[0] == WideIntFromInt64(400));
		assert(!SlotIsNull(arena, 2, 1) && w2[1] == WideIntFromInt64(250));
		assert(!SlotIsNull(arena, 2, 2) && w2[2] == expected2);
		assert(SlotIsNull(arena, 2, 3));

		assert(!SlotIsNull(arena, 3, 2) && w3[2] == -expected2);
		assert(!SlotIsNull(arena, 4, 0) && arena.TryUInt8Slot(4)[0] == 1);
		assert(!SlotIsNull(arena, 4, 1) && arena.TryUInt8Slot(4)[1] == 0);
		assert(!SlotIsNull(arena, 4, 2) && arena.TryUInt8Slot(4)[2] == 1);
		assert(SlotIsNull(arena, 4, 3));
		assert(!SlotIsNull(arena, 5, 2) && w5[2] == expected2 * WideIntFromInt64(100));
		assert(!SlotIsNull(arena, 6, 2) && w6[2] == expected2);
		assert(!SlotIsNull(arena, 7, 0) && w7[0] == WideIntFromInt64(250));
		assert(!SlotIsNull(arena, 7, 2) && w7[2] == WideIntFromInt64(big));

		/* CastDecToInt using flat TryInt128Slot on selected non-overflow rows */
		uint16_t sel_fit[2] = {0, 1};
		EvalBatch fit_batch{N, true, sel_fit, 2, &arena};
		ExprProgram p_i64;
		const uint16_t f_d2i = p_i64.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastDecToInt, "cast_i64", {dec2}, LogicalType::Bigint()));
		StepOperand oi64 = MakeStepOperand(8, LogicalType::Bigint());
		std::vector<StepOperand> d2i_args{oadd};
		p_i64.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_d2i, {}, 0, 0, oi64, 0, 0, 0}, &d2i_args);
		p_i64.exprs.push_back(BoundExprDesc{0, 1, 8, 0, 0});
		p_i64.ResolveBindings();
		ExprExecutor::Execute(ctx, fit_batch, p_i64);
		assert(!SlotIsNull(arena, 8, 0) && arena.TryInt64Slot(8)[0] == 4);
		assert(!SlotIsNull(arena, 8, 1) && arena.TryInt64Slot(8)[1] == 3);
	}

	/* V3: 25% IsDenseForArithmetic threshold, branchless sparse, StringBytesCmp selection */
	{
		const uint16_t N = 8;
		TestEvalBatchArena arena;
		arena.phys_count = N;

		uint16_t sel2[2] = {1, 5}; /* 25% */
		uint16_t sel1[1] = {1};    /* 12.5% */
		uint16_t sel0[1] = {0};

		EvalCtx plain_ctx{};
		EvalBatch b0{N, true, sel0, 0, &arena};
		EvalBatch b1{N, true, sel1, 1, &arena};
		EvalBatch b2{N, true, sel2, 2, &arena};
		assert(!b0.IsDenseForArithmetic(plain_ctx));
		assert(!b1.IsDenseForArithmetic(plain_ctx));
		assert(b2.IsDenseForArithmetic(plain_ctx));

		uint16_t override_rows[1] = {1};
		EvalCtx ov_ctx{};
		ov_ctx.active_rows_override = override_rows;
		ov_ctx.active_count_override = 1;
		assert(!b2.IsDenseForArithmetic(ov_ctx));

		/* Sparse/dense BinaryExecuteViews (!kCanThrow f64 add + kCanThrow i32 div) and UnaryExecuteViews */
		double *da = arena.EnsureDoubleSlot(0);
		double *db = arena.EnsureDoubleSlot(1);
		arena.EnsureValiditySlot(0);
		EvalValidityMask *dbv = arena.EnsureValiditySlot(1);
		int32_t *ia = arena.EnsureInt32Slot(2);
		int32_t *ib = arena.EnsureInt32Slot(3);
		arena.EnsureValiditySlot(2);
		EvalValidityMask *ibv = arena.EnsureValiditySlot(3);
		for (uint16_t i = 0; i < N; ++i)
		{
			da[i] = 1.5; db[i] = 2.5;
			ia[i] = std::numeric_limits<int32_t>::min(); ib[i] = -1; /* would throw if executed on inactive row 0! */
		}
		da[1] = 10.0; db[1] = 3.0; da[5] = 20.0; dbv->set_null(5);
		ia[1] = 42; ib[1] = 7; ia[5] = 9; ibv->set_null(5);

		ExprProgram pv;
		const uint16_t f_addf = pv.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddF64, "add", {LogicalType::Double(), LogicalType::Double()}, LogicalType::Double()));
		const uint16_t f_divi = pv.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div", {LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer()));
		const uint16_t f_i2d = pv.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastIntToFloat, "i2d", {LogicalType::Integer()}, LogicalType::Double()));

		StepOperand oda = MakeStepOperand(0, LogicalType::Double());
		StepOperand odb = MakeStepOperand(1, LogicalType::Double());
		StepOperand oia = MakeStepOperand(2, LogicalType::Integer());
		StepOperand oib = MakeStepOperand(3, LogicalType::Integer());
		StepOperand odf = MakeStepOperand(4, LogicalType::Double());
		StepOperand odiv = MakeStepOperand(5, LogicalType::Integer());
		StepOperand oi2d = MakeStepOperand(6, LogicalType::Double());

		std::vector<StepOperand> df_args{oda, odb};
		std::vector<StepOperand> idiv_args{oia, oib};
		std::vector<StepOperand> i2d_args{odiv};
		pv.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_addf, {}, 0, 0, odf, 0, 0, 0}, &df_args);
		pv.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_divi, {}, 0, 0, odiv, 0, 0, 0}, &idiv_args);
		pv.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_i2d, {}, 0, 0, oi2d, 0, 0, 0}, &i2d_args);
		pv.exprs.push_back(BoundExprDesc{0, 3, 6, 0, 0});
		pv.ResolveBindings();

		/* 25% selection (dense arithmetic fast path) */
		ExprExecutor::Execute(plain_ctx, b2, pv);
		assert(!SlotIsNull(arena, 4, 1) && arena.TryDoubleSlot(4)[1] == 13.0);
		assert(SlotIsNull(arena, 4, 5));
		assert(!SlotIsNull(arena, 5, 1) && arena.TryInt32Slot(5)[1] == 6);
		assert(SlotIsNull(arena, 5, 5));
		assert(!SlotIsNull(arena, 6, 1) && arena.TryDoubleSlot(6)[1] == 6.0);
		assert(SlotIsNull(arena, 6, 5));

		/* 12.5% selection (branchless sparse path) */
		da[1] = 7.0; db[1] = 4.0; ia[1] = -84; ib[1] = 7;
		ExprExecutor::Execute(plain_ctx, b1, pv);
		assert(!SlotIsNull(arena, 4, 1) && arena.TryDoubleSlot(4)[1] == 11.0);
		assert(!SlotIsNull(arena, 5, 1) && arena.TryInt32Slot(5)[1] == -12);
		assert(!SlotIsNull(arena, 6, 1) && arena.TryDoubleSlot(6)[1] == -12.0);

		/* StringBytesCmpKernelFn with selection and poisoned inactive string slots */
		EvalStringRef *sa = arena.EnsureStringSlot(7);
		EvalValidityMask *sav = arena.EnsureValiditySlot(7);
		const char *long_s = "alpha_long_string_match";
		const EvalStringRef valid_ref = arena.StoreColumnStringBytes(7, long_s, static_cast<uint32_t>(std::strlen(long_s)));
		EvalStringRef poisoned_ref{};
		poisoned_ref.len = 9999;
		poisoned_ref.set_external_ptr(nullptr);
		for (uint16_t i = 0; i < N; ++i)
			sa[i] = poisoned_ref; /* invalid ptr/len on inactive rows */
		sa[1] = valid_ref; sav->set_valid(1);
		sa[5] = valid_ref; sav->set_null(5); /* NULL active row */

		ExprProgram ps;
		const uint16_t f_streq = ps.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpStrEqNe, "eq", {LogicalType::Varchar(), LogicalType::Varchar()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::EQ)));
		StepOperand osa = MakeStepOperand(7, LogicalType::Varchar());
		StepOperand oconst = MakeStepOperand(8, LogicalType::Varchar());
		StepOperand osout = MakeStepOperand(9, LogicalType::Boolean());
		SerializedExprStep s_const{};
		s_const.kind = StepKind::CONST_BYTES;
		s_const.out = oconst;
		s_const.const_len = static_cast<uint32_t>(std::strlen(long_s));
		s_const.const_offset = ps.AppendConstBytes(long_s, s_const.const_len);
		ps.AppendStep(s_const);
		std::vector<StepOperand> eq_args{osa, oconst};
		ps.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_streq, {}, 0, 0, osout, 0, 0, 0, KernelBindData::Cmp(CmpKind::EQ)}, &eq_args);
		ps.exprs.push_back(BoundExprDesc{0, 2, 9, 0, 0});
		ps.ResolveBindings();

		ExprExecutor::Execute(plain_ctx, b2, ps);
		assert(!SlotIsNull(arena, 9, 1) && arena.TryUInt8Slot(9)[1] == 1);
		assert(SlotIsNull(arena, 9, 5));

		ExprExecutor::Execute(plain_ctx, b1, ps);
		assert(!SlotIsNull(arena, 9, 1) && arena.TryUInt8Slot(9)[1] == 1);
	}
}

void
TestPhase1BFlatStringWriterAndRealOverflow()
{
	/* 1. Direct FlatStringWriter unit verification (empty, <=12 inline, >12 slab growth, self-aliasing, exact commit). */
	{
		TestEvalBatchArena arena;
		arena.EnsureStringSlot(0);
		EvalStringRef seed_ref = arena.StoreColumnStringBytes(0, "0123456789_self_alias_payload_xx", 32);
		const size_t initial_size = arena.Col(0).string_bytes();
		assert(initial_size == 32);

		std::vector<EvalStringRef> refs;
		std::vector<std::string> expected;
		{
			kernels::FlatStringWriter writer(arena, 0);

			const EvalStringRef empty_ref = writer.Store("", 0);
			assert(empty_ref.len == 0 && empty_ref.word0() == 0 && empty_ref.word1() == 0);

			const EvalStringRef inl3 = writer.Store("abc", 3);
			assert(EvalStringIsInline(inl3) && inl3.len == 3);
			assert(std::memcmp(inl3.data(), "abc", 3) == 0);

			const EvalStringRef inl12 = writer.Store("123456789012", 12);
			assert(EvalStringIsInline(inl12) && inl12.len == 12);
			assert(std::memcmp(inl12.data(), "123456789012", 12) == 0);
			/* Empty & <=12 inline writes must never trigger string heap reservation. */
			assert(arena.Col(0).string_bytes() == initial_size);

			/* Force multiple non-relocating slab allocations past 4096 bytes while slicing an existing slab string. */
			for (int i = 0; i < 300; ++i)
			{
				const char *self_ptr = EvalStringDataPtr(seed_ref, writer.ArenaBase()) + 2;
				const EvalStringRef r = writer.Store(self_ptr, 24);
				assert(!EvalStringIsInline(r) && r.len == 24);
				uint32_t expected_prefix = 0;
				std::memcpy(&expected_prefix, "2345", 4);
				assert(r.prefix_u32_le() == expected_prefix);
				refs.push_back(r);
				expected.emplace_back("23456789_self_alias_payl");
			}
		}
		/* Scope exit (~FlatStringWriter) must commit the exact written byte count. */
		assert(arena.Col(0).string_bytes() == initial_size + 300u * 24u);
		const char *base = arena.StringArenaData();
		for (size_t i = 0; i < refs.size(); ++i)
		{
			const char *p = EvalStringDataPtr(refs[i], base);
			assert(p != nullptr);
			assert(std::memcmp(p, expected[i].data(), refs[i].len) == 0);
		}
	}

	/* 2. End-to-end substr, left (kStrPrefixSlice), and trim across chunks forcing arena growth. */
	{
		TestEvalBatchArena arena;
		constexpr uint16_t kRows = 512;
		EvalStringRef *in_col = arena.EnsureStringSlot(0);
		EvalValidityMask *in_v = arena.EnsureValiditySlot(0);
		std::vector<std::string> inputs(kRows);
		for (uint16_t r = 0; r < kRows; ++r)
		{
			inputs[r] = "xxx_payload_chunk_row_" + std::to_string(1000 + r) + "_tail_xxx";
			in_col[r] = arena.StoreStringBytes(inputs[r].data(), static_cast<uint32_t>(inputs[r].size()));
			if (r % 29 == 0) in_v->set_null(r);
		}

		EvalBatch batch{};
		batch.arena = &arena;
		batch.physical_count = kRows;
		EvalCtx ctx{};
		auto &freg = FunctionRegistry::Instance();

		ExprProgram prog;
		const uint16_t f_sub = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrSubstring, "substr",
			{LogicalType::Varchar(), LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Varchar()));
		const uint16_t f_left = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrPrefixSlice, "left",
			{LogicalType::Varchar(), LogicalType::Integer()},
			LogicalType::Varchar()));
		const uint16_t f_trim = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrBtrim, "btrim",
			{LogicalType::Varchar(), LogicalType::Varchar()},
			LogicalType::Varchar()));

		StepOperand oin = MakeStepOperand(0, LogicalType::Varchar());
		StepOperand oc_start = MakeStepOperand(1, LogicalType::Integer());
		StepOperand oc_sublen = MakeStepOperand(2, LogicalType::Integer());
		StepOperand oc_leftlen = MakeStepOperand(3, LogicalType::Integer());
		StepOperand oc_trimch = MakeStepOperand(4, LogicalType::Varchar());
		StepOperand osub = MakeStepOperand(5, LogicalType::Varchar());
		StepOperand oleft = MakeStepOperand(6, LogicalType::Varchar());
		StepOperand otrim = MakeStepOperand(7, LogicalType::Varchar());

		auto append_i32_const = [&](const StepOperand &dst, int32_t v) {
			SerializedExprStep s{};
			s.kind = StepKind::CONST_INT32;
			s.out = dst;
			s.imm_u64 = static_cast<uint64_t>(static_cast<int64_t>(v));
			prog.AppendStep(s);
		};
		append_i32_const(oc_start, 5);
		append_i32_const(oc_sublen, 18);
		append_i32_const(oc_leftlen, 16);
		SerializedExprStep s_trimch{};
		s_trimch.kind = StepKind::CONST_BYTES;
		s_trimch.out = oc_trimch;
		s_trimch.const_len = 1;
		s_trimch.const_offset = prog.AppendConstBytes("x", 1);
		prog.AppendStep(s_trimch);

		std::vector<StepOperand> sub_args{oin, oc_start, oc_sublen};
		std::vector<StepOperand> left_args{oin, oc_leftlen};
		std::vector<StepOperand> trim_args{oin, oc_trimch};
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_sub, {}, 0, 0, osub, 0, 0, 0}, &sub_args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_left, {}, 0, 0, oleft, 0, 0, 0}, &left_args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_trim, {}, 0, 0, otrim, 0, 0, 0}, &trim_args);
		prog.exprs.push_back(BoundExprDesc{0, 5, 5, 0, 0});
		prog.exprs.push_back(BoundExprDesc{5, 1, 6, 0, 0});
		prog.exprs.push_back(BoundExprDesc{6, 1, 7, 0, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);
		const char *base = arena.StringArenaData();
		const EvalStringRef *r_sub = arena.TryStringSlot(5);
		const EvalStringRef *r_left = arena.TryStringSlot(6);
		const EvalStringRef *r_trim = arena.TryStringSlot(7);
		for (uint16_t r = 0; r < kRows; ++r)
		{
			if (r % 29 == 0)
			{
				assert(SlotIsNull(arena, 5, r));
				assert(SlotIsNull(arena, 6, r));
				assert(SlotIsNull(arena, 7, r));
				continue;
			}
			assert(!SlotIsNull(arena, 5, r));
			assert(!SlotIsNull(arena, 6, r));
			assert(!SlotIsNull(arena, 7, r));
			const std::string exp_sub = inputs[r].substr(4, 18);
			const std::string exp_left = inputs[r].substr(0, 16);
			const std::string exp_trim = inputs[r].substr(3, inputs[r].size() - 6);
			assert(r_sub[r].len == exp_sub.size());
			assert(std::memcmp(EvalStringDataPtr(r_sub[r], base), exp_sub.data(), exp_sub.size()) == 0);
			assert(r_left[r].len == exp_left.size());
			assert(std::memcmp(EvalStringDataPtr(r_left[r], base), exp_left.data(), exp_left.size()) == 0);
			assert(r_trim[r].len == exp_trim.size());
			assert(std::memcmp(EvalStringDataPtr(r_trim[r], base), exp_trim.data(), exp_trim.size()) == 0);
		}
	}

	/* 2b. Multibyte UTF-8 prefix_slice (kStrPrefixSlice) counts codepoints, not bytes,
	 * and invalid UTF-8 sequences in length/prefix_slice/substring raise INVALID_TEXT_REPRESENTATION. */
	{
		TestEvalBatchArena arena;
		EvalStringRef *in_col = arena.EnsureStringSlot(0);
		arena.EnsureValiditySlot(0);
		const std::string utf8_src = "\xe2\x80\xa6" "\xf0\x9f\x9a\x80" "x"; /* 3-byte ellipsis + 4-byte rocket + ASCII */
		in_col[0] = arena.StoreStringBytes(utf8_src.data(), static_cast<uint32_t>(utf8_src.size()));
		const std::string mixed = "caf\xc3\xa9"; /* 4 codepoints, 5 bytes */
		in_col[1] = arena.StoreStringBytes(mixed.data(), static_cast<uint32_t>(mixed.size()));

		EvalBatch batch{};
		batch.arena = &arena;
		batch.physical_count = 2;
		EvalCtx ctx{};
		auto &freg = FunctionRegistry::Instance();

		ExprProgram prog;
		const uint16_t f_left = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrPrefixSlice, "left",
			{LogicalType::Varchar(), LogicalType::Integer()},
			LogicalType::Varchar()));
		const uint16_t f_len = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrLength, "length",
			{LogicalType::Varchar()},
			LogicalType::Integer()));
		StepOperand oin = MakeStepOperand(0, LogicalType::Varchar());
		StepOperand olen1 = MakeStepOperand(1, LogicalType::Integer());
		StepOperand oleft = MakeStepOperand(2, LogicalType::Varchar());
		StepOperand olen = MakeStepOperand(3, LogicalType::Integer());
		SerializedExprStep s_c{};
		s_c.kind = StepKind::CONST_INT32;
		s_c.out = olen1;
		s_c.imm_u64 = 1;
		prog.AppendStep(s_c);
		std::vector<StepOperand> left_args{oin, olen1};
		std::vector<StepOperand> len_args{oin};
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_left, {}, 0, 0, oleft, 0, 0, 0}, &left_args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_len, {}, 0, 0, olen, 0, 0, 0}, &len_args);
		prog.exprs.push_back(BoundExprDesc{0, 2, 2, 0, 0});
		prog.exprs.push_back(BoundExprDesc{2, 1, 3, 0, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);
		const char *base = arena.StringArenaData();
		const EvalStringRef *r_left = arena.TryStringSlot(2);
		const int32_t *r_len = arena.TryInt32Slot(3);
		assert(r_left != nullptr);
		assert(r_len != nullptr);
		assert(r_left[0].len == 3);
		assert(std::memcmp(EvalStringDataPtr(r_left[0], base), "\xe2\x80\xa6", 3) == 0);
		assert(r_left[1].len == 1);
		assert(std::memcmp(EvalStringDataPtr(r_left[1], base), "c", 1) == 0);
		assert(r_len[0] == 3);
		assert(r_len[1] == 4);

		/* Invalid UTF-8 trailing sequence triggers INVALID_TEXT_REPRESENTATION. */
		TestEvalBatchArena bad_arena;
		EvalStringRef *bad_in = bad_arena.EnsureStringSlot(0);
		bad_arena.EnsureValiditySlot(0);
		const std::string trunc = "caf\xc3";
		bad_in[0] = bad_arena.StoreStringBytes(trunc.data(), static_cast<uint32_t>(trunc.size()));
		EvalBatch bad_batch{};
		bad_batch.arena = &bad_arena;
		bad_batch.physical_count = 1;
		bool threw_invalid_utf8 = false;
		try
		{
			ExprExecutor::Execute(ctx, bad_batch, prog);
		}
		catch (const CoreEvalError &e)
		{
			threw_invalid_utf8 = (e.code() == CoreErrorCode::INVALID_TEXT_REPRESENTATION);
		}
		assert(threw_invalid_utf8);
	}

	/* 3. REAL overflow via kCastFloatToFloat throws CoreErrorCode::NUMERIC_OUT_OF_RANGE. */
	{
		TestEvalBatchArena arena;
		double *da = arena.EnsureDoubleSlot(0);
		double *db = arena.EnsureDoubleSlot(1);
		arena.EnsureValiditySlot(0);
		arena.EnsureValiditySlot(1);
		da[0] = 3.0e38; db[0] = 3.0e38;

		EvalBatch batch{};
		batch.arena = &arena;
		batch.physical_count = 1;
		EvalCtx ctx{};
		auto &freg = FunctionRegistry::Instance();

		ExprProgram prog;
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddF64, "+", {LogicalType::Double(), LogicalType::Double()}, LogicalType::Double()));
		const uint16_t f_cast = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastFloatToFloat, "cast", {LogicalType::Double()}, LogicalType::Real()));
		StepOperand oa = MakeStepOperand(0, LogicalType::Double());
		StepOperand ob = MakeStepOperand(1, LogicalType::Double());
		StepOperand oadd = MakeStepOperand(2, LogicalType::Double());
		StepOperand oreal = MakeStepOperand(3, LogicalType::Real());
		std::vector<StepOperand> add_args{oa, ob};
		std::vector<StepOperand> cast_args{oadd};
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, oadd, 0, 0, 0}, &add_args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_cast, {}, 0, 0, oreal, 0, 0, 0}, &cast_args);
		prog.exprs.push_back(BoundExprDesc{0, 2, 3, 0, 0});
		prog.ResolveBindings();

		bool threw_overflow = false;
		try
		{
			ExprExecutor::Execute(ctx, batch, prog);
		}
		catch (const CoreEvalError &e)
		{
			threw_overflow = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE);
		}
		assert(threw_overflow);

		/* Non-overflow finite float4 addition must succeed cleanly. */
		da[0] = 1.5; db[0] = 2.25;
		ExprExecutor::Execute(ctx, batch, prog);
		assert(!SlotIsNull(arena, 3, 0) && arena.TryFloat32Slot(3)[0] == 3.75f);

		/* float8 -> real underflow throws NUMERIC_OUT_OF_RANGE, while 0.0 and -0.0 succeed. */
		arena.SetDoubleConstant(4, 1e-50, false);
		ExprProgram uflow_prog;
		const uint16_t f_d2f = uflow_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastFloatToFloat, "cast", {LogicalType::Double()}, LogicalType::Real()));
		std::vector<StepOperand> d2f_args{MakeStepOperand(4, LogicalType::Double())};
		uflow_prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_d2f, {}, 0, 0, MakeStepOperand(5, LogicalType::Real()), 0, 0, 0}, &d2f_args);
		uflow_prog.exprs.push_back(BoundExprDesc{0, 1, 5, 0, 0});
		uflow_prog.ResolveBindings();
		bool threw_underflow = false;
		try { ExprExecutor::Execute(ctx, batch, uflow_prog); }
		catch (const CoreEvalError &e) { threw_underflow = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE); }
		assert(threw_underflow);

		arena.SetDoubleConstant(4, -0.0, false);
		ExprExecutor::Execute(ctx, batch, uflow_prog);
		assert(!arena.ConstantIsNull(5) && arena.ConstantFloat32(5) == 0.0f);

		/* String -> float8 and String -> real underflow, overflow, subnormals, NaN/Inf. */
		TestEvalBatchArena sarena;
		sarena.phys_count = 1;
		EvalBatch sbatch{1, false, nullptr, 0, &sarena};
		ExprProgram sp8, sp4;
		const uint16_t f_s2d = sp8.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastStrToFloat, "float8", {LogicalType::Varchar()}, LogicalType::Double()));
		const uint16_t f_s2r = sp4.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastStrToFloat, "float4", {LogicalType::Varchar()}, LogicalType::Real()));
		std::vector<StepOperand> sargs{MakeStepOperand(0, LogicalType::Varchar())};
		sp8.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_s2d, {}, 0, 0, MakeStepOperand(1, LogicalType::Double()), 0, 0, 0}, &sargs);
		sp8.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		sp8.ResolveBindings();
		sp4.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_s2r, {}, 0, 0, MakeStepOperand(2, LogicalType::Real()), 0, 0, 0}, &sargs);
		sp4.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		sp4.ResolveBindings();

		auto expect_s2f_err = [&](ExprProgram &ep, const char *s, CoreErrorCode code) {
			sarena.SetStringConstant(0, s, static_cast<uint32_t>(std::strlen(s)), false);
			bool caught = false;
			try { ExprExecutor::Execute(ctx, sbatch, ep); }
			catch (const CoreEvalError &e) { caught = (e.code() == code); }
			assert(caught);
		};
		expect_s2f_err(sp8, "1e-400", CoreErrorCode::NUMERIC_OUT_OF_RANGE);
		expect_s2f_err(sp8, "1e400", CoreErrorCode::NUMERIC_OUT_OF_RANGE);
		expect_s2f_err(sp4, "1e-46", CoreErrorCode::NUMERIC_OUT_OF_RANGE);
		expect_s2f_err(sp4, "1e40", CoreErrorCode::NUMERIC_OUT_OF_RANGE);

		sarena.SetStringConstant(0, "1e-320", 6, false);
		ExprExecutor::Execute(ctx, sbatch, sp8);
		assert(sarena.ConstantDouble(1) > 0.0 && sarena.ConstantDouble(1) < 1e-319);

		sarena.SetStringConstant(0, "1e-45", 5, false);
		ExprExecutor::Execute(ctx, sbatch, sp4);
		assert(sarena.ConstantFloat32(2) > 0.0f && sarena.ConstantFloat32(2) < 1e-44f);

		sarena.SetStringConstant(0, "+nan", 4, false);
		ExprExecutor::Execute(ctx, sbatch, sp8);
		assert(std::isnan(sarena.ConstantDouble(1)));

		sarena.SetStringConstant(0, "-NaN", 4, false);
		ExprExecutor::Execute(ctx, sbatch, sp4);
		assert(std::isnan(sarena.ConstantFloat32(2)));

		sarena.SetStringConstant(0, "inf", 3, false);
		ExprExecutor::Execute(ctx, sbatch, sp8);
		assert(std::isinf(sarena.ConstantDouble(1)) && sarena.ConstantDouble(1) > 0.0);

		/* String -> integer (PG underscore separators) & String -> boolean (PG prefixes) */
		ExprProgram sp_i4, sp_i8, sp_u32, sp_b;
		const uint16_t f_s2i4 = sp_i4.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastStrToInt, "int4", {LogicalType::Varchar()}, LogicalType::Integer()));
		const uint16_t f_s2i8 = sp_i8.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastStrToInt, "int8", {LogicalType::Varchar()}, LogicalType::Bigint()));
		const uint16_t f_s2u32 = sp_u32.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastStrToInt, "oid", {LogicalType::Varchar()}, LogicalType::UInteger()));
		const uint16_t f_s2b = sp_b.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastStrToInt, "bool", {LogicalType::Varchar()}, LogicalType::Boolean()));
		sp_i4.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_s2i4, {}, 0, 0, MakeStepOperand(3, LogicalType::Integer()), 0, 0, 0}, &sargs);
		sp_i4.exprs.push_back(BoundExprDesc{0, 1, 3, 0, 0});
		sp_i4.ResolveBindings();
		sp_i8.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_s2i8, {}, 0, 0, MakeStepOperand(4, LogicalType::Bigint()), 0, 0, 0}, &sargs);
		sp_i8.exprs.push_back(BoundExprDesc{0, 1, 4, 0, 0});
		sp_i8.ResolveBindings();
		sp_u32.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_s2u32, {}, 0, 0, MakeStepOperand(5, LogicalType::UInteger()), 0, 0, 0}, &sargs);
		sp_u32.exprs.push_back(BoundExprDesc{0, 1, 5, 0, 0});
		sp_u32.ResolveBindings();
		sp_b.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_s2b, {}, 0, 0, MakeStepOperand(6, LogicalType::Boolean()), 0, 0, 0}, &sargs);
		sp_b.exprs.push_back(BoundExprDesc{0, 1, 6, 0, 0});
		sp_b.ResolveBindings();

		sarena.SetStringConstant(0, "1_000", 5, false);
		ExprExecutor::Execute(ctx, sbatch, sp_i4);
		assert(sarena.ConstantInt32(3) == 1000);

		sarena.SetStringConstant(0, " -1_000_000 ", 12, false);
		ExprExecutor::Execute(ctx, sbatch, sp_i8);
		assert(sarena.ConstantInt64(4) == -1000000LL);

		for (const char *bad_int : {"_1", "1_", "1__0", "+_1", "-_1"})
			expect_s2f_err(sp_i4, bad_int, CoreErrorCode::INVALID_TEXT_REPRESENTATION);
		expect_s2f_err(sp_u32, "1_0", CoreErrorCode::INVALID_TEXT_REPRESENTATION);

		for (const char *tb : {"t", "tr", "tru", "true", " tR ", "y", "yE", "yes", "on", "1"})
		{
			sarena.SetStringConstant(0, tb, static_cast<uint32_t>(std::strlen(tb)), false);
			ExprExecutor::Execute(ctx, sbatch, sp_b);
			assert(sarena.ConstantUInt8(6) == 1);
		}
		for (const char *fb : {"f", "fa", "fal", "fals", "false", "fAl", "n", "no", "oF", "off", "0"})
		{
			sarena.SetStringConstant(0, fb, static_cast<uint32_t>(std::strlen(fb)), false);
			ExprExecutor::Execute(ctx, sbatch, sp_b);
			assert(sarena.ConstantUInt8(6) == 0);
		}
		for (const char *bad_b : {"o", "truee", "offf", "yesno"})
			expect_s2f_err(sp_b, bad_b, CoreErrorCode::INVALID_TEXT_REPRESENTATION);
	}
}

