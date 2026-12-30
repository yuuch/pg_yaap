#include "eval/eval_batch.hpp"
#include "expression/expression.hpp"
#include "expression/expr_compiler.hpp"
#include "expression/expr_executor.hpp"
#include "optimizer/analysis/expression_identity.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/constant_null_folding.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/rules/aggregation/scalar_aggregate_fusion.hpp"
#include "optimizer/rules/common_subplan/common_subplan_elimination.hpp"
#include "optimizer/rules/logical_optimizer.hpp"
#include "optimizer/rules/predicate/predicate_propagation.hpp"
#include "optimizer/rules/predicate/scan_filter_folding.hpp"
#include "optimizer/statistics/relation_statistics.hpp"
#include "functions/host_runtime_bridge.hpp"
#include "functions/function_registry.hpp"
#include "functions/kernels/agg_state_kernels.hpp"
#include "functions/kernels/in_const_set.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "functions/kernels/like_match.hpp"
#include "types/decimal.hpp"
#include "types/external_type.hpp"
#include "types/logical_type.hpp"
#include "util/bitmask_util.hpp"
#include "util/simd_dispatch.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace yaap::core;

namespace {

static constexpr uint16_t kTestChunkCap = kDefaultChunkCapacity;

struct TestEvalBatchArenaStorage {
	DataChunk<kDefaultChunkCapacity> chunk;
	ExprScratchBank scratch;

	TestEvalBatchArenaStorage()
	{
		chunk.count = kTestChunkCap;
	}
};

class TestEvalBatchArena final : private TestEvalBatchArenaStorage, public EvalBatchArena {
public:
	uint16_t &phys_count;

	TestEvalBatchArena()
		: TestEvalBatchArenaStorage(),
		  EvalBatchArena(chunk, &scratch),
		  phys_count(chunk.count)
	{
	}
};

std::string
ReadStr(const TestEvalBatchArena &arena, const EvalBatch &batch, uint8_t slot, uint16_t row)
{
	if (arena.IsConstant(slot))
	{
		const EvalStringRef r = arena.ConstantString(slot);
		return std::string(batch.GetStringPtr(r), r.len);
	}
	const EvalStringRef r = arena.TryStringSlot(slot)[row];
	return std::string(batch.GetStringPtr(r), r.len);
}

inline bool
SlotIsNull(const TestEvalBatchArena &arena, uint8_t slot, uint16_t row) noexcept
{
	const EvalValidityMask *v = arena.TryValiditySlot(slot);
	return v != nullptr && v->row_is_null(row);
}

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

void
TestPhase1B2ValidityMaskKernels()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* 1. In-place IS_NULL and IS_NOT_NULL (out.slot == in.slot) across word boundaries in 2048-row batch. */
	const uint16_t boundaries[] = {0, 1, 63, 64, 65, 127, 128, 2047};
	auto is_boundary = [&](uint16_t r) {
		for (uint16_t b : boundaries)
			if (r == b) return true;
		return false;
	};
	for (bool check_is_null : {true, false})
	{
		TestEvalBatchArena arena;
		arena.phys_count = kTestChunkCap;
		EvalBatch batch{};
		batch.physical_count = kTestChunkCap;
		batch.arena = &arena;
		EvalCtx ctx{};

		int32_t *col = arena.EnsureInt32Slot(0);
		EvalValidityMask *vm = arena.EnsureValiditySlot(0);
		for (uint16_t r = 0; r < kTestChunkCap; ++r)
			col[r] = static_cast<int32_t>(r * 7);
		for (uint16_t b : boundaries)
			vm->set_null(b);

		ExprProgram prog;
		const NativeKernelId kid = check_is_null ? NativeKernelId::kIsNull : NativeKernelId::kIsNotNull;
		const char *kname = check_is_null ? "isnull" : "isnotnull";
		const uint16_t fn = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			kid, kname, {LogicalType::Integer()}, LogicalType::Boolean()));
		StepOperand op_in_out = MakeStepOperand(0, LogicalType::Integer());
		StepOperand op_out_bool = MakeStepOperand(0, LogicalType::Boolean());
		std::vector<StepOperand> args{op_in_out};
		SerializedExprStep step{};
		step.kind = StepKind::CALL_SCALAR;
		step.func_binding_idx = fn;
		step.out = op_out_bool;
		prog.AppendStep(step, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 0, 0, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);

		const uint8_t *out_vals = arena.TryUInt8Slot(0);
		const EvalValidityMask *out_vm = arena.TryValiditySlot(0);
		assert(out_vm == nullptr || out_vm->all_valid);
		for (uint16_t r = 0; r < kTestChunkCap; ++r)
		{
			assert(!SlotIsNull(arena, 0, r));
			const uint8_t expected = check_is_null
				? (is_boundary(r) ? 1 : 0)
				: (is_boundary(r) ? 0 : 1);
			assert(out_vals[r] == expected);
		}
	}

	/* 2. Dense and sparse 3-valued SQL BOOL_AND and BOOL_OR (all 9 combinations across word boundaries). */
	{
		TestEvalBatchArena arena;
		arena.phys_count = kTestChunkCap;
		EvalCtx ctx{};
		uint8_t *a = arena.EnsureUInt8Slot(0);
		uint8_t *b = arena.EnsureUInt8Slot(1);
		EvalValidityMask *av = arena.EnsureValiditySlot(0);
		EvalValidityMask *bv = arena.EnsureValiditySlot(1);
		for (uint16_t i = 0; i < kTestChunkCap; ++i)
		{
			const uint16_t la = static_cast<uint16_t>(i % 3);
			const uint16_t lb = static_cast<uint16_t>((i / 3) % 3);
			if (la == 2) av->set_null(i);
			else a[i] = (la == 1) ? 1 : 0;
			if (lb == 2) bv->set_null(i);
			else b[i] = (lb == 1) ? 1 : 0;
		}

		ExprProgram prog;
		const uint16_t f_and = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolAnd, "and", {LogicalType::Boolean(), LogicalType::Boolean()}, LogicalType::Boolean()));
		const uint16_t f_or = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolOr, "or", {LogicalType::Boolean(), LogicalType::Boolean()}, LogicalType::Boolean()));
		StepOperand oa = MakeStepOperand(0, LogicalType::Boolean());
		StepOperand ob = MakeStepOperand(1, LogicalType::Boolean());
		StepOperand oand = MakeStepOperand(2, LogicalType::Boolean());
		StepOperand oor = MakeStepOperand(3, LogicalType::Boolean());
		std::vector<StepOperand> args{oa, ob};
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_and, {}, 0, 0, oand, 0, 0, 0}, &args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_or, {}, 0, 0, oor, 0, 0, 0}, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		prog.exprs.push_back(BoundExprDesc{1, 1, 3, 0, 0});
		prog.ResolveBindings();

		auto verify_row = [&](uint16_t i, uint8_t and_slot, uint8_t or_slot) {
			const bool ln = av->row_is_null(i), rn = bv->row_is_null(i);
			const bool lv = a[i] != 0, rv = b[i] != 0;
			if ((!ln && !lv) || (!rn && !rv))
				assert(!SlotIsNull(arena, and_slot, i) && arena.TryUInt8Slot(and_slot)[i] == 0);
			else if (ln || rn)
				assert(SlotIsNull(arena, and_slot, i));
			else
				assert(!SlotIsNull(arena, and_slot, i) && arena.TryUInt8Slot(and_slot)[i] == 1);

			if ((!ln && lv) || (!rn && rv))
				assert(!SlotIsNull(arena, or_slot, i) && arena.TryUInt8Slot(or_slot)[i] == 1);
			else if (ln || rn)
				assert(SlotIsNull(arena, or_slot, i));
			else
				assert(!SlotIsNull(arena, or_slot, i) && arena.TryUInt8Slot(or_slot)[i] == 0);
		};

		/* Dense 2048 rows */
		EvalBatch dense_batch{kTestChunkCap, false, nullptr, 0, &arena};
		ExprExecutor::Execute(ctx, dense_batch, prog);
		for (uint16_t i = 0; i < kTestChunkCap; ++i)
			verify_row(i, 2, 3);

		/* Sparse selection (< 25%) hitting all 9 combinations across word boundaries */
		uint16_t sel[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 63, 64, 65, 66, 127, 128, 2045, 2046, 2047};
		const uint16_t sel_n = static_cast<uint16_t>(sizeof(sel) / sizeof(sel[0]));
		EvalBatch sparse_batch{kTestChunkCap, true, sel, sel_n, &arena};
		ExprExecutor::Execute(ctx, sparse_batch, prog);
		for (uint16_t k = 0; k < sel_n; ++k)
			verify_row(sel[k], 2, 3);
	}

	/* 3. CASE WHEN multi-branch preserving validity across distinct active-row subsets and word boundaries. */
	{
		constexpr uint16_t N = 135; /* spans words 0, 1, 2 */
		TestEvalBatchArena arena;
		arena.phys_count = N;
		EvalBatch batch{N, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		int32_t *c = arena.EnsureInt32Slot(0);
		int32_t *a = arena.EnsureInt32Slot(1);
		EvalValidityMask *av = arena.EnsureValiditySlot(1);
		int32_t *b = arena.EnsureInt32Slot(2); /* slot 2 has NO validity slot allocated (always valid) */
		for (uint16_t i = 0; i < N; ++i)
		{
			c[i] = static_cast<int32_t>(i % 4);
			a[i] = static_cast<int32_t>(i * 100);
			if (i % 8 == 0) av->set_null(i);
			b[i] = static_cast<int32_t>(i + 50);
		}
		c[127] = 2; /* ensure boundary 127 tests CONST_NULL branch */

		ExprProgram prog;
		const uint16_t f_eq = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "eq", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "add", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Integer()));

		StepOperand op_c = MakeStepOperand(0, LogicalType::Integer());
		StepOperand op_a = MakeStepOperand(1, LogicalType::Integer());
		StepOperand op_b = MakeStepOperand(2, LogicalType::Integer());
		StepOperand op_k0 = MakeStepOperand(3, LogicalType::Integer());
		StepOperand op_cond0 = MakeStepOperand(4, LogicalType::Boolean());
		StepOperand op_k1 = MakeStepOperand(5, LogicalType::Integer());
		StepOperand op_cond1 = MakeStepOperand(6, LogicalType::Boolean());
		StepOperand op_k10 = MakeStepOperand(7, LogicalType::Integer());
		StepOperand op_b10 = MakeStepOperand(8, LogicalType::Integer());
		StepOperand op_k2 = MakeStepOperand(9, LogicalType::Integer());
		StepOperand op_cond2 = MakeStepOperand(10, LogicalType::Boolean());
		StepOperand op_nullv = MakeStepOperand(11, LogicalType::Integer());
		StepOperand op_k1000 = MakeStepOperand(12, LogicalType::Integer());
		StepOperand op_b1000 = MakeStepOperand(13, LogicalType::Integer());
		StepOperand op_out = MakeStepOperand(14, LogicalType::Integer());

		auto add_const_i32 = [&](const StepOperand &dst, int32_t v) {
			SerializedExprStep s{};
			s.kind = StepKind::CONST_INT32;
			s.imm_u64 = static_cast<uint64_t>(static_cast<int64_t>(v));
			s.out = dst;
			prog.AppendStep(s);
		};
		auto add_eq = [&](const StepOperand &rhs, const StepOperand &dst) {
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = f_eq;
			s.bind_data = KernelBindData::Cmp(CmpKind::EQ);
			s.out = dst;
			std::vector<StepOperand> args{op_c, rhs};
			prog.AppendStep(s, &args);
		};

		/* Step 0 */
		prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_BEGIN, 0, 0, {}, 0, 0, op_out, 0, 0, 0});
		/* Step 1-4: WHEN c = 0 THEN a (mixed NULLs) */
		add_const_i32(op_k0, 0);
		add_eq(op_k0, op_cond0);
		{
			std::vector<StepOperand> ta{op_cond0};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_THEN, 0, 0, {}, 0, 0, op_out, 0, 0, 1}, &ta);
			std::vector<StepOperand> ca{op_a};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_COMMIT_BRANCH, 0, 0, {}, 0, 0, op_out, 0, 0, 14}, &ca);
		}
		/* Step 5-10: WHEN c = 1 THEN b + 10 (all-valid subset; must not clobber branch 0 NULLs) */
		add_const_i32(op_k1, 1);
		add_eq(op_k1, op_cond1);
		{
			std::vector<StepOperand> ta{op_cond1};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_THEN, 0, 0, {}, 0, 0, op_out, 0, 0, 3}, &ta);
			add_const_i32(op_k10, 10);
			std::vector<StepOperand> ba{op_b, op_k10};
			prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, op_b10, 0, 0, 0}, &ba);
			std::vector<StepOperand> ca{op_b10};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_COMMIT_BRANCH, 0, 0, {}, 0, 0, op_out, 0, 0, 8}, &ca);
		}
		/* Step 11-15: WHEN c = 2 THEN NULL (CONST_NULL subset; must not wipe non-null bits) */
		add_const_i32(op_k2, 2);
		add_eq(op_k2, op_cond2);
		{
			std::vector<StepOperand> ta{op_cond2};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_THEN, 0, 0, {}, 0, 0, op_out, 0, 0, 2}, &ta);
			prog.AppendStep(SerializedExprStep{StepKind::CONST_NULL, 0, 0, {}, 0, 0, op_nullv, 0, 0, 0});
			std::vector<StepOperand> ca{op_nullv};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_COMMIT_BRANCH, 0, 0, {}, 0, 0, op_out, 0, 0, 3}, &ca);
		}
		/* Step 16-18: ELSE b + 1000 */
		add_const_i32(op_k1000, 1000);
		{
			std::vector<StepOperand> ea{op_b, op_k1000};
			prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, op_b1000, 0, 0, 0}, &ea);
			std::vector<StepOperand> ca{op_b1000};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_COMMIT_BRANCH, 0, 0, {}, 0, 0, op_out, 0, 0, 0}, &ca);
		}
		/* Step 19 */
		prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_END, 0, 0, {}, 0, 0, op_out, 0, 0, 0});

		prog.exprs.push_back(BoundExprDesc{0, static_cast<uint16_t>(prog.steps.size()), op_out.slot, 0, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);

		const int32_t *out = arena.TryInt32Slot(op_out.slot);
		for (uint16_t i = 0; i < N; ++i)
		{
			if (c[i] == 0)
			{
				if (i % 8 == 0)
					assert(SlotIsNull(arena, op_out.slot, i));
				else
					assert(!SlotIsNull(arena, op_out.slot, i) && out[i] == static_cast<int32_t>(i * 100));
			}
			else if (c[i] == 1)
			{
				assert(!SlotIsNull(arena, op_out.slot, i) && out[i] == static_cast<int32_t>(i + 60));
			}
			else if (c[i] == 2)
			{
				assert(SlotIsNull(arena, op_out.slot, i));
			}
			else
			{
				assert(!SlotIsNull(arena, op_out.slot, i) && out[i] == static_cast<int32_t>(i + 1050));
			}
		}
	}
}

void
TestPhase1B3NativeBanksAndInt128()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* 1. INT16 arithmetic + checked overflow/div0 + comparison */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		int16_t *a = arena.EnsureInt16Slot(0);
		int16_t *b = arena.EnsureInt16Slot(1);
		a[0] = 300; b[0] = -50;
		a[1] = -20; b[1] = 7;
		a[2] = 30000; b[2] = 2000;

		ExprProgram ok_prog;
		const uint16_t f_add = ok_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI16Checked, "add", {LogicalType::Smallint(), LogicalType::Smallint()}, LogicalType::Smallint()));
		const uint16_t f_lt = ok_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI16, "lt", {LogicalType::Smallint(), LogicalType::Smallint()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::LT)));
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Smallint()), MakeStepOperand(1, LogicalType::Smallint())};
		ok_prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, MakeStepOperand(2, LogicalType::Smallint()), 0, 0, 0}, &args);
		ok_prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_lt, {}, 0, 0, MakeStepOperand(3, LogicalType::Boolean()), 0, 0, 0, KernelBindData::Cmp(CmpKind::LT)}, &args);
		ok_prog.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		ok_prog.exprs.push_back(BoundExprDesc{1, 1, 3, 0, 0});
		ok_prog.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, ok_prog);
		assert(arena.TryInt16Slot(2)[0] == 250 && arena.TryInt16Slot(2)[1] == -13 && arena.TryInt16Slot(2)[2] == 32000);
		assert(arena.TryUInt8Slot(3)[0] == 0 && arena.TryUInt8Slot(3)[1] == 1 && arena.TryUInt8Slot(3)[2] == 0);

		a[2] = std::numeric_limits<int16_t>::max();
		b[2] = 1;
		bool caught_ov = false;
		try { ExprExecutor::Execute(ctx, batch, ok_prog); }
		catch (const CoreEvalError &e) { caught_ov = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE); }
		assert(caught_ov);
	}

	/* 2. UINT8 unsigned kCmpU8 (0 < 255) & UINT32 kCmpU32 (3e9 > 2e9 > 10) */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 2;
		EvalBatch batch{2, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		uint8_t *u8a = arena.EnsureUInt8Slot(0);
		uint8_t *u8b = arena.EnsureUInt8Slot(1);
		u8a[0] = 0;   u8b[0] = 255;
		u8a[1] = 200; u8b[1] = 100;

		uint32_t *u32a = arena.EnsureUInt32Slot(2);
		uint32_t *u32b = arena.EnsureUInt32Slot(3);
		u32a[0] = 3000000000u; u32b[0] = 10u;
		u32a[1] = 2000000000u; u32b[1] = 3000000000u;

		ExprProgram prog;
		const uint16_t f_u8 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpU8, "lt", {LogicalType::SingleByteChar(), LogicalType::SingleByteChar()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::LT)));
		const uint16_t f_u32 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpU32, "gt", {LogicalType::UInteger(), LogicalType::UInteger()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::GT)));
		std::vector<StepOperand> a8{MakeStepOperand(0, LogicalType::SingleByteChar()), MakeStepOperand(1, LogicalType::SingleByteChar())};
		std::vector<StepOperand> a32{MakeStepOperand(2, LogicalType::UInteger()), MakeStepOperand(3, LogicalType::UInteger())};
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_u8, {}, 0, 0, MakeStepOperand(4, LogicalType::Boolean()), 0, 0, 0, KernelBindData::Cmp(CmpKind::LT)}, &a8);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_u32, {}, 0, 0, MakeStepOperand(5, LogicalType::Boolean()), 0, 0, 0, KernelBindData::Cmp(CmpKind::GT)}, &a32);
		prog.exprs.push_back(BoundExprDesc{0, 1, 4, 0, 0});
		prog.exprs.push_back(BoundExprDesc{1, 1, 5, 0, 0});
		prog.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, prog);
		assert(arena.TryUInt8Slot(4)[0] == 1 && arena.TryUInt8Slot(4)[1] == 0);
		assert(arena.TryUInt8Slot(5)[0] == 1 && arena.TryUInt8Slot(5)[1] == 0);
	}

	/* 3. FLOAT32 native arithmetic, overflow, underflow, div0 & PG NaN comparison */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		uint32_t qnan32_bits = 0x7FC00000u;
		float qnan32 = 0.0f;
		std::memcpy(&qnan32, &qnan32_bits, sizeof(float));

		float *fa = arena.EnsureFloat32Slot(0);
		float *fb = arena.EnsureFloat32Slot(1);
		fa[0] = qnan32; fa[1] = -0.0f; fa[2] = 6.0f;
		fb[0] = std::numeric_limits<float>::infinity(); fb[1] = 0.0f; fb[2] = 2.0f;

		ExprProgram cmp_p;
		const uint16_t f_eq = cmp_p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpF32, "eq", {LogicalType::Real(), LogicalType::Real()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::EQ)));
		const uint16_t f_gt = cmp_p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpF32, "gt", {LogicalType::Real(), LogicalType::Real()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::GT)));
		std::vector<StepOperand> fargs{MakeStepOperand(0, LogicalType::Real()), MakeStepOperand(1, LogicalType::Real())};
		cmp_p.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_eq, {}, 0, 0, MakeStepOperand(2, LogicalType::Boolean()), 0, 0, 0, KernelBindData::Cmp(CmpKind::EQ)}, &fargs);
		cmp_p.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_gt, {}, 0, 0, MakeStepOperand(3, LogicalType::Boolean()), 0, 0, 0, KernelBindData::Cmp(CmpKind::GT)}, &fargs);
		cmp_p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		cmp_p.exprs.push_back(BoundExprDesc{1, 1, 3, 0, 0});
		cmp_p.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, cmp_p);
		assert(arena.TryUInt8Slot(2)[0] == 0 && arena.TryUInt8Slot(2)[1] == 1 && arena.TryUInt8Slot(2)[2] == 0);
		assert(arena.TryUInt8Slot(3)[0] == 1 && arena.TryUInt8Slot(3)[1] == 0 && arena.TryUInt8Slot(3)[2] == 1);

		/* Overflow, underflow, div0 */
		auto run_f32_throw = [&](NativeKernelId kid, float lv, float rv, CoreErrorCode exp_code) {
			TestEvalBatchArena a2;
			a2.phys_count = 1;
			EvalBatch b2{1, false, nullptr, 0, &a2};
			a2.EnsureFloat32Slot(0)[0] = lv;
			a2.EnsureFloat32Slot(1)[0] = rv;
			ExprProgram p2;
			const uint16_t fk = p2.AddFuncBinding(freg.MakeNativeBoundFunction(
				kid, "f32", {LogicalType::Real(), LogicalType::Real()}, LogicalType::Real()));
			std::vector<StepOperand> args2{MakeStepOperand(0, LogicalType::Real()), MakeStepOperand(1, LogicalType::Real())};
			p2.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, fk, {}, 0, 0, MakeStepOperand(2, LogicalType::Real()), 0, 0, 0}, &args2);
			p2.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
			p2.ResolveBindings();
			bool caught = false;
			try { ExprExecutor::Execute(ctx, b2, p2); }
			catch (const CoreEvalError &e) { caught = (e.code() == exp_code); }
			assert(caught);
		};
		run_f32_throw(NativeKernelId::kAddF32, 3.0e38f, 3.0e38f, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
		run_f32_throw(NativeKernelId::kMulF32, 1.0e-25f, 1.0e-25f, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
		run_f32_throw(NativeKernelId::kDivF32, 5.0f, 0.0f, CoreErrorCode::DIVISION_BY_ZERO);
	}

	/* 4. DECIMAL(18,2) overflow check vs DECIMAL(38,2) INT128 success */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		const LogicalType dec18 = LogicalType::Decimal(18, 2);
		arena.EnsureInt64Slot(0)[0] = 6000000000000000000LL;
		arena.EnsureInt64Slot(1)[0] = 6000000000000000000LL;

		ExprProgram p18;
		const uint16_t f_add = p18.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddDec, "add", {dec18, dec18}, dec18));
		std::vector<StepOperand> args18{MakeStepOperand(0, dec18), MakeStepOperand(1, dec18)};
		p18.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, MakeStepOperand(2, dec18), 0, 0, 0}, &args18);
		p18.exprs.push_back(BoundExprDesc{0, 1, 2, 2, 0});
		p18.ResolveBindings();
		bool caught_dec18 = false;
		try { ExprExecutor::Execute(ctx, batch, p18); }
		catch (const CoreEvalError &e) { caught_dec18 = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE); }
		assert(caught_dec18);

		const LogicalType dec38 = LogicalType::Decimal(38, 2);
		arena.EnsureInt128Slot(0)[0] = WideIntFromInt64(6000000000000000000LL);
		arena.EnsureInt128Slot(1)[0] = WideIntFromInt64(6000000000000000000LL);
		ExprProgram p38;
		const uint16_t f_add38 = p38.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddDec, "add", {dec38, dec38}, dec38));
		std::vector<StepOperand> args38{MakeStepOperand(0, dec38), MakeStepOperand(1, dec38)};
		p38.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add38, {}, 0, 0, MakeStepOperand(2, dec38), 0, 0, 0}, &args38);
		p38.exprs.push_back(BoundExprDesc{0, 1, 2, 2, 0});
		p38.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p38);
		assert(arena.TryInt128Slot(2)[0] == WideIntFromInt64(6000000000000000000LL) * 2);
	}
}

void
TestPhase1C_T4_F5_F1()
{
	/* T4: Timetz, Interval, UnconstrainedDecimal, and nested TypeRegistry dedup */
	{
		static_assert(sizeof(LogicalType) == 16);
		static_assert(sizeof(KernelBindData) == 16);

		LogicalType tz = LogicalType::Timetz();
		assert(tz.id == LogicalTypeId::TIMETZ);
		assert(tz.physical_type == PhysicalType::FIXED_BYTES);
		assert(tz.fixed_byte_len == 12);
		assert(tz.IsDateOrTimestamp());

		LogicalType iv = LogicalType::Interval();
		assert(iv.id == LogicalTypeId::INTERVAL);
		assert(iv.physical_type == PhysicalType::FIXED_BYTES);
		assert(iv.fixed_byte_len == 16);

		LogicalType udec = LogicalType::Decimal(18, 3);
		assert(!udec.IsUnconstrainedDecimal());
		udec.flags |= kFlagUnconstrainedDecimal;
		assert(udec.IsUnconstrainedDecimal());

		TypeRegistry reg;
		LogicalType l1 = reg.RegisterList(LogicalType::Integer());
		LogicalType l2 = reg.RegisterList(LogicalType::Integer());
		assert(l1.IsNested() && l1.id == LogicalTypeId::LIST);
		assert(l1.ext_handle >= kFirstNestedTypeHandle);
		assert(l1.ext_handle == l2.ext_handle);
		assert(reg.Find(l1.ext_handle) == nullptr);
		const NestedTypeDescriptor *nd = reg.FindNested(l1.ext_handle);
		assert(nd != nullptr && nd->kind == LogicalTypeId::LIST &&
			   nd->children.size() == 1 && nd->children[0].type == LogicalType::Integer());

		LogicalType a1 = reg.RegisterArray(LogicalType::Double());
		LogicalType a2 = reg.RegisterArray(LogicalType::Double());
		LogicalType a3 = reg.RegisterArray(LogicalType::Bigint());
		assert(a1.IsNested() && a1.id == LogicalTypeId::ARRAY);
		assert(a1.ext_handle == a2.ext_handle && a1.ext_handle != a3.ext_handle);
		const NestedTypeDescriptor *ad = reg.FindNested(a1.ext_handle);
		assert(ad != nullptr && ad->kind == LogicalTypeId::ARRAY &&
			   ad->children.size() == 1 && ad->children[0].type == LogicalType::Double());

		LogicalType s1 = reg.RegisterStruct({{"k", LogicalType::Integer()}, {"v", l1}});
		LogicalType s2 = reg.RegisterStruct({{"k", LogicalType::Integer()}, {"v", l1}});
		assert(s1.IsNested() && s1.id == LogicalTypeId::STRUCT);
		assert(s1.ext_handle == s2.ext_handle);
		const NestedTypeDescriptor *sd = reg.FindNested(s1.ext_handle);
		assert(sd != nullptr && sd->children.size() == 2 && sd->children[1].name == "v");
		assert(reg.NestedSize() == 4);
	}

	/* F5 + F1: leakproof, KernelBindData, full LogicalType signatures, ResolveOverload & ResolveByHash */
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	{
		assert(freg.OverloadCount() > 0);
		bool found = false;
		const LogicalType dec15_2 = LogicalType::Decimal(15, 2);
		BoundFunction bf = freg.ResolveOverload("+", {dec15_2, dec15_2}, dec15_2, KernelBindData::None(), &found);
		assert(found && bf.IsNative() && bf.native_kernel_id == NativeKernelId::kAddDec);
		assert(bf.kernel_hash != 0 && bf.canonical_name == "arith.add_dec");
		assert(bf.kernel_hash == Fnv1a64(bf.canonical_name));
		assert(bf.signature.arg_types.size() == 2 && bf.signature.arg_types[0] == dec15_2);
		assert(bf.signature.return_type == dec15_2);
		assert(!bf.properties.leakproof); /* checked arithmetic throws on overflow */

		bool found_cmp = false;
		BoundFunction cbf = freg.ResolveOverload(
			"=", {LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
			KernelBindData::None(), &found_cmp);
		assert(found_cmp && cbf.properties.leakproof);
		assert(cbf.bind_data == KernelBindData::Cmp(CmpKind::EQ));
		assert(cbf.bind_data.Hash() != KernelBindData::Cmp(CmpKind::NE).Hash());

		assert(freg.ResolveByHash(cbf.kernel_hash, cbf.canonical_name) != nullptr);
		assert(freg.ResolveByHash(cbf.kernel_hash, "wrong.name") == nullptr);
		assert(freg.ResolveByHash(cbf.kernel_hash ^ 1ULL, cbf.canonical_name) == nullptr);

		/* Verify SerializedFunctionBinding preserves hash + full Decimal LogicalType + fail-loud mismatch */
		ExprProgram prog;
		(void) prog.AddFuncBinding(bf);
		assert(prog.func_bindings.size() == 1);
		assert(prog.func_bindings[0].kernel_hash == bf.kernel_hash);
		assert(prog.func_bindings[0].sig_return_type == dec15_2);
		assert(prog.func_bindings[0].sig_arg_types[0] == dec15_2);
		prog.ResolveBindings();

		prog.func_bindings[0].kernel_hash ^= 0x1234ULL;
		bool caught_mismatch = false;
		try { prog.ResolveBindings(); }
		catch (const CoreEvalError &) { caught_mismatch = true; }
		assert(caught_mismatch);
	}
}

void
TestPhase1C_E2()
{
	using yaap::core::Value;

	/* 1. core::Value factories, equality, and hashing */
	{
		Value vi = Value::Integer(42, "42");
		Value vi2 = Value::Integer(42, "42");
		Value vb = Value::Bigint(42, "42");
		Value vnull = Value::Null(LogicalType::Integer());
		assert(!vi.IsNull() && vi.HasInt64() && vi.GetInt64() == 42 && vi.Text() == "42");
		assert(vi.Equals(vi2) && vi.Hash() == vi2.Hash());
		assert(!vi.Equals(vb));
		assert(vnull.IsNull() && !vnull.Equals(vi));
		assert(Value::Null(LogicalType::Integer()).Equals(vnull));

		Value vdec1 = Value::Decimal(12345, 10, 2, "123.45");
		Value vdec2 = Value::Decimal(12345, 10, 2, "123.45");
		Value vdec3 = Value::Decimal(12345, 12, 2, "123.45");
		assert(vdec1.Equals(vdec2) && vdec1.Hash() == vdec2.Hash());
		assert(!vdec1.Equals(vdec3));

		const NumericWideInt huge = (static_cast<NumericWideInt>(1) << 70) + 7;
		Value vhuge = Value::DecimalWide(huge, 38, 2, "huge");
		assert(vhuge.HasInt128() && vhuge.GetInt128() == huge);
		assert(vhuge.Equals(Value::DecimalWide(huge, 38, 2, "huge")));

		Value vstr = Value::Varchar("hello");
		Value vfrom = Value::FromText(LogicalType::Varchar(), "hello", false);
		Value vraw = Value::FixedBytes(std::string("\x01\x02\x03\x04", 4), LogicalType::Interval());
		assert(vstr.HasRawBytes() && vstr.GetRawBytes() == "hello" && vstr.Text() == "hello");
		assert(!vfrom.HasRawBytes() && vfrom.Text() == "hello");
		assert(vraw.HasRawBytes() && vraw.GetRawBytes().size() == 4);
		assert(vraw.Equals(Value::FixedBytes(std::string("\x01\x02\x03\x04", 4), LogicalType::Interval())));
	}

	/* 2. BoundCaseExpression & BoundCastExpression AST Copy / Equals / Hash */
	{
		const FunctionRegistry &freg = FunctionRegistry::Instance();
		bool found_add = false;
		BoundFunction add_fn = freg.ResolveOverload(
			"+", {LogicalType::Bigint(), LogicalType::Bigint()}, LogicalType::Bigint(),
			KernelBindData::None(), &found_add);
		assert(found_add);
		bool found_eq = false;
		BoundFunction eq_fn = freg.ResolveOverload(
			"=", {LogicalType::Bigint(), LogicalType::Bigint()}, LogicalType::Boolean(),
			KernelBindData::None(), &found_eq);
		assert(found_eq);
		BoundFunction cast_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCastIntToInt, "cast", {LogicalType::Integer()}, LogicalType::Bigint());
		assert(cast_fn.IsValid());

		auto make_case = [&]() {
			auto cs = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Bigint());
			yaap::CaseCheck chk;
			auto col = std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}},
				"t", "x", LogicalType::Bigint());
			auto zero = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(0, "0"));
			auto eq = std::make_unique<yaap::BoundFunctionExpression>(
				"=", eq_fn, LogicalType::Boolean());
			eq->children.push_back(std::move(col));
			eq->children.push_back(std::move(zero));
			chk.when_expr = std::move(eq);

			auto cast = std::make_unique<yaap::BoundCastExpression>(
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(10, "10")),
				LogicalType::Bigint(),
				cast_fn,
				false);
			chk.then_expr = std::move(cast);
			cs->case_checks.push_back(std::move(chk));

			auto else_fn = std::make_unique<yaap::BoundFunctionExpression>(
				"+", add_fn, LogicalType::Bigint());
			else_fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{1}},
				"t", "y", LogicalType::Bigint()));
			else_fn->children.push_back(
				std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1")));
			cs->else_expr = std::move(else_fn);
			return cs;
		};

		auto c1 = make_case();
		auto c2 = make_case();
		std::unique_ptr<yaap::Expression> c1_copy = c1->Copy();
		assert(c1->Equals(*c2) && c1->Hash() == c2->Hash());
		assert(c1->Equals(*c1_copy) && c1->Hash() == c1_copy->Hash());

		static_cast<yaap::BoundCaseExpression *>(c1_copy.get())->else_expr =
			std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(99, "99"));
		assert(!c1->Equals(*c1_copy));

		auto cast1 = std::make_unique<yaap::BoundCastExpression>(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7")),
			LogicalType::Bigint(),
			cast_fn,
			false);
		auto cast2 = std::make_unique<yaap::BoundCastExpression>(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7")),
			LogicalType::Bigint(),
			cast_fn,
			true);
		assert(cast1->Equals(*cast1->Copy()));
		assert(cast1->Hash() == cast1->Copy()->Hash());
		assert(!cast1->Equals(*cast2));
		assert(yaap::ExpressionIsUnwrappedConstant(cast1.get()));
	}
}

void
TestPhase1C_F3()
{
	using yaap::core::AggregateFunction;
	using yaap::core::AggregateRegistry;
	using yaap::core::BoundAggregateFunction;
	using yaap::core::Fnv1a64;

	const AggregateRegistry &areg = AggregateRegistry::Instance();
	assert(areg.EntryCount() >= 18);

	/* 1. Built-ins resolution & hash lookup */
	{
		bool found = false;
		BoundAggregateFunction cs = areg.Resolve("count", {}, true, LogicalType::Bigint(), &found);
		assert(found && cs.IsCountStar() && !cs.is_generic_callback);
		assert(cs.agg_hash == Fnv1a64("agg.count_star"));
		assert(areg.ResolveByHash(cs.agg_hash) != nullptr);

		BoundAggregateFunction ba_every = areg.Resolve(
			"EVERY", {LogicalType::Boolean()}, false, LogicalType::Boolean(), &found);
		assert(found && ba_every.is_generic_callback && ba_every.state_size == 8);
		assert(ba_every.canonical_name == "agg.bool_and");

		BoundAggregateFunction ba_bad = areg.Resolve(
			"bit_and", {LogicalType::Double()}, false, LogicalType::Double(), &found);
		assert(!found && !ba_bad.IsValid());
	}

	/* 2. bool_and & bool_or callbacks (empty, NULLs, mixed, multi-partition combine) */
	{
		bool found = false;
		BoundAggregateFunction band_b = areg.Resolve(
			"bool_and", {LogicalType::Boolean()}, false, LogicalType::Boolean(), &found);
		assert(found);
		const AggregateFunction *band = areg.ResolveByHash(band_b.agg_hash);
		assert(band != nullptr);

		alignas(16) uint8_t s1[16]{}, s2[16]{};
		band->init_state(s1);
		band->init_state(s2);
		uint8_t out_b = 0;
		assert(!band->finalize(s1, &out_b));  /* empty -> SQL NULL */

		band->update(s1, nullptr, true);
		assert(!band->finalize(s1, &out_b));  /* only NULLs -> SQL NULL */

		const uint8_t t = 1, f = 0;
		band->update(s1, &t, false);
		band->update(s1, nullptr, true);
		assert(band->finalize(s1, &out_b) && out_b == 1);

		band->update(s2, &t, false);
		band->combine(s1, s2);
		assert(band->finalize(s1, &out_b) && out_b == 1);

		alignas(16) uint8_t s3[16]{};
		band->init_state(s3);
		band->update(s3, &f, false);
		band->combine(s1, s3);
		assert(band->finalize(s1, &out_b) && out_b == 0);

		BoundAggregateFunction bor_b = areg.Resolve(
			"bool_or", {LogicalType::Boolean()}, false, LogicalType::Boolean(), &found);
		assert(found);
		const AggregateFunction *bor = areg.ResolveByHash(bor_b.agg_hash);
		assert(bor != nullptr);
		bor->init_state(s1);
		bor->init_state(s2);
		bor->update(s1, &f, false);
		bor->update(s2, nullptr, true);
		bor->combine(s1, s2);
		assert(bor->finalize(s1, &out_b) && out_b == 0);
		bor->update(s2, &t, false);
		bor->combine(s1, s2);
		assert(bor->finalize(s1, &out_b) && out_b == 1);
	}

	/* 3. bit_and / bit_or / bit_xor for INT16 / INT32 / INT64 (including negative values) */
	{
		auto check_bit_i32 = [&](const char *fname, const std::vector<int32_t> &vals, int32_t expected) {
			bool found = false;
			BoundAggregateFunction bf = areg.Resolve(
				fname, {LogicalType::Integer()}, false, LogicalType::Integer(), &found);
			assert(found && bf.is_generic_callback && bf.state_size == 16);
			const AggregateFunction *fn = areg.ResolveByHash(bf.agg_hash);
			assert(fn != nullptr);

			alignas(16) uint8_t st1[16]{}, st2[16]{}, st_empty[16]{};
			fn->init_state(st1);
			fn->init_state(st2);
			fn->init_state(st_empty);
			int32_t out = 0;
			assert(!fn->finalize(st_empty, &out));

			for (size_t i = 0; i < vals.size(); ++i)
			{
				uint8_t *dst = (i % 2 == 0) ? st1 : st2;
				fn->update(dst, &vals[i], false);
				fn->update(dst, nullptr, true);
			}
			fn->combine(st1, st_empty);
			fn->combine(st1, st2);
			assert(fn->finalize(st1, &out) && out == expected);
		};

		check_bit_i32("bit_and", {-1, -4, 7}, 4);
		check_bit_i32("bit_or", {0x10, 0x05, -2147483648}, static_cast<int32_t>(0x80000015u));
		check_bit_i32("bit_xor", {-1, -1, 42}, 42);

		bool found = false;
		BoundAggregateFunction b16 = areg.Resolve(
			"bit_and", {LogicalType::Smallint()}, false, LogicalType::Smallint(), &found);
		assert(found);
		const AggregateFunction *fn16 = areg.ResolveByHash(b16.agg_hash);
		alignas(16) uint8_t s16[16]{};
		fn16->init_state(s16);
		int16_t a16 = -2, b16v = -3, out16 = 0;
		fn16->update(s16, &a16, false);
		fn16->update(s16, &b16v, false);
		assert(fn16->finalize(s16, &out16) && out16 == -4);

		BoundAggregateFunction b64 = areg.Resolve(
			"bit_xor", {LogicalType::Bigint()}, false, LogicalType::Bigint(), &found);
		assert(found);
		const AggregateFunction *fn64 = areg.ResolveByHash(b64.agg_hash);
		alignas(16) uint8_t s64[16]{};
		fn64->init_state(s64);
		int64_t a64 = (1LL << 60), b64v = -1LL, out64 = 0;
		fn64->update(s64, &a64, false);
		fn64->update(s64, &b64v, false);
		assert(fn64->finalize(s64, &out64) && out64 == (~a64));
	}
}

void
TestPhase1C_E1()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	auto make_call = [&](ExprProgram &prog, uint16_t fid, std::vector<StepOperand> args,
						 StepOperand out, KernelBindData bd = KernelBindData::None()) {
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
		s.out = out;
		s.bind_data = bd;
		prog.AppendStep(s, &args);
	};

	auto make_const_step = [&](ExprProgram &prog, StepKind kind, StepOperand out, uint64_t imm) {
		SerializedExprStep s{};
		s.kind = kind;
		s.out = out;
		s.imm_u64 = imm;
		prog.AppendStep(s);
	};

	auto run_sel = [](EvalCtx &ctx, EvalBatch &batch, ExprProgram &prog, uint16_t *out_sel) -> uint16_t {
		prog.ResolveBindings();
		return ExprExecutor::Select(ctx, batch, prog, out_sel);
	};

	/* 1. SelectFn fast paths: numeric, UINT32, DECIMAL64, DECIMAL128, FLOAT32/FLOAT64 (NaN), STRING */
	{
		TestEvalBatchArena arena;
		EvalCtx ctx{};
		EvalBatch batch{};
		batch.physical_count = 6;
		batch.arena = &arena;

		/* Slot 0: Boolean (INT8) [F, T, F, NULL, T, F] */
		auto *s0 = arena.EnsureUInt8Slot(0);
		auto *s0v = arena.EnsureValiditySlot(0);
		s0[0] = 0; s0[1] = 1; s0[2] = 0; s0[4] = 1; s0[5] = 0;
		s0v->set_all_valid(); s0v->set_null(3);

		/* Slot 1: Smallint (INT16) [-10, INT16_MIN, 0, 5, INT16_MAX, NULL] */
		auto *s1 = arena.EnsureInt16Slot(1);
		auto *s1v = arena.EnsureValiditySlot(1);
		s1[0] = -10; s1[1] = INT16_MIN; s1[2] = 0; s1[3] = 5; s1[4] = INT16_MAX;
		s1v->set_all_valid(); s1v->set_null(5);

		/* Slot 2: UInteger (UINT32) [10u, 3000000000u, 100u, 4000000000u, NULL, 200u] */
		auto *s2 = arena.EnsureUInt32Slot(2);
		auto *s2v = arena.EnsureValiditySlot(2);
		s2[0] = 10u; s2[1] = 3000000000u; s2[2] = 100u; s2[3] = 4000000000u; s2[5] = 200u;
		s2v->set_all_valid(); s2v->set_null(4);

		/* Slot 3: Decimal(10, 2) INT64 [100, 250, -50, 500, 250, NULL] */
		auto *s3 = arena.EnsureInt64Slot(3);
		auto *s3v = arena.EnsureValiditySlot(3);
		s3[0] = 100; s3[1] = 250; s3[2] = -50; s3[3] = 500; s3[4] = 250;
		s3v->set_all_valid(); s3v->set_null(5);

		/* Slot 4: Decimal(28, 2) INT128 [10^20, -10^20, 2*10^20, NULL, 0, 10^20] */
		const NumericWideInt big1 = WideIntFromInt64(10000000000LL) * 10000000000LL;
		auto *s4 = arena.EnsureInt128Slot(4);
		auto *s4v = arena.EnsureValiditySlot(4);
		s4[0] = big1; s4[1] = -big1; s4[2] = big1 + big1; s4[4] = 0; s4[5] = big1;
		s4v->set_all_valid(); s4v->set_null(3);

		/* Slot 5: Double [-0.0, NaN, 1.5, NaN, -1e10, NULL] */
		const double qnan = std::numeric_limits<double>::quiet_NaN();
		auto *s5 = arena.EnsureDoubleSlot(5);
		auto *s5v = arena.EnsureValiditySlot(5);
		s5[0] = -0.0; s5[1] = qnan; s5[2] = 1.5; s5[3] = qnan; s5[4] = -1e10;
		s5v->set_all_valid(); s5v->set_null(5);

		/* Slot 6: Varchar ["alpha", "Alpha", "beta_long_payload", "gamma_long_payload", NULL, ""] */
		auto *s6 = arena.EnsureStringSlot(6);
		auto *s6v = arena.EnsureValiditySlot(6);
		const char *sv[6] = {"alpha", "Alpha", "beta_long_payload", "gamma_long_payload", "", ""};
		for (int i = 0; i < 6; ++i)
			s6[i] = arena.StoreStringBytes(sv[i], static_cast<uint32_t>(std::strlen(sv[i])));
		s6v->set_all_valid(); s6v->set_null(4);

		/* Slot 7: Real (FLOAT32) [1.5f, NaN, -2.5f, 10.0f, NULL, 1.5f] */
		auto *s7 = arena.EnsureFloat32Slot(7);
		auto *s7v = arena.EnsureValiditySlot(7);
		s7[0] = 1.5f; s7[1] = std::numeric_limits<float>::quiet_NaN();
		s7[2] = -2.5f; s7[3] = 10.0f; s7[5] = 1.5f;
		s7v->set_all_valid(); s7v->set_null(4);

		uint16_t out[8]{};
		uint16_t n = 0;

		/* Bool = TRUE */
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpU8, "eq", {LogicalType::Boolean(), LogicalType::Boolean()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
			make_const_step(p, StepKind::CONST_UINT8, MakeStepOperand(16, LogicalType::Boolean()), 1);
			make_call(p, fk, {MakeStepOperand(0, LogicalType::Boolean()), MakeStepOperand(16, LogicalType::Boolean())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::EQ));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 2 && out[0] == 1 && out[1] == 4);
		}
		/* Smallint <= 0 */
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI16, "le", {LogicalType::Smallint(), LogicalType::Smallint()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::LE)));
			make_const_step(p, StepKind::CONST_INT16, MakeStepOperand(16, LogicalType::Smallint()), 0);
			make_call(p, fk, {MakeStepOperand(1, LogicalType::Smallint()), MakeStepOperand(16, LogicalType::Smallint())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::LE));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 3 && out[0] == 0 && out[1] == 1 && out[2] == 2);
		}
		/* UInteger > 2500000000u (unsigned ordering!) */
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpU32, "gt", {LogicalType::UInteger(), LogicalType::UInteger()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));
			make_const_step(p, StepKind::CONST_UINT32, MakeStepOperand(16, LogicalType::UInteger()), 2500000000u);
			make_call(p, fk, {MakeStepOperand(2, LogicalType::UInteger()), MakeStepOperand(16, LogicalType::UInteger())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::GT));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 2 && out[0] == 1 && out[1] == 3);
		}
		/* Decimal(10, 2) >= 250 */
		{
			ExprProgram p;
			const LogicalType d10 = LogicalType::Decimal(10, 2);
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpDec, "ge", {d10, d10}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::GE)));
			make_const_step(p, StepKind::CONST_INT64, MakeStepOperand(16, d10), 250);
			make_call(p, fk, {MakeStepOperand(3, d10), MakeStepOperand(16, d10)},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::GE));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 3 && out[0] == 1 && out[1] == 3 && out[2] == 4);
		}
		/* Decimal(28, 2) INT128 IS_DISTINCT FROM big1 -> rows {1(-big1), 2(2*big1), 3(NULL), 4(0)} */
		{
			ExprProgram p;
			const LogicalType d28 = LogicalType::Decimal(28, 2);
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpDec, "is_distinct", {d28, d28}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::IS_DISTINCT)));
			arena.SetInt128Constant(16, big1, false);
			make_call(p, fk, {MakeStepOperand(4, d28), MakeStepOperand(16, d28)},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::IS_DISTINCT));
			p.exprs.push_back(BoundExprDesc{0, 1, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 4 && out[0] == 1 && out[1] == 2 && out[2] == 3 && out[3] == 4);
		}
		/* Double PG NaN semantics: NaN == NaN, NaN > 1.5, -0.0 == +0.0 */
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpF64, "eq", {LogicalType::Double(), LogicalType::Double()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
			uint64_t qnan_bits = 0;
			std::memcpy(&qnan_bits, &qnan, sizeof(double));
			make_const_step(p, StepKind::CONST_FLOAT64, MakeStepOperand(16, LogicalType::Double()), qnan_bits);
			make_call(p, fk, {MakeStepOperand(5, LogicalType::Double()), MakeStepOperand(16, LogicalType::Double())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::EQ));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 2 && out[0] == 1 && out[1] == 3);
		}
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpF64, "eq", {LogicalType::Double(), LogicalType::Double()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
			double pos_zero = 0.0;
			uint64_t pz_bits = 0;
			std::memcpy(&pz_bits, &pos_zero, sizeof(double));
			make_const_step(p, StepKind::CONST_FLOAT64, MakeStepOperand(16, LogicalType::Double()), pz_bits);
			make_call(p, fk, {MakeStepOperand(5, LogicalType::Double()), MakeStepOperand(16, LogicalType::Double())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::EQ));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 1 && out[0] == 0);
		}
		/* Float32 > 5.0f (NaN > 5.0f and 10.0f > 5.0f in PG!) */
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpF32, "gt", {LogicalType::Real(), LogicalType::Real()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));
			float f5 = 5.0f;
			uint32_t f5_bits = 0;
			std::memcpy(&f5_bits, &f5, sizeof(float));
			make_const_step(p, StepKind::CONST_FLOAT32, MakeStepOperand(16, LogicalType::Real()), f5_bits);
			make_call(p, fk, {MakeStepOperand(7, LogicalType::Real()), MakeStepOperand(16, LogicalType::Real())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::GT));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 2 && out[0] == 1 && out[1] == 3);
		}
		/* String EQ/NE/ORDER + LIKE / ILIKE / NOT LIKE / NOT ILIKE / PREFIX_LIKE + IS NULL / IS NOT NULL */
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpStrOrder, "lt", {LogicalType::Varchar(), LogicalType::Varchar()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::LT)));
			SerializedExprStep c{};
			c.kind = StepKind::CONST_BYTES;
			c.out = MakeStepOperand(16, LogicalType::Varchar());
			c.const_len = 4;
			c.const_offset = p.AppendConstBytes("beta", 4);
			p.AppendStep(c);
			make_call(p, fk, {MakeStepOperand(6, LogicalType::Varchar()), MakeStepOperand(16, LogicalType::Varchar())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::LT));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			/* 'A' < 'a' < 'b', and '' < 'b', row 4 is NULL -> {0, 1, 5} */
			assert(n == 3 && out[0] == 0 && out[1] == 1 && out[2] == 5);
		}
		{
			ExprProgram p_ilike, p_not_ilike, p_not_like, p_isnull, p_isnotnull;
			auto run_str_pat = [&](ExprProgram &p, NativeKernelId kid, const char *name, const char *pat) {
				const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
					kid, name, {LogicalType::Varchar(), LogicalType::Varchar()}, LogicalType::Boolean()));
				SerializedExprStep c{};
				c.kind = StepKind::CONST_BYTES;
				c.out = MakeStepOperand(16, LogicalType::Varchar());
				c.const_len = static_cast<uint32_t>(std::strlen(pat));
				c.const_offset = p.AppendConstBytes(pat, c.const_len);
				p.AppendStep(c);
				make_call(p, fk, {MakeStepOperand(6, LogicalType::Varchar()), MakeStepOperand(16, LogicalType::Varchar())},
						  MakeStepOperand(17, LogicalType::Boolean()));
				p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
				return run_sel(ctx, batch, p, out);
			};
			n = run_str_pat(p_ilike, NativeKernelId::kStrILike, "ilike", "alph%");
			assert(n == 2 && out[0] == 0 && out[1] == 1);
			n = run_str_pat(p_not_ilike, NativeKernelId::kStrNotILike, "not_ilike", "alph%");
			assert(n == 3 && out[0] == 2 && out[1] == 3 && out[2] == 5); /* row 4 is NULL -> excluded */
			n = run_str_pat(p_not_like, NativeKernelId::kStrNotLike, "not_like", "alpha");
			assert(n == 4 && out[0] == 1 && out[1] == 2 && out[2] == 3 && out[3] == 5);

			const uint16_t fn_isn = p_isnull.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kIsNull, "is_null", {LogicalType::Varchar()}, LogicalType::Boolean()));
			make_call(p_isnull, fn_isn, {MakeStepOperand(6, LogicalType::Varchar())},
					  MakeStepOperand(17, LogicalType::Boolean()));
			p_isnull.exprs.push_back(BoundExprDesc{0, 1, 17, 0, 0});
			assert(run_sel(ctx, batch, p_isnull, out) == 1 && out[0] == 4);

			const uint16_t fn_isnn = p_isnotnull.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kIsNotNull, "is_not_null", {LogicalType::Varchar()}, LogicalType::Boolean()));
			make_call(p_isnotnull, fn_isnn, {MakeStepOperand(6, LogicalType::Varchar())},
					  MakeStepOperand(17, LogicalType::Boolean()));
			p_isnotnull.exprs.push_back(BoundExprDesc{0, 1, 17, 0, 0});
			n = run_sel(ctx, batch, p_isnotnull, out);
			assert(n == 5 && out[0] == 0 && out[1] == 1 && out[2] == 2 && out[3] == 3 && out[4] == 5);
		}
	}

	/* 2. Multi-conjunct ping-pong + out_sel==batch.sel_rows aliasing + partial_selection guard + OR/CASE fallback */
	{
		TestEvalBatchArena arena;
		EvalCtx ctx{};
		EvalBatch batch{};
		batch.physical_count = 10;
		batch.has_selection = true;
		batch.sel_count = 10;
		uint16_t sel_buf[10];
		for (uint16_t r = 0; r < 10; ++r)
			sel_buf[r] = r;
		batch.sel_rows = sel_buf;
		batch.arena = &arena;

		/* Slot 0: i32 [-1, 5, 2, 8, -3, 12, 1, 7, 9, 4]  -> (> 0) picks {1,2,3,5,6,7,8,9}
		 * Slot 1: i32 [99, 15, 10, 15, 99, 15, 0, 15, 15, 15] -> (+10 == 25) picks {1,3,5,7,8,9}
		 * Slot 2: str -> NOT LIKE 'skip%' rejects row 5 ("skip_me") -> {1,3,7,8,9}
		 * Slot 3: i32 [0, NULL, 50, 200, 0, 300, 0, 90, 150, NULL] -> (IS NULL OR > 100) picks {1,3,8,9} */
		auto *c0 = arena.EnsureInt32Slot(0);
		auto *c1 = arena.EnsureInt32Slot(1);
		auto *c2 = arena.EnsureStringSlot(2);
		auto *c3 = arena.EnsureInt32Slot(3);
		auto *c3v = arena.EnsureValiditySlot(3);
		const int32_t v0[10] = {-1, 5, 2, 8, -3, 12, 1, 7, 9, 4};
		const int32_t v1[10] = {99, 15, 10, 15, 99, 15, 0, 15, 15, 15};
		const char *v2[10] = {"x", "ok1", "ok2", "ok3", "x", "skip_me", "ok4", "ok5", "ok6", "ok7"};
		const int32_t v3[10] = {0, 0, 50, 200, 0, 300, 0, 90, 150, 0};
		for (int i = 0; i < 10; ++i)
		{
			c0[i] = v0[i]; c1[i] = v1[i];
			c2[i] = arena.StoreStringBytes(v2[i], static_cast<uint32_t>(std::strlen(v2[i])));
			c3[i] = v3[i];
		}
		c3v->set_all_valid(); c3v->set_null(1); c3v->set_null(9);

		ExprProgram prog;
		const uint16_t f_gt = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "gt", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));
		const uint16_t f_eq = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "eq", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "+", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Integer()));
		const uint16_t f_like = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrLike, "like", {LogicalType::Varchar(), LogicalType::Varchar()},
			LogicalType::Boolean()));
		const uint16_t f_not = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolNot, "not", {LogicalType::Boolean()}, LogicalType::Boolean()));
		const uint16_t f_isn = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kIsNull, "is_null", {LogicalType::Integer()}, LogicalType::Boolean()));
		const uint16_t f_or = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolOr, "or", {LogicalType::Boolean(), LogicalType::Boolean()},
			LogicalType::Boolean()));

		/* Pre-seed slot 16 as a constant to verify partial_selection CONST_INT32 clears stale constant flag */
		arena.SetInt32Constant(16, 777, false);

		/* C0: slot0 > 0 */
		make_const_step(prog, StepKind::CONST_INT32, MakeStepOperand(10, LogicalType::Integer()), 0);
		make_call(prog, f_gt, {MakeStepOperand(0, LogicalType::Integer()), MakeStepOperand(10, LogicalType::Integer())},
				  MakeStepOperand(11, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::GT));
		prog.exprs.push_back(BoundExprDesc{0, 2, 11, 0, 0});

		/* C1: (slot1 + 10) == 25 */
		{
			const uint16_t first = static_cast<uint16_t>(prog.steps.size());
			make_const_step(prog, StepKind::CONST_INT32, MakeStepOperand(16, LogicalType::Integer()), 10);
			make_call(prog, f_add, {MakeStepOperand(1, LogicalType::Integer()), MakeStepOperand(16, LogicalType::Integer())},
					  MakeStepOperand(17, LogicalType::Integer()));
			make_const_step(prog, StepKind::CONST_INT32, MakeStepOperand(18, LogicalType::Integer()), 25);
			make_call(prog, f_eq, {MakeStepOperand(17, LogicalType::Integer()), MakeStepOperand(18, LogicalType::Integer())},
					  MakeStepOperand(19, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::EQ));
			prog.exprs.push_back(BoundExprDesc{first, 4, 19, 0, 0});
		}

		/* C2: NOT (slot2 LIKE 'skip%') -> non-SelectFn fallback on last step */
		{
			const uint16_t first = static_cast<uint16_t>(prog.steps.size());
			SerializedExprStep cpat{};
			cpat.kind = StepKind::CONST_BYTES;
			cpat.out = MakeStepOperand(20, LogicalType::Varchar());
			cpat.const_len = 5;
			cpat.const_offset = prog.AppendConstBytes("skip%", 5);
			prog.AppendStep(cpat);
			make_call(prog, f_like, {MakeStepOperand(2, LogicalType::Varchar()), MakeStepOperand(20, LogicalType::Varchar())},
					  MakeStepOperand(21, LogicalType::Boolean()));
			make_call(prog, f_not, {MakeStepOperand(21, LogicalType::Boolean())},
					  MakeStepOperand(22, LogicalType::Boolean()));
			prog.exprs.push_back(BoundExprDesc{first, 3, 22, 0, 0});
		}

		/* C3: (slot3 IS NULL) OR (slot3 > 100) */
		{
			const uint16_t first = static_cast<uint16_t>(prog.steps.size());
			make_call(prog, f_isn, {MakeStepOperand(3, LogicalType::Integer())},
					  MakeStepOperand(23, LogicalType::Boolean()));
			make_const_step(prog, StepKind::CONST_INT32, MakeStepOperand(24, LogicalType::Integer()), 100);
			make_call(prog, f_gt, {MakeStepOperand(3, LogicalType::Integer()), MakeStepOperand(24, LogicalType::Integer())},
					  MakeStepOperand(25, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::GT));
			make_call(prog, f_or, {MakeStepOperand(23, LogicalType::Boolean()), MakeStepOperand(25, LogicalType::Boolean())},
					  MakeStepOperand(26, LogicalType::Boolean()));
			prog.exprs.push_back(BoundExprDesc{first, 4, 26, 0, 0});
		}

		/* Alias out_sel == batch.sel_rows directly! */
		const uint16_t n = run_sel(ctx, batch, prog, sel_buf);
		assert(n == 4 && sel_buf[0] == 1 && sel_buf[1] == 3 &&
			   sel_buf[2] == 8 && sel_buf[3] == 9);
		/* Ensure partial_selection cleared stale constant flag on slot 16 */
		assert(!arena.IsConstant(16));
		assert(ctx.active_rows_override == nullptr && !ctx.partial_selection);
	}

	/* 3. Bare boolean column (n_steps==0, incl. dictionary), fallback INT32 bool slot, const true/false/null */
	{
		TestEvalBatchArena arena;
		EvalCtx ctx{};
		EvalBatch batch{};
		batch.physical_count = 4;
		batch.arena = &arena;
		uint16_t out[4]{};

		/* Dict-encoded bare bool at slot 1 slicing dict base slot 0 [F, T, NULL] -> {T, F, T, NULL} */
		auto *base_b = arena.EnsureUInt8Slot(0);
		base_b[0] = 0; base_b[1] = 1; base_b[2] = 1;
		auto *base_v = arena.EnsureValiditySlot(0);
		base_v->set_all_valid(); base_v->set_null(2);
		const uint16_t didx[4] = {1, 0, 1, 2};
		arena.SetDictionary(1, PhysicalType::INT8, 0, didx, 4, 3);
		{
			ExprProgram p;
			p.exprs.push_back(BoundExprDesc{0, 0, 1, 0, 0});
			const uint16_t n = run_sel(ctx, batch, p, out);
			assert(n == 2 && out[0] == 0 && out[1] == 2);
		}

		/* INT32 fallback slot via COPY_SLOT: [0, -7, 0, 1] -> rows {1, 3} */
		auto *i32 = arena.EnsureInt32Slot(2);
		i32[0] = 0; i32[1] = -7; i32[2] = 0; i32[3] = 1;
		{
			ExprProgram p;
			SerializedExprStep cp{};
			cp.kind = StepKind::COPY_SLOT;
			cp.out = MakeStepOperand(16, LogicalType::Integer());
			std::vector<StepOperand> cargs{MakeStepOperand(2, LogicalType::Integer())};
			p.AppendStep(cp, &cargs);
			p.exprs.push_back(BoundExprDesc{0, 1, 16, 0, 0});
			const uint16_t n = run_sel(ctx, batch, p, out);
			assert(n == 2 && out[0] == 1 && out[1] == 3);
		}

		/* Const true / const false / const NULL standalone & chained */
		{
			ExprProgram p_true;
			make_const_step(p_true, StepKind::CONST_UINT8, MakeStepOperand(16, LogicalType::Boolean()), 1);
			p_true.exprs.push_back(BoundExprDesc{0, 1, 16, 0, 0});
			const uint16_t n = run_sel(ctx, batch, p_true, out);
			assert(n == 4 && out[0] == 0 && out[1] == 1 && out[2] == 2 && out[3] == 3);
		}
		{
			ExprProgram p_false;
			make_const_step(p_false, StepKind::CONST_UINT8, MakeStepOperand(16, LogicalType::Boolean()), 0);
			p_false.exprs.push_back(BoundExprDesc{0, 1, 16, 0, 0});
			assert(run_sel(ctx, batch, p_false, out) == 0);
		}
		{
			ExprProgram p_null;
			SerializedExprStep cn{};
			cn.kind = StepKind::CONST_NULL;
			cn.out = MakeStepOperand(16, LogicalType::Boolean());
			p_null.AppendStep(cn);
			p_null.exprs.push_back(BoundExprDesc{0, 1, 16, 0, 0});
			assert(run_sel(ctx, batch, p_null, out) == 0);
		}
		{
			/* Selective C0 followed by const NULL under partial_selection */
			ExprProgram p_chain_null;
			const uint16_t fn_gt = p_chain_null.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "gt", {LogicalType::Integer(), LogicalType::Integer()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));
			make_const_step(p_chain_null, StepKind::CONST_INT32, MakeStepOperand(16, LogicalType::Integer()), 0);
			make_call(p_chain_null, fn_gt, {MakeStepOperand(2, LogicalType::Integer()), MakeStepOperand(16, LogicalType::Integer())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::GT));
			p_chain_null.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			SerializedExprStep cn{};
			cn.kind = StepKind::CONST_NULL;
			cn.out = MakeStepOperand(18, LogicalType::Boolean());
			p_chain_null.AppendStep(cn);
			p_chain_null.exprs.push_back(BoundExprDesc{2, 1, 18, 0, 0});
			assert(run_sel(ctx, batch, p_chain_null, out) == 0);
		}
	}
}

void
TestPhase1D_SimdSelectAndDispatch()
{
	/* Verify compile-time runtime-multiversion feature macro matches target platform */
#if defined(__linux__) && defined(__x86_64__) && \
    defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9 && \
    !defined(__AVX2__)
	assert(kHasRuntimeSimdMultiversion);
#else
	assert(!kHasRuntimeSimdMultiversion);
#endif

	/* 1. ExtractMask64ToSel across limits and mask edge cases */
	{
		uint32_t rng = 0x9E3779B9u;
		auto next_u64 = [&]() -> uint64_t {
			rng = rng * 1664525u + 1013904223u;
			const uint64_t hi = rng;
			rng = rng * 1664525u + 1013904223u;
			return (hi << 32) | rng;
		};
		const uint64_t masks[5] = {
			0ULL,
			~0ULL,
			0xAAAAAAAAAAAAAAAAULL,
			0x8000000000000001ULL,
			next_u64(),
		};
		for (uint16_t lim : {uint16_t(0), uint16_t(1), uint16_t(7), uint16_t(15), uint16_t(63), uint16_t(64)})
		{
			for (uint64_t mask : masks)
			{
				uint16_t sel[128]{};
				uint16_t out_n = 3;
				const uint16_t base = 128;
				bitmask_util::ExtractMask64ToSel(mask, base, lim, sel, out_n);
				uint16_t exp_n = 3;
				for (uint16_t j = 0; j < lim; ++j)
				{
					if ((mask >> j) & uint64_t{1})
					{
						assert(sel[exp_n] == static_cast<uint16_t>(base + j));
						++exp_n;
					}
				}
				assert(out_n == exp_n);
			}
		}
	}

	/* 2. Exhaustive 64-row bitmask SelectCmpOpViews parity across lengths, CmpKinds, const orders, NULLs, and all 7 types */
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	const uint16_t lens[] = {0, 1, 7, 63, 64, 65, 127, 128, 2047, 2048};
	const CmpKind cmp_kinds[6] = {CmpKind::EQ, CmpKind::NE, CmpKind::LT, CmpKind::LE, CmpKind::GT, CmpKind::GE};

	auto eval_cmp_fn = [](auto l, auto r, CmpKind k) -> bool {
		switch (k)
		{
			case CmpKind::EQ: return l == r;
			case CmpKind::NE: return l != r;
			case CmpKind::LT: return l < r;
			case CmpKind::LE: return l <= r;
			case CmpKind::GT: return l > r;
			case CmpKind::GE: return l >= r;
			default:          return false;
		}
	};

	auto test_typed_select = [&](auto type_tag,
								 NativeKernelId kid,
								 const LogicalType &lt,
								 auto gen_l,
								 auto gen_r,
								 auto set_const_fn,
								 auto ensure_slot_fn) {
		using T = decltype(type_tag);
		TestEvalBatchArena arena;
		EvalCtx ctx{};
		EvalBatch batch{};
		batch.arena = &arena;
		uint16_t out_sel[kTestChunkCap]{};

		for (uint16_t n : lens)
		{
			batch.physical_count = n;
			arena.phys_count = n;
			T *lp = ensure_slot_fn(arena, 0);
			T *rp = ensure_slot_fn(arena, 1);
			EvalValidityMask *lv = arena.EnsureValiditySlot(0);
			EvalValidityMask *rv = arena.EnsureValiditySlot(1);

			for (uint16_t r = 0; r < n; ++r)
			{
				lp[r] = gen_l(r);
				rp[r] = gen_r(r);
			}

			for (int null_mode = 0; null_mode < 4; ++null_mode)
			{
				lv->set_all_valid();
				rv->set_all_valid();
				for (uint16_t r = 0; r < n; ++r)
				{
					if ((null_mode == 1 || null_mode == 3) && (r % 13 == 0 || r % 64 == 63))
						lv->set_null(r);
					if ((null_mode == 2 || null_mode == 3) && (r % 17 == 0 || r % 64 == 0))
						rv->set_null(r);
				}

				for (int match_mode = 0; match_mode < 3; ++match_mode)
				{
					/* 0: ~50% threshold; 1: 0% impossible constant; 2: 100% match or column vs column */
					const T cval = (match_mode == 0) ? gen_r(3) : ((match_mode == 1) ? gen_r(2001) : gen_r(0));
					set_const_fn(arena, 2, cval);

					for (CmpKind k : cmp_kinds)
					{
						/* Mode 0: col <op> const, Mode 1: const <op> col, Mode 2: col <op> col */
						for (int arg_mode = 0; arg_mode < 3; ++arg_mode)
						{
							if (arg_mode == 2 && match_mode != 0)
								continue; /* col <op> col only needs one sweep per (n, null_mode, k) */
							const uint8_t s_l = (arg_mode == 1) ? 2 : 0;
							const uint8_t s_r = (arg_mode == 0) ? 2 : 1;

							ExprProgram prog;
							const uint16_t fk = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
								kid, "cmp", {lt, lt}, LogicalType::Boolean(), KernelBindData::Cmp(k)));
							std::vector<StepOperand> args{MakeStepOperand(s_l, lt), MakeStepOperand(s_r, lt)};
							SerializedExprStep st{};
							st.kind = StepKind::CALL_SCALAR;
							st.func_binding_idx = fk;
							st.out = MakeStepOperand(3, LogicalType::Boolean());
							st.bind_data = KernelBindData::Cmp(k);
							prog.AppendStep(st, &args);
							prog.exprs.push_back(BoundExprDesc{0, 1, 3, 0, 0});
							prog.ResolveBindings();

							const uint16_t got = ExprExecutor::Select(ctx, batch, prog, out_sel);
							uint16_t exp_n = 0;
							for (uint16_t r = 0; r < n; ++r)
							{
								const bool ln = (arg_mode != 1) && lv->row_is_null(r);
								const bool rn = (arg_mode != 0) && rv->row_is_null(r);
								if (ln || rn)
									continue;
								const T a = (arg_mode == 1) ? cval : lp[r];
								const T b = (arg_mode == 0) ? cval : rp[r];
								if (eval_cmp_fn(a, b, k))
								{
									assert(exp_n < got && out_sel[exp_n] == r);
									++exp_n;
								}
							}
							assert(got == exp_n);
						}
					}
				}
			}
		}
	};

	test_typed_select(uint8_t{}, NativeKernelId::kCmpU8, LogicalType::Boolean(),
		[](uint16_t r) -> uint8_t { return static_cast<uint8_t>(r % 4); },
		[](uint16_t r) -> uint8_t { return static_cast<uint8_t>(r == 2001 ? 250 : (r % 3)); },
		[](TestEvalBatchArena &a, uint8_t slot, uint8_t v) { a.SetUInt8Constant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureUInt8Slot(slot); });

	test_typed_select(int16_t{}, NativeKernelId::kCmpI16, LogicalType::Smallint(),
		[](uint16_t r) -> int16_t { return static_cast<int16_t>(static_cast<int>(r % 40) - 20); },
		[](uint16_t r) -> int16_t { return static_cast<int16_t>(r == 2001 ? 30000 : (static_cast<int>(r % 19) - 9)); },
		[](TestEvalBatchArena &a, uint8_t slot, int16_t v) { a.SetInt16Constant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureInt16Slot(slot); });

	test_typed_select(int32_t{}, NativeKernelId::kCmpI32, LogicalType::Integer(),
		[](uint16_t r) -> int32_t { return static_cast<int32_t>(r) - 1024; },
		[](uint16_t r) -> int32_t { return r == 2001 ? 1000000 : static_cast<int32_t>((r * 3) % 500) - 250; },
		[](TestEvalBatchArena &a, uint8_t slot, int32_t v) { a.SetInt32Constant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureInt32Slot(slot); });

	test_typed_select(uint32_t{}, NativeKernelId::kCmpU32, LogicalType::UInteger(),
		[](uint16_t r) -> uint32_t { return 2147483000u + static_cast<uint32_t>(r) * 10u; },
		[](uint16_t r) -> uint32_t { return r == 2001 ? 4294967000u : (2147483640u + static_cast<uint32_t>(r % 20) * 50u); },
		[](TestEvalBatchArena &a, uint8_t slot, uint32_t v) { a.SetUInt32Constant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureUInt32Slot(slot); });

	test_typed_select(int64_t{}, NativeKernelId::kCmpI64, LogicalType::Bigint(),
		[](uint16_t r) -> int64_t { return (static_cast<int64_t>(r) - 1024) * 1000000LL; },
		[](uint16_t r) -> int64_t { return r == 2001 ? 9000000000000LL : ((static_cast<int64_t>(r % 100) - 50) * 1000000LL); },
		[](TestEvalBatchArena &a, uint8_t slot, int64_t v) { a.SetInt64Constant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureInt64Slot(slot); });

	test_typed_select(float{}, NativeKernelId::kCmpF32, LogicalType::Real(),
		[](uint16_t r) -> float { return static_cast<float>(r) * 0.5f - 256.0f; },
		[](uint16_t r) -> float { return r == 2001 ? 100000.0f : (static_cast<float>(r % 40) * 1.25f - 20.0f); },
		[](TestEvalBatchArena &a, uint8_t slot, float v) { a.SetFloat32Constant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureFloat32Slot(slot); });

	test_typed_select(double{}, NativeKernelId::kCmpF64, LogicalType::Double(),
		[](uint16_t r) -> double { return static_cast<double>(r) * 0.25 - 128.0; },
		[](uint16_t r) -> double { return r == 2001 ? 1e9 : (static_cast<double>(r % 60) * 0.75 - 22.0); },
		[](TestEvalBatchArena &a, uint8_t slot, double v) { a.SetDoubleConstant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureDoubleSlot(slot); });

	/* 3. IsNull / IsNotNull word-based selection across edge lengths and null densities */
	for (uint16_t n : {uint16_t(1), uint16_t(63), uint16_t(64), uint16_t(65), uint16_t(2047), uint16_t(2048)})
	{
		TestEvalBatchArena arena;
		EvalCtx ctx{};
		EvalBatch batch{};
		batch.physical_count = n;
		arena.phys_count = n;
		batch.arena = &arena;
		arena.EnsureInt32Slot(0);
		EvalValidityMask *v = arena.EnsureValiditySlot(0);
		uint16_t out_sel[kTestChunkCap]{};

		for (int pct : {0, 10, 50, 100})
		{
			v->set_all_valid();
			for (uint16_t r = 0; r < n; ++r)
			{
				const bool is_n = (pct == 100) || (pct == 50 && (r & 1u) != 0) || (pct == 10 && (r % 10 == 0));
				if (is_n)
					v->set_null(r);
			}
			for (bool want_not_null : {false, true})
			{
				ExprProgram prog;
				const NativeKernelId kid = want_not_null ? NativeKernelId::kIsNotNull : NativeKernelId::kIsNull;
				const uint16_t fk = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
					kid, want_not_null ? "is_not_null" : "is_null",
					{LogicalType::Integer()}, LogicalType::Boolean()));
				std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Integer())};
				SerializedExprStep st{};
				st.kind = StepKind::CALL_SCALAR;
				st.func_binding_idx = fk;
				st.out = MakeStepOperand(1, LogicalType::Boolean());
				prog.AppendStep(st, &args);
				prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
				prog.ResolveBindings();

				const uint16_t got = ExprExecutor::Select(ctx, batch, prog, out_sel);
				uint16_t exp_n = 0;
				for (uint16_t r = 0; r < n; ++r)
				{
					if (v->row_is_null(r) != want_not_null)
					{
						assert(exp_n < got && out_sel[exp_n] == r);
						++exp_n;
					}
				}
				assert(got == exp_n);
			}
		}
	}
}

void
TestArchitectureReviewFixes()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* 1. 64-bit DECIMAL bank finite bounds (exclude INT64_MIN / INT64_MAX) */
	{
		const int64_t i64_min = std::numeric_limits<int64_t>::min();
		const int64_t i64_max = std::numeric_limits<int64_t>::max();
		assert(!Decimal64IsFinite(i64_min));
		assert(!Decimal64IsFinite(i64_max));
		assert(!Decimal64IsFinite(kDecimal64NegInfinity));
		assert(!Decimal64IsFinite(kDecimal64Infinity));
		assert(!Decimal64IsFinite(kDecimal64NaN));
		assert(Decimal64IsFinite(kDecimal64NegInfinity + 1));
		assert(Decimal64IsFinite(kDecimal64Infinity - 1));

		assert(!DecimalFitsBank64(WideIntFromInt64(i64_min)));
		assert(!DecimalFitsBank64(WideIntFromInt64(i64_max)));
		assert(!DecimalFitsBank64(WideIntFromInt64(kDecimal64NegInfinity)));
		assert(!DecimalFitsBank64(WideIntFromInt64(kDecimal64Infinity)));
		assert(DecimalFitsBank64(WideIntFromInt64(kDecimal64NegInfinity + 1)));
		assert(DecimalFitsBank64(WideIntFromInt64(kDecimal64Infinity - 1)));

		/* 128-bit bank keeps INT64_MIN / INT64_MAX finite and special codes exact */
		assert(DecimalClassify<int64_t>(i64_min) == DecimalSpecial::kNone);
		assert(DecimalClassify<int64_t>(i64_max) == DecimalSpecial::kNone);
		assert(DecimalFitsBank128(WideIntFromInt64(i64_min)));
		assert(DecimalFitsBank128(WideIntFromInt64(i64_max)));
	}

	/* 2. DOUBLE / REAL overflow, underflow, and NaN / 0 semantics */
	{
		auto expect_throw = [&](NativeKernelId kid, const char *name, LogicalType t,
								auto fill_fn, CoreErrorCode code) {
			TestEvalBatchArena arena;
			arena.phys_count = 2;
			EvalBatch batch{2, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			fill_fn(arena);
			ExprProgram p;
			const uint16_t fid = p.AddFuncBinding(
				freg.MakeNativeBoundFunction(kid, name, {t, t}, t));
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = fid;
			s.out = MakeStepOperand(2, t);
			std::vector<StepOperand> args{MakeStepOperand(0, t), MakeStepOperand(1, t)};
			p.AppendStep(s, &args);
			p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
			p.ResolveBindings();
			bool caught = false;
			try {
				ExprExecutor::Execute(ctx, batch, p);
			} catch (const CoreEvalError &e) {
				assert(e.code() == code);
				caught = true;
			}
			assert(caught);
		};

		/* 1e308 + 1e308 -> NUMERIC_OUT_OF_RANGE */
		expect_throw(NativeKernelId::kAddF64, "add", LogicalType::Double(),
					 [](TestEvalBatchArena &arena) {
						 double *a = arena.EnsureDoubleSlot(0);
						 double *b = arena.EnsureDoubleSlot(1);
						 a[0] = 1.0; b[0] = 2.0;
						 a[1] = 1e308; b[1] = 1e308;
					 },
					 CoreErrorCode::NUMERIC_OUT_OF_RANGE);

		/* 1e-300 * 1e-300 -> underflow -> NUMERIC_OUT_OF_RANGE */
		expect_throw(NativeKernelId::kMulF64, "mul", LogicalType::Double(),
					 [](TestEvalBatchArena &arena) {
						 double *a = arena.EnsureDoubleSlot(0);
						 double *b = arena.EnsureDoubleSlot(1);
						 a[0] = 1.0; b[0] = 2.0;
						 a[1] = 1e-300; b[1] = 1e-300;
					 },
					 CoreErrorCode::NUMERIC_OUT_OF_RANGE);

		/* 1e-300 / 1e300 (vector RHS) -> underflow -> NUMERIC_OUT_OF_RANGE */
		expect_throw(NativeKernelId::kDivF64, "div", LogicalType::Double(),
					 [](TestEvalBatchArena &arena) {
						 double *a = arena.EnsureDoubleSlot(0);
						 double *b = arena.EnsureDoubleSlot(1);
						 a[0] = 1.0; b[0] = 2.0;
						 a[1] = 1e-300; b[1] = 1e300;
					 },
					 CoreErrorCode::NUMERIC_OUT_OF_RANGE);

		/* 1e-300 / 1e300 (constant non-zero RHS) -> underflow -> NUMERIC_OUT_OF_RANGE */
		expect_throw(NativeKernelId::kDivF64, "div", LogicalType::Double(),
					 [](TestEvalBatchArena &arena) {
						 double *a = arena.EnsureDoubleSlot(0);
						 a[0] = 1.0;
						 a[1] = 1e-300;
						 arena.SetDoubleConstant(1, 1e300, false);
					 },
					 CoreErrorCode::NUMERIC_OUT_OF_RANGE);

		/* Infinity / 0.0 -> DIVISION_BY_ZERO */
		expect_throw(NativeKernelId::kDivF64, "div", LogicalType::Double(),
					 [](TestEvalBatchArena &arena) {
						 double *a = arena.EnsureDoubleSlot(0);
						 double *b = arena.EnsureDoubleSlot(1);
						 a[0] = 1.0; b[0] = 2.0;
						 a[1] = std::numeric_limits<double>::infinity(); b[1] = 0.0;
					 },
					 CoreErrorCode::DIVISION_BY_ZERO);

		/* NaN / 0.0 -> NaN without throwing for both float and double */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 2;
			EvalBatch batch{2, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			double *da = arena.EnsureDoubleSlot(0);
			double *db = arena.EnsureDoubleSlot(1);
			da[0] = std::numeric_limits<double>::quiet_NaN(); db[0] = 0.0;
			da[1] = 6.0; db[1] = 2.0;

			float *fa = arena.EnsureFloat32Slot(3);
			float *fb = arena.EnsureFloat32Slot(4);
			fa[0] = std::numeric_limits<float>::quiet_NaN(); fb[0] = 0.0f;
			fa[1] = 6.0f; fb[1] = 2.0f;

			ExprProgram p;
			const uint16_t fd64 = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kDivF64, "div", {LogicalType::Double(), LogicalType::Double()}, LogicalType::Double()));
			const uint16_t fd32 = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kDivF32, "div", {LogicalType::Real(), LogicalType::Real()}, LogicalType::Real()));
			SerializedExprStep s0{};
			s0.kind = StepKind::CALL_SCALAR;
			s0.func_binding_idx = fd64;
			s0.out = MakeStepOperand(2, LogicalType::Double());
			std::vector<StepOperand> a0{MakeStepOperand(0, LogicalType::Double()), MakeStepOperand(1, LogicalType::Double())};
			p.AppendStep(s0, &a0);

			SerializedExprStep s1{};
			s1.kind = StepKind::CALL_SCALAR;
			s1.func_binding_idx = fd32;
			s1.out = MakeStepOperand(5, LogicalType::Real());
			std::vector<StepOperand> a1{MakeStepOperand(3, LogicalType::Real()), MakeStepOperand(4, LogicalType::Real())};
			p.AppendStep(s1, &a1);

			p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
			p.exprs.push_back(BoundExprDesc{1, 1, 5, 0, 0});
			p.ResolveBindings();
			ExprExecutor::Execute(ctx, batch, p);
			assert(!SlotIsNull(arena, 2, 0) && std::isnan(arena.TryDoubleSlot(2)[0]));
			assert(!SlotIsNull(arena, 2, 1) && arena.TryDoubleSlot(2)[1] == 3.0);
			assert(!SlotIsNull(arena, 5, 0) && std::isnan(arena.TryFloat32Slot(5)[0]));
			assert(!SlotIsNull(arena, 5, 1) && arena.TryFloat32Slot(5)[1] == 3.0f);
		}
	}

	/* 3. 3VL AND / OR short-circuit (MASK_BOOL_BEGIN / MASK_BOOL_STEP / MASK_CASE_END) & MaskFramePool */
	{
		MaskFramePool pool;
		EvalCtx ctx{};
		ctx.mask_frame_pool = &pool;

		/* 3a. Truth table over all 9 combinations of {F, T, NULL} x {F, T, NULL} */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 9;
			EvalBatch batch{9, false, nullptr, 0, &arena};
			uint8_t *lhs = arena.EnsureUInt8Slot(0);
			auto *lv = arena.EnsureValiditySlot(0);
			uint8_t *rhs = arena.EnsureUInt8Slot(1);
			auto *rv = arena.EnsureValiditySlot(1);
			lv->set_all_valid();
			rv->set_all_valid();
			const int states[3] = {0, 1, -1}; /* F, T, NULL */
			uint16_t row = 0;
			for (int ls : states)
			{
				for (int rs : states)
				{
					if (ls < 0) lv->set_null(row); else lhs[row] = static_cast<uint8_t>(ls);
					if (rs < 0) rv->set_null(row); else rhs[row] = static_cast<uint8_t>(rs);
					++row;
				}
			}

			auto build_bool_prog = [&](bool is_or, uint8_t out_slot) {
				ExprProgram p;
				StepOperand out_op = MakeStepOperand(out_slot, LogicalType::Boolean());
				SerializedExprStep b{};
				b.kind = StepKind::MASK_BOOL_BEGIN;
				b.out = out_op;
				b.imm_u64 = is_or ? 1 : 0;
				p.AppendStep(b);

				SerializedExprStep s0{};
				s0.kind = StepKind::MASK_BOOL_STEP;
				s0.out = out_op;
				s0.out.flags = is_or ? 1 : 0;
				s0.imm_u64 = 1; /* jump over s1 straight to end */
				std::vector<StepOperand> args0{MakeStepOperand(0, LogicalType::Boolean())};
				p.AppendStep(s0, &args0);

				SerializedExprStep s1{};
				s1.kind = StepKind::MASK_BOOL_STEP;
				s1.out = out_op;
				s1.out.flags = is_or ? 1 : 0;
				s1.imm_u64 = 0;
				std::vector<StepOperand> args1{MakeStepOperand(1, LogicalType::Boolean())};
				p.AppendStep(s1, &args1);

				SerializedExprStep e{};
				e.kind = StepKind::MASK_CASE_END;
				e.out = out_op;
				p.AppendStep(e);

				p.exprs.push_back(BoundExprDesc{0, 4, out_slot, 0, 0});
				p.ResolveBindings();
				return p;
			};

			ExprProgram pand = build_bool_prog(false, 2);
			ExprProgram por = build_bool_prog(true, 3);
			ExprExecutor::Execute(ctx, batch, pand);
			assert(pool.depth == 0);
			ExprExecutor::Execute(ctx, batch, por);
			assert(pool.depth == 0);
			assert(pool.frames.size() <= 1);

			for (uint16_t i = 0; i < 9; ++i)
			{
				const bool ln = lv->row_is_null(i), rn = rv->row_is_null(i);
				const bool lval = !ln && (lhs[i] != 0), rval = !rn && (rhs[i] != 0);
				if ((!ln && !lval) || (!rn && !rval))
					assert(!SlotIsNull(arena, 2, i) && arena.TryUInt8Slot(2)[i] == 0);
				else if (ln || rn)
					assert(SlotIsNull(arena, 2, i));
				else
					assert(!SlotIsNull(arena, 2, i) && arena.TryUInt8Slot(2)[i] == 1);

				if ((!ln && lval) || (!rn && rval))
					assert(!SlotIsNull(arena, 3, i) && arena.TryUInt8Slot(3)[i] == 1);
				else if (ln || rn)
					assert(SlotIsNull(arena, 3, i));
				else
					assert(!SlotIsNull(arena, 3, i) && arena.TryUInt8Slot(3)[i] == 0);
			}
		}

		/* 3b. Short-circuit guards division-by-zero and MaskFramePool stays clean on throw */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 4;
			EvalBatch batch{4, false, nullptr, 0, &arena};

			/* Row 0: F AND (100/0 > 0) -> F (no throw)
			 * Row 1: T AND (100/2 > 0) -> T
			 * Row 2: NULL AND (100/500 > 0) -> NULL (0 > 0 is F! No: 100/500 is 0 -> F!) */
			uint8_t *flag = arena.EnsureUInt8Slot(0);
			auto *fv = arena.EnsureValiditySlot(0);
			fv->set_all_valid();
			int32_t *denom = arena.EnsureInt32Slot(1);
			auto *dv = arena.EnsureValiditySlot(1);
			dv->set_all_valid();
			uint8_t *trail = arena.EnsureUInt8Slot(2);
			auto *tv = arena.EnsureValiditySlot(2);
			tv->set_all_valid();

			/* Row 0: FALSE AND (100/0 > 0) AND TRUE -> FALSE */
			flag[0] = 0; denom[0] = 0; trail[0] = 1;
			/* Row 1: TRUE AND (100/2 > 0) AND TRUE -> TRUE */
			flag[1] = 1; denom[1] = 2; trail[1] = 1;
			/* Row 2: NULL AND (100/2 > 0) AND FALSE -> FALSE */
			fv->set_null(2); denom[2] = 2; trail[2] = 0;
			/* Row 3: NULL AND (100/200 > 0) AND TRUE -> FALSE (since 100/200 == 0) */
			fv->set_null(3); denom[3] = 200; trail[3] = 1;

			auto make_guard_prog = [&](bool is_or, uint8_t out_slot) {
				ExprProgram p;
				const uint16_t f_div = p.AddFuncBinding(freg.MakeNativeBoundFunction(
					NativeKernelId::kDivI32Checked, "div", {LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer()));
				const uint16_t f_gt = p.AddFuncBinding(freg.MakeNativeBoundFunction(
					NativeKernelId::kCmpI32, "gt", {LogicalType::Integer(), LogicalType::Integer()},
					LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));
				StepOperand out_op = MakeStepOperand(out_slot, LogicalType::Boolean());

				SerializedExprStep b{};
				b.kind = StepKind::MASK_BOOL_BEGIN;
				b.out = out_op;
				b.imm_u64 = is_or ? 1 : 0;
				p.AppendStep(b);

				SerializedExprStep s0{};
				s0.kind = StepKind::MASK_BOOL_STEP;
				s0.out = out_op;
				s0.out.flags = is_or ? 1 : 0;
				s0.imm_u64 = 6; /* jump over c100, c0, div, cmp, step1, step2 -> end (step 8) */
				std::vector<StepOperand> a0{MakeStepOperand(0, LogicalType::Boolean())};
				p.AppendStep(s0, &a0);

				SerializedExprStep c100{};
				c100.kind = StepKind::CONST_INT32;
				c100.out = MakeStepOperand(16, LogicalType::Integer());
				c100.imm_u64 = 100;
				p.AppendStep(c100);

				SerializedExprStep c0{};
				c0.kind = StepKind::CONST_INT32;
				c0.out = MakeStepOperand(17, LogicalType::Integer());
				c0.imm_u64 = 0;
				p.AppendStep(c0);

				SerializedExprStep dv_step{};
				dv_step.kind = StepKind::CALL_SCALAR;
				dv_step.func_binding_idx = f_div;
				dv_step.out = MakeStepOperand(18, LogicalType::Integer());
				std::vector<StepOperand> dv_args{MakeStepOperand(16, LogicalType::Integer()), MakeStepOperand(1, LogicalType::Integer())};
				p.AppendStep(dv_step, &dv_args);

				SerializedExprStep gt_step{};
				gt_step.kind = StepKind::CALL_SCALAR;
				gt_step.func_binding_idx = f_gt;
				gt_step.bind_data = KernelBindData::Cmp(CmpKind::GT);
				gt_step.out = MakeStepOperand(19, LogicalType::Boolean());
				std::vector<StepOperand> gt_args{MakeStepOperand(18, LogicalType::Integer()), MakeStepOperand(17, LogicalType::Integer())};
				p.AppendStep(gt_step, &gt_args);

				SerializedExprStep s1{};
				s1.kind = StepKind::MASK_BOOL_STEP;
				s1.out = out_op;
				s1.out.flags = is_or ? 1 : 0;
				s1.imm_u64 = 1; /* jump over step2 -> end (step 7) */
				std::vector<StepOperand> a1{MakeStepOperand(19, LogicalType::Boolean())};
				p.AppendStep(s1, &a1);

				SerializedExprStep s2{};
				s2.kind = StepKind::MASK_BOOL_STEP;
				s2.out = out_op;
				s2.out.flags = is_or ? 1 : 0;
				s2.imm_u64 = 0;
				std::vector<StepOperand> a2{MakeStepOperand(2, LogicalType::Boolean())};
				p.AppendStep(s2, &a2);

				SerializedExprStep e{};
				e.kind = StepKind::MASK_CASE_END;
				e.out = out_op;
				p.AppendStep(e);

				p.exprs.push_back(BoundExprDesc{0, 9, out_slot, 0, 0});
				p.ResolveBindings();
				return p;
			};

			ExprProgram p_and = make_guard_prog(false, 3);
			ExprExecutor::Execute(ctx, batch, p_and);
			assert(pool.depth == 0);
			assert(!SlotIsNull(arena, 3, 0) && arena.TryUInt8Slot(3)[0] == 0);
			assert(!SlotIsNull(arena, 3, 1) && arena.TryUInt8Slot(3)[1] == 1);
			assert(!SlotIsNull(arena, 3, 2) && arena.TryUInt8Slot(3)[2] == 0);
			assert(!SlotIsNull(arena, 3, 3) && arena.TryUInt8Slot(3)[3] == 0);

			/* Now OR with row 0 = TRUE, denom[0] = 0 -> must short-circuit TRUE and not throw */
			flag[0] = 1;
			flag[1] = 0;
			ExprProgram p_or = make_guard_prog(true, 4);
			ExprExecutor::Execute(ctx, batch, p_or);
			assert(pool.depth == 0);
			assert(!SlotIsNull(arena, 4, 0) && arena.TryUInt8Slot(4)[0] == 1);
			assert(!SlotIsNull(arena, 4, 1) && arena.TryUInt8Slot(4)[1] == 1);
			assert(!SlotIsNull(arena, 4, 2) && arena.TryUInt8Slot(4)[2] == 1);

			/* NULL AND (100/0 > 0) MUST throw DIVISION_BY_ZERO and reset pool.depth == 0 */
			fv->set_null(0);
			denom[0] = 0;
			bool caught = false;
			try {
				ExprExecutor::Execute(ctx, batch, p_and);
			} catch (const CoreEvalError &e) {
				assert(e.code() == CoreErrorCode::DIVISION_BY_ZERO);
				caught = true;
			}
			assert(caught);
			assert(pool.depth == 0);
			assert(pool.frames.size() <= 2);
		}
	}

	/* 4. Expression Equals / Hash distinguish LogicalType collation/capabilities while operator== stays intact */
	{
		LogicalType t1 = LogicalType::Varchar();
		t1.collation_tag = 100;
		t1.capabilities = kCapPassThroughSafe | kCapByteHashEq | kCapByteOrderable;

		LogicalType t2 = LogicalType::Varchar();
		t2.collation_tag = 200;
		t2.capabilities = kCapPassThroughSafe;

		assert(t1 == t2);
		assert(!t1.ExactEquals(t2));

		yaap::ColumnBinding cb{yaap::TableIndex{1}, yaap::ProjectionIndex{0}};
		yaap::BoundColumnRefExpression c1(cb, "t", "s", t1);
		yaap::BoundColumnRefExpression c2(cb, "t", "s", t2);
		assert(!c1.Equals(c2));
		assert(c1.Hash() != c2.Hash());

		yaap::BoundConstantExpression k1("abc", false, t1);
		yaap::BoundConstantExpression k2("abc", false, t2);
		assert(!k1.Equals(k2));
		assert(k1.Hash() != k2.Hash());
	}

	/* 5. NativeKernelId::kInConstSet (Execute + Select) across INT64, INT128 decimal, and BYTES (BPCHAR) */
	{
		auto pack_in_set = [](ExprProgram &prog,
							  kernels::InConstSetElemKind kind,
							  bool is_not_in,
							  bool has_null,
							  bool rtrim_spaces,
							  const std::vector<int64_t> &i64s,
							  const std::vector<NumericWideInt> &i128s,
							  const std::vector<std::string> &strs,
							  uint32_t &out_off,
							  uint32_t &out_len) {
			using namespace yaap::core::kernels;
			size_t raw_n = (kind == InConstSetElemKind::INT64) ? i64s.size()
						   : (kind == InConstSetElemKind::INT128) ? i128s.size() : strs.size();
			uint32_t cap = 8u;
			while (static_cast<size_t>(cap) < raw_n * 2u)
				cap <<= 1;
			const uint32_t mask = cap - 1u;
			std::vector<uint8_t> occ(cap, 0);
			std::vector<int64_t> t64(kind == InConstSetElemKind::INT64 ? cap : 0, 0);
			std::vector<NumericWideInt> t128(kind == InConstSetElemKind::INT128 ? cap : 0);
			std::vector<InConstSetBytesSlot> tstr(kind == InConstSetElemKind::BYTES ? cap : 0);
			std::string blob;
			uint32_t cnt = 0;
			if (kind == InConstSetElemKind::INT64)
			{
				for (int64_t v : i64s)
				{
					uint32_t s = static_cast<uint32_t>(InConstHash64(static_cast<uint64_t>(v))) & mask;
					while (occ[s] && t64[s] != v) s = (s + 1u) & mask;
					if (!occ[s]) { occ[s] = 1; t64[s] = v; ++cnt; }
				}
			}
			else if (kind == InConstSetElemKind::INT128)
			{
				for (NumericWideInt v : i128s)
				{
					uint32_t s = static_cast<uint32_t>(InConstHashWide128(v)) & mask;
					while (occ[s] && t128[s] != v) s = (s + 1u) & mask;
					if (!occ[s]) { occ[s] = 1; t128[s] = v; ++cnt; }
				}
			}
			else
			{
				for (const std::string &sv : strs)
				{
					const uint32_t len = static_cast<uint32_t>(sv.size());
					const uint32_t h = InConstHashBytes(sv.data(), len);
					uint32_t s = h & mask;
					while (occ[s])
					{
						if (tstr[s].hash == h && tstr[s].byte_len == len &&
							(len == 0 || std::memcmp(blob.data() + tstr[s].byte_off, sv.data(), len) == 0))
							break;
						s = (s + 1u) & mask;
					}
					if (!occ[s])
					{
						occ[s] = 1;
						const uint32_t boff = static_cast<uint32_t>(blob.size());
						if (len > 0) blob.append(sv.data(), len);
						tstr[s] = InConstSetBytesSlot{h, boff, len};
						++cnt;
					}
				}
			}
			InConstSetHeader hdr{};
			hdr.table_mask = mask;
			hdr.table_cap = cap;
			hdr.elem_count = cnt;
			hdr.elem_kind = static_cast<uint8_t>(kind);
			hdr.is_not_in = is_not_in ? 1 : 0;
			hdr.has_null = has_null ? 1 : 0;
			hdr.rtrim_spaces = rtrim_spaces ? 1 : 0;

			out_off = prog.AppendConstBytes(&hdr, sizeof(hdr));
			prog.AppendConstBytes(occ.data(), cap);
			if (kind == InConstSetElemKind::INT64)
				prog.AppendConstBytes(t64.data(), static_cast<uint32_t>(cap * sizeof(int64_t)));
			else if (kind == InConstSetElemKind::INT128)
				prog.AppendConstBytes(t128.data(), static_cast<uint32_t>(cap * sizeof(NumericWideInt)));
			else
			{
				prog.AppendConstBytes(tstr.data(), static_cast<uint32_t>(cap * sizeof(InConstSetBytesSlot)));
				if (!blob.empty())
					prog.AppendConstBytes(blob.data(), static_cast<uint32_t>(blob.size()));
			}
			out_len = static_cast<uint32_t>(prog.const_bytes.size()) - out_off;
		};

		/* 5a. INT64 IN / NOT IN with and without has_null + NULL input rows (Execute & Select) */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 4;
			EvalBatch batch{4, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			int64_t *lhs = arena.EnsureInt64Slot(0);
			auto *lv = arena.EnsureValiditySlot(0);
			lv->set_all_valid();
			lhs[0] = 10; lhs[1] = 20; lhs[2] = 99; lv->set_null(3);

			auto run_case = [&](bool is_not_in, bool has_null, uint8_t out_slot, uint16_t *sel_out) -> uint16_t {
				ExprProgram p;
				uint32_t off = 0, len = 0;
				pack_in_set(p, kernels::InConstSetElemKind::INT64, is_not_in, has_null, false,
							{10, 20, 30, 40}, {}, {}, off, len);
				const uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
					NativeKernelId::kInConstSet, "in_set", {LogicalType::Bigint()}, LogicalType::Boolean()));
				SerializedExprStep s{};
				s.kind = StepKind::CALL_SCALAR;
				s.func_binding_idx = fid;
				s.out = MakeStepOperand(out_slot, LogicalType::Boolean());
				s.const_offset = off;
				s.const_len = len;
				std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Bigint())};
				p.AppendStep(s, &args);
				p.exprs.push_back(BoundExprDesc{0, 1, out_slot, 0, 0});
				p.ResolveBindings();
				ExprExecutor::Execute(ctx, batch, p);
				return ExprExecutor::Select(ctx, batch, p, sel_out);
			};

			uint16_t sel[4]{};
			assert(run_case(false, false, 1, sel) == 2 && sel[0] == 0 && sel[1] == 1);
			assert(!SlotIsNull(arena, 1, 2) && arena.TryUInt8Slot(1)[2] == 0);
			assert(SlotIsNull(arena, 1, 3));

			assert(run_case(false, true, 2, sel) == 2 && sel[0] == 0 && sel[1] == 1);
			assert(SlotIsNull(arena, 2, 2));
			assert(SlotIsNull(arena, 2, 3));

			assert(run_case(true, false, 3, sel) == 1 && sel[0] == 2);
			assert(!SlotIsNull(arena, 3, 0) && arena.TryUInt8Slot(3)[0] == 0);
			assert(SlotIsNull(arena, 3, 3));

			assert(run_case(true, true, 4, sel) == 0);
			assert(!SlotIsNull(arena, 4, 0) && arena.TryUInt8Slot(4)[0] == 0);
			assert(SlotIsNull(arena, 4, 2));
			assert(SlotIsNull(arena, 4, 3));
		}

		/* 5b. INT128 decimal IN against 64-bit DECIMAL input via DecimalWiden + special codes */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 4;
			EvalBatch batch{4, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			int64_t *dec64 = arena.EnsureInt64Slot(0);
			dec64[0] = 250; /* 2.50 */
			dec64[1] = kDecimal64Infinity;
			dec64[2] = kDecimal64NaN;
			dec64[3] = 999;

			LogicalType dec_lt = LogicalType::Decimal(10, 2);
			ExprProgram p;
			uint32_t off = 0, len = 0;
			pack_in_set(p, kernels::InConstSetElemKind::INT128, false, false, false,
						{}, {WideIntFromInt64(250), kDecimalInfinity, kDecimalNaN}, {}, off, len);
			const uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kInConstSet, "in_set", {dec_lt}, LogicalType::Boolean()));
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = fid;
			s.out = MakeStepOperand(1, LogicalType::Boolean());
			s.const_offset = off;
			s.const_len = len;
			std::vector<StepOperand> args{MakeStepOperand(0, dec_lt)};
			p.AppendStep(s, &args);
			p.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
			p.ResolveBindings();
			uint16_t sel[4]{};
			assert(ExprExecutor::Select(ctx, batch, p, sel) == 3 && sel[0] == 0 && sel[1] == 1 && sel[2] == 2);
		}

		/* 5c. BYTES with rtrim_spaces = 1 (BPCHAR trailing spaces match) */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 3;
			EvalBatch batch{3, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			EvalStringRef *sref = arena.EnsureStringSlot(0);
			sref[0] = arena.StoreStringBytes("abc   ", 6);
			sref[1] = arena.StoreStringBytes("  abc", 5);
			sref[2] = arena.StoreStringBytes("xyz ", 4);

			ExprProgram p;
			uint32_t off = 0, len = 0;
			pack_in_set(p, kernels::InConstSetElemKind::BYTES, false, false, true,
						{}, {}, {"abc", "def"}, off, len);
			const uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kInConstSet, "in_set", {LogicalType::Varchar()}, LogicalType::Boolean()));
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = fid;
			s.out = MakeStepOperand(1, LogicalType::Boolean());
			s.const_offset = off;
			s.const_len = len;
			std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Varchar())};
			p.AppendStep(s, &args);
			p.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
			p.ResolveBindings();
			uint16_t sel[3]{};
			assert(ExprExecutor::Select(ctx, batch, p, sel) == 1 && sel[0] == 0);
		}
	}
}

void
TestExprCompilerEndToEnd()
{
	/* Verify pure-core ExprCompiler end-to-end: InferExprType, CompileExpr,
	 * CompileFilterProgram (including kInConstSet, short-circuit CASE/COALESCE,
	 * and pure-core text constant parsing for FLOAT/DECIMAL/DATE). */
	auto make_col = [](size_t tbl, size_t col, LogicalType lt) {
		return std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{tbl}, yaap::ProjectionIndex{col}},
			"t",
			"c",
			lt);
	};

	std::vector<ExprInputColumn> inputs;
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{0}},
		yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}},
		true,
		true,
		0,
		PhysicalType::INT32,
		LogicalType::Integer()});
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{1}},
		yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{1}},
		true,
		true,
		1,
		PhysicalType::INT32,
		LogicalType::Date()});
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{2}},
		yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{2}},
		true,
		true,
		2,
		PhysicalType::FLOAT64,
		LogicalType::Double()});

	/* 1. Synthesized arithmetic + transparent cast unwrap + InferExprType + CompileExpr */
	{
		auto col_i32 = make_col(10, 0, LogicalType::Integer());
		auto cast_wrap = std::make_unique<yaap::BoundCastExpression>(
			std::move(col_i32), LogicalType::Integer());
		assert(UnwrapTransparentCastColumn(cast_wrap.get()) != nullptr);

		auto c_add = std::make_unique<yaap::BoundConstantExpression>(
			Value::Integer(5, "5"));
		auto add_expr = yaap::MakeBoundBinaryArith("+", std::move(cast_wrap), std::move(c_add));

		LogicalType inferred = LogicalType::Invalid();
		assert(InferExprType(add_expr.get(), inputs, inferred));
		assert(inferred.id == LogicalTypeId::INTEGER);

		ExprProgram prog;
		uint16_t next_out = 3;
		ExprCompileResult res{};
		assert(CompileExpr(add_expr.get(), prog, next_out, inputs, nullptr, res));
		assert(res.slot == 3 && res.phys == PhysicalType::INT32);
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 4;
		EvalBatch batch{4, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		int32_t *c0 = arena.EnsureInt32Slot(0);
		c0[0] = 10;
		c0[1] = -2;
		c0[2] = 0;
		c0[3] = 99;
		ExprExecutor::Execute(ctx, batch, prog);
		const int32_t *out3 = arena.TryInt32Slot(3);
		assert(out3 != nullptr);
		assert(out3[0] == 15 && out3[1] == 3 && out3[2] == 5 && out3[3] == 104);
	}

	/* 2. CompileFilterProgram: >=4 element AND(<> const) -> kInConstSet + ISO DATE text constant + NaN */
	{
		std::vector<std::unique_ptr<yaap::Expression>> owned;
		std::vector<yaap::Expression *> filters;

		for (int v : {10, 20, 30, 40})
		{
			owned.push_back(yaap::MakeBoundComparison(
				"<>",
				make_col(10, 0, LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(
					std::to_string(v), false, LogicalType::Integer())));
			filters.push_back(owned.back().get());
		}
		owned.push_back(yaap::MakeBoundComparison(
			">=",
			make_col(10, 1, LogicalType::Date()),
			std::make_unique<yaap::BoundConstantExpression>(
				"2000-01-02", false, LogicalType::Date())));
		filters.push_back(owned.back().get());

		owned.push_back(yaap::MakeBoundComparison(
			"<>",
			make_col(10, 2, LogicalType::Double()),
			std::make_unique<yaap::BoundConstantExpression>(
				"NaN", false, LogicalType::Double())));
		filters.push_back(owned.back().get());

		ExprProgram filter_prog;
		assert(CompileFilterProgram(filters, inputs, filter_prog));
		bool saw_in_const_set = false;
		for (const auto &fb : filter_prog.func_bindings)
		{
			if (fb.native_kernel_id == NativeKernelId::kInConstSet)
				saw_in_const_set = true;
		}
		assert(saw_in_const_set);
		filter_prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 4;
		EvalBatch batch{4, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		int32_t *c0 = arena.EnsureInt32Slot(0);
		int32_t *d1 = arena.EnsureInt32Slot(1);
		double *f2 = arena.EnsureDoubleSlot(2);
		/* row 0: 10 (filtered by NOT IN), 2000-01-05, 1.0 */
		c0[0] = 10; d1[0] = 4; f2[0] = 1.0;
		/* row 1: 15 (pass), 2000-01-01 (pg_date=0 < 1, fail), 2.0 */
		c0[1] = 15; d1[1] = 0; f2[1] = 2.0;
		/* row 2: 15 (pass), 2000-01-03 (pg_date=2 >= 1, pass), NaN (filtered by <> NaN) */
		c0[2] = 15; d1[2] = 2; f2[2] = std::numeric_limits<double>::quiet_NaN();
		/* row 3: 99 (pass), 2000-01-02 (pg_date=1 >= 1, pass), 3.5 (pass) */
		c0[3] = 99; d1[3] = 1; f2[3] = 3.5;

		uint16_t sel[4]{};
		const uint16_t matched = ExprExecutor::Select(ctx, batch, filter_prog, sel);
		assert(matched == 1 && sel[0] == 3);
	}
}

void
TestOptimizerExplicitStatsProvider()
{
	class MockStatsProvider final : public yaap::StatsProvider {
	public:
		mutable int populate_calls = 0;
		mutable int sel_calls = 0;

		bool PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out_stats) const override
		{
			++populate_calls;
			out_stats.cardinality = 4200;
			for (size_t i = 0; i < get.output_names.size(); ++i)
			{
				yaap::ColumnStats col{};
				col.binding = yaap::ColumnBinding{get.table_index, yaap::ProjectionIndex{i}};
				col.base_cardinality = 4200;
				col.base_table_index = get.table_index.index;
				col.SetHasCatalogStats();
				col.distinct.distinct_count = 100;
				col.base_distinct_count = 100;
				col.table_name = get.table_name;
				col.column_name = get.output_names[i];
				out_stats.column_stats[i] = col;
			}
			return true;
		}

		double EstimateComparisonSelectivity(
			const yaap::ColumnStats &,
			const yaap::BoundConstantExpression *,
			const std::string &) const override
		{
			++sel_calls;
			return 0.10;
		}

		double EstimateCombinedSelectivity(
			const yaap::ColumnStats &,
			const std::vector<yaap::ColumnFilterConstraint> &) const override
		{
			return -1.0;
		}
	};

	auto get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 1001, "t");
	get->SetBaseCardinality(10);
	get->output_names = {"k"};
	get->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
	get->projected_columns = {yaap::ProjectionIndex{0}};

	auto col = std::make_unique<yaap::BoundColumnRefExpression>(
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
		"t", "k", LogicalType::Integer());
	auto rhs = std::make_unique<yaap::BoundConstantExpression>(
		yaap::core::Value::Integer(5, "5"));
	auto cmp = yaap::MakeBoundComparison("=", std::move(col), std::move(rhs));

	auto filter = std::make_unique<yaap::LogicalFilter>();
	filter->expressions.push_back(std::move(cmp));
	filter->children.push_back(std::move(get));

	MockStatsProvider mock;
	yaap::LogicalOptimizer opt(&mock);
	auto optimized = opt.Optimize(std::move(filter));
	assert(optimized != nullptr);
	assert(mock.populate_calls > 0);
	assert(mock.sel_calls > 0);
	assert(optimized->estimated_cardinality == 420);
}

void
TestAggStateKernels()
{
	using yaap::core::agg_kernels::DecimalSumStateOps;
	using yaap::core::agg_kernels::Int64MinMaxOps;
	using yaap::core::agg_kernels::WelfordStddevStateOps;
	using yaap::core::agg_kernels::Wide128MinMaxOps;

	/* Int64MinMaxOps WithFlag */
	alignas(8) uint8_t i64_min[Int64MinMaxOps::kWithFlagStateSize];
	alignas(8) uint8_t i64_min2[Int64MinMaxOps::kWithFlagStateSize];
	Int64MinMaxOps::InitWithFlag(i64_min);
	Int64MinMaxOps::InitWithFlag(i64_min2);
	int64_t out64 = 0;
	assert(!Int64MinMaxOps::FinalizeWithFlag(i64_min, out64));
	Int64MinMaxOps::UpdateWithFlag(i64_min, 10, false);
	Int64MinMaxOps::UpdateWithFlag(i64_min, -5, false);
	Int64MinMaxOps::UpdateWithFlag(i64_min2, -20, false);
	Int64MinMaxOps::CombineWithFlag(i64_min, i64_min2, false);
	assert(Int64MinMaxOps::FinalizeWithFlag(i64_min, out64) && out64 == -20);

	/* Int64MinMaxOps Sentinel */
	alignas(8) uint8_t sent_max[Int64MinMaxOps::kSentinelStateSize];
	Int64MinMaxOps::InitSentinel(sent_max, true);
	assert(!Int64MinMaxOps::FinalizeSentinel(sent_max, true, out64));
	Int64MinMaxOps::UpdateSentinel(sent_max, -100, true);
	Int64MinMaxOps::UpdateSentinel(sent_max, 50, true);
	assert(Int64MinMaxOps::FinalizeSentinel(sent_max, true, out64) && out64 == 50);

	/* Wide128MinMaxOps */
	alignas(16) uint8_t w_state[Wide128MinMaxOps::kStateSize];
	Wide128MinMaxOps::Init(w_state);
	NumericWideInt w_out = 0;
	assert(!Wide128MinMaxOps::Finalize(w_state, w_out));
	Wide128MinMaxOps::Update(w_state, WideIntFromInt64(42), true);
	Wide128MinMaxOps::Update(w_state, kDecimalInfinity, true);
	assert(Wide128MinMaxOps::Finalize(w_state, w_out) && w_out == kDecimalInfinity);

	/* DecimalSumStateOps finite + special rules */
	alignas(16) uint8_t dec1[DecimalSumStateOps::kStateSize]{};
	alignas(16) uint8_t dec2[DecimalSumStateOps::kStateSize]{};
	bool has_val = false;
	bool is_special = false;
	NumericWideInt dec_out = 0;
	assert(DecimalSumStateOps::TryFinalizeSum(dec1, has_val, is_special, dec_out) && !has_val);
	DecimalSumStateOps::AddValue(dec1, WideIntFromInt64(100));
	DecimalSumStateOps::AddValue(dec1, WideIntFromInt64(200));
	assert(DecimalSumStateOps::TryFinalizeSum(dec1, has_val, is_special, dec_out));
	assert(has_val && !is_special && dec_out == WideIntFromInt64(300));
	assert(DecimalSumStateOps::TryFinalizeAvg(dec1, 10000, has_val, is_special, dec_out));
	assert(has_val && !is_special && dec_out == WideIntFromInt64(1500000));

	DecimalSumStateOps::AddValue(dec1, kDecimalInfinity);
	DecimalSumStateOps::AddValue(dec2, kDecimalNegInfinity);
	DecimalSumStateOps::Combine(dec1, dec2);
	assert(DecimalSumStateOps::TryFinalizeSum(dec1, has_val, is_special, dec_out));
	assert(has_val && is_special && dec_out == kDecimalNaN);

	/* DecimalSumStateOps 192-bit signed accumulator & 128-bit bank finalize check */
	const NumericWideInt huge_pos = (kDecimalInfinity / 3) * 2;
	alignas(8) uint8_t ov1[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::AddFinite(ov1, huge_pos);
	DecimalSumStateOps::AddFinite(ov1, huge_pos);
	assert(!DecimalSumStateOps::TryFinalizeSum(ov1, has_val, is_special, dec_out));
	/* AVG of 2 * huge_pos divided by 2 still fits 128-bit when factor = 1, overflows when factor = 10000 */
	assert(DecimalSumStateOps::TryFinalizeAvg(ov1, 1, has_val, is_special, dec_out));
	assert(has_val && !is_special && dec_out == huge_pos);
	assert(!DecimalSumStateOps::TryFinalizeAvg(ov1, 10000, has_val, is_special, dec_out));
	/* Even adding 4 copies must remain overflowed at finalize for SUM */
	DecimalSumStateOps::AddFinite(ov1, huge_pos);
	DecimalSumStateOps::AddFinite(ov1, huge_pos);
	assert(!DecimalSumStateOps::TryFinalizeSum(ov1, has_val, is_special, dec_out));
	/* Exact + / - cancellation regardless of order or parallel Combine */
	alignas(8) uint8_t can1[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::AddFinite(can1, huge_pos);
	DecimalSumStateOps::AddFinite(can1, huge_pos);
	DecimalSumStateOps::AddFinite(can1, -huge_pos);
	assert(DecimalSumStateOps::TryFinalizeSum(can1, has_val, is_special, dec_out));
	assert(has_val && !is_special && dec_out == huge_pos);
	alignas(8) uint8_t can_neg[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::AddFinite(can_neg, -huge_pos);
	DecimalSumStateOps::AddFinite(can_neg, -huge_pos);
	DecimalSumStateOps::AddFinite(can_neg, huge_pos);
	assert(DecimalSumStateOps::TryFinalizeSum(can_neg, has_val, is_special, dec_out));
	assert(has_val && !is_special && dec_out == -huge_pos);
	alignas(8) uint8_t can_c1[DecimalSumStateOps::kStateSize]{};
	alignas(8) uint8_t can_c2[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::AddFinite(can_c1, huge_pos);
	DecimalSumStateOps::AddFinite(can_c1, huge_pos);
	DecimalSumStateOps::AddFinite(can_c2, -huge_pos);
	DecimalSumStateOps::Combine(can_c1, can_c2);
	assert(DecimalSumStateOps::TryFinalizeSum(can_c1, has_val, is_special, dec_out));
	assert(has_val && !is_special && dec_out == huge_pos);
	/* Negative overflow via AddValue */
	alignas(8) uint8_t ov_neg[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::AddValue(ov_neg, -huge_pos);
	DecimalSumStateOps::AddValue(ov_neg, -huge_pos);
	assert(!DecimalSumStateOps::TryFinalizeSum(ov_neg, has_val, is_special, dec_out));
	/* Overflow during Combine */
	alignas(8) uint8_t ov_c1[DecimalSumStateOps::kStateSize]{};
	alignas(8) uint8_t ov_c2[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::AddFinite(ov_c1, huge_pos);
	DecimalSumStateOps::AddFinite(ov_c2, huge_pos);
	DecimalSumStateOps::Combine(ov_c1, ov_c2);
	assert(!DecimalSumStateOps::TryFinalizeSum(ov_c1, has_val, is_special, dec_out));
	/* Quotient-remainder 192-bit AVG avoids premature sum * factor overflow (Finding 4) */
	{
		NumericWideInt nine_e33 = WideIntFromInt64(9);
		for (int i = 0; i < 33; ++i)
			nine_e33 *= WideIntFromInt64(10);
		yaap::core::agg_kernels::DecimalAccum192 acc192{};
		acc192.AddWide(nine_e33);
		acc192.AddWide(nine_e33);
		NumericWideInt avg_out = WideIntFromInt64(0);
		assert(DecimalSumStateOps::TryAverage192(acc192, 2, 10000, true, avg_out));
		assert(avg_out == nine_e33 * WideIntFromInt64(10000));
		/* Half-away-from-zero tie check */
		assert(DecimalSumStateOps::TryAverage192(
			yaap::core::agg_kernels::DecimalAccum192::FromWide(WideIntFromInt64(1)),
			2, 1, true, avg_out) && avg_out == WideIntFromInt64(1));
		assert(DecimalSumStateOps::TryAverage192(
			yaap::core::agg_kernels::DecimalAccum192::FromWide(WideIntFromInt64(-1)),
			2, 1, true, avg_out) && avg_out == WideIntFromInt64(-1));
	}
	/* Special values still dominate over finite overflow */
	DecimalSumStateOps::AddValue(ov1, kDecimalInfinity);
	assert(DecimalSumStateOps::TryFinalizeSum(ov1, has_val, is_special, dec_out));
	assert(has_val && is_special && dec_out == kDecimalInfinity);
	DecimalSumStateOps::AddValue(ov1, kDecimalNaN);
	assert(DecimalSumStateOps::TryFinalizeSum(ov1, has_val, is_special, dec_out));
	assert(has_val && is_special && dec_out == kDecimalNaN);

	/* WelfordStddevStateOps */
	alignas(8) uint8_t sd1[WelfordStddevStateOps::kStateSize];
	alignas(8) uint8_t sd2[WelfordStddevStateOps::kStateSize];
	WelfordStddevStateOps::Init(sd1);
	WelfordStddevStateOps::Init(sd2);
	WelfordStddevStateOps::UpdateFinite(sd1, 10.0);
	WelfordStddevStateOps::UpdateFinite(sd1, 20.0);
	WelfordStddevStateOps::UpdateFinite(sd2, 30.0);
	WelfordStddevStateOps::Combine(sd1, sd2);
	WelfordStddevStateOps::FinalizeScaledSampleStddev(sd1, 1000, has_val, is_special, dec_out);
	assert(has_val && !is_special && dec_out == WideIntFromInt64(10000));
	WelfordStddevStateOps::MarkSpecial(sd1);
	WelfordStddevStateOps::FinalizeScaledSampleStddev(sd1, 1000, has_val, is_special, dec_out);
	assert(has_val && is_special && dec_out == kDecimalNaN);

	/* WelfordStddevStateOps exact integer/DECIMAL variance & stddev path
	 * (SQLsmith 52562551095 a9d81c3a60d4): avoids 53-bit double noise on
	 * DECIMAL(38, 16) outputs across single-state and split+Combine. */
	{
		const int64_t vals[5] = {-32768, 32767, 0, 1, 42};
		alignas(8) uint8_t ex_all[WelfordStddevStateOps::kStateSize];
		alignas(8) uint8_t ex_p1[WelfordStddevStateOps::kStateSize];
		alignas(8) uint8_t ex_p2[WelfordStddevStateOps::kStateSize];
		WelfordStddevStateOps::Init(ex_all);
		WelfordStddevStateOps::Init(ex_p1);
		WelfordStddevStateOps::Init(ex_p2);
		for (int i = 0; i < 5; ++i)
		{
			WelfordStddevStateOps::UpdateDecimalFinite(ex_all, WideIntFromInt64(vals[i]));
			WelfordStddevStateOps::UpdateDecimalFinite((i < 2) ? ex_p1 : ex_p2, WideIntFromInt64(vals[i]));
		}
		WelfordStddevStateOps::Combine(ex_p1, ex_p2);

		/* Exact var_pop = 429483905.0400000000000000 (scale 16) */
		const NumericWideInt expected_vp =
			static_cast<NumericWideInt>(42948390504LL) * static_cast<NumericWideInt>(100000000000000LL);
		NumericWideInt vp_all = 0, vp_comb = 0;
		assert(WelfordStddevStateOps::FinalizeDecimal(ex_all, 0, 16, true, false, has_val, is_special, vp_all));
		assert(has_val && !is_special && vp_all == expected_vp);
		assert(WelfordStddevStateOps::FinalizeDecimal(ex_p1, 0, 16, true, false, has_val, is_special, vp_comb));
		assert(has_val && !is_special && vp_comb == expected_vp);

		/* Exact var_samp = 536854881.3000000000000000 (scale 16) */
		const NumericWideInt expected_vs =
			static_cast<NumericWideInt>(5368548813LL) * static_cast<NumericWideInt>(1000000000000000LL);
		NumericWideInt vs_all = 0;
		assert(WelfordStddevStateOps::FinalizeDecimal(ex_all, 0, 16, true, true, has_val, is_special, vs_all));
		assert(has_val && !is_special && vs_all == expected_vs);

		/* Exact stddev_pop(scale 16) = 20723.9934626509665863 */
		const NumericWideInt expected_sp =
			static_cast<NumericWideInt>(2072399346LL) * static_cast<NumericWideInt>(100000000000LL) +
			static_cast<NumericWideInt>(26509665863LL);
		NumericWideInt sp_all = 0, sp_comb = 0;
		assert(WelfordStddevStateOps::FinalizeDecimal(ex_all, 0, 16, false, false, has_val, is_special, sp_all));
		assert(has_val && !is_special && sp_all == expected_sp);
		assert(WelfordStddevStateOps::FinalizeDecimal(ex_p1, 0, 16, false, false, has_val, is_special, sp_comb));
		assert(has_val && !is_special && sp_comb == expected_sp);

		/* Exact half-up tie rounding for stddev_pop: values {0, 3} -> var_pop = 2.25,
		 * stddev_pop = 1.5 -> at out_scale=0 rounds half-up to 2. */
		alignas(8) uint8_t tie_st[WelfordStddevStateOps::kStateSize];
		WelfordStddevStateOps::Init(tie_st);
		WelfordStddevStateOps::UpdateDecimalFinite(tie_st, WideIntFromInt64(0));
		WelfordStddevStateOps::UpdateDecimalFinite(tie_st, WideIntFromInt64(3));
		NumericWideInt tie_sd = 0, tie_vp = 0;
		assert(WelfordStddevStateOps::FinalizeDecimal(tie_st, 0, 0, false, false, has_val, is_special, tie_sd));
		assert(has_val && !is_special && tie_sd == WideIntFromInt64(2));
		assert(WelfordStddevStateOps::FinalizeDecimal(tie_st, 0, 1, true, false, has_val, is_special, tie_vp));
		assert(has_val && !is_special && tie_vp == WideIntFromInt64(23));  /* 2.25 -> 2.3 half-up */

		/* Negative exp10 (in_scale=4, out_scale=2 -> exp10 = -6 for variance, -2 for stddev) */
		alignas(8) uint8_t neg_exp[WelfordStddevStateOps::kStateSize];
		WelfordStddevStateOps::Init(neg_exp);
		WelfordStddevStateOps::UpdateDecimalFinite(neg_exp, WideIntFromInt64(10000));   /* 1.0000 */
		WelfordStddevStateOps::UpdateDecimalFinite(neg_exp, WideIntFromInt64(30000));   /* 3.0000 */
		NumericWideInt ne_vp = 0, ne_sd = 0;
		assert(WelfordStddevStateOps::FinalizeDecimal(neg_exp, 4, 2, true, false, has_val, is_special, ne_vp));
		assert(has_val && !is_special && ne_vp == WideIntFromInt64(100));  /* 1.00 */
		assert(WelfordStddevStateOps::FinalizeDecimal(neg_exp, 4, 2, false, false, has_val, is_special, ne_sd));
		assert(has_val && !is_special && ne_sd == WideIntFromInt64(100));  /* 1.00 */
	}
}

void
TestDecimalStringParsing()
{
	int8_t scale = -1;
	int64_t i64 = 0;
	NumericWideInt w = 0;
	bool is_wide = false;
	bool overflow = false;

	/* Scientific notation + underscores */
	assert(ParseDecimalStringScaled("1.5e2", 2, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 2 && !is_wide && i64 == 15000);

	assert(ParseDecimalStringScaled("-2.5e-1", 2, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 2 && !is_wide && i64 == -25);

	assert(ParseDecimalStringScaled("+1_000.2_5e1_0", 0, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 0 && !is_wide && i64 == 10002500000000LL);

	assert(ParseDecimalStringScaled(" .5e2 ", 2, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 2 && !is_wide && i64 == 5000);

	assert(ParseDecimalStringScaled("1.e2", 2, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 2 && !is_wide && i64 == 10000);

	/* Zero with large valid int32 exponent vs overflowing exponent */
	assert(ParseDecimalStringScaled("0e100000", 2, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 2 && !is_wide && i64 == 0);

	assert(!ParseDecimalStringScaled("0e99999999999", 2, false, scale, i64, w, is_wide, &overflow));
	assert(overflow);

	assert(!ParseDecimalStringScaled("0e-99999999999", 2, false, scale, i64, w, is_wide, &overflow));
	assert(overflow);

	/* Syntax errors must NOT report overflow */
	assert(!ParseDecimalStringScaled("0e99999999999abc", 2, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow);

	/* Underflow / rounding */
	assert(ParseDecimalStringScaled("1e-300", 3, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 3 && !is_wide && i64 == 0);

	assert(ParseDecimalStringScaled("5e-4", 3, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 3 && !is_wide && i64 == 1);

	assert(ParseDecimalStringScaled("-4.99e-4", 3, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 3 && !is_wide && i64 == 0);

	/* Invalid underscore placements */
	for (const char *bad : {"_1", "1_", "1__0", "1_.5", "1._5", "1._", "._5",
							"1_e2", "1e_2", "1e2_", "1e+_", "1e2__3", "1e", ".e2", "-0_"})
	{
		assert(!ParseDecimalStringScaled(bad, 2, false, scale, i64, w, is_wide, &overflow));
		assert(!overflow);
	}

	/* Huge magnitude overflow */
	assert(!ParseDecimalStringScaled("1e40", 0, false, scale, i64, w, is_wide, &overflow));
	assert(overflow);
	assert(!ParseDecimalStringScaled("170141183460469231731687303715884105726", 0, false, scale, i64, w, is_wide, &overflow));
	assert(overflow);
	assert(ParseDecimalStringScaled("170141183460469231731687303715884105725", 0, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && is_wide && w == kDecimalInfinity - WideIntFromInt64(1));
	assert(ParseDecimalStringScaled("-170141183460469231731687303715884105727", 0, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && is_wide && w == -kDecimalNaN);
}

void
TestDecimalRoundOverflowAndScalePromotion()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	const LogicalType dec38_25 = LogicalType::Decimal(38, 25);
	const LogicalType dec38_0 = LogicalType::Decimal(38, 0);
	const LogicalType dec38_38 = LogicalType::Decimal(38, 38);

	auto eval_round = [&](LogicalType in_t, LogicalType out_t, NumericWideInt val, int32_t digits) -> NumericWideInt {
		uint32_t special_flag = 1;
		decimal_special::Attach(&special_flag);
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		NumericWideInt *src = arena.EnsureInt128Slot(0);
		auto *sv = arena.EnsureValiditySlot(0);
		sv->set_all_valid();
		src[0] = val;
		src[1] = kDecimalInfinity;
		src[2] = kDecimalNaN;
		arena.SetDecimalMayHaveSpecial(0, true);

		ExprProgram p;
		const uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kRoundDec, "round", {in_t}, out_t,
			KernelBindData::RoundDigits(digits)));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
		s.bind_data = KernelBindData::RoundDigits(digits);
		s.out = MakeStepOperand(1, out_t);
		std::vector<StepOperand> args{MakeStepOperand(0, in_t)};
		p.AppendStep(s, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		p.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p);
		decimal_special::Detach();
		assert(arena.TryInt128Slot(1)[1] == kDecimalInfinity);
		assert(arena.TryInt128Slot(1)[2] == kDecimalNaN);
		return arena.TryInt128Slot(1)[0];
	};

	/* in_scale + (-target_digits) = 25 + 14 = 39 >= 39 -> 0 (no Pow10WideInt overflow), preserving Infinity/NaN */
	assert(eval_round(dec38_25, dec38_0, Pow10WideInt(36), -14) == WideIntFromInt64(0));
	assert(eval_round(dec38_25, dec38_0, -Pow10WideInt(36), -40) == WideIntFromInt64(0));
	/* Scale-38 near bank128 ceiling (abs_v + half would overflow without quotient/rem split): ~1.7014 -> 2 */
	assert(eval_round(dec38_38, dec38_0, kDecimalInfinity - WideIntFromInt64(2), 0) == WideIntFromInt64(2));
	assert(eval_round(dec38_38, dec38_0, -(kDecimalInfinity - WideIntFromInt64(2)), 0) == WideIntFromInt64(-2));
}

void
TestLikeTrailingEscape()
{
	auto expect_throws = [](const char *s, const char *pat, bool ci = false) {
		bool threw = false;
		try
		{
			(void) kernels::MatchSqlLikePattern(
				s, static_cast<uint32_t>(std::strlen(s)),
				pat, static_cast<uint32_t>(std::strlen(pat)), ci);
		}
		catch (const CoreEvalError &err)
		{
			threw = (err.code() == CoreErrorCode::INVALID_ESCAPE_SEQUENCE);
		}
		assert(threw);
	};
	auto expect_bool = [](const char *s, const char *pat, bool expected, bool ci = false) {
		assert(kernels::MatchSqlLikePattern(
			s, static_cast<uint32_t>(std::strlen(s)),
			pat, static_cast<uint32_t>(std::strlen(pat)), ci) == expected);
	};

	/* Error cases matching PostgreSQL */
	expect_throws("abc\\", "abc\\");
	expect_throws("a", "\\");
	expect_throws("ab", "a\\");
	expect_throws("a", "%_\\");
	expect_throws("ab", "a%\\");
	expect_throws("aa", "%a\\");
	expect_throws("ABC\\", "abc\\", true);

	/* Valid false cases matching PostgreSQL */
	expect_bool("", "\\", false);
	expect_bool("a", "b\\", false);
	expect_bool("a", "a\\", false);
	expect_bool("", "%\\", false);
	expect_bool("", "%_\\", false);
	expect_bool("a", "_\\", false);
	expect_bool("a", "%a\\", false);
	expect_bool("a", "a%\\", false);
	expect_bool("ab", "a_%", true);

	/* Escaped trailing backslash works normally */
	expect_bool("abc\\", "abc\\\\", true);
	expect_bool("x\\y\\", "%\\\\", true);

	/* NULL input with trailing backslash pattern must return NULL without throwing */
	{
		const FunctionRegistry &freg = FunctionRegistry::Instance();
		assert(freg.ResolveOverload("like", {LogicalType::Varchar(), LogicalType::Varchar()},
									LogicalType::Boolean(), KernelBindData::None()).properties.can_throw_on_active_row);

		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		(void) arena.EnsureStringSlot(0);
		arena.EnsureValiditySlot(0)->set_null(0);
		arena.SetStringConstant(1, "\\", 1, false);

		ExprProgram p;
		const uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrLike, "like",
			{LogicalType::Varchar(), LogicalType::Varchar()}, LogicalType::Boolean()));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.out = MakeStepOperand(2, LogicalType::Boolean());
		std::vector<StepOperand> args{
			MakeStepOperand(0, LogicalType::Varchar()),
			MakeStepOperand(1, LogicalType::Varchar())};
		p.AppendStep(st, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		p.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p);
		assert(SlotIsNull(arena, 2, 0));
	}
}

void
TestBug28InfinityDateAddSub()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	const int32_t kInf = std::numeric_limits<int32_t>::max();
	const int32_t kNegInf = std::numeric_limits<int32_t>::min();

	/* 1. Mixed +/-infinity + finite column batch: large offsets must preserve infinity sentinels */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		int32_t *d = arena.EnsureInt32Slot(0);
		int32_t *n_add = arena.EnsureInt32Slot(1);
		int32_t *n_sub = arena.EnsureInt32Slot(2);
		arena.EnsureValiditySlot(0);
		arena.EnsureValiditySlot(1);
		arena.EnsureValiditySlot(2);

		d[0] = kInf;     n_add[0] = -10000000;   n_sub[0] = 10000000;
		d[1] = kNegInf;  n_add[1] = 2147483647;  n_sub[1] = -2147483647;
		d[2] = 100;      n_add[2] = 5;           n_sub[2] = 5;

		ExprProgram prog;
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDateAddDays, "date_pli", {LogicalType::Date(), LogicalType::Integer()}, LogicalType::Date()));
		const uint16_t f_sub = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDateSubDays, "date_mii", {LogicalType::Date(), LogicalType::Integer()}, LogicalType::Date()));
		SerializedExprStep s_add{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, MakeStepOperand(3, LogicalType::Date()), 0, 0, 0};
		std::vector<StepOperand> a_add{MakeStepOperand(0, LogicalType::Date()), MakeStepOperand(1, LogicalType::Integer())};
		prog.AppendStep(s_add, &a_add);
		SerializedExprStep s_sub{StepKind::CALL_SCALAR, 0, f_sub, {}, 0, 0, MakeStepOperand(4, LogicalType::Date()), 0, 0, 0};
		std::vector<StepOperand> a_sub{MakeStepOperand(0, LogicalType::Date()), MakeStepOperand(2, LogicalType::Integer())};
		prog.AppendStep(s_sub, &a_sub);
		prog.exprs.push_back(BoundExprDesc{0, 1, 3, 0, 0});
		prog.exprs.push_back(BoundExprDesc{1, 1, 4, 0, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);
		const int32_t *out_add = arena.TryInt32Slot(3);
		const int32_t *out_sub = arena.TryInt32Slot(4);
		assert(out_add[0] == kInf && out_sub[0] == kInf);
		assert(out_add[1] == kNegInf && out_sub[1] == kNegInf);
		assert(out_add[2] == 105 && out_sub[2] == 95);
	}

	/* 2. All-NULL batch must produce NULL cleanly without signed overflow UB */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 2;
		EvalBatch batch{2, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		(void) arena.EnsureInt32Slot(0);
		EvalValidityMask *dv = arena.EnsureValiditySlot(0);
		dv->set_null(0);
		dv->set_null(1);
		arena.SetInt32Constant(1, 10, false);

		ExprProgram prog;
		const uint16_t f_sub = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDateSubDays, "date_mii", {LogicalType::Date(), LogicalType::Integer()}, LogicalType::Date()));
		SerializedExprStep s_sub{StepKind::CALL_SCALAR, 0, f_sub, {}, 0, 0, MakeStepOperand(2, LogicalType::Date()), 0, 0, 0};
		std::vector<StepOperand> a_sub{MakeStepOperand(0, LogicalType::Date()), MakeStepOperand(1, LogicalType::Integer())};
		prog.AppendStep(s_sub, &a_sub);
		prog.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		prog.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, prog);
		assert(SlotIsNull(arena, 2, 0) && SlotIsNull(arena, 2, 1));
	}

	/* 3. Finite date out-of-range overflow must still throw */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		arena.EnsureInt32Slot(0)[0] = 2145031940;
		arena.EnsureValiditySlot(0);
		arena.SetInt32Constant(1, 100, false);

		ExprProgram prog;
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDateAddDays, "date_pli", {LogicalType::Date(), LogicalType::Integer()}, LogicalType::Date()));
		SerializedExprStep s_add{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, MakeStepOperand(2, LogicalType::Date()), 0, 0, 0};
		std::vector<StepOperand> a_add{MakeStepOperand(0, LogicalType::Date()), MakeStepOperand(1, LogicalType::Integer())};
		prog.AppendStep(s_add, &a_add);
		prog.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		prog.ResolveBindings();
		bool threw = false;
		try
		{
			ExprExecutor::Execute(ctx, batch, prog);
		}
		catch (const CoreEvalError &)
		{
			threw = true;
		}
		assert(threw);
	}
}

void
TestBug29ExtractInfiniteYearSpecial()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	const LogicalType dec38_0 = LogicalType::Decimal(38, 0);
	const int32_t kInf = std::numeric_limits<int32_t>::max();
	const int32_t kNegInf = std::numeric_limits<int32_t>::min();

	/* 1. Dense flat batch: EXTRACT(YEAR FROM +/-infinity::date) + 1 */
	{
		uint32_t special_flag = 0;
		decimal_special::Attach(&special_flag);
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		int32_t *d = arena.EnsureInt32Slot(0);
		arena.EnsureValiditySlot(0);
		d[0] = kInf;
		d[1] = kNegInf;
		d[2] = 0; /* 2000-01-01 */
		arena.SetInt128Constant(2, WideIntFromInt64(1), false);

		ExprProgram prog;
		const uint16_t f_ext = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kExtractDateField, "extract_date",
			{LogicalType::Date()}, dec38_0,
			KernelBindData::Datetime(DatetimeField::YEAR)));
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddDec, "add", {dec38_0, dec38_0}, dec38_0));
		SerializedExprStep s0{};
		s0.kind = StepKind::CALL_SCALAR;
		s0.func_binding_idx = f_ext;
		s0.bind_data = KernelBindData::Datetime(DatetimeField::YEAR);
		s0.out = MakeStepOperand(1, dec38_0);
		std::vector<StepOperand> a0{MakeStepOperand(0, LogicalType::Date())};
		prog.AppendStep(s0, &a0);
		SerializedExprStep s1{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, MakeStepOperand(3, dec38_0), 0, 0, 0};
		std::vector<StepOperand> a1{MakeStepOperand(1, dec38_0), MakeStepOperand(2, dec38_0)};
		prog.AppendStep(s1, &a1);
		prog.exprs.push_back(BoundExprDesc{0, 2, 3, 0, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);
		decimal_special::Detach();
		assert(special_flag == 1);
		assert(ctx.decimal_special_seen);
		assert(arena.DecimalMayHaveSpecial(1));
		const NumericWideInt *out = arena.TryInt128Slot(3);
		assert(out[0] == kDecimalInfinity);
		assert(out[1] == kDecimalNegInfinity);
		assert(out[2] == WideIntFromInt64(2001));
	}

	/* 2. Constant infinite date: EXTRACT(YEAR FROM 'infinity'::date) + 1 */
	{
		uint32_t special_flag = 0;
		decimal_special::Attach(&special_flag);
		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		arena.SetInt32Constant(0, kInf, false);
		arena.SetInt128Constant(2, WideIntFromInt64(1), false);

		ExprProgram prog;
		const uint16_t f_ext = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kExtractDateField, "extract_date",
			{LogicalType::Date()}, dec38_0,
			KernelBindData::Datetime(DatetimeField::YEAR)));
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddDec, "add", {dec38_0, dec38_0}, dec38_0));
		SerializedExprStep s0{};
		s0.kind = StepKind::CALL_SCALAR;
		s0.func_binding_idx = f_ext;
		s0.bind_data = KernelBindData::Datetime(DatetimeField::YEAR);
		s0.out = MakeStepOperand(1, dec38_0);
		std::vector<StepOperand> a0{MakeStepOperand(0, LogicalType::Date())};
		prog.AppendStep(s0, &a0);
		SerializedExprStep s1{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, MakeStepOperand(3, dec38_0), 0, 0, 0};
		std::vector<StepOperand> a1{MakeStepOperand(1, dec38_0), MakeStepOperand(2, dec38_0)};
		prog.AppendStep(s1, &a1);
		prog.exprs.push_back(BoundExprDesc{0, 2, 3, 0, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);
		decimal_special::Detach();
		assert(special_flag == 1);
		assert(ctx.decimal_special_seen);
		assert(arena.DecimalMayHaveSpecial(1));
		assert(arena.IsConstant(3) && arena.ConstantInt128(3) == kDecimalInfinity);
	}
}

void
TestBug30BpcharMixedComparisons()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	const LogicalType bp = LogicalType::Bpchar(0);
	const LogicalType vc = LogicalType::Varchar();

	auto make_eq_prog = [&](LogicalType l_t, LogicalType r_t) {
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpStrEqNe, "eq", {l_t, r_t}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::EQ)));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.bind_data = KernelBindData::Cmp(CmpKind::EQ);
		st.out = MakeStepOperand(2, LogicalType::Boolean());
		std::vector<StepOperand> args{MakeStepOperand(0, l_t), MakeStepOperand(1, r_t)};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		prog.ResolveBindings();
		return prog;
	};

	auto check_pair = [&](LogicalType col_t, LogicalType cst_t,
						  const std::vector<const char *> &col_vals,
						  const char *cst_val,
						  const std::vector<bool> &expected,
						  bool col_on_left) {
		const uint16_t N = static_cast<uint16_t>(col_vals.size());
		TestEvalBatchArena arena;
		arena.phys_count = N;
		EvalBatch batch{N, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		const uint8_t col_slot = col_on_left ? 0 : 1;
		const uint8_t cst_slot = col_on_left ? 1 : 0;
		EvalStringRef *col_refs = arena.EnsureStringSlot(col_slot);
		arena.EnsureValiditySlot(col_slot);
		for (uint16_t i = 0; i < N; ++i)
			col_refs[i] = arena.StoreStringBytes(col_vals[i], static_cast<uint32_t>(std::strlen(col_vals[i])));
		arena.SetStringConstant(cst_slot, cst_val, static_cast<uint32_t>(std::strlen(cst_val)), false);

		ExprProgram prog = col_on_left ? make_eq_prog(col_t, cst_t) : make_eq_prog(cst_t, col_t);
		ExprExecutor::Execute(ctx, batch, prog);
		const uint8_t *out = arena.TryUInt8Slot(2);
		for (uint16_t i = 0; i < N; ++i)
			assert((out[i] != 0) == expected[i]);

		uint16_t sel[16]{};
		const uint16_t got = ExprExecutor::Select(ctx, batch, prog, sel);
		size_t exp_cnt = 0;
		for (uint16_t i = 0; i < N; ++i)
		{
			if (expected[i])
			{
				assert(exp_cnt < got && sel[exp_cnt] == i);
				++exp_cnt;
			}
		}
		assert(got == exp_cnt);
	};

	/* 1. col(BPCHAR) vs const(VARCHAR) */
	const std::vector<const char *> bp_vals{"ab", "ab  ", "    ", "abcdefghij  ", "ab c  "};
	check_pair(bp, vc, bp_vals, "ab",         {true, true, false, false, false}, true);
	check_pair(bp, vc, bp_vals, "ab  ",       {false, false, false, false, false}, true);
	check_pair(bp, vc, bp_vals, "",           {false, false, true, false, false}, true);
	check_pair(bp, vc, bp_vals, "  ",         {false, false, false, false, false}, true);
	check_pair(bp, vc, bp_vals, "abcdefghij", {false, false, false, true, false}, true);
	check_pair(bp, vc, bp_vals, "abcdefghij ",{false, false, false, false, false}, true);

	/* 2. const(BPCHAR) vs col(VARCHAR) (col on right) */
	const std::vector<const char *> vc_vals{"ab", "ab  ", "", "  ", "abcdefghij", "abcdefghij  "};
	check_pair(vc, bp, vc_vals, "ab  ",         {true, false, false, false, false, false}, false);
	check_pair(vc, bp, vc_vals, "    ",         {false, false, true, false, false, false}, false);
	check_pair(vc, bp, vc_vals, "abcdefghij  ", {false, false, false, false, true, false}, false);

	/* 3. col(BPCHAR) vs col(VARCHAR) in both orders */
	for (bool bp_left : {true, false})
	{
		const std::vector<const char *> lhs{"ab  ", "ab  ", "  ", "  ", "abcdefghij  ", "abcdefghij  "};
		const std::vector<const char *> rhs{"ab",   "ab  ", "",   "  ", "abcdefghij",   "abcdefghij  "};
		const std::vector<bool> expected{true, false, true, false, true, false};
		const uint16_t N = static_cast<uint16_t>(lhs.size());
		TestEvalBatchArena arena;
		arena.phys_count = N;
		EvalBatch batch{N, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		EvalStringRef *s0 = arena.EnsureStringSlot(0);
		EvalStringRef *s1 = arena.EnsureStringSlot(1);
		arena.EnsureValiditySlot(0);
		arena.EnsureValiditySlot(1);
		for (uint16_t i = 0; i < N; ++i)
		{
			const char *a = bp_left ? lhs[i] : rhs[i];
			const char *b = bp_left ? rhs[i] : lhs[i];
			s0[i] = arena.StoreStringBytes(a, static_cast<uint32_t>(std::strlen(a)));
			s1[i] = arena.StoreStringBytes(b, static_cast<uint32_t>(std::strlen(b)));
		}
		ExprProgram prog = bp_left ? make_eq_prog(bp, vc) : make_eq_prog(vc, bp);
		ExprExecutor::Execute(ctx, batch, prog);
		const uint8_t *out = arena.TryUInt8Slot(2);
		for (uint16_t i = 0; i < N; ++i)
			assert((out[i] != 0) == expected[i]);

		uint16_t sel[16]{};
		const uint16_t got = ExprExecutor::Select(ctx, batch, prog, sel);
		assert(got == 3 && sel[0] == 0 && sel[1] == 2 && sel[2] == 4);
	}
}

void
TestReviewFindingsCoreKernels()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* Finding 3A: DoubleToDecimalWide matches PG 18.3 FLT_DIG / DBL_DIG */
	{
		const LogicalType dec20_18 = LogicalType::Decimal(20, 18);
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastFloatToDec, "cast", {LogicalType::Double()}, dec20_18));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.out = MakeStepOperand(1, dec20_18);
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Double())};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		arena.SetDoubleConstant(0, 0.1, false);
		ExprExecutor::Execute(ctx, batch, prog);
		assert(arena.IsConstant(1));
		NumericWideInt expect = WideIntFromInt64(1);
		for (int i = 0; i < 17; ++i)
			expect *= WideIntFromInt64(10);
		assert(arena.ConstantInt128(1) == expect);
	}
	{
		const LogicalType dec10_4 = LogicalType::Decimal(10, 4);
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastFloatToDec, "cast", {LogicalType::Real()}, dec10_4));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.out = MakeStepOperand(1, dec10_4);
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Real())};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		arena.SetFloat32Constant(0, 1.234549f, false);
		ExprExecutor::Execute(ctx, batch, prog);
		assert(arena.IsConstant(1) && arena.ConstantInt64(1) == 12346);
	}

	/* Finding 3B: Explicit NumericTypmod precision check on CastIntToDecFn */
	{
		const LogicalType dec18_0 = LogicalType::Decimal(18, 0);
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastIntToDec, "cast", {LogicalType::Bigint()}, dec18_0,
			KernelBindData::NumericTypmod(18, 0)));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.bind_data = KernelBindData::NumericTypmod(18, 0);
		st.out = MakeStepOperand(1, dec18_0);
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Bigint())};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		arena.SetInt64Constant(0, 999999999999999999LL, false);
		ExprExecutor::Execute(ctx, batch, prog);
		assert(arena.ConstantInt64(1) == 999999999999999999LL);

		for (int64_t bad : {1000000000000000000LL, -1000000000000000000LL})
		{
			bool threw = false;
			arena.SetInt64Constant(0, bad, false);
			try
			{
				ExprExecutor::Execute(ctx, batch, prog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		}
	}

	/* Finding 6: 0x/0o/0b int literals, underscore rules, and target-type error messages */
	{
		auto eval_str_to_int = [&](const char *s, LogicalType dst_t, int64_t &out_v) {
			ExprProgram prog;
			const uint16_t fid = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCastStrToInt, "cast", {LogicalType::Varchar()}, dst_t));
			SerializedExprStep st{};
			st.kind = StepKind::CALL_SCALAR;
			st.func_binding_idx = fid;
			st.out = MakeStepOperand(1, dst_t);
			std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Varchar())};
			prog.AppendStep(st, &args);
			prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
			prog.ResolveBindings();

			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetStringConstant(0, s, static_cast<uint32_t>(std::strlen(s)), false);
			ExprExecutor::Execute(ctx, batch, prog);
			out_v = (dst_t.id == LogicalTypeId::SMALLINT)
				? static_cast<int64_t>(arena.ConstantInt16(1))
				: ((dst_t.id == LogicalTypeId::INTEGER)
					   ? static_cast<int64_t>(arena.ConstantInt32(1))
					   : arena.ConstantInt64(1));
		};

		int64_t v = 0;
		eval_str_to_int("0x10", LogicalType::Integer(), v);
		assert(v == 16);
		eval_str_to_int("-0X_1a_F", LogicalType::Integer(), v);
		assert(v == -0x1af);
		eval_str_to_int("0o20", LogicalType::Integer(), v);
		assert(v == 16);
		eval_str_to_int("0o_7", LogicalType::Integer(), v);
		assert(v == 7);
		eval_str_to_int("0b1010", LogicalType::Integer(), v);
		assert(v == 10);
		eval_str_to_int("0b_101", LogicalType::Integer(), v);
		assert(v == 5);
		eval_str_to_int("-0x8000", LogicalType::Smallint(), v);
		assert(v == -32768);

		auto expect_err = [&](const char *s, LogicalType dst_t, CoreErrorCode code, const char *substr) {
			bool threw = false;
			int64_t dummy = 0;
			try
			{
				eval_str_to_int(s, dst_t, dummy);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == code && std::string(e.what()).find(substr) != std::string::npos);
			}
			assert(threw);
		};

		expect_err("0x8000", LogicalType::Smallint(), CoreErrorCode::NUMERIC_OUT_OF_RANGE, "smallint");
		expect_err("abc", LogicalType::Smallint(), CoreErrorCode::INVALID_TEXT_REPRESENTATION, "smallint");
		expect_err("abc", LogicalType::Bigint(), CoreErrorCode::INVALID_TEXT_REPRESENTATION, "bigint");
		expect_err("abc", LogicalType::Integer(), CoreErrorCode::INVALID_TEXT_REPRESENTATION, "integer");
		for (const char *bad : {"0x", "0x_", "0x__1", "0x1_", "_123", "0o8", "0b2"})
			expect_err(bad, LogicalType::Integer(), CoreErrorCode::INVALID_TEXT_REPRESENTATION, "integer");
	}

	/* Round 2 R2-2 / R2-3: NumericTypmod overflow + Infinity rejection (NaN allowed) */
	{
		const LogicalType dec38_0 = LogicalType::Decimal(38, 0);
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastDecToDec, "cast", {dec38_0}, dec38_0,
			KernelBindData::NumericTypmod(38, 0)));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.bind_data = KernelBindData::NumericTypmod(38, 0);
		st.out = MakeStepOperand(1, dec38_0);
		std::vector<StepOperand> args{MakeStepOperand(0, dec38_0)};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		prog.ResolveBindings();

		const NumericWideInt ok_9e37 = WideIntFromInt64(9) * Pow10WideInt(37);
		const NumericWideInt bad_14e37 = WideIntFromInt64(14) * Pow10WideInt(37);
		auto expect_dec_overflow = [&](NumericWideInt val) {
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetInt128Constant(0, val, false);
			bool threw = false;
			try
			{
				ExprExecutor::Execute(ctx, batch, prog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		};

		{
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetInt128Constant(0, ok_9e37, false);
			ExprExecutor::Execute(ctx, batch, prog);
			assert(arena.ConstantInt128(1) == ok_9e37);
			arena.SetInt128Constant(0, kDecimalNaN, false);
			ExprExecutor::Execute(ctx, batch, prog);
			assert(arena.ConstantInt128(1) == kDecimalNaN);
		}
		expect_dec_overflow(bad_14e37);
		expect_dec_overflow(-bad_14e37);
		expect_dec_overflow(kDecimalInfinity);
		expect_dec_overflow(kDecimalNegInfinity);

		for (NumericWideInt bad_row : {bad_14e37, kDecimalInfinity})
		{
			TestEvalBatchArena arena;
			arena.phys_count = 2;
			EvalBatch batch{2, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			NumericWideInt *src = arena.EnsureInt128Slot(0);
			arena.EnsureValiditySlot(0);
			src[0] = kDecimalNaN;
			src[1] = bad_row;
			bool threw = false;
			try
			{
				ExprExecutor::Execute(ctx, batch, prog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		}
	}

	{
		const LogicalType dec10_2 = LogicalType::Decimal(10, 2);
		ExprProgram fprog;
		const uint16_t fid = fprog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastFloatToDec, "cast", {LogicalType::Double()}, dec10_2,
			KernelBindData::NumericTypmod(10, 2)));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.bind_data = KernelBindData::NumericTypmod(10, 2);
		st.out = MakeStepOperand(1, dec10_2);
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Double())};
		fprog.AppendStep(st, &args);
		fprog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		fprog.ResolveBindings();

		{
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetDoubleConstant(0, std::numeric_limits<double>::quiet_NaN(), false);
			ExprExecutor::Execute(ctx, batch, fprog);
			assert(arena.ConstantInt64(1) == kDecimal64NaN);
		}
		for (double inf_val : {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()})
		{
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetDoubleConstant(0, inf_val, false);
			bool threw = false;
			try
			{
				ExprExecutor::Execute(ctx, batch, fprog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		}
		{
			TestEvalBatchArena arena;
			arena.phys_count = 2;
			EvalBatch batch{2, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			double *src = arena.EnsureDoubleSlot(0);
			arena.EnsureValiditySlot(0);
			src[0] = 1.5;
			src[1] = std::numeric_limits<double>::infinity();
			bool threw = false;
			try
			{
				ExprExecutor::Execute(ctx, batch, fprog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		}
	}

	{
		const LogicalType dec10_2 = LogicalType::Decimal(10, 2);
		ExprProgram sprog;
		const uint16_t fid = sprog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastStrToDec, "cast", {LogicalType::Varchar()}, dec10_2,
			KernelBindData::NumericTypmod(10, 2)));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.bind_data = KernelBindData::NumericTypmod(10, 2);
		st.out = MakeStepOperand(1, dec10_2);
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Varchar())};
		sprog.AppendStep(st, &args);
		sprog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		sprog.ResolveBindings();

		{
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetStringConstant(0, "NaN", 3, false);
			ExprExecutor::Execute(ctx, batch, sprog);
			assert(arena.ConstantInt64(1) == kDecimal64NaN);
		}
		for (const char *bad_inf : {"Infinity", "-Infinity", "-inf"})
		{
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetStringConstant(0, bad_inf, static_cast<uint32_t>(std::strlen(bad_inf)), false);
			bool threw = false;
			try
			{
				ExprExecutor::Execute(ctx, batch, sprog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		}
		{
			TestEvalBatchArena arena;
			arena.phys_count = 2;
			EvalBatch batch{2, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			EvalStringRef *src = arena.EnsureStringSlot(0);
			arena.EnsureValiditySlot(0);
			src[0] = arena.StoreStringBytes("1.5", 3);
			src[1] = arena.StoreStringBytes("Infinity", 8);
			bool threw = false;
			try
			{
				ExprExecutor::Execute(ctx, batch, sprog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		}
		{
			const LogicalType dec_uncon = LogicalType::Decimal(18, 3);
			ExprProgram uprog;
			const uint16_t ufid = uprog.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCastStrToDec, "cast", {LogicalType::Varchar()}, dec_uncon,
				KernelBindData::None()));
			SerializedExprStep ust{};
			ust.kind = StepKind::CALL_SCALAR;
			ust.func_binding_idx = ufid;
			ust.bind_data = KernelBindData::None();
			ust.out = MakeStepOperand(1, dec_uncon);
			std::vector<StepOperand> uargs{MakeStepOperand(0, LogicalType::Varchar())};
			uprog.AppendStep(ust, &uargs);
			uprog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
			uprog.ResolveBindings();

			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetStringConstant(0, "-Infinity", 9, false);
			ExprExecutor::Execute(ctx, batch, uprog);
			assert(arena.ConstantInt64(1) == kDecimal64NegInfinity);
		}
	}
}

void
TestCrossTableOrEnvelopeAndUniqueKeyJoinStats()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	const BoundFunction fn_like = freg.ResolveOverload(
		"like", {LogicalType::Varchar(), LogicalType::Varchar()},
		LogicalType::Boolean(), KernelBindData::None());
	assert(fn_like.IsValid());

	auto make_get = [](size_t tbl_idx, const char *name,
					   std::initializer_list<std::pair<const char *, LogicalType>> cols) {
		auto g = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{tbl_idx},
			static_cast<unsigned int>(1000 + tbl_idx), name);
		size_t i = 0;
		for (const auto &kv : cols)
		{
			g->output_names.emplace_back(kv.first);
			g->output_types.push_back(yaap::ColumnTypeInfo{kv.second});
			g->projected_columns.push_back(yaap::ProjectionIndex{i++});
		}
		return g;
	};
	auto col_ref = [](size_t tbl, size_t col, const char *tname, const char *cname, LogicalType lt) {
		return std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{tbl}, yaap::ProjectionIndex{col}},
			tname, cname, lt);
	};
	auto make_like = [&](std::unique_ptr<yaap::Expression> col, const char *pat) {
		auto fn = std::make_unique<yaap::BoundFunctionExpression>(
			"like", fn_like, LogicalType::Boolean());
		fn->children.push_back(std::move(col));
		fn->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
			yaap::core::Value::Varchar(pat)));
		return fn;
	};

	/* 1. Cross-table OR single-column + multi-column envelope extraction & trailing-escape guard */
	auto build_cross_or_plan = [&](const char *pat2) {
		auto g1 = make_get(1, "t1", {{"a", LogicalType::Integer()}, {"b", LogicalType::Integer()}});
		auto g2 = make_get(2, "t2", {{"k", LogicalType::Integer()}, {"s", LogicalType::Varchar()}});
		auto join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		join->conditions.push_back(yaap::MakeBoundComparison(
			"=", col_ref(1, 0, "t1", "a", LogicalType::Integer()),
			col_ref(2, 0, "t2", "k", LogicalType::Integer())));
		join->children.push_back(std::move(g1));
		join->children.push_back(std::move(g2));

		auto b1 = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::AND);
		b1->children.push_back(yaap::MakeBoundComparison(
			"=", col_ref(1, 0, "t1", "a", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Integer(1, "1"))));
		b1->children.push_back(yaap::MakeBoundComparison(
			">=", col_ref(1, 1, "t1", "b", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Integer(10, "10"))));
		b1->children.push_back(make_like(col_ref(2, 1, "t2", "s", LogicalType::Varchar()), "%x"));

		auto b2 = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::AND);
		b2->children.push_back(yaap::MakeBoundComparison(
			"=", col_ref(1, 0, "t1", "a", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Integer(2, "2"))));
		b2->children.push_back(yaap::MakeBoundComparison(
			">=", col_ref(1, 1, "t1", "b", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Integer(20, "20"))));
		b2->children.push_back(make_like(col_ref(2, 1, "t2", "s", LogicalType::Varchar()), pat2));

		auto disj = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::OR);
		disj->children.push_back(std::move(b1));
		disj->children.push_back(std::move(b2));

		auto filt = std::make_unique<yaap::LogicalFilter>();
		filt->expressions.push_back(std::move(disj));
		filt->children.push_back(std::move(join));
		return filt;
	};

	auto find_get = [](const auto &self, const yaap::LogicalOperator *op, size_t tbl_idx)
		-> const yaap::LogicalGet * {
		if (!op)
			return nullptr;
		if (op->type == yaap::LogicalOperatorType::LOGICAL_GET)
		{
			const auto *g = static_cast<const yaap::LogicalGet *>(op);
			if (g->table_index.index == tbl_idx)
				return g;
		}
		for (const auto &ch : op->children)
		{
			if (const auto *found = self(self, ch.get(), tbl_idx))
				return found;
		}
		return nullptr;
	};

	{
		yaap::PredicatePropagation prop;
		yaap::ScanFilterFolding fold;
		std::unique_ptr<yaap::LogicalOperator> plan = build_cross_or_plan("%y");
		plan = prop.Optimize(std::move(plan));
		plan = fold.Optimize(std::move(plan));

		const auto *g1 = find_get(find_get, plan.get(), 1);
		const auto *g2 = find_get(find_get, plan.get(), 2);
		assert(g1 != nullptr && g2 != nullptr);
		/* t1 gets single-column ORs on both columns (a, b) plus the correlated multi-column OR envelope */
		assert(g1->filters.size() == 3);
		/* t2 gets single-column LIKE OR envelope */
		assert(g2->filters.size() == 1);
	}
	{
		/* Dangling trailing escape in LIKE on t2 must NOT be extracted onto t2 before the join,
		 * while t1's exception-free envelopes remain safe to push down to t1. */
		yaap::PredicatePropagation prop;
		yaap::ScanFilterFolding fold;
		std::unique_ptr<yaap::LogicalOperator> bad_plan = build_cross_or_plan("bad\\");
		bad_plan = prop.Optimize(std::move(bad_plan));
		bad_plan = fold.Optimize(std::move(bad_plan));

		const auto *g1 = find_get(find_get, bad_plan.get(), 1);
		const auto *g2 = find_get(find_get, bad_plan.get(), 2);
		assert(g1 != nullptr && g2 != nullptr);
		assert(g1->filters.size() == 3 && g2->filters.empty());
	}

	/* 2. UniqueKeyInfo propagation, one-sided expr(L)=col_R cardinality & fresh LogicalProjection stats */
	class UniqueKeyStatsProvider final : public yaap::StatsProvider {
	public:
		bool PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out) const override
		{
			auto add_col = [&](size_t idx, const std::string &nm, size_t base_card, size_t ndv) {
				yaap::ColumnStats c{};
				c.binding = yaap::ColumnBinding{get.table_index, yaap::ProjectionIndex{idx}};
				c.base_cardinality = base_card;
				c.base_table_index = get.table_index.index;
				c.SetHasCatalogStats();
				c.distinct.distinct_count = ndv;
				c.base_distinct_count = ndv;
				c.filtered_distinct_count = ndv;
				c.table_name = get.table_name;
				c.column_name = nm;
				out.column_stats[idx] = c;
			};

			if (get.table_index.index == 1) /* su: 10,000 rows, PK(su_suppkey) */
			{
				out.cardinality = 10000;
				add_col(0, "su_suppkey", 10000, 10000);
				add_col(1, "su_nationkey", 10000, 5);
				yaap::CatalogUniqueKey uk;
				uk.columns.push_back(yaap::ProjectionIndex{0});
				uk.domain_cardinality = 10000;
				out.unique_keys.push_back(std::move(uk));
			}
			else if (get.table_index.index == 2) /* st: 10,000,000 rows, composite PK(s_w_id, s_i_id) */
			{
				out.cardinality = 10000000;
				add_col(0, "s_w_id", 10000000, 100);
				add_col(1, "s_i_id", 10000000, 100000);
				yaap::CatalogUniqueKey uk;
				uk.columns.push_back(yaap::ProjectionIndex{0});
				uk.columns.push_back(yaap::ProjectionIndex{1});
				uk.domain_cardinality = 10000000;
				out.unique_keys.push_back(std::move(uk));
			}
			else /* ol / l2: 30,000,000 rows */
			{
				out.cardinality = 30000000;
				add_col(0, "ol_w_id", 30000000, 100);
				add_col(1, "ol_i_id", 30000000, 100000);
			}
			return true;
		}

		double EstimateComparisonSelectivity(
			const yaap::ColumnStats &,
			const yaap::BoundConstantExpression *,
			const std::string &) const override
		{
			return 0.20; /* filters su from 10,000 -> 2,000 */
		}

		double EstimateCombinedSelectivity(
			const yaap::ColumnStats &,
			const std::vector<yaap::ColumnFilterConstraint> &) const override
		{
			return -1.0;
		}
	};

	{
		auto g_su = make_get(1, "su", {{"su_suppkey", LogicalType::Integer()},
									   {"su_nationkey", LogicalType::Integer()}});
		g_su->filters.push_back(yaap::MakeBoundComparison(
			"=", col_ref(1, 1, "su", "su_nationkey", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Integer(1, "1"))));
		auto g_st = make_get(2, "st", {{"s_w_id", LogicalType::Integer()},
									   {"s_i_id", LogicalType::Integer()}});
		auto g_ol = make_get(3, "ol", {{"ol_w_id", LogicalType::Integer()},
									   {"ol_i_id", LogicalType::Integer()}});

		/* Initial bad join order: (ol JOIN st) JOIN su, wrapped in LogicalProjection with stale 99B rows */
		auto j1 = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		j1->conditions.push_back(yaap::MakeBoundComparison(
			"=", col_ref(3, 0, "ol", "ol_w_id", LogicalType::Integer()),
			col_ref(2, 0, "st", "s_w_id", LogicalType::Integer())));
		j1->conditions.push_back(yaap::MakeBoundComparison(
			"=", col_ref(3, 1, "ol", "ol_i_id", LogicalType::Integer()),
			col_ref(2, 1, "st", "s_i_id", LogicalType::Integer())));
		j1->children.push_back(std::move(g_ol));
		j1->children.push_back(std::move(g_st));

		auto j2 = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		auto expr_lhs = yaap::MakeBoundBinaryArith(
			"+", col_ref(2, 0, "st", "s_w_id", LogicalType::Integer()),
			col_ref(2, 1, "st", "s_i_id", LogicalType::Integer()));
		j2->conditions.push_back(yaap::MakeBoundComparison(
			"=", std::move(expr_lhs),
			col_ref(1, 0, "su", "su_suppkey", LogicalType::Integer())));
		j2->children.push_back(std::move(j1));
		j2->children.push_back(std::move(g_su));

		auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{10});
		proj->estimated_cardinality = 99999999999ULL; /* stale pre-rewrite estimate */
		proj->output_names = {"ol_w_id"};
		proj->expressions.push_back(col_ref(3, 0, "ol", "ol_w_id", LogicalType::Integer()));
		proj->children.push_back(std::move(j2));

		UniqueKeyStatsProvider stats;
		yaap::LogicalOptimizer opt(&stats);
		auto optimized = opt.Optimize(std::move(proj));
		assert(optimized != nullptr);
		/* su(2,000 / 10,000) x st(10M) -> 2,000,000; x ol(30M) on preserved composite PK(10M) -> 6,000,000 */
		assert(optimized->estimated_cardinality >= 5500000 &&
			   optimized->estimated_cardinality <= 6500000);
	}
}

void
TestReviewFixesPass0FusionAndNonThrowing()
{
	auto col_ref = [](size_t tbl, size_t col, const char *tname, const char *cname, LogicalType lt) {
		return std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{tbl}, yaap::ProjectionIndex{col}},
			tname, cname, lt);
	};

	/* 1. Shared core::IsGuaranteedNonThrowingExpr & core::IsFusionSafeAggregateExpr */
	{
		auto cmp_eq = yaap::MakeBoundComparison(
			"=",
			col_ref(1, 0, "t", "a", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7")));
		assert(IsGuaranteedNonThrowingExpr(cmp_eq.get(), false, false));

		auto *fn_eq = static_cast<yaap::BoundFunctionExpression *>(cmp_eq.get());
		fn_eq->winref = 1;
		assert(!IsGuaranteedNonThrowingExpr(cmp_eq.get(), /*allow_window_ref=*/false, false));
		assert(IsGuaranteedNonThrowingExpr(cmp_eq.get(), /*allow_window_ref=*/true, false));
		fn_eq->winref = 0;

		BoundFunction dec_cast_fn{};
		dec_cast_fn.provider = FunctionProviderKind::NATIVE;
		dec_cast_fn.native_kernel_id = NativeKernelId::kCastDecToDec;
		dec_cast_fn.kernel_hash = 0x1234ULL;
		dec_cast_fn.bind_data = KernelBindData::NumericTypmod(12, 4);
		auto wide_cast = std::make_unique<yaap::BoundCastExpression>(
			col_ref(1, 1, "t", "d", LogicalType::Decimal(7, 2)),
			LogicalType::Decimal(18, 4),
			dec_cast_fn);
		assert(IsGuaranteedNonThrowingExpr(wide_cast.get(), false, false));

		dec_cast_fn.bind_data = KernelBindData::NumericTypmod(6, 4); /* integer digits 2 < src 5 */
		auto narrow_cast = std::make_unique<yaap::BoundCastExpression>(
			col_ref(1, 1, "t", "d", LogicalType::Decimal(7, 2)),
			LogicalType::Decimal(18, 4),
			dec_cast_fn);
		assert(!IsGuaranteedNonThrowingExpr(narrow_cast.get(), false, false));

		auto sum_i16_agg = AggregateRegistry::Instance().Resolve(
			"sum", {LogicalType::Smallint()}, false, LogicalType::Bigint());
		auto sum_i16_expr = std::make_unique<yaap::BoundAggregateExpression>(
			"sum", sum_i16_agg, false, LogicalType::Bigint());
		sum_i16_expr->children.push_back(col_ref(1, 0, "t", "s", LogicalType::Smallint()));
		assert(!IsGuaranteedNonThrowingExpr(sum_i16_expr.get(), false, /*allow_single_table_i16_sum_i64=*/false));
		assert(IsFusionSafeAggregateExpr(sum_i16_expr.get()));

		auto sum_d38_agg = AggregateRegistry::Instance().Resolve(
			"sum", {LogicalType::Decimal(38, 0)}, false, LogicalType::Decimal(38, 0));
		auto sum_d38_expr = std::make_unique<yaap::BoundAggregateExpression>(
			"sum", sum_d38_agg, false, LogicalType::Decimal(38, 0));
		sum_d38_expr->children.push_back(col_ref(1, 1, "t", "d38", LogicalType::Decimal(38, 0)));
		assert(!IsGuaranteedNonThrowingExpr(sum_d38_expr.get(), true, false));
		assert(!IsFusionSafeAggregateExpr(sum_d38_expr.get()));
	}

	auto make_sales_get = [](size_t tidx) {
		auto g = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{tidx}, 2001U, "sales");
		g->SetBaseCardinality(100000);
		g->output_names = {"tag", "qty", "price"};
		g->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()},
		};
		g->projected_columns = {
			yaap::ProjectionIndex{0},
			yaap::ProjectionIndex{1},
			yaap::ProjectionIndex{2},
		};
		return g;
	};

	auto count_sales_gets = [](const auto &self,
							   const yaap::LogicalOperator *op,
							   size_t &total_sales_gets,
							   size_t &gets_with_or) -> void {
		if (!op)
			return;
		if (op->type == yaap::LogicalOperatorType::LOGICAL_GET)
		{
			const auto *g = static_cast<const yaap::LogicalGet *>(op);
			if (g->relid == 2001U)
			{
				++total_sales_gets;
				for (const auto &f : g->filters)
				{
					if (f && f->type == yaap::ExpressionType::BOUND_CONJUNCTION &&
						static_cast<const yaap::BoundConjunctionExpression *>(f.get())->conjunction_kind ==
							yaap::ConjunctionKind::OR)
					{
						++gets_with_or;
						break;
					}
				}
			}
		}
		for (const auto &ch : op->children)
			self(self, ch.get(), total_sales_gets, gets_with_or);
	};

	const auto cnt_star_fn = AggregateRegistry::Instance().Resolve(
		"count", {}, true, LogicalType::Bigint());

	/* 2. Pass 0 JOIN_SINGLE chunking: 20 multi-column distinct filters -> 2 chunks (16 + 4), both with OR pushdown;
	 *    17 multi-column distinct filters -> 2 rebalanced chunks (15 + 2), zero stranded scans, both with OR pushdown. */
	for (const size_t num_branches : {20UL, 17UL})
	{
		size_t next_ti = 1;
		auto base = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{next_ti++}, 3001U, "reason");
		base->SetBaseCardinality(1);
		base->output_names = {"r_sk"};
		base->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		base->projected_columns = {yaap::ProjectionIndex{0}};

		std::unique_ptr<yaap::LogicalOperator> spine = std::move(base);
		std::vector<yaap::ColumnBinding> agg_out_bindings;
		for (size_t k = 1; k <= num_branches; ++k)
		{
			const size_t g_ti = next_ti++;
			auto g = make_sales_get(g_ti);
			g->filters.push_back(yaap::MakeBoundComparison(
				"=",
				col_ref(g_ti, 0, "sales", "tag", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1"))));
			g->filters.push_back(yaap::MakeBoundComparison(
				"=",
				col_ref(g_ti, 1, "sales", "qty", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(
					Value::Integer(static_cast<int32_t>(k), std::to_string(k)))));
			g->filters.push_back(yaap::MakeBoundComparison(
				">=",
				col_ref(g_ti, 2, "sales", "price", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(
					Value::Integer(static_cast<int32_t>(k * 10), std::to_string(k * 10)))));

			const size_t grp_ti = next_ti++;
			const size_t agg_ti = next_ti++;
			auto agg = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{grp_ti}, yaap::TableIndex{agg_ti});
			agg->estimated_cardinality = 1;
			agg->aggregate_names.push_back("cnt");
			agg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
				"count", cnt_star_fn, false, LogicalType::Bigint()));
			agg->children.push_back(std::move(g));
			agg_out_bindings.push_back(
				yaap::ColumnBinding{yaap::TableIndex{agg_ti}, yaap::ProjectionIndex{0}});

			auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
			sj->estimated_cardinality = 1;
			sj->children.push_back(std::move(spine));
			sj->children.push_back(std::move(agg));
			spine = std::move(sj);
		}

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{next_ti++});
		top_proj->estimated_cardinality = 1;
		for (size_t i = 0; i < agg_out_bindings.size(); ++i)
		{
			top_proj->output_names.push_back("c" + std::to_string(i + 1));
			top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				agg_out_bindings[i], "agg", "cnt", LogicalType::Bigint()));
		}
		top_proj->children.push_back(std::move(spine));

		yaap::ScalarAggregateFusion fusion;
		auto out = fusion.Optimize(std::move(top_proj));
		assert(out != nullptr);
		size_t sales_gets = 0;
		size_t sales_gets_with_or = 0;
		count_sales_gets(count_sales_gets, out.get(), sales_gets, sales_gets_with_or);
		assert(sales_gets == 2);
		assert(sales_gets_with_or == 2);
	}

	/* 3. Pass 0 LOGICAL_CROSS_PRODUCT same-column equality fast allowance:
	 *    20 branches differing only on `qty = k` fuse into 1 single LogicalGet with 20-way OR pushdown! */
	{
		size_t next_ti = 1;
		std::unique_ptr<yaap::LogicalOperator> cp_tree;
		std::vector<yaap::ColumnBinding> agg_out_bindings;
		for (size_t k = 1; k <= 20; ++k)
		{
			const size_t g_ti = next_ti++;
			auto g = make_sales_get(g_ti);
			g->filters.push_back(yaap::MakeBoundComparison(
				"=",
				col_ref(g_ti, 0, "sales", "tag", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1"))));
			g->filters.push_back(yaap::MakeBoundComparison(
				"=",
				col_ref(g_ti, 1, "sales", "qty", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(
					Value::Integer(static_cast<int32_t>(k), std::to_string(k)))));

			const size_t grp_ti = next_ti++;
			const size_t agg_ti = next_ti++;
			auto agg = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{grp_ti}, yaap::TableIndex{agg_ti});
			agg->estimated_cardinality = 1;
			agg->aggregate_names.push_back("cnt");
			agg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
				"count", cnt_star_fn, false, LogicalType::Bigint()));
			agg->children.push_back(std::move(g));
			agg_out_bindings.push_back(
				yaap::ColumnBinding{yaap::TableIndex{agg_ti}, yaap::ProjectionIndex{0}});

			if (!cp_tree)
			{
				cp_tree = std::move(agg);
			}
			else
			{
				auto cp = std::make_unique<yaap::LogicalCrossProduct>();
				cp->estimated_cardinality = 1;
				cp->children.push_back(std::move(cp_tree));
				cp->children.push_back(std::move(agg));
				cp_tree = std::move(cp);
			}
		}

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{next_ti++});
		top_proj->estimated_cardinality = 1;
		for (size_t i = 0; i < agg_out_bindings.size(); ++i)
		{
			top_proj->output_names.push_back("c" + std::to_string(i + 1));
			top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				agg_out_bindings[i], "agg", "cnt", LogicalType::Bigint()));
		}
		top_proj->children.push_back(std::move(cp_tree));

		yaap::ScalarAggregateFusion fusion;
		auto out = fusion.Optimize(std::move(top_proj));
		assert(out != nullptr);
		size_t sales_gets = 0;
		size_t sales_gets_with_or = 0;
		count_sales_gets(count_sales_gets, out.get(), sales_gets, sales_gets_with_or);
		assert(sales_gets == 1);
		assert(sales_gets_with_or == 1);
	}

	/* 4. CSE signature distinction for BoundFunctionExpression::filter_expr */
	{
		auto make_filtered_fn_branch = [&](size_t g_ti, size_t p_ti, int32_t fval) {
			auto g = make_sales_get(g_ti);
			auto fn = yaap::MakeBoundComparison(
				"=",
				col_ref(g_ti, 0, "sales", "tag", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
			static_cast<yaap::BoundFunctionExpression *>(fn.get())->filter_expr =
				yaap::MakeBoundComparison(
					"=",
					col_ref(g_ti, 1, "sales", "qty", LogicalType::Integer()),
					std::make_unique<yaap::BoundConstantExpression>(
						Value::Integer(fval, std::to_string(fval))));
			auto p = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{p_ti});
			p->estimated_cardinality = 100000;
			p->output_names = {"k", "flag"};
			p->expressions.push_back(col_ref(g_ti, 0, "sales", "tag", LogicalType::Integer()));
			p->expressions.push_back(std::move(fn));
			p->children.push_back(std::move(g));
			return p;
		};

		auto left = make_filtered_fn_branch(1, 2, 10);
		auto right = make_filtered_fn_branch(3, 4, 20);
		auto join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		join->estimated_cardinality = 100000;
		join->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			col_ref(2, 0, "p1", "k", LogicalType::Integer()),
			col_ref(4, 0, "p2", "k", LogicalType::Integer())));
		join->children.push_back(std::move(left));
		join->children.push_back(std::move(right));

		yaap::CommonSubplanElimination cse;
		auto out = cse.Optimize(std::move(join));
		assert(out != nullptr);
		assert(out->type != yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);
	}

	/* 5. Second-pass review fixes:
	 *    - JOIN_SINGLE base slot (slot 0) fuses with right branch (`FROM (SELECT agg...)` + `SELECT (SELECT agg...)`)
	 *    - LOGICAL_LIMIT expression referencing a fused branch output is collected & rewritten cleanly
	 *    - Bare positional CROSS_PRODUCT root (without top LogicalProjection) is NOT rewritten in a schema-altering way */
	{
		/* 5a. JOIN_SINGLE base + 1 right branch + LOGICAL_LIMIT referencing right branch */
		auto g_base = make_sales_get(1);
		g_base->filters.push_back(yaap::MakeBoundComparison(
			"=",
			col_ref(1, 1, "sales", "qty", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1"))));
		auto agg_base = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{2}, yaap::TableIndex{3});
		agg_base->estimated_cardinality = 1;
		agg_base->aggregate_names.push_back("c1");
		agg_base->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
			"count", cnt_star_fn, false, LogicalType::Bigint()));
		agg_base->children.push_back(std::move(g_base));

		auto g_right = make_sales_get(4);
		g_right->filters.push_back(yaap::MakeBoundComparison(
			"=",
			col_ref(4, 1, "sales", "qty", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(2, "2"))));
		auto agg_right = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{5}, yaap::TableIndex{6});
		agg_right->estimated_cardinality = 1;
		agg_right->aggregate_names.push_back("c2");
		agg_right->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
			"count", cnt_star_fn, false, LogicalType::Bigint()));
		agg_right->children.push_back(std::move(g_right));

		auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		sj->estimated_cardinality = 1;
		sj->children.push_back(std::move(agg_base));
		sj->children.push_back(std::move(agg_right));

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{7});
		top_proj->estimated_cardinality = 1;
		top_proj->output_names = {"c1"};
		top_proj->expressions.push_back(col_ref(3, 0, "agg", "c1", LogicalType::Bigint()));
		top_proj->children.push_back(std::move(sj));

		/* Only LOGICAL_LIMIT references agg_right (table 6, col 0)! */
		auto lim = std::make_unique<yaap::LogicalLimit>();
		lim->limit_count = col_ref(6, 0, "agg", "c2", LogicalType::Bigint());
		lim->estimated_cardinality = 1;
		lim->children.push_back(std::move(top_proj));

		yaap::ScalarAggregateFusion fusion;
		auto out = fusion.Optimize(std::move(lim));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_LIMIT);
		size_t sales_gets = 0;
		size_t sales_gets_with_or = 0;
		count_sales_gets(count_sales_gets, out.get(), sales_gets, sales_gets_with_or);
		assert(sales_gets == 1);
		assert(sales_gets_with_or == 1);
		const auto *out_lim = static_cast<const yaap::LogicalLimit *>(out.get());
		assert(out_lim->limit_count != nullptr &&
			   out_lim->limit_count->type == yaap::ExpressionType::BOUND_COLUMN_REF);
		const auto *lim_cr = static_cast<const yaap::BoundColumnRefExpression *>(out_lim->limit_count.get());
		/* Rewritten away from old table 6 onto the fused aggregate! */
		assert(lim_cr->binding.table_index.index != 6);

		/* 5b. Bare positional CROSS_PRODUCT directly under LOGICAL_SET_OPERATION without LogicalProjection is preserved */
		auto g_a = make_sales_get(10);
		g_a->filters.push_back(yaap::MakeBoundComparison(
			"=",
			col_ref(10, 1, "sales", "qty", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1"))));
		auto agg_a = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{11}, yaap::TableIndex{12});
		agg_a->estimated_cardinality = 1;
		agg_a->aggregate_names.push_back("ca");
		agg_a->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
			"count", cnt_star_fn, false, LogicalType::Bigint()));
		agg_a->children.push_back(std::move(g_a));

		auto g_b = make_sales_get(13);
		g_b->filters.push_back(yaap::MakeBoundComparison(
			"=",
			col_ref(13, 1, "sales", "qty", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(2, "2"))));
		auto agg_b = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{14}, yaap::TableIndex{15});
		agg_b->estimated_cardinality = 1;
		agg_b->aggregate_names.push_back("cb");
		agg_b->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
			"count", cnt_star_fn, false, LogicalType::Bigint()));
		agg_b->children.push_back(std::move(g_b));

		auto bare_cp = std::make_unique<yaap::LogicalCrossProduct>();
		bare_cp->estimated_cardinality = 1;
		bare_cp->children.push_back(std::move(agg_a));
		bare_cp->children.push_back(std::move(agg_b));

		auto ord = std::make_unique<yaap::LogicalOrder>();
		ord->orders.push_back(yaap::OrderByNode{col_ref(12, 0, "agg", "ca", LogicalType::Bigint()), true, false});
		ord->children.push_back(std::move(bare_cp));

		auto out_pos = fusion.Optimize(std::move(ord));
		assert(out_pos != nullptr);
		assert(out_pos->children.size() == 1 &&
			   out_pos->children[0]->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
	}
}

void
TestSlicedPerRowScratchReuseAndSelect()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	auto make_col = [](size_t tbl, size_t col, LogicalType lt) {
		return std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{tbl}, yaap::ProjectionIndex{col}},
			"t",
			"c",
			lt);
	};

	std::vector<ExprInputColumn> inputs;
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
		true, true, 0, PhysicalType::INT32, LogicalType::Integer()});
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
		true, true, 1, PhysicalType::INT32, LogicalType::Integer()});
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{2}},
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{2}},
		true, true, 2, PhysicalType::INT32, LogicalType::Integer()});
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{3}},
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{3}},
		true, true, 3, PhysicalType::STRING, LogicalType::Varchar()});

	/* 1. Compiled CASE under per-row slicing (2 throwing divisions):
	 *    - Row 0 produces NULL (sets acc_has_null = true)
	 *    - Rows 1..3 produce >12B heap strings allocated into scratch slots via kStrConcat,
	 *      verifying cross-row scratch type reuse (INT32 <-> STRING), acc_col.SetValid(r),
	 *      and deep heap string survival after scratch PrepareForReuse(). */
	{
		auto case_expr = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Varchar());
		auto div1 = yaap::MakeBoundBinaryArith(
			"/", make_col(1, 0, LogicalType::Integer()), make_col(1, 1, LogicalType::Integer()));
		auto when1 = yaap::MakeBoundComparison(
			"=", std::move(div1),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));
		case_expr->case_checks.push_back(yaap::CaseCheck{
			std::move(when1),
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Varchar()))});

		auto div2 = yaap::MakeBoundBinaryArith(
			"/", make_col(1, 0, LogicalType::Integer()), make_col(1, 2, LogicalType::Integer()));
		auto when2 = yaap::MakeBoundComparison(
			">=", std::move(div2),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(5, "5")));
		auto concat_then = std::make_unique<yaap::BoundFunctionExpression>(
			"concat",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kStrConcat, "concat",
				{LogicalType::Varchar(), LogicalType::Varchar()}, LogicalType::Varchar()),
			LogicalType::Varchar());
		concat_then->children.push_back(make_col(1, 3, LogicalType::Varchar()));
		concat_then->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
			Value::Varchar("_then_branch_long_suffix")));
		case_expr->case_checks.push_back(yaap::CaseCheck{std::move(when2), std::move(concat_then)});

		auto concat_else = std::make_unique<yaap::BoundFunctionExpression>(
			"concat",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kStrConcat, "concat",
				{LogicalType::Varchar(), LogicalType::Varchar()}, LogicalType::Varchar()),
			LogicalType::Varchar());
		concat_else->children.push_back(make_col(1, 3, LogicalType::Varchar()));
		concat_else->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
			Value::Varchar("_else_branch_long_suffix")));
		case_expr->else_expr = std::move(concat_else);

		ExprProgram prog;
		uint16_t next_out = 4;
		ExprCompileResult res{};
		assert(CompileExpr(case_expr.get(), prog, next_out, inputs, nullptr, res));
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 4;
		EvalBatch batch{4, false, nullptr, 0, &arena};
		MaskFramePool mask_pool;
		EvalCtx ctx{};
		ctx.mask_frame_pool = &mask_pool;

		int32_t *c0 = arena.EnsureInt32Slot(0);
		int32_t *c1 = arena.EnsureInt32Slot(1);
		int32_t *c2 = arena.EnsureInt32Slot(2);
		EvalStringRef *c3 = arena.EnsureStringSlot(3);
		arena.EnsureValiditySlot(0)->set_all_valid();
		arena.EnsureValiditySlot(1)->set_all_valid();
		arena.EnsureValiditySlot(2)->set_all_valid();
		arena.EnsureValiditySlot(3)->set_all_valid();

		/* Row 0: 1 / 2 == 0 -> NULL (div2 denominator c2[0]=0 is short-circuited!) */
		c0[0] = 1;  c1[0] = 2; c2[0] = 0; c3[0] = arena.StoreStringBytes("row0_prefix", 11);
		/* Row 1: 10 / 2 == 5 (!=0), 10 / 2 == 5 (>=5) -> THEN heap string (>12B) */
		c0[1] = 10; c1[1] = 2; c2[1] = 2; c3[1] = arena.StoreStringBytes("row1_prefix", 11);
		/* Row 2: 6 / 2 == 3 (!=0), 6 / 2 == 3 (<5) -> ELSE heap string (>12B) */
		c0[2] = 6;  c1[2] = 2; c2[2] = 2; c3[2] = arena.StoreStringBytes("row2_prefix", 11);
		/* Row 3: 12 / 2 == 6 (!=0), 12 / 2 == 6 (>=5) -> THEN heap string (>12B) */
		c0[3] = 12; c1[3] = 2; c2[3] = 2; c3[3] = arena.StoreStringBytes("row3_prefix", 11);

		ExprExecutor::Execute(ctx, batch, prog);
		assert(SlotIsNull(arena, static_cast<uint8_t>(res.slot), 0));
		assert(!SlotIsNull(arena, static_cast<uint8_t>(res.slot), 1));
		assert(ReadStr(arena, batch, static_cast<uint8_t>(res.slot), 1) ==
			   "row1_prefix_then_branch_long_suffix");
		assert(!SlotIsNull(arena, static_cast<uint8_t>(res.slot), 2));
		assert(ReadStr(arena, batch, static_cast<uint8_t>(res.slot), 2) ==
			   "row2_prefix_else_branch_long_suffix");
		assert(!SlotIsNull(arena, static_cast<uint8_t>(res.slot), 3));
		assert(ReadStr(arena, batch, static_cast<uint8_t>(res.slot), 3) ==
			   "row3_prefix_then_branch_long_suffix");
	}

	/* 2. External input-slot clobber protection + shared scratch type switch (INT32 -> STRING) */
	{
		ExprProgram prog;
		const uint16_t fid_div = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer()));
		const uint16_t s_scratch = MakeExprScratchSlot(0);

		/* Step 0: scratch0 (INT32) = slot0 / slot1 */
		SerializedExprStep st0{};
		st0.kind = StepKind::CALL_SCALAR;
		st0.func_binding_idx = fid_div;
		st0.out = MakeStepOperand(s_scratch, LogicalType::Integer());
		std::vector<StepOperand> a0{
			MakeStepOperand(0, LogicalType::Integer()),
			MakeStepOperand(1, LogicalType::Integer())};
		prog.AppendStep(st0, &a0);

		/* Step 1: slot0 (clobbers external input slot 0!) = scratch0 / slot1 */
		SerializedExprStep st1{};
		st1.kind = StepKind::CALL_SCALAR;
		st1.func_binding_idx = fid_div;
		st1.out = MakeStepOperand(0, LogicalType::Integer());
		std::vector<StepOperand> a1{
			MakeStepOperand(s_scratch, LogicalType::Integer()),
			MakeStepOperand(1, LogicalType::Integer())};
		prog.AppendStep(st1, &a1);

		prog.exprs.push_back(BoundExprDesc{0, 2, 0, 0, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		int32_t *s0 = arena.EnsureInt32Slot(0);
		int32_t *s1 = arena.EnsureInt32Slot(1);
		arena.EnsureValiditySlot(0)->set_all_valid();
		arena.EnsureValiditySlot(1)->set_all_valid();
		s0[0] = 40; s1[0] = 2; /* 40 / 2 / 2 = 10 */
		s0[1] = 90; s1[1] = 3; /* 90 / 3 / 3 = 10 */
		s0[2] = 64; s1[2] = 4; /* 64 / 4 / 4 = 4 */

		ExprExecutor::Execute(ctx, batch, prog);
		const int32_t *out0 = arena.TryInt32Slot(0);
		assert(out0[0] == 10 && out0[1] == 10 && out0[2] == 4);
	}

	/* 3. ExprExecutor::Select with RangeMayNeedPerRowSlicing:
	 *    Filter `(c0 / c2) / c1 > 3` has select_fn != nullptr on `>` and 2 throwing divisions. */
	{
		auto div_inner = yaap::MakeBoundBinaryArith(
			"/", make_col(1, 0, LogicalType::Integer()), make_col(1, 2, LogicalType::Integer()));
		auto div_outer = yaap::MakeBoundBinaryArith(
			"/", std::move(div_inner), make_col(1, 1, LogicalType::Integer()));
		auto cmp_gt = yaap::MakeBoundComparison(
			">", std::move(div_outer),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(3, "3")));

		std::vector<yaap::Expression *> filters{cmp_gt.get()};
		ExprProgram fprog;
		assert(CompileFilterProgram(filters, inputs, fprog));
		fprog.ResolveBindings();

		/* 3a. Vectorized batch evaluation raises a real arithmetic error when the batch
		 *     contains both a division-by-zero (row 0, outer step) and an overflow
		 *     (row 1, inner step); step-level vector execution catches inner overflow first. */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 2;
			EvalBatch batch{2, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			int32_t *c0 = arena.EnsureInt32Slot(0);
			int32_t *c1 = arena.EnsureInt32Slot(1);
			int32_t *c2 = arena.EnsureInt32Slot(2);
			arena.EnsureValiditySlot(0)->set_all_valid();
			arena.EnsureValiditySlot(1)->set_all_valid();
			arena.EnsureValiditySlot(2)->set_all_valid();

			c0[0] = 10; c2[0] = 2;  c1[0] = 0; /* inner=5, outer=5/0 -> DIVISION_BY_ZERO */
			c0[1] = std::numeric_limits<int32_t>::min();
			c2[1] = -1; c1[1] = 1; /* inner=INT32_MIN/-1 -> NUMERIC_OUT_OF_RANGE */

			uint16_t sel[4]{};
			bool caught_arith_error = false;
			try
			{
				(void) ExprExecutor::Select(ctx, batch, fprog, sel);
			}
			catch (const CoreEvalError &e)
			{
				caught_arith_error = (e.code() == CoreErrorCode::DIVISION_BY_ZERO ||
									  e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE);
			}
			assert(caught_arith_error);
		}

		/* 3b. Non-throwing rows + NULL row select accurately */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 4;
			EvalBatch batch{4, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			int32_t *c0 = arena.EnsureInt32Slot(0);
			int32_t *c1 = arena.EnsureInt32Slot(1);
			int32_t *c2 = arena.EnsureInt32Slot(2);
			auto *v0 = arena.EnsureValiditySlot(0);
			v0->set_all_valid();
			arena.EnsureValiditySlot(1)->set_all_valid();
			arena.EnsureValiditySlot(2)->set_all_valid();

			c0[0] = 10; c2[0] = 2; c1[0] = 1; /* 5 > 3 -> match */
			c0[1] = 4;  c2[1] = 2; c1[1] = 1; /* 2 > 3 -> false */
			c0[2] = 99; c2[2] = 1; c1[2] = 1; v0->set_null(2); /* NULL -> false */
			c0[3] = 20; c2[3] = 2; c1[3] = 2; /* 5 > 3 -> match */

			uint16_t sel[4]{};
			const uint16_t got = ExprExecutor::Select(ctx, batch, fprog, sel);
			assert(got == 2 && sel[0] == 0 && sel[1] == 3);
		}
	}

	/* 4. Embedded NUL parity in ILIKE / lower / upper (matching PG str_tolower/asc_tolower) */
	{
		assert(!kernels::MatchSqlLikePattern("\0", 1, "", 0, /*case_insensitive=*/false));
		assert(kernels::MatchSqlLikePattern("\0", 1, "", 0, /*case_insensitive=*/true));
		assert(kernels::MatchSqlLikePattern("A\0B", 3, "a", 1, /*case_insensitive=*/true));
		assert(kernels::MatchSqlLikePattern("a", 1, "A\0B", 3, /*case_insensitive=*/true));

		ExprProgram lprog;
		const uint16_t fl = lprog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrLower, "lower", {LogicalType::Varchar()}, LogicalType::Varchar()));
		SerializedExprStep sl{};
		sl.kind = StepKind::CALL_SCALAR;
		sl.func_binding_idx = fl;
		sl.out = MakeStepOperand(1, LogicalType::Varchar());
		std::vector<StepOperand> al{MakeStepOperand(0, LogicalType::Varchar())};
		lprog.AppendStep(sl, &al);
		lprog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		lprog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 2;
		EvalBatch batch{2, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		EvalStringRef *s0 = arena.EnsureStringSlot(0);
		arena.EnsureValiditySlot(0)->set_all_valid();
		s0[0] = arena.StoreStringBytes("\0", 1);
		s0[1] = arena.StoreStringBytes("Ab\0Cd", 5);
		ExprExecutor::Execute(ctx, batch, lprog);
		assert(ReadStr(arena, batch, 1, 0).empty());
		assert(ReadStr(arena, batch, 1, 1) == "ab");
	}
}

void
TestArchAuditRemediationInvariants()
{
	/* 1. CanonicalizeExpr distinguishes HOST_ADAPTER payloads and LogicalType traits */
	{
		LogicalType vc_c = LogicalType::Varchar(/*coll_tag=*/100, kCapByteHashEq);
		LogicalType vc_icu = LogicalType::Varchar(/*coll_tag=*/12345, /*caps=*/0);
		LogicalType bpchar_c = vc_c;
		bpchar_c.flags |= kFlagTrimSpaces;
		assert(vc_c == vc_icu && !vc_c.ExactEquals(vc_icu));
		assert(vc_c.ExactToString() != vc_icu.ExactToString());
		assert(vc_c.ExactToString() != bpchar_c.ExactToString());

		std::map<size_t, size_t> canon_map{{1, 0}};
		auto col_c = std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}, "t", "s", vc_c);
		auto col_icu = std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}, "t", "s", vc_icu);
		bool ok1 = true, ok2 = true;
		assert(yaap::CanonicalizeExpr(col_c.get(), canon_map, ok1) !=
			   yaap::CanonicalizeExpr(col_icu.get(), canon_map, ok2));
		assert(ok1 && ok2);

		BoundFunction host1;
		host1.provider = FunctionProviderKind::HOST_ADAPTER;
		host1.host_payload = {0x01, 0x02, 0x03, 0x04};
		host1.properties.deterministic = true;

		BoundFunction host2 = host1;
		host2.host_payload = {0x01, 0x02, 0x03, 0x99};

		auto fn1 = std::make_unique<yaap::BoundFunctionExpression>("udf", host1, vc_c);
		fn1->children.push_back(col_c->Copy());
		auto fn2 = std::make_unique<yaap::BoundFunctionExpression>("udf", host2, vc_c);
		fn2->children.push_back(col_c->Copy());

		ok1 = true;
		ok2 = true;
		const std::string k1 = yaap::CanonicalizeExpr(fn1.get(), canon_map, ok1);
		const std::string k2 = yaap::CanonicalizeExpr(fn2.get(), canon_map, ok2);
		assert(ok1 && ok2 && k1 != k2);
	}

	/* 2. Equality constant derivation rejects HOST_ADAPTER / cross-collation / BPCHAR mismatch */
	{
		LogicalType vc_c = LogicalType::Varchar(/*coll_tag=*/100, kCapByteHashEq);
		LogicalType vc_casefold = LogicalType::Varchar(/*coll_tag=*/9999, /*caps=*/0);
		LogicalType bpchar_c = vc_c;
		bpchar_c.flags |= kFlagTrimSpaces;

		BoundFunction host_eq;
		host_eq.provider = FunctionProviderKind::HOST_ADAPTER;
		host_eq.host_payload = {0x10, 0x20};
		host_eq.properties.deterministic = true;

		auto host_eq_expr = std::make_unique<yaap::BoundFunctionExpression>(
			"=", host_eq, LogicalType::Boolean());
		host_eq_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}, "t", "s", vc_casefold));
		host_eq_expr->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
			Value::Varchar("abc")));
		host_eq_expr->children[1]->return_type = vc_casefold;
		assert(!yaap::CanPropagateNativeEquality(host_eq_expr.get()));

		auto get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 1000, "t");
		get->filters.push_back(host_eq_expr->Copy());
		std::map<yaap::BindingKey, const yaap::BoundConstantExpression *> known;
		yaap::CollectKnownOutputConstants(get.get(), known);
		assert(known.empty());

		/* Cross-collation / BPCHAR-vs-VARCHAR join equality must not derive RHS filter */
		auto c_lit = std::make_unique<yaap::BoundConstantExpression>(Value::Varchar("abc"));
		c_lit->return_type = vc_c;
		std::map<yaap::BindingKey, const yaap::BoundConstantExpression *> left_consts{
			{{1, 0}, c_lit.get()}};
		std::set<size_t> right_tables{2};

		auto join_eq_mismatch = std::make_unique<yaap::BoundFunctionExpression>("=");
		join_eq_mismatch->return_type = LogicalType::Boolean();
		join_eq_mismatch->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}, "t1", "s", vc_c));
		join_eq_mismatch->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}}, "t2", "s", bpchar_c));
		assert(yaap::TryDeriveRightFilterFromLeftConstant(
				   join_eq_mismatch.get(), left_consts, right_tables, nullptr) == nullptr);

		auto join_eq_exact = std::make_unique<yaap::BoundFunctionExpression>("=");
		join_eq_exact->return_type = LogicalType::Boolean();
		join_eq_exact->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}, "t1", "s", vc_c));
		join_eq_exact->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}}, "t2", "s", vc_c));
		assert(yaap::TryDeriveRightFilterFromLeftConstant(
				   join_eq_exact.get(), left_consts, right_tables, nullptr) != nullptr);
	}

	/* 3. decimal_special nested ScopedAttach + CaptureState/RestoreState + EvalCtx preservation */
	{
		decimal_special::Detach();
		assert(!decimal_special::IsAttached());

		uint32_t outer_flag = 0;
		uint32_t inner_flag = 0;
		{
			decimal_special::ScopedAttach outer_scope(&outer_flag);
			assert(decimal_special::IsAttached());
			decimal_special::Note();
			assert(decimal_special::Seen());
			assert(outer_flag == 1u);

			const auto saved = decimal_special::CaptureState();
			{
				decimal_special::ScopedAttach inner_scope(&inner_flag);
				assert(decimal_special::IsAttached());
				assert(!decimal_special::Seen()); /* inner query starts clean */
				decimal_special::RestoreState(saved); /* simulate PG_CATCH restore */
				assert(decimal_special::Seen());
				assert(inner_flag == 0u);
			}
			decimal_special::RestoreState(saved);
			assert(decimal_special::IsAttached());
			assert(decimal_special::Seen());
		}
		assert(!decimal_special::IsAttached());

		/* ExprExecutor::Execute reads decimal_special::Seen() at entry (keeping finite
		 * fast path active when false) and monotonically ORs after host_fn calls */
		struct DetachingNoopHostFn final : public HostScalarFunction {
			DetachingNoopHostFn() : HostScalarFunction(FunctionProperties{}) {}
			void Execute(EvalCtx &, EvalBatch &b, const SerializedExprStep &st,
						 const ExprProgram &) const override
			{
				/* Simulate a misbehaving host callback clearing thread flag mid-program */
				decimal_special::Detach();
				int32_t *dst = b.arena->EnsureInt32Slot(st.out.slot);
				b.arena->EnsureValiditySlot(st.out.slot)->set_all_valid();
				for (uint16_t r = 0; r < b.physical_count; ++r)
					dst[r] = 7;
			}
		};

		DetachingNoopHostFn host_fn_obj;
		ExprProgram host_prog;
		SerializedExprStep hs{};
		hs.kind = StepKind::CALL_SCALAR;
		hs.func_binding_idx = 0;
		hs.out = MakeStepOperand(1, LogicalType::Integer());
		host_prog.AppendStep(hs);
		host_prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		ResolvedFuncTarget rft{};
		rft.host_fn = &host_fn_obj;
		host_prog.resolved_funcs.push_back(rft);

		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		decimal_special::Detach();
		ExprExecutor::Execute(ctx, batch, host_prog);
		assert(!ctx.decimal_special_seen); /* finite-only fast path preserved */

		decimal_special::Note();
		ExprExecutor::Execute(ctx, batch, host_prog);
		assert(ctx.decimal_special_seen); /* mid-program Detach() did not clobber true */
		decimal_special::Detach();
	}
}

static void
TestArchReviewTransparentCastAndChar1Split()
{
	const auto &freg = FunctionRegistry::Instance();

	/* 1. LogicalTypeId::CHAR1 (PostgreSQL single-byte "char") vs signed SQL TINYINT */
	static_assert(sizeof(LogicalType) == 16, "LogicalType must remain 16-byte POD");
	const LogicalType c1 = LogicalType::SingleByteChar();
	const LogicalType ti = LogicalType::Tinyint();
	assert(c1.id == LogicalTypeId::CHAR1);
	assert(c1.StoragePhysicalType() == PhysicalType::INT8);
	assert(c1.IsSingleByteChar());
	assert(!c1.IsIntegral() && !c1.IsSignedIntegral());

	assert(ti.id == LogicalTypeId::TINYINT);
	assert(ti.StoragePhysicalType() == PhysicalType::INT8);
	assert(ti.IsIntegral() && ti.IsSignedIntegral());
	assert(!ti.IsSingleByteChar());

	const Value vc_hi = Value::SingleByteChar(0xFEu);
	const Value vt_neg = Value::Tinyint(-2);
	assert(!vc_hi.IsNull() && vc_hi.HasInt64() && vc_hi.GetInt64() == 254);
	assert(!vt_neg.IsNull() && vt_neg.HasInt64() && vt_neg.GetInt64() == -2);

	yaap::SynthesizedBinaryBinding c1_cmp{};
	assert(yaap::TryResolveComparisonBinding("<", c1, c1, c1_cmp));
	assert(c1_cmp.bound_fn.native_kernel_id == NativeKernelId::kCmpU8);

	yaap::SynthesizedBinaryBinding ti_cmp{};
	assert(yaap::TryResolveComparisonBinding("<", ti, ti, ti_cmp));
	assert(ti_cmp.bound_fn.native_kernel_id != NativeKernelId::kCmpU8);

	/* Vectorized GREATEST / LEAST over CHAR1 (unsigned byte) vs TINYINT (signed int8_t) */
	{
		ExprProgram prog;
		const uint16_t f_c1_max = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kMinMax, "greatest", {c1, c1}, c1));
		const uint16_t f_c1_min = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kMinMax, "least", {c1, c1}, c1));
		const uint16_t f_ti_max = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kMinMax, "greatest", {ti, ti}, ti));
		const uint16_t f_ti_min = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kMinMax, "least", {ti, ti}, ti));

		auto add_step = [&](uint16_t fidx, uint8_t is_least, uint16_t s_a, uint16_t s_b, uint16_t s_out, LogicalType lt) {
			SerializedExprStep st{};
			st.kind = StepKind::CALL_SCALAR;
			st.func_binding_idx = fidx;
			st.bind_data.sub_op = is_least;
			st.out = MakeStepOperand(s_out, lt);
			std::vector<StepOperand> args{MakeStepOperand(s_a, lt), MakeStepOperand(s_b, lt)};
			prog.AppendStep(st, &args);
		};
		add_step(f_c1_max, 0, 0, 1, 2, c1);
		add_step(f_c1_min, 1, 0, 1, 3, c1);
		add_step(f_ti_max, 0, 0, 1, 4, ti);
		add_step(f_ti_min, 1, 0, 1, 5, ti);
		prog.exprs.push_back(BoundExprDesc{0, 4, 5, 0, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		uint8_t *col0 = arena.EnsureUInt8Slot(0);
		uint8_t *col1 = arena.EnsureUInt8Slot(1);
		arena.EnsureValiditySlot(0)->set_all_valid();
		arena.EnsureValiditySlot(1)->set_all_valid();
		/* 0xFE is 254 as unsigned CHAR1 (> 65 'A'), but -2 as signed TINYINT (< 65)! */
		col0[0] = 0xFEu;
		col1[0] = 65u;

		ExprExecutor::Execute(ctx, batch, prog);
		assert(arena.EnsureUInt8Slot(2)[0] == 0xFEu);
		assert(arena.EnsureUInt8Slot(3)[0] == 65u);
		assert(static_cast<int8_t>(arena.EnsureUInt8Slot(4)[0]) == 65);
		assert(static_cast<int8_t>(arena.EnsureUInt8Slot(5)[0]) == -2);
	}

	/* 2. IsTransparentCastExprNode rejects narrowing / typmod-enforcing / host-adapter casts
	 *    even when allow_name_passthrough = true! */
	{
		const yaap::ColumnBinding cb{yaap::TableIndex{1}, yaap::ProjectionIndex{0}};

		/* Narrowing int8 -> int4 via BoundFunctionExpression("int4") MUST be rejected! */
		auto narrow_i8_to_i4 = std::make_unique<yaap::BoundFunctionExpression>(
			"int4",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kCastIntToInt, "int4",
				{LogicalType::Bigint()}, LogicalType::Integer()),
			LogicalType::Integer());
		narrow_i8_to_i4->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "x", LogicalType::Bigint()));
		assert(!IsTransparentCastExprNode(narrow_i8_to_i4.get()));
		assert(!IsTransparentCastExprNode(narrow_i8_to_i4.get()));

		/* Narrowing int4 -> int2 MUST be rejected! */
		auto narrow_i4_to_i2 = std::make_unique<yaap::BoundFunctionExpression>(
			"int2",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kCastIntToInt, "int2",
				{LogicalType::Integer()}, LogicalType::Smallint()),
			LogicalType::Smallint());
		narrow_i4_to_i2->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "x", LogicalType::Integer()));
		assert(!IsTransparentCastExprNode(narrow_i4_to_i2.get()));

		/* Narrowing float8 -> float4 MUST be rejected! */
		auto narrow_f8_to_f4 = std::make_unique<yaap::BoundFunctionExpression>(
			"float4",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kCastFloatToFloat, "float4",
				{LogicalType::Double()}, LogicalType::Real()),
			LogicalType::Real());
		narrow_f8_to_f4->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "f", LogicalType::Double()));
		assert(!IsTransparentCastExprNode(narrow_f8_to_f4.get()));

		/* Narrowing NUMERIC(18,2) -> NUMERIC(5,2) with NUMERIC_TYPMOD MUST be rejected! */
		BoundFunction bf_num = freg.MakeNativeBoundFunction(
			NativeKernelId::kCastDecToDec, "numeric",
			{LogicalType::Decimal(18, 2)}, LogicalType::Decimal(5, 2),
			KernelBindData::NumericTypmod(5, 2));
		auto narrow_num = std::make_unique<yaap::BoundFunctionExpression>(
			"numeric", bf_num, LogicalType::Decimal(5, 2));
		narrow_num->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "d", LogicalType::Decimal(18, 2)));
		assert(!IsTransparentCastExprNode(narrow_num.get()));

		/* HOST_ADAPTER function named "int8" MUST be rejected! */
		BoundFunction bf_host;
		bf_host.provider = FunctionProviderKind::HOST_ADAPTER;
		bf_host.host_payload = {1};
		bf_host.signature.name = "int8";
		bf_host.signature.arg_types = {LogicalType::Integer()};
		bf_host.signature.return_type = LogicalType::Bigint();
		auto host_i4_to_i8 = std::make_unique<yaap::BoundFunctionExpression>(
			"int8", bf_host, LogicalType::Bigint());
		host_i4_to_i8->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "x", LogicalType::Integer()));
		assert(!IsTransparentCastExprNode(host_i4_to_i8.get()));

		/* Genuine widening native int4 -> int8 IS transparent! */
		auto widen_i4_to_i8 = std::make_unique<yaap::BoundFunctionExpression>(
			"int8",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kCastIntToInt, "int8",
				{LogicalType::Integer()}, LogicalType::Bigint()),
			LogicalType::Bigint());
		widen_i4_to_i8->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "x", LogicalType::Integer()));
		assert(IsTransparentCastExprNode(widen_i4_to_i8.get()));

		/* String passthrough varchar -> text IS transparent iff allow_string_casts && allow_name_passthrough */
		auto str_to_text = std::make_unique<yaap::BoundFunctionExpression>(
			"text",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kCopySlot, "text",
				{LogicalType::Varchar()}, LogicalType::Varchar()),
			LogicalType::Varchar());
		str_to_text->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "s", LogicalType::Varchar()));
		assert(IsTransparentCastExprNode(str_to_text.get()));
	}
}

void
TestMainBranchReviewFixes()
{
	/* 1. UTF-8 '%' backtracking must advance by codepoint, never mid-codepoint bytes */
	{
		const char *utf8_s = "\xc3\xa9x"; /* "éx" (2-byte UTF-8 + 'x') */
		const char *mid_pat = "%\xa9%";   /* continuation byte only */
		const char *full_pat = "%\xc3\xa9%";
		assert(!kernels::MatchSqlLikePattern(
			utf8_s, static_cast<uint32_t>(std::strlen(utf8_s)),
			mid_pat, static_cast<uint32_t>(std::strlen(mid_pat)), false));
		assert(kernels::MatchSqlLikePattern(
			utf8_s, static_cast<uint32_t>(std::strlen(utf8_s)),
			full_pat, static_cast<uint32_t>(std::strlen(full_pat)), false));

		const char *cjk = "\xe4\xb8\xad\xe6\x96\x87"; /* "中文" */
		const char *bad_cjk = "%\xb8%";
		const char *ok_cjk = "%\xe6\x96\x87";
		assert(!kernels::MatchSqlLikePattern(
			cjk, static_cast<uint32_t>(std::strlen(cjk)),
			bad_cjk, static_cast<uint32_t>(std::strlen(bad_cjk)), false));
		assert(kernels::MatchSqlLikePattern(
			cjk, static_cast<uint32_t>(std::strlen(cjk)),
			ok_cjk, static_cast<uint32_t>(std::strlen(ok_cjk)), false));
	}

	/* 2. YaapStringView & TdcStringRef 5..12B inline layout without subobject UB */
	{
		const char *s12 = "0123456789ab";
		YaapStringView v12 = YaapStringView::MakeInline(s12, 12);
		assert(v12.is_inline());
		assert(v12.sv() == "0123456789ab");
		YaapStringView v5 = YaapStringView::MakeInline("hello", 5);
		assert(v5.is_inline());
		assert(v5.sv() == "hello");
		assert(v12.CompareBytewise(v5) < 0);

		TdcStringRef t12 = TdcStringRef::MakeInline(s12, 12);
		assert(t12.is_inline());
		assert(std::memcmp(TdcStringRefDataPtr(t12, nullptr), s12, 12) == 0);
		TdcStringRef uninit = TdcStringRef::MakeUninitializedAgg();
		assert(IsUninitializedTdcStringAgg(uninit));
		assert(!IsUninitializedTdcStringAgg(TdcStringRef::MakeEmpty()));
	}

	/* 3. WelfordStddevStateOps overflow/Inf guard */
	{
		uint8_t state[agg_kernels::WelfordStddevStateOps::kStateSize];
		agg_kernels::WelfordStddevStateOps::Init(state);
		agg_kernels::WelfordStddevStateOps::UpdateFinite(state, 1e200);
		agg_kernels::WelfordStddevStateOps::UpdateFinite(state, -1e200);
		bool has_val = false;
		bool is_special = false;
		NumericWideInt out = 0;
		agg_kernels::WelfordStddevStateOps::FinalizeScaledSampleStddev(
			state, 1000000, has_val, is_special, out);
		assert(has_val && is_special && out == kDecimalInfinity);
	}

	/* 4. 64-bit DECIMAL special constants must NOT decode as finite LIMIT values */
	{
		yaap::BoundConstantExpression nan_const(
			Value::Decimal(kDecimal64NaN, 10, 2));
		uint64_t v = 0;
		assert(!yaap::core::TryParseLimitConstantUInt64(&nan_const, v));
		yaap::BoundConstantExpression inf_const(
			Value::Decimal(kDecimal64Infinity, 10, 2));
		assert(!yaap::core::TryParseLimitConstantUInt64(&inf_const, v));
		yaap::BoundConstantExpression finite_const(
			Value::Decimal(500, 10, 2));
		assert(yaap::core::TryParseLimitConstantUInt64(&finite_const, v) && v == 5);
	}
}

void
TestExprTypeSystemAuditFixes()
{
	const FunctionRegistry &reg = FunctionRegistry::Instance();

	/* 1. Value 64-bit DECIMAL dual representation (SetInt64 vs SetInt128) */
	{
		Value v64 = Value::Decimal(static_cast<int64_t>(12345), 10, 2);
		Value v_both = Value::Decimal(static_cast<int64_t>(12345), 10, 2);
		v_both.SetInt128(WideIntFromInt64(12345));
		assert(v64.Equals(v_both));
		assert(v64.Hash() == v_both.Hash());
	}

	/* 2. DECIMAL / DECIMAL round-half-away-from-zero (PG numeric_div semantics) */
	{
		LogicalType dec2 = LogicalType::Decimal(10, 2);
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(reg.MakeNativeBoundFunction(
			NativeKernelId::kDivDec, "/", {dec2, dec2}, dec2));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.out = MakeStepOperand(2, dec2);
		std::vector<StepOperand> args{MakeStepOperand(0, dec2), MakeStepOperand(1, dec2)};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 2, 2, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 4;
		int64_t *lhs = arena.EnsureInt64Slot(0);
		int64_t *rhs = arena.EnsureInt64Slot(1);
		/* 2.00 / 3.00 = 0.67, -2.00 / 3.00 = -0.67, 0.05 / 2.00 = 0.03, -0.05 / 2.00 = -0.03 */
		lhs[0] = 200;  rhs[0] = 300;
		lhs[1] = -200; rhs[1] = 300;
		lhs[2] = 5;    rhs[2] = 200;
		lhs[3] = -5;   rhs[3] = 200;
		arena.EnsureValiditySlot(0)->set_all_valid();
		arena.EnsureValiditySlot(1)->set_all_valid();

		EvalBatch batch{4, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		ExprExecutor::Execute(ctx, batch, prog);

		const int64_t *out = arena.EnsureInt64Slot(2);
		assert(out[0] == 67);
		assert(out[1] == -67);
		assert(out[2] == 3);
		assert(out[3] == -3);
	}

	/* 3. ROUND(DECIMAL, non-constant int) per-row digits and NULL propagation */
	{
		LogicalType dec2 = LogicalType::Decimal(10, 2);
		LogicalType i32 = LogicalType::Integer();
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(reg.MakeNativeBoundFunction(
			NativeKernelId::kRoundDec, "round", {dec2, i32}, dec2));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.out = MakeStepOperand(2, dec2);
		std::vector<StepOperand> args{MakeStepOperand(0, dec2), MakeStepOperand(1, i32)};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 2, 2, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 3;
		int64_t *in = arena.EnsureInt64Slot(0);
		int32_t *dig = arena.EnsureInt32Slot(1);
		in[0] = 1235; dig[0] = 1;  /* 12.35 -> 12.40 */
		in[1] = 1235; dig[1] = 0;  /* 12.35 -> 12.00 */
		in[2] = 1235; dig[2] = 0;  /* NULL digits -> NULL */
		arena.EnsureValiditySlot(0)->set_all_valid();
		EvalValidityMask *dv = arena.EnsureValiditySlot(1);
		dv->set_all_valid();
		dv->set_null(2);

		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		ExprExecutor::Execute(ctx, batch, prog);

		const int64_t *out = arena.EnsureInt64Slot(2);
		const EvalValidityMask *ov = arena.TryValiditySlot(2);
		assert(ov != nullptr && ov->row_is_valid(0) && ov->row_is_valid(1) && ov->row_is_null(2));
		assert(out[0] == 1240);
		assert(out[1] == 1200);

		/* Also verify constant 2nd arg rescales consistently to out_scale. */
		TestEvalBatchArena arena_c;
		arena_c.phys_count = 1;
		arena_c.SetInt64Constant(0, 1235, false);
		arena_c.SetInt32Constant(1, 0, false);
		EvalBatch batch_c{1, false, nullptr, 0, &arena_c};
		ExprExecutor::Execute(ctx, batch_c, prog);
		assert(arena_c.IsConstant(2) && !arena_c.ConstantIsNull(2));
		assert(arena_c.ConstantInt64(2) == 1200);
	}

	/* 4. Cast string->float matches PG strtod (hex floats accepted); string->OID mirrors uint32in_subr */
	{
		ExprProgram prog_hex;
		const uint16_t fid1 = prog_hex.AddFuncBinding(reg.MakeNativeBoundFunction(
			NativeKernelId::kCastStrToFloat, "cast", {LogicalType::Varchar()}, LogicalType::Double()));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid1;
		st.out = MakeStepOperand(1, LogicalType::Double());
		std::vector<StepOperand> args1{MakeStepOperand(0, LogicalType::Varchar())};
		prog_hex.AppendStep(st, &args1);
		prog_hex.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		prog_hex.ResolveBindings();

		EvalCtx ctx{};
		auto eval_str_f64 = [&](const char *s) -> double {
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			arena.SetStringConstant(0, s, static_cast<uint32_t>(std::strlen(s)), false);
			EvalBatch batch{1, false, nullptr, 0, &arena};
			ExprExecutor::Execute(ctx, batch, prog_hex);
			assert(arena.IsConstant(1) && !arena.ConstantIsNull(1));
			return arena.ConstantDouble(1);
		};
		assert(eval_str_f64("0x1p4") == 16.0);
		assert(eval_str_f64("0x1p0") == 1.0);

		ExprProgram prog_oid;
		const uint16_t fid2 = prog_oid.AddFuncBinding(reg.MakeNativeBoundFunction(
			NativeKernelId::kCastStrToInt, "cast", {LogicalType::Varchar()}, LogicalType::UInteger()));
		SerializedExprStep st2{};
		st2.kind = StepKind::CALL_SCALAR;
		st2.func_binding_idx = fid2;
		st2.out = MakeStepOperand(1, LogicalType::UInteger());
		std::vector<StepOperand> args2{MakeStepOperand(0, LogicalType::Varchar())};
		prog_oid.AppendStep(st2, &args2);
		prog_oid.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		prog_oid.ResolveBindings();

		auto eval_str_oid = [&](const char *s) -> uint32_t {
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			arena.SetStringConstant(0, s, static_cast<uint32_t>(std::strlen(s)), false);
			EvalBatch batch{1, false, nullptr, 0, &arena};
			ExprExecutor::Execute(ctx, batch, prog_oid);
			assert(arena.IsConstant(1) && !arena.ConstantIsNull(1));
			return static_cast<uint32_t>(arena.ConstantInt64(1));
		};
		auto expect_oid_err = [&](const char *s, CoreErrorCode expected_code) {
			bool matched = false;
			try
			{
				(void) eval_str_oid(s);
			}
			catch (const CoreEvalError &e)
			{
				matched = (e.code() == expected_code);
			}
			assert(matched);
		};
		assert(eval_str_oid("-1") == 4294967295u);
		assert(eval_str_oid("-2147483648") == 2147483648u);
		assert(eval_str_oid("0x10") == 16u);
		assert(eval_str_oid("010") == 8u);
		assert(eval_str_oid("-0x1") == 4294967295u);
		expect_oid_err("-2147483649", CoreErrorCode::NUMERIC_OUT_OF_RANGE);
		expect_oid_err("4294967296", CoreErrorCode::NUMERIC_OUT_OF_RANGE);
		expect_oid_err("1_0", CoreErrorCode::INVALID_TEXT_REPRESENTATION);
	}

	/* 5. IsTransparentCastSpec & IsGuaranteedNonThrowingExpr tightening */
	{
		LogicalType i64 = LogicalType::Bigint();
		LogicalType i128 = LogicalType::Hugeint();
		LogicalType f64 = LogicalType::Double();
		LogicalType dec10_2 = LogicalType::Decimal(10, 2);
		LogicalType dec22_2 = LogicalType::Decimal(22, 2);
		LogicalType dec38_0 = LogicalType::Decimal(38, 0);
		LogicalType v_c = LogicalType::Varchar(950, kCapByteOrderable | kCapByteHashEq);
		LogicalType v_icu = LogicalType::Varchar(12345, 0);
		auto mk_col = [](LogicalType t) {
			return yaap::BoundColumnRefExpression(
				yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}}, "t", "a", t);
		};
		auto c_i64 = mk_col(i64);
		auto c_i128 = mk_col(i128);
		auto c_f64 = mk_col(f64);
		auto c_dec10 = mk_col(dec10_2);
		auto c_dec22 = mk_col(dec22_2);
		auto c_dec38 = mk_col(dec38_0);
		auto c_bp4 = mk_col(LogicalType::Bpchar(4));
		auto c_vc = mk_col(v_c);
		auto c_vicu = mk_col(v_icu);
		auto c_vplain = mk_col(LogicalType::Varchar());

		assert(!IsTransparentCastSpec(&c_f64, &c_i64, NativeKernelId::kCastIntToFloat));
		assert(!IsTransparentCastSpec(&c_f64, &c_dec10, NativeKernelId::kCastDecToFloat));
		assert(!IsTransparentCastSpec(&c_vplain, &c_bp4, NativeKernelId::kCastBpcharTrim));
		assert(!IsTransparentCastSpec(&c_vicu, &c_vc, NativeKernelId::kCopySlot));
		assert(IsTransparentCastSpec(&c_vc, &c_vc, NativeKernelId::kCopySlot));
		assert(!IsTransparentCastSpec(&c_dec10, &c_i64, NativeKernelId::kCastIntToDec));
		assert(IsTransparentCastSpec(&c_dec22, &c_i64, NativeKernelId::kCastIntToDec));
		assert(!IsTransparentCastSpec(&c_dec38, &c_i128, NativeKernelId::kCastIntToDec));

		KernelBindData narrow_tm = KernelBindData::NumericTypmod(10, 2);
		assert(!IsTransparentCastSpec(&c_dec22, &c_i64, NativeKernelId::kCastIntToDec, narrow_tm));

		BoundFunction bf = reg.MakeNativeBoundFunction(
			NativeKernelId::kCastIntToDec, "cast", {i64}, dec22_2, narrow_tm);
		auto cast_expr = std::make_unique<yaap::BoundCastExpression>(
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}}, "t", "a", i64),
			dec22_2, std::move(bf), false);
		assert(!IsGuaranteedNonThrowingExpr(cast_expr.get()));
	}

	/* 6. BoundAggregateExpression::Equals/Hash include byte_orderable */
	{
		LogicalType txt = LogicalType::Varchar();
		auto mk_agg = [&](bool byte_ord) {
			auto agg = std::make_unique<yaap::BoundAggregateExpression>(
				"string_agg", BoundAggregateFunction{}, false, txt);
			yaap::AggregateOrderKey ok;
			ok.expr = std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}}, "t", "c", txt);
			ok.collation_tag = 100;
			ok.byte_orderable = byte_ord;
			agg->order_by.push_back(std::move(ok));
			return agg;
		};
		auto a1 = mk_agg(true);
		auto a2 = mk_agg(false);
		assert(!a1->Equals(*a2));
		assert(a1->Hash() != a2->Hash());
	}

	/* 7. ExprCompiler preserves CollateExpr collation traits on BoundColumnRefExpression */
	{
		LogicalType v_c = LogicalType::Varchar(950, kCapByteOrderable | kCapByteHashEq);
		LogicalType v_icu = LogicalType::Varchar(12345, 0);
		yaap::ColumnBinding bind{yaap::TableIndex{1}, yaap::ProjectionIndex{0}};
		auto col_ref = std::make_unique<yaap::BoundColumnRefExpression>(bind, "t", "s", v_icu);

		std::vector<ExprInputColumn> inputs;
		ExprInputColumn in{};
		in.has_primary = true;
		in.primary_binding = bind;
		in.chunk_slot = 0;
		in.storage_phys = PhysicalType::STRING;
		in.type = v_c;
		inputs.push_back(in);

		ExprProgram prog;
		ExprCompileResult res{};
		uint16_t next_out = 1;
		assert(CompileExpr(col_ref.get(), prog, next_out, inputs, nullptr, res, false));
		assert(res.type.collation_tag == 12345);
		assert(res.type.capabilities == 0);
	}

	/* 8. Outer-join not_null columns must NOT be folded for IS NULL / IS NOT NULL */
	{
		auto left_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 1u, "l");
		auto right_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{2}, 2u, "r");
		auto join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_LEFT);
		join->children.push_back(std::move(left_get));
		join->children.push_back(std::move(right_get));

		auto filter = std::make_unique<yaap::LogicalFilter>();
		filter->children.push_back(std::move(join));

		auto r_col = std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"r", "id", LogicalType::Integer());
		r_col->not_null = true;
		BoundFunction is_null_bf = reg.MakeNativeBoundFunction(
			NativeKernelId::kIsNull, "is_null", {LogicalType::Integer()}, LogicalType::Boolean());
		auto is_null = std::make_unique<yaap::BoundFunctionExpression>(
			"is_null", std::move(is_null_bf), LogicalType::Boolean());
		is_null->children.push_back(std::move(r_col));
		filter->expressions.push_back(std::move(is_null));

		yaap::FoldConstantNullExpressionsInPlan(filter.get());
		assert(filter->expressions.size() == 1);
		assert(filter->expressions[0]->type == yaap::ExpressionType::BOUND_FUNCTION);
	}
}

void
TestCastReinterpretDecimalSpecialPropagation()
{
	auto &freg = FunctionRegistry::Instance();

	/* Verify CastReinterpretFn propagates DecimalMayHaveSpecial across both
	 * INT64 and INT128 DECIMAL banks even when output slot previously had
	 * dec_may_have_special == false (e.g., reused scratch slot across batches). */
	auto run_bank_check = [&](const LogicalType &src_t, const LogicalType &dst_t, bool wide) {
		uint32_t special_flag = 1;
		decimal_special::Attach(&special_flag);
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		if (wide)
		{
			NumericWideInt *src = arena.EnsureInt128Slot(0);
			src[0] = WideIntFromInt64(125);
			src[1] = kDecimalInfinity;
			src[2] = kDecimalNaN;
			/* Pre-seed output slot with dec_may_have_special = false. */
			(void) arena.EnsureInt128Slot(1);
			arena.SetDecimalMayHaveSpecial(1, false);
		}
		else
		{
			int64_t *src = arena.EnsureInt64Slot(0);
			src[0] = 125;
			src[1] = kDecimal64Infinity;
			src[2] = kDecimal64NaN;
			(void) arena.EnsureInt64Slot(1);
			arena.SetDecimalMayHaveSpecial(1, false);
		}
		arena.EnsureValiditySlot(0)->set_all_valid();
		arena.SetDecimalMayHaveSpecial(0, true);

		ExprProgram p;
		const uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastReinterpret, "cast", {src_t}, dst_t, KernelBindData::None()));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
		s.out = MakeStepOperand(1, dst_t);
		std::vector<StepOperand> args{MakeStepOperand(0, src_t)};
		p.AppendStep(s, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		p.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, p);
		assert(arena.DecimalMayHaveSpecial(1));
		if (wide)
		{
			const NumericWideInt *out = arena.TryInt128Slot(1);
			assert(out[0] == WideIntFromInt64(125));
			assert(out[1] == kDecimalInfinity);
			assert(out[2] == kDecimalNaN);
		}
		else
		{
			const int64_t *out = arena.TryInt64Slot(1);
			assert(out[0] == 125);
			assert(out[1] == kDecimal64Infinity);
			assert(out[2] == kDecimal64NaN);
		}

		/* Now run a finite batch and verify the bit clears back to false. */
		arena.SetDecimalMayHaveSpecial(0, false);
		ExprExecutor::Execute(ctx, batch, p);
		assert(!arena.DecimalMayHaveSpecial(1));
		decimal_special::Detach();
	};

	run_bank_check(LogicalType::Decimal(12, 2), LogicalType::Decimal(18, 2), false);
	run_bank_check(LogicalType::Decimal(24, 2), LogicalType::Decimal(38, 2), true);
}

}  // namespace

int
main()
{
	TestTypesAndRegistry();
	TestArithmeticAndNanComparisons();
	TestDatetimeCastsAndStrings();
	TestMaskedCaseShortCircuit();
	TestThreeValuedBoolean();
	TestIntegerOverflowAndAliasing();
	TestNanEdgeCasesAndU32AndLengths();
	TestDatetimeEdgeCasesAndBooleanAndLike();
	TestPhase1ATypesConjunctionInt128AndSparse();
	TestPhase1BFlatStringWriterAndRealOverflow();
	TestPhase1B2ValidityMaskKernels();
	TestPhase1B3NativeBanksAndInt128();
	TestPhase1C_T4_F5_F1();
	TestPhase1C_E2();
	TestPhase1C_F3();
	TestPhase1C_E1();
	TestPhase1D_SimdSelectAndDispatch();
	TestArchitectureReviewFixes();
	TestExprCompilerEndToEnd();
	TestOptimizerExplicitStatsProvider();
	TestAggStateKernels();
	TestDecimalStringParsing();
	TestDecimalRoundOverflowAndScalePromotion();
	TestLikeTrailingEscape();
	TestBug28InfinityDateAddSub();
	TestBug29ExtractInfiniteYearSpecial();
	TestBug30BpcharMixedComparisons();
	TestReviewFindingsCoreKernels();
	TestCrossTableOrEnvelopeAndUniqueKeyJoinStats();
	TestReviewFixesPass0FusionAndNonThrowing();
	TestSlicedPerRowScratchReuseAndSelect();
	TestArchAuditRemediationInvariants();
	TestArchReviewTransparentCastAndChar1Split();
	TestMainBranchReviewFixes();
	TestExprTypeSystemAuditFixes();
	TestCastReinterpretDecimalSpecialPropagation();
	std::printf("yaap_core_unit: ALL TESTS PASSED\n");
	return 0;
}
