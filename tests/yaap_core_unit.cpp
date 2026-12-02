#include "expression/eval_batch.hpp"
#include "expression/expression.hpp"
#include "expression/expr_executor.hpp"
#include "expression/host_runtime_bridge.hpp"
#include "functions/function_registry.hpp"
#include "functions/kernels/like_match.hpp"
#include "types/decimal.hpp"
#include "types/external_type.hpp"
#include "types/logical_type.hpp"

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

static constexpr uint16_t kTestChunkCap = 2048;
static constexpr size_t kMaxSlots = 32;

struct ConstSlotState {
	bool is_const = false;
	bool is_null = false;
	bool is_wide = false;
	BatchVectorBank bank = BatchVectorBank::INT64;
	int32_t i32 = 0;
	int64_t i64 = 0;
	NumericWideInt wide = WideIntFromInt64(0);
	double dbl = 0.0;
	EvalStringRef str{};
};

struct DictState {
	bool active = false;
	uint8_t src_slot = 0;
	uint16_t logical_count = 0;
	std::array<uint16_t, kTestChunkCap> indices{};
};

class TestEvalBatchArena final : public EvalBatchArena {
public:
	uint16_t phys_count = kTestChunkCap;
	std::vector<char> string_arena;

	struct SlotBufs {
		std::vector<int32_t> i32;
		std::vector<int64_t> i64;
		std::vector<double> dbl;
		std::vector<EvalStringRef> str;
		std::vector<uint8_t> nulls;
		bool has_wide = false;
		std::vector<NumericWideInt> wide;
		ConstSlotState c;
		std::array<DictState, 4> dict{};
	};

	std::array<SlotBufs, kMaxSlots> slots_{};

	EvalStringRef StoreStringBytes(const char *data, uint32_t len) override
	{
		EvalStringRef ref{};
		ref.len = len;
		if (len == 0)
			return ref;
		if (len <= 8)
		{
			ref.offset = kEvalStringInlineOffset;
			std::memcpy(&ref.prefix, data, len);
			return ref;
		}
		ref.offset = static_cast<uint32_t>(string_arena.size());
		string_arena.insert(string_arena.end(), data, data + len);
		std::memcpy(&ref.prefix, data, 8);
		return ref;
	}

	const char *StringArenaData() const noexcept override
	{
		return string_arena.empty() ? nullptr : string_arena.data();
	}

	int32_t *EnsureInt32Slot(uint8_t slot) override
	{
		auto &v = slots_[slot].i32;
		if (v.size() < kTestChunkCap) v.resize(kTestChunkCap, 0);
		return v.data();
	}
	int64_t *EnsureInt64Slot(uint8_t slot) override
	{
		auto &v = slots_[slot].i64;
		if (v.size() < kTestChunkCap) v.resize(kTestChunkCap, 0);
		return v.data();
	}
	double *EnsureDoubleSlot(uint8_t slot) override
	{
		auto &v = slots_[slot].dbl;
		if (v.size() < kTestChunkCap) v.resize(kTestChunkCap, 0.0);
		return v.data();
	}
	EvalStringRef *EnsureStringSlot(uint8_t slot) override
	{
		auto &v = slots_[slot].str;
		if (v.size() < kTestChunkCap) v.resize(kTestChunkCap, EvalStringRef{});
		return v.data();
	}
	uint8_t *EnsureNullsSlot(uint8_t slot) override
	{
		auto &v = slots_[slot].nulls;
		if (v.size() < kTestChunkCap) v.resize(kTestChunkCap, 0);
		return v.data();
	}

	const int32_t *TryInt32Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].i32.empty() ? nullptr : slots_[slot].i32.data();
	}
	const int64_t *TryInt64Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].i64.empty() ? nullptr : slots_[slot].i64.data();
	}
	const double *TryDoubleSlot(uint8_t slot) const noexcept override
	{
		return slots_[slot].dbl.empty() ? nullptr : slots_[slot].dbl.data();
	}
	const EvalStringRef *TryStringSlot(uint8_t slot) const noexcept override
	{
		return slots_[slot].str.empty() ? nullptr : slots_[slot].str.data();
	}
	const uint8_t *TryNullsSlot(uint8_t slot) const noexcept override
	{
		return slots_[slot].nulls.empty() ? nullptr : slots_[slot].nulls.data();
	}

	bool IsConstant(uint8_t slot) const noexcept override { return slots_[slot].c.is_const; }
	void ClearConstant(uint8_t slot) override { slots_[slot].c = ConstSlotState{}; }
	void MaterializeConstant(uint8_t slot) override
	{
		if (!slots_[slot].c.is_const) return;
		const ConstSlotState c = slots_[slot].c;
		uint8_t *nulls = EnsureNullsSlot(slot);
		std::memset(nulls, c.is_null ? 1 : 0, phys_count);
		if (!c.is_null)
		{
			switch (c.bank)
			{
				case BatchVectorBank::INT32:
					std::fill_n(EnsureInt32Slot(slot), phys_count, c.i32);
					break;
				case BatchVectorBank::INT64:
					if (c.is_wide)
					{
						std::fill_n(EnsureWide128Slot(slot, 0), phys_count, c.wide);
						std::fill_n(EnsureInt64Slot(slot), phys_count,
									static_cast<int64_t>(WideIntLow64(c.wide)));
					}
					else
					{
						std::fill_n(EnsureInt64Slot(slot), phys_count, c.i64);
					}
					break;
				case BatchVectorBank::DOUBLE:
					std::fill_n(EnsureDoubleSlot(slot), phys_count, c.dbl);
					break;
				case BatchVectorBank::STRING:
					std::fill_n(EnsureStringSlot(slot), phys_count, c.str);
					break;
			}
		}
		slots_[slot].c.is_const = false;
	}
	bool ConstantIsNull(uint8_t slot) const noexcept override { return slots_[slot].c.is_null; }
	int32_t ConstantInt32(uint8_t slot) const noexcept override { return slots_[slot].c.i32; }
	int64_t ConstantInt64(uint8_t slot) const noexcept override { return slots_[slot].c.i64; }
	bool ConstantIsWide128(uint8_t slot) const noexcept override { return slots_[slot].c.is_wide; }
	NumericWideInt ConstantWide128(uint8_t slot) const noexcept override { return slots_[slot].c.wide; }
	double ConstantDouble(uint8_t slot) const noexcept override { return slots_[slot].c.dbl; }
	EvalStringRef ConstantString(uint8_t slot) const noexcept override { return slots_[slot].c.str; }

	void SetInt32Constant(uint8_t slot, int32_t val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.bank = BatchVectorBank::INT32;
		slots_[slot].c.i32 = val;
	}
	void SetInt64Constant(uint8_t slot, int64_t val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.bank = BatchVectorBank::INT64;
		slots_[slot].c.i64 = val;
	}
	void SetWide128Constant(uint8_t slot, NumericWideInt val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.is_wide = !is_null;
		slots_[slot].c.bank = BatchVectorBank::INT64;
		slots_[slot].c.wide = val;
	}
	void SetDoubleConstant(uint8_t slot, double val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.bank = BatchVectorBank::DOUBLE;
		slots_[slot].c.dbl = val;
	}
	void SetStringConstant(uint8_t slot, const char *ptr, uint32_t len, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.bank = BatchVectorBank::STRING;
		slots_[slot].c.str = is_null ? EvalStringRef{} : StoreStringBytes(ptr, len);
	}
	void CopyConstantSlot(uint8_t dst_slot, uint8_t src_slot) override
	{
		slots_[dst_slot].c = slots_[src_slot].c;
	}

	bool HasWide128(uint8_t slot) const noexcept override { return slots_[slot].has_wide; }
	void ClearWide128(uint8_t slot) override
	{
		slots_[slot].has_wide = false;
		slots_[slot].wide.clear();
	}
	NumericWideInt *EnsureWide128Slot(uint8_t slot, uint16_t backfill_rows) override
	{
		if (IsConstant(slot))
			ClearConstant(slot);
		slots_[slot].dict[static_cast<size_t>(BatchVectorBank::INT64)].active = false;
		if (!slots_[slot].has_wide)
		{
			slots_[slot].wide.resize(kTestChunkCap, WideIntFromInt64(0));
			const int64_t *i64 = TryInt64Slot(slot);
			if (i64 != nullptr)
			{
				for (uint16_t r = 0; r < backfill_rows; ++r)
					slots_[slot].wide[r] = WideIntFromInt64(i64[r]);
			}
			slots_[slot].has_wide = true;
		}
		return slots_[slot].wide.data();
	}
	const NumericWideInt *TryWide128Slot(uint8_t slot) const noexcept override
	{
		if (IsConstant(slot) || HasDictionary(slot, BatchVectorBank::INT64) || !slots_[slot].has_wide)
			return nullptr;
		return slots_[slot].wide.data();
	}
	NumericWideInt GetWide128(uint8_t slot, uint16_t row) const override
	{
		if (slots_[slot].has_wide)
			return slots_[slot].wide[row];
		return WideIntFromInt64(slots_[slot].i64[row]);
	}
	void SetWide128(uint8_t slot, uint16_t row, NumericWideInt val) override
	{
		if (!slots_[slot].has_wide)
		{
			slots_[slot].wide.resize(kTestChunkCap, WideIntFromInt64(0));
			const int64_t *i64 = TryInt64Slot(slot);
			if (i64 != nullptr)
			{
				for (uint16_t r = 0; r < phys_count; ++r)
					slots_[slot].wide[r] = WideIntFromInt64(i64[r]);
			}
			slots_[slot].has_wide = true;
		}
		slots_[slot].wide[row] = val;
	}

	bool HasDictionary(uint8_t slot, BatchVectorBank bank) const noexcept override
	{
		return slots_[slot].dict[static_cast<size_t>(bank)].active;
	}
	uint8_t DictionarySourceSlot(uint8_t slot, BatchVectorBank bank) const noexcept override
	{
		return slots_[slot].dict[static_cast<size_t>(bank)].src_slot;
	}
	const uint16_t *DictionaryIndices(uint8_t slot, BatchVectorBank bank) const noexcept override
	{
		return slots_[slot].dict[static_cast<size_t>(bank)].indices.data();
	}
	void MaterializeDictionary(uint8_t slot, BatchVectorBank bank) override
	{
		auto &d = slots_[slot].dict[static_cast<size_t>(bank)];
		if (!d.active) return;
		const uint8_t src = d.src_slot;
		const uint16_t n = d.logical_count;
		const uint8_t *sn = EnsureNullsSlot(src);
		uint8_t *dn = EnsureNullsSlot(slot);
		for (uint16_t r = 0; r < n; ++r)
			dn[r] = sn[d.indices[r]];
		switch (bank)
		{
			case BatchVectorBank::INT32:
			{
				const int32_t *s = EnsureInt32Slot(src);
				int32_t *dst = EnsureInt32Slot(slot);
				for (uint16_t r = 0; r < n; ++r) dst[r] = s[d.indices[r]];
				break;
			}
			case BatchVectorBank::INT64:
			{
				const int64_t *s = EnsureInt64Slot(src);
				int64_t *dst = EnsureInt64Slot(slot);
				for (uint16_t r = 0; r < n; ++r) dst[r] = s[d.indices[r]];
				break;
			}
			case BatchVectorBank::DOUBLE:
			{
				const double *s = EnsureDoubleSlot(src);
				double *dst = EnsureDoubleSlot(slot);
				for (uint16_t r = 0; r < n; ++r) dst[r] = s[d.indices[r]];
				break;
			}
			case BatchVectorBank::STRING:
			{
				const EvalStringRef *s = EnsureStringSlot(src);
				EvalStringRef *dst = EnsureStringSlot(slot);
				for (uint16_t r = 0; r < n; ++r) dst[r] = s[d.indices[r]];
				break;
			}
		}
		d.active = false;
	}
	void SetDictionary(uint8_t slot,
					   BatchVectorBank bank,
					   uint8_t source_slot,
					   const uint16_t *indices,
					   uint16_t logical_count) override
	{
		auto &d = slots_[slot].dict[static_cast<size_t>(bank)];
		d.active = true;
		d.src_slot = source_slot;
		d.logical_count = logical_count;
		std::memcpy(d.indices.data(), indices, logical_count * sizeof(uint16_t));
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

	const LogicalType dec15_2 = LogicalType::Decimal(15, 2);
	const LogicalType dec30_6 = LogicalType::Decimal(30, 6);
	const LogicalType mul_res = yaap::ComputeDecimalBinaryResultType(
		NativeKernelId::kMulDec, dec15_2, dec15_2, false);
	assert(mul_res == LogicalType::Decimal(18, 4));
	const LogicalType div_const = yaap::ComputeDecimalBinaryResultType(
		NativeKernelId::kDivDec, dec15_2, dec15_2, true);
	assert(div_const == LogicalType::Decimal(18, 6));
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
	uint8_t *an = arena.EnsureNullsSlot(0);
	(void) an;
	int32_t *b = arena.EnsureInt32Slot(1);
	uint8_t *bn = arena.EnsureNullsSlot(1);
	(void) bn;
	a[0] = 10; b[0] = 20;
	a[1] = std::numeric_limits<int32_t>::max(); b[1] = 1;
	a[2] = -5; b[2] = 5;
	an[3] = 1; b[3] = 9;

	ExprProgram prog;
	uint16_t fn_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kAddI32Checked, "add_checked",
		{LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));
	SerializedExprStep step{};
	step.kind = StepKind::CALL_SCALAR;
	step.func_binding_idx = fn_add;
	step.out = StepOperand{2, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
	std::vector<StepOperand> add_args{
		StepOperand{0, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()},
		StepOperand{1, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()},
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
	arena.EnsureNullsSlot(3);
	double *db = arena.EnsureDoubleSlot(4);
	arena.EnsureNullsSlot(4);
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
		{LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::BOOLEAN,
		static_cast<uint64_t>(CmpKind::EQ)));
	uint16_t fn_gt = cmp_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpF64, "gt",
		{LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::BOOLEAN,
		static_cast<uint64_t>(CmpKind::GT)));
	std::vector<StepOperand> dargs{
		StepOperand{3, BatchVectorBank::DOUBLE, 0, 0, LogicalType::Double()},
		StepOperand{4, BatchVectorBank::DOUBLE, 0, 0, LogicalType::Double()},
	};
	SerializedExprStep ceq{};
	ceq.kind = StepKind::CALL_SCALAR;
	ceq.func_binding_idx = fn_eq;
	ceq.op_param = static_cast<uint64_t>(CmpKind::EQ);
	ceq.out = StepOperand{5, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
	cmp_prog.AppendStep(ceq, &dargs);
	SerializedExprStep cgt = ceq;
	cgt.func_binding_idx = fn_gt;
	cgt.op_param = static_cast<uint64_t>(CmpKind::GT);
	cgt.out = StepOperand{6, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
	cmp_prog.AppendStep(cgt, &dargs);
	cmp_prog.exprs.push_back(BoundExprDesc{0, 1, 5, 0, 0});
	cmp_prog.exprs.push_back(BoundExprDesc{1, 1, 6, 0, 0});
	cmp_prog.ResolveBindings();
	ExprExecutor::Execute(ctx, batch, cmp_prog);

	const int32_t *eq_out = arena.TryInt32Slot(5);
	const int32_t *gt_out = arena.TryInt32Slot(6);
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
	arena.EnsureNullsSlot(0);
	dates[0] = 0;       /* 2000-01-01 (Saturday = dow 6, doy 1) */
	dates[1] = 366;     /* 2001-01-01 (2000 was leap year!) */
	dates[2] = -10957;  /* 1970-01-01 -> epoch 0 */

	ExprProgram prog;
	uint16_t fn_yr = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kExtractDateField, "extract_date",
		{LogicalTypeId::DATE}, LogicalTypeId::BIGINT,
		static_cast<uint64_t>(DatetimeField::YEAR)));
	uint16_t fn_ep = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kExtractDateField, "extract_date",
		{LogicalTypeId::DATE}, LogicalTypeId::BIGINT,
		static_cast<uint64_t>(DatetimeField::EPOCH)));
	std::vector<StepOperand> dargs{StepOperand{0, BatchVectorBank::INT32, 0, 0, LogicalType::Date()}};

	SerializedExprStep s1{};
	s1.kind = StepKind::CALL_SCALAR;
	s1.func_binding_idx = fn_yr;
	s1.op_param = static_cast<uint64_t>(DatetimeField::YEAR);
	s1.out = StepOperand{1, BatchVectorBank::INT64, 0, 0, LogicalType::Bigint()};
	prog.AppendStep(s1, &dargs);

	SerializedExprStep s2 = s1;
	s2.func_binding_idx = fn_ep;
	s2.op_param = static_cast<uint64_t>(DatetimeField::EPOCH);
	s2.out = StepOperand{2, BatchVectorBank::INT64, 0, 0, LogicalType::Bigint()};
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
	arena.EnsureNullsSlot(3);
	dec[0] = 150;
	dec[1] = -150;
	dec[2] = 249;

	ExprProgram cprog;
	uint16_t fn_d2i = cprog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCastDecToInt, "cast",
		{LogicalTypeId::DECIMAL}, LogicalTypeId::INTEGER));
	std::vector<StepOperand> cargs{StepOperand{3, BatchVectorBank::INT64, 0, 0, LogicalType::Decimal(10, 2)}};
	SerializedExprStep sc{};
	sc.kind = StepKind::CALL_SCALAR;
	sc.func_binding_idx = fn_d2i;
	sc.out = StepOperand{4, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
	cprog.AppendStep(sc, &cargs);

	/* Cast int64 -> string */
	uint16_t fn_i2s = cprog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCastIntToStr, "cast",
		{LogicalTypeId::BIGINT}, LogicalTypeId::VARCHAR));
	std::vector<StepOperand> iargs{StepOperand{1, BatchVectorBank::INT64, 0, 0, LogicalType::Bigint()}};
	SerializedExprStep si{};
	si.kind = StepKind::CALL_SCALAR;
	si.func_binding_idx = fn_i2s;
	si.out = StepOperand{5, BatchVectorBank::STRING, 0, 0, LogicalType::Varchar()};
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
	uint8_t *cn = arena.EnsureNullsSlot(0);
	c[0] = 2; c[1] = 0; cn[2] = 1; c[3] = 5;

	/* Query expression: CASE WHEN c > 0 THEN 100 / c ELSE -1 END
	 * Div-by-zero on row 1 (c=0) MUST NOT execute because MASK_CASE_THEN masks it out! */
	ExprProgram prog;
	uint16_t fn_gt = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpI32, "gt",
		{LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::BOOLEAN,
		static_cast<uint64_t>(CmpKind::GT)));
	uint16_t fn_div = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kDivI32Checked, "divide_checked",
		{LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));

	StepOperand op_c{0, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
	StepOperand op_zero{1, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
	StepOperand op_cond{2, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
	StepOperand op_100{3, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
	StepOperand op_div{4, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
	StepOperand op_m1{5, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
	StepOperand op_out{6, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};

	/* step 0: MASK_CASE_BEGIN -> out slot 6 */
	SerializedExprStep s0{};
	s0.kind = StepKind::MASK_CASE_BEGIN;
	s0.out = op_out;
	prog.AppendStep(s0);

	/* step 1: op_zero = 0 */
	SerializedExprStep s1{};
	s1.kind = StepKind::CONST_INT32;
	s1.op_param = 0;
	s1.out = op_zero;
	prog.AppendStep(s1);

	/* step 2: op_cond = (op_c > 0) */
	SerializedExprStep s2{};
	s2.kind = StepKind::CALL_SCALAR;
	s2.func_binding_idx = fn_gt;
	s2.op_param = static_cast<uint64_t>(CmpKind::GT);
	s2.out = op_cond;
	std::vector<StepOperand> gt_args{op_c, op_zero};
	prog.AppendStep(s2, &gt_args);

	/* step 3: MASK_CASE_THEN(cond=op_cond, skip_offset=3 steps -> jump to step 6 if taken==0) */
	SerializedExprStep s3{};
	s3.kind = StepKind::MASK_CASE_THEN;
	s3.op_param = 3;  /* skip s4, s5, s6 */
	s3.out = op_out;
	std::vector<StepOperand> then_args{op_cond};
	prog.AppendStep(s3, &then_args);

	/* step 4: op_100 = 100 */
	SerializedExprStep s4{};
	s4.kind = StepKind::CONST_INT32;
	s4.op_param = 100;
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
	s6.op_param = 2;  /* if remaining==0 skip ELSE steps s7, s8 */
	s6.out = op_out;
	std::vector<StepOperand> commit_args{op_div};
	prog.AppendStep(s6, &commit_args);

	/* step 7: op_m1 = -1 */
	SerializedExprStep s7{};
	s7.kind = StepKind::CONST_INT32;
	s7.op_param = static_cast<uint64_t>(static_cast<int64_t>(-1));
	s7.out = op_m1;
	prog.AppendStep(s7);

	/* step 8: MASK_CASE_COMMIT_BRANCH(val=op_m1) -> out */
	SerializedExprStep s8{};
	s8.kind = StepKind::MASK_CASE_COMMIT_BRANCH;
	s8.op_param = 0;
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
	const uint8_t *on = arena.TryNullsSlot(op_out.slot);
	assert(on[0] == 0 && out[0] == 50);
	assert(on[1] == 0 && out[1] == -1);
	assert(on[2] == 0 && out[2] == -1);
	assert(on[3] == 0 && out[3] == 20);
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

	int32_t *a = arena.EnsureInt32Slot(0);
	uint8_t *an = arena.EnsureNullsSlot(0);
	(void) an;
	int32_t *b = arena.EnsureInt32Slot(1);
	uint8_t *bn = arena.EnsureNullsSlot(1);
	(void) bn;
	/* row0: FALSE AND NULL -> FALSE; row1: TRUE AND NULL -> NULL; row2: TRUE AND TRUE -> TRUE */
	a[0] = 0; bn[0] = 1;
	a[1] = 1; bn[1] = 1;
	a[2] = 1; b[2] = 1;

	ExprProgram prog;
	uint16_t fn_and = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kBoolAnd, "bool_and",
		{LogicalTypeId::BOOLEAN, LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN));
	SerializedExprStep s{};
	s.kind = StepKind::CALL_SCALAR;
	s.func_binding_idx = fn_and;
	s.out = StepOperand{2, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
	std::vector<StepOperand> args{
		StepOperand{0, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()},
		StepOperand{1, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()},
	};
	prog.AppendStep(s, &args);
	prog.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
	prog.ResolveBindings();
	ExprExecutor::Execute(ctx, batch, prog);

	const int32_t *out = arena.TryInt32Slot(2);
	const uint8_t *on = arena.TryNullsSlot(2);
	assert(on[0] == 0 && out[0] == 0);
	assert(on[1] == 1);
	assert(on[2] == 0 && out[2] == 1);
}

void
TestIntegerOverflowAndAliasing()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	auto make_bin_prog = [&](NativeKernelId kid, const char *name, LogicalTypeId tid, BatchVectorBank bank) {
		ExprProgram p;
		uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(kid, name, {tid, tid}, tid));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
		LogicalType lt = (bank == BatchVectorBank::INT32)
			? LogicalType::Integer()
			: ((bank == BatchVectorBank::INT64) ? LogicalType::Bigint() : LogicalType::Double());
		s.out = StepOperand{2, bank, 0, 0, lt};
		std::vector<StepOperand> args{
			StepOperand{0, bank, 0, 0, lt},
			StepOperand{1, bank, 0, 0, lt},
		};
		p.AppendStep(s, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		p.ResolveBindings();
		return p;
	};

	auto expect_throw = [&](NativeKernelId kid, const char *name, LogicalTypeId tid, BatchVectorBank bank,
							int64_t lv, int64_t rv, CoreErrorCode code) {
		TestEvalBatchArena arena;
		arena.phys_count = 4;
		EvalBatch batch{};
		batch.physical_count = 4;
		batch.arena = &arena;
		EvalCtx ctx{};
		if (bank == BatchVectorBank::INT32)
		{
			auto *a = arena.EnsureInt32Slot(0);
			auto *b = arena.EnsureInt32Slot(1);
			arena.EnsureNullsSlot(0);
			arena.EnsureNullsSlot(1);
			a[0] = 1; b[0] = 1;
			a[1] = static_cast<int32_t>(lv); b[1] = static_cast<int32_t>(rv);
		}
		else
		{
			auto *a = arena.EnsureInt64Slot(0);
			auto *b = arena.EnsureInt64Slot(1);
			arena.EnsureNullsSlot(0);
			arena.EnsureNullsSlot(1);
			a[0] = 1; b[0] = 1;
			a[1] = lv; b[1] = rv;
		}
		ExprProgram p = make_bin_prog(kid, name, tid, bank);
		bool caught = false;
		try { ExprExecutor::Execute(ctx, batch, p); }
		catch (const CoreEvalError &e) { assert(e.code() == code); caught = true; }
		assert(caught);
	};

	expect_throw(NativeKernelId::kAddI32Checked, "add", LogicalTypeId::INTEGER, BatchVectorBank::INT32,
				 std::numeric_limits<int32_t>::max(), 1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kSubI32Checked, "sub", LogicalTypeId::INTEGER, BatchVectorBank::INT32,
				 std::numeric_limits<int32_t>::min(), 1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kMulI32Checked, "mul", LogicalTypeId::INTEGER, BatchVectorBank::INT32,
				 std::numeric_limits<int32_t>::min(), -1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kDivI32Checked, "div", LogicalTypeId::INTEGER, BatchVectorBank::INT32,
				 std::numeric_limits<int32_t>::min(), -1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kDivI32Checked, "div", LogicalTypeId::INTEGER, BatchVectorBank::INT32,
				 10, 0, CoreErrorCode::DIVISION_BY_ZERO);
	expect_throw(NativeKernelId::kModI32Checked, "mod", LogicalTypeId::INTEGER, BatchVectorBank::INT32,
				 10, 0, CoreErrorCode::DIVISION_BY_ZERO);

	expect_throw(NativeKernelId::kAddI64Checked, "add", LogicalTypeId::BIGINT, BatchVectorBank::INT64,
				 std::numeric_limits<int64_t>::max(), 1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kSubI64Checked, "sub", LogicalTypeId::BIGINT, BatchVectorBank::INT64,
				 std::numeric_limits<int64_t>::min(), 1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kMulI64Checked, "mul", LogicalTypeId::BIGINT, BatchVectorBank::INT64,
				 std::numeric_limits<int64_t>::min(), -1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kDivI64Checked, "div", LogicalTypeId::BIGINT, BatchVectorBank::INT64,
				 std::numeric_limits<int64_t>::min(), -1, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
	expect_throw(NativeKernelId::kDivI64Checked, "div", LogicalTypeId::BIGINT, BatchVectorBank::INT64,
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
		ExprProgram p32 = make_bin_prog(NativeKernelId::kModI32Checked, "mod", LogicalTypeId::INTEGER, BatchVectorBank::INT32);
		ExprExecutor::Execute(ctx, batch, p32);
		assert(arena.TryNullsSlot(2)[0] == 0 && arena.TryInt32Slot(2)[0] == 0);
		assert(arena.TryInt32Slot(2)[1] == -1);

		auto *a64 = arena.EnsureInt64Slot(0);
		auto *b64 = arena.EnsureInt64Slot(1);
		a64[0] = std::numeric_limits<int64_t>::min(); b64[0] = -1;
		a64[1] = 17; b64[1] = 5;
		ExprProgram p64 = make_bin_prog(NativeKernelId::kModI64Checked, "mod", LogicalTypeId::BIGINT, BatchVectorBank::INT64);
		ExprExecutor::Execute(ctx, batch, p64);
		assert(arena.TryNullsSlot(2)[0] == 0 && arena.TryInt64Slot(2)[0] == 0);
		assert(arena.TryInt64Slot(2)[1] == 2);
	}

	/* Unary NEG / ABS overflow and inactive/null non-throw + DivideByZero Float */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 4;
		EvalBatch batch{4, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		auto *a32 = arena.EnsureInt32Slot(0);
		auto *an = arena.EnsureNullsSlot(0);
		a32[0] = std::numeric_limits<int32_t>::min(); an[0] = 1; /* NULL row must not throw */
		a32[1] = std::numeric_limits<int32_t>::min(); an[1] = 0; /* Filtered out row must not throw */
		a32[2] = -42; an[2] = 0;
		a32[3] = 10; an[3] = 0;
		uint16_t sel[3] = {0, 2, 3}; /* 75% selected -> IsDenseForArithmetic is true! */
		batch.has_selection = true;
		batch.sel_rows = sel;
		batch.sel_count = 3;

		ExprProgram pneg;
		uint16_t fn_neg = pneg.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kNegI32Checked, "neg", {LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fn_neg;
		s.out = StepOperand{1, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
		std::vector<StepOperand> args{StepOperand{0, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()}};
		pneg.AppendStep(s, &args);
		pneg.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		pneg.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, pneg);
		assert(arena.TryNullsSlot(1)[0] == 1);
		assert(arena.TryInt32Slot(1)[2] == 42 && arena.TryInt32Slot(1)[3] == -10);

		/* Now activate row 1 with ABS(INT32_MIN) -> must throw */
		ExprProgram pabs;
		SerializedExprStep s_abs = s;
		s_abs.func_binding_idx = pabs.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAbsI32Checked, "abs", {LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));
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
		auto *bn = arena.EnsureNullsSlot(1);
		da[0] = 10.0; db[0] = 2.0; bn[0] = 0;
		da[1] = 10.0; db[1] = 0.0; bn[1] = 1; /* NULL denominator -> NULL, no throw */
		da[2] = 10.0; db[2] = 0.0; bn[2] = 0; /* Inactive -> no throw */
		da[3] = 9.0;  db[3] = 3.0; bn[3] = 0;
		uint16_t sel[2] = {0, 1};
		batch.has_selection = true;
		batch.sel_rows = sel;
		batch.sel_count = 2;
		ExprProgram pf = make_bin_prog(NativeKernelId::kDivF64, "div", LogicalTypeId::DOUBLE, BatchVectorBank::DOUBLE);
		ExprExecutor::Execute(ctx, batch, pf);
		assert(arena.TryDoubleSlot(2)[0] == 5.0);
		assert(arena.TryNullsSlot(2)[1] == 1);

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
		auto *an = arena.EnsureNullsSlot(0);
		auto *bn = arena.EnsureNullsSlot(1);
		for (uint16_t i = 0; i < N; ++i)
		{
			a[i] = static_cast<int32_t>(i * 10);
			b[i] = static_cast<int32_t>(i + 5);
			an[i] = (i == 3) ? 1 : 0;
			bn[i] = (i == 9) ? 1 : 0;
		}
		auto run_inplace = [&](uint8_t out_slot, uint8_t l_slot, uint8_t r_slot) {
			ExprProgram p;
			uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kAddI32Checked, "add", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = fid;
			s.out = StepOperand{out_slot, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
			std::vector<StepOperand> args{
				StepOperand{l_slot, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()},
				StepOperand{r_slot, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()},
			};
			p.AppendStep(s, &args);
			p.exprs.push_back(BoundExprDesc{0, 1, out_slot, 0, 0});
			p.ResolveBindings();
			ExprExecutor::Execute(ctx, batch, p);
		};
		run_inplace(0, 0, 1); /* out == lhs */
		for (uint16_t i = 0; i < N; ++i)
		{
			if (i == 3 || i == 9) assert(arena.TryNullsSlot(0)[i] == 1);
			else assert(arena.TryNullsSlot(0)[i] == 0 && arena.TryInt32Slot(0)[i] == static_cast<int32_t>(i * 10 + i + 5));
		}
		/* Overflow on in-place out == both */
		a[50] = 1 << 30;
		an[50] = 0;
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
		auto *an = arena.EnsureNullsSlot(0);
		for (uint16_t i = 0; i < N; ++i)
		{
			a[i] = static_cast<int64_t>(i);
			an[i] = (i == 5) ? 1 : 0;
		}
		a[5] = std::numeric_limits<int64_t>::max();  /* NULL active row */
		a[95] = std::numeric_limits<int64_t>::max(); /* Inactive row */
		arena.SetInt64Constant(1, 10, false);

		EvalCtx ctx{};
		ExprProgram pcc = make_bin_prog(NativeKernelId::kMulI64Checked, "mul", LogicalTypeId::BIGINT, BatchVectorBank::INT64);
		ExprExecutor::Execute(ctx, batch, pcc);
		assert(arena.TryNullsSlot(2)[5] == 1);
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
		auto *an = arena.EnsureNullsSlot(0);
		arena.EnsureNullsSlot(1);
		da[0] = qnan;    db[0] = pos_inf; an[0] = 0; /* NaN > +Inf */
		da[1] = qnan;    db[1] = qnan;    an[1] = 1; /* NULL row with NaN -> NULL */
		da[2] = neg_inf; db[2] = pos_inf; an[2] = 0; /* -Inf < +Inf */
		da[3] = -0.0;    db[3] = 0.0;     an[3] = 0; /* -0.0 == +0.0 */
		da[4] = qnan;    db[4] = 0.0;     an[4] = 0; /* NaN != 0.0 */

		auto run_cmp = [&](CmpKind kind, uint8_t lslot, uint8_t rslot, uint8_t oslot) {
			ExprProgram p;
			uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpF64, "cmp", {LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::BOOLEAN,
				static_cast<uint64_t>(kind)));
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = fid;
			s.op_param = static_cast<uint64_t>(kind);
			s.out = StepOperand{oslot, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
			std::vector<StepOperand> args{
				StepOperand{lslot, BatchVectorBank::DOUBLE, 0, 0, LogicalType::Double()},
				StepOperand{rslot, BatchVectorBank::DOUBLE, 0, 0, LogicalType::Double()},
			};
			p.AppendStep(s, &args);
			p.exprs.push_back(BoundExprDesc{0, 1, oslot, 0, 0});
			p.ResolveBindings();
			ExprExecutor::Execute(ctx, batch, p);
		};

		run_cmp(CmpKind::GT, 0, 1, 2);
		assert(arena.TryNullsSlot(2)[0] == 0 && arena.TryInt32Slot(2)[0] == 1);
		assert(arena.TryNullsSlot(2)[1] == 1);
		assert(arena.TryInt32Slot(2)[2] == 0 && arena.TryInt32Slot(2)[4] == 1);

		run_cmp(CmpKind::NE, 0, 0, 2);
		assert(arena.TryNullsSlot(2)[0] == 0 && arena.TryInt32Slot(2)[0] == 0); /* NaN != NaN -> false */

		/* ColxConst with NaN rhs and ConstxCol with NaN lhs, plus sparse selection */
		arena.SetDoubleConstant(3, qnan, false);
		run_cmp(CmpKind::EQ, 0, 3, 2);
		assert(arena.TryInt32Slot(2)[0] == 1 && arena.TryNullsSlot(2)[1] == 1 && arena.TryInt32Slot(2)[2] == 0);
		run_cmp(CmpKind::GT, 3, 0, 2);
		assert(arena.TryInt32Slot(2)[0] == 0 && arena.TryInt32Slot(2)[2] == 1);

		uint16_t sparse[2] = {0, 3};
		batch.has_selection = true;
		batch.sel_rows = sparse;
		batch.sel_count = 2;
		run_cmp(CmpKind::EQ, 0, 1, 2);
		assert(arena.TryInt32Slot(2)[0] == 0 && arena.TryInt32Slot(2)[3] == 1);
	}

	/* Unsigned UINT32 comparison: 0x80000001u > 1u */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		auto *u64 = arena.EnsureInt64Slot(0);
		auto *v64 = arena.EnsureInt64Slot(1);
		arena.EnsureNullsSlot(0);
		arena.EnsureNullsSlot(1);
		u64[0] = static_cast<int64_t>(0x80000001u); v64[0] = 1;
		u64[1] = static_cast<int64_t>(0xFFFFFFFFu); v64[1] = 0;
		u64[2] = 5; v64[2] = 5;

		ExprProgram p;
		uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpU32, "gt", {LogicalTypeId::UINTEGER, LogicalTypeId::UINTEGER}, LogicalTypeId::BOOLEAN,
			static_cast<uint64_t>(CmpKind::GT)));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
		s.op_param = static_cast<uint64_t>(CmpKind::GT);
		s.out = StepOperand{2, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
		std::vector<StepOperand> args{
			StepOperand{0, BatchVectorBank::INT64, 0, 0, LogicalType::UInteger()},
			StepOperand{1, BatchVectorBank::INT64, 0, 0, LogicalType::UInteger()},
		};
		p.AppendStep(s, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		p.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p);
		assert(arena.TryInt32Slot(2)[0] == 1 && arena.TryInt32Slot(2)[1] == 1 && arena.TryInt32Slot(2)[2] == 0);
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
		auto *an = arena.EnsureNullsSlot(0);
		arena.EnsureNullsSlot(1);
		for (uint16_t i = 0; i < n; ++i)
		{
			a[i] = static_cast<int32_t>(i * 3 - 500);
			b[i] = static_cast<int32_t>(i - 200);
			an[i] = (i % 19 == 0) ? 1 : 0;
		}
		ExprProgram p;
		uint16_t f_add = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "add", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));
		uint16_t f_cmp = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "lt", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::BOOLEAN,
			static_cast<uint64_t>(CmpKind::LT)));
		uint16_t f_cast = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastIntToInt, "cast", {LogicalTypeId::INTEGER}, LogicalTypeId::BIGINT));

		StepOperand oa{0, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
		StepOperand ob{1, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
		StepOperand oadd{2, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
		StepOperand ocmp{3, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
		StepOperand ocast{4, BatchVectorBank::INT64, 0, 0, LogicalType::Bigint()};

		SerializedExprStep s0{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, oadd, 0, 0, 0};
		std::vector<StepOperand> ab{oa, ob};
		p.AppendStep(s0, &ab);
		SerializedExprStep s1{StepKind::CALL_SCALAR, 0, f_cmp, {}, 0, 0, ocmp, 0, 0, static_cast<uint64_t>(CmpKind::LT)};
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
				assert(arena.TryNullsSlot(3)[i] == 1 && arena.TryNullsSlot(4)[i] == 1);
			}
			else
			{
				const int32_t sum = static_cast<int32_t>(a[i] + b[i]);
				assert(arena.TryNullsSlot(3)[i] == 0 && arena.TryInt32Slot(3)[i] == (sum < b[i] ? 1 : 0));
				assert(arena.TryNullsSlot(4)[i] == 0 && arena.TryInt64Slot(4)[i] == static_cast<int64_t>(sum));
			}
		}
	}

	/* Const x Const and Const NULL under active_rows_override keep inactive rows untouched */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 4;
		EvalBatch batch{4, false, nullptr, 0, &arena};
		auto *out = arena.EnsureInt32Slot(2);
		auto *on = arena.EnsureNullsSlot(2);
		for (int i = 0; i < 4; ++i) { out[i] = 777; on[i] = 0; }
		arena.SetInt32Constant(0, 10, false);
		arena.SetInt32Constant(1, 25, false);

		uint16_t active[2] = {1, 3};
		EvalCtx ctx{};
		ctx.active_rows_override = active;
		ctx.active_count_override = 2;

		ExprProgram p;
		uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "add", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
		s.out = StepOperand{2, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
		std::vector<StepOperand> args{
			StepOperand{0, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()},
			StepOperand{1, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()},
		};
		p.AppendStep(s, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		p.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p);
		assert(!arena.IsConstant(2));
		assert(out[0] == 777 && out[1] == 35 && out[2] == 777 && out[3] == 35);
		assert(on[0] == 0 && on[1] == 0 && on[2] == 0 && on[3] == 0);

		arena.SetInt32Constant(1, 0, true);
		ExprExecutor::Execute(ctx, batch, p);
		assert(on[0] == 0 && on[1] == 1 && on[2] == 0 && on[3] == 1);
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
		arena.EnsureNullsSlot(0);
		ts[0] = -1LL;               /* -1 us -> day -1 */
		ts[1] = -86400000000LL;     /* -1 day -> day -1 */
		ts[2] = -86400000001LL;     /* -1 day - 1 us -> day -2 */

		ExprProgram p;
		uint16_t f_t2d = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastTimestampToDate, "date", {LogicalTypeId::TIMESTAMP}, LogicalTypeId::DATE));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = f_t2d;
		s.out = StepOperand{1, BatchVectorBank::INT32, 0, 0, LogicalType::Date()};
		std::vector<StepOperand> args{StepOperand{0, BatchVectorBank::INT64, 0, 0, LogicalType::Timestamp()}};
		p.AppendStep(s, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		p.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p);
		assert(arena.TryInt32Slot(1)[0] == -1 && arena.TryInt32Slot(1)[1] == -1 && arena.TryInt32Slot(1)[2] == -2);

		/* CastDateToTimestamp overflow */
		arena.SetInt32Constant(2, std::numeric_limits<int32_t>::max(), false);
		ExprProgram p2;
		uint16_t f_d2t = p2.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastDateToTimestamp, "timestamp", {LogicalTypeId::DATE}, LogicalTypeId::TIMESTAMP));
		SerializedExprStep s2{StepKind::CALL_SCALAR, 0, f_d2t, {}, 0, 0, StepOperand{3, BatchVectorBank::INT64, 0, 0, LogicalType::Timestamp()}, 0, 0, 0};
		std::vector<StepOperand> a2{StepOperand{2, BatchVectorBank::INT32, 0, 0, LogicalType::Date()}};
		p2.AppendStep(s2, &a2);
		p2.exprs.push_back(BoundExprDesc{0, 1, 3, 0, 0});
		p2.ResolveBindings();
		bool caught_dt_ov = false;
		try { ExprExecutor::Execute(ctx, batch, p2); }
		catch (const CoreEvalError &e) { assert(e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE); caught_dt_ov = true; }
		assert(caught_dt_ov);

		/* DateAddDays & DateSubDays */
		auto *d1 = arena.EnsureInt32Slot(4);
		auto *d2 = arena.EnsureInt32Slot(5);
		d1[0] = 100; d2[0] = 5;
		d1[1] = -10; d2[1] = 20;
		d1[2] = 0;   d2[2] = -3;
		ExprProgram p3;
		uint16_t f_dadd = p3.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDateAddDays, "date_pli", {LogicalTypeId::DATE, LogicalTypeId::INTEGER}, LogicalTypeId::DATE));
		uint16_t f_dsub = p3.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDateSubDays, "date_mii", {LogicalTypeId::DATE, LogicalTypeId::INTEGER}, LogicalTypeId::DATE));
		StepOperand od1{4, BatchVectorBank::INT32, 0, 0, LogicalType::Date()};
		StepOperand od2{5, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
		StepOperand oadd{6, BatchVectorBank::INT32, 0, 0, LogicalType::Date()};
		StepOperand osub{7, BatchVectorBank::INT32, 0, 0, LogicalType::Date()};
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
		auto *a = arena.EnsureInt32Slot(0);
		auto *b = arena.EnsureInt32Slot(1);
		auto *an = arena.EnsureNullsSlot(0);
		auto *bn = arena.EnsureNullsSlot(1);
		for (uint16_t i = 0; i < N; ++i)
		{
			const uint16_t la = static_cast<uint16_t>(i % 3);
			const uint16_t lb = static_cast<uint16_t>((i / 3) % 3);
			an[i] = (la == 2) ? 1 : 0; a[i] = (la == 1) ? 1 : 0;
			bn[i] = (lb == 2) ? 1 : 0; b[i] = (lb == 1) ? 1 : 0;
		}
		ExprProgram p;
		uint16_t f_and = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolAnd, "and", {LogicalTypeId::BOOLEAN, LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN));
		uint16_t f_or = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolOr, "or", {LogicalTypeId::BOOLEAN, LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN));
		uint16_t f_not = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolNot, "not", {LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN));
		uint16_t f_isn = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kIsNull, "isnull", {LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN));
		uint16_t f_inn = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kIsNotNull, "isnotnull", {LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN));

		StepOperand oa{0, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
		StepOperand ob{1, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
		StepOperand oand{2, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
		StepOperand oor{3, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
		StepOperand onot{4, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
		StepOperand oinn{5, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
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
		std::vector<uint8_t> orig_an(an, an + N);
		std::vector<int32_t> orig_a(a, a + N);
		ExprExecutor::Execute(ctx, batch, p);

		for (uint16_t i = 0; i < N; ++i)
		{
			const bool ln = orig_an[i] != 0, rn = bn[i] != 0;
			const bool lv = orig_a[i] != 0, rv = b[i] != 0;
			if ((!ln && !lv) || (!rn && !rv))
				assert(arena.TryNullsSlot(2)[i] == 0 && arena.TryInt32Slot(2)[i] == 0);
			else if (ln || rn)
				assert(arena.TryNullsSlot(2)[i] == 1);
			else
				assert(arena.TryNullsSlot(2)[i] == 0 && arena.TryInt32Slot(2)[i] == 1);

			if ((!ln && lv) || (!rn && rv))
				assert(arena.TryNullsSlot(3)[i] == 0 && arena.TryInt32Slot(3)[i] == 1);
			else if (ln || rn)
				assert(arena.TryNullsSlot(3)[i] == 1);
			else
				assert(arena.TryNullsSlot(3)[i] == 0 && arena.TryInt32Slot(3)[i] == 0);

			if (ln) assert(arena.TryNullsSlot(4)[i] == 1);
			else assert(arena.TryNullsSlot(4)[i] == 0 && arena.TryInt32Slot(4)[i] == (!lv ? 1 : 0));

			assert(arena.TryNullsSlot(5)[i] == 0 && arena.TryInt32Slot(5)[i] == (ln ? 0 : 1));
			assert(arena.TryNullsSlot(0)[i] == 0 && arena.TryInt32Slot(0)[i] == (ln ? 1 : 0));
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
TestPhase1ATypesConjunctionWide128AndSparse()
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
			assert(c_clone->value == c->value && c_clone->logical_type == LogicalType::Boolean());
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

	/* E3 / T2: Flat Wide128 buffers + lazy promotion + arithmetic/cmp/cast/copy */
	{
		const uint16_t N = 4;
		TestEvalBatchArena arena;
		arena.phys_count = N;
		EvalBatch batch{N, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		const LogicalType dec2 = LogicalType::Decimal(38, 2);
		const LogicalType dec4 = LogicalType::Decimal(38, 4);

		int64_t *a64 = arena.EnsureInt64Slot(0);
		int64_t *b64 = arena.EnsureInt64Slot(1);
		uint8_t *an = arena.EnsureNullsSlot(0);
		uint8_t *bn = arena.EnsureNullsSlot(1);
		const int64_t big = std::numeric_limits<int64_t>::max() - 10;
		a64[0] = 150; b64[0] = 250; an[0] = 0; bn[0] = 0;
		a64[1] = 300; b64[1] = -50; an[1] = 0; bn[1] = 0;
		a64[2] = big; b64[2] = big; an[2] = 0; bn[2] = 0; /* overflows int64 on add! */
		a64[3] = 999; b64[3] = 1;   an[3] = 1; bn[3] = 0;

		ExprProgram prog;
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddDec, "add", {LogicalTypeId::DECIMAL, LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL));
		const uint16_t f_neg = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kNegDec, "neg", {LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL));
		const uint16_t f_gt = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpDec, "gt", {LogicalTypeId::DECIMAL, LogicalTypeId::DECIMAL}, LogicalTypeId::BOOLEAN,
			static_cast<uint64_t>(CmpKind::GT)));
		const uint16_t f_cast4 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastDecToDec, "cast_dec", {LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL));
		const uint16_t f_sub = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kSubDec, "sub", {LogicalTypeId::DECIMAL, LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL));

		StepOperand oa{0, BatchVectorBank::INT64, 0, 0, dec2};
		StepOperand ob{1, BatchVectorBank::INT64, 0, 0, dec2};
		StepOperand oadd{2, BatchVectorBank::INT64, 0, 0, dec2};
		StepOperand oneg{3, BatchVectorBank::INT64, 0, 0, dec2};
		StepOperand ogt{4, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
		StepOperand ocast{5, BatchVectorBank::INT64, 0, 0, dec4};
		StepOperand ocopy{6, BatchVectorBank::INT64, 0, 0, dec2};
		StepOperand osub{7, BatchVectorBank::INT64, 0, 0, dec2};

		std::vector<StepOperand> add_args{oa, ob};
		std::vector<StepOperand> neg_args{oadd};
		std::vector<StepOperand> gt_args{oadd, oa};
		std::vector<StepOperand> cast_args{oadd};
		std::vector<StepOperand> copy_args{oadd};
		std::vector<StepOperand> sub_args{oadd, oa};

		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, oadd, 0, 0, 0}, &add_args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_neg, {}, 0, 0, oneg, 0, 0, 0}, &neg_args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_gt, {}, 0, 0, ogt, 0, 0, static_cast<uint64_t>(CmpKind::GT)}, &gt_args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_cast4, {}, 0, 0, ocast, 0, 0, 0}, &cast_args);
		prog.AppendStep(SerializedExprStep{StepKind::COPY_SLOT, 0, 0, {}, 0, 0, ocopy, 0, 0, 0}, &copy_args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_sub, {}, 0, 0, osub, 0, 0, 0}, &sub_args);
		prog.exprs.push_back(BoundExprDesc{0, 6, 7, 2, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);

		const NumericWideInt expected2 = WideIntFromInt64(big) + WideIntFromInt64(big);
		const NumericWideInt *w2 = arena.TryWide128Slot(2);
		const NumericWideInt *w3 = arena.TryWide128Slot(3);
		const NumericWideInt *w5 = arena.TryWide128Slot(5);
		const NumericWideInt *w6 = arena.TryWide128Slot(6);
		const NumericWideInt *w7 = arena.TryWide128Slot(7);
		assert(w2 != nullptr && w3 != nullptr && w5 != nullptr && w6 != nullptr && w7 != nullptr);

		assert(arena.TryNullsSlot(2)[0] == 0 && w2[0] == WideIntFromInt64(400));
		assert(arena.TryNullsSlot(2)[1] == 0 && w2[1] == WideIntFromInt64(250));
		assert(arena.TryNullsSlot(2)[2] == 0 && w2[2] == expected2);
		assert(arena.TryNullsSlot(2)[3] == 1);

		assert(arena.TryNullsSlot(3)[2] == 0 && w3[2] == -expected2);
		assert(arena.TryNullsSlot(4)[0] == 0 && arena.TryInt32Slot(4)[0] == 1);
		assert(arena.TryNullsSlot(4)[1] == 0 && arena.TryInt32Slot(4)[1] == 0);
		assert(arena.TryNullsSlot(4)[2] == 0 && arena.TryInt32Slot(4)[2] == 1);
		assert(arena.TryNullsSlot(4)[3] == 1);
		assert(arena.TryNullsSlot(5)[2] == 0 && w5[2] == expected2 * WideIntFromInt64(100));
		assert(arena.TryNullsSlot(6)[2] == 0 && w6[2] == expected2);
		assert(arena.TryNullsSlot(7)[0] == 0 && w7[0] == WideIntFromInt64(250));
		assert(arena.TryNullsSlot(7)[2] == 0 && w7[2] == WideIntFromInt64(big));

		/* CastDecToInt using flat TryWide128Slot on selected non-overflow rows */
		uint16_t sel_fit[2] = {0, 1};
		EvalBatch fit_batch{N, true, sel_fit, 2, &arena};
		ExprProgram p_i64;
		const uint16_t f_d2i = p_i64.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastDecToInt, "cast_i64", {LogicalTypeId::DECIMAL}, LogicalTypeId::BIGINT));
		StepOperand oi64{8, BatchVectorBank::INT64, 0, 0, LogicalType::Bigint()};
		std::vector<StepOperand> d2i_args{oadd};
		p_i64.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_d2i, {}, 0, 0, oi64, 0, 0, 0}, &d2i_args);
		p_i64.exprs.push_back(BoundExprDesc{0, 1, 8, 0, 0});
		p_i64.ResolveBindings();
		ExprExecutor::Execute(ctx, fit_batch, p_i64);
		assert(arena.TryNullsSlot(8)[0] == 0 && arena.TryInt64Slot(8)[0] == 4);
		assert(arena.TryNullsSlot(8)[1] == 0 && arena.TryInt64Slot(8)[1] == 3);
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
		uint8_t *dan = arena.EnsureNullsSlot(0);
		uint8_t *dbn = arena.EnsureNullsSlot(1);
		int32_t *ia = arena.EnsureInt32Slot(2);
		int32_t *ib = arena.EnsureInt32Slot(3);
		uint8_t *ian = arena.EnsureNullsSlot(2);
		uint8_t *ibn = arena.EnsureNullsSlot(3);
		for (uint16_t i = 0; i < N; ++i)
		{
			da[i] = 1.5; db[i] = 2.5; dan[i] = 0; dbn[i] = 0;
			ia[i] = std::numeric_limits<int32_t>::min(); ib[i] = -1; /* would throw if executed on inactive row 0! */
			ian[i] = 0; ibn[i] = 0;
		}
		da[1] = 10.0; db[1] = 3.0; da[5] = 20.0; dbn[5] = 1;
		ia[1] = 42; ib[1] = 7; ia[5] = 9; ibn[5] = 1;

		ExprProgram pv;
		const uint16_t f_addf = pv.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddF64, "add", {LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE));
		const uint16_t f_divi = pv.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));
		const uint16_t f_i2d = pv.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastIntToFloat, "i2d", {LogicalTypeId::INTEGER}, LogicalTypeId::DOUBLE));

		StepOperand oda{0, BatchVectorBank::DOUBLE, 0, 0, LogicalType::Double()};
		StepOperand odb{1, BatchVectorBank::DOUBLE, 0, 0, LogicalType::Double()};
		StepOperand oia{2, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
		StepOperand oib{3, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
		StepOperand odf{4, BatchVectorBank::DOUBLE, 0, 0, LogicalType::Double()};
		StepOperand odiv{5, BatchVectorBank::INT32, 0, 0, LogicalType::Integer()};
		StepOperand oi2d{6, BatchVectorBank::DOUBLE, 0, 0, LogicalType::Double()};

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
		assert(arena.TryNullsSlot(4)[1] == 0 && arena.TryDoubleSlot(4)[1] == 13.0);
		assert(arena.TryNullsSlot(4)[5] == 1);
		assert(arena.TryNullsSlot(5)[1] == 0 && arena.TryInt32Slot(5)[1] == 6);
		assert(arena.TryNullsSlot(5)[5] == 1);
		assert(arena.TryNullsSlot(6)[1] == 0 && arena.TryDoubleSlot(6)[1] == 6.0);
		assert(arena.TryNullsSlot(6)[5] == 1);

		/* 12.5% selection (branchless sparse path) */
		da[1] = 7.0; db[1] = 4.0; ia[1] = -84; ib[1] = 7;
		ExprExecutor::Execute(plain_ctx, b1, pv);
		assert(arena.TryNullsSlot(4)[1] == 0 && arena.TryDoubleSlot(4)[1] == 11.0);
		assert(arena.TryNullsSlot(5)[1] == 0 && arena.TryInt32Slot(5)[1] == -12);
		assert(arena.TryNullsSlot(6)[1] == 0 && arena.TryDoubleSlot(6)[1] == -12.0);

		/* StringBytesCmpKernelFn with selection and poisoned inactive string slots */
		EvalStringRef *sa = arena.EnsureStringSlot(7);
		uint8_t *san = arena.EnsureNullsSlot(7);
		const char *long_s = "alpha_long_string_match";
		const EvalStringRef valid_ref = arena.StoreStringBytes(long_s, static_cast<uint32_t>(std::strlen(long_s)));
		for (uint16_t i = 0; i < N; ++i)
		{
			sa[i] = EvalStringRef{9999, 9999999, 0}; /* invalid offset/len on inactive rows */
			san[i] = 0;
		}
		sa[1] = valid_ref; san[1] = 0;
		sa[5] = valid_ref; san[5] = 1; /* NULL active row */

		ExprProgram ps;
		const uint16_t f_streq = ps.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpStrEqNe, "eq", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN,
			static_cast<uint64_t>(CmpKind::EQ)));
		StepOperand osa{7, BatchVectorBank::STRING, 0, 0, LogicalType::Varchar()};
		StepOperand oconst{8, BatchVectorBank::STRING, 0, 0, LogicalType::Varchar()};
		StepOperand osout{9, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
		SerializedExprStep s_const{};
		s_const.kind = StepKind::CONST_BYTES;
		s_const.out = oconst;
		s_const.const_len = static_cast<uint32_t>(std::strlen(long_s));
		s_const.const_offset = ps.AppendConstBytes(long_s, s_const.const_len);
		ps.AppendStep(s_const);
		std::vector<StepOperand> eq_args{osa, oconst};
		ps.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_streq, {}, 0, 0, osout, 0, 0, static_cast<uint64_t>(CmpKind::EQ)}, &eq_args);
		ps.exprs.push_back(BoundExprDesc{0, 2, 9, 0, 0});
		ps.ResolveBindings();

		ExprExecutor::Execute(plain_ctx, b2, ps);
		assert(arena.TryNullsSlot(9)[1] == 0 && arena.TryInt32Slot(9)[1] == 1);
		assert(arena.TryNullsSlot(9)[5] == 1);

		ExprExecutor::Execute(plain_ctx, b1, ps);
		assert(arena.TryNullsSlot(9)[1] == 0 && arena.TryInt32Slot(9)[1] == 1);
	}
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
	TestPhase1ATypesConjunctionWide128AndSparse();
	std::printf("yaap_core_unit: ALL TESTS PASSED\n");
	return 0;
}
