#include "expression/eval_batch.hpp"
#include "expression/expression.hpp"
#include "expression/expr_executor.hpp"
#include "functions/function_registry.hpp"
#include "types/logical_type.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace yaap::core;

namespace {

static constexpr uint16_t kBenchCap = 2048;
static constexpr size_t kMaxSlots = 16;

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
	std::array<uint16_t, kBenchCap> indices{};
};

class alignas(64) BenchEvalBatchArena final : public EvalBatchArena {
public:
	uint16_t phys_count = kBenchCap;
	std::vector<char> string_arena;

	struct SlotBufs {
		alignas(64) std::array<int32_t, kBenchCap> i32{};
		alignas(64) std::array<int64_t, kBenchCap> i64{};
		alignas(64) std::array<double, kBenchCap> dbl{};
		alignas(64) std::array<EvalStringRef, kBenchCap> str{};
		alignas(64) std::array<uint8_t, kBenchCap> nulls{};
		bool has_i32 = false;
		bool has_i64 = false;
		bool has_dbl = false;
		bool has_str = false;
		bool has_nulls = false;
		bool has_wide = false;
		std::vector<NumericWideInt> wide;
		ConstSlotState c{};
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
		slots_[slot].has_i32 = true;
		return slots_[slot].i32.data();
	}
	int64_t *EnsureInt64Slot(uint8_t slot) override
	{
		slots_[slot].has_i64 = true;
		return slots_[slot].i64.data();
	}
	double *EnsureDoubleSlot(uint8_t slot) override
	{
		slots_[slot].has_dbl = true;
		return slots_[slot].dbl.data();
	}
	EvalStringRef *EnsureStringSlot(uint8_t slot) override
	{
		slots_[slot].has_str = true;
		return slots_[slot].str.data();
	}
	uint8_t *EnsureNullsSlot(uint8_t slot) override
	{
		slots_[slot].has_nulls = true;
		return slots_[slot].nulls.data();
	}

	const int32_t *TryInt32Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_i32 ? slots_[slot].i32.data() : nullptr;
	}
	const int64_t *TryInt64Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_i64 ? slots_[slot].i64.data() : nullptr;
	}
	const double *TryDoubleSlot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_dbl ? slots_[slot].dbl.data() : nullptr;
	}
	const EvalStringRef *TryStringSlot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_str ? slots_[slot].str.data() : nullptr;
	}
	const uint8_t *TryNullsSlot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_nulls ? slots_[slot].nulls.data() : nullptr;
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
		slots_[slot].c = ConstSlotState{true, is_null, false, BatchVectorBank::INT32, val, 0, WideIntFromInt64(0), 0.0, {}};
	}
	void SetInt64Constant(uint8_t slot, int64_t val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{true, is_null, false, BatchVectorBank::INT64, 0, val, WideIntFromInt64(0), 0.0, {}};
	}
	void SetWide128Constant(uint8_t slot, NumericWideInt val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{true, is_null, !is_null, BatchVectorBank::INT64, 0, 0, val, 0.0, {}};
	}
	void SetDoubleConstant(uint8_t slot, double val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{true, is_null, false, BatchVectorBank::DOUBLE, 0, 0, WideIntFromInt64(0), val, {}};
	}
	void SetStringConstant(uint8_t slot, const char *ptr, uint32_t len, bool is_null) override
	{
		ConstSlotState c{};
		c.is_const = true;
		c.is_null = is_null;
		c.bank = BatchVectorBank::STRING;
		c.str = is_null ? EvalStringRef{} : StoreStringBytes(ptr, len);
		slots_[slot].c = c;
	}
	void CopyConstantSlot(uint8_t dst_slot, uint8_t src_slot) override
	{
		slots_[dst_slot].c = slots_[src_slot].c;
	}

	bool HasWide128(uint8_t slot) const noexcept override { return slots_[slot].has_wide; }
	void ClearWide128(uint8_t slot) override { slots_[slot].has_wide = false; }
	NumericWideInt *EnsureWide128Slot(uint8_t slot, uint16_t backfill_rows) override
	{
		if (IsConstant(slot))
			ClearConstant(slot);
		slots_[slot].dict[static_cast<size_t>(BatchVectorBank::INT64)].active = false;
		if (!slots_[slot].has_wide)
		{
			slots_[slot].wide.assign(kBenchCap, WideIntFromInt64(0));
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
			slots_[slot].wide.assign(kBenchCap, WideIntFromInt64(0));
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
		slots_[slot].dict[static_cast<size_t>(bank)].active = false;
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

template <typename T>
inline void
DoNotOptimize(T const &val)
{
	asm volatile("" : : "r,m"(val) : "memory");
}

void
FillNullPattern(uint8_t *nulls, uint16_t n, int null_pct)
{
	std::memset(nulls, 0, n);
	if (null_pct <= 0)
		return;
	if (null_pct >= 50)
	{
		for (uint16_t i = 0; i < n; ++i)
			nulls[i] = (i & 1u);
		return;
	}
	if (null_pct == 1)
	{
		for (uint16_t i = 0; i < n; i += 100)
			nulls[i] = 1;
	}
}

void
FillSelection(EvalBatch &batch, std::vector<uint16_t> &sel, int sel_pct, uint16_t n)
{
	if (sel_pct >= 100 || sel_pct < 0)
	{
		batch.has_selection = false;
		batch.sel_rows = nullptr;
		batch.sel_count = 0;
		return;
	}
	sel.clear();
	uint32_t step = 1;
	uint32_t take = 1;
	if (sel_pct == 1) { step = 100; take = 1; }
	else if (sel_pct == 10) { step = 10; take = 1; }
	else if (sel_pct == 50) { step = 2; take = 1; }
	else if (sel_pct == 90) { step = 10; take = 9; }
	for (uint16_t i = 0; i < n; ++i)
	{
		if ((i % step) < take)
			sel.push_back(i);
	}
	if (sel.empty() && n > 0)
		sel.push_back(0);
	batch.has_selection = true;
	batch.sel_rows = sel.data();
	batch.sel_count = static_cast<uint16_t>(sel.size());
}

void
RunCase(const char *name,
		EvalCtx &ctx,
		EvalBatch &batch,
		const ExprProgram &prog,
		uint16_t rows_per_iter,
		size_t bytes_per_row,
		int warmup_iters = 50,
		int meas_iters = 2000)
{
	for (int i = 0; i < warmup_iters; ++i)
		ExprExecutor::Execute(ctx, batch, prog);

	const auto t0 = std::chrono::steady_clock::now();
	for (int i = 0; i < meas_iters; ++i)
	{
		ExprExecutor::Execute(ctx, batch, prog);
		DoNotOptimize(batch.arena->TryNullsSlot(prog.exprs[0].output_slot));
	}
	const auto t1 = std::chrono::steady_clock::now();
	const double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
	const double total_rows = static_cast<double>(rows_per_iter) * static_cast<double>(meas_iters);
	const double ns_per_row = total_ns / total_rows;
	const double gb_per_s = (bytes_per_row > 0 && ns_per_row > 0.0)
		? (static_cast<double>(bytes_per_row) / ns_per_row) /* bytes/ns == GB/s */
		: 0.0;
	std::printf("%-42s | rows=%4u | %7.3f ns/row | %6.2f GB/s\n",
				name, static_cast<unsigned>(rows_per_iter), ns_per_row, gb_per_s);
}

ExprProgram
MakeBinaryProg(NativeKernelId kid,
			   const char *name,
			   const LogicalType &lt,
			   const LogicalType &rt,
			   const LogicalType &out_lt,
			   uint8_t lslot,
			   uint8_t rslot,
			   uint8_t out_slot,
			   uint64_t op_param = 0)
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	ExprProgram prog;
	uint16_t fn = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		kid, name, {lt.id, rt.id}, out_lt.id, op_param));
	SerializedExprStep step{};
	step.kind = StepKind::CALL_SCALAR;
	step.func_binding_idx = fn;
	step.op_param = op_param;
	step.out = StepOperand{out_slot, out_lt.BatchBank(), 0, 0, out_lt};
	std::vector<StepOperand> args{
		StepOperand{lslot, lt.BatchBank(), 0, 0, lt},
		StepOperand{rslot, rt.BatchBank(), 0, 0, rt},
	};
	prog.AppendStep(step, &args);
	prog.exprs.push_back(BoundExprDesc{0, 1, out_slot, 0, 0});
	prog.ResolveBindings();
	return prog;
}

ExprProgram
MakeUnaryProg(NativeKernelId kid,
			  const char *name,
			  const LogicalType &in_lt,
			  const LogicalType &out_lt,
			  uint8_t in_slot,
			  uint8_t out_slot)
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	ExprProgram prog;
	uint16_t fn = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		kid, name, {in_lt.id}, out_lt.id));
	SerializedExprStep step{};
	step.kind = StepKind::CALL_SCALAR;
	step.func_binding_idx = fn;
	step.out = StepOperand{out_slot, out_lt.BatchBank(), 0, 0, out_lt};
	std::vector<StepOperand> args{
		StepOperand{in_slot, in_lt.BatchBank(), 0, 0, in_lt},
	};
	prog.AppendStep(step, &args);
	prog.exprs.push_back(BoundExprDesc{0, 1, out_slot, 0, 0});
	prog.ResolveBindings();
	return prog;
}

}  // namespace

int
main()
{
	std::printf("=== pg_yaap Kernel Microbenchmark (batch_size=%u) ===\n",
				static_cast<unsigned>(kBenchCap));

	BenchEvalBatchArena arena;
	EvalCtx ctx{};
	EvalBatch batch{};
	batch.physical_count = kBenchCap;
	batch.arena = &arena;

	int32_t *i32a = arena.EnsureInt32Slot(0);
	int32_t *i32b = arena.EnsureInt32Slot(1);
	int64_t *i64a = arena.EnsureInt64Slot(2);
	int64_t *i64b = arena.EnsureInt64Slot(3);
	double *f64a = arena.EnsureDoubleSlot(4);
	double *f64b = arena.EnsureDoubleSlot(5);
	int32_t *ba = arena.EnsureInt32Slot(6);
	arena.EnsureInt32Slot(7);
	arena.EnsureInt64Slot(8);
	arena.EnsureDoubleSlot(9);

	for (uint16_t i = 0; i < kBenchCap; ++i)
	{
		i32a[i] = static_cast<int32_t>((i * 13) % 10000 - 5000);
		i32b[i] = static_cast<int32_t>((i * 7) % 1000 + 1);
		i64a[i] = static_cast<int64_t>(i32a[i]) * 1000LL;
		i64b[i] = static_cast<int64_t>(i32b[i]) * 100LL;
		f64a[i] = static_cast<double>(i) * 1.25 - 500.0;
		f64b[i] = static_cast<double>((i % 250) + 1) * 0.5;
		ba[i] = static_cast<int32_t>(i & 1u);
	}
	for (uint8_t s = 0; s < 10; ++s)
		arena.EnsureNullsSlot(s);

	arena.SetInt32Constant(10, 42, false);
	arena.SetInt64Constant(11, 42000LL, false);
	arena.SetDoubleConstant(12, 3.5, false);

	const LogicalType lt_i32 = LogicalType::Integer();
	const LogicalType lt_i64 = LogicalType::Bigint();
	const LogicalType lt_f64 = LogicalType::Double();
	const LogicalType lt_bool = LogicalType::Boolean();

	const auto p_add_i32_cc = MakeBinaryProg(NativeKernelId::kAddI32Checked, "add_i32", lt_i32, lt_i32, lt_i32, 0, 1, 7);
	const auto p_add_i32_cr = MakeBinaryProg(NativeKernelId::kAddI32Checked, "add_i32", lt_i32, lt_i32, lt_i32, 0, 10, 7);
	const auto p_add_i32_rc = MakeBinaryProg(NativeKernelId::kAddI32Checked, "add_i32", lt_i32, lt_i32, lt_i32, 10, 1, 7);
	const auto p_add_i32_kk = MakeBinaryProg(NativeKernelId::kAddI32Checked, "add_i32", lt_i32, lt_i32, lt_i32, 10, 10, 7);
	const auto p_add_i32_ip = MakeBinaryProg(NativeKernelId::kAddI32Checked, "add_i32", lt_i32, lt_i32, lt_i32, 0, 1, 0);

	const auto p_add_i64_cc = MakeBinaryProg(NativeKernelId::kAddI64Checked, "add_i64", lt_i64, lt_i64, lt_i64, 2, 3, 8);
	const auto p_mul_i64_cc = MakeBinaryProg(NativeKernelId::kMulI64Checked, "mul_i64", lt_i64, lt_i64, lt_i64, 2, 3, 8);
	const auto p_add_f64_cc = MakeBinaryProg(NativeKernelId::kAddF64, "add_f64", lt_f64, lt_f64, lt_f64, 4, 5, 9);
	const auto p_add_f64_cr = MakeBinaryProg(NativeKernelId::kAddF64, "add_f64", lt_f64, lt_f64, lt_f64, 4, 12, 9);

	const auto p_cmp_i32_cc = MakeBinaryProg(NativeKernelId::kCmpI32, "cmp_i32", lt_i32, lt_i32, lt_bool, 0, 1, 7, static_cast<uint64_t>(CmpKind::LT));
	const auto p_cmp_i32_cr = MakeBinaryProg(NativeKernelId::kCmpI32, "cmp_i32", lt_i32, lt_i32, lt_bool, 0, 10, 7, static_cast<uint64_t>(CmpKind::LT));
	const auto p_cmp_i64_cc = MakeBinaryProg(NativeKernelId::kCmpI64, "cmp_i64", lt_i64, lt_i64, lt_bool, 2, 3, 8, static_cast<uint64_t>(CmpKind::LT));
	const auto p_cmp_f64_cc = MakeBinaryProg(NativeKernelId::kCmpF64, "cmp_f64", lt_f64, lt_f64, lt_bool, 4, 5, 7, static_cast<uint64_t>(CmpKind::LT));

	const auto p_cast_i32_i64 = MakeUnaryProg(NativeKernelId::kCastIntToInt, "cast_i2i", lt_i32, lt_i64, 0, 8);
	const auto p_cast_i32_f64 = MakeUnaryProg(NativeKernelId::kCastIntToFloat, "cast_i2f", lt_i32, lt_f64, 0, 9);
	const auto p_bool_not = MakeUnaryProg(NativeKernelId::kBoolNot, "bool_not", lt_bool, lt_bool, 6, 7);
	const auto p_is_null = MakeUnaryProg(NativeKernelId::kIsNull, "is_null", lt_i32, lt_bool, 0, 7);

	std::printf("\n--- Dense (2048 rows, 0%% NULL) ---\n");
	RunCase("AddI32Checked ColxCol", ctx, batch, p_add_i32_cc, kBenchCap, 12);
	RunCase("AddI32Checked ColxConst", ctx, batch, p_add_i32_cr, kBenchCap, 8);
	RunCase("AddI32Checked ConstxCol", ctx, batch, p_add_i32_rc, kBenchCap, 8);
	RunCase("AddI32Checked ConstxConst", ctx, batch, p_add_i32_kk, 1, 0, 50, 20000);
	RunCase("AddI32Checked InPlace (out==lhs)", ctx, batch, p_add_i32_ip, kBenchCap, 12);
	// Restore i32a after in-place benchmark
	for (uint16_t i = 0; i < kBenchCap; ++i)
		i32a[i] = static_cast<int32_t>((i * 13) % 10000 - 5000);

	RunCase("AddI64Checked ColxCol", ctx, batch, p_add_i64_cc, kBenchCap, 24);
	RunCase("MulI64Checked ColxCol", ctx, batch, p_mul_i64_cc, kBenchCap, 24);
	RunCase("AddF64 ColxCol", ctx, batch, p_add_f64_cc, kBenchCap, 24);
	RunCase("AddF64 ColxConst", ctx, batch, p_add_f64_cr, kBenchCap, 16);
	RunCase("CmpI32 (LT) ColxCol", ctx, batch, p_cmp_i32_cc, kBenchCap, 12);
	RunCase("CmpI32 (LT) ColxConst", ctx, batch, p_cmp_i32_cr, kBenchCap, 8);
	RunCase("CmpI64 (LT) ColxCol", ctx, batch, p_cmp_i64_cc, kBenchCap, 24);
	RunCase("CmpF64 (LT, no NaN) ColxCol", ctx, batch, p_cmp_f64_cc, kBenchCap, 20);
	RunCase("CastI32ToI64", ctx, batch, p_cast_i32_i64, kBenchCap, 12);
	RunCase("CastI32ToF64", ctx, batch, p_cast_i32_f64, kBenchCap, 12);
	RunCase("BoolNot", ctx, batch, p_bool_not, kBenchCap, 8);
	RunCase("IsNull", ctx, batch, p_is_null, kBenchCap, 5);

	std::printf("\n--- CmpF64 with NaN (1%% NaN vs 0%% NaN) ---\n");
	uint64_t qnan_bits = 0x7FF8000000000000ULL;
	double qnan = 0.0;
	std::memcpy(&qnan, &qnan_bits, sizeof(qnan));
	for (uint16_t i = 0; i < kBenchCap; i += 100)
		f64a[i] = qnan;
	RunCase("CmpF64 (LT, 1% NaN) ColxCol", ctx, batch, p_cmp_f64_cc, kBenchCap, 20);
	for (uint16_t i = 0; i < kBenchCap; ++i)
		f64a[i] = static_cast<double>(i) * 1.25 - 500.0;

	std::printf("\n--- NULL ratios (AddI32Checked / CmpI32 / CastI32ToI64) ---\n");
	for (int null_pct : {1, 50})
	{
		FillNullPattern(arena.EnsureNullsSlot(0), kBenchCap, null_pct);
		FillNullPattern(arena.EnsureNullsSlot(1), kBenchCap, null_pct);
		char lbl[64];
		std::snprintf(lbl, sizeof(lbl), "AddI32Checked ColxCol (%d%% null)", null_pct);
		RunCase(lbl, ctx, batch, p_add_i32_cc, kBenchCap, 14);
		std::snprintf(lbl, sizeof(lbl), "CmpI32 ColxCol (%d%% null)", null_pct);
		RunCase(lbl, ctx, batch, p_cmp_i32_cc, kBenchCap, 14);
		std::snprintf(lbl, sizeof(lbl), "CastI32ToI64 (%d%% null)", null_pct);
		RunCase(lbl, ctx, batch, p_cast_i32_i64, kBenchCap, 14);
	}
	FillNullPattern(arena.EnsureNullsSlot(0), kBenchCap, 0);
	FillNullPattern(arena.EnsureNullsSlot(1), kBenchCap, 0);

	std::printf("\n--- Selection selectivity (AddI64Checked / CmpF64 / BoolNot) ---\n");
	std::vector<uint16_t> sel;
	for (int sel_pct : {1, 10, 50, 90})
	{
		FillSelection(batch, sel, sel_pct, kBenchCap);
		char lbl[64];
		std::snprintf(lbl, sizeof(lbl), "AddI64Checked (sel=%d%%)", sel_pct);
		RunCase(lbl, ctx, batch, p_add_i64_cc, batch.sel_count, 24);
		std::snprintf(lbl, sizeof(lbl), "CmpF64 (sel=%d%%)", sel_pct);
		RunCase(lbl, ctx, batch, p_cmp_f64_cc, batch.sel_count, 20);
		std::snprintf(lbl, sizeof(lbl), "BoolNot (sel=%d%%)", sel_pct);
		RunCase(lbl, ctx, batch, p_bool_not, batch.sel_count, 8);
	}
	batch.has_selection = false;
	batch.sel_rows = nullptr;
	batch.sel_count = 0;

	std::printf("\n--- Batch boundary lengths ---\n");
	for (uint16_t len : {uint16_t(1), uint16_t(7), uint16_t(15), uint16_t(63), uint16_t(64), uint16_t(2047), uint16_t(2048)})
	{
		batch.physical_count = len;
		arena.phys_count = len;
		char lbl[64];
		std::snprintf(lbl, sizeof(lbl), "AddI32Checked ColxCol (len=%u)", static_cast<unsigned>(len));
		RunCase(lbl, ctx, batch, p_add_i32_cc, len, 12, 50, len < 64 ? 10000 : 2000);
	}

	return 0;
}
