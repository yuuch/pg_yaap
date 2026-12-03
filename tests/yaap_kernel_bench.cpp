#include "expression/eval_batch.hpp"
#include "expression/expression.hpp"
#include "expression/expr_executor.hpp"
#include "functions/function_registry.hpp"
#include "types/logical_type.hpp"
#include "util/simd_dispatch.hpp"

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
	PhysicalType bank = PhysicalType::INT64;
	uint8_t u8 = 0;
	int16_t i16 = 0;
	int32_t i32 = 0;
	uint32_t u32 = 0;
	int64_t i64 = 0;
	NumericWideInt i128 = WideIntFromInt64(0);
	float f32 = 0.0f;
	double dbl = 0.0;
	EvalStringRef str{};
};

struct DictState {
	bool active = false;
	PhysicalType bank = PhysicalType::INVALID;
	uint8_t src_slot = 0;
	uint16_t logical_count = 0;
	std::array<uint16_t, kBenchCap> indices{};
};

class alignas(64) BenchEvalBatchArena final : public EvalBatchArena {
public:
	uint16_t phys_count = kBenchCap;
	std::vector<char> string_arena;

	struct SlotBufs {
		alignas(64) std::array<uint8_t, kBenchCap> u8{};
		alignas(64) std::array<int16_t, kBenchCap> i16{};
		alignas(64) std::array<int32_t, kBenchCap> i32{};
		alignas(64) std::array<uint32_t, kBenchCap> u32{};
		alignas(64) std::array<int64_t, kBenchCap> i64{};
		alignas(64) std::array<NumericWideInt, kBenchCap> i128{};
		alignas(64) std::array<float, kBenchCap> f32{};
		alignas(64) std::array<double, kBenchCap> dbl{};
		alignas(64) std::array<EvalStringRef, kBenchCap> str{};
		EvalValidityMask validity{};
		bool has_u8 = false;
		bool has_i16 = false;
		bool has_i32 = false;
		bool has_u32 = false;
		bool has_i64 = false;
		bool has_i128 = false;
		bool has_f32 = false;
		bool has_dbl = false;
		bool has_str = false;
		bool has_validity = false;
		ConstSlotState c{};
		DictState dict{};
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

	char *ReserveStringArena(uint32_t min_extra,
							 uint32_t &out_offset,
							 uint32_t &out_avail) override
	{
		const size_t cur = string_arena.size();
		out_offset = static_cast<uint32_t>(cur);
		const size_t needed = cur + static_cast<size_t>(min_extra);
		const size_t cap = std::max<size_t>(
			string_arena.capacity(),
			std::max<size_t>(needed, string_arena.capacity() * 2 + 4096));
		string_arena.resize(cap);
		out_avail = static_cast<uint32_t>(string_arena.size() - cur);
		return string_arena.data() + cur;
	}

	void TruncateStringArena(uint32_t used_size) noexcept override
	{
		if (used_size <= string_arena.size())
			string_arena.resize(used_size);
	}

	uint8_t *EnsureUInt8Slot(uint8_t slot) override
	{
		slots_[slot].has_u8 = true;
		return slots_[slot].u8.data();
	}
	int16_t *EnsureInt16Slot(uint8_t slot) override
	{
		slots_[slot].has_i16 = true;
		return slots_[slot].i16.data();
	}
	int32_t *EnsureInt32Slot(uint8_t slot) override
	{
		slots_[slot].has_i32 = true;
		return slots_[slot].i32.data();
	}
	uint32_t *EnsureUInt32Slot(uint8_t slot) override
	{
		slots_[slot].has_u32 = true;
		return slots_[slot].u32.data();
	}
	int64_t *EnsureInt64Slot(uint8_t slot) override
	{
		slots_[slot].has_i64 = true;
		return slots_[slot].i64.data();
	}
	NumericWideInt *EnsureInt128Slot(uint8_t slot) override
	{
		slots_[slot].has_i128 = true;
		return slots_[slot].i128.data();
	}
	float *EnsureFloat32Slot(uint8_t slot) override
	{
		slots_[slot].has_f32 = true;
		return slots_[slot].f32.data();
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
	EvalValidityMask *EnsureValiditySlot(uint8_t slot) override
	{
		if (!slots_[slot].has_validity)
		{
			slots_[slot].validity.set_all_valid();
			slots_[slot].has_validity = true;
		}
		return &slots_[slot].validity;
	}

	const uint8_t *TryUInt8Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_u8 ? slots_[slot].u8.data() : nullptr;
	}
	const int16_t *TryInt16Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_i16 ? slots_[slot].i16.data() : nullptr;
	}
	const int32_t *TryInt32Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_i32 ? slots_[slot].i32.data() : nullptr;
	}
	const uint32_t *TryUInt32Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_u32 ? slots_[slot].u32.data() : nullptr;
	}
	const int64_t *TryInt64Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_i64 ? slots_[slot].i64.data() : nullptr;
	}
	const NumericWideInt *TryInt128Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_i128 ? slots_[slot].i128.data() : nullptr;
	}
	const float *TryFloat32Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_f32 ? slots_[slot].f32.data() : nullptr;
	}
	const double *TryDoubleSlot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_dbl ? slots_[slot].dbl.data() : nullptr;
	}
	const EvalStringRef *TryStringSlot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_str ? slots_[slot].str.data() : nullptr;
	}
	const EvalValidityMask *TryValiditySlot(uint8_t slot) const noexcept override
	{
		return slots_[slot].has_validity ? &slots_[slot].validity : nullptr;
	}

	bool IsConstant(uint8_t slot) const noexcept override { return slots_[slot].c.is_const; }
	void ClearConstant(uint8_t slot) override { slots_[slot].c = ConstSlotState{}; }
	void MaterializeConstant(uint8_t slot) override
	{
		if (!slots_[slot].c.is_const) return;
		const ConstSlotState c = slots_[slot].c;
		EvalValidityMask *validity = EnsureValiditySlot(slot);
		if (c.is_null)
			validity->set_all_null(phys_count);
		else
			validity->set_all_valid();
		if (!c.is_null)
		{
			switch (CanonicalBankType(c.bank))
			{
				case PhysicalType::INT8:
					std::fill_n(EnsureUInt8Slot(slot), phys_count, c.u8);
					break;
				case PhysicalType::INT16:
					std::fill_n(EnsureInt16Slot(slot), phys_count, c.i16);
					break;
				case PhysicalType::INT32:
					std::fill_n(EnsureInt32Slot(slot), phys_count, c.i32);
					break;
				case PhysicalType::UINT32:
					std::fill_n(EnsureUInt32Slot(slot), phys_count, c.u32);
					break;
				case PhysicalType::INT64:
					std::fill_n(EnsureInt64Slot(slot), phys_count, c.i64);
					break;
				case PhysicalType::INT128:
					std::fill_n(EnsureInt128Slot(slot), phys_count, c.i128);
					break;
				case PhysicalType::FLOAT32:
					std::fill_n(EnsureFloat32Slot(slot), phys_count, c.f32);
					break;
				case PhysicalType::FLOAT64:
					std::fill_n(EnsureDoubleSlot(slot), phys_count, c.dbl);
					break;
				case PhysicalType::STRING:
					std::fill_n(EnsureStringSlot(slot), phys_count, c.str);
					break;
				default:
					break;
			}
		}
		slots_[slot].c.is_const = false;
	}
	bool ConstantIsNull(uint8_t slot) const noexcept override { return slots_[slot].c.is_null; }
	PhysicalType ConstantBankType(uint8_t slot) const noexcept override { return slots_[slot].c.bank; }
	uint8_t ConstantUInt8(uint8_t slot) const noexcept override { return slots_[slot].c.u8; }
	int16_t ConstantInt16(uint8_t slot) const noexcept override { return slots_[slot].c.i16; }
	int32_t ConstantInt32(uint8_t slot) const noexcept override { return slots_[slot].c.i32; }
	uint32_t ConstantUInt32(uint8_t slot) const noexcept override { return slots_[slot].c.u32; }
	int64_t ConstantInt64(uint8_t slot) const noexcept override { return slots_[slot].c.i64; }
	NumericWideInt ConstantInt128(uint8_t slot) const noexcept override { return slots_[slot].c.i128; }
	float ConstantFloat32(uint8_t slot) const noexcept override { return slots_[slot].c.f32; }
	double ConstantDouble(uint8_t slot) const noexcept override { return slots_[slot].c.dbl; }
	EvalStringRef ConstantString(uint8_t slot) const noexcept override { return slots_[slot].c.str; }

	void SetNullConstant(uint8_t slot, PhysicalType bank_type) override
	{
		ConstSlotState c{};
		c.is_const = true;
		c.is_null = true;
		c.bank = CanonicalBankType(bank_type);
		slots_[slot].c = c;
	}
	void SetUInt8Constant(uint8_t slot, uint8_t val, bool is_null) override
	{
		ConstSlotState c{};
		c.is_const = true; c.is_null = is_null; c.bank = PhysicalType::INT8; c.u8 = val;
		slots_[slot].c = c;
	}
	void SetInt16Constant(uint8_t slot, int16_t val, bool is_null) override
	{
		ConstSlotState c{};
		c.is_const = true; c.is_null = is_null; c.bank = PhysicalType::INT16; c.i16 = val;
		slots_[slot].c = c;
	}
	void SetInt32Constant(uint8_t slot, int32_t val, bool is_null) override
	{
		ConstSlotState c{};
		c.is_const = true; c.is_null = is_null; c.bank = PhysicalType::INT32; c.i32 = val;
		slots_[slot].c = c;
	}
	void SetUInt32Constant(uint8_t slot, uint32_t val, bool is_null) override
	{
		ConstSlotState c{};
		c.is_const = true; c.is_null = is_null; c.bank = PhysicalType::UINT32; c.u32 = val;
		slots_[slot].c = c;
	}
	void SetInt64Constant(uint8_t slot, int64_t val, bool is_null) override
	{
		ConstSlotState c{};
		c.is_const = true; c.is_null = is_null; c.bank = PhysicalType::INT64; c.i64 = val;
		slots_[slot].c = c;
	}
	void SetInt128Constant(uint8_t slot, NumericWideInt val, bool is_null) override
	{
		ConstSlotState c{};
		c.is_const = true; c.is_null = is_null; c.bank = PhysicalType::INT128; c.i128 = val;
		slots_[slot].c = c;
	}
	void SetFloat32Constant(uint8_t slot, float val, bool is_null) override
	{
		ConstSlotState c{};
		c.is_const = true; c.is_null = is_null; c.bank = PhysicalType::FLOAT32; c.f32 = val;
		slots_[slot].c = c;
	}
	void SetDoubleConstant(uint8_t slot, double val, bool is_null) override
	{
		ConstSlotState c{};
		c.is_const = true; c.is_null = is_null; c.bank = PhysicalType::FLOAT64; c.dbl = val;
		slots_[slot].c = c;
	}
	void SetStringConstant(uint8_t slot, const char *ptr, uint32_t len, bool is_null) override
	{
		ConstSlotState c{};
		c.is_const = true;
		c.is_null = is_null;
		c.bank = PhysicalType::STRING;
		c.str = is_null ? EvalStringRef{} : StoreStringBytes(ptr, len);
		slots_[slot].c = c;
	}
	void CopyConstantSlot(uint8_t dst_slot, uint8_t src_slot) override
	{
		slots_[dst_slot].c = slots_[src_slot].c;
	}

	bool HasDictionary(uint8_t slot) const noexcept override
	{
		return slots_[slot].dict.active;
	}
	uint8_t DictionarySourceSlot(uint8_t slot) const noexcept override
	{
		return slots_[slot].dict.src_slot;
	}
	const uint16_t *DictionaryIndices(uint8_t slot) const noexcept override
	{
		return slots_[slot].dict.indices.data();
	}
	void MaterializeDictionary(uint8_t slot) override
	{
		slots_[slot].dict.active = false;
	}
	void SetDictionary(uint8_t slot,
					   PhysicalType bank_type,
					   uint8_t source_slot,
					   const uint16_t *indices,
					   uint16_t logical_count) override
	{
		auto &d = slots_[slot].dict;
		d.active = true;
		d.bank = CanonicalBankType(bank_type);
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
FillNullPattern(EvalValidityMask *validity, uint16_t n, int null_pct)
{
	validity->set_all_valid();
	if (null_pct <= 0)
		return;
	if (null_pct >= 50)
	{
		for (uint16_t i = 0; i < n; ++i)
		{
			if ((i & 1u) != 0)
				validity->set_null(i);
		}
		return;
	}
	if (null_pct == 1)
	{
		for (uint16_t i = 0; i < n; i += 100)
			validity->set_null(i);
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
		DoNotOptimize(batch.arena->TryValiditySlot(prog.exprs[0].output_slot));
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

void
RunSelectCase(const char *name,
			  EvalCtx &ctx,
			  EvalBatch &batch,
			  const ExprProgram &prog,
			  uint16_t rows_per_iter,
			  size_t bytes_per_row,
			  int warmup_iters = 50,
			  int meas_iters = 2000)
{
	uint16_t out_sel[kBenchCap]{};
	for (int i = 0; i < warmup_iters; ++i)
		DoNotOptimize(ExprExecutor::Select(ctx, batch, prog, out_sel));

	const auto t0 = std::chrono::steady_clock::now();
	for (int i = 0; i < meas_iters; ++i)
	{
		uint16_t n = ExprExecutor::Select(ctx, batch, prog, out_sel);
		DoNotOptimize(n);
		DoNotOptimize(out_sel);
	}
	const auto t1 = std::chrono::steady_clock::now();
	const double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
	const double total_rows = static_cast<double>(rows_per_iter) * static_cast<double>(meas_iters);
	const double ns_per_row = total_ns / total_rows;
	const double gb_per_s = (bytes_per_row > 0 && ns_per_row > 0.0)
		? (static_cast<double>(bytes_per_row) / ns_per_row)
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
			   KernelBindData bind_data = KernelBindData::None())
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	ExprProgram prog;
	uint16_t fn = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		kid, name, {lt, rt}, out_lt, bind_data));
	SerializedExprStep step{};
	step.kind = StepKind::CALL_SCALAR;
	step.func_binding_idx = fn;
	step.bind_data = bind_data;
	step.out = MakeStepOperand(out_slot, out_lt);
	std::vector<StepOperand> args{
		MakeStepOperand(lslot, lt),
		MakeStepOperand(rslot, rt),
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
		kid, name, {in_lt}, out_lt));
	SerializedExprStep step{};
	step.kind = StepKind::CALL_SCALAR;
	step.func_binding_idx = fn;
	step.out = MakeStepOperand(out_slot, out_lt);
	std::vector<StepOperand> args{
		MakeStepOperand(in_slot, in_lt),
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
	std::printf("=== pg_yaap Kernel Microbenchmark (batch_size=%u, runtime_multiversion=%s) ===\n",
				static_cast<unsigned>(kBenchCap),
				kHasRuntimeSimdMultiversion ? "on" : "off");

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
		arena.EnsureValiditySlot(s);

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

	const auto p_cmp_i32_cc = MakeBinaryProg(NativeKernelId::kCmpI32, "cmp_i32", lt_i32, lt_i32, lt_bool, 0, 1, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto p_cmp_i32_cr = MakeBinaryProg(NativeKernelId::kCmpI32, "cmp_i32", lt_i32, lt_i32, lt_bool, 0, 10, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto p_cmp_i64_cc = MakeBinaryProg(NativeKernelId::kCmpI64, "cmp_i64", lt_i64, lt_i64, lt_bool, 2, 3, 8, KernelBindData::Cmp(CmpKind::LT));
	const auto p_cmp_f64_cc = MakeBinaryProg(NativeKernelId::kCmpF64, "cmp_f64", lt_f64, lt_f64, lt_bool, 4, 5, 7, KernelBindData::Cmp(CmpKind::LT));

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
		FillNullPattern(arena.EnsureValiditySlot(0), kBenchCap, null_pct);
		FillNullPattern(arena.EnsureValiditySlot(1), kBenchCap, null_pct);
		char lbl[64];
		std::snprintf(lbl, sizeof(lbl), "AddI32Checked ColxCol (%d%% null)", null_pct);
		RunCase(lbl, ctx, batch, p_add_i32_cc, kBenchCap, 14);
		std::snprintf(lbl, sizeof(lbl), "CmpI32 ColxCol (%d%% null)", null_pct);
		RunCase(lbl, ctx, batch, p_cmp_i32_cc, kBenchCap, 14);
		std::snprintf(lbl, sizeof(lbl), "CastI32ToI64 (%d%% null)", null_pct);
		RunCase(lbl, ctx, batch, p_cast_i32_i64, kBenchCap, 14);
	}
	FillNullPattern(arena.EnsureValiditySlot(0), kBenchCap, 0);
	FillNullPattern(arena.EnsureValiditySlot(1), kBenchCap, 0);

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

	std::printf("\n--- Filter SelectFn (2048 rows) ---\n");
	batch.physical_count = kBenchCap;
	arena.phys_count = kBenchCap;
	FillNullPattern(arena.EnsureValiditySlot(0), kBenchCap, 0);
	FillNullPattern(arena.EnsureValiditySlot(1), kBenchCap, 0);
	/* 0..2047 in slot 0 for controlled selectivity thresholds */
	for (uint16_t i = 0; i < kBenchCap; ++i)
		i32a[i] = static_cast<int32_t>(i);
	arena.SetInt32Constant(13, 102, false);  /* ~5% */
	arena.SetInt32Constant(14, 1024, false); /* 50% */
	arena.SetInt32Constant(15, 4096, false); /* 100% */

	const auto sel_i32_5 = MakeBinaryProg(NativeKernelId::kCmpI32, "lt", lt_i32, lt_i32, lt_bool, 0, 13, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto sel_i32_50 = MakeBinaryProg(NativeKernelId::kCmpI32, "lt", lt_i32, lt_i32, lt_bool, 0, 14, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto sel_i32_100 = MakeBinaryProg(NativeKernelId::kCmpI32, "lt", lt_i32, lt_i32, lt_bool, 0, 15, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto sel_i32_const_lhs = MakeBinaryProg(NativeKernelId::kCmpI32, "lt", lt_i32, lt_i32, lt_bool, 14, 0, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto sel_is_not_null = MakeUnaryProg(NativeKernelId::kIsNotNull, "is_not_null", lt_i32, lt_bool, 0, 7);

	RunSelectCase("Select CmpI32 (LT, 5%, 0% null)", ctx, batch, sel_i32_5, kBenchCap, 8);
	RunSelectCase("Select CmpI32 (LT, 50%, 0% null)", ctx, batch, sel_i32_50, kBenchCap, 8);
	RunSelectCase("Select CmpI32 (LT, 100%, 0% null)", ctx, batch, sel_i32_100, kBenchCap, 12);
	RunSelectCase("Select CmpI32 (LT) ConstxCol", ctx, batch, sel_i32_const_lhs, kBenchCap, 8);
	RunSelectCase("Select CmpI64 (LT) ColxCol", ctx, batch, p_cmp_i64_cc, kBenchCap, 20);
	RunSelectCase("Select CmpF64 (LT, no NaN) ColxCol", ctx, batch, p_cmp_f64_cc, kBenchCap, 20);

	FillNullPattern(arena.EnsureValiditySlot(0), kBenchCap, 5);
	RunSelectCase("Select CmpI32 (LT, 5%, 5% null)", ctx, batch, sel_i32_5, kBenchCap, 8);
	RunSelectCase("Select CmpI32 (LT, 50%, 5% null)", ctx, batch, sel_i32_50, kBenchCap, 8);
	RunSelectCase("Select CmpI32 (LT, 100%, 5% null)", ctx, batch, sel_i32_100, kBenchCap, 12);
	RunSelectCase("Select IsNull (5% null)", ctx, batch, p_is_null, kBenchCap, 4);
	RunSelectCase("Select IsNotNull (5% null)", ctx, batch, sel_is_not_null, kBenchCap, 8);

	return 0;
}
