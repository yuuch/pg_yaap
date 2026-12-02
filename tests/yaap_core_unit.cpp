#include "expression/eval_batch.hpp"
#include "expression/expression.hpp"
#include "expression/expr_executor.hpp"
#include "expression/host_runtime_bridge.hpp"
#include "functions/function_registry.hpp"
#include "functions/kernels/kernel_common.hpp"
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
	std::array<uint16_t, kTestChunkCap> indices{};
};

class TestEvalBatchArena final : public EvalBatchArena {
public:
	uint16_t phys_count = kTestChunkCap;
	std::vector<char> string_arena;

	struct SlotBufs {
		std::vector<uint8_t> u8;
		std::vector<int16_t> i16;
		std::vector<int32_t> i32;
		std::vector<uint32_t> u32;
		std::vector<int64_t> i64;
		std::vector<NumericWideInt> i128;
		std::vector<float> f32;
		std::vector<double> dbl;
		std::vector<EvalStringRef> str;
		EvalValidityMask validity{};
		bool has_validity = false;
		ConstSlotState c;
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
		auto &v = slots_[slot].u8;
		if (v.size() < kTestChunkCap) v.resize(kTestChunkCap, 0);
		return v.data();
	}
	int16_t *EnsureInt16Slot(uint8_t slot) override
	{
		auto &v = slots_[slot].i16;
		if (v.size() < kTestChunkCap) v.resize(kTestChunkCap, 0);
		return v.data();
	}
	int32_t *EnsureInt32Slot(uint8_t slot) override
	{
		auto &v = slots_[slot].i32;
		if (v.size() < kTestChunkCap) v.resize(kTestChunkCap, 0);
		return v.data();
	}
	uint32_t *EnsureUInt32Slot(uint8_t slot) override
	{
		auto &v = slots_[slot].u32;
		if (v.size() < kTestChunkCap) v.resize(kTestChunkCap, 0);
		return v.data();
	}
	int64_t *EnsureInt64Slot(uint8_t slot) override
	{
		auto &v = slots_[slot].i64;
		if (v.size() < kTestChunkCap) v.resize(kTestChunkCap, 0);
		return v.data();
	}
	NumericWideInt *EnsureInt128Slot(uint8_t slot) override
	{
		auto &v = slots_[slot].i128;
		if (v.size() < kTestChunkCap) v.resize(kTestChunkCap, WideIntFromInt64(0));
		return v.data();
	}
	float *EnsureFloat32Slot(uint8_t slot) override
	{
		auto &v = slots_[slot].f32;
		if (v.size() < kTestChunkCap) v.resize(kTestChunkCap, 0.0f);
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
		return slots_[slot].u8.empty() ? nullptr : slots_[slot].u8.data();
	}
	const int16_t *TryInt16Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].i16.empty() ? nullptr : slots_[slot].i16.data();
	}
	const int32_t *TryInt32Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].i32.empty() ? nullptr : slots_[slot].i32.data();
	}
	const uint32_t *TryUInt32Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].u32.empty() ? nullptr : slots_[slot].u32.data();
	}
	const int64_t *TryInt64Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].i64.empty() ? nullptr : slots_[slot].i64.data();
	}
	const NumericWideInt *TryInt128Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].i128.empty() ? nullptr : slots_[slot].i128.data();
	}
	const float *TryFloat32Slot(uint8_t slot) const noexcept override
	{
		return slots_[slot].f32.empty() ? nullptr : slots_[slot].f32.data();
	}
	const double *TryDoubleSlot(uint8_t slot) const noexcept override
	{
		return slots_[slot].dbl.empty() ? nullptr : slots_[slot].dbl.data();
	}
	const EvalStringRef *TryStringSlot(uint8_t slot) const noexcept override
	{
		return slots_[slot].str.empty() ? nullptr : slots_[slot].str.data();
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
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = true;
		slots_[slot].c.bank = CanonicalBankType(bank_type);
	}
	void SetUInt8Constant(uint8_t slot, uint8_t val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.bank = PhysicalType::INT8;
		slots_[slot].c.u8 = val;
	}
	void SetInt16Constant(uint8_t slot, int16_t val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.bank = PhysicalType::INT16;
		slots_[slot].c.i16 = val;
	}
	void SetInt32Constant(uint8_t slot, int32_t val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.bank = PhysicalType::INT32;
		slots_[slot].c.i32 = val;
	}
	void SetUInt32Constant(uint8_t slot, uint32_t val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.bank = PhysicalType::UINT32;
		slots_[slot].c.u32 = val;
	}
	void SetInt64Constant(uint8_t slot, int64_t val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.bank = PhysicalType::INT64;
		slots_[slot].c.i64 = val;
	}
	void SetInt128Constant(uint8_t slot, NumericWideInt val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.bank = PhysicalType::INT128;
		slots_[slot].c.i128 = val;
	}
	void SetFloat32Constant(uint8_t slot, float val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.bank = PhysicalType::FLOAT32;
		slots_[slot].c.f32 = val;
	}
	void SetDoubleConstant(uint8_t slot, double val, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.bank = PhysicalType::FLOAT64;
		slots_[slot].c.dbl = val;
	}
	void SetStringConstant(uint8_t slot, const char *ptr, uint32_t len, bool is_null) override
	{
		slots_[slot].c = ConstSlotState{};
		slots_[slot].c.is_const = true;
		slots_[slot].c.is_null = is_null;
		slots_[slot].c.bank = PhysicalType::STRING;
		slots_[slot].c.str = is_null ? EvalStringRef{} : StoreStringBytes(ptr, len);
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
		auto &d = slots_[slot].dict;
		if (!d.active) return;
		const uint8_t src = d.src_slot;
		const uint16_t n = d.logical_count;
		const EvalValidityMask *sv = TryValiditySlot(src);
		EvalValidityMask vtmp;
		if (sv != nullptr && !sv->all_valid)
		{
			for (uint16_t r = 0; r < n; ++r)
			{
				if (sv->row_is_null(d.indices[r]))
					vtmp.set_null(r);
			}
		}
		if (!vtmp.all_valid)
			EnsureValiditySlot(slot)->copy_from(vtmp, n);
		else if (slots_[slot].has_validity)
			slots_[slot].validity.set_all_valid();
		auto mat_typed = [&](auto *dst, const auto *s) {
			for (uint16_t r = 0; r < n; ++r)
				dst[r] = s[d.indices[r]];
		};
		switch (CanonicalBankType(d.bank))
		{
			case PhysicalType::INT8:    mat_typed(EnsureUInt8Slot(slot), EnsureUInt8Slot(src)); break;
			case PhysicalType::INT16:   mat_typed(EnsureInt16Slot(slot), EnsureInt16Slot(src)); break;
			case PhysicalType::INT32:   mat_typed(EnsureInt32Slot(slot), EnsureInt32Slot(src)); break;
			case PhysicalType::UINT32:  mat_typed(EnsureUInt32Slot(slot), EnsureUInt32Slot(src)); break;
			case PhysicalType::INT64:   mat_typed(EnsureInt64Slot(slot), EnsureInt64Slot(src)); break;
			case PhysicalType::INT128:  mat_typed(EnsureInt128Slot(slot), EnsureInt128Slot(src)); break;
			case PhysicalType::FLOAT32: mat_typed(EnsureFloat32Slot(slot), EnsureFloat32Slot(src)); break;
			case PhysicalType::FLOAT64: mat_typed(EnsureDoubleSlot(slot), EnsureDoubleSlot(src)); break;
			case PhysicalType::STRING:  mat_typed(EnsureStringSlot(slot), EnsureStringSlot(src)); break;
			default: break;
		}
		d.active = false;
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
		{LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));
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
		{LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::BOOLEAN,
		static_cast<uint64_t>(CmpKind::EQ)));
	uint16_t fn_gt = cmp_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpF64, "gt",
		{LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::BOOLEAN,
		static_cast<uint64_t>(CmpKind::GT)));
	std::vector<StepOperand> dargs{
		MakeStepOperand(3, LogicalType::Double()),
		MakeStepOperand(4, LogicalType::Double()),
	};
	SerializedExprStep ceq{};
	ceq.kind = StepKind::CALL_SCALAR;
	ceq.func_binding_idx = fn_eq;
	ceq.op_param = static_cast<uint64_t>(CmpKind::EQ);
	ceq.out = MakeStepOperand(5, LogicalType::Boolean());
	cmp_prog.AppendStep(ceq, &dargs);
	SerializedExprStep cgt = ceq;
	cgt.func_binding_idx = fn_gt;
	cgt.op_param = static_cast<uint64_t>(CmpKind::GT);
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
		{LogicalTypeId::DATE}, LogicalTypeId::BIGINT,
		static_cast<uint64_t>(DatetimeField::YEAR)));
	uint16_t fn_ep = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kExtractDateField, "extract_date",
		{LogicalTypeId::DATE}, LogicalTypeId::BIGINT,
		static_cast<uint64_t>(DatetimeField::EPOCH)));
	std::vector<StepOperand> dargs{MakeStepOperand(0, LogicalType::Date())};

	SerializedExprStep s1{};
	s1.kind = StepKind::CALL_SCALAR;
	s1.func_binding_idx = fn_yr;
	s1.op_param = static_cast<uint64_t>(DatetimeField::YEAR);
	s1.out = MakeStepOperand(1, LogicalType::Bigint());
	prog.AppendStep(s1, &dargs);

	SerializedExprStep s2 = s1;
	s2.func_binding_idx = fn_ep;
	s2.op_param = static_cast<uint64_t>(DatetimeField::EPOCH);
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
		{LogicalTypeId::DECIMAL}, LogicalTypeId::INTEGER));
	std::vector<StepOperand> cargs{MakeStepOperand(3, LogicalType::Decimal(10, 2))};
	SerializedExprStep sc{};
	sc.kind = StepKind::CALL_SCALAR;
	sc.func_binding_idx = fn_d2i;
	sc.out = MakeStepOperand(4, LogicalType::Integer());
	cprog.AppendStep(sc, &cargs);

	/* Cast int64 -> string */
	uint16_t fn_i2s = cprog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCastIntToStr, "cast",
		{LogicalTypeId::BIGINT}, LogicalTypeId::VARCHAR));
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
		{LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::BOOLEAN,
		static_cast<uint64_t>(CmpKind::GT)));
	uint16_t fn_div = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kDivI32Checked, "divide_checked",
		{LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));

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
		{LogicalTypeId::BOOLEAN, LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN));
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

	auto make_bin_prog = [&](NativeKernelId kid, const char *name, LogicalTypeId tid, PhysicalType bank) {
		ExprProgram p;
		uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(kid, name, {tid, tid}, tid));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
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
			NativeKernelId::kNegI32Checked, "neg", {LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));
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
				NativeKernelId::kAddI32Checked, "add", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));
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
				NativeKernelId::kCmpF64, "cmp", {LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::BOOLEAN,
				static_cast<uint64_t>(kind)));
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = fid;
			s.op_param = static_cast<uint64_t>(kind);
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
			NativeKernelId::kCmpU32, "gt", {LogicalTypeId::UINTEGER, LogicalTypeId::UINTEGER}, LogicalTypeId::BOOLEAN,
			static_cast<uint64_t>(CmpKind::GT)));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
		s.op_param = static_cast<uint64_t>(CmpKind::GT);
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
			NativeKernelId::kAddI32Checked, "add", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));
		uint16_t f_cmp = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "lt", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::BOOLEAN,
			static_cast<uint64_t>(CmpKind::LT)));
		uint16_t f_cast = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastIntToInt, "cast", {LogicalTypeId::INTEGER}, LogicalTypeId::BIGINT));

		StepOperand oa = MakeStepOperand(0, LogicalType::Integer());
		StepOperand ob = MakeStepOperand(1, LogicalType::Integer());
		StepOperand oadd = MakeStepOperand(2, LogicalType::Integer());
		StepOperand ocmp = MakeStepOperand(3, LogicalType::Boolean());
		StepOperand ocast = MakeStepOperand(4, LogicalType::Bigint());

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
			NativeKernelId::kAddI32Checked, "add", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));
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
			NativeKernelId::kCastTimestampToDate, "date", {LogicalTypeId::TIMESTAMP}, LogicalTypeId::DATE));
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

		/* CastDateToTimestamp overflow */
		arena.SetInt32Constant(2, std::numeric_limits<int32_t>::max(), false);
		ExprProgram p2;
		uint16_t f_d2t = p2.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastDateToTimestamp, "timestamp", {LogicalTypeId::DATE}, LogicalTypeId::TIMESTAMP));
		SerializedExprStep s2{StepKind::CALL_SCALAR, 0, f_d2t, {}, 0, 0, MakeStepOperand(3, LogicalType::Timestamp()), 0, 0, 0};
		std::vector<StepOperand> a2{MakeStepOperand(2, LogicalType::Date())};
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
			if (la == 2) av->set_null(i); a[i] = (la == 1) ? 1 : 0;
			if (lb == 2) bv->set_null(i); b[i] = (lb == 1) ? 1 : 0;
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
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_gt, {}, 0, 0, ogt, 0, 0, static_cast<uint64_t>(CmpKind::GT)}, &gt_args);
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
			NativeKernelId::kCastDecToInt, "cast_i64", {LogicalTypeId::DECIMAL}, LogicalTypeId::BIGINT));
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
			NativeKernelId::kAddF64, "add", {LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE));
		const uint16_t f_divi = pv.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER));
		const uint16_t f_i2d = pv.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastIntToFloat, "i2d", {LogicalTypeId::INTEGER}, LogicalTypeId::DOUBLE));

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
		const EvalStringRef valid_ref = arena.StoreStringBytes(long_s, static_cast<uint32_t>(std::strlen(long_s)));
		for (uint16_t i = 0; i < N; ++i)
			sa[i] = EvalStringRef{9999, 9999999, 0}; /* invalid offset/len on inactive rows */
		sa[1] = valid_ref; sav->set_valid(1);
		sa[5] = valid_ref; sav->set_null(5); /* NULL active row */

		ExprProgram ps;
		const uint16_t f_streq = ps.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpStrEqNe, "eq", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN,
			static_cast<uint64_t>(CmpKind::EQ)));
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
		ps.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_streq, {}, 0, 0, osout, 0, 0, static_cast<uint64_t>(CmpKind::EQ)}, &eq_args);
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
	/* 1. Direct FlatStringWriter unit verification (empty, <=8 inline, >8 growth, self-aliasing, truncate). */
	{
		TestEvalBatchArena arena;
		EvalStringRef seed_ref = arena.StoreStringBytes("0123456789_self_alias_payload_xx", 32);
		const size_t initial_size = arena.string_arena.size();
		assert(initial_size == 32);

		std::vector<EvalStringRef> refs;
		std::vector<std::string> expected;
		{
			kernels::FlatStringWriter writer(arena);

			const EvalStringRef empty_ref = writer.Store("", 0);
			assert(empty_ref.len == 0 && empty_ref.offset == 0 && empty_ref.prefix == 0);

			const EvalStringRef inl3 = writer.Store("abc", 3);
			assert(EvalStringIsInline(inl3) && inl3.len == 3);
			assert(std::memcmp(&inl3.prefix, "abc", 3) == 0);

			const EvalStringRef inl8 = writer.Store("12345678", 8);
			assert(EvalStringIsInline(inl8) && inl8.len == 8);
			assert(std::memcmp(&inl8.prefix, "12345678", 8) == 0);
			/* Empty & <=8 inline writes must never trigger arena reservation. */
			assert(arena.string_arena.size() == initial_size);

			/* Force multiple buffer reallocations well past 4096 bytes while slicing inside ArenaBase(). */
			for (int i = 0; i < 300; ++i)
			{
				const char *self_ptr = EvalStringDataPtr(seed_ref, writer.ArenaBase()) + 2;
				const EvalStringRef r = writer.Store(self_ptr, 24);
				assert(!EvalStringIsInline(r) && r.len == 24);
				uint64_t expected_prefix = 0;
				std::memcpy(&expected_prefix, "23456789", 8);
				assert(r.prefix == expected_prefix);
				refs.push_back(r);
				expected.emplace_back("23456789_self_alias_payl");
			}
		}
		/* Scope exit (~FlatStringWriter) must truncate unused reserve tail down to exact bytes written. */
		assert(arena.string_arena.size() == initial_size + 300u * 24u);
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
			{LogicalTypeId::VARCHAR, LogicalTypeId::INTEGER, LogicalTypeId::INTEGER},
			LogicalTypeId::VARCHAR));
		const uint16_t f_left = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrPrefixSlice, "left",
			{LogicalTypeId::VARCHAR, LogicalTypeId::INTEGER},
			LogicalTypeId::VARCHAR));
		const uint16_t f_trim = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrBtrim, "btrim",
			{LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR},
			LogicalTypeId::VARCHAR));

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
			s.op_param = static_cast<uint64_t>(static_cast<int64_t>(v));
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
			NativeKernelId::kAddF64, "+", {LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE));
		const uint16_t f_cast = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastFloatToFloat, "cast", {LogicalTypeId::DOUBLE}, LogicalTypeId::REAL));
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
			kid, kname, {LogicalTypeId::INTEGER}, LogicalTypeId::BOOLEAN));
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
			NativeKernelId::kBoolAnd, "and", {LogicalTypeId::BOOLEAN, LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN));
		const uint16_t f_or = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolOr, "or", {LogicalTypeId::BOOLEAN, LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN));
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
			NativeKernelId::kCmpI32, "eq", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER},
			LogicalTypeId::BOOLEAN, static_cast<uint64_t>(CmpKind::EQ)));
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "add", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER},
			LogicalTypeId::INTEGER));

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
			s.op_param = static_cast<uint64_t>(static_cast<int64_t>(v));
			s.out = dst;
			prog.AppendStep(s);
		};
		auto add_eq = [&](const StepOperand &rhs, const StepOperand &dst) {
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = f_eq;
			s.op_param = static_cast<uint64_t>(CmpKind::EQ);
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
			NativeKernelId::kAddI16Checked, "add", {LogicalTypeId::SMALLINT, LogicalTypeId::SMALLINT}, LogicalTypeId::SMALLINT));
		const uint16_t f_lt = ok_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI16, "lt", {LogicalTypeId::SMALLINT, LogicalTypeId::SMALLINT}, LogicalTypeId::BOOLEAN,
			static_cast<uint64_t>(CmpKind::LT)));
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Smallint()), MakeStepOperand(1, LogicalType::Smallint())};
		ok_prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, MakeStepOperand(2, LogicalType::Smallint()), 0, 0, 0}, &args);
		ok_prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_lt, {}, 0, 0, MakeStepOperand(3, LogicalType::Boolean()), 0, 0, static_cast<uint64_t>(CmpKind::LT)}, &args);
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
			NativeKernelId::kCmpU8, "lt", {LogicalTypeId::TINYINT, LogicalTypeId::TINYINT}, LogicalTypeId::BOOLEAN,
			static_cast<uint64_t>(CmpKind::LT)));
		const uint16_t f_u32 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpU32, "gt", {LogicalTypeId::UINTEGER, LogicalTypeId::UINTEGER}, LogicalTypeId::BOOLEAN,
			static_cast<uint64_t>(CmpKind::GT)));
		std::vector<StepOperand> a8{MakeStepOperand(0, LogicalType::Tinyint()), MakeStepOperand(1, LogicalType::Tinyint())};
		std::vector<StepOperand> a32{MakeStepOperand(2, LogicalType::UInteger()), MakeStepOperand(3, LogicalType::UInteger())};
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_u8, {}, 0, 0, MakeStepOperand(4, LogicalType::Boolean()), 0, 0, static_cast<uint64_t>(CmpKind::LT)}, &a8);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_u32, {}, 0, 0, MakeStepOperand(5, LogicalType::Boolean()), 0, 0, static_cast<uint64_t>(CmpKind::GT)}, &a32);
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
			NativeKernelId::kCmpF32, "eq", {LogicalTypeId::REAL, LogicalTypeId::REAL}, LogicalTypeId::BOOLEAN,
			static_cast<uint64_t>(CmpKind::EQ)));
		const uint16_t f_gt = cmp_p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpF32, "gt", {LogicalTypeId::REAL, LogicalTypeId::REAL}, LogicalTypeId::BOOLEAN,
			static_cast<uint64_t>(CmpKind::GT)));
		std::vector<StepOperand> fargs{MakeStepOperand(0, LogicalType::Real()), MakeStepOperand(1, LogicalType::Real())};
		cmp_p.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_eq, {}, 0, 0, MakeStepOperand(2, LogicalType::Boolean()), 0, 0, static_cast<uint64_t>(CmpKind::EQ)}, &fargs);
		cmp_p.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_gt, {}, 0, 0, MakeStepOperand(3, LogicalType::Boolean()), 0, 0, static_cast<uint64_t>(CmpKind::GT)}, &fargs);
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
				kid, "f32", {LogicalTypeId::REAL, LogicalTypeId::REAL}, LogicalTypeId::REAL));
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
			NativeKernelId::kAddDec, "add", {LogicalTypeId::DECIMAL, LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL));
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
			NativeKernelId::kAddDec, "add", {LogicalTypeId::DECIMAL, LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL));
		std::vector<StepOperand> args38{MakeStepOperand(0, dec38), MakeStepOperand(1, dec38)};
		p38.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add38, {}, 0, 0, MakeStepOperand(2, dec38), 0, 0, 0}, &args38);
		p38.exprs.push_back(BoundExprDesc{0, 1, 2, 2, 0});
		p38.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p38);
		assert(arena.TryInt128Slot(2)[0] == WideIntFromInt64(6000000000000000000LL) * 2);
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
	TestPhase1ATypesConjunctionInt128AndSparse();
	TestPhase1BFlatStringWriterAndRealOverflow();
	TestPhase1B2ValidityMaskKernels();
	TestPhase1B3NativeBanksAndInt128();
	std::printf("yaap_core_unit: ALL TESTS PASSED\n");
	return 0;
}
