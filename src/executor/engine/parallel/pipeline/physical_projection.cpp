#include "parallel/pipeline/physical_projection.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
#include "utils/memutils.h"
}

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace pg_yaap {
namespace pipeline {

namespace {

using yaap::core::CoreErrorCode;
using yaap::core::CoreEvalError;
using yaap::core::EvalBatch;
using yaap::core::EvalBatchArena;
using yaap::core::EvalCtx;
using yaap::core::EvalStringRef;
using yaap::core::EvalValidityMask;
using yaap::core::ExprExecutor;
using yaap::core::NumericWideInt;
using yaap::core::PhysicalType;

static_assert(sizeof(EvalStringRef) == sizeof(VecStringRef),
			  "EvalStringRef and VecStringRef sizes must match");
static_assert(offsetof(EvalStringRef, len) == offsetof(VecStringRef, len) &&
			  offsetof(EvalStringRef, offset) == offsetof(VecStringRef, offset) &&
			  offsetof(EvalStringRef, prefix) == offsetof(VecStringRef, prefix),
			  "EvalStringRef and VecStringRef field layout must match");

int
SqlStateForCoreError(CoreErrorCode code) noexcept
{
	switch (code)
	{
		case CoreErrorCode::DIVISION_BY_ZERO:
			return ERRCODE_DIVISION_BY_ZERO;
		case CoreErrorCode::NUMERIC_OUT_OF_RANGE:
			return ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE;
		case CoreErrorCode::INVALID_TEXT_REPRESENTATION:
			return ERRCODE_INVALID_TEXT_REPRESENTATION;
		case CoreErrorCode::INTERNAL:
		default:
			return ERRCODE_INTERNAL_ERROR;
	}
}

class PipelineChunkArenaAdapter final : public EvalBatchArena {
public:
	PipelineChunkArenaAdapter(PipelineChunk &chunk, ProjectionOperatorState &scratch) noexcept
		: chunk_(chunk), scratch_(scratch) {}

	EvalStringRef StoreStringBytes(const char *data, uint32_t len) override
	{
		VecStringRef vref = chunk_.store_string_bytes(data, len);
		EvalStringRef out{};
		std::memcpy(&out, &vref, sizeof(out));
		return out;
	}

	const char *StringArenaData() const noexcept override
	{
		return chunk_.string_arena.empty() ? nullptr : chunk_.string_arena.data();
	}

	char *ReserveStringArena(uint32_t min_extra,
							 uint32_t &out_offset,
							 uint32_t &out_avail) override
	{
		const size_t cur = chunk_.string_arena.size();
		out_offset = static_cast<uint32_t>(cur);
		const size_t needed = cur + static_cast<size_t>(min_extra);
		const size_t cap = std::max<size_t>(
			chunk_.string_arena.capacity(),
			std::max<size_t>(needed, chunk_.string_arena.capacity() * 2 + 4096));
		chunk_.string_arena.resize(cap);
		out_avail = static_cast<uint32_t>(chunk_.string_arena.size() - cur);
		return chunk_.string_arena.data() + cur;
	}

	void TruncateStringArena(uint32_t used_size) noexcept override
	{
		if (used_size <= chunk_.string_arena.size())
			chunk_.string_arena.resize(used_size);
	}

	uint8_t *EnsureUInt8Slot(uint8_t slot) override
	{
		return EnsureTypedSlot(slot, chunk_.uint8_columns, scratch_.scratch_u8);
	}

	int16_t *EnsureInt16Slot(uint8_t slot) override
	{
		return EnsureTypedSlot(slot, chunk_.int16_columns, scratch_.scratch_i16);
	}

	int32_t *EnsureInt32Slot(uint8_t slot) override
	{
		return EnsureTypedSlot(slot, chunk_.int32_columns, scratch_.scratch_i32);
	}

	uint32_t *EnsureUInt32Slot(uint8_t slot) override
	{
		return EnsureTypedSlot(slot, chunk_.uint32_columns, scratch_.scratch_u32);
	}

	int64_t *EnsureInt64Slot(uint8_t slot) override
	{
		return EnsureTypedSlot(slot, chunk_.int64_columns, scratch_.scratch_i64);
	}

	NumericWideInt *EnsureInt128Slot(uint8_t slot) override
	{
		return EnsureTypedSlot(slot, chunk_.int128_columns, scratch_.scratch_i128);
	}

	float *EnsureFloat32Slot(uint8_t slot) override
	{
		return EnsureTypedSlot(slot, chunk_.float32_columns, scratch_.scratch_f32);
	}

	double *EnsureDoubleSlot(uint8_t slot) override
	{
		return EnsureTypedSlot(slot, chunk_.double_columns, scratch_.scratch_f64);
	}

	EvalStringRef *EnsureStringSlot(uint8_t slot) override
	{
		if (slot < kDataChunkMaxSlots)
			return reinterpret_cast<EvalStringRef *>(chunk_.string_columns[slot]);
		const uint16_t idx = ScratchIdx(slot);
		if (scratch_.scratch_str[idx] == nullptr)
			scratch_.scratch_str[idx] = AllocScratchArray<EvalStringRef>();
		return scratch_.scratch_str[idx];
	}

	EvalValidityMask *EnsureValiditySlot(uint8_t slot) override
	{
		if (slot < kDataChunkMaxSlots)
			return &chunk_.validity(slot);
		const uint16_t idx = ScratchIdx(slot);
		if (scratch_.scratch_validity[idx] == nullptr)
			scratch_.scratch_validity[idx] = AllocScratchValidityMask();
		return scratch_.scratch_validity[idx];
	}

	const uint8_t *TryUInt8Slot(uint8_t slot) const noexcept override
	{
		return TryTypedSlot(slot, chunk_.uint8_columns, scratch_.scratch_u8);
	}

	const int16_t *TryInt16Slot(uint8_t slot) const noexcept override
	{
		return TryTypedSlot(slot, chunk_.int16_columns, scratch_.scratch_i16);
	}

	const int32_t *TryInt32Slot(uint8_t slot) const noexcept override
	{
		return TryTypedSlot(slot, chunk_.int32_columns, scratch_.scratch_i32);
	}

	const uint32_t *TryUInt32Slot(uint8_t slot) const noexcept override
	{
		return TryTypedSlot(slot, chunk_.uint32_columns, scratch_.scratch_u32);
	}

	const int64_t *TryInt64Slot(uint8_t slot) const noexcept override
	{
		return TryTypedSlot(slot, chunk_.int64_columns, scratch_.scratch_i64);
	}

	const NumericWideInt *TryInt128Slot(uint8_t slot) const noexcept override
	{
		return TryTypedSlot(slot, chunk_.int128_columns, scratch_.scratch_i128);
	}

	const float *TryFloat32Slot(uint8_t slot) const noexcept override
	{
		return TryTypedSlot(slot, chunk_.float32_columns, scratch_.scratch_f32);
	}

	const double *TryDoubleSlot(uint8_t slot) const noexcept override
	{
		return TryTypedSlot(slot, chunk_.double_columns, scratch_.scratch_f64);
	}

	const EvalStringRef *TryStringSlot(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return reinterpret_cast<const EvalStringRef *>(chunk_.string_columns.try_get(slot));
		return scratch_.scratch_str[ScratchIdx(slot)];
	}

	const EvalValidityMask *TryValiditySlot(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.validity_masks.try_get(slot);
		return scratch_.scratch_validity[ScratchIdx(slot)];
	}

	bool IsConstant(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.is_constant(slot);
		const uint16_t idx = ScratchIdx(slot);
		return (scratch_.scratch_const_mask & (uint64_t{1} << idx)) != 0;
	}

	void ClearConstant(uint8_t slot) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.clear_constant(slot);
			return;
		}
		const uint16_t idx = ScratchIdx(slot);
		scratch_.scratch_const_mask &= ~(uint64_t{1} << idx);
		scratch_.scratch_const[idx] = VecConstantSlot{};
	}

	void MaterializeConstant(uint8_t slot) override
	{
		if (!IsConstant(slot))
			return;
		const uint16_t n = chunk_.count;
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.materialize_constant_slot(slot, n);
			return;
		}
		const uint16_t idx = ScratchIdx(slot);
		const VecConstantSlot sc = scratch_.scratch_const[idx];
		ClearConstant(slot);

		if (sc.is_null)
			EnsureValiditySlot(slot)->set_all_null(n);
		else if (scratch_.scratch_validity[idx] != nullptr)
			scratch_.scratch_validity[idx]->set_all_valid();

		switch (yaap::core::CanonicalBankType(sc.kind))
		{
			case PhysicalType::INT8:    FillScratchConst(EnsureUInt8Slot(slot), sc.val.u8, n); break;
			case PhysicalType::INT16:   FillScratchConst(EnsureInt16Slot(slot), sc.val.i16, n); break;
			case PhysicalType::INT32:   FillScratchConst(EnsureInt32Slot(slot), sc.val.i32, n); break;
			case PhysicalType::UINT32:  FillScratchConst(EnsureUInt32Slot(slot), sc.val.u32, n); break;
			case PhysicalType::INT64:   FillScratchConst(EnsureInt64Slot(slot), sc.val.i64, n); break;
			case PhysicalType::INT128:  FillScratchConst(EnsureInt128Slot(slot), sc.val.i128, n); break;
			case PhysicalType::FLOAT32: FillScratchConst(EnsureFloat32Slot(slot), sc.val.f32, n); break;
			case PhysicalType::FLOAT64: FillScratchConst(EnsureDoubleSlot(slot), sc.val.f64, n); break;
			case PhysicalType::STRING:
			{
				EvalStringRef er{};
				std::memcpy(&er, &sc.val.str, sizeof(er));
				FillScratchConst(EnsureStringSlot(slot), er, n);
				break;
			}
			default:
				break;
		}
	}

	bool ConstantIsNull(uint8_t slot) const noexcept override
	{
		return ConstSlotRef(slot).is_null;
	}

	PhysicalType ConstantBankType(uint8_t slot) const noexcept override
	{
		return yaap::core::CanonicalBankType(ConstSlotRef(slot).kind);
	}

	uint8_t ConstantUInt8(uint8_t slot) const noexcept override
	{
		return ConstSlotRef(slot).val.u8;
	}

	int16_t ConstantInt16(uint8_t slot) const noexcept override
	{
		return ConstSlotRef(slot).val.i16;
	}

	int32_t ConstantInt32(uint8_t slot) const noexcept override
	{
		return ConstSlotRef(slot).val.i32;
	}

	uint32_t ConstantUInt32(uint8_t slot) const noexcept override
	{
		return ConstSlotRef(slot).val.u32;
	}

	int64_t ConstantInt64(uint8_t slot) const noexcept override
	{
		return ConstSlotRef(slot).val.i64;
	}

	NumericWideInt ConstantInt128(uint8_t slot) const noexcept override
	{
		return ConstSlotRef(slot).val.i128;
	}

	float ConstantFloat32(uint8_t slot) const noexcept override
	{
		return ConstSlotRef(slot).val.f32;
	}

	double ConstantDouble(uint8_t slot) const noexcept override
	{
		return ConstSlotRef(slot).val.f64;
	}

	EvalStringRef ConstantString(uint8_t slot) const noexcept override
	{
		EvalStringRef ref{};
		std::memcpy(&ref, &ConstSlotRef(slot).val.str, sizeof(ref));
		return ref;
	}

	void SetNullConstant(uint8_t slot, PhysicalType bank_type) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_null_constant(slot, bank_type);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = yaap::core::CanonicalBankType(bank_type);
		cs.is_null = true;
		SetScratchConst(slot, cs);
	}

	void SetUInt8Constant(uint8_t slot, uint8_t val, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_uint8_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::INT8;
		cs.is_null = is_null;
		cs.val.u8 = is_null ? 0 : val;
		SetScratchConst(slot, cs);
	}

	void SetInt16Constant(uint8_t slot, int16_t val, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_int16_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::INT16;
		cs.is_null = is_null;
		cs.val.i16 = is_null ? 0 : val;
		SetScratchConst(slot, cs);
	}

	void SetInt32Constant(uint8_t slot, int32_t val, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_int32_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::INT32;
		cs.is_null = is_null;
		cs.val.i32 = is_null ? 0 : val;
		SetScratchConst(slot, cs);
	}

	void SetUInt32Constant(uint8_t slot, uint32_t val, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_uint32_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::UINT32;
		cs.is_null = is_null;
		cs.val.u32 = is_null ? 0 : val;
		SetScratchConst(slot, cs);
	}

	void SetInt64Constant(uint8_t slot, int64_t val, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_int64_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::INT64;
		cs.is_null = is_null;
		cs.val.i64 = is_null ? 0 : val;
		SetScratchConst(slot, cs);
	}

	void SetInt128Constant(uint8_t slot, NumericWideInt val, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_int128_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::INT128;
		cs.is_null = is_null;
		cs.val.i128 = is_null ? NumericWideInt(0) : val;
		SetScratchConst(slot, cs);
	}

	void SetFloat32Constant(uint8_t slot, float val, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_float32_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::FLOAT32;
		cs.is_null = is_null;
		cs.val.f32 = is_null ? 0.0f : val;
		SetScratchConst(slot, cs);
	}

	void SetDoubleConstant(uint8_t slot, double val, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_double_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::FLOAT64;
		cs.is_null = is_null;
		cs.val.f64 = is_null ? 0.0 : val;
		SetScratchConst(slot, cs);
	}

	void SetStringConstant(uint8_t slot, const char *ptr, uint32_t len, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_string_constant(slot, ptr, len, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::STRING;
		cs.is_null = is_null;
		if (!is_null)
		{
			EvalStringRef er = StoreStringBytes(ptr, len);
			std::memcpy(&cs.val.str, &er, sizeof(cs.val.str));
		}
		SetScratchConst(slot, cs);
	}

	void CopyConstantSlot(uint8_t dst_slot, uint8_t src_slot) override
	{
		if (dst_slot == src_slot)
			return;
		if (dst_slot < kDataChunkMaxSlots && src_slot < kDataChunkMaxSlots)
		{
			chunk_.copy_constant_slot(dst_slot, src_slot);
			return;
		}
		const VecConstantSlot &sc = ConstSlotRef(src_slot);
		const bool is_null = sc.is_null;
		switch (yaap::core::CanonicalBankType(sc.kind))
		{
			case PhysicalType::INT8:    SetUInt8Constant(dst_slot, sc.val.u8, is_null); break;
			case PhysicalType::INT16:   SetInt16Constant(dst_slot, sc.val.i16, is_null); break;
			case PhysicalType::INT32:   SetInt32Constant(dst_slot, sc.val.i32, is_null); break;
			case PhysicalType::UINT32:  SetUInt32Constant(dst_slot, sc.val.u32, is_null); break;
			case PhysicalType::INT64:   SetInt64Constant(dst_slot, sc.val.i64, is_null); break;
			case PhysicalType::INT128:  SetInt128Constant(dst_slot, sc.val.i128, is_null); break;
			case PhysicalType::FLOAT32: SetFloat32Constant(dst_slot, sc.val.f32, is_null); break;
			case PhysicalType::FLOAT64: SetDoubleConstant(dst_slot, sc.val.f64, is_null); break;
			case PhysicalType::STRING:
			{
				EvalStringRef er{};
				std::memcpy(&er, &sc.val.str, sizeof(er));
				const char *ptr = is_null ? "" : yaap::core::EvalStringDataPtr(er, StringArenaData());
				SetStringConstant(dst_slot, ptr, is_null ? 0 : er.len, is_null);
				break;
			}
			default:
				SetNullConstant(dst_slot, sc.kind);
				break;
		}
	}

	bool HasDictionary(uint8_t slot) const noexcept override
	{
		return slot < kDataChunkMaxSlots && chunk_.has_dictionary(slot);
	}

	uint8_t DictionarySourceSlot(uint8_t slot) const noexcept override
	{
		return slot < kDataChunkMaxSlots ? chunk_.dictionary_source_slot(slot) : slot;
	}

	const uint16_t *DictionaryIndices(uint8_t slot) const noexcept override
	{
		return slot < kDataChunkMaxSlots ? chunk_.dictionary_indices(slot) : nullptr;
	}

	void MaterializeDictionary(uint8_t slot) override
	{
		if (slot < kDataChunkMaxSlots)
			chunk_.materialize_dictionary_slot(slot, chunk_.count);
	}

	void SetDictionary(uint8_t slot,
					   PhysicalType bank_type,
					   uint8_t source_slot,
					   const uint16_t *indices,
					   uint16_t logical_count) override
	{
		if (slot < kDataChunkMaxSlots && source_slot < kDataChunkMaxSlots)
		{
			chunk_.set_dictionary(slot, bank_type, source_slot, indices, logical_count);
			return;
		}

		/* Scatter into flat storage when either side is in worker scratch slots. */
		ClearConstant(slot);
		const EvalValidityMask *src_vm = TryValiditySlot(source_slot);
		const bool has_src_nulls = (src_vm != nullptr && !src_vm->all_valid);
		if (!has_src_nulls)
		{
			if (EvalValidityMask *dst_vm = (slot < kDataChunkMaxSlots)
					? chunk_.validity_masks.try_get(slot)
					: scratch_.scratch_validity[ScratchIdx(slot)])
			{
				dst_vm->set_all_valid();
			}
		}
		EvalValidityMask tmp_vm;
		switch (yaap::core::CanonicalBankType(bank_type))
		{
			case PhysicalType::INT8:
				ScatterDictBank(EnsureUInt8Slot(source_slot), EnsureUInt8Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::INT16:
				ScatterDictBank(EnsureInt16Slot(source_slot), EnsureInt16Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::INT32:
				ScatterDictBank(EnsureInt32Slot(source_slot), EnsureInt32Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::UINT32:
				ScatterDictBank(EnsureUInt32Slot(source_slot), EnsureUInt32Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::INT64:
				ScatterDictBank(EnsureInt64Slot(source_slot), EnsureInt64Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::INT128:
				ScatterDictBank(EnsureInt128Slot(source_slot), EnsureInt128Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::FLOAT32:
				ScatterDictBank(EnsureFloat32Slot(source_slot), EnsureFloat32Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::FLOAT64:
				ScatterDictBank(EnsureDoubleSlot(source_slot), EnsureDoubleSlot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::STRING:
				ScatterDictBank(EnsureStringSlot(source_slot), EnsureStringSlot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			default:
				elog(ERROR, "pg_yaap: unsupported bank_type=%u in SetDictionary",
				     static_cast<unsigned>(bank_type));
		}
		if (has_src_nulls)
		{
			if (!tmp_vm.all_valid)
			{
				EnsureValiditySlot(slot)->copy_from(tmp_vm, logical_count);
			}
			else if (EvalValidityMask *dst_vm = (slot < kDataChunkMaxSlots)
						 ? chunk_.validity_masks.try_get(slot)
						 : scratch_.scratch_validity[ScratchIdx(slot)])
			{
				dst_vm->set_all_valid();
			}
		}
	}

private:
	template <typename T>
	T *EnsureTypedSlot(uint8_t slot,
					   DataChunkColumnBank<T, DEFAULT_CHUNK_SIZE> &chunk_bank,
					   T **scratch_arr)
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_bank[slot];
		const uint16_t idx = ScratchIdx(slot);
		if (scratch_arr[idx] == nullptr)
			scratch_arr[idx] = AllocScratchArray<T>();
		return scratch_arr[idx];
	}

	template <typename T>
	const T *TryTypedSlot(uint8_t slot,
						  const DataChunkColumnBank<T, DEFAULT_CHUNK_SIZE> &chunk_bank,
						  T *const *scratch_arr) const noexcept
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_bank.try_get(slot);
		return scratch_arr[ScratchIdx(slot)];
	}

	const VecConstantSlot &ConstSlotRef(uint8_t slot) const noexcept
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.constants[slot];
		return scratch_.scratch_const[ScratchIdx(slot)];
	}

	void SetScratchConst(uint8_t slot, const VecConstantSlot &cs) noexcept
	{
		const uint16_t idx = ScratchIdx(slot);
		scratch_.scratch_const_mask |= (uint64_t{1} << idx);
		scratch_.scratch_const[idx] = cs;
	}

	template <typename T>
	static void FillScratchConst(T *dst, T val, uint16_t n) noexcept
	{
		for (uint16_t r = 0; r < n; ++r)
			dst[r] = val;
	}

	template <typename T>
	static void ScatterDictBank(const T *src,
								T *dst,
								const uint16_t *indices,
								uint16_t logical_count,
								bool has_src_nulls,
								const EvalValidityMask *src_vm,
								EvalValidityMask &tmp_vm) noexcept
	{
		for (uint16_t r = 0; r < logical_count; ++r)
		{
			const uint16_t src_r = indices[r];
			if (has_src_nulls && src_vm->row_is_null(src_r))
				tmp_vm.set_null(r);
			else
				dst[r] = src[src_r];
		}
	}
	static uint16_t ScratchIdx(uint8_t slot) noexcept
	{
		Assert(slot >= ProjectionOperatorState::kScratchSlotBase);
		const uint16_t idx = static_cast<uint16_t>(slot - ProjectionOperatorState::kScratchSlotBase);
		Assert(idx < ProjectionOperatorState::kScratchSlotCount);
		return idx;
	}

	template <typename T>
	T *AllocScratchArray()
	{
		if (scratch_.buf_mcxt == nullptr)
			elog(ERROR, "pg_yaap: projection scratch buffer context missing");
		return static_cast<T *>(
			MemoryContextAllocZero(scratch_.buf_mcxt, sizeof(T) * DEFAULT_CHUNK_SIZE));
	}

	EvalValidityMask *AllocScratchValidityMask()
	{
		if (scratch_.buf_mcxt == nullptr)
			elog(ERROR, "pg_yaap: projection scratch buffer context missing");
		void *raw = MemoryContextAllocAligned(
			scratch_.buf_mcxt, sizeof(EvalValidityMask), alignof(EvalValidityMask), 0);
		return new (raw) EvalValidityMask();
	}

	PipelineChunk &chunk_;
	ProjectionOperatorState &scratch_;
};

}  // namespace

std::unique_ptr<OperatorState>
PhysicalProjection::GetOperatorState(ExecCtx &ctx)
{
	auto st = std::make_unique<ProjectionOperatorState>();
	MemoryContext parent = ctx.mcxt != nullptr ? ctx.mcxt : CurrentMemoryContext;
	st->scratch_mcxt = AllocSetContextCreate(
		parent, "YAAP projection expr scratch", ALLOCSET_DEFAULT_SIZES);
	st->buf_mcxt = AllocSetContextCreate(
		parent, "YAAP projection scratch buffers", ALLOCSET_DEFAULT_SIZES);
	st->local_program.exprs = program_.exprs;
	st->local_program.steps = program_.steps;
	st->local_program.extra_args = program_.extra_args;
	st->local_program.const_bytes = program_.const_bytes;
	st->local_program.func_bindings = program_.func_bindings;
	st->local_program.host_func_blob = program_.host_func_blob;

	bool ok = true;
	CoreErrorCode err_code = CoreErrorCode::INTERNAL;
	int host_sqlstate = 0;
	char err_buf[512];
	err_buf[0] = '\0';
	try
	{
		st->local_program.ResolveBindings(nullptr, st->buf_mcxt);
		st->initialized = true;
	}
	catch (const CoreEvalError &e)
	{
		ok = false;
		err_code = e.code();
		host_sqlstate = e.host_sqlstate();
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "projection binding failed");
	}
	catch (const std::exception &e)
	{
		ok = false;
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "projection init failed");
	}
	if (!ok)
	{
		st.reset();
		ereport(ERROR,
				(errcode(host_sqlstate != 0 ? host_sqlstate : SqlStateForCoreError(err_code)),
				 errmsg("pg_yaap: %s", err_buf)));
	}
	return st;
}

OperatorResultType
PhysicalProjection::ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state)
{
	auto &op_state = static_cast<ProjectionOperatorState &>(state);
	if (chunk.logical_count() == 0)
	{
		chunk.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	if (!op_state.initialized)
		elog(ERROR, "pg_yaap: PhysicalProjection executed before state initialization");

	PipelineChunkArenaAdapter arena(chunk, op_state);
	EvalCtx eval_ctx;
	eval_ctx.host_scratch_context = op_state.scratch_mcxt;
	eval_ctx.host_exec_state = ctx.control;
	eval_ctx.active_rows_override = nullptr;
	eval_ctx.active_count_override = 0;
	eval_ctx.partial_selection = chunk.has_selection;

	EvalBatch batch;
	batch.physical_count = chunk.count;
	batch.has_selection = chunk.has_selection;
	batch.sel_rows = chunk.has_selection ? chunk.sel.row_ids : nullptr;
	batch.sel_count = chunk.sel.count;
	batch.arena = &arena;

	bool ok = true;
	CoreErrorCode err_code = CoreErrorCode::INTERNAL;
	int host_sqlstate = 0;
	char err_buf[512];
	err_buf[0] = '\0';
	try
	{
		const auto &prog = op_state.local_program;
		for (const auto &expr : prog.exprs)
		{
			if (static_cast<size_t>(expr.first_step_idx) + static_cast<size_t>(expr.n_steps) >
				prog.steps.size())
				throw CoreEvalError(CoreErrorCode::INTERNAL,
									"projection step range exceeds program step tape");
			op_state.ResetScratchEphemeralState();
			if (expr.n_steps == 0)
				continue;
			ExprExecutor::ExecuteRange(
				eval_ctx, batch, prog, expr.first_step_idx, expr.n_steps);
		}
		op_state.ResetScratchEphemeralState();
	}
	catch (const CoreEvalError &e)
	{
		ok = false;
		err_code = e.code();
		host_sqlstate = e.host_sqlstate();
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "projection evaluation failed");
	}
	catch (const std::exception &e)
	{
		ok = false;
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "projection evaluation exception");
	}
	if (!ok)
	{
		ereport(ERROR,
				(errcode(host_sqlstate != 0 ? host_sqlstate : SqlStateForCoreError(err_code)),
				 errmsg("%s", err_buf)));
	}

	if (chunk.has_any_dictionary())
		chunk.materialize_dictionaries();
	if (chunk.has_any_constant())
		chunk.materialize_constants();
	return OperatorResultType::HAVE_MORE_OUTPUT;
}

OperatorResultType
PhysicalProjection::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
{
	auto &op_state = static_cast<ProjectionOperatorState &>(state);
	if (op_state.current_input_drained)
	{
		op_state.current_input_drained = false;
		out.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	out = in;
	const OperatorResultType res = ExecuteInPlace(ctx, out, state);
	op_state.current_input_drained = (res == OperatorResultType::HAVE_MORE_OUTPUT);
	return res;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
