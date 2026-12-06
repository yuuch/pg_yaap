#include "parallel/pipeline/pipeline_expr_eval.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
#include "utils/memutils.h"
}

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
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

class PipelineChunkArenaAdapter final : public EvalBatchArena {
public:
	PipelineChunkArenaAdapter(PipelineChunk &chunk, ExprEvalScratchState &scratch) noexcept
		: chunk_(chunk), scratch_(scratch)
	{
		BindDecimalSpecialMasks(chunk.dec_special_slot_mask, &scratch.dec_special_mask,
								kDataChunkMaxSlots);
	}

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
		const size_t cur_cap = chunk_.string_arena.capacity();
		const size_t target = (needed <= cur_cap)
			? cur_cap
			: std::max<size_t>(needed, cur_cap * 2 + 4096);
		chunk_.string_arena.resize(target);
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
		scratch_.scratch_validity_dirty_mask |= (uint64_t{1} << idx);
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
		SetDecimalMayHaveSpecial(slot, DecimalMayHaveSpecial(source_slot));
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
				throw CoreEvalError(CoreErrorCode::INTERNAL,
									"unsupported bank_type in SetDictionary");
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
		/* An INT64 / INT128 constant is special exactly when its value is one. */
		const PhysicalType kind = yaap::core::CanonicalBankType(cs.kind);
		const bool may = !cs.is_null &&
						 ((kind == PhysicalType::INT64 &&
						   yaap::core::IsDecimalSpecial(cs.val.i64)) ||
						  (kind == PhysicalType::INT128 &&
						   yaap::core::IsDecimalSpecial(cs.val.i128)));
		SetDecimalMayHaveSpecial(slot, may);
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
		Assert(slot >= ExprEvalScratchState::kScratchSlotBase);
		const uint16_t idx = static_cast<uint16_t>(slot - ExprEvalScratchState::kScratchSlotBase);
		Assert(idx < ExprEvalScratchState::kScratchSlotCount);
		return idx;
	}

	template <typename T>
	T *AllocScratchArray()
	{
		const size_t align =
			std::max<size_t>(kVectorSimdAlignment, std::max<size_t>(alignof(T), alignof(void *)));
		if (scratch_.buf_mcxt != nullptr)
			return static_cast<T *>(
				MemoryContextAllocAligned(scratch_.buf_mcxt, sizeof(T) * DEFAULT_CHUNK_SIZE, align, MCXT_ALLOC_ZERO));
		void *raw = nullptr;
		if (::posix_memalign(&raw, align, sizeof(T) * DEFAULT_CHUNK_SIZE) != 0 || raw == nullptr)
			throw std::bad_alloc();
		std::memset(raw, 0, sizeof(T) * DEFAULT_CHUNK_SIZE);
		return static_cast<T *>(raw);
	}

	EvalValidityMask *AllocScratchValidityMask()
	{
		void *raw = nullptr;
		if (scratch_.buf_mcxt != nullptr)
		{
			raw = MemoryContextAllocAligned(
				scratch_.buf_mcxt, sizeof(EvalValidityMask), alignof(EvalValidityMask), 0);
		}
		else
		{
			const size_t align = std::max<size_t>(alignof(EvalValidityMask), alignof(void *));
			if (::posix_memalign(&raw, align, sizeof(EvalValidityMask)) != 0 || raw == nullptr)
				throw std::bad_alloc();
		}
		return new (raw) EvalValidityMask();
	}

	PipelineChunk &chunk_;
	ExprEvalScratchState &scratch_;
};

static EvalBatch
MakeEvalBatch(PipelineChunk &chunk, PipelineChunkArenaAdapter &arena) noexcept
{
	EvalBatch batch;
	batch.physical_count = chunk.count;
	batch.has_selection = chunk.has_selection;
	batch.sel_rows = chunk.has_selection ? chunk.sel.row_ids : nullptr;
	batch.sel_count = chunk.sel.count;
	batch.arena = &arena;
	return batch;
}

static EvalCtx
MakeEvalCtx(ExecCtx &ctx, const PipelineChunk &chunk, ExprEvalScratchState &scratch) noexcept
{
	EvalCtx eval_ctx;
	eval_ctx.host_scratch_context = scratch.scratch_mcxt;
	eval_ctx.host_exec_state = ctx.control;
	eval_ctx.mask_frame_pool = &scratch.mask_frame_pool;
	eval_ctx.active_rows_override = nullptr;
	eval_ctx.active_count_override = 0;
	eval_ctx.partial_selection = chunk.has_selection;
	return eval_ctx;
}

}  /* namespace */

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

ExprEvalScratchState::~ExprEvalScratchState()
{
	Destroy();
}

void
ExprEvalScratchState::ResetScratchEphemeralState() noexcept
{
	scratch_const_mask = 0;
	mask_frame_pool.depth = 0;
	uint64_t dirty = scratch_validity_dirty_mask;
	scratch_validity_dirty_mask = 0;
	while (dirty != 0)
	{
		const unsigned idx = static_cast<unsigned>(__builtin_ctzll(dirty));
		dirty &= (dirty - 1);
		if (scratch_validity[idx] != nullptr)
			scratch_validity[idx]->set_all_valid();
	}
}

void
ExprEvalScratchState::Destroy() noexcept
{
	local_program.ClearResolvedBindings();
	if (buf_mcxt != nullptr)
	{
		MemoryContextDelete(buf_mcxt);
		buf_mcxt = nullptr;
	}
	else
	{
		auto free_bank = [](auto *arr) {
			for (uint16_t i = 0; i < kScratchSlotCount; ++i)
			{
				if (arr[i] != nullptr)
				{
					std::free(arr[i]);
					arr[i] = nullptr;
				}
			}
		};
		free_bank(scratch_u8);
		free_bank(scratch_i16);
		free_bank(scratch_i32);
		free_bank(scratch_u32);
		free_bank(scratch_i64);
		free_bank(scratch_i128);
		free_bank(scratch_f32);
		free_bank(scratch_f64);
		free_bank(scratch_str);
		free_bank(scratch_validity);
	}
	if (scratch_mcxt != nullptr)
	{
		MemoryContextDelete(scratch_mcxt);
		scratch_mcxt = nullptr;
	}
	std::memset(scratch_u8, 0, sizeof(scratch_u8));
	std::memset(scratch_i16, 0, sizeof(scratch_i16));
	std::memset(scratch_i32, 0, sizeof(scratch_i32));
	std::memset(scratch_u32, 0, sizeof(scratch_u32));
	std::memset(scratch_i64, 0, sizeof(scratch_i64));
	std::memset(scratch_i128, 0, sizeof(scratch_i128));
	std::memset(scratch_f32, 0, sizeof(scratch_f32));
	std::memset(scratch_f64, 0, sizeof(scratch_f64));
	std::memset(scratch_str, 0, sizeof(scratch_str));
	std::memset(scratch_validity, 0, sizeof(scratch_validity));
	scratch_const_mask = 0;
	mask_frame_pool.depth = 0;
	mask_frame_pool.frames.clear();
	initialized = false;
}

void
ExprEvalScratchState::Init(MemoryContext parent_mcxt, const yaap::core::ExprProgram &program)
{
	Destroy();
	if (parent_mcxt != nullptr)
	{
		scratch_mcxt = AllocSetContextCreate(
			parent_mcxt, "YAAP expr scratch", ALLOCSET_DEFAULT_SIZES);
		buf_mcxt = AllocSetContextCreate(
			parent_mcxt, "YAAP expr scratch buffers", ALLOCSET_DEFAULT_SIZES);
	}
	local_program.exprs = program.exprs;
	local_program.steps = program.steps;
	local_program.extra_args = program.extra_args;
	local_program.const_bytes = program.const_bytes;
	local_program.func_bindings = program.func_bindings;
	local_program.host_func_blob = program.host_func_blob;

	bool ok = true;
	CoreErrorCode err_code = CoreErrorCode::INTERNAL;
	int host_sqlstate = 0;
	char err_buf[512];
	err_buf[0] = '\0';
	try
	{
		local_program.ResolveBindings(nullptr, buf_mcxt);
		initialized = true;
	}
	catch (const CoreEvalError &e)
	{
		ok = false;
		err_code = e.code();
		host_sqlstate = e.host_sqlstate();
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "expr binding failed");
	}
	catch (const std::exception &e)
	{
		ok = false;
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "expr init failed");
	}
	if (!ok)
	{
		Destroy();
		ereport(ERROR,
				(errcode(host_sqlstate != 0 ? host_sqlstate : SqlStateForCoreError(err_code)),
				 errmsg("pg_yaap: %s", err_buf)));
	}
}

void
EvalExprProgramExecute(ExecCtx &ctx, PipelineChunk &chunk, ExprEvalScratchState &scratch)
{
	if (chunk.logical_count() == 0)
		return;
	if (!scratch.initialized)
		elog(ERROR, "pg_yaap: ExprProgram executed before state initialization");

	PipelineChunkArenaAdapter arena(chunk, scratch);
	EvalCtx eval_ctx = MakeEvalCtx(ctx, chunk, scratch);
	EvalBatch batch = MakeEvalBatch(chunk, arena);

	bool ok = true;
	CoreErrorCode err_code = CoreErrorCode::INTERNAL;
	int host_sqlstate = 0;
	char err_buf[512];
	err_buf[0] = '\0';
	try
	{
		const auto &prog = scratch.local_program;
		for (const auto &expr : prog.exprs)
		{
			if (static_cast<size_t>(expr.first_step_idx) + static_cast<size_t>(expr.n_steps) >
				prog.steps.size())
			{
				throw CoreEvalError(CoreErrorCode::INTERNAL,
									"projection step range exceeds program step tape");
			}
			scratch.ResetScratchEphemeralState();
			if (expr.n_steps == 0)
				continue;
			ExprExecutor::ExecuteRange(
				eval_ctx, batch, prog, expr.first_step_idx, expr.n_steps);
		}
		scratch.ResetScratchEphemeralState();
	}
	catch (const CoreEvalError &e)
	{
		ok = false;
		err_code = e.code();
		host_sqlstate = e.host_sqlstate();
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "expression evaluation failed");
	}
	catch (const std::exception &e)
	{
		ok = false;
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "expression evaluation exception");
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
}

uint16_t
EvalExprProgramSelect(ExecCtx &ctx,
					  PipelineChunk &chunk,
					  ExprEvalScratchState &scratch,
					  uint16_t *out_rows)
{
	if (chunk.logical_count() == 0 || out_rows == nullptr)
		return 0;
	if (!scratch.initialized)
		elog(ERROR, "pg_yaap: ExprProgram selected before state initialization");

	PipelineChunkArenaAdapter arena(chunk, scratch);
	EvalCtx eval_ctx = MakeEvalCtx(ctx, chunk, scratch);
	EvalBatch batch = MakeEvalBatch(chunk, arena);

	uint16_t out_count = 0;
	bool ok = true;
	CoreErrorCode err_code = CoreErrorCode::INTERNAL;
	int host_sqlstate = 0;
	char err_buf[512];
	err_buf[0] = '\0';
	try
	{
		scratch.ResetScratchEphemeralState();
		out_count = ExprExecutor::Select(eval_ctx, batch, scratch.local_program, out_rows);
	}
	catch (const CoreEvalError &e)
	{
		ok = false;
		err_code = e.code();
		host_sqlstate = e.host_sqlstate();
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "filter selection evaluation failed");
	}
	catch (const std::exception &e)
	{
		ok = false;
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "filter selection evaluation exception");
	}
	if (!ok)
	{
		ereport(ERROR,
				(errcode(host_sqlstate != 0 ? host_sqlstate : SqlStateForCoreError(err_code)),
				 errmsg("%s", err_buf)));
	}
	return out_count;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
