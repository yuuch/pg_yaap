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

using yaap::core::BatchVectorBank;
using yaap::core::CoreErrorCode;
using yaap::core::CoreEvalError;
using yaap::core::EvalBatch;
using yaap::core::EvalBatchArena;
using yaap::core::EvalCtx;
using yaap::core::EvalStringRef;
using yaap::core::ExprExecutor;

static_assert(sizeof(EvalStringRef) == sizeof(VecStringRef),
			  "EvalStringRef and VecStringRef sizes must match");
static_assert(offsetof(EvalStringRef, len) == offsetof(VecStringRef, len) &&
			  offsetof(EvalStringRef, offset) == offsetof(VecStringRef, offset) &&
			  offsetof(EvalStringRef, prefix) == offsetof(VecStringRef, prefix),
			  "EvalStringRef and VecStringRef field layout must match");

inline bool
CoreWideFitsInt64(yaap::core::NumericWideInt v) noexcept
{
	return v >= static_cast<yaap::core::NumericWideInt>(INT64_MIN) &&
		   v <= static_cast<yaap::core::NumericWideInt>(INT64_MAX);
}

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

void
RecomputeAnyDictActive(PipelineChunk &chunk) noexcept
{
	bool any = false;
	for (uint16_t s = 0; s < kDataChunkMaxSlots; ++s)
	{
		if (chunk.int32_dict[s].active ||
			chunk.int64_dict[s].active ||
			chunk.double_dict[s].active ||
			chunk.string_dict[s].active)
		{
			any = true;
			break;
		}
	}
	chunk.any_dict_active = any;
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

	int32_t *EnsureInt32Slot(uint8_t slot) override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.int32_columns[slot];
		const uint16_t idx = ScratchIdx(slot);
		scratch_.scratch_wide_mask &= ~(uint64_t{1} << idx);
		if (scratch_.scratch_i32[idx] == nullptr)
			scratch_.scratch_i32[idx] = AllocScratchArray<int32_t>();
		return scratch_.scratch_i32[idx];
	}

	int64_t *EnsureInt64Slot(uint8_t slot) override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.int64_columns[slot];
		const uint16_t idx = ScratchIdx(slot);
		if (scratch_.scratch_i64[idx] == nullptr)
			scratch_.scratch_i64[idx] = AllocScratchArray<int64_t>();
		return scratch_.scratch_i64[idx];
	}

	double *EnsureDoubleSlot(uint8_t slot) override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.double_columns[slot];
		const uint16_t idx = ScratchIdx(slot);
		scratch_.scratch_wide_mask &= ~(uint64_t{1} << idx);
		if (scratch_.scratch_f64[idx] == nullptr)
			scratch_.scratch_f64[idx] = AllocScratchArray<double>();
		return scratch_.scratch_f64[idx];
	}

	EvalStringRef *EnsureStringSlot(uint8_t slot) override
	{
		if (slot < kDataChunkMaxSlots)
			return reinterpret_cast<EvalStringRef *>(chunk_.string_columns[slot]);
		const uint16_t idx = ScratchIdx(slot);
		scratch_.scratch_wide_mask &= ~(uint64_t{1} << idx);
		if (scratch_.scratch_str[idx] == nullptr)
			scratch_.scratch_str[idx] = AllocScratchArray<EvalStringRef>();
		return scratch_.scratch_str[idx];
	}

	uint8_t *EnsureNullsSlot(uint8_t slot) override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.nulls[slot];
		const uint16_t idx = ScratchIdx(slot);
		if (scratch_.scratch_nulls[idx] == nullptr)
			scratch_.scratch_nulls[idx] = AllocScratchArray<uint8_t>();
		return scratch_.scratch_nulls[idx];
	}

	const int32_t *TryInt32Slot(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.int32_columns.try_get(slot);
		return scratch_.scratch_i32[ScratchIdx(slot)];
	}

	const int64_t *TryInt64Slot(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.int64_columns.try_get(slot);
		return scratch_.scratch_i64[ScratchIdx(slot)];
	}

	const double *TryDoubleSlot(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.double_columns.try_get(slot);
		return scratch_.scratch_f64[ScratchIdx(slot)];
	}

	const EvalStringRef *TryStringSlot(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return reinterpret_cast<const EvalStringRef *>(chunk_.string_columns.try_get(slot));
		return scratch_.scratch_str[ScratchIdx(slot)];
	}

	const uint8_t *TryNullsSlot(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.nulls.try_get(slot);
		return scratch_.scratch_nulls[ScratchIdx(slot)];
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
		scratch_.scratch_const_kind[idx] = ProjectionOperatorState::ScratchConstKind::NONE;
		scratch_.scratch_const_is_null[idx] = false;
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
		const auto kind = scratch_.scratch_const_kind[idx];
		const bool is_null = scratch_.scratch_const_is_null[idx];
		const int32_t ci32 = scratch_.scratch_const_i32[idx];
		const int64_t ci64 = scratch_.scratch_const_i64[idx];
		const auto cwide = scratch_.scratch_const_wide[idx];
		const double cf64 = scratch_.scratch_const_f64[idx];
		const EvalStringRef cstr = scratch_.scratch_const_str[idx];
		ClearConstant(slot);

		uint8_t *nb = EnsureNullsSlot(slot);
		std::memset(nb, is_null ? 1 : 0, n);
		switch (kind)
		{
			case ProjectionOperatorState::ScratchConstKind::INT32:
			{
				int32_t *dst = EnsureInt32Slot(slot);
				for (uint16_t r = 0; r < n; ++r)
					dst[r] = ci32;
				break;
			}
			case ProjectionOperatorState::ScratchConstKind::INT64:
			{
				int64_t *dst = EnsureInt64Slot(slot);
				for (uint16_t r = 0; r < n; ++r)
					dst[r] = ci64;
				break;
			}
			case ProjectionOperatorState::ScratchConstKind::WIDE128:
			{
				if (scratch_.scratch_wide[idx] == nullptr)
					scratch_.scratch_wide[idx] = AllocScratchArray<yaap::core::NumericWideInt>();
				scratch_.scratch_wide_mask |= (uint64_t{1} << idx);
				yaap::core::NumericWideInt *wdst = scratch_.scratch_wide[idx];
				int64_t *idst = EnsureInt64Slot(slot);
				const int64_t lo = static_cast<int64_t>(yaap::core::WideIntLow64(cwide));
				for (uint16_t r = 0; r < n; ++r)
				{
					wdst[r] = cwide;
					idst[r] = lo;
				}
				break;
			}
			case ProjectionOperatorState::ScratchConstKind::DOUBLE:
			{
				double *dst = EnsureDoubleSlot(slot);
				for (uint16_t r = 0; r < n; ++r)
					dst[r] = cf64;
				break;
			}
			case ProjectionOperatorState::ScratchConstKind::STRING:
			{
				EvalStringRef *dst = EnsureStringSlot(slot);
				for (uint16_t r = 0; r < n; ++r)
					dst[r] = cstr;
				break;
			}
			case ProjectionOperatorState::ScratchConstKind::NONE:
				break;
		}
	}

	bool ConstantIsNull(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.constants[slot].is_null;
		return scratch_.scratch_const_is_null[ScratchIdx(slot)];
	}

	int32_t ConstantInt32(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.constants[slot].i32;
		return scratch_.scratch_const_i32[ScratchIdx(slot)];
	}

	int64_t ConstantInt64(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.constants[slot].i64;
		return scratch_.scratch_const_i64[ScratchIdx(slot)];
	}

	bool ConstantIsWide128(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.constants[slot].kind == VecConstantKind::WIDE128;
		return scratch_.scratch_const_kind[ScratchIdx(slot)] ==
			   ProjectionOperatorState::ScratchConstKind::WIDE128;
	}

	yaap::core::NumericWideInt ConstantWide128(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.constants[slot].wide;
		return scratch_.scratch_const_wide[ScratchIdx(slot)];
	}

	double ConstantDouble(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.constants[slot].f64;
		return scratch_.scratch_const_f64[ScratchIdx(slot)];
	}

	EvalStringRef ConstantString(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
		{
			EvalStringRef ref{};
			std::memcpy(&ref, &chunk_.constants[slot].str, sizeof(ref));
			return ref;
		}
		return scratch_.scratch_const_str[ScratchIdx(slot)];
	}

	void SetInt32Constant(uint8_t slot, int32_t val, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_int32_constant(slot, val, is_null);
			return;
		}
		const uint16_t idx = ScratchIdx(slot);
		scratch_.scratch_wide_mask &= ~(uint64_t{1} << idx);
		scratch_.scratch_const_mask |= (uint64_t{1} << idx);
		scratch_.scratch_const_kind[idx] = ProjectionOperatorState::ScratchConstKind::INT32;
		scratch_.scratch_const_is_null[idx] = is_null;
		scratch_.scratch_const_i32[idx] = is_null ? 0 : val;
		scratch_.scratch_const_i64[idx] = scratch_.scratch_const_i32[idx];
		scratch_.scratch_const_wide[idx] = yaap::core::NumericWideInt(scratch_.scratch_const_i64[idx]);
	}

	void SetInt64Constant(uint8_t slot, int64_t val, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_int64_constant(slot, val, is_null);
			return;
		}
		const uint16_t idx = ScratchIdx(slot);
		scratch_.scratch_wide_mask &= ~(uint64_t{1} << idx);
		scratch_.scratch_const_mask |= (uint64_t{1} << idx);
		scratch_.scratch_const_kind[idx] = ProjectionOperatorState::ScratchConstKind::INT64;
		scratch_.scratch_const_is_null[idx] = is_null;
		scratch_.scratch_const_i64[idx] = is_null ? 0 : val;
		scratch_.scratch_const_i32[idx] = static_cast<int32_t>(scratch_.scratch_const_i64[idx]);
		scratch_.scratch_const_wide[idx] = yaap::core::NumericWideInt(scratch_.scratch_const_i64[idx]);
	}

	void SetWide128Constant(uint8_t slot, yaap::core::NumericWideInt val, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_wide128_constant(slot, val, is_null);
			return;
		}
		if (!is_null && CoreWideFitsInt64(val))
		{
			SetInt64Constant(slot, static_cast<int64_t>(yaap::core::WideIntLow64(val)), false);
			return;
		}
		const uint16_t idx = ScratchIdx(slot);
		scratch_.scratch_wide_mask &= ~(uint64_t{1} << idx);
		scratch_.scratch_const_mask |= (uint64_t{1} << idx);
		scratch_.scratch_const_kind[idx] = ProjectionOperatorState::ScratchConstKind::WIDE128;
		scratch_.scratch_const_is_null[idx] = is_null;
		scratch_.scratch_const_wide[idx] = is_null ? yaap::core::NumericWideInt(0) : val;
		scratch_.scratch_const_i64[idx] = static_cast<int64_t>(yaap::core::WideIntLow64(scratch_.scratch_const_wide[idx]));
	}

	void SetDoubleConstant(uint8_t slot, double val, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_double_constant(slot, val, is_null);
			return;
		}
		const uint16_t idx = ScratchIdx(slot);
		scratch_.scratch_wide_mask &= ~(uint64_t{1} << idx);
		scratch_.scratch_const_mask |= (uint64_t{1} << idx);
		scratch_.scratch_const_kind[idx] = ProjectionOperatorState::ScratchConstKind::DOUBLE;
		scratch_.scratch_const_is_null[idx] = is_null;
		scratch_.scratch_const_f64[idx] = is_null ? 0.0 : val;
	}

	void SetStringConstant(uint8_t slot, const char *ptr, uint32_t len, bool is_null) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_string_constant(slot, ptr, len, is_null);
			return;
		}
		const uint16_t idx = ScratchIdx(slot);
		scratch_.scratch_wide_mask &= ~(uint64_t{1} << idx);
		scratch_.scratch_const_mask |= (uint64_t{1} << idx);
		scratch_.scratch_const_kind[idx] = ProjectionOperatorState::ScratchConstKind::STRING;
		scratch_.scratch_const_is_null[idx] = is_null;
		scratch_.scratch_const_str[idx] = is_null ? EvalStringRef{} : StoreStringBytes(ptr, len);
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
		const bool is_null = ConstantIsNull(src_slot);
		if (src_slot < kDataChunkMaxSlots)
		{
			const VecConstantSlot &sc = chunk_.constants[src_slot];
			switch (sc.kind)
			{
				case VecConstantKind::INT32:   SetInt32Constant(dst_slot, sc.i32, is_null); break;
				case VecConstantKind::INT64:   SetInt64Constant(dst_slot, sc.i64, is_null); break;
				case VecConstantKind::WIDE128: SetWide128Constant(dst_slot, sc.wide, is_null); break;
				case VecConstantKind::DOUBLE:  SetDoubleConstant(dst_slot, sc.f64, is_null); break;
				case VecConstantKind::STRING:
				{
					EvalStringRef er{};
					std::memcpy(&er, &sc.str, sizeof(er));
					const char *ptr = is_null ? "" : yaap::core::EvalStringDataPtr(er, StringArenaData());
					SetStringConstant(dst_slot, ptr, is_null ? 0 : er.len, is_null);
					break;
				}
				case VecConstantKind::NONE:
					break;
			}
			return;
		}
		const uint16_t sidx = ScratchIdx(src_slot);
		switch (scratch_.scratch_const_kind[sidx])
		{
			case ProjectionOperatorState::ScratchConstKind::INT32:
				SetInt32Constant(dst_slot, scratch_.scratch_const_i32[sidx], is_null);
				break;
			case ProjectionOperatorState::ScratchConstKind::INT64:
				SetInt64Constant(dst_slot, scratch_.scratch_const_i64[sidx], is_null);
				break;
			case ProjectionOperatorState::ScratchConstKind::WIDE128:
				SetWide128Constant(dst_slot, scratch_.scratch_const_wide[sidx], is_null);
				break;
			case ProjectionOperatorState::ScratchConstKind::DOUBLE:
				SetDoubleConstant(dst_slot, scratch_.scratch_const_f64[sidx], is_null);
				break;
			case ProjectionOperatorState::ScratchConstKind::STRING:
			{
				const EvalStringRef &er = scratch_.scratch_const_str[sidx];
				const char *ptr = is_null ? "" : yaap::core::EvalStringDataPtr(er, StringArenaData());
				SetStringConstant(dst_slot, ptr, is_null ? 0 : er.len, is_null);
				break;
			}
			case ProjectionOperatorState::ScratchConstKind::NONE:
				break;
		}
	}

	bool HasWide128(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.has_wide128(slot);
		const uint16_t idx = ScratchIdx(slot);
		if (IsConstant(slot))
			return scratch_.scratch_const_kind[idx] ==
				   ProjectionOperatorState::ScratchConstKind::WIDE128;
		return (scratch_.scratch_wide_mask & (uint64_t{1} << idx)) != 0;
	}

	void ClearWide128(uint8_t slot) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.clear_wide128(slot);
			return;
		}
		const uint16_t idx = ScratchIdx(slot);
		scratch_.scratch_wide_mask &= ~(uint64_t{1} << idx);
	}

	yaap::core::NumericWideInt *EnsureWide128Slot(uint8_t slot, uint16_t backfill_rows) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			if (IsConstant(slot))
				chunk_.clear_constant(slot);
			chunk_.clear_int64_dictionary(slot);
			return chunk_.ensure_wide128_slot(slot, backfill_rows);
		}
		const uint16_t idx = ScratchIdx(slot);
		if (IsConstant(slot))
			ClearConstant(slot);
		if (scratch_.scratch_wide[idx] == nullptr)
			scratch_.scratch_wide[idx] = AllocScratchArray<yaap::core::NumericWideInt>();
		yaap::core::NumericWideInt *wslab = scratch_.scratch_wide[idx];
		const uint64_t bit = uint64_t{1} << idx;
		if ((scratch_.scratch_wide_mask & bit) == 0)
		{
			const int64_t *src = scratch_.scratch_i64[idx];
			for (uint16_t r = 0; r < backfill_rows; ++r)
				wslab[r] = yaap::core::NumericWideInt(src != nullptr ? src[r] : 0);
			scratch_.scratch_wide_mask |= bit;
		}
		return wslab;
	}

	const yaap::core::NumericWideInt *TryWide128Slot(uint8_t slot) const noexcept override
	{
		if (slot < kDataChunkMaxSlots)
		{
			if (IsConstant(slot) || chunk_.has_int64_dictionary(slot))
				return nullptr;
			return chunk_.wide128_slot_data(slot);
		}
		const uint16_t idx = ScratchIdx(slot);
		if (IsConstant(slot) || (scratch_.scratch_wide_mask & (uint64_t{1} << idx)) == 0)
			return nullptr;
		return scratch_.scratch_wide[idx];
	}

	yaap::core::NumericWideInt GetWide128(uint8_t slot, uint16_t row) const override
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_.get_wide128(slot, row);
		const uint16_t idx = ScratchIdx(slot);
		if (IsConstant(slot))
			return scratch_.scratch_const_wide[idx];
		if ((scratch_.scratch_wide_mask & (uint64_t{1} << idx)) != 0 &&
			scratch_.scratch_wide[idx] != nullptr)
			return scratch_.scratch_wide[idx][row];
		if (scratch_.scratch_i64[idx] != nullptr)
			return yaap::core::NumericWideInt(scratch_.scratch_i64[idx][row]);
		return 0;
	}

	void SetWide128(uint8_t slot, uint16_t row, yaap::core::NumericWideInt val) override
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_.set_wide128(slot, row, val);
			return;
		}
		ClearConstant(slot);
		const uint16_t idx = ScratchIdx(slot);
		const uint64_t bit = uint64_t{1} << idx;
		if ((scratch_.scratch_wide_mask & bit) == 0 && CoreWideFitsInt64(val))
		{
			EnsureInt64Slot(slot)[row] = static_cast<int64_t>(yaap::core::WideIntLow64(val));
			return;
		}
		if (scratch_.scratch_wide[idx] == nullptr)
			scratch_.scratch_wide[idx] = AllocScratchArray<yaap::core::NumericWideInt>();
		yaap::core::NumericWideInt *wslab = scratch_.scratch_wide[idx];
		if ((scratch_.scratch_wide_mask & bit) == 0)
		{
			const uint16_t bf = std::max<uint16_t>(row, chunk_.count);
			const int64_t *src = scratch_.scratch_i64[idx];
			for (uint16_t r = 0; r < bf; ++r)
				wslab[r] = yaap::core::NumericWideInt(src != nullptr ? src[r] : 0);
			scratch_.scratch_wide_mask |= bit;
		}
		wslab[row] = val;
		EnsureInt64Slot(slot)[row] = static_cast<int64_t>(yaap::core::WideIntLow64(val));
	}

	bool HasDictionary(uint8_t slot, BatchVectorBank bank) const noexcept override
	{
		if (slot >= kDataChunkMaxSlots)
			return false;
		switch (bank)
		{
			case BatchVectorBank::INT32:  return chunk_.has_int32_dictionary(slot);
			case BatchVectorBank::INT64:  return chunk_.has_int64_dictionary(slot);
			case BatchVectorBank::DOUBLE: return chunk_.has_double_dictionary(slot);
			case BatchVectorBank::STRING: return chunk_.has_string_dictionary(slot);
		}
		return false;
	}

	uint8_t DictionarySourceSlot(uint8_t slot, BatchVectorBank bank) const noexcept override
	{
		if (slot >= kDataChunkMaxSlots)
			return slot;
		switch (bank)
		{
			case BatchVectorBank::INT32:  return chunk_.int32_dict[slot].source_slot;
			case BatchVectorBank::INT64:  return chunk_.int64_dict[slot].source_slot;
			case BatchVectorBank::DOUBLE: return chunk_.double_dict[slot].source_slot;
			case BatchVectorBank::STRING: return chunk_.string_dict[slot].source_slot;
		}
		return slot;
	}

	const uint16_t *DictionaryIndices(uint8_t slot, BatchVectorBank bank) const noexcept override
	{
		if (slot >= kDataChunkMaxSlots)
			return nullptr;
		switch (bank)
		{
			case BatchVectorBank::INT32:  return chunk_.int32_dict_indices.try_get(slot);
			case BatchVectorBank::INT64:  return chunk_.int64_dict_indices.try_get(slot);
			case BatchVectorBank::DOUBLE: return chunk_.double_dict_indices.try_get(slot);
			case BatchVectorBank::STRING: return chunk_.string_dict_indices.try_get(slot);
		}
		return nullptr;
	}

	void MaterializeDictionary(uint8_t slot, BatchVectorBank bank) override
	{
		if (slot >= kDataChunkMaxSlots || !HasDictionary(slot, bank))
			return;
		const uint16_t n = chunk_.count;
		uint8_t ntmp[DEFAULT_CHUNK_SIZE];
		switch (bank)
		{
			case BatchVectorBank::INT32:
			{
				int32_t tmp[DEFAULT_CHUNK_SIZE];
				for (uint16_t r = 0; r < n; ++r)
				{
					tmp[r] = chunk_.get_int32(slot, r);
					ntmp[r] = chunk_.is_null(slot, r) ? 1 : 0;
				}
				chunk_.clear_int32_dictionary(slot);
				std::memcpy(chunk_.int32_columns[slot], tmp, n * sizeof(int32_t));
				std::memcpy(chunk_.nulls[slot], ntmp, n);
				break;
			}
			case BatchVectorBank::INT64:
			{
				if (chunk_.has_wide128(slot))
				{
					pg_yaap::NumericWideInt wtmp[DEFAULT_CHUNK_SIZE];
					for (uint16_t r = 0; r < n; ++r)
					{
						wtmp[r] = chunk_.get_wide128(slot, r);
						ntmp[r] = chunk_.is_null(slot, r) ? 1 : 0;
					}
					chunk_.clear_int64_dictionary(slot);
					pg_yaap::NumericWideInt *slab = chunk_.ensure_wide128_slot(slot, 0);
					int64_t *idst = chunk_.int64_columns[slot];
					for (uint16_t r = 0; r < n; ++r)
					{
						slab[r] = wtmp[r];
						idst[r] = static_cast<int64_t>(pg_yaap::WideIntLow64(wtmp[r]));
					}
				}
				else
				{
					int64_t tmp[DEFAULT_CHUNK_SIZE];
					for (uint16_t r = 0; r < n; ++r)
					{
						tmp[r] = chunk_.get_int64(slot, r);
						ntmp[r] = chunk_.is_null(slot, r) ? 1 : 0;
					}
					chunk_.clear_int64_dictionary(slot);
					std::memcpy(chunk_.int64_columns[slot], tmp, n * sizeof(int64_t));
				}
				std::memcpy(chunk_.nulls[slot], ntmp, n);
				break;
			}
			case BatchVectorBank::DOUBLE:
			{
				double tmp[DEFAULT_CHUNK_SIZE];
				for (uint16_t r = 0; r < n; ++r)
				{
					tmp[r] = chunk_.get_double(slot, r);
					ntmp[r] = chunk_.is_null(slot, r) ? 1 : 0;
				}
				chunk_.clear_double_dictionary(slot);
				std::memcpy(chunk_.double_columns[slot], tmp, n * sizeof(double));
				std::memcpy(chunk_.nulls[slot], ntmp, n);
				break;
			}
			case BatchVectorBank::STRING:
			{
				VecStringRef tmp[DEFAULT_CHUNK_SIZE];
				for (uint16_t r = 0; r < n; ++r)
				{
					tmp[r] = chunk_.get_string_ref(slot, r);
					ntmp[r] = chunk_.is_null(slot, r) ? 1 : 0;
				}
				chunk_.clear_string_dictionary(slot);
				std::memcpy(chunk_.string_columns[slot], tmp, n * sizeof(VecStringRef));
				std::memcpy(chunk_.nulls[slot], ntmp, n);
				break;
			}
		}
		RecomputeAnyDictActive(chunk_);
	}

	void SetDictionary(uint8_t slot,
					   BatchVectorBank bank,
					   uint8_t source_slot,
					   const uint16_t *indices,
					   uint16_t logical_count) override
	{
		if (slot < kDataChunkMaxSlots && source_slot < kDataChunkMaxSlots)
		{
			switch (bank)
			{
				case BatchVectorBank::INT32:
					chunk_.set_int32_dictionary(slot, source_slot, indices, logical_count);
					break;
				case BatchVectorBank::INT64:
					chunk_.set_int64_dictionary(slot, source_slot, indices, logical_count);
					break;
				case BatchVectorBank::DOUBLE:
					chunk_.set_double_dictionary(slot, source_slot, indices, logical_count);
					break;
				case BatchVectorBank::STRING:
					chunk_.set_string_dictionary(slot, source_slot, indices, logical_count);
					break;
			}
			return;
		}

		/* Scatter into flat storage when either side is in worker scratch slots. */
		ClearConstant(slot);
		uint8_t *dst_nulls = EnsureNullsSlot(slot);
		const uint8_t *src_nulls = TryNullsSlot(source_slot);
		switch (bank)
		{
			case BatchVectorBank::INT32:
			{
				const int32_t *src = EnsureInt32Slot(source_slot);
				int32_t *dst = EnsureInt32Slot(slot);
				for (uint16_t r = 0; r < logical_count; ++r)
				{
					const uint16_t src_r = indices[r];
					dst_nulls[r] = src_nulls != nullptr ? src_nulls[src_r] : 0;
					if (dst_nulls[r] == 0)
						dst[r] = src[src_r];
				}
				break;
			}
			case BatchVectorBank::INT64:
			{
				const bool wide = HasWide128(source_slot);
				if (wide)
				{
					/* Allocate output wide buffer before reading source wide pointer (vector growth). */
					yaap::core::NumericWideInt *wdst = EnsureWide128Slot(slot, 0);
					int64_t *idst = EnsureInt64Slot(slot);
					const yaap::core::NumericWideInt *wsrc = TryWide128Slot(source_slot);
					if (wsrc != nullptr)
					{
						for (uint16_t r = 0; r < logical_count; ++r)
						{
							const uint16_t src_r = indices[r];
							dst_nulls[r] = src_nulls != nullptr ? src_nulls[src_r] : 0;
							if (dst_nulls[r] == 0)
							{
								const yaap::core::NumericWideInt v = wsrc[src_r];
								wdst[r] = v;
								idst[r] = static_cast<int64_t>(yaap::core::WideIntLow64(v));
							}
						}
					}
					else
					{
						for (uint16_t r = 0; r < logical_count; ++r)
						{
							const uint16_t src_r = indices[r];
							dst_nulls[r] = src_nulls != nullptr ? src_nulls[src_r] : 0;
							if (dst_nulls[r] == 0)
							{
								const yaap::core::NumericWideInt v = GetWide128(source_slot, src_r);
								wdst[r] = v;
								idst[r] = static_cast<int64_t>(yaap::core::WideIntLow64(v));
							}
						}
					}
				}
				else
				{
					const int64_t *src = EnsureInt64Slot(source_slot);
					int64_t *dst = EnsureInt64Slot(slot);
					for (uint16_t r = 0; r < logical_count; ++r)
					{
						const uint16_t src_r = indices[r];
						dst_nulls[r] = src_nulls != nullptr ? src_nulls[src_r] : 0;
						if (dst_nulls[r] == 0)
							dst[r] = src[src_r];
					}
				}
				break;
			}
			case BatchVectorBank::DOUBLE:
			{
				const double *src = EnsureDoubleSlot(source_slot);
				double *dst = EnsureDoubleSlot(slot);
				for (uint16_t r = 0; r < logical_count; ++r)
				{
					const uint16_t src_r = indices[r];
					dst_nulls[r] = src_nulls != nullptr ? src_nulls[src_r] : 0;
					if (dst_nulls[r] == 0)
						dst[r] = src[src_r];
				}
				break;
			}
			case BatchVectorBank::STRING:
			{
				const EvalStringRef *src = EnsureStringSlot(source_slot);
				EvalStringRef *dst = EnsureStringSlot(slot);
				for (uint16_t r = 0; r < logical_count; ++r)
				{
					const uint16_t src_r = indices[r];
					dst_nulls[r] = src_nulls != nullptr ? src_nulls[src_r] : 0;
					if (dst_nulls[r] == 0)
						dst[r] = src[src_r];
				}
				break;
			}
		}
	}

private:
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
