#pragma once

#include "common/exec_host_ops.hpp"
#include "functions/aggregate_function.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "common/pipeline_types.hpp"
#include "vector/pipeline_chunk.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap {
namespace pipeline {
namespace tuple_ops_detail {

inline constexpr int64_t kAvgNumericScaleFactor = 1000000000000LL;

inline int64_t
ReadInt64At(const uint8_t *row_ptr, uint16_t offset)
{
	int64_t value;
	std::memcpy(&value, row_ptr + offset, sizeof(value));
	return value;
}


inline NumericWideInt
ReadWide128At(const uint8_t *row_ptr, uint16_t offset)
{
	NumericWideInt value;
	std::memcpy(&value, row_ptr + offset, sizeof(value));
	return value;
}

/* One input for the count word of a SUM / AVG state: a finite one is counted,
 * a special one only sets its flag. */

inline int64_t
ReadChunkSignedInt64(const PipelineChunk &chunk,
                     uint16_t slot,
                     uint16_t row_idx,
                     yaap::core::PhysicalType phys) noexcept
{
	switch (yaap::core::CanonicalBankType(phys))
	{
		case yaap::core::PhysicalType::INT8:
			return static_cast<int64_t>(chunk.get_uint8(slot, row_idx));
		case yaap::core::PhysicalType::INT16:
			return static_cast<int64_t>(chunk.get_int16(slot, row_idx));
		case yaap::core::PhysicalType::INT32:
			return static_cast<int64_t>(chunk.get_int32(slot, row_idx));
		case yaap::core::PhysicalType::UINT32:
			return static_cast<int64_t>(chunk.get_uint32(slot, row_idx));
		case yaap::core::PhysicalType::INT64:
		default:
			return chunk.get_int64(slot, row_idx);
	}
}

inline bool
IsUninitializedStringAgg(const TdcStringRef &ref) noexcept
{
	return IsUninitializedTdcStringAgg(ref);
}

inline const yaap::core::AggregateFunction *
ResolveGenericCallbackAggOrError(const TdcAggregateDesc &agg)
{
	const auto *fn = yaap::core::AggregateRegistry::Instance().ResolveByHash(agg.agg_hash);
	const bool has_update = (fn != nullptr) &&
		((fn->num_args == 2) ? (fn->update2 != nullptr) : (fn->update != nullptr));
	if (unlikely(fn == nullptr || !fn->is_generic_callback ||
				 fn->init_state == nullptr || !has_update ||
				 fn->combine == nullptr || fn->finalize == nullptr))
		YAAP_ERROR("pg_yaap: missing generic aggregate callback for hash %llu",
			 static_cast<unsigned long long>(agg.agg_hash));
	return fn;
}

inline bool
ReadGenericCallbackSlotBytes(const PipelineChunk &chunk,
                             uint16_t col_idx,
                             uint16_t row_idx,
                             yaap::core::PhysicalType phys,
                             uint8_t out_buf[16])
{
	Assert(col_idx < kDataChunkMaxSlots);
	if (chunk.is_null(col_idx, row_idx))
		return true;
	switch (yaap::core::CanonicalBankType(phys))
	{
		case yaap::core::PhysicalType::INT8:
		{
			const uint8_t v = chunk.get_uint8(col_idx, row_idx);
			std::memcpy(out_buf, &v, sizeof(v));
			return false;
		}
		case yaap::core::PhysicalType::INT16:
		{
			const int16_t v = chunk.get_int16(col_idx, row_idx);
			std::memcpy(out_buf, &v, sizeof(v));
			return false;
		}
		case yaap::core::PhysicalType::INT32:
		{
			const int32_t v = chunk.get_int32(col_idx, row_idx);
			std::memcpy(out_buf, &v, sizeof(v));
			return false;
		}
		case yaap::core::PhysicalType::UINT32:
		{
			const uint32_t v = chunk.get_uint32(col_idx, row_idx);
			std::memcpy(out_buf, &v, sizeof(v));
			return false;
		}
		case yaap::core::PhysicalType::INT64:
		{
			const int64_t v = chunk.get_int64(col_idx, row_idx);
			std::memcpy(out_buf, &v, sizeof(v));
			return false;
		}
		case yaap::core::PhysicalType::INT128:
		{
			const NumericWideInt v = chunk.get_int128(col_idx, row_idx);
			std::memcpy(out_buf, &v, sizeof(v));
			return false;
		}
		case yaap::core::PhysicalType::FLOAT32:
		{
			const float v = chunk.get_float32(col_idx, row_idx);
			std::memcpy(out_buf, &v, sizeof(v));
			return false;
		}
		case yaap::core::PhysicalType::FLOAT64:
		{
			const double v = chunk.get_double(col_idx, row_idx);
			std::memcpy(out_buf, &v, sizeof(v));
			return false;
		}
		default:
			YAAP_ERROR("pg_yaap: unsupported generic aggregate input bank %u",
				 static_cast<unsigned>(phys));
	}
	return true;
}

inline void
CheckGenericCallbackAggOverflow(const yaap::core::AggregateFunction *fn,
                                const uint8_t *state)
{
	if (unlikely(fn->has_overflow != nullptr && fn->has_overflow(state)))
		YAAP_ERROR_CODE(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: overflow");
}

inline void
UpdateGenericCallbackFromChunkSlot(const yaap::core::AggregateFunction *fn,
                                   uint8_t *state,
                                   const PipelineChunk &chunk,
                                   uint16_t col_idx,
                                   uint16_t row_idx,
                                   yaap::core::PhysicalType phys)
{
	alignas(16) uint8_t buf[16]{};
	const bool is_null = ReadGenericCallbackSlotBytes(chunk, col_idx, row_idx, phys, buf);
	fn->update(state, is_null ? nullptr : buf, is_null);
	CheckGenericCallbackAggOverflow(fn, state);
}


}  /* namespace tuple_ops_detail */
}  /* namespace pipeline */
}  /* namespace pg_yaap */
