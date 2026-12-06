#pragma once

#include "adapter/postgres/types/pg_edge_codec.hpp"
#include "functions/aggregate_function.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "common/pipeline_types.hpp"
#include "vector/data_chunk.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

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
			return static_cast<int64_t>(chunk.get_uint8(static_cast<uint8_t>(slot), row_idx));
		case yaap::core::PhysicalType::INT16:
			return static_cast<int64_t>(chunk.get_int16(static_cast<uint8_t>(slot), row_idx));
		case yaap::core::PhysicalType::INT32:
			return static_cast<int64_t>(chunk.get_int32(static_cast<uint8_t>(slot), row_idx));
		case yaap::core::PhysicalType::UINT32:
			return static_cast<int64_t>(chunk.get_uint32(static_cast<uint8_t>(slot), row_idx));
		case yaap::core::PhysicalType::INT64:
		default:
			return chunk.get_int64(static_cast<uint8_t>(slot), row_idx);
	}
}

inline bool
IsUninitializedStringAgg(const VecStringRef &ref)
{
	return ref.len == 0 && ref.offset == kTdcMinMaxStringEmptyOffset;
}

inline const yaap::core::AggregateFunction *
ResolveGenericCallbackAggOrError(const TdcAggregateDesc &agg)
{
	const auto *fn = yaap::core::AggregateRegistry::Instance().ResolveByHash(agg.agg_hash);
	if (unlikely(fn == nullptr || !fn->is_generic_callback ||
				 fn->init_state == nullptr || fn->update == nullptr ||
				 fn->combine == nullptr || fn->finalize == nullptr))
		elog(ERROR, "pg_yaap: missing generic aggregate callback for hash %llu",
			 static_cast<unsigned long long>(agg.agg_hash));
	return fn;
}

inline void
UpdateGenericCallbackFromChunkSlot(const yaap::core::AggregateFunction *fn,
                                   uint8_t *state,
                                   const PipelineChunk &chunk,
                                   uint16_t col_idx,
                                   uint16_t row_idx,
                                   yaap::core::PhysicalType phys)
{
	Assert(col_idx < kDataChunkMaxSlots);
	if (chunk.is_null(col_idx, row_idx))
	{
		fn->update(state, nullptr, true);
		return;
	}
	switch (yaap::core::CanonicalBankType(phys))
	{
		case yaap::core::PhysicalType::INT8:
		{
			const uint8_t v = chunk.get_uint8(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::INT16:
		{
			const int16_t v = chunk.get_int16(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::INT32:
		{
			const int32_t v = chunk.get_int32(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::UINT32:
		{
			const uint32_t v = chunk.get_uint32(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::INT64:
		{
			const int64_t v = chunk.get_int64(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::INT128:
		{
			const NumericWideInt v = chunk.get_int128(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::FLOAT32:
		{
			const float v = chunk.get_float32(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::FLOAT64:
		{
			const double v = chunk.get_double(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		default:
			elog(ERROR, "pg_yaap: unsupported generic aggregate input bank %u",
				 static_cast<unsigned>(phys));
	}
}


}  /* namespace tuple_ops_detail */
}  /* namespace pipeline */
}  /* namespace pg_yaap */
