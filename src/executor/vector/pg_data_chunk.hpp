#pragma once

#include "core/vector/data_chunk.hpp"
#include "postgres/compat/pg_chunk_allocator.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "common/memory.hpp"
#include "common/pipeline_types.hpp"
#include "expression/expr_executor.hpp"

#include <cstddef>
#include <cstdint>

namespace pg_yaap
{

using ::yaap::core::DEFAULT_CHUNK_SIZE;
static constexpr int DEFAULT_NUMERIC_SCALE = ::yaap::core::kDefaultNumericScale;
using ::yaap::core::kDataChunkInlineSlots;
using ::yaap::core::kDataChunkMaxSlots;
using ::yaap::core::kMaxDataChunkStringBytes;
using ::yaap::core::kVectorSimdAlignment;

using ::yaap::core::CountDecimalDigitsInt64;
using ::yaap::core::MakeWideIntBits;
using ::yaap::core::NumericWideInt;
using ::yaap::core::VecNumericWidth;
using ::yaap::core::WideIntFitsInt64;
using ::yaap::core::WideIntFromInt64;
using ::yaap::core::WideIntHigh64;
using ::yaap::core::WideIntLow64;
using ::yaap::core::WideIntMul;
using ::yaap::core::WidthForNumericPrecision;

using ::yaap::postgres::PgChunkAllocatorOps;
using ::yaap::postgres::RegisterPgChunkAllocator;

namespace detail {

using ::yaap::core::bitmask_util::PackNonZeroBytes64;
using ::yaap::core::bitmask_util::SwarPackNonZeroBytes8;
using ::yaap::core::bitmask_util::UnpackMask8ToBytes;

} // namespace detail

using ::yaap::core::BufferPtr;
using ::yaap::core::ColumnVector;
using ::yaap::core::ColumnVectorView;
using ::yaap::core::IsUninitializedTdcStringAgg;
using ::yaap::core::SelectionVector;
using ::yaap::core::StringBufferList;
using ::yaap::core::TdcStringRef;
using ::yaap::core::TdcStringRefDataPtr;
using ::yaap::core::TdcStringRefHeapBytes;
using ::yaap::core::TdcStringRefIsInline;
using ::yaap::core::UnifiedVectorView;
using ::yaap::core::VecConstantSlot;
using ::yaap::core::VecEncodingKind;
using ::yaap::core::VecStringRef;
using ::yaap::core::VecStringRefDataPtr;
using ::yaap::core::VecStringRefIsInline;
using ::yaap::core::VectorBufferPool;
using ::yaap::core::VectorBufferPoolPtr;
using ::yaap::core::YaapStringView;

using PgByteArena = ::yaap::core::ChunkByteArena;

template <uint16_t Capacity = DEFAULT_CHUNK_SIZE>
using ValidityMask = ::yaap::core::ValidityMask<Capacity>;

} // namespace pg_yaap

/* Keep PG deform types/declarations visible to scan & JIT headers via vector/pg_data_chunk.hpp. */
#include "vector/data_chunk_deform.hpp"
