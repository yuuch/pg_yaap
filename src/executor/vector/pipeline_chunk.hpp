#pragma once

/*
 * executor/vector/pipeline_chunk.hpp
 *
 * Host-codec-free DataChunk, ValidityMask, and vector view aliases for
 * executor kernels (row_store, runtime, non-scan operators, compiler).
 * Intentionally excludes pg_edge_codec.hpp and data_chunk_deform.hpp so
 * downstream modules never inherit PostgreSQL tuple-deform or lsyscache headers.
 */

#include "core/vector/data_chunk.hpp"
#include "common/memory.hpp"
#include "common/pipeline_types.hpp"
#include "expression/expr_executor.hpp"
#include "postgres/compat/pg_chunk_allocator.hpp"

#include <cstddef>
#include <cstdint>

namespace pg_yaap
{

using ::yaap::core::DEFAULT_CHUNK_SIZE;
static constexpr int DEFAULT_NUMERIC_SCALE = ::yaap::core::kDefaultNumericScale;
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

template <uint16_t Capacity = PIPELINE_DEFAULT_CHUNK_SIZE>
inline std::unique_ptr<DataChunk<Capacity>>
MakePgDataChunk(MemoryContext mcxt)
{
	Assert(mcxt != nullptr || CurrentMemoryContext == nullptr);
	MemoryContext target = (mcxt != nullptr) ? mcxt : CurrentMemoryContext;
	const auto *ops = &::yaap::postgres::PgChunkAllocatorOps();
	return std::unique_ptr<DataChunk<Capacity>>(new (ops, target) DataChunk<Capacity>(ops, target));
}

template <uint16_t Capacity = PIPELINE_DEFAULT_CHUNK_SIZE>
inline std::unique_ptr<DataChunk<Capacity>>
MakePgDataChunkWithPool(MemoryContext mcxt, VectorBufferPool *pool)
{
	Assert(mcxt != nullptr || CurrentMemoryContext == nullptr);
	MemoryContext target = (mcxt != nullptr) ? mcxt : CurrentMemoryContext;
	const auto *ops = &::yaap::postgres::PgChunkAllocatorOps();
	return std::unique_ptr<DataChunk<Capacity>>(new (ops, target) DataChunk<Capacity>(pool));
}

} // namespace pg_yaap
