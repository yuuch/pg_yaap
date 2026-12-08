#pragma once

#include "../../core/vector/data_chunk.hpp"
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
using ::yaap::core::kVecStringInlineOffset;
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

extern "C" {
#include "utils/memutils.h"
}

inline const ::yaap::core::ChunkAllocatorOps &
PgChunkAllocatorOps() noexcept
{
	static const ::yaap::core::ChunkAllocatorOps kOps{
		[]() noexcept -> void * { return CurrentMemoryContext; },
		[](void *ctx, size_t bytes, size_t alignment, bool zero) -> void * {
			MemoryContext mcxt = (ctx != nullptr)
				? static_cast<MemoryContext>(ctx)
				: CurrentMemoryContext;
			int flags = zero ? MCXT_ALLOC_ZERO : 0;
			if (bytes > MaxAllocSize)
				flags |= MCXT_ALLOC_HUGE;
			return MemoryContextAllocAligned(mcxt, bytes, alignment, flags);
		},
		[](void *, void *ptr) noexcept {
			if (ptr != nullptr)
				pfree(ptr);
		},
	};
	return kOps;
}

namespace detail {

using ::yaap::core::bitmask_util::PackNonZeroBytes64;
using ::yaap::core::bitmask_util::SwarPackNonZeroBytes8;
using ::yaap::core::bitmask_util::UnpackMask8ToBytes;

struct PgChunkAllocatorRegistrar {
	PgChunkAllocatorRegistrar() noexcept
	{
		::yaap::core::SetDefaultChunkAllocatorOps(&PgChunkAllocatorOps());
	}
};

inline const PgChunkAllocatorRegistrar kPgChunkAllocatorRegistrar{};

} // namespace detail

using ::yaap::core::ColumnVectorView;
using ::yaap::core::SelectionVector;
using ::yaap::core::VecConstantSlot;
using ::yaap::core::VecDictionaryDesc;
using ::yaap::core::VecEncodingKind;
using ::yaap::core::VecStringRef;
using ::yaap::core::VecStringRefDataPtr;
using ::yaap::core::VecStringRefIsInline;

using PgByteArena = ::yaap::core::ChunkByteArena;

template <uint16_t Capacity = DEFAULT_CHUNK_SIZE>
using ValidityMask = ::yaap::core::ValidityMask<Capacity>;

template <typename T, uint16_t Capacity = DEFAULT_CHUNK_SIZE>
using DataChunkColumnBank = ::yaap::core::DataChunkColumnBank<T, Capacity>;

} // namespace pg_yaap

/* Keep PG deform types/declarations visible to scan & JIT headers via vector/data_chunk.hpp. */
#include "vector/data_chunk_deform.hpp"
