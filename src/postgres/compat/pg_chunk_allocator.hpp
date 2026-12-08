#pragma once

#include "core/vector/data_chunk.hpp"

extern "C" {
#include "utils/memutils.h"
}

namespace yaap::postgres {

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

inline void
RegisterPgChunkAllocator() noexcept
{
	::yaap::core::SetDefaultChunkAllocatorOps(&PgChunkAllocatorOps());
}

}  // namespace yaap::postgres
