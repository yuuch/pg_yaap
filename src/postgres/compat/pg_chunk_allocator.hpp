#pragma once

#include "core/vector/data_chunk.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/compat/pg_yaap_postgres.h"

#include <new>

extern "C" {
#include "utils/memutils.h"
}

namespace yaap::postgres {

inline const ::yaap::core::ChunkAllocatorOps &
PgChunkAllocatorOps() noexcept
{
	static const ::yaap::core::ChunkAllocatorOps kOps{
		[]() noexcept -> void * {
			Assert(!InTransientScratchContext());
			return CurrentMemoryContext;
		},
		[](void *ctx, size_t bytes, size_t alignment, bool zero) -> void * {
			MemoryContext mcxt = (ctx != nullptr)
				? static_cast<MemoryContext>(ctx)
				: CurrentMemoryContext;
			int flags = MCXT_ALLOC_NO_OOM | (zero ? MCXT_ALLOC_ZERO : 0);
			if (bytes > MaxAllocSize)
				flags |= MCXT_ALLOC_HUGE;
			void *ptr = pg_yaap_compat_alloc_aligned(mcxt, bytes, alignment, flags);
			if (ptr == nullptr)
				throw std::bad_alloc();
			return ptr;
		},
		[](void *, void *ptr) noexcept {
			pg_yaap_compat_free_aligned(ptr);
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
