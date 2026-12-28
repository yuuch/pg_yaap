#pragma once

#include <cstdint>
#include <memory>

#include "vector/pipeline_chunk.hpp"
#include "common/pipeline_types.hpp"
#include "postgres/compat/pg_chunk_allocator.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap {
namespace pipeline {

struct ChunkLease
{
	DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE> *chunk = nullptr;
	uint32_t slot = UINT32_MAX;
	uint32_t generation = 0;

	bool IsValid() const { return chunk != nullptr && slot != UINT32_MAX; }
};

/*
 * Worker-local chunk & slab pool for DataChunk 2.0.
 *
 * Captures the worker's execution MemoryContext at construction time inside
 * `pool_` so every VectorBufferPool slab allocated during pipeline execution
 * lives in the worker's long-lived context rather than transient per-batch
 * child contexts. `Release()` invokes `reset_pool_lease()` so active columns
 * recycle their slabs in O(1) and clear `columns_` (zero zombie-slot overhead
 * across narrower downstream pipelines).
 */
class LocalChunkPool
{
public:
	explicit LocalChunkPool(MemoryContext mcxt)
		: mcxt_(mcxt != nullptr ? mcxt : CurrentMemoryContext),
		  pool_(::yaap::core::VectorBufferPoolPtr::Create(
		      ::yaap::core::ChunkMemoryResource::FromOps(&::yaap::postgres::PgChunkAllocatorOps(), mcxt_))),
		  chunks_(PgMemoryContextAllocator<std::unique_ptr<DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>>>(mcxt_)),
		  generations_(PgMemoryContextAllocator<uint32_t>(mcxt_)),
		  free_slots_(PgMemoryContextAllocator<uint32_t>(mcxt_)),
		  leased_(PgMemoryContextAllocator<uint8_t>(mcxt_))
	{
	}

	::yaap::core::VectorBufferPool *BufferPool() noexcept
	{
		if (!pool_)
			pool_ = ::yaap::core::VectorBufferPoolPtr::Create(
			    ::yaap::core::ChunkMemoryResource::FromOps(&::yaap::postgres::PgChunkAllocatorOps(), mcxt_));
		return pool_.get();
	}

	ChunkLease Acquire()
	{
		uint32_t slot;
		if (free_slots_.empty())
		{
			slot = static_cast<uint32_t>(chunks_.size());
			chunks_.push_back(MakePgDataChunkWithPool<PIPELINE_DEFAULT_CHUNK_SIZE>(mcxt_, BufferPool()));
			generations_.push_back(1);
			leased_.push_back(0);
		}
		else
		{
			slot = free_slots_.back();
			free_slots_.pop_back();
		}
		Assert(slot < chunks_.size());
		Assert(leased_[slot] == 0);
		leased_[slot] = 1;
		return ChunkLease{chunks_[slot].get(), slot, generations_[slot]};
	}

	void Release(ChunkLease *lease)
	{
		if (lease == nullptr || !lease->IsValid())
			return;
		if (lease->slot >= chunks_.size() || leased_[lease->slot] == 0 ||
			generations_[lease->slot] != lease->generation ||
			chunks_[lease->slot].get() != lease->chunk)
			YAAP_ERROR("pg_yaap: invalid local chunk lease");
		chunks_[lease->slot]->reset_pool_lease();
		leased_[lease->slot] = 0;
		++generations_[lease->slot];
		if (generations_[lease->slot] == 0)
			generations_[lease->slot] = 1;
		free_slots_.push_back(lease->slot);
		*lease = ChunkLease{};
	}

	void TrimStringArenas(size_t /*target_bytes*/ = 0)
	{
		for (size_t i = 0; i < chunks_.size(); ++i)
		{
			if (leased_[i] == 0)
				chunks_[i]->trim_excess_buffers();
		}
		if (pool_)
			pool_->TrimFreeLists();
	}

	uint32_t Size() const { return static_cast<uint32_t>(chunks_.size()); }
	uint32_t LeasedCount() const
	{
		return static_cast<uint32_t>(chunks_.size() - free_slots_.size());
	}

private:
	MemoryContext mcxt_;
	::yaap::core::VectorBufferPoolPtr pool_;
	PgVector<std::unique_ptr<DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>>> chunks_;
	PgVector<uint32_t> generations_;
	PgVector<uint32_t> free_slots_;
	PgVector<uint8_t> leased_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
