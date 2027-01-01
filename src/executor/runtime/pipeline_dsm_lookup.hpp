#pragma once

/*
 * runtime/pipeline_dsm_lookup.hpp
 *
 * Process-local id -> object resolver. TaskDescriptor carries u32 ids
 * (event_id, pipeline_id) instead of non-portable C++ pointers; each process
 * resolves ids into local objects via this map in its per-query memory context.
 * Non-owning: stored T* are owned by MetaPipelineBundle / TaskScheduler.
 */

#include <cstdint>
#include <unordered_map>

#include "common/memory.hpp"
#include "common/yaap_atomics.hpp"

namespace pg_yaap {
namespace pipeline {

template <typename T>
class PipelineDsmLookup
{
public:
	using Map = std::unordered_map<
		uint32_t,
		T *,
		std::hash<uint32_t>,
		std::equal_to<uint32_t>,
		PgMemoryContextAllocator<std::pair<const uint32_t, T *>>>;

	explicit PipelineDsmLookup(YaapMemoryContext mcxt)
	    : map_(0,
	           std::hash<uint32_t>(),
	           std::equal_to<uint32_t>(),
	           PgMemoryContextAllocator<std::pair<const uint32_t, T *>>(mcxt))
	{
	}

	/* Register id -> obj. Caller MUST guarantee id is unique within this
	 * lookup; duplicate ids are a scheduler bug. */
	void
	Register(uint32_t id, T *obj)
	{
		YAAP_ASSERT(obj != nullptr);
		YAAP_ASSERT(map_.find(id) == map_.end());
		map_.emplace(id, obj);
	}

	/* Returns nullptr when id is unknown (worker received a descriptor
	 * before its local reconstruction caught up — caller decides retry vs
	 * abort). */
	T *
	Resolve(uint32_t id) const
	{
		auto it = map_.find(id);
		return it == map_.end() ? nullptr : it->second;
	}

	size_t Size() const { return map_.size(); }

private:
	Map map_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
