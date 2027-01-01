/*
 * buffer_manager/yaap_segment_lifecycle.cpp
 *
 * Operator-agnostic physical segment pin, reload, eviction, spill-chain, and
 * retire-chain coordination built on YaapSharedSegmentArena.
 */

#include "buffer_manager/yaap_segment_lifecycle.hpp"

#include "common/exec_error.hpp"

#include <cstdio>

namespace pg_yaap {
namespace buffer {

void
YaapSegmentSealPublishIfWritable(YaapSharedSegmentDesc *segment)
{
	if (segment == nullptr)
		return;
	uint32_t st = YaapAtomicRead(&segment->state);
	if (st == static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL))
	{
		if (YaapAtomicCompareExchange(
				&segment->state, &st,
				static_cast<uint32_t>(YaapSharedSegmentState::SEALED_LOCAL)))
			st = static_cast<uint32_t>(YaapSharedSegmentState::SEALED_LOCAL);
	}
	if (st == static_cast<uint32_t>(YaapSharedSegmentState::SEALED_LOCAL))
	{
		YaapAtomicCompareExchange(
			&segment->state, &st,
			static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED));
	}
}

uint64_t
YaapSegmentEvictFromArenas(YaapShmemArea *dsa,
                           YaapBufferSharedState *buffer_state,
                           YaapShmemPtr large_arena_dp,
                           YaapShmemPtr std_arena_dp,
                           YaapSpillFileSet *spill_fileset,
                           YaapMemoryContext mcxt,
                           uint64_t bytes_needed,
                           const YaapSegmentHandle &exclude,
                           uint64_t owner_tag)
{
	if (dsa == nullptr || buffer_state == nullptr || spill_fileset == nullptr || bytes_needed == 0)
		return 0;

	uint64_t freed = 0;
	if (ShmemPtrIsValid(large_arena_dp))
	{
		freed += YaapSharedSegmentArenaEvictPublished(
			dsa, buffer_state, large_arena_dp, spill_fileset, mcxt,
			bytes_needed, exclude, owner_tag);
		if (freed >= bytes_needed)
			return freed;
	}
	if (ShmemPtrIsValid(std_arena_dp))
	{
		freed += YaapSharedSegmentArenaEvictPublished(
			dsa, buffer_state, std_arena_dp, spill_fileset, mcxt,
			bytes_needed - freed, exclude, owner_tag);
	}
	return freed;
}

bool
YaapSegmentSpillSingleIfPublished(YaapShmemArea *dsa,
                                  YaapBufferSharedState *buffer_state,
                                  YaapShmemPtr arena_dp,
                                  YaapSharedSegmentDesc *segment,
                                  YaapSpillFileSet *spill_fileset,
                                  YaapMemoryContext mcxt,
                                  const char *file_prefix_tag,
                                  YaapSpillStore *shared_spill)
{
	if (dsa == nullptr || buffer_state == nullptr || segment == nullptr ||
	    !ShmemPtrIsValid(arena_dp))
		return false;
	if (YaapAtomicRead(&segment->state) !=
	    static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED))
		return false;

	(void) file_prefix_tag;
	YaapSpillStore fallback_spill(mcxt);
	YaapSpillStore *spill_ptr = nullptr;
	if (segment->spill_extent.file_name[0] == '\0')
	{
		if (shared_spill != nullptr)
		{
			spill_ptr = shared_spill;
		}
		else
		{
			if (spill_fileset == nullptr)
				return false;
			fallback_spill.AttachSharedFileSet(spill_fileset);
			spill_ptr = &fallback_spill;
		}
	}
	const YaapSegmentHandle handle{
		segment->arena_id, segment->segment_id, segment->generation};
	YaapSpillExtent extent{};
	return YaapSharedSegmentSpill(
		dsa, buffer_state, handle, arena_dp, spill_ptr, &extent);
}

uint32_t
YaapSegmentSpillPublishedChain(YaapShmemArea *dsa,
                               YaapBufferSharedState *buffer_state,
                               YaapShmemPtr arena_dp,
                               YaapShmemPtr first_desc_dp,
                               YaapSpillFileSet *spill_fileset,
                               YaapMemoryContext mcxt,
                               const char *file_prefix_tag,
                               bool force,
                               bool stop_when_under_soft_limit,
                               YaapSpillStore *shared_spill)
{
	if (dsa == nullptr || buffer_state == nullptr ||
	    !ShmemPtrIsValid(arena_dp) || !ShmemPtrIsValid(first_desc_dp))
		return 0;
	if (!force && !YaapBufferOverSoftLimit(buffer_state))
		return 0;

	YaapSpillStore chain_spill(mcxt);
	YaapSpillStore *spill_ptr = shared_spill;
	if (spill_ptr == nullptr && spill_fileset != nullptr)
	{
		chain_spill.AttachSharedFileSet(spill_fileset);
		spill_ptr = &chain_spill;
	}

	uint32_t spilled_count = 0;
	for (YaapShmemPtr dp = first_desc_dp; ShmemPtrIsValid(dp);)
	{
		auto *segment = static_cast<YaapSharedSegmentDesc *>(YaapShmemGetAddress(dsa, dp));
		if (segment == nullptr)
			break;
		const YaapShmemPtr next_dp = segment->chain_next_dp;
		if (YaapAtomicRead(&segment->state) ==
		    static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED))
		{
			if (!YaapSegmentSpillSingleIfPublished(
					dsa, buffer_state, arena_dp, segment, spill_fileset, mcxt,
					file_prefix_tag, spill_ptr))
				break;
			++spilled_count;
			if (!force && stop_when_under_soft_limit && !YaapBufferOverSoftLimit(buffer_state))
				break;
		}
		dp = next_dp;
	}
	return spilled_count;
}

void
YaapSegmentAcquireReadOrReload(YaapShmemArea *dsa,
                               YaapBufferSharedState *buffer_state,
                               YaapShmemPtr arena_dp,
                               YaapShmemPtr large_arena_dp,
                               YaapShmemPtr std_arena_dp,
                               YaapSpillFileSet *spill_fileset,
                               YaapMemoryContext mcxt,
                               YaapSharedSegmentDesc *segment,
                               const YaapSegmentHandle &handle,
                               YaapSharedSegmentReadLease *lease,
                               const std::function<void()> &on_wait_poll,
                               const char *err_ctx,
                               uint32_t max_attempts,
                               const std::function<bool()> &on_try_evict,
                               YaapSpillStore *shared_spill)
{
	const char *ctx_label = (err_ctx != nullptr) ? err_ctx : "segment";
	if (dsa == nullptr || segment == nullptr || !ShmemPtrIsValid(arena_dp) ||
	    !handle.IsValid() || lease == nullptr)
		YaapThrowInternalError("pg_yaap: %s descriptor missing", ctx_label);

	for (uint32_t attempt = 0; attempt < max_attempts; ++attempt)
	{
		if (YaapSharedSegmentAcquireRead(dsa, arena_dp, handle, lease))
			return;
		if (segment->generation != handle.generation)
			YaapThrowInternalError("pg_yaap: %s generation mismatch (stale segment handle)", ctx_label);

		const uint32_t st = YaapAtomicReadMembarrier(&segment->state);
		if (st == static_cast<uint32_t>(YaapSharedSegmentState::SPILLED))
		{
			if (spill_fileset == nullptr && shared_spill == nullptr)
				YaapThrowInternalError("pg_yaap: %s spill fileset missing", ctx_label);
			YaapSpillExtent spill_extent{};
			if (!YaapSharedSegmentGetSpillExtent(dsa, handle, arena_dp, &spill_extent))
				continue;
			YaapSpillStore fallback_spill(mcxt);
			YaapSpillStore *spill_ptr = shared_spill;
			if (spill_ptr == nullptr)
			{
				fallback_spill.AttachSharedFileSet(spill_fileset);
				spill_ptr = &fallback_spill;
			}
			if (YaapSharedSegmentReload(
					dsa, buffer_state, handle, arena_dp,
					spill_ptr, spill_extent, lease))
				return;
			if (buffer_state != nullptr)
			{
				uint64_t released_free = 0;
				if (ShmemPtrIsValid(std_arena_dp))
				{
					released_free += YaapSharedSegmentArenaReleaseFreePayloads(
						dsa, buffer_state, std_arena_dp);
				}
				if (ShmemPtrIsValid(large_arena_dp))
				{
					released_free += YaapSharedSegmentArenaReleaseFreePayloads(
						dsa, buffer_state, large_arena_dp);
				}
				if (released_free > 0)
					continue;
				if (on_try_evict && on_try_evict())
					continue;
			}
			if (YaapSegmentEvictFromArenas(dsa, buffer_state, large_arena_dp, std_arena_dp,
			                               spill_fileset, mcxt, segment->capacity, handle) > 0)
				continue;
		}
		else if (st == static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL) ||
		         st == static_cast<uint32_t>(YaapSharedSegmentState::SEALED_LOCAL))
		{
			YaapSegmentSealPublishIfWritable(segment);
			continue;
		}
		else if (st == static_cast<uint32_t>(YaapSharedSegmentState::FREE) ||
		         st == static_cast<uint32_t>(YaapSharedSegmentState::RETIRED))
		{
			YaapThrowInternalError("pg_yaap: %s in unexpected retired/free state %u", ctx_label, st);
		}

		if (on_wait_poll)
			on_wait_poll();
	}
	YaapThrowInternalError("pg_yaap: %s reload timed out", ctx_label);
}

uint32_t
YaapSegmentRetireChain(YaapShmemArea *dsa,
                       YaapBufferSharedState *buffer_state,
                       YaapShmemPtr arena_dp,
                       YaapShmemPtr first_desc_dp,
                       bool discard_payload,
                       const std::function<void()> &on_retry_poll,
                       uint32_t max_attempts_per_segment,
                       const char *err_ctx)
{
	if (dsa == nullptr || buffer_state == nullptr ||
	    !ShmemPtrIsValid(arena_dp) || !ShmemPtrIsValid(first_desc_dp))
		return 0;

	const char *ctx_label = (err_ctx != nullptr) ? err_ctx : "segment chain";
	uint32_t unretired_count = 0;
	for (YaapShmemPtr dp = first_desc_dp; ShmemPtrIsValid(dp);)
	{
		auto *segment = static_cast<YaapSharedSegmentDesc *>(YaapShmemGetAddress(dsa, dp));
		if (segment == nullptr)
			break;
		const YaapShmemPtr next_dp = segment->chain_next_dp;
		const YaapSegmentHandle handle{
			segment->arena_id, segment->segment_id, segment->generation};
		YaapSegmentSealPublishIfWritable(segment);

		bool retired = false;
		for (uint32_t attempt = 0; attempt < max_attempts_per_segment; ++attempt)
		{
			const uint32_t st = YaapAtomicRead(&segment->state);
			if (st == static_cast<uint32_t>(YaapSharedSegmentState::FREE) ||
			    st == static_cast<uint32_t>(YaapSharedSegmentState::RETIRED) ||
			    segment->generation != handle.generation)
			{
				retired = true;
				break;
			}
			if (YaapSharedSegmentRetire(dsa, buffer_state, arena_dp, handle, discard_payload))
			{
				retired = true;
				break;
			}
			if (!on_retry_poll)
				break;
			on_retry_poll();
		}
		if (!retired)
		{
			if (on_retry_poll)
				YaapThrowInternalError("pg_yaap: %s retire timed out for segment %u",
				                       ctx_label, segment->segment_id);
			++unretired_count;
			const uint32_t st = YaapAtomicRead(&segment->state);
			char warn_buf[256];
			std::snprintf(warn_buf, sizeof(warn_buf),
			              "pg_yaap: %s skipped retiring pinned segment %u (state=%u)",
			              ctx_label, segment->segment_id, st);
			GetExecHostRuntimeOps().log_warning(warn_buf);
		}
		dp = next_dp;
	}
	return unretired_count;
}

}  /* namespace buffer */
}  /* namespace pg_yaap */
