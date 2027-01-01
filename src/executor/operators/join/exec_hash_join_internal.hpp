#pragma once

#include "common/exec_host_runtime.hpp"

#include "common/dsa_allocation.hpp"
#include "operators/join/exec_hash_join.hpp"
#include "operators/join/exec_hash_join_probe.hpp"

#include "common/exec_runtime_config.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <string_view>

#include "vector/pipeline_chunk.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/pipeline_expr_eval.hpp"
#include "operators/join/exec_hash_join_combine.hpp"
#include "operators/join/exec_hash_join_fast_probe.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "buffer_manager/yaap_segment_lifecycle.hpp"
#include "buffer_manager/yaap_segment_row_refs.hpp"
#include "row_store/yaap_segmented_tdc.hpp"
#include "buffer_manager/yaap_spill_store.hpp"

namespace pg_yaap {
namespace pipeline {
namespace hash_join_detail {

inline constexpr bool kEnableDirectSegmentedHashJoin = true;
inline constexpr long kHashJoinSegmentWaitPollUs = 100L;
inline constexpr uint32_t HASH_JOIN_INVALID_ROW = UINT32_MAX;
inline constexpr uint32_t HASH_JOIN_MAX_INITIAL_ROWS = 1u << 16;

inline uint32_t
HashJoinPartitionIndex(uint64_t hash, const HashJoinSharedPayload *payload)
{
	return payload->build_partition_count == 1 ? 0 :
		static_cast<uint32_t>(hash >> payload->partition_shift) & payload->partition_mask;
}

inline HashJoinPartition *
ResolveHashJoinPartitions(YaapShmemArea *dsa, HashJoinSharedPayload *payload)
{
	return payload != nullptr && ShmemPtrIsValid(payload->partitions_dp)
		? static_cast<HashJoinPartition *>(YaapShmemGetAddress(dsa, payload->partitions_dp)) : nullptr;
}

inline uint16_t
HashJoinSalt(uint64_t hash)
{
	return static_cast<uint16_t>(hash >> 48);
}

inline HashJoinSharedPayload *
ResolvePayload(YaapShmemArea *dsa, YaapShmemPtr payload_dp)
{
	if (!ShmemPtrIsValid(payload_dp))
		return nullptr;
	return static_cast<HashJoinSharedPayload *>(YaapShmemGetAddress(dsa, payload_dp));
}

inline HashJoinRuntimeFilter *
ResolveRuntimeFilter(YaapShmemArea *dsa, YaapShmemPtr rf_dp)
{
	if (!ShmemPtrIsValid(rf_dp))
		return nullptr;
	return static_cast<HashJoinRuntimeFilter *>(YaapShmemGetAddress(dsa, rf_dp));
}

inline const TupleDataLayout *
ResolveLayout(YaapShmemArea *dsa, YaapShmemPtr layout_dp)
{
	if (!ShmemPtrIsValid(layout_dp))
		return nullptr;
	return static_cast<const TupleDataLayout *>(YaapShmemGetAddress(dsa, layout_dp));
}

inline TupleDataCollection *
ResolveTdc(YaapShmemArea *dsa, YaapShmemPtr tdc_dp)
{
	if (!ShmemPtrIsValid(tdc_dp))
		return nullptr;
	return static_cast<TupleDataCollection *>(YaapShmemGetAddress(dsa, tdc_dp));
}

inline HashJoinLocalBuildRegistryEntry *
ResolveLocalBuildRegistry(YaapShmemArea *dsa, HashJoinSharedPayload *payload)
{
	if (payload == nullptr || !ShmemPtrIsValid(payload->local_build_registry_dp))
		return nullptr;
	return static_cast<HashJoinLocalBuildRegistryEntry *>(
		YaapShmemGetAddress(dsa, payload->local_build_registry_dp));
}

inline void
FreeDsaPointerIfValid(YaapShmemArea *dsa, YaapShmemPtr *dp)
{
	if (dp != nullptr && ShmemPtrIsValid(*dp))
	{
		YaapShmemFree(dsa, *dp);
		*dp = kInvalidShmemPtr;
	}
}

inline buffer::YaapBufferSharedState *
ResolveBufferState(const ExecCtx &ctx)
{
	if (ctx.control == nullptr || !ShmemPtrIsValid(ctx.control->buffer_state_root))
		return nullptr;
	return static_cast<buffer::YaapBufferSharedState *>(
		YaapShmemGetAddress(ctx.dsa, ctx.control->buffer_state_root));
}

/* Small per-chunk lease caches keep nearby probe rows on resident segments.
 * Key and payload leases remain separate because resolving a payload must not
 * evict the key segment while the caller is still comparing it. */
class HashJoinSegmentLeaseCache
{
public:
	static constexpr uint32_t kCapacity = 4;

	buffer::YaapSharedSegmentReadLease *Get(YaapShmemArea *dsa,
											 YaapShmemPtr arena_dp,
											 const buffer::YaapSegmentHandle &handle)
	{
		for (uint32_t i = 0; i < leases_.size(); ++i)
		{
			auto &lease = leases_[i];
			if (lease.IsValid() && SameHandle(lease.handle, handle))
			{
				last_used_[i] = ++clock_;
				return &lease;
			}
		}
		for (uint32_t i = 0; i < leases_.size(); ++i)
		{
			if (!leases_[i].IsValid())
			{
				last_used_[i] = ++clock_;
				return &leases_[i];
			}
		}
		uint32_t victim = 0;
		for (uint32_t i = 0; i < leases_.size(); ++i)
		{
			if (last_used_[i] < last_used_[victim])
				victim = i;
		}
		buffer::YaapSharedSegmentReleaseRead(dsa, arena_dp, &leases_[victim]);
		last_used_[victim] = 0;
		return &leases_[victim];
	}

	void ReleaseAll(YaapShmemArea *dsa, YaapShmemPtr arena_dp)
	{
		for (auto &lease : leases_)
			buffer::YaapSharedSegmentReleaseRead(dsa, arena_dp, &lease);
		last_used_.fill(0);
		clock_ = 0;
	}

	void Release(YaapShmemArea *dsa, YaapShmemPtr arena_dp)
	{
		ReleaseAll(dsa, arena_dp);
	}

private:
	static bool SameHandle(const buffer::YaapSegmentHandle &left,
						   const buffer::YaapSegmentHandle &right)
	{
		return left.arena_id == right.arena_id &&
			left.segment_id == right.segment_id &&
			left.generation == right.generation;
	}

	std::array<buffer::YaapSharedSegmentReadLease, kCapacity> leases_{};
	std::array<uint64_t, kCapacity> last_used_{};
	uint64_t clock_ = 0;
};

struct HashJoinReadWindow
{
	YaapShmemArea *dsa;
	YaapShmemPtr arena_dp;
	HashJoinSegmentLeaseCache key;
	HashJoinSegmentLeaseCache row;
	buffer::YaapSpillStore spill_store;

	HashJoinReadWindow(ExecCtx &ctx, YaapShmemPtr segment_arena_dp)
		: dsa(ctx.dsa), arena_dp(segment_arena_dp), spill_store(ctx.mcxt)
	{
		if (ctx.control != nullptr)
			spill_store.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
	}

	~HashJoinReadWindow() noexcept
	{
		try
		{
			Release();
		}
		catch (...)
		{
		}
	}

	HashJoinReadWindow(const HashJoinReadWindow &) = delete;
	HashJoinReadWindow &operator=(const HashJoinReadWindow &) = delete;

	buffer::YaapSharedSegmentReadLease *Lease(bool key_row,
											 const buffer::YaapSegmentHandle &handle)
	{
		return (key_row ? key : row).Get(dsa, arena_dp, handle);
	}

	void ReleaseLeases()
	{
		key.ReleaseAll(dsa, arena_dp);
		row.ReleaseAll(dsa, arena_dp);
	}

	void Release()
	{
		ReleaseLeases();
		spill_store.Close();
	}
};

inline bool
OutputColumnsReferenceRight(const HashJoinOutputColumnDesc *output_columns,
					   uint16_t output_column_count)
{
	if (output_columns == nullptr)
		return false;
	for (uint16_t i = 0; i < output_column_count; ++i)
	{
		if (output_columns[i].side == HashJoinOutputSide::RIGHT &&
			output_columns[i].is_valid())
			return true;
	}
	return false;
}

inline bool
TryHashSingleJoinKeyRow(const TupleDataLayout *layout,
	                    const TupleDataCollection *tdc,
	                    const uint8_t *row_ptr,
	                    uint64_t &out_hash)
{
	(void) tdc;
	if (layout == nullptr || row_ptr == nullptr || layout->column_count != 1)
		return false;
	if (layout->validity_width > 0 && TupleDataLayoutColumnIsNull(layout, row_ptr, 0))
		return false;
	const TdcColumnDesc &col = layout->columns[0];
	switch (col.kind)
	{
		case TdcColumnKind::INT32:
		{
			int32_t v;
			std::memcpy(&v, row_ptr + col.offset, sizeof(v));
			out_hash = HashSingleGroupInt32Value(v);
			return true;
		}
		case TdcColumnKind::INT64:
		{
			int64_t v;
			std::memcpy(&v, row_ptr + col.offset, sizeof(v));
			out_hash = HashSingleGroupInt64Value(v);
			return true;
		}
		case TdcColumnKind::INT128:
		case TdcColumnKind::FLOAT64:
		case TdcColumnKind::STRING_REF:
		default:
			return false;
	}
	return false;
}

bool EvictOneHashJoinSegment(ExecCtx &ctx, const buffer::YaapSegmentHandle &exclude,
    uint64_t owner_tag);
const uint8_t *AcquireSegmentedHashJoinRowFromRefs(ExecCtx &ctx,
    const HashJoinSharedPayload *payload,
    YaapShmemPtr refs_dp,
    uint32_t row_idx,
    HashJoinReadWindow *window,
    bool key_row,
    TupleDataCollection **store,
    bool direct_reload_lease = false);

}  /* namespace hash_join_detail */
}  /* namespace pipeline */
}  /* namespace pg_yaap */
