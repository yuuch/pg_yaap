#pragma once

#include "common/dsa_allocation.hpp"
#include "operators/join/exec_hash_join.hpp"
#include "operators/join/exec_hash_join_probe.hpp"

extern "C" {
#include "postgres.h"
#include "miscadmin.h"
#include "storage/ipc.h"
#include "utils/elog.h"
}

#include "postgres/compat/pg_yaap_guc.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <string_view>

#include "vector/pg_data_chunk.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/pipeline_expr_eval.hpp"
#include "operators/join/exec_hash_join_combine.hpp"
#include "operators/join/exec_hash_join_fast_probe.hpp"
#include "operators/scan/exec_seq_scan.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_jit.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "buffer_manager/yaap_segment_row_refs.hpp"
#include "buffer_manager/yaap_segmented_tdc.hpp"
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
ResolveHashJoinPartitions(dsa_area *dsa, HashJoinSharedPayload *payload)
{
	return payload != nullptr && DsaPointerIsValid(payload->partitions_dp)
		? static_cast<HashJoinPartition *>(dsa_get_address(dsa, payload->partitions_dp)) : nullptr;
}

inline uint16_t
HashJoinSalt(uint64_t hash)
{
	return static_cast<uint16_t>(hash >> 48);
}

inline HashJoinSharedPayload *
ResolvePayload(dsa_area *dsa, dsa_pointer payload_dp)
{
	if (!DsaPointerIsValid(payload_dp))
		return nullptr;
	return static_cast<HashJoinSharedPayload *>(dsa_get_address(dsa, payload_dp));
}

inline HashJoinRuntimeFilter *
ResolveRuntimeFilter(dsa_area *dsa, dsa_pointer rf_dp)
{
	if (!DsaPointerIsValid(rf_dp))
		return nullptr;
	return static_cast<HashJoinRuntimeFilter *>(dsa_get_address(dsa, rf_dp));
}

inline const TupleDataLayout *
ResolveLayout(dsa_area *dsa, dsa_pointer layout_dp)
{
	if (!DsaPointerIsValid(layout_dp))
		return nullptr;
	return static_cast<const TupleDataLayout *>(dsa_get_address(dsa, layout_dp));
}

inline TupleDataCollection *
ResolveTdc(dsa_area *dsa, dsa_pointer tdc_dp)
{
	if (!DsaPointerIsValid(tdc_dp))
		return nullptr;
	return static_cast<TupleDataCollection *>(dsa_get_address(dsa, tdc_dp));
}

inline HashJoinLocalBuildRegistryEntry *
ResolveLocalBuildRegistry(dsa_area *dsa, HashJoinSharedPayload *payload)
{
	if (payload == nullptr || !DsaPointerIsValid(payload->local_build_registry_dp))
		return nullptr;
	return static_cast<HashJoinLocalBuildRegistryEntry *>(
		dsa_get_address(dsa, payload->local_build_registry_dp));
}

inline void
FreeDsaPointerIfValid(dsa_area *dsa, dsa_pointer *dp)
{
	if (dp != nullptr && DsaPointerIsValid(*dp))
	{
		dsa_free(dsa, *dp);
		*dp = InvalidDsaPointer;
	}
}


inline buffer::YaapBufferSharedState *
ResolveBufferState(const ExecCtx &ctx)
{
	if (ctx.control == nullptr || !DsaPointerIsValid(ctx.control->buffer_state_root))
		return nullptr;
	return static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
}

/* Small per-chunk lease caches keep nearby probe rows on resident segments.
 * Key and payload leases remain separate because resolving a payload must not
 * evict the key segment while the caller is still comparing it. */
class HashJoinSegmentLeaseCache
{
public:
	static constexpr uint32_t kCapacity = 4;

	buffer::YaapSharedSegmentReadLease *Get(dsa_area *dsa,
											 dsa_pointer arena_dp,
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

	void ReleaseAll(dsa_area *dsa, dsa_pointer arena_dp)
	{
		for (auto &lease : leases_)
			buffer::YaapSharedSegmentReleaseRead(dsa, arena_dp, &lease);
		last_used_.fill(0);
		clock_ = 0;
	}

	void Release(dsa_area *dsa, dsa_pointer arena_dp)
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
	dsa_area *dsa;
	dsa_pointer arena_dp;
	HashJoinSegmentLeaseCache key;
	HashJoinSegmentLeaseCache row;
	buffer::YaapSpillStore spill_store;

	HashJoinReadWindow(ExecCtx &ctx, dsa_pointer segment_arena_dp)
		: dsa(ctx.dsa), arena_dp(segment_arena_dp), spill_store(ctx.mcxt)
	{
		if (ctx.control != nullptr)
			spill_store.AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);
	}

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

inline void
ReleaseHashJoinReadWindow(int, Datum arg)
{
	reinterpret_cast<HashJoinReadWindow *>(DatumGetPointer(arg))->Release();
}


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

inline const TupleDataLayout *
HashJoinStoredKeyLayout(const TupleDataLayout *key_layout,
                        const TupleDataLayout *row_layout) noexcept
{
	return TupleDataKeyLayoutIsPrefixOfPayload(key_layout, row_layout)
		? row_layout
		: key_layout;
}

inline dsa_pointer
HashJoinStoredKeyLayoutDp(const TupleDataLayout *key_layout,
                          const TupleDataLayout *row_layout,
                          dsa_pointer key_layout_dp,
                          dsa_pointer row_layout_dp) noexcept
{
	return TupleDataKeyLayoutIsPrefixOfPayload(key_layout, row_layout)
		? row_layout_dp
		: key_layout_dp;
}

inline bool
TryHashSingleJoinKeyRow(const TupleDataLayout *layout,
	                    const TupleDataCollection *tdc,
	                    const uint8_t *row_ptr,
	                    uint64_t &out_hash)
{
	(void) tdc;
	if (layout == nullptr || row_ptr == nullptr)
		return false;
	if (layout->column_count == 1)
	{
		if (layout->validity_width > 0 && TupleDataLayoutColumnIsNull(layout, row_ptr, 0))
			return false;
		const TdcColumnDesc &col = layout->columns[0];
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t v = row_ptr[col.offset];
				out_hash = HashSingleGroupInt64Value(static_cast<int64_t>(v));
				return true;
			}
			case TdcColumnKind::INT16:
			{
				int16_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				out_hash = HashSingleGroupInt32Value(static_cast<int32_t>(static_cast<uint16_t>(v)));
				return true;
			}
			case TdcColumnKind::INT32:
			{
				int32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				out_hash = HashSingleGroupInt32Value(v);
				return true;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				out_hash = HashSingleGroupInt32Value(static_cast<int32_t>(v));
				return true;
			}
			case TdcColumnKind::INT64:
			{
				int64_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				out_hash = HashSingleGroupInt64Value(v);
				return true;
			}
			default:
				return false;
		}
	}
	if (layout->column_count == 2 &&
		layout->columns[0].kind == TdcColumnKind::INT32 &&
		layout->columns[1].kind == TdcColumnKind::INT32)
	{
		if (layout->validity_width > 0 &&
			(TupleDataLayoutColumnIsNull(layout, row_ptr, 0) ||
			 TupleDataLayoutColumnIsNull(layout, row_ptr, 1)))
			return false;
		int32_t v0, v1;
		std::memcpy(&v0, row_ptr + layout->columns[0].offset, sizeof(v0));
		std::memcpy(&v1, row_ptr + layout->columns[1].offset, sizeof(v1));
		out_hash = HashPairGroupInt32Values(v0, v1);
		return true;
	}
	return false;
}


bool EvictOneHashJoinSegment(ExecCtx &ctx, const buffer::YaapSegmentHandle &exclude,
    uint64_t owner_tag);
const uint8_t *AcquireSegmentedHashJoinRowFromRefs(ExecCtx &ctx,
    const HashJoinSharedPayload *payload,
    dsa_pointer refs_dp,
    uint32_t row_idx,
    HashJoinReadWindow *window,
    bool key_row,
    TupleDataCollection **store,
    bool direct_reload_lease = false);

}  /* namespace hash_join_detail */
}  /* namespace pipeline */
}  /* namespace pg_yaap */
