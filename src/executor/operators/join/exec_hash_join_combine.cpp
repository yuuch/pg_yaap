#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"
#include "operators/join/exec_hash_join_combine.hpp"

#include <cstring>

#include "vector/pipeline_chunk.hpp"
#include "common/dsa_allocation.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/runtime_dsm.hpp"
#include "buffer_manager/yaap_buffer_shared.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
namespace pg_yaap {
namespace pipeline {

namespace {

static HashJoinLocalBuildRegistryEntry *
ResolveLocalBuildRegistry(YaapShmemArea *dsa, HashJoinSharedPayload *payload)
{
	if (payload == nullptr || !ShmemPtrIsValid(payload->local_build_registry_dp))
		return nullptr;
	return static_cast<HashJoinLocalBuildRegistryEntry *>(
		YaapShmemGetAddress(dsa, payload->local_build_registry_dp));
}

static TupleDataCollection *
ResolveTdc(YaapShmemArea *dsa, YaapShmemPtr tdc_dp)
{
	if (!ShmemPtrIsValid(tdc_dp))
		return nullptr;
	return static_cast<TupleDataCollection *>(YaapShmemGetAddress(dsa, tdc_dp));
}

static uint32_t
ReadTdcRowCount(const TupleDataCollection *tdc)
{
	return tdc == nullptr ? 0u :
		YaapAtomicRead(&tdc->row_count);
}

static uint32_t
ReadTdcHeapUsed(const TupleDataCollection *tdc)
{
	return tdc == nullptr ? 0u :
		YaapAtomicRead(&tdc->heap_used);
}

static uint16_t
HashJoinSalt(uint64_t hash)
{
	return static_cast<uint16_t>((hash >> 48) & 0xFFFFu);
}

static uint32_t
ComputeHashTableCapacity(uint32_t row_count)
{
	uint32_t hash_capacity = 1;
	while (hash_capacity < row_count * 2u)
		hash_capacity <<= 1;
	return hash_capacity;
}

static bool
TryHashSingleJoinKeyRow(const TupleDataLayout *layout,
						const TupleDataCollection *tdc,
						const uint8_t *row_ptr,
						uint64_t &out_hash)
{
	if (layout == nullptr || tdc == nullptr || row_ptr == nullptr || layout->column_count != 1)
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
		default:
			return false;
	}
}

static void
PrecomputeJoinHashes(const TupleDataLayout *layout,
					 const TupleDataCollection *src,
					 HashJoinSharedPayload *payload,
					 YaapShmemArea *dsa,
					 uint32_t global_row_offset,
					 uint32_t row_count)
{
	if (layout == nullptr || src == nullptr || payload == nullptr || row_count == 0)
		return;
	if (!ShmemPtrIsValid(payload->hash_buckets_dp) || !ShmemPtrIsValid(payload->hash_salts_dp))
		YaapThrowInternalError("pg_yaap: hash join precomputed hash arrays missing");

	auto *buckets = static_cast<uint32_t *>(YaapShmemGetAddress(dsa, payload->hash_buckets_dp));
	auto *salts = static_cast<uint16_t *>(YaapShmemGetAddress(dsa, payload->hash_salts_dp));
	if (buckets == nullptr || salts == nullptr)
		YaapThrowInternalError("pg_yaap: hash join precomputed hash arrays unresolved");

	const uint32_t hash_capacity = payload->hash_table_capacity;
	if (hash_capacity == 0 || (hash_capacity & (hash_capacity - 1u)) != 0)
		YaapThrowInternalError("pg_yaap: invalid precomputed hash table capacity %u", hash_capacity);

	for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
	{
		const uint8_t *row_ptr = TupleDataCollectionGetRowConst(src, row_idx);
		uint64_t hash = 0;
		if (!TryHashSingleJoinKeyRow(layout, src, row_ptr, hash))
			hash = HashGroupRow(layout, src, row_ptr);
		buckets[global_row_offset + row_idx] = static_cast<uint32_t>(hash) & (hash_capacity - 1u);
		salts[global_row_offset + row_idx] = HashJoinSalt(hash);
	}
}

static void
LinkPrecomputedJoinHashes(HashJoinSharedPayload *payload,
						  YaapShmemArea *dsa,
						  uint32_t global_row_offset,
						  uint32_t row_count)
{
	if (payload == nullptr || dsa == nullptr || row_count == 0)
		return;
	if (!ShmemPtrIsValid(payload->hash_table_dp) ||
		!ShmemPtrIsValid(payload->hash_buckets_dp) ||
		!ShmemPtrIsValid(payload->hash_links_dp))
		YaapThrowInternalError("pg_yaap: hash join prelinked arrays missing");

	auto *bucket_heads = static_cast<YaapAtomicU32 *>(YaapShmemGetAddress(dsa, payload->hash_table_dp));
	auto *buckets = static_cast<const uint32_t *>(YaapShmemGetAddress(dsa, payload->hash_buckets_dp));
	auto *links = static_cast<uint32_t *>(YaapShmemGetAddress(dsa, payload->hash_links_dp));
	if (bucket_heads == nullptr || buckets == nullptr || links == nullptr)
		YaapThrowInternalError("pg_yaap: hash join prelinked arrays unresolved");

	for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
	{
		const uint32_t global_row_idx = global_row_offset + row_idx;
		const uint32_t bucket = buckets[global_row_idx];
		links[global_row_idx] = YaapAtomicExchange(&bucket_heads[bucket], global_row_idx);
	}
}

static void
EnsureEmptyJoinGlobalCapacity(ExecCtx &ctx,
                              const TupleDataLayout *layout,
                              YaapShmemPtr layout_dp,
                              YaapShmemPtr *tdc_dp,
                              uint32_t target_rows,
                              uint32_t target_heap_used)
{
	TupleDataCollection *tdc = ResolveTdc(ctx.dsa, *tdc_dp);
	if (tdc == nullptr)
		YaapThrowInternalError("pg_yaap: hash join global TDC missing during combine prepare");
	if (tdc->row_capacity >= target_rows && tdc->heap_capacity >= target_heap_used)
		return;
	if (ReadTdcRowCount(tdc) != 0 || ReadTdcHeapUsed(tdc) != 0)
		YaapThrowInternalError("pg_yaap: hash join combine prepare expected empty global TDC");

	uint32_t new_row_capacity = std::max(tdc->row_capacity, std::max(1u, target_rows));
	new_row_capacity = TupleDataCollectionClampRowCapacity(new_row_capacity,
		layout->row_width,
		target_heap_used,
		std::max(1u, target_rows));

	uint32_t new_heap_capacity = tdc->heap_capacity;
	if (new_heap_capacity < target_heap_used)
	{
		new_heap_capacity = TupleDataCollectionGrowHeapCapacity(layout,
			tdc,
			new_row_capacity,
			target_heap_used);
	}
	if (new_heap_capacity < target_heap_used)
		YaapThrowInternalError("pg_yaap: hash join combine prepare failed to size string heap");

	YaapShmemPtr new_tdc_dp = AllocateChargedTdc(ctx,
		new_row_capacity,
		layout->row_width,
		layout_dp,
		new_heap_capacity,
		"hash join combine TDC");
	FreeChargedTdc(ctx, *tdc_dp);
	*tdc_dp = new_tdc_dp;
}

static void
PrepareHashJoinCombine(ExecCtx &ctx, HashJoinGlobalSinkState &global)
{
	HashJoinSharedPayload *payload = global.payload;
	if (payload == nullptr)
		YaapThrowInternalError("pg_yaap: hash join combine missing shared payload");

	uint32_t expected = 0;
	if (YaapAtomicCompareExchange(&payload->combine_prepare_state, &expected, 1))
	{
		try
		{
			HashJoinLocalBuildRegistryEntry *registry = ResolveLocalBuildRegistry(ctx.dsa, payload);
			if (registry == nullptr)
				YaapThrowInternalError("pg_yaap: hash join combine registry missing");

			uint64_t total_rows = 0;
			uint64_t total_key_heap = 0;
			uint64_t total_row_heap = 0;
			for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
			{
				TupleDataCollection *key_tdc = ResolveTdc(ctx.dsa, registry[slot].build_keys_dp);
				TupleDataCollection *row_tdc = ResolveTdc(ctx.dsa, registry[slot].build_rows_dp);
				registry[slot].row_count = ReadTdcRowCount(key_tdc);
				registry[slot].key_heap_used = ReadTdcHeapUsed(key_tdc);
				registry[slot].row_heap_used = ReadTdcHeapUsed(row_tdc);
				registry[slot].global_row_offset = static_cast<uint32_t>(total_rows);
				registry[slot].global_key_heap_offset = static_cast<uint32_t>(total_key_heap);
				registry[slot].global_row_heap_offset = static_cast<uint32_t>(total_row_heap);
				total_rows += registry[slot].row_count;
				total_key_heap += registry[slot].key_heap_used;
				total_row_heap += registry[slot].row_heap_used;
			}
			if (total_rows > UINT32_MAX || total_key_heap > UINT32_MAX || total_row_heap > UINT32_MAX)
				YaapThrowInternalError("pg_yaap: hash join combine totals exceed uint32_t range");
			payload->hash_table_capacity = static_cast<uint32_t>(total_rows) > 0
				? ComputeHashTableCapacity(static_cast<uint32_t>(total_rows))
				: 0u;

			/* combine_prepare_state elects exactly one preparer; followers wait
			 * for state 2 (ready) or 3 (failed) below. */
			EnsureEmptyJoinGlobalCapacity(ctx,
				global.build_key_layout,
				global.build_key_layout_dp,
				&payload->build_keys_dp,
				static_cast<uint32_t>(total_rows),
				static_cast<uint32_t>(total_key_heap));
			if (payload->build_rows_use_keys)
				payload->build_rows_dp = payload->build_keys_dp;
			else
			{
				EnsureEmptyJoinGlobalCapacity(ctx,
					global.build_layout,
					global.build_layout_dp,
					&payload->build_rows_dp,
					static_cast<uint32_t>(total_rows),
					static_cast<uint32_t>(total_row_heap));
			}
			if (static_cast<uint32_t>(total_rows) > 0)
			{
				const uint64_t directory_bytes =
					YaapDsaSafeAllocBytes(static_cast<size_t>(payload->hash_table_capacity) * sizeof(uint32_t)) +
					YaapDsaSafeAllocBytes(static_cast<size_t>(total_rows) * sizeof(uint32_t)) +
					YaapDsaSafeAllocBytes(static_cast<size_t>(total_rows) * sizeof(uint32_t)) +
					YaapDsaSafeAllocBytes(static_cast<size_t>(total_rows) * sizeof(uint16_t));
				RuntimeAcquireExternalBytes(ctx, directory_bytes, "hash join combine directory");
				payload->directory_charged_bytes += directory_bytes;
				payload->hash_table_dp = YaapDsaAllocate(ctx.dsa,
					static_cast<size_t>(payload->hash_table_capacity) * sizeof(uint32_t));
				payload->hash_buckets_dp = YaapDsaAllocate(ctx.dsa,
					static_cast<size_t>(total_rows) * sizeof(uint32_t));
				payload->hash_links_dp = YaapDsaAllocate(ctx.dsa,
					static_cast<size_t>(total_rows) * sizeof(uint32_t));
				payload->hash_salts_dp = YaapDsaAllocate(ctx.dsa,
					static_cast<size_t>(total_rows) * sizeof(uint16_t));
				std::memset(YaapShmemGetAddress(ctx.dsa, payload->hash_table_dp),
					0xFF,
					static_cast<size_t>(payload->hash_table_capacity) * sizeof(uint32_t));
			}

			payload->combined_row_count = static_cast<uint32_t>(total_rows);
			payload->combined_key_heap_used = static_cast<uint32_t>(total_key_heap);
			payload->combined_row_heap_used = payload->build_rows_use_keys
				? static_cast<uint32_t>(total_key_heap)
				: static_cast<uint32_t>(total_row_heap);
			YaapAtomicWriteMembarrier(&payload->combine_prepare_state, 2u);
		}
		catch (...)
		{
			YaapAtomicWriteMembarrier(&payload->combine_prepare_state, 3u);
			throw;
		}
	}
	else
	{
		for (;;)
		{
			const uint32_t st = YaapAtomicReadMembarrier(&payload->combine_prepare_state);
			if (st == 2u)
				break;
			if (st == 3u)
				YaapThrowInternalError("pg_yaap: hash join combine prepare failed on peer worker");
			if (PipelineCancelRequested(ctx))
				YaapThrowError(YaapSqlState::kQueryCanceled,
					"pg_yaap: hash join combine wait canceled");
			ctx.PollLeaderWork();
			YaapCheckForInterrupts();
			YaapSleepMicros(1000L);
		}
	}

	global.build_keys = ResolveTdc(ctx.dsa, payload->build_keys_dp);
	global.build_rows = ResolveTdc(ctx.dsa, payload->build_rows_dp);
	if (global.build_keys == nullptr || global.build_rows == nullptr)
		YaapThrowInternalError("pg_yaap: hash join combine global TDC missing after prepare");
}

static void
CopyStringAwareRowsIntoGlobal(const TupleDataLayout *layout,
                              const TupleDataCollection *src,
                              TupleDataCollection *dst,
                              uint32_t row_offset,
                              uint32_t row_count,
                              uint32_t heap_offset)
{
	if (layout == nullptr || row_count == 0)
		return;

	for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
	{
		const uint8_t *src_row = TupleDataCollectionGetRowConst(src, row_idx);
		uint8_t *dst_row = TupleDataCollectionGetRow(dst, row_offset + row_idx);
		std::memcpy(dst_row, src_row, layout->row_width);
		for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
		{
			const TdcColumnDesc &col = layout->columns[col_idx];
			if (col.kind != TdcColumnKind::STRING_REF)
				continue;

			TdcStringRef ref;
			std::memcpy(&ref, src_row + col.offset, sizeof(ref));
			if (ref.len == 0 || TdcStringRefIsInline(ref))
				continue;

			AddTdcStringRefHeapOffset(ref, heap_offset);
			std::memcpy(dst_row + col.offset, &ref, sizeof(ref));
		}
	}
}

static void
CopyLocalTdcIntoGlobal(const TupleDataLayout *layout,
                       const TupleDataCollection *src,
                       TupleDataCollection *dst,
                       uint32_t row_offset,
                       uint32_t heap_offset)
{
	const uint32_t row_count = ReadTdcRowCount(src);
	const uint32_t heap_used = ReadTdcHeapUsed(src);
	if (heap_used > 0)
	{
		std::memcpy(TupleDataCollectionHeap(dst) + heap_offset,
			TupleDataCollectionHeapConst(src),
			heap_used);
	}

	bool has_string_ref = false;
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		if (layout->columns[col_idx].kind == TdcColumnKind::STRING_REF)
		{
			has_string_ref = true;
			break;
		}
	}

	if (row_count == 0)
		return;
	if (!has_string_ref)
	{
		std::memcpy(TupleDataCollectionGetRow(dst, row_offset),
			TupleDataCollectionGetRowConst(src, 0),
			static_cast<size_t>(row_count) * layout->row_width);
		return;
	}
	CopyStringAwareRowsIntoGlobal(layout, src, dst, row_offset, row_count, heap_offset);
}

}  // namespace

SinkCombineResultType
ExecuteHashJoinCombine(ExecCtx &ctx,
                       HashJoinGlobalSinkState &global,
                       HashJoinLocalSinkState &local)
{
	if (local.build_keys == nullptr || local.build_rows == nullptr)
		YaapThrowInternalError("pg_yaap: hash join combine local build rows missing");

	PrepareHashJoinCombine(ctx, global);

	HashJoinLocalBuildRegistryEntry *registry = ResolveLocalBuildRegistry(ctx.dsa, global.payload);
	const uint32_t slot = ExecutionPartialSlot(ctx);
	if (registry == nullptr || slot >= global.payload->local_state_slot_count)
		YaapThrowInternalError("pg_yaap: hash join combine registry slot missing");
	HashJoinLocalBuildRegistryEntry &entry = registry[slot];

	CopyLocalTdcIntoGlobal(global.build_key_layout,
		local.build_keys,
		global.build_keys,
		entry.global_row_offset,
		entry.global_key_heap_offset);
	PrecomputeJoinHashes(global.build_key_layout,
		local.build_keys,
		global.payload,
		ctx.dsa,
		entry.global_row_offset,
		entry.row_count);
	LinkPrecomputedJoinHashes(global.payload,
		ctx.dsa,
		entry.global_row_offset,
		entry.row_count);
	if (!global.payload->build_rows_use_keys)
		CopyLocalTdcIntoGlobal(global.build_layout,
			local.build_rows,
			global.build_rows,
			entry.global_row_offset,
			entry.global_row_heap_offset);

	/* Release this worker's local flat build TDCs immediately once copied into
	 * the global build TDC so peak probe-phase memory does not stay doubled. */
	const YaapShmemPtr local_keys_dp = entry.build_keys_dp;
	const YaapShmemPtr local_rows_dp = entry.build_rows_dp;
	entry.build_keys_dp = kInvalidShmemPtr;
	entry.build_rows_dp = kInvalidShmemPtr;
	local.build_keys_dp = kInvalidShmemPtr;
	local.build_rows_dp = kInvalidShmemPtr;
	local.build_keys = nullptr;
	local.build_rows = nullptr;
	if (ShmemPtrIsValid(local_keys_dp))
		FreeChargedTdc(ctx, local_keys_dp);
	if (!global.payload->build_rows_use_keys && ShmemPtrIsValid(local_rows_dp) &&
		local_rows_dp != local_keys_dp)
		FreeChargedTdc(ctx, local_rows_dp);
	return SinkCombineResultType::FINISHED;
}

void
PublishHashJoinCombinedRows(HashJoinGlobalSinkState &global)
{
	if (global.payload == nullptr ||
		YaapAtomicReadMembarrier(&global.payload->combine_prepare_state) != 2u)
		return;

	global.build_keys = ResolveTdc(global.dsa, global.payload->build_keys_dp);
	global.build_rows = global.payload->build_rows_use_keys
		? global.build_keys
		: ResolveTdc(global.dsa, global.payload->build_rows_dp);
	if (global.build_keys == nullptr || global.build_rows == nullptr)
		YaapThrowInternalError("pg_yaap: hash join finalize missing combined global TDC");

	YaapAtomicWrite(&global.build_keys->row_count, global.payload->combined_row_count);
	YaapAtomicWrite(&global.build_keys->heap_used, global.payload->combined_key_heap_used);
	if (!global.payload->build_rows_use_keys)
	{
		YaapAtomicWrite(&global.build_rows->row_count, global.payload->combined_row_count);
		YaapAtomicWrite(&global.build_rows->heap_used, global.payload->combined_row_heap_used);
	}
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
