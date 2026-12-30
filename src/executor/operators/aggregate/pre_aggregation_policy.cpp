#include "postgres/compat/pg_yaap_postgres.h"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "operators/aggregate/pre_aggregation_policy.hpp"

#include "row_store/prefix_sort.hpp"

namespace pg_yaap::pipeline::hash_agg_detail {

void
MaybeEnableLocalAhtBypass(ExecCtx &ctx, HashAggLocalSinkState &local, uint64_t min_probes)
{
	if (local.local_aht_state != HashAggLocalSinkState::HashAggLocalAdaptiveState::UNDECIDED ||
		local.local_probe_count < min_probes)
		return;
	local.local_aht_state = HashAggLocalSinkState::HashAggLocalAdaptiveState::PREAGGREGATE;
	if (local.has_distinct_count ||
		local.partition_count == 0 || local.local_partitions == nullptr ||
		local.layout == nullptr || local.layout->row_width == 0 ||
		local.layout->row_width > 512u ||
		TdcLayoutHasAnyString(local.layout) ||
		TdcLayoutHasStringAgg(local.layout) ||
		TdcLayoutHasListAgg(local.layout))
		return;
	if (auto *budget = ResolveBufferState(ctx);
		budget != nullptr && budget->hard_limit > 0 &&
		budget->hard_limit < (256ULL * 1024ULL * 1024ULL))
		return;
	for (uint32_t p = 0; p < local.partition_count; ++p)
	{
		if (local.local_partitions[p].segment_backed)
			return;
	}

	/* 3-way ClickHouse-style Adaptive Aggregation policy:
	 * 1) >= 95% insert rate: near-unique stream -> Pure Bypass (destroy local AHT).
	 * 2) 55% .. 95% insert rate: skewed / Zipf high-cardinality stream -> Freeze
	 *    bounded L2-resident local AHT to absorb hot keys in-place while streaming
	 *    cold misses into sequential 64 KiB bypass blocks (zero local grow/rehash).
	 * 3) < 55% insert rate: low/medium cardinality -> keep full local merging AHT. */
	if (local.local_insert_count * 20u >= local.local_probe_count * 19u)
	{
		local.topn_can_record = false;
		local.local_aht_state = HashAggLocalSinkState::HashAggLocalAdaptiveState::BYPASS;
		for (uint32_t p = 0; p < local.partition_count; ++p)
		{
			HashAggPartition &part = local.local_partitions[p];
			part.local_mode = HashAggLocalMode::BYPASS_AHT;
			if (DsaPointerIsValid(part.aht_dp))
			{
				DestroyAht(ctx, part.aht_dp);
				part.aht_dp = InvalidDsaPointer;
			}
		}
		return;
	}

	if (local.local_insert_count * 20u >= local.local_probe_count * 11u)
	{
		local.topn_can_record = false;
		bool any_frozen = false;
		for (uint32_t p = 0; p < local.partition_count; ++p)
		{
			HashAggPartition &part = local.local_partitions[p];
			const TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			const uint32_t existing = tdc != nullptr
				? pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&tdc->row_count))
				: 0u;
			if (existing > 0 && DsaPointerIsValid(part.aht_dp))
			{
				part.local_mode = HashAggLocalMode::FROZEN_AHT;
				any_frozen = true;
			}
			else
			{
				part.local_mode = HashAggLocalMode::BYPASS_AHT;
				if (DsaPointerIsValid(part.aht_dp))
				{
					DestroyAht(ctx, part.aht_dp);
					part.aht_dp = InvalidDsaPointer;
				}
			}
		}
		local.local_aht_state = any_frozen
			? HashAggLocalSinkState::HashAggLocalAdaptiveState::FROZEN
			: HashAggLocalSinkState::HashAggLocalAdaptiveState::BYPASS;
	}
}

void
MaybePromoteFrozenLocalAhtToBypass(ExecCtx &ctx, HashAggLocalSinkState &local)
{
	if (local.local_aht_state != HashAggLocalSinkState::HashAggLocalAdaptiveState::FROZEN ||
		local.frozen_probe_count < 65536u)
		return;
	local.local_aht_state = HashAggLocalSinkState::HashAggLocalAdaptiveState::FROZEN_VERIFIED;
	/* If hit rate on the frozen working set falls below 5% (e.g. clustered/sorted
	 * stream whose warmup keys never recur), drop probe overhead and promote to
	 * pure bypass while keeping the already-accumulated unique local TDC rows. */
	if (local.frozen_hit_count * 20u >= local.frozen_probe_count)
		return;
	local.local_aht_state = HashAggLocalSinkState::HashAggLocalAdaptiveState::BYPASS;
	for (uint32_t p = 0; p < local.partition_count; ++p)
	{
		HashAggPartition &part = local.local_partitions[p];
		part.local_mode = HashAggLocalMode::BYPASS_AHT;
		if (DsaPointerIsValid(part.aht_dp))
		{
			DestroyAht(ctx, part.aht_dp);
			part.aht_dp = InvalidDsaPointer;
		}
	}
}

HashAggBypassBlock *
AcquireBypassBlockForAppend(ExecCtx &ctx,
                            HashAggGlobalSinkState &global,
                            HashAggLocalSinkState &local,
                            uint32_t part_idx)
{
	HashAggPartition &part = local.local_partitions[part_idx];
	if (DsaPointerIsValid(part.bypass_tail_dp))
	{
		auto *tail = static_cast<HashAggBypassBlock *>(
			dsa_get_address(ctx.dsa, part.bypass_tail_dp));
		if (tail != nullptr &&
			pg_atomic_read_u32(&tail->tdc.row_count) < tail->tdc.row_capacity)
			return tail;
	}

	if (local.bypass_slab_base == nullptr ||
		local.bypass_slab_offset + kHashAggBypassBlockBytes > local.bypass_slab_capacity)
	{
		const uint32_t slot = ExecutionPartialSlot(ctx);
		buffer::YaapBufferSharedState *volatile budget = ResolveBufferState(ctx);
		auto flush_and_release_worker_slabs = [&]() {
			for (uint32_t p = 0; p < local.partition_count; ++p)
				FlushBypassPartitionToSpill(ctx, global, local, p);
			ReleaseWorkerBypassSlabs(ctx, global.payload, slot);
			local.bypass_slab_dp = InvalidDsaPointer;
			local.bypass_slab_base = nullptr;
			local.bypass_slab_offset = 0;
			local.bypass_slab_capacity = 0;
			local.bypass_slab_bytes = 0;
		};
		if (budget != nullptr && budget->hard_limit > 0)
		{
			const uint32_t workers = std::max<uint32_t>(1u, global.payload->local_state_slot_count);
			const uint64_t worker_budget = std::max<uint64_t>(
				static_cast<uint64_t>(kHashAggBypassSlabBytes) * 2u,
				(budget->hard_limit / 2u) / workers);
			if (local.bypass_slab_bytes + kHashAggBypassSlabBytes > worker_budget)
				flush_and_release_worker_slabs();
		}
		if (budget != nullptr)
		{
			if (!buffer::YaapBufferTryChargeExternalBytes(budget, kHashAggBypassSlabBytes))
			{
				if (local.bypass_slab_bytes > 0)
					flush_and_release_worker_slabs();
				buffer::YaapBufferChargeExternalBytes(budget, kHashAggBypassSlabBytes,
					"hash aggregate bypass slab");
			}
		}

		volatile dsa_pointer new_slab_dp = InvalidDsaPointer;
		yaap::postgres::InvokePgTryWithCleanup(
			[&]() {
			new_slab_dp = YaapDsaAllocate(ctx.dsa, kHashAggBypassSlabBytes, 0);
					},
			[&]() {
			if (budget != nullptr)
				buffer::YaapBufferReleaseExternalBytes(budget, kHashAggBypassSlabBytes);
					});
		auto *new_slab_base = static_cast<uint8_t *>(dsa_get_address(ctx.dsa, new_slab_dp));
		auto *hdr = reinterpret_cast<HashAggBypassSlabHeader *>(new_slab_base);
		auto *slabs = ResolveLocalBypassSlabs(ctx.dsa, global.payload);
		hdr->next_slab_dp = (slabs != nullptr && slot < global.payload->local_state_slot_count)
			? slabs[slot]
			: InvalidDsaPointer;
		hdr->_pad = 0;
		if (slabs != nullptr && slot < global.payload->local_state_slot_count)
			slabs[slot] = new_slab_dp;
		local.bypass_slab_dp = new_slab_dp;
		local.bypass_slab_base = new_slab_base;
		local.bypass_slab_offset = static_cast<uint32_t>(sizeof(HashAggBypassSlabHeader));
		local.bypass_slab_capacity = kHashAggBypassSlabBytes;
		local.bypass_slab_bytes += kHashAggBypassSlabBytes;
	}

	const uint32_t block_off = local.bypass_slab_offset;
	local.bypass_slab_offset += kHashAggBypassBlockBytes;
	const dsa_pointer block_dp = local.bypass_slab_dp + block_off;
	auto *block = reinterpret_cast<HashAggBypassBlock *>(local.bypass_slab_base + block_off);
	block->next_dp = InvalidDsaPointer;
	block->_pad = 0;
	const uint32_t header_bytes =
		static_cast<uint32_t>(offsetof(HashAggBypassBlock, tdc)) +
		static_cast<uint32_t>(offsetof(TupleDataCollection, rows));
	const uint32_t row_cap = (kHashAggBypassBlockBytes - header_bytes) / local.layout->row_width;
	TupleDataCollectionInit(&block->tdc, row_cap, local.layout->row_width, local.layout_dp, 0);

	if (DsaPointerIsValid(part.bypass_tail_dp))
	{
		auto *prev_tail = static_cast<HashAggBypassBlock *>(
			dsa_get_address(ctx.dsa, part.bypass_tail_dp));
		if (prev_tail != nullptr)
			prev_tail->next_dp = block_dp;
	}
	else
	{
		part.bypass_head_dp = block_dp;
	}
	part.bypass_tail_dp = block_dp;
	return block;
}

static inline void
TightenHashAggTopNBound(pg_atomic_uint64 *global_bound,
                        uint64_t new_w0,
                        uint64_t &cached) noexcept
{
	if (new_w0 >= cached)
		return;
	uint64_t cur = pg_atomic_read_u64(global_bound);
	while (new_w0 < cur)
	{
		if (pg_yaap_atomic_compare_exchange_u64(global_bound, &cur, new_w0))
		{
			cached = new_w0;
			return;
		}
	}
	cached = cur;
}

static inline uint64_t
EncodeHashAggGroupPrefix8(const HashAggTopNFilterSpec &tf,
                          const PipelineChunk &in,
                          uint16_t slot,
                          uint16_t row_idx) noexcept
{
	const bool is_null = in.is_null(slot, row_idx);
	uint64_t raw = 0;
	if (!is_null)
	{
		using yaap::core::PhysicalType;
		switch (tf.storage_phys)
		{
			case PhysicalType::INT8:
				raw = static_cast<uint64_t>(in.get_uint8(slot, row_idx));
				break;
			case PhysicalType::INT16:
				raw = static_cast<uint64_t>(static_cast<uint16_t>(in.get_int16(slot, row_idx)));
				break;
			case PhysicalType::INT32:
				raw = static_cast<uint64_t>(static_cast<uint32_t>(in.get_int32(slot, row_idx)));
				break;
			case PhysicalType::UINT32:
				raw = static_cast<uint64_t>(in.get_uint32(slot, row_idx));
				break;
			case PhysicalType::INT64:
				raw = static_cast<uint64_t>(in.get_int64(slot, row_idx));
				break;
			case PhysicalType::FLOAT32:
			{
				const float fv = in.get_float32(slot, row_idx);
				uint32_t u32 = 0;
				std::memcpy(&u32, &fv, sizeof(u32));
				raw = static_cast<uint64_t>(u32);
				break;
			}
			case PhysicalType::FLOAT64:
			{
				const double dv = in.get_double(slot, row_idx);
				std::memcpy(&raw, &dv, sizeof(raw));
				break;
			}
			default:
				break;
		}
	}
	return PrefixSortPlan::EncodeSingleScalarPrefix8(
		tf.storage_phys,
		tf.asc != 0,
		tf.nulls_first != 0,
		tf.has_null != 0,
		is_null,
		raw);
}

static inline void
PushHeapHashAggTopNPrefix(const HashAggTopNFilterSpec &tf,
                          HashAggGlobalSinkState &global,
                          HashAggLocalSinkState &local,
                          uint64_t w0)
{
	auto &heap = local.topn_distinct_heap;
	if (heap.size() < tf.keep_rows)
	{
		if (heap.empty())
			heap.reserve(tf.keep_rows);
		heap.push_back(w0);
		if (heap.size() == tf.keep_rows)
		{
			std::make_heap(heap.begin(), heap.end());
			TightenHashAggTopNBound(
				&global.payload->topn_bound_w0, heap[0], local.topn_cached_bound);
		}
		return;
	}

	if (w0 >= heap[0])
		return;

	/* Replace max-heap root and sift down in O(log K). */
	heap[0] = w0;
	const size_t n = heap.size();
	size_t pos = 0;
	for (;;)
	{
		const size_t left = 2 * pos + 1;
		if (left >= n)
			break;
		size_t worst = left;
		const size_t right = left + 1;
		if (right < n && heap[right] > heap[left])
			worst = right;
		if (heap[worst] <= heap[pos])
			break;
		std::swap(heap[pos], heap[worst]);
		pos = worst;
	}
	TightenHashAggTopNBound(
		&global.payload->topn_bound_w0, heap[0], local.topn_cached_bound);
}

void
RecordCandidateHashAggTopNKey(const HashAggTopNFilterSpec &tf,
                              HashAggGlobalSinkState &global,
                              HashAggLocalSinkState &local,
                              const PipelineChunk &in,
                              uint16_t slot,
                              uint16_t row_idx)
{
	if (tf.enabled == 0 || tf.keep_rows == 0 || global.payload == nullptr)
		return;

	const uint64_t w0 = EncodeHashAggGroupPrefix8(tf, in, slot, row_idx);
	auto &heap = local.topn_distinct_heap;
	if (heap.size() >= tf.keep_rows && w0 >= heap[0])
		return;

	if (!local.topn_seen_w0_seeded)
	{
		local.topn_seen_w0.reserve(tf.keep_rows);
		for (uint64_t existing_w0 : heap)
			local.topn_seen_w0.insert(existing_w0);
		local.topn_seen_w0_seeded = true;
	}
	if (!local.topn_seen_w0.insert(w0).second)
		return;

	PushHeapHashAggTopNPrefix(tf, global, local, w0);
}

void
RecordInsertedHashAggTopNKey(const HashAggTopNFilterSpec &tf,
                             HashAggGlobalSinkState &global,
                             HashAggLocalSinkState &local,
                             const PipelineChunk &in,
                             uint16_t slot,
                             uint16_t row_idx)
{
	if (tf.enabled == 0 || tf.keep_rows == 0 || global.payload == nullptr)
		return;
	if (!local.topn_can_record)
	{
		RecordCandidateHashAggTopNKey(tf, global, local, in, slot, row_idx);
		return;
	}

	const uint64_t w0 = EncodeHashAggGroupPrefix8(tf, in, slot, row_idx);
	PushHeapHashAggTopNPrefix(tf, global, local, w0);
}

uint16_t
ScreenHashAggChunkByTopNBound(const HashAggTopNFilterSpec &tf,
                              HashAggGlobalSinkState &global,
                              HashAggLocalSinkState &local,
                              PipelineChunk &in)
{
	const uint16_t logical_n = in.logical_count();
	if (logical_n == 0 || tf.enabled == 0 || global.payload == nullptr ||
	    local.layout == nullptr || tf.group_col_idx >= local.layout->column_count)
		return logical_n;

	const uint64_t bound_w0 = pg_atomic_read_u64(&global.payload->topn_bound_w0);
	local.topn_cached_bound = bound_w0;
	if (bound_w0 == UINT64_MAX)
		return logical_n;

	const uint16_t slot = local.layout->columns[tf.group_col_idx].src_col_idx;
	uint16_t kept_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint16_t kept = 0;

	const bool asc = (tf.asc != 0);
	const bool nf = (tf.nulls_first != 0);
	const bool has_null = (tf.has_null != 0);

	if (!in.has_any_dictionary_on_slot(slot) && !in.is_constant(slot))
	{
		const auto *vm = in.try_validity(slot);
		const bool col_has_nulls = (vm != nullptr && !vm->all_valid);
		const uint64_t null_w0 = PrefixSortPlan::EncodeSingleScalarPrefix8(
			tf.storage_phys, asc, nf, has_null, true, 0);
		const bool keep_null = (null_w0 <= bound_w0);
		auto screen_typed = [&](const auto *__restrict data, auto to_raw) {
			if (data == nullptr)
				return false;
			if (!in.has_selection)
			{
				if (!col_has_nulls)
				{
					for (uint16_t r = 0; r < logical_n; ++r)
					{
						if (PrefixSortPlan::EncodeSingleScalarPrefix8(
								tf.storage_phys, asc, nf, has_null, false, to_raw(data[r])) <= bound_w0)
							kept_rows[kept++] = r;
					}
				}
				else
				{
					for (uint16_t r = 0; r < logical_n; ++r)
					{
						const bool keep = vm->row_is_null(r)
							? keep_null
							: (PrefixSortPlan::EncodeSingleScalarPrefix8(
								tf.storage_phys, asc, nf, has_null, false, to_raw(data[r])) <= bound_w0);
						if (keep)
							kept_rows[kept++] = r;
					}
				}
			}
			else
			{
				const uint16_t *__restrict sel = in.sel.data();
				for (uint16_t s = 0; s < logical_n; ++s)
				{
					const uint16_t r = sel[s];
					const bool keep = (col_has_nulls && vm->row_is_null(r))
						? keep_null
						: (PrefixSortPlan::EncodeSingleScalarPrefix8(
							tf.storage_phys, asc, nf, has_null, false, to_raw(data[r])) <= bound_w0);
					if (keep)
						kept_rows[kept++] = r;
				}
			}
			return true;
		};

		using yaap::core::PhysicalType;
		bool handled = false;
		switch (tf.storage_phys)
		{
			case PhysicalType::INT8:
				handled = screen_typed(in.try_uint8_col(slot), [](uint8_t v) { return static_cast<uint64_t>(v); });
				break;
			case PhysicalType::INT16:
				handled = screen_typed(in.try_int16_col(slot), [](int16_t v) { return static_cast<uint64_t>(static_cast<uint16_t>(v)); });
				break;
			case PhysicalType::INT32:
				handled = screen_typed(in.try_int32_col(slot), [](int32_t v) { return static_cast<uint64_t>(static_cast<uint32_t>(v)); });
				break;
			case PhysicalType::UINT32:
				handled = screen_typed(in.try_uint32_col(slot), [](uint32_t v) { return static_cast<uint64_t>(v); });
				break;
			case PhysicalType::INT64:
				handled = screen_typed(in.try_int64_col(slot), [](int64_t v) { return static_cast<uint64_t>(v); });
				break;
			case PhysicalType::FLOAT32:
				handled = screen_typed(in.try_float32_col(slot), [](float fv) {
					uint32_t u32 = 0;
					std::memcpy(&u32, &fv, sizeof(u32));
					return static_cast<uint64_t>(u32);
				});
				break;
			case PhysicalType::FLOAT64:
				handled = screen_typed(in.try_double_col(slot), [](double dv) {
					uint64_t u64 = 0;
					std::memcpy(&u64, &dv, sizeof(u64));
					return u64;
				});
				break;
			default:
				break;
		}
		if (handled)
		{
			if (kept == 0)
				return 0;
			if (kept < logical_n)
				in.set_selection(kept_rows, kept);
			return kept;
		}
	}

	for (uint16_t s = 0; s < logical_n; ++s)
	{
		const uint16_t r = in.physical_row(s);
		if (EncodeHashAggGroupPrefix8(tf, in, slot, r) <= bound_w0)
			kept_rows[kept++] = r;
	}
	if (kept == 0)
		return 0;
	if (kept < logical_n)
		in.set_selection(kept_rows, kept);
	return kept;
}

}  // namespace pg_yaap::pipeline::hash_agg_detail
