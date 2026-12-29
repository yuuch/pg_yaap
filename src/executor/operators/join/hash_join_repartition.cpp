#include "operators/join/hash_join_repartition.hpp"

#include "row_store/row_copy.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "vector/pipeline_chunk.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap::pipeline::hash_join_hybrid {

namespace {

uint32_t
RepartitionSubBucket(uint64_t hash, uint32_t depth) noexcept
{
	uint64_t x = hash ^ (static_cast<uint64_t>(depth) * UINT64_C(0x9e3779b97f4a7c15));
	x ^= x >> 30;
	x *= UINT64_C(0xbf58476d1ce4e5b9);
	x ^= x >> 27;
	x *= UINT64_C(0x94d049bb133111eb);
	x ^= x >> 31;
	return static_cast<uint32_t>(x) & (kRepartitionFanout - 1u);
}

inline void
CopyRepartitionRow(const TupleDataLayout *layout,
                   const TupleDataCollection *src_tdc,
                   const uint8_t *src_row,
                   TupleDataCollection *dst_tdc,
                   uint8_t *dst_row)
{
	CopyRowWithHeap(layout, src_tdc, src_row, dst_tdc, dst_row, "hash join repartition row copy");
}

}  // namespace

void
RetireSegmentChain(ExecCtx &ctx, dsa_pointer arena_dp, dsa_pointer first_dp)
{
	for (dsa_pointer dp = first_dp; DsaPointerIsValid(dp);) {
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
		const dsa_pointer next = segment->chain_next_dp;
		const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id, segment->generation};
		RetireHybridSegment(ctx, arena_dp, handle);
		dp = next;
	}
}

void
RetireSubPartitionBuild(ExecCtx &ctx,
                        HashJoinSharedPayload *build,
                        dsa_pointer key_first_dp,
                        dsa_pointer row_first_dp)
{
	if (DsaPointerIsValid(key_first_dp))
		RetireSegmentChain(ctx, build->segment_arena_dp, key_first_dp);
	if (DsaPointerIsValid(row_first_dp) && row_first_dp != key_first_dp)
		RetireSegmentChain(ctx, build->segment_arena_dp, row_first_dp);
}

BatchPlan
DescribeSubPartitionBatch(ExecCtx &ctx,
                          ExecHashJoin &join,
                          HashJoinSharedPayload *build,
                          const SubPartitionItem &item)
{
	BatchPlan plan;
	const uint32_t part = item.root_part;
	plan.rows = item.build_rows;
	if (plan.rows > UINT32_MAX / 2u) {
		plan.directory_bytes = UINT64_MAX;
		return plan;
	}
	uint64_t buckets = 16;
	while (buckets < plan.rows * 2u)
		buckets <<= 1;
	if (buckets > UINT32_MAX) {
		plan.directory_bytes = UINT64_MAX;
		return plan;
	}
	plan.offsets[part] = 0;
	plan.bucket_offsets[part] = 0;
	plan.bucket_masks[part] = static_cast<uint32_t>(buckets - 1u);
	plan.capacity = static_cast<uint32_t>(buckets);
	auto scan_chain = [&](dsa_pointer first_dp) {
		for (dsa_pointer dp = first_dp; DsaPointerIsValid(dp);) {
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
			++plan.segments;
			plan.segment_bytes += segment->capacity;
			plan.map_count = std::max(plan.map_count, segment->segment_id + 1);
			dp = segment->chain_next_dp;
		}
	};
	if (DsaPointerIsValid(item.build_key_first_dp))
		scan_chain(item.build_key_first_dp);
	if (!build->build_rows_use_keys && DsaPointerIsValid(item.build_row_first_dp) &&
		item.build_row_first_dp != item.build_key_first_dp)
		scan_chain(item.build_row_first_dp);
	const uint64_t entries = std::max<uint64_t>(1, plan.rows);
	if (HashJoinTracksBuildMatches(join.join_mode()))
		plan.matched_word_count = static_cast<uint32_t>((entries + 31u) / 32u);
	const uint64_t hash_table_bytes = static_cast<uint64_t>(plan.capacity) * sizeof(pg_atomic_uint32);
	const uint64_t hash_links_bytes = entries * sizeof(uint32_t);
	const uint64_t hash_salts_bytes = entries * sizeof(uint16_t);
	const uint64_t row_refs_bytes = entries * sizeof(HashJoinBatchRowRef);
	const uint64_t matched_bytes = static_cast<uint64_t>(plan.matched_word_count) * sizeof(pg_atomic_uint32);
	const uint64_t segments_bytes = static_cast<uint64_t>(plan.segments) * sizeof(HashJoinBatchSegment);
	const uint64_t map_bytes = static_cast<uint64_t>(plan.map_count) * sizeof(uint32_t);
	if (hash_table_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
		hash_links_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
		hash_salts_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
		row_refs_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
		matched_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
		segments_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
		map_bytes > kYaapMaxSafeDsaSingleAllocBytes) {
		plan.directory_bytes = UINT64_MAX;
		return plan;
	}
	plan.directory_bytes =
		YaapDsaSafeAllocBytes(sizeof(HashJoinBatch)) +
		YaapDsaSafeAllocBytes(static_cast<size_t>(hash_table_bytes)) +
		YaapDsaSafeAllocBytes(static_cast<size_t>(hash_links_bytes)) +
		YaapDsaSafeAllocBytes(static_cast<size_t>(hash_salts_bytes)) +
		(build->build_rows_use_keys ? 1u : 2u) *
			YaapDsaSafeAllocBytes(static_cast<size_t>(row_refs_bytes)) +
		YaapDsaSafeAllocBytes(static_cast<size_t>(matched_bytes)) +
		YaapDsaSafeAllocBytes(static_cast<size_t>(segments_bytes)) +
		YaapDsaSafeAllocBytes(static_cast<size_t>(map_bytes));
	return plan;
}

dsa_pointer
CreateSubPartitionBatch(ExecCtx &ctx,
                        ExecHashJoin &join,
                        HashJoinSharedPayload *build,
                        ProbePayload *p,
                        const SubPartitionItem &item)
{
	const uint32_t part = item.root_part;
	const uint64_t mask = UINT64_C(1) << part;
	const auto plan = DescribeSubPartitionBatch(ctx, join, build, item);
	if (plan.directory_bytes == UINT64_MAX)
		YAAP_ERROR("pg_yaap: sub-partition batch hash table exceeds row-index range");
	ChargeBatchDirectory(ctx, join, plan.directory_bytes);
	dsa_pointer dp = InvalidDsaPointer;
	try {
		dp = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(ctx.dsa, sizeof(HashJoinBatch));
		});
	} catch (...) {
		buffer::YaapBufferReleaseExternalBytes(Budget(ctx), plan.directory_bytes);
		throw;
	}
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, dp));
	batch->partition_mask = mask;
	batch->charged_bytes = plan.directory_bytes;
	batch->row_count = static_cast<uint32_t>(plan.rows);
	batch->hash_capacity = plan.capacity;
	batch->segment_count = plan.segments;
	batch->segment_map_count = plan.map_count;
	batch->batch_kind = HashJoinBatchKind::SUB_PARTITION;
	batch->sub_build_key_first_dp = item.build_key_first_dp;
	batch->sub_build_row_first_dp = build->build_rows_use_keys
		? item.build_key_first_dp
		: item.build_row_first_dp;
	try {
		auto alloc_dsa = [&](size_t sz) -> dsa_pointer {
			return yaap::postgres::InvokePgKernelCall([&]() {
				return YaapDsaAllocate(ctx.dsa, sz);
			});
		};
		if (plan.matched_word_count > 0) {
			batch->matched_bitmap_dp = alloc_dsa(
				static_cast<size_t>(plan.matched_word_count) * sizeof(pg_atomic_uint32));
			auto *matched_words = static_cast<pg_atomic_uint32 *>(
				dsa_get_address(ctx.dsa, batch->matched_bitmap_dp));
			for (uint32_t i = 0; i < plan.matched_word_count; ++i)
				pg_atomic_init_u32(&matched_words[i], 0);
		}
		std::memcpy(batch->partition_offsets, plan.offsets, sizeof(plan.offsets));
		std::memcpy(batch->bucket_offsets, plan.bucket_offsets, sizeof(plan.bucket_offsets));
		std::memcpy(batch->bucket_masks, plan.bucket_masks, sizeof(plan.bucket_masks));
		pg_atomic_init_u32(&batch->next_pin, 0);
		pg_atomic_init_u32(&batch->next_partition, 0);
		pg_atomic_init_u32(&batch->unmatched_cursor, 0);
		pg_atomic_init_u32(&batch->matched_build_rows, 0);
		const size_t entries = std::max<uint32_t>(1, batch->row_count);
		batch->hash_table_dp = alloc_dsa(
			static_cast<size_t>(plan.capacity) * sizeof(pg_atomic_uint32));
		batch->hash_links_dp = alloc_dsa(entries * sizeof(uint32_t));
		batch->hash_salts_dp = alloc_dsa(entries * sizeof(uint16_t));
		batch->key_refs_dp = alloc_dsa(entries * sizeof(HashJoinBatchRowRef));
		batch->row_refs_dp = build->build_rows_use_keys
			? batch->key_refs_dp
			: alloc_dsa(entries * sizeof(HashJoinBatchRowRef));
		if (plan.segments)
			batch->segments_dp = alloc_dsa(
				static_cast<size_t>(plan.segments) * sizeof(HashJoinBatchSegment));
		if (plan.map_count)
			batch->segment_map_dp = alloc_dsa(
				static_cast<size_t>(plan.map_count) * sizeof(uint32_t));
		auto *heads = static_cast<pg_atomic_uint32 *>(dsa_get_address(ctx.dsa, batch->hash_table_dp));
		for (uint32_t i = 0; i < plan.capacity; ++i)
			pg_atomic_init_u32(&heads[i], UINT32_MAX);
		auto *segments = plan.segments
			? static_cast<HashJoinBatchSegment *>(dsa_get_address(ctx.dsa, batch->segments_dp))
			: nullptr;
		auto *map = plan.map_count
			? static_cast<uint32_t *>(dsa_get_address(ctx.dsa, batch->segment_map_dp))
			: nullptr;
		if (map)
			std::memset(map, 0xFF, static_cast<size_t>(plan.map_count) * sizeof(uint32_t));
		uint32_t index = 0;
		auto add_chain = [&](dsa_pointer first_dp) {
			for (dsa_pointer sdp = first_dp; DsaPointerIsValid(sdp);) {
				auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, sdp));
				if (index >= plan.segments || segment->segment_id >= plan.map_count ||
					map[segment->segment_id] != UINT32_MAX)
					YAAP_ERROR("pg_yaap: invalid or duplicate sub-partition batch segment");
				segments[index] = HashJoinBatchSegment{
					segment->self_dp,
					InvalidDsaPointer,
					segment->arena_id,
					segment->segment_id,
					segment->generation,
					segment->capacity
				};
				map[segment->segment_id] = index++;
				sdp = segment->chain_next_dp;
			}
		};
		if (DsaPointerIsValid(item.build_key_first_dp))
			add_chain(item.build_key_first_dp);
		if (!build->build_rows_use_keys && DsaPointerIsValid(item.build_row_first_dp) &&
			item.build_row_first_dp != item.build_key_first_dp)
			add_chain(item.build_row_first_dp);
		if (index != plan.segments)
			YAAP_ERROR("pg_yaap: sub-partition batch segment count changed");
		ValidateHashJoinBatch(batch);
	} catch (...) {
		DestroyBatch(ctx, build->segment_arena_dp, dp);
		throw;
	}

	/* Distribute the sub-partition's probe segments round-robin across p->slots
	 * so all workers can probe the sub-partition in parallel. */
	auto *chains = Chains(ctx, p);
	for (uint32_t s = 0; s < p->slots; ++s)
		chains[s * p->partitions + part] = ProbeChain{InvalidDsaPointer, 0};
	uint32_t rr = 0;
	for (dsa_pointer pdp = item.probe_first_dp; DsaPointerIsValid(pdp);) {
		auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, pdp));
		const dsa_pointer next = seg->chain_next_dp;
		auto &dst_chain = chains[rr * p->partitions + part];
		seg->chain_next_dp = dst_chain.first;
		dst_chain.first = pdp;
		dst_chain.rows += 1;
		rr = (rr + 1u) % p->slots;
		pdp = next;
	}
	auto *pairs = Pairs(ctx, p);
	pairs[part] = ProbePair{0, 0, 0, item.probe_rows};
	return dp;
}

void
ReleaseActiveSkewWindow(ExecCtx &ctx,
                        HashJoinSharedPayload *build,
                        ProbePayload *p,
                        bool retire_remaining)
{
	if (!IsSkewWindowActive(p))
		return;
	if (retire_remaining && build != nullptr) {
		auto *chunks = static_cast<SkewBuildChunkDesc *>(dsa_get_address(ctx.dsa, p->skew_chunks_dp));
		for (uint32_t i = p->skew_chunk_idx; i < p->skew_chunk_count; ++i)
			RetireSubPartitionBuild(ctx, build, chunks[i].build_key_first_dp, chunks[i].build_row_first_dp);
	}
	if (retire_remaining && DsaPointerIsValid(p->skew_saved_chains_dp) && DsaPointerIsValid(p->arena_dp)) {
		auto *saved = static_cast<ProbeChain *>(dsa_get_address(ctx.dsa, p->skew_saved_chains_dp));
		auto *chains = DsaPointerIsValid(p->chains_dp) ? Chains(ctx, p) : nullptr;
		for (uint32_t s = 0; s < p->slots; ++s) {
			if (DsaPointerIsValid(saved[s].first)) {
				if (chains != nullptr && p->skew_root_part < p->partitions) {
					chains[s * p->partitions + p->skew_root_part] = ProbeChain{InvalidDsaPointer, 0};
				}
				RetireSegmentChain(ctx, p->arena_dp, saved[s].first);
				saved[s] = ProbeChain{InvalidDsaPointer, 0};
			}
		}
	}
	auto free_dp = [&](dsa_pointer &dp_ref) {
		if (DsaPointerIsValid(dp_ref)) {
			const dsa_pointer cur = dp_ref;
			dp_ref = InvalidDsaPointer;
			yaap::postgres::InvokePgKernelCall([&]() { dsa_free(ctx.dsa, cur); });
		}
	};
	free_dp(p->skew_chunks_dp);
	free_dp(p->skew_saved_chains_dp);
	free_dp(p->skew_saved_base_ords_dp);
	free_dp(p->skew_probe_state_dp);
	if (p->skew_state_charged_bytes != 0) {
		buffer::YaapBufferReleaseExternalBytes(Budget(ctx), p->skew_state_charged_bytes);
		p->skew_state_charged_bytes = 0;
	}
	p->skew_probe_state_words = 0;
	p->skew_chunk_idx = 0;
	p->skew_chunk_count = 0;
	p->skew_probe_rows = 0;
}

void
StartSkewedSubPartitionChunks(ExecCtx &ctx,
                              ExecHashJoin &join,
                              HashJoinSharedPayload *build,
                              ProbePayload *p,
                              const SubPartitionItem &item,
                              uint64_t hard_avail)
{
	const TupleDataLayout *build_key_layout = join.right_key_layout();
	const TupleDataLayout *build_row_layout = join.right_payload_layout();
	const auto *probe_layout = static_cast<const TupleDataLayout *>(
		dsa_get_address(ctx.dsa, p->layout_dp));
	const auto *build_arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, build->segment_arena_dp);
	const auto *probe_arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, p->arena_dp);

	buffer::YaapSpillStore spill(ctx.mcxt);
	spill.AttachSharedFileSet(&ctx.control->spill_fileset);

	auto alloc_dsa = [&](size_t sz) -> dsa_pointer {
		return yaap::postgres::InvokePgKernelCall([&]() {
			return YaapDsaAllocate(ctx.dsa, sz);
		});
	};

	auto compute_segment_rows = [](const TupleDataLayout *layout, uint32_t seg_size) -> uint32_t {
		uint32_t rows = 1u;
		buffer::YaapSegmentedTdcComputeDefaultGeometry(
			layout, seg_size, 8192u, /*fill_slack_heap=*/false, &rows, nullptr);
		return rows;
	};

	const uint32_t build_key_seg_rows = compute_segment_rows(build_key_layout, build_arena->segment_size);
	const uint32_t build_row_seg_rows = build->build_rows_use_keys
		? build_key_seg_rows
		: compute_segment_rows(build_row_layout, build_arena->segment_size);
	const uint32_t probe_seg_rows = compute_segment_rows(probe_layout, probe_arena->segment_size);

	bool probe_distributed = false;
	bool build_readers_started = false;
	PgVector<SkewBuildChunkDesc> chunks{
		PgMemoryContextAllocator<SkewBuildChunkDesc>(ctx.mcxt)};
	buffer::YaapSegmentedTdc cur_kw{}, cur_rw{};
	uint32_t cur_rows = 0;
	uint64_t cur_build_seg_bytes = 0;

	struct StreamingChainReader {
		dsa_pointer next_dp = InvalidDsaPointer;
		buffer::YaapSharedSegmentReadLease lease;
		const TupleDataCollection *tdc = nullptr;
		uint32_t row = 0;
		uint32_t count = 0;
	};
	StreamingChainReader kr, rr_reader;

	try {
		/* Distribute probe segments across p->slots once and compute upper-bound
		 * disjoint ordinal bases per slot without reloading spilled segments. */
		p->skew_saved_chains_dp = alloc_dsa(sizeof(ProbeChain) * p->slots);
		p->skew_saved_base_ords_dp = alloc_dsa(sizeof(uint64_t) * p->slots);
		auto *saved_chains = static_cast<ProbeChain *>(dsa_get_address(ctx.dsa, p->skew_saved_chains_dp));
		auto *saved_ords = static_cast<uint64_t *>(dsa_get_address(ctx.dsa, p->skew_saved_base_ords_dp));
		for (uint32_t s = 0; s < p->slots; ++s) {
			saved_chains[s] = ProbeChain{InvalidDsaPointer, 0};
			saved_ords[s] = 0;
		}
		uint32_t rr = 0;
		for (dsa_pointer pdp = item.probe_first_dp; DsaPointerIsValid(pdp);) {
			auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, pdp));
			const dsa_pointer next = seg->chain_next_dp;
			auto &dst_chain = saved_chains[rr];
			seg->chain_next_dp = dst_chain.first;
			dst_chain.first = pdp;
			dst_chain.rows += 1;
			rr = (rr + 1u) % p->slots;
			pdp = next;
		}
		probe_distributed = true;
		uint64_t total_ord_cap = 0;
		for (uint32_t s = 0; s < p->slots; ++s) {
			saved_ords[s] = total_ord_cap;
			total_ord_cap += saved_chains[s].rows * static_cast<uint64_t>(probe_seg_rows);
		}

		const HashJoinMatchMode mode = join.join_mode();
		const bool needs_probe_state =
			mode == HashJoinMatchMode::LEFT ||
			mode == HashJoinMatchMode::FULL ||
			mode == HashJoinMatchMode::SEMI ||
			mode == HashJoinMatchMode::ANTI ||
			mode == HashJoinMatchMode::SINGLE ||
			mode == HashJoinMatchMode::MARK ||
			mode == HashJoinMatchMode::MARK_FILTER_NOT;

		const uint64_t probe_state_words = (needs_probe_state && total_ord_cap > 0)
			? ((total_ord_cap + 15u) / 16u)
			: 0;
		const uint64_t probe_state_bytes = probe_state_words * sizeof(pg_atomic_uint32);
		const uint64_t active_probe_window =
			static_cast<uint64_t>(p->slots) * probe_arena->segment_size + probe_state_bytes;
		const uint64_t min_chunk_budget =
			static_cast<uint64_t>(build->build_rows_use_keys ? 1u : 2u) * build_arena->segment_size +
			256u * 1024u;
		const uint64_t usable_avail = (hard_avail > active_probe_window)
			? ((hard_avail - active_probe_window) * 3u / 4u)
			: (hard_avail / 2u);
		const uint64_t chunk_budget = std::max<uint64_t>(min_chunk_budget, usable_avail);

		auto seal_and_spill_writer = [&](buffer::YaapSegmentedTdc &writer) {
			(void) buffer::YaapSegmentedTdcSealAndSpillActive(
				ctx.dsa, Budget(ctx), &writer, &ctx.control->spill_fileset, ctx.mcxt,
				"probe partition", /*force_spill=*/true, &spill, /*strict_spill_error=*/true);
		};

		auto append_one = [&](buffer::YaapSegmentedTdc &w, dsa_pointer layout_dp,
		                      const TupleDataLayout *layout, uint32_t seg_rows,
		                      uint32_t heap, const char *label,
		                      uint64_t &io_seg_bytes,
		                      TupleDataCollection **out_tdc, uint8_t **out_row) {
			if (!DsaPointerIsValid(w.arena_dp)) {
				buffer::YaapSegmentedTdcInit(&w, build->segment_arena_dp, layout_dp, ExecutionTaskSlot(ctx),
					layout->row_width, seg_rows,
					TupleDataCollectionDefaultHeapCapacity(layout, seg_rows),
					build->owner_tag, label);
			}
			const uint32_t prev_seg_count = w.segment_count;
			buffer::YaapSegmentedTdcSpillRetryOptions opts{};
			opts.spill_fileset = ctx.control != nullptr ? &ctx.control->spill_fileset : nullptr;
			opts.mcxt = ctx.mcxt;
			opts.file_prefix_tag = "probe partition";
			opts.shared_spill = &spill;
			opts.rotate_policy = buffer::YaapSegmentedTdcRotatePolicy::SINGLE_FORCE;
			opts.strict_rotate_spill = true;
			opts.arena_evict_bytes = 0;
			opts.oom_err_msg = "hash join skew chunk writer ran out of memory";
			opts.on_oom_reclaim = [&]() {
				while (join.EvictUnusedBuildSegment(ctx, buffer::YaapSegmentHandle{})) {}
				if (ctx.control != nullptr && DsaPointerIsValid(p->arena_dp)) {
					while (yaap::postgres::InvokePgKernelCall([&]() {
						return buffer::YaapSharedSegmentArenaEvictPublished(
							ctx.dsa, Budget(ctx), p->arena_dp,
							&ctx.control->spill_fileset, ctx.mcxt, 1u);
					}) > 0) {}
				}
			};
			buffer::YaapSegmentedTdcAppendWithSpillRetry(
				ctx.dsa, Budget(ctx), &w, heap, opts, nullptr, out_tdc, out_row);
			if (w.segment_count > prev_seg_count && w.active.IsValid()) {
				auto *aseg = buffer::YaapSharedSegmentResolve(ctx.dsa, w.arena_dp, w.active);
				io_seg_bytes += (aseg != nullptr ? aseg->capacity : build_arena->segment_size) +
					sizeof(HashJoinBatchSegment);
			}
		};

		auto advance_reader = [&](StreamingChainReader &r) -> bool {
			while (r.row == r.count) {
				if (r.lease.IsValid()) {
					const auto handle = r.lease.handle;
					buffer::YaapSharedSegmentReleaseRead(ctx.dsa, build->segment_arena_dp, &r.lease);
					RetireHybridSegment(ctx, build->segment_arena_dp, handle);
					r.tdc = nullptr;
				}
				if (!DsaPointerIsValid(r.next_dp))
					return false;
				auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, r.next_dp));
				r.next_dp = seg->chain_next_dp;
				AcquireHybridSegment(ctx, join, build->segment_arena_dp, seg, spill, &r.lease, p->arena_dp);
				r.tdc = static_cast<const TupleDataCollection *>(r.lease.data);
				r.count = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&r.tdc->row_count));
				r.row = 0;
			}
			return true;
		};
		auto close_reader = [&](StreamingChainReader &r) {
			if (r.lease.IsValid()) {
				const auto handle = r.lease.handle;
				buffer::YaapSharedSegmentReleaseRead(ctx.dsa, build->segment_arena_dp, &r.lease);
				RetireHybridSegment(ctx, build->segment_arena_dp, handle);
				r.tdc = nullptr;
			}
		};

		const uint64_t per_row_dir_bytes =
			sizeof(uint32_t) + sizeof(uint16_t) +
			(build->build_rows_use_keys ? 1u : 2u) * sizeof(HashJoinBatchRowRef) + 1u;

		auto flush_chunk = [&]() {
			if (cur_rows == 0)
				return;
			seal_and_spill_writer(cur_kw);
			const dsa_pointer kfirst = buffer::YaapSegmentedTdcFirstDescDp(ctx.dsa, cur_kw);
			dsa_pointer rfirst = kfirst;
			if (!build->build_rows_use_keys) {
				seal_and_spill_writer(cur_rw);
				rfirst = buffer::YaapSegmentedTdcFirstDescDp(ctx.dsa, cur_rw);
			}
			chunks.push_back(SkewBuildChunkDesc{kfirst, rfirst, cur_rows, 0});
			cur_kw = buffer::YaapSegmentedTdc{};
			cur_rw = buffer::YaapSegmentedTdc{};
			cur_rows = 0;
			cur_build_seg_bytes = 0;
		};

		kr.next_dp = item.build_key_first_dp;
		if (!build->build_rows_use_keys)
			rr_reader.next_dp = item.build_row_first_dp;
		build_readers_started = true;

		uint32_t checks = 0;
		while (advance_reader(kr)) {
			if ((checks++ & 1023u) == 0)
				yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
			const uint8_t *krow = TupleDataCollectionGetRowConst(kr.tdc, kr.row++);
			const uint8_t *prow = nullptr;
			if (!build->build_rows_use_keys) {
				if (!advance_reader(rr_reader))
					YAAP_ERROR("pg_yaap: skew chunking build payload chain ended early");
				prow = TupleDataCollectionGetRowConst(rr_reader.tdc, rr_reader.row++);
			}
			const uint32_t kheap = TupleDataCollectionRequiredHeapBytesForRow(build_key_layout, kr.tdc, krow);
			const uint32_t rheap = (!build->build_rows_use_keys && prow != nullptr)
				? TupleDataCollectionRequiredHeapBytesForRow(build_row_layout, rr_reader.tdc, prow)
				: 0u;
			if (cur_rows > 0) {
				uint64_t buckets = 16;
				while (buckets < static_cast<uint64_t>(cur_rows + 1u) * 2u)
					buckets <<= 1;
				const uint64_t next_row_upper = static_cast<uint64_t>(kheap) +
					static_cast<uint64_t>(rheap) +
					static_cast<uint64_t>(build_arena->next_segment_id + 2u) * sizeof(uint32_t);
				const uint64_t est_bytes = cur_build_seg_bytes + next_row_upper +
					buckets * sizeof(pg_atomic_uint32) +
					static_cast<uint64_t>(cur_rows + 1u) * per_row_dir_bytes;
				if (est_bytes > chunk_budget || cur_rows >= 262144u)
					flush_chunk();
			}
			TupleDataCollection *dst_ktdc = nullptr;
			uint8_t *dst_krow = nullptr;
			append_one(cur_kw, join.right_key_layout_dp(), build_key_layout, build_key_seg_rows,
				kheap, "hash join skew chunk build keys", cur_build_seg_bytes, &dst_ktdc, &dst_krow);
			CopyRepartitionRow(build_key_layout, kr.tdc, krow, dst_ktdc, dst_krow);
			if (!build->build_rows_use_keys) {
				TupleDataCollection *dst_rtdc = nullptr;
				uint8_t *dst_rrow = nullptr;
				append_one(cur_rw, join.right_payload_layout_dp(), build_row_layout, build_row_seg_rows,
					rheap, "hash join skew chunk build rows", cur_build_seg_bytes, &dst_rtdc, &dst_rrow);
				CopyRepartitionRow(build_row_layout, rr_reader.tdc, prow, dst_rtdc, dst_rrow);
			}
			++cur_rows;
		}
		close_reader(kr);
		if (!build->build_rows_use_keys)
			close_reader(rr_reader);
		flush_chunk();

		if (chunks.empty())
			chunks.push_back(SkewBuildChunkDesc{InvalidDsaPointer, InvalidDsaPointer, 0, 0});

		p->skew_chunks_dp = alloc_dsa(chunks.size() * sizeof(SkewBuildChunkDesc));
		std::memcpy(dsa_get_address(ctx.dsa, p->skew_chunks_dp),
			chunks.data(), chunks.size() * sizeof(SkewBuildChunkDesc));
		p->skew_chunk_idx = 0;
		p->skew_root_part = item.root_part;
		p->skew_probe_rows = item.probe_rows;
		p->skew_chunk_count = static_cast<uint32_t>(chunks.size());

		if (probe_state_words > 0 && p->skew_chunk_count > 1) {
			if (!buffer::YaapBufferTryChargeExternalBytes(Budget(ctx), probe_state_bytes)) {
				while (join.EvictUnusedBuildSegment(ctx, buffer::YaapSegmentHandle{})) {}
				if (ctx.control != nullptr && DsaPointerIsValid(p->arena_dp)) {
					while (yaap::postgres::InvokePgKernelCall([&]() {
						return buffer::YaapSharedSegmentArenaEvictPublished(
							ctx.dsa, Budget(ctx), p->arena_dp,
							&ctx.control->spill_fileset, ctx.mcxt, 1u);
					}) > 0) {}
				}
				yaap::postgres::InvokePgKernelCall([&]() {
					RuntimeAcquireExternalBytes(ctx, probe_state_bytes, "hash join skew probe match bitmap");
				});
			}
			p->skew_state_charged_bytes = probe_state_bytes;
			p->skew_probe_state_dp = alloc_dsa(probe_state_bytes);
			p->skew_probe_state_words = probe_state_words;
			auto *words = static_cast<pg_atomic_uint32 *>(dsa_get_address(ctx.dsa, p->skew_probe_state_dp));
			for (uint64_t i = 0; i < probe_state_words; ++i)
				pg_atomic_init_u32(&words[i], 0);
		} else {
			p->skew_probe_state_dp = InvalidDsaPointer;
			p->skew_probe_state_words = 0;
			p->skew_state_charged_bytes = 0;
		}
	} catch (...) {
		yaap::postgres::InvokePgCleanupNoThrow([&]() {
			if (kr.lease.IsValid()) {
				const auto handle = kr.lease.handle;
				buffer::YaapSharedSegmentReleaseRead(ctx.dsa, build->segment_arena_dp, &kr.lease);
				RetireHybridSegment(ctx, build->segment_arena_dp, handle);
			}
			if (rr_reader.lease.IsValid()) {
				const auto handle = rr_reader.lease.handle;
				buffer::YaapSharedSegmentReleaseRead(ctx.dsa, build->segment_arena_dp, &rr_reader.lease);
				RetireHybridSegment(ctx, build->segment_arena_dp, handle);
			}
			if (build_readers_started) {
				if (DsaPointerIsValid(kr.next_dp))
					RetireSegmentChain(ctx, build->segment_arena_dp, kr.next_dp);
				if (!build->build_rows_use_keys && DsaPointerIsValid(rr_reader.next_dp) &&
					rr_reader.next_dp != kr.next_dp)
					RetireSegmentChain(ctx, build->segment_arena_dp, rr_reader.next_dp);
			} else {
				RetireSubPartitionBuild(ctx, build, item.build_key_first_dp, item.build_row_first_dp);
			}
			if (DsaPointerIsValid(cur_kw.arena_dp))
				buffer::YaapSegmentedTdcDestroyNoThrow(ctx.dsa, Budget(ctx), &cur_kw);
			if (!build->build_rows_use_keys && DsaPointerIsValid(cur_rw.arena_dp))
				buffer::YaapSegmentedTdcDestroyNoThrow(ctx.dsa, Budget(ctx), &cur_rw);
			if (!DsaPointerIsValid(p->skew_chunks_dp)) {
				for (const auto &c : chunks)
					RetireSubPartitionBuild(ctx, build, c.build_key_first_dp, c.build_row_first_dp);
			}
			if (!probe_distributed && DsaPointerIsValid(item.probe_first_dp) && DsaPointerIsValid(p->arena_dp))
				RetireSegmentChain(ctx, p->arena_dp, item.probe_first_dp);
			if (IsSkewWindowActive(p)) {
				ReleaseActiveSkewWindow(ctx, build, p, true);
			} else {
				if (probe_distributed && DsaPointerIsValid(p->skew_saved_chains_dp) && DsaPointerIsValid(p->arena_dp)) {
					auto *saved = static_cast<ProbeChain *>(dsa_get_address(ctx.dsa, p->skew_saved_chains_dp));
					for (uint32_t s = 0; s < p->slots; ++s) {
						if (DsaPointerIsValid(saved[s].first)) {
							RetireSegmentChain(ctx, p->arena_dp, saved[s].first);
							saved[s] = ProbeChain{InvalidDsaPointer, 0};
						}
					}
				}
				auto free_dp = [&](dsa_pointer &dp_ref) {
					if (DsaPointerIsValid(dp_ref)) {
						const dsa_pointer cur = dp_ref;
						dp_ref = InvalidDsaPointer;
						dsa_free(ctx.dsa, cur);
					}
				};
				free_dp(p->skew_chunks_dp);
				free_dp(p->skew_saved_chains_dp);
				free_dp(p->skew_saved_base_ords_dp);
				free_dp(p->skew_probe_state_dp);
				if (p->skew_state_charged_bytes != 0) {
					buffer::YaapBufferReleaseExternalBytes(Budget(ctx), p->skew_state_charged_bytes);
					p->skew_state_charged_bytes = 0;
				}
				p->skew_probe_state_words = 0;
				p->skew_chunk_idx = 0;
				p->skew_chunk_count = 0;
				p->skew_probe_rows = 0;
			}
		});
		throw;
	}
	Assert(DsaPointerIsValid(p->skew_chunks_dp));
	yaap::postgres::InvokePgKernelCall([&]() {
		elog(DEBUG1,
			 "pg_yaap: hash join chunked skewed build part=%u total_build_rows=%u -> %u bounded windows",
			 item.root_part, item.build_rows, p->skew_chunk_count);
	});
}

dsa_pointer
CreateSkewChunkBatch(ExecCtx &ctx,
                     ExecHashJoin &join,
                     HashJoinSharedPayload *build,
                     ProbePayload *p)
{
	Assert(IsSkewWindowActive(p) && p->skew_chunk_idx < p->skew_chunk_count);
	const uint32_t idx = p->skew_chunk_idx++;
	const bool is_final = (p->skew_chunk_idx >= p->skew_chunk_count);
	const auto *chunks = static_cast<const SkewBuildChunkDesc *>(
		dsa_get_address(ctx.dsa, p->skew_chunks_dp));
	const SkewBuildChunkDesc desc = chunks[idx];

	SubPartitionItem chunk_item{
		p->skew_root_part,
		0,
		desc.build_rows,
		1,
		p->skew_probe_rows,
		desc.build_key_first_dp,
		desc.build_row_first_dp,
		InvalidDsaPointer
	};
	const dsa_pointer dp = CreateSubPartitionBatch(ctx, join, build, p, chunk_item);
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, dp));
	batch->batch_kind = (p->skew_chunk_count <= 1)
		? HashJoinBatchKind::SUB_PARTITION
		: (is_final ? HashJoinBatchKind::SKEW_FINAL : HashJoinBatchKind::SKEW_INTERMEDIATE);
	batch->skew_probe_state_dp = (p->skew_chunk_count > 1) ? p->skew_probe_state_dp : InvalidDsaPointer;
	batch->skew_probe_state_words = (p->skew_chunk_count > 1) ? p->skew_probe_state_words : 0;
	ValidateHashJoinBatch(batch);

	auto *chains = Chains(ctx, p);
	auto *saved_chains = static_cast<ProbeChain *>(dsa_get_address(ctx.dsa, p->skew_saved_chains_dp));
	for (uint32_t s = 0; s < p->slots; ++s) {
		chains[s * p->partitions + p->skew_root_part] = saved_chains[s];
		if (is_final)
			saved_chains[s] = ProbeChain{InvalidDsaPointer, 0};
	}
	return dp;
}

void
RepartitionAndPushSubItems(ExecCtx &ctx,
                           ExecHashJoin &join,
                           HashJoinSharedPayload *build,
                           ProbePayload *p,
                           uint32_t root_part,
                           uint32_t new_depth,
                           bool from_top_level,
                           const SubPartitionItem *parent_item)
{
	if (p->sub_stack_size + kRepartitionFanout > kMaxSubPartitionStack)
		YAAP_ERROR("pg_yaap: hash join recursive repartition stack overflow");

	const TupleDataLayout *build_key_layout = join.right_key_layout();
	const TupleDataLayout *build_row_layout = join.right_payload_layout();
	const auto *probe_layout = static_cast<const TupleDataLayout *>(
		dsa_get_address(ctx.dsa, p->layout_dp));
	const TupleDataLayout *probe_key_layout = join.left_key_layout();
	const auto *build_arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, build->segment_arena_dp);
	const auto *probe_arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, p->arena_dp);

	buffer::YaapSpillStore spill(ctx.mcxt);
	spill.AttachSharedFileSet(&ctx.control->spill_fileset);

	auto compute_segment_rows = [](const TupleDataLayout *layout, uint32_t seg_size) -> uint32_t {
		uint32_t rows = 1u;
		buffer::YaapSegmentedTdcComputeDefaultGeometry(
			layout, seg_size, 8192u, /*fill_slack_heap=*/false, &rows, nullptr);
		return rows;
	};

	const uint32_t build_key_seg_rows = compute_segment_rows(build_key_layout, build_arena->segment_size);
	const uint32_t build_row_seg_rows = build->build_rows_use_keys
		? build_key_seg_rows
		: compute_segment_rows(build_row_layout, build_arena->segment_size);
	const uint32_t probe_seg_rows = compute_segment_rows(probe_layout, probe_arena->segment_size);

	auto seal_and_spill_writer = [&](buffer::YaapSegmentedTdc &writer) {
		(void) buffer::YaapSegmentedTdcSealAndSpillActive(
			ctx.dsa, Budget(ctx), &writer, &ctx.control->spill_fileset, ctx.mcxt,
			"probe partition", /*force_spill=*/true, &spill, /*strict_spill_error=*/true);
	};

	auto append_with_spill = [&](buffer::YaapSegmentedTdc writers[kRepartitionFanout],
	                             uint32_t sub, dsa_pointer arena_dp, dsa_pointer layout_dp,
	                             const TupleDataLayout *layout, uint32_t seg_rows,
	                             uint32_t heap, const char *label,
	                             TupleDataCollection **out_tdc, uint8_t **out_row) {
		auto &w = writers[sub];
		if (!DsaPointerIsValid(w.arena_dp)) {
			buffer::YaapSegmentedTdcInit(&w, arena_dp, layout_dp, ExecutionTaskSlot(ctx),
				layout->row_width, seg_rows,
				TupleDataCollectionDefaultHeapCapacity(layout, seg_rows),
				build->owner_tag, label);
		}
		auto reclaim_all_sub_writers = [&]() {
			for (uint32_t k = 0; k < kRepartitionFanout; ++k)
				seal_and_spill_writer(writers[k]);
			while (join.EvictUnusedBuildSegment(ctx, buffer::YaapSegmentHandle{})) {}
			if (ctx.control != nullptr && DsaPointerIsValid(p->arena_dp)) {
				auto *budget = Budget(ctx);
				while (yaap::postgres::InvokePgKernelCall([&]() {
					return buffer::YaapSharedSegmentArenaEvictPublished(
						ctx.dsa, budget, p->arena_dp,
						&ctx.control->spill_fileset, ctx.mcxt, 1u);
				}) > 0) {}
			}
		};
		buffer::YaapSegmentedTdcSpillRetryOptions opts{};
		opts.spill_fileset = ctx.control != nullptr ? &ctx.control->spill_fileset : nullptr;
		opts.mcxt = ctx.mcxt;
		opts.file_prefix_tag = "probe partition";
		opts.shared_spill = &spill;
		opts.rotate_policy = buffer::YaapSegmentedTdcRotatePolicy::SINGLE_FORCE;
		opts.strict_rotate_spill = true;
		opts.arena_evict_bytes = 0;
		opts.oom_err_msg = "hash join recursive repartition writer ran out of memory";
		opts.on_before_new_segment = [&]() {
			auto *budget = Budget(ctx);
			auto *a = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, arena_dp);
			const uint64_t need = (a != nullptr ? a->segment_size : 1024u * 1024u) +
				sizeof(buffer::YaapSharedSegmentDesc) + 64u * 1024u;
			if (buffer::YaapBufferResidentBytes(budget) + need >
				buffer::YaapBufferEffectiveHardLimit(budget)) {
				reclaim_all_sub_writers();
			}
		};
		opts.on_oom_reclaim = reclaim_all_sub_writers;
		buffer::YaapSegmentedTdcAppendWithSpillRetry(
			ctx.dsa, Budget(ctx), &w, heap, opts, nullptr, out_tdc, out_row);
	};

	/* 1. Repartition build segments into kRepartitionFanout sub-chains. */
	buffer::YaapSegmentedTdc key_writers[kRepartitionFanout]{};
	buffer::YaapSegmentedTdc row_writers[kRepartitionFanout]{};
	uint32_t sub_build_rows[kRepartitionFanout]{};
	uint64_t total_build_rows = 0;

	struct StreamingChainReader {
		dsa_pointer next_dp = InvalidDsaPointer;
		dsa_pointer current_dp = InvalidDsaPointer;
		buffer::YaapSharedSegmentReadLease lease;
		const TupleDataCollection *tdc = nullptr;
		uint32_t row = 0;
		uint32_t count = 0;
	};
	auto advance_reader = [&](StreamingChainReader &r, dsa_pointer arena_dp) -> bool {
		while (r.row == r.count) {
			if (r.lease.IsValid()) {
				const auto handle = r.lease.handle;
				buffer::YaapSharedSegmentReleaseRead(ctx.dsa, arena_dp, &r.lease);
				RetireHybridSegment(ctx, arena_dp, handle);
				r.tdc = nullptr;
			}
			if (!DsaPointerIsValid(r.next_dp))
				return false;
			auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, r.next_dp));
			r.current_dp = r.next_dp;
			r.next_dp = seg->chain_next_dp;
			AcquireHybridSegment(ctx, join, arena_dp, seg, spill, &r.lease, p->arena_dp);
			r.tdc = static_cast<const TupleDataCollection *>(r.lease.data);
			r.count = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&r.tdc->row_count));
			r.row = 0;
		}
		return true;
	};
	auto close_reader = [&](StreamingChainReader &r, dsa_pointer arena_dp) {
		if (r.lease.IsValid()) {
			const auto handle = r.lease.handle;
			buffer::YaapSharedSegmentReleaseRead(ctx.dsa, arena_dp, &r.lease);
			RetireHybridSegment(ctx, arena_dp, handle);
			r.tdc = nullptr;
		}
	};

	auto split_build_pair = [&](dsa_pointer key_first_dp, dsa_pointer row_first_dp) {
		StreamingChainReader kr, rr;
		kr.next_dp = key_first_dp;
		if (!build->build_rows_use_keys)
			rr.next_dp = row_first_dp;
		uint32_t checks = 0;
		while (advance_reader(kr, build->segment_arena_dp)) {
			if ((checks++ & 1023u) == 0)
				yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
			const uint8_t *krow = TupleDataCollectionGetRowConst(kr.tdc, kr.row++);
			const uint8_t *prow = nullptr;
			if (!build->build_rows_use_keys) {
				if (!advance_reader(rr, build->segment_arena_dp))
					YAAP_ERROR("pg_yaap: repartition build payload chain ended early");
				prow = TupleDataCollectionGetRowConst(rr.tdc, rr.row++);
			}
			const uint64_t hash = HashGroupRow(build_key_layout, kr.tdc, krow);
			const uint32_t sub = RepartitionSubBucket(hash, new_depth);
			TupleDataCollection *dst_ktdc = nullptr;
			uint8_t *dst_krow = nullptr;
			const uint32_t kheap = TupleDataCollectionRequiredHeapBytesForRow(build_key_layout, kr.tdc, krow);
			append_with_spill(key_writers, sub, build->segment_arena_dp, join.right_key_layout_dp(),
				build_key_layout, build_key_seg_rows, kheap, "hash join repartition build keys",
				&dst_ktdc, &dst_krow);
			CopyRepartitionRow(build_key_layout, kr.tdc, krow, dst_ktdc, dst_krow);
			if (!build->build_rows_use_keys) {
				TupleDataCollection *dst_rtdc = nullptr;
				uint8_t *dst_rrow = nullptr;
				const uint32_t rheap = TupleDataCollectionRequiredHeapBytesForRow(build_row_layout, rr.tdc, prow);
				append_with_spill(row_writers, sub, build->segment_arena_dp, join.right_payload_layout_dp(),
					build_row_layout, build_row_seg_rows, rheap, "hash join repartition build rows",
					&dst_rtdc, &dst_rrow);
				CopyRepartitionRow(build_row_layout, rr.tdc, prow, dst_rtdc, dst_rrow);
			}
			++sub_build_rows[sub];
			++total_build_rows;
		}
		close_reader(kr, build->segment_arena_dp);
		if (!build->build_rows_use_keys)
			close_reader(rr, build->segment_arena_dp);
	};

	if (from_top_level) {
		auto *registry = static_cast<HashJoinLocalBuildRegistryEntry *>(
			dsa_get_address(ctx.dsa, build->local_build_registry_dp));
		for (uint32_t slot = 0; slot < build->local_state_slot_count; ++slot) {
			if (!DsaPointerIsValid(registry[slot].partition_state_dp))
				continue;
			auto *locals = static_cast<HashJoinLocalPartitionState *>(
				dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
			auto &part = locals[root_part];
			if (part.row_count == 0)
				continue;
			const auto *kdesc = DsaPointerIsValid(part.build_key_segment_desc_dp)
				? buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, part.build_key_segment_desc_dp)
				: nullptr;
			const auto *rdesc = (!build->build_rows_use_keys && DsaPointerIsValid(part.build_row_segment_desc_dp))
				? buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, part.build_row_segment_desc_dp)
				: nullptr;
			if (kdesc != nullptr)
				split_build_pair(kdesc->first_desc_dp, rdesc != nullptr ? rdesc->first_desc_dp : InvalidDsaPointer);
			part.build_key_segment_desc_dp = InvalidDsaPointer;
			part.build_row_segment_desc_dp = InvalidDsaPointer;
			part.row_count = 0;
		}
	} else {
		split_build_pair(parent_item->build_key_first_dp, parent_item->build_row_first_dp);
	}

	dsa_pointer sub_build_key_first[kRepartitionFanout]{};
	dsa_pointer sub_build_row_first[kRepartitionFanout]{};
	uint32_t max_sub_build_rows = 0;
	for (uint32_t k = 0; k < kRepartitionFanout; ++k) {
		seal_and_spill_writer(key_writers[k]);
		sub_build_key_first[k] = buffer::YaapSegmentedTdcFirstDescDp(ctx.dsa, key_writers[k]);
		if (!build->build_rows_use_keys) {
			seal_and_spill_writer(row_writers[k]);
			sub_build_row_first[k] = buffer::YaapSegmentedTdcFirstDescDp(ctx.dsa, row_writers[k]);
		} else {
			sub_build_row_first[k] = sub_build_key_first[k];
		}
		if (sub_build_rows[k] > max_sub_build_rows)
			max_sub_build_rows = sub_build_rows[k];
	}

	/* Detect unbreakable skew: if all rows landed in a single sub-bucket,
	 * further hashing cannot shrink it; mark for bounded chunked build windows. */
	const bool saw_unbreakable_skew =
		(total_build_rows > 0 && max_sub_build_rows == total_build_rows);

	/* 2. Repartition probe segments into matching kRepartitionFanout sub-chains. */
	buffer::YaapSegmentedTdc probe_writers[kRepartitionFanout]{};
	uint64_t sub_probe_rows[kRepartitionFanout]{};
	auto scratch_chunk = MakePgDataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>(ctx.mcxt);

	auto split_probe_chain = [&](dsa_pointer probe_first_dp) {
		StreamingChainReader pr;
		pr.next_dp = probe_first_dp;
		uint32_t checks = 0;
		while (advance_reader(pr, p->arena_dp)) {
			if ((checks++ & 1023u) == 0)
				yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
			const uint8_t *prow = TupleDataCollectionGetRowConst(pr.tdc, pr.row++);
			scratch_chunk->reset();
			Gather(probe_layout, pr.tdc, prow, *scratch_chunk, 0);
			scratch_chunk->count = 1;
			const uint64_t hash = HashGroup(probe_key_layout, *scratch_chunk, 0);
			const uint32_t sub = RepartitionSubBucket(hash, new_depth);
			TupleDataCollection *dst_ptdc = nullptr;
			uint8_t *dst_prow = nullptr;
			const uint32_t pheap = TupleDataCollectionRequiredHeapBytesForRow(probe_layout, pr.tdc, prow);
			append_with_spill(probe_writers, sub, p->arena_dp, p->layout_dp,
				probe_layout, probe_seg_rows, pheap, "hash join repartition probe rows",
				&dst_ptdc, &dst_prow);
			CopyRepartitionRow(probe_layout, pr.tdc, prow, dst_ptdc, dst_prow);
			++sub_probe_rows[sub];
		}
		close_reader(pr, p->arena_dp);
	};

	if (from_top_level) {
		auto *chains = Chains(ctx, p);
		for (uint32_t s = 0; s < p->slots; ++s) {
			auto &chain = chains[s * p->partitions + root_part];
			if (DsaPointerIsValid(chain.first)) {
				split_probe_chain(chain.first);
				chain.first = InvalidDsaPointer;
				chain.rows = 0;
			}
		}
	} else {
		if (DsaPointerIsValid(parent_item->probe_first_dp))
			split_probe_chain(parent_item->probe_first_dp);
	}

	const bool needs_unmatched_build = HashJoinNeedsUnmatchedBuildRows(join.join_mode());
	const bool preserves_unmatched_probe =
		join.join_mode() == HashJoinMatchMode::LEFT ||
		join.join_mode() == HashJoinMatchMode::SINGLE ||
		join.join_mode() == HashJoinMatchMode::FULL ||
		join.join_mode() == HashJoinMatchMode::ANTI ||
		join.join_mode() == HashJoinMatchMode::MARK ||
		join.join_mode() == HashJoinMatchMode::MARK_FILTER_NOT;

	uint32_t pushed = 0;
	for (uint32_t k = 0; k < kRepartitionFanout; ++k) {
		seal_and_spill_writer(probe_writers[k]);
		dsa_pointer probe_first = buffer::YaapSegmentedTdcFirstDescDp(ctx.dsa, probe_writers[k]);
		if (sub_build_rows[k] == 0 && !preserves_unmatched_probe) {
			if (DsaPointerIsValid(probe_first))
				RetireSegmentChain(ctx, p->arena_dp, probe_first);
			RetireSubPartitionBuild(ctx, build, sub_build_key_first[k], sub_build_row_first[k]);
			continue;
		}
		if (sub_probe_rows[k] == 0 && !needs_unmatched_build) {
			RetireSubPartitionBuild(ctx, build, sub_build_key_first[k], sub_build_row_first[k]);
			continue;
		}
		p->sub_stack[p->sub_stack_size++] = SubPartitionItem{
			root_part,
			new_depth,
			sub_build_rows[k],
			(saw_unbreakable_skew && sub_build_rows[k] == max_sub_build_rows) ? 1u : 0u,
			sub_probe_rows[k],
			sub_build_key_first[k],
			sub_build_row_first[k],
			probe_first
		};
		++pushed;
	}
	yaap::postgres::InvokePgKernelCall([&]() {
		elog(DEBUG1,
			 "pg_yaap: hash join recursive repartition part=%u depth=%u build_rows=%llu -> %u sub-partitions",
			 root_part, new_depth, (unsigned long long) total_build_rows, pushed);
	});
}

}  // namespace pg_yaap::pipeline::hash_join_hybrid
