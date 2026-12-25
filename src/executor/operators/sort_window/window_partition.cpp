#include "operators/sort_window/window_partition.hpp"

extern "C" {
#include "miscadmin.h"
#include "utils/elog.h"
}

#include "runtime/cancel.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/pipeline.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap::pipeline::window_detail {

namespace {

inline uint64_t
MixHash64(uint64_t h, uint64_t v) noexcept
{
	h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
	return h;
}

}  // namespace

uint64_t
HashChunkPartitionKeys(const TupleDataLayout *layout,
                       const uint16_t *part_keys,
                       uint16_t n_part_keys,
                       const PipelineChunk &in,
                       uint16_t row)
{
	uint64_t h = 0xcbf29ce484222325ULL;
	for (uint16_t k = 0; k < n_part_keys; ++k)
	{
		const uint16_t col_idx = part_keys[k];
		const TdcColumnDesc &col = layout->columns[col_idx];
		const uint16_t slot = col.src_col_idx;
		if (in.is_null(slot, row))
		{
			h = MixHash64(h, 0x55aa55aa55aa55aaULL ^ col_idx);
			continue;
		}
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
				h = MixHash64(h, static_cast<uint64_t>(in.get_uint8(slot, row)));
				break;
			case TdcColumnKind::INT16:
				h = MixHash64(h, static_cast<uint64_t>(static_cast<int64_t>(in.get_int16(slot, row))));
				break;
			case TdcColumnKind::INT32:
				h = MixHash64(h, static_cast<uint64_t>(static_cast<uint32_t>(in.get_int32(slot, row))));
				break;
			case TdcColumnKind::UINT32:
				h = MixHash64(h, static_cast<uint64_t>(in.get_uint32(slot, row)));
				break;
			case TdcColumnKind::INT64:
				h = MixHash64(h, static_cast<uint64_t>(in.get_int64(slot, row)));
				break;
			case TdcColumnKind::INT128:
			{
				const NumericWideInt v = in.get_int128(slot, row);
				h = MixHash64(h, static_cast<uint64_t>(v));
				h = MixHash64(h, static_cast<uint64_t>(v >> 64));
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float f = in.get_float32(slot, row);
				if (f == 0.0f) f = 0.0f;
				uint32_t bits = 0;
				if (::yaap::core::kernels::FloatIsNanBits(f))
					bits = 0x7fc00000U;
				else
					std::memcpy(&bits, &f, sizeof(bits));
				h = MixHash64(h, static_cast<uint64_t>(bits));
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double d = in.get_double(slot, row);
				if (d == 0.0) d = 0.0;
				uint64_t bits = 0;
				if (::yaap::core::kernels::DoubleIsNanBits(d))
					bits = 0x7ff8000000000000ULL;
				else
					std::memcpy(&bits, &d, sizeof(bits));
				h = MixHash64(h, bits);
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				const VecStringRef ref = in.get_string_ref(slot, row);
				const char *ptr = in.get_string_ptr(slot, row);
				if ((col.flags & kTdcColFlagIsInterval) != 0)
				{
					h = MixHash64(h, yaap::core::HashIntervalBytes(ptr, ref.len));
					break;
				}
				if ((col.flags & kTdcColFlagIsVarNumeric) != 0)
				{
					h = MixHash64(h, yaap::core::HashVarNumericBytes(ptr, ref.len));
					break;
				}
				uint32_t len = ref.len;
				if ((col.flags & kTdcColFlagTrimsTrailingSpaces) != 0 && ptr != nullptr)
				{
					while (len > 0 && ptr[len - 1] == ' ')
						--len;
				}
				uint64_t sh = 14695981039346656037ULL;
				for (uint32_t j = 0; j < len; ++j)
				{
					sh ^= static_cast<uint8_t>(ptr[j]);
					sh *= 1099511628211ULL;
				}
				h = MixHash64(h, sh ^ len);
				break;
			}
		}
	}
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdULL;
	h ^= h >> 33;
	return h;
}

uint64_t
HashTdcRowPartitionKeys(const TupleDataLayout *layout,
                        const uint16_t *part_keys,
                        uint16_t n_part_keys,
                        const TupleDataCollection *tdc,
                        const uint8_t *row,
                        uint64_t seed)
{
	uint64_t h = 0xcbf29ce484222325ULL ^ (seed * 0x9e3779b97f4a7c15ULL);
	const char *heap_base = reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc));
	for (uint16_t k = 0; k < n_part_keys; ++k)
	{
		const uint16_t col_idx = part_keys[k];
		const TdcColumnDesc &col = layout->columns[col_idx];
		if (TupleDataLayoutColumnIsNull(layout, row, col_idx))
		{
			h = MixHash64(h, 0x55aa55aa55aa55aaULL ^ col_idx ^ seed);
			continue;
		}
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t v = 0;
				std::memcpy(&v, row + col.offset, sizeof(v));
				h = MixHash64(h, static_cast<uint64_t>(v));
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t v = 0;
				std::memcpy(&v, row + col.offset, sizeof(v));
				h = MixHash64(h, static_cast<uint64_t>(static_cast<int64_t>(v)));
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t v = 0;
				std::memcpy(&v, row + col.offset, sizeof(v));
				h = MixHash64(h, static_cast<uint64_t>(static_cast<uint32_t>(v)));
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t v = 0;
				std::memcpy(&v, row + col.offset, sizeof(v));
				h = MixHash64(h, static_cast<uint64_t>(v));
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t v = 0;
				std::memcpy(&v, row + col.offset, sizeof(v));
				h = MixHash64(h, static_cast<uint64_t>(v));
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt v = WideIntFromInt64(0);
				std::memcpy(&v, row + col.offset, sizeof(v));
				h = MixHash64(h, static_cast<uint64_t>(v));
				h = MixHash64(h, static_cast<uint64_t>(v >> 64));
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float f = 0.0f;
				std::memcpy(&f, row + col.offset, sizeof(f));
				if (f == 0.0f) f = 0.0f;
				uint32_t bits = 0;
				if (::yaap::core::kernels::FloatIsNanBits(f))
					bits = 0x7fc00000U;
				else
					std::memcpy(&bits, &f, sizeof(bits));
				h = MixHash64(h, static_cast<uint64_t>(bits));
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double d = 0.0;
				std::memcpy(&d, row + col.offset, sizeof(d));
				if (d == 0.0) d = 0.0;
				uint64_t bits = 0;
				if (::yaap::core::kernels::DoubleIsNanBits(d))
					bits = 0x7ff8000000000000ULL;
				else
					std::memcpy(&bits, &d, sizeof(bits));
				h = MixHash64(h, bits);
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				TdcStringRef ref{};
				std::memcpy(&ref, row + col.offset, sizeof(ref));
				const char *ptr = TdcStringRefDataPtr(ref, heap_base);
				if ((col.flags & kTdcColFlagIsInterval) != 0)
				{
					h = MixHash64(h, yaap::core::HashIntervalBytes(ptr, ref.len));
					break;
				}
				if ((col.flags & kTdcColFlagIsVarNumeric) != 0)
				{
					h = MixHash64(h, yaap::core::HashVarNumericBytes(ptr, ref.len));
					break;
				}
				uint32_t len = ref.len;
				if ((col.flags & kTdcColFlagTrimsTrailingSpaces) != 0 && ptr != nullptr)
				{
					while (len > 0 && ptr[len - 1] == ' ')
						--len;
				}
				uint64_t sh = 14695981039346656037ULL ^ seed;
				for (uint32_t j = 0; j < len; ++j)
				{
					sh ^= static_cast<uint8_t>(ptr[j]);
					sh *= 1099511628211ULL;
				}
				h = MixHash64(h, sh ^ len);
				break;
			}
		}
	}
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdULL;
	h ^= h >> 33;
	h ^= seed * 0xc4ceb9fe1a85ec53ULL;
	h ^= h >> 33;
	return h;
}

void
RepartitionOversizedWindowBucket(ExecCtx &ctx,
                                 const WindowGlobalSourceState &global,
                                 WindowLocalSourceState &local,
                                 const PgVector<std::pair<dsa_pointer, dsa_pointer>> &input_chains,
                                 uint32_t rehash_depth,
                                 PgVector<WindowPendingSubPart> &out_sub_parts)
{
	auto *budget = ResolveWindowBufferState(ctx);
	const TupleDataLayout *layout = global.layout;
	const dsa_pointer out_arena_dp =
		(ctx.control != nullptr && DsaPointerIsValid(ctx.control->shared_segment_arena_root))
			? ctx.control->shared_segment_arena_root
			: global.payload->arena_dp;
	const auto *out_arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, out_arena_dp);
	const uint32_t row_w = std::max<uint32_t>(1u, layout->row_width);
	const size_t usable = out_arena->segment_size > offsetof(TupleDataCollection, rows)
		? out_arena->segment_size - offsetof(TupleDataCollection, rows) : 0;

	/* Bound sub-bucket fanout by soft_limit/hard_limit so tight spill budgets do
	 * not thrash-spill nearly-empty tail segments on every row. */
	uint32_t kSubParts = 16u;
	if (budget != nullptr && budget->hard_limit > 0 && out_arena != nullptr && out_arena->segment_size > 0)
	{
		uint64_t tail_budget = budget->hard_limit / 4u;
		if (budget->soft_limit > 0 && budget->soft_limit < tail_budget)
			tail_budget = budget->soft_limit;
		const uint64_t workers = std::max<uint64_t>(1u, ExecutionWorkerCount(ctx));
		const uint64_t denom = workers * static_cast<uint64_t>(out_arena->segment_size);
		const uint64_t fit = denom > 0 ? (tail_budget / denom) : kSubParts;
		while (kSubParts > 2u && kSubParts > fit)
			kSubParts >>= 1;
	}

	WindowLocalSinkState sub_sink;
	sub_sink.dsa = ctx.dsa;
	sub_sink.budget = budget;
	sub_sink.writers.resize(kSubParts);
	sub_sink.initialized.assign(kSubParts, 0);
	sub_sink.last_used.assign(kSubParts, 0);

	auto *spill_ptr = EnsureWindowSpillStore(ctx, local.spill_store);
	const uint64_t seed = static_cast<uint64_t>(rehash_depth) + 1u;

	for (const auto &[in_arena_dp, first_seg_dp] : input_chains)
	{
		for (dsa_pointer seg_dp = first_seg_dp; DsaPointerIsValid(seg_dp);)
		{
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, seg_dp));
			const dsa_pointer next_seg = segment->chain_next_dp;
			const buffer::YaapSegmentHandle seg_handle{
				segment->arena_id, segment->segment_id, segment->generation};
			buffer::YaapSharedSegmentReadLease lease{};
			AcquireWindowSegmentRead(ctx, in_arena_dp, segment, &lease, spill_ptr);

			const auto *store = static_cast<const TupleDataCollection *>(lease.data);
			const char *heap_base = reinterpret_cast<const char *>(TupleDataCollectionHeapConst(store));
			const uint32_t nrows = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&store->row_count));

			for (uint32_t r = 0; r < nrows; ++r)
			{
				if (PipelineCancelRequestedEvery(ctx, r))
					break;
				const uint8_t *src = TupleDataCollectionGetRowConst(store, r);
				const uint32_t sub = static_cast<uint32_t>(
					HashTdcRowPartitionKeys(layout, global.partition_keys,
						global.n_partition_keys, store, src, seed) & (kSubParts - 1u));
				uint32_t req_heap = 0;
				for (uint16_t c = 0; c < layout->column_count; ++c)
				{
					if (layout->columns[c].kind != TdcColumnKind::STRING_REF ||
						TupleDataLayoutColumnIsNull(layout, src, c))
						continue;
					TdcStringRef ref{};
					std::memcpy(&ref, src + layout->columns[c].offset, sizeof(ref));
					req_heap += TdcStringRefHeapBytes(ref.len);
				}
				if (!sub_sink.initialized[sub])
				{
					uint32_t rows = 1u;
					uint32_t heap_cap = 0u;
					if (req_heap == 0u)
					{
						rows = static_cast<uint32_t>(std::min<size_t>(65535u, std::max<size_t>(1u, usable / row_w)));
					}
					else
					{
						const size_t est_row = static_cast<size_t>(row_w) + static_cast<size_t>(req_heap);
						const size_t base_rows = std::max<size_t>(1u, usable / std::max<size_t>(1u, est_row));
						const size_t mixed_cap = std::max<size_t>(1u, (usable / 8u) / row_w);
						rows = static_cast<uint32_t>(std::min<size_t>(
							65535u, std::max<size_t>(base_rows, std::min<size_t>(base_rows * 4u, mixed_cap))));
						const size_t fixed = offsetof(TupleDataCollection, rows) +
							static_cast<size_t>(rows) * layout->row_width;
						if (out_arena->segment_size > fixed)
							heap_cap = static_cast<uint32_t>(out_arena->segment_size - fixed);
					}
					buffer::YaapSegmentedTdcInit(&sub_sink.writers[sub], out_arena_dp, global.layout_dp,
						ExecutionPartialSlot(ctx), layout->row_width, rows, heap_cap, 0, "window subpart");
					sub_sink.initialized[sub] = 1;
				}
				TupleDataCollection *dst_store = nullptr;
				uint8_t *dst = nullptr;
				AcquireWindowTdcAppendSlot(ctx, budget, sub_sink, sub, req_heap, &dst_store, &dst, spill_ptr);
				std::memcpy(dst, src, layout->row_width);
				for (uint16_t c = 0; c < layout->column_count; ++c)
				{
					if (layout->columns[c].kind != TdcColumnKind::STRING_REF ||
						TupleDataLayoutColumnIsNull(layout, dst, c))
						continue;
					TdcStringRef ref{};
					std::memcpy(&ref, dst + layout->columns[c].offset, sizeof(ref));
					if (!TdcStringRefIsInline(ref))
					{
						const char *p = TdcStringRefDataPtr(ref, heap_base);
						TdcStringRef stored{};
						if (!TupleDataCollectionStoreStringBytes(dst_store, p, ref.len, &stored))
							YAAP_ERROR("pg_yaap: window sub-partition string heap overflow");
						std::memcpy(dst + layout->columns[c].offset, &stored, sizeof(stored));
					}
				}
			}

			buffer::YaapSharedSegmentReleaseRead(ctx.dsa, in_arena_dp, &lease);
			if (budget != nullptr)
				(void) buffer::YaapSharedSegmentRetire(ctx.dsa, budget, in_arena_dp, seg_handle, true);
			seg_dp = next_seg;
			if (PipelineCancelRequested(ctx))
			{
				if (budget != nullptr)
				{
					while (DsaPointerIsValid(seg_dp))
					{
						auto *rem = static_cast<buffer::YaapSharedSegmentDesc *>(
							dsa_get_address(ctx.dsa, seg_dp));
						const dsa_pointer rem_next = rem != nullptr ? rem->chain_next_dp : InvalidDsaPointer;
						if (rem != nullptr)
						{
							const buffer::YaapSegmentHandle rem_handle{
								rem->arena_id, rem->segment_id, rem->generation};
							(void) buffer::YaapSharedSegmentRetire(
								ctx.dsa, budget, in_arena_dp, rem_handle, true);
						}
						seg_dp = rem_next;
					}
				}
				return;
			}
		}
	}

	/* Seal, spill, and transfer ownership of non-empty sub-buckets to out_sub_parts. */
	for (uint32_t s = 0; s < kSubParts; ++s)
	{
		if (!sub_sink.initialized[s])
			continue;
		auto &writer = sub_sink.writers[s];
		buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
		auto *first_seg = writer.first.IsValid()
			? buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first) : nullptr;
		if (first_seg != nullptr)
		{
			SpillWindowSegments(ctx, writer.arena_dp, first_seg->self_dp, /*force=*/true, spill_ptr);
			uint64_t sub_bytes = 0;
			for (dsa_pointer sdp = first_seg->self_dp; DsaPointerIsValid(sdp);)
			{
				auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, sdp));
				sub_bytes += seg->capacity;
				sdp = seg->chain_next_dp;
			}
			out_sub_parts.push_back(WindowPendingSubPart{
				writer.arena_dp, first_seg->self_dp, sub_bytes, rehash_depth + 1u});
		}
		/* Clear initialized flag so ~WindowLocalSinkState does not destroy transferred segments. */
		sub_sink.initialized[s] = 0;
	}
}

buffer::YaapSpillStore *
EnsureWindowSpillStore(ExecCtx &ctx, std::optional<buffer::YaapSpillStore> &slot)
{
	if (ctx.control == nullptr)
		return nullptr;
	if (!slot.has_value())
	{
		slot.emplace(ctx.mcxt);
		slot->AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);
	}
	return &(*slot);
}

void
SpillWindowSegments(ExecCtx &ctx,
                    dsa_pointer arena_dp,
                    dsa_pointer first_desc_dp,
                    bool force,
                    buffer::YaapSpillStore *shared_spill)
{
	if (ctx.control == nullptr)
		return;
	(void) buffer::YaapSegmentSpillPublishedChain(
		ctx.dsa, ResolveWindowBufferState(ctx), arena_dp, first_desc_dp,
		&ctx.control->spill_fileset, ctx.mcxt, "win", force,
		/*stop_when_under_soft_limit=*/false, shared_spill);
}

void
AcquireWindowSegmentRead(ExecCtx &ctx,
                         dsa_pointer arena_dp,
                         buffer::YaapSharedSegmentDesc *segment,
                         buffer::YaapSharedSegmentReadLease *lease,
                         buffer::YaapSpillStore *shared_spill)
{
	if (segment == nullptr)
		YAAP_ERROR("pg_yaap: window segment descriptor missing");
	const buffer::YaapSegmentHandle handle{
		segment->arena_id, segment->segment_id, segment->generation};
	buffer::YaapSegmentAcquireReadOrReload(
		ctx.dsa,
		ResolveWindowBufferState(ctx),
		arena_dp,
		ctx.control != nullptr ? ctx.control->large_shared_segment_arena_root : InvalidDsaPointer,
		ctx.control != nullptr ? ctx.control->shared_segment_arena_root : InvalidDsaPointer,
		ctx.control != nullptr ? &ctx.control->spill_fileset : nullptr,
		ctx.mcxt,
		segment,
		handle,
		lease,
		[&]() {
			yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
			if (PipelineCancelRequested(ctx))
				YAAP_ERROR_CODE(ERRCODE_QUERY_CANCELED, "pg_yaap: window segment reload canceled");
			ctx.PollLeaderWork();
			pg_usleep(200L);
		},
		"window segment",
		50000u,
		{},
		shared_spill);
}

void
EnsureWindowWriterInitialized(ExecCtx &ctx,
                              const WindowGlobalSinkState &global,
                              WindowLocalSinkState &local,
                              uint32_t part,
                              dsa_pointer arena_dp,
                              uint32_t first_row_heap)
{
	if (local.initialized[part])
		return;
	const TupleDataLayout *layout = global.layout;
	const auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, arena_dp);
	const uint32_t row_w = std::max<uint32_t>(1u, layout->row_width);
	const size_t usable = arena->segment_size > offsetof(TupleDataCollection, rows)
		? arena->segment_size - offsetof(TupleDataCollection, rows) : 0;
	uint32_t rows = 1u;
	uint32_t heap_cap = 0u;
	if (first_row_heap == 0u)
	{
		/* Pack inline-string / fixed-width rows densely without reserving
		 * unused heap bytes; YaapSegmentedTdcAppendWithHeap expands heap
		 * capacity on demand if a later row carries a non-inline string. */
		rows = static_cast<uint32_t>(std::min<size_t>(65535u, std::max<size_t>(1u, usable / row_w)));
		heap_cap = 0u;
	}
	else
	{
		const size_t est_row = static_cast<size_t>(row_w) + static_cast<size_t>(first_row_heap);
		const size_t base_rows = std::max<size_t>(1u, usable / std::max<size_t>(1u, est_row));
		const size_t mixed_cap = std::max<size_t>(1u, (usable / 8u) / row_w);
		rows = static_cast<uint32_t>(std::min<size_t>(
			65535u, std::max<size_t>(base_rows, std::min<size_t>(base_rows * 4u, mixed_cap))));
		const size_t fixed = offsetof(TupleDataCollection, rows) +
			static_cast<size_t>(rows) * layout->row_width;
		if (arena->segment_size > fixed)
			heap_cap = static_cast<uint32_t>(arena->segment_size - fixed);
	}
	buffer::YaapSegmentedTdcInit(&local.writers[part], arena_dp, global.layout_dp,
		ExecutionPartialSlot(ctx), layout->row_width, rows, heap_cap, 0, "window partition");
	local.initialized[part] = 1;
}

void
AcquireWindowTdcAppendSlot(ExecCtx &ctx,
                           buffer::YaapBufferSharedState *budget,
                           WindowLocalSinkState &local,
                           uint32_t part,
                           uint32_t heap,
                           TupleDataCollection **out_store,
                           uint8_t **out_row,
                           buffer::YaapSpillStore *shared_spill)
{
	auto &writer = local.writers[part];
	if (part < local.last_used.size())
		local.last_used[part] = ++local.lru_clock;

	auto evict_oldest_other_tail = [&]() -> bool {
		if (budget == nullptr || ctx.control == nullptr)
			return false;
		uint32_t oldest = UINT32_MAX;
		for (uint32_t p = 0; p < local.writers.size(); ++p)
		{
			if (p == part || !local.initialized[p] || !local.writers[p].active.IsValid())
				continue;
			auto *seg = buffer::YaapSharedSegmentResolve(
				ctx.dsa, local.writers[p].arena_dp, local.writers[p].active);
			if (seg == nullptr ||
				pg_atomic_read_u32(&seg->state) !=
					static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
				continue;
			if (oldest == UINT32_MAX || local.last_used[p] < local.last_used[oldest])
				oldest = p;
		}
		if (oldest == UINT32_MAX)
			return false;
		auto &victim = local.writers[oldest];
		const buffer::YaapSegmentHandle v_active = victim.active;
		buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &victim);
		auto *v_seg = buffer::YaapSharedSegmentResolve(ctx.dsa, victim.arena_dp, v_active);
		if (v_seg != nullptr)
		{
			(void) buffer::YaapSegmentSpillSingleIfPublished(
				ctx.dsa, budget, victim.arena_dp, v_seg,
				&ctx.control->spill_fileset, ctx.mcxt, "win", shared_spill);
		}
		return true;
	};

	if (writer.active.IsValid())
	{
		auto *active_store = buffer::YaapSegmentedTdcResolveStore(ctx.dsa,
			buffer::YaapSegmentedRowHandle{writer.active, 0}, writer.arena_dp);
		if (active_store != nullptr && !TupleDataCollectionHasSpaceForAppend(active_store, heap))
		{
			const buffer::YaapSegmentHandle prev_active = writer.active;
			buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
			if (budget != nullptr && ctx.control != nullptr &&
			    buffer::YaapBufferOverSoftLimit(budget))
			{
				auto *prev_seg = buffer::YaapSharedSegmentResolve(
					ctx.dsa, writer.arena_dp, prev_active);
				if (prev_seg != nullptr)
				{
					(void) buffer::YaapSegmentSpillSingleIfPublished(
						ctx.dsa, budget, writer.arena_dp, prev_seg,
						&ctx.control->spill_fileset, ctx.mcxt, "win", shared_spill);
				}
			}
		}
	}
	/* Full segments are already spilled immediately on seal when over soft_limit.
	 * Under soft/hard memory pressure, proactively cap this worker's concurrent
	 * WRITABLE_LOCAL tails (and evict published segments when nearing hard_limit)
	 * BEFORE allocating a new segment, because YaapSharedSegmentArenaAllocate
	 * raises ERRCODE_OUT_OF_MEMORY directly when its hard charge fails. */
	bool needs_new_seg = !writer.active.IsValid();
	if (!needs_new_seg)
	{
		auto *cur_seg = buffer::YaapSharedSegmentResolve(
			ctx.dsa, writer.arena_dp, writer.active);
		needs_new_seg = (cur_seg == nullptr ||
			pg_atomic_read_u32(&cur_seg->state) !=
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL));
	}
	if (needs_new_seg && budget != nullptr && ctx.control != nullptr &&
	    buffer::YaapBufferOverSoftLimit(budget))
	{
		uint32_t active_tails = 0;
		for (uint32_t p = 0; p < local.writers.size(); ++p)
		{
			if (p == part || !local.initialized[p] || !local.writers[p].active.IsValid())
				continue;
			auto *seg = buffer::YaapSharedSegmentResolve(
				ctx.dsa, local.writers[p].arena_dp, local.writers[p].active);
			if (seg != nullptr &&
				pg_atomic_read_u32(&seg->state) ==
					static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
			{
				++active_tails;
			}
		}
		const uint64_t resident = buffer::YaapBufferResidentBytes(budget);
		const uint64_t hard = budget->hard_limit;
		uint32_t max_other_tails = 4u;
		if (hard > 0 && resident * 4u >= hard * 3u)
			max_other_tails = 0u;
		else if (hard > 0 && resident * 2u >= hard)
			max_other_tails = 1u;
		while (active_tails > max_other_tails && evict_oldest_other_tail())
			--active_tails;
		if (max_other_tails == 0u)
		{
			(void) buffer::YaapSegmentEvictFromArenas(
				ctx.dsa,
				budget,
				ctx.control->large_shared_segment_arena_root,
				ctx.control->shared_segment_arena_root,
				&ctx.control->spill_fileset,
				ctx.mcxt,
				1024u * 1024u);
		}
	}
	buffer::YaapSegmentedRowHandle handle{};
	if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, budget, &writer, heap, &handle, out_store, out_row))
	{
		const buffer::YaapSegmentHandle prev_active = writer.active;
		buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
		if (prev_active.IsValid() && budget != nullptr && ctx.control != nullptr)
		{
			auto *prev_seg = buffer::YaapSharedSegmentResolve(
				ctx.dsa, writer.arena_dp, prev_active);
			if (prev_seg != nullptr)
			{
				(void) buffer::YaapSegmentSpillSingleIfPublished(
					ctx.dsa, budget, writer.arena_dp, prev_seg,
					&ctx.control->spill_fileset, ctx.mcxt, "win", shared_spill);
			}
		}
		while (evict_oldest_other_tail()) {}
		auto *first_seg = writer.first.IsValid()
			? buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first) : nullptr;
		if (first_seg != nullptr)
			SpillWindowSegments(ctx, writer.arena_dp, first_seg->self_dp, true, shared_spill);
		if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, budget, &writer, heap, &handle, out_store, out_row))
		{
			if (budget != nullptr && ctx.control != nullptr)
			{
				(void) buffer::YaapSegmentEvictFromArenas(
					ctx.dsa,
					budget,
					ctx.control->large_shared_segment_arena_root,
					ctx.control->shared_segment_arena_root,
					&ctx.control->spill_fileset,
					ctx.mcxt,
					1024u * 1024u);
			}
			if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, budget, &writer, heap, &handle, out_store, out_row))
				YAAP_ERROR("pg_yaap: window memory budget exhausted");
		}
	}
}

void
CopyRowValueToOutput(const TupleDataLayout *layout,
                     uint16_t src_col_idx,
                     const WindowRowPtr &src_row,
                     yaap::core::PhysicalType out_phys,
                     bool out_is_decimal,
                     WindowFuncOutputCol &dst,
                     size_t dst_idx)
{
	using yaap::core::PhysicalType;
	const PhysicalType out_bank = yaap::core::CanonicalBankType(out_phys);
	bool is_null = false;
	if (out_bank == PhysicalType::STRING)
	{
		const char *p = nullptr;
		uint32_t len = 0;
		ReadRowAsString(layout, src_col_idx, src_row, p, len, is_null);
		dst.str_vals[dst_idx] = {p, len};
		dst.nulls[dst_idx] = is_null ? 1 : 0;
	}
	else if (out_bank == PhysicalType::FLOAT32 || out_bank == PhysicalType::FLOAT64)
	{
		const double v = ReadRowAsDouble(layout, src_col_idx, src_row, is_null);
		dst.double_vals[dst_idx] = v;
		dst.nulls[dst_idx] = is_null ? 1 : 0;
	}
	else if (out_bank == PhysicalType::INT128 ||
	         (out_bank == PhysicalType::INT64 && out_is_decimal))
	{
		const NumericWideInt v = ReadRowAsWideInt(layout, src_col_idx, src_row, is_null);
		dst.wide_vals[dst_idx] = v;
		dst.nulls[dst_idx] = is_null ? 1 : 0;
	}
	else
	{
		const int64_t v = ReadRowAsInt64(layout, src_col_idx, src_row, is_null);
		dst.int64_vals[dst_idx] = v;
		dst.nulls[dst_idx] = is_null ? 1 : 0;
	}
}

}  // namespace pg_yaap::pipeline::window_detail
