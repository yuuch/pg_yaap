#include "operators/join/exec_hash_join_probe.hpp"
#include "operators/join/hash_join_batch_manager.hpp"

#include "row_store/tuple_data_ops.hpp"
#include "vector/pipeline_chunk.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap {
namespace pipeline {

using namespace hash_join_hybrid;

namespace {

struct ProbeWriterGlobal {
	ProbePayload *payload = nullptr;
	HashJoinSharedPayload *build = nullptr;
	const TupleDataLayout *layout = nullptr;
	const TupleDataLayout *keys = nullptr;
};

struct ProbeWriterLocal {
	PgVector<buffer::YaapSegmentedTdc> writers;
	PgVector<uint64_t> last_used;
	uint64_t clock = 0;
	uint32_t active_tails = 0;
	uint32_t slot = 0;
	bool selected = false;
	uint16_t selection_count = 0;
	uint16_t selection[PIPELINE_DEFAULT_CHUNK_SIZE];
	std::unique_ptr<buffer::YaapSpillStore> spill_store;

	ProbeWriterLocal(ExecCtx &ctx, uint32_t n_partitions)
		: writers(n_partitions, buffer::YaapSegmentedTdc{},
		          PgMemoryContextAllocator<buffer::YaapSegmentedTdc>(ctx.mcxt))
		, last_used(n_partitions, 0,
		            PgMemoryContextAllocator<uint64_t>(ctx.mcxt))
		, slot(ExecutionPartialSlot(ctx)) {}
};

struct ProbeSourceGlobal final : GlobalSourceState {
	ProbePayload *payload = nullptr;
	HashJoinSharedPayload *build = nullptr;
	const TupleDataLayout *layout = nullptr;
};

struct ProbeSourceLocal final : LocalSourceState {
	dsa_area *dsa = nullptr;
	ProbePayload *payload = nullptr;
	dsa_pointer arena = InvalidDsaPointer;
	dsa_pointer probe_arena = InvalidDsaPointer;
	bool is_unmatched_scan = false;
	uint32_t unmatched_cursor = 0;
	uint32_t unmatched_end = 0;
	uint32_t partition = UINT32_MAX;
	uint32_t slot = 0;
	uint32_t slot_end = 0;
	uint64_t skew_slot_base_ord = 0;
	uint64_t skew_slot_rows_read = 0;
	dsa_pointer batch_dp = InvalidDsaPointer;
	static constexpr uint32_t kPrefetchSegments = 4;
	static constexpr uint64_t kPrefetchBytes = 4u * 1024u * 1024u;
	dsa_pointer prefetch_cursor = InvalidDsaPointer;
	uint32_t prefetch_head = 0;
	uint32_t prefetch_count = 0;
	uint64_t prefetch_bytes = 0;
	uint64_t prefetch_charges[kPrefetchSegments]{};
	uint32_t row = 0;
	dsa_pointer segment = InvalidDsaPointer;
	buffer::YaapSharedSegmentReadLease probe_lease;
	std::unique_ptr<PipelineChunk> chunk;
	std::unique_ptr<OperatorState> join_state;
	buffer::YaapSpillStore spill;
	bool have_input = false;

	explicit ProbeSourceLocal(ExecCtx &ctx, dsa_pointer arena_dp, dsa_pointer probe_arena_dp)
		: dsa(ctx.dsa)
		, arena(arena_dp)
		, probe_arena(probe_arena_dp)
		, spill(ctx.mcxt) {
		if (ctx.control != nullptr)
			spill.AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);
	}

	void ReleaseReads() {
		buffer::YaapSharedSegmentReleaseRead(dsa, probe_arena, &probe_lease);
	}

	~ProbeSourceLocal() override {
		ReleaseReads();
		if (partition != UINT32_MAX && payload != nullptr && dsa != nullptr &&
			DsaPointerIsValid(payload->pairs_dp)) {
			auto *pairs = static_cast<ProbePair *>(dsa_get_address(dsa, payload->pairs_dp));
			SpinLockAcquire(&payload->mutex);
			if (payload->active_pairs > 0)
				--payload->active_pairs;
			if (pairs != nullptr && partition < payload->partitions) {
				auto &pair = pairs[partition];
				if (pair.active_chains > 0)
					--pair.active_chains;
				if (pair.next_slot == payload->slots && pair.active_chains == 0)
					pair.state = 2;
			}
			SpinLockRelease(&payload->mutex);
			partition = UINT32_MAX;
		}
	}
};

void CompletePair(ExecCtx &ctx, ProbeSourceGlobal &global, ProbeSourceLocal &local) {
	local.ReleaseReads();
	/* The batch owns its table and Build leases until every worker finishes. */
	auto *pairs = Pairs(ctx, global.payload);
	SpinLockAcquire(&global.payload->mutex);
	--global.payload->active_pairs;
	auto &pair = pairs[local.partition];
	Assert(pair.active_chains > 0);
	--pair.active_chains;
	if (pair.next_slot == global.payload->slots && pair.active_chains == 0)
		pair.state = 2;
	SpinLockRelease(&global.payload->mutex);
	local.partition = UINT32_MAX;
	local.join_state.reset();
	local.have_input = false;
}

enum class PairClaimResult { CLAIMED, EXHAUSTED };

PairClaimResult ClaimPair(ExecCtx &ctx, ExecHashJoin &join, ProbeSourceGlobal &global, ProbeSourceLocal &local) {
	auto *p = global.payload;
	auto *pairs = Pairs(ctx, p);
	if (!DsaPointerIsValid(p->current_batch_dp))
		return PairClaimResult::EXHAUSTED;
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, p->current_batch_dp));
	local.batch_dp = p->current_batch_dp;
	uint32_t chosen = UINT32_MAX;
	uint32_t chosen_slot = 0;
	auto *chains = Chains(ctx, p);
	SpinLockAcquire(&p->mutex);
	for (uint32_t i = 0; i < p->partitions; ++i) {
		if (((batch->partition_mask >> i) & 1u) == 0 || pairs[i].state == 2)
			continue;
		auto &pair = pairs[i];
		while (pair.next_slot < p->slots &&
			!DsaPointerIsValid(chains[pair.next_slot * p->partitions + i].first))
			++pair.next_slot;
		if (pair.next_slot == p->slots) {
			if (pair.active_chains == 0)
				pair.state = 2;
			continue;
		}
		chosen = i;
		chosen_slot = pair.next_slot++;
		pair.state = 1;
		++pair.active_chains;
		++p->active_pairs;
		break;
	}
	SpinLockRelease(&p->mutex);
	if (chosen == UINT32_MAX)
		return PairClaimResult::EXHAUSTED;
	local.partition = chosen;
	/* Producer chains are disjoint immutable probe input. Many workers may
	 * read the same batch table while each owns exactly one probe chain. */
	local.slot = chosen_slot;
	local.slot_end = chosen_slot + 1;
	local.skew_slot_rows_read = 0;
	if (batch->is_skew_chunk != 0 && DsaPointerIsValid(p->skew_saved_base_ords_dp) &&
		chosen_slot < p->slots) {
		const auto *ords = static_cast<const uint64_t *>(
			dsa_get_address(ctx.dsa, p->skew_saved_base_ords_dp));
		local.skew_slot_base_ord = ords[chosen_slot];
	} else {
		local.skew_slot_base_ord = 0;
	}
	local.prefetch_cursor = chains[chosen_slot * p->partitions + chosen].first;
	local.prefetch_head = local.prefetch_count = 0;
	local.prefetch_bytes = 0;
	local.segment = InvalidDsaPointer;
	local.row = 0;
	if (!local.chunk)
		local.chunk = std::make_unique<PipelineChunk>();
	local.join_state = join.GetOperatorState(ctx);
	join.SetProbeBatch(*local.join_state, p->current_batch_dp);
	return PairClaimResult::CLAIMED;
}

void PrefetchProbeWindow(ExecCtx &ctx, ProbeSourceLocal &local) {
	/* This cursor belongs to one producer chain of a selected batch partition.
	 * Do not prefetch another partition or reload/pin DSM ahead of demand. */
	while (local.prefetch_count < ProbeSourceLocal::kPrefetchSegments &&
		DsaPointerIsValid(local.prefetch_cursor)) {
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
			dsa_get_address(ctx.dsa, local.prefetch_cursor));
		const uint64_t bytes = segment->spill_extent.bytes;
		const bool advise = pg_atomic_read_u32(&segment->state) ==
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED) &&
			bytes > 0 && bytes <= ProbeSourceLocal::kPrefetchBytes;
		if (advise && bytes > ProbeSourceLocal::kPrefetchBytes - local.prefetch_bytes)
			break;
		uint64_t charged = 0;
		if (advise) {
			charged = bytes; /* Bound requests even when the OS rejects a hint. */
			(void) local.spill.PrefetchBlock(segment->spill_extent);
		}
		const uint32_t slot = (local.prefetch_head + local.prefetch_count) % ProbeSourceLocal::kPrefetchSegments;
		local.prefetch_charges[slot] = charged;
		local.prefetch_bytes += charged;
		++local.prefetch_count;
		local.prefetch_cursor = segment->chain_next_dp;
	}
}

bool ReadProbeChunk(ExecCtx &ctx, ExecHashJoin &join, ProbeSourceGlobal &global, ProbeSourceLocal &local) {
	auto *p = global.payload;
	auto *chains = Chains(ctx, p);
	const auto *batch = DsaPointerIsValid(local.batch_dp)
		? static_cast<const HashJoinBatch *>(dsa_get_address(ctx.dsa, local.batch_dp))
		: nullptr;
	const bool keep_probe_segments =
		(batch != nullptr && batch->is_skew_chunk != 0 && batch->is_final_skew_chunk == 0);
	const uint64_t chunk_start_ord = local.skew_slot_base_ord + local.skew_slot_rows_read;
	local.chunk->reset();
	while (local.chunk->count < PIPELINE_DEFAULT_CHUNK_SIZE && local.slot < local.slot_end) {
		auto &chain = chains[local.slot * p->partitions + local.partition];
		if (!DsaPointerIsValid(local.segment)) {
			local.segment = chain.first;
			local.row = 0;
			if (!DsaPointerIsValid(local.segment)) {
				++local.slot;
				continue;
			}
		}
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, local.segment));
		if (!local.probe_lease.IsValid()) {
			PrefetchProbeWindow(ctx, local);
			AcquireHybridSegment(ctx, join, global.payload->arena_dp, segment, local.spill, &local.probe_lease);
		}
		auto *tdc = static_cast<const TupleDataCollection *>(local.probe_lease.data);
		if (local.row == pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&tdc->row_count))) {
			const dsa_pointer next = segment->chain_next_dp;
			const auto handle = local.probe_lease.handle;
			buffer::YaapSharedSegmentReleaseRead(ctx.dsa, global.payload->arena_dp, &local.probe_lease);
			if (!keep_probe_segments) {
				RetireHybridSegment(ctx, global.payload->arena_dp, handle);
			} else if (buffer::YaapBufferOverSoftLimit(Budget(ctx))) {
				SpillHybridSegment(ctx, global.payload->arena_dp, segment, local.spill);
			}
			if (local.prefetch_count != 0) {
				local.prefetch_bytes -= local.prefetch_charges[local.prefetch_head];
				local.prefetch_head = (local.prefetch_head + 1) % ProbeSourceLocal::kPrefetchSegments;
				--local.prefetch_count;
			}
			chain.first = next;
			local.segment = next;
			local.row = 0;
			if (!DsaPointerIsValid(next))
				++local.slot;
			continue;
		}
		const uint8_t *row = TupleDataCollectionGetRowConst(tdc, local.row++);
		const uint16_t out_row = local.chunk->count;
		Gather(global.layout, tdc, row, *local.chunk, out_row);
		++local.chunk->count;
	}
	if (local.chunk->count != 0) {
		local.skew_slot_rows_read += local.chunk->count;
		if (batch != nullptr && batch->is_skew_chunk != 0 && local.join_state != nullptr)
			join.SetProbeBatchChunkOrdinalBase(*local.join_state, chunk_start_ord);
	}
	return local.chunk->count != 0;
}

buffer::YaapSpillStore *EnsureProbeLocalSpillStore(ExecCtx &ctx, ProbeWriterLocal &local) {
	if (ctx.control == nullptr)
		return nullptr;
	if (!local.spill_store) {
		local.spill_store = std::make_unique<buffer::YaapSpillStore>(ctx.mcxt);
		local.spill_store->AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);
	}
	return local.spill_store.get();
}

void AppendDeferredProbeRows(ExecCtx &ctx,
                             const ProbeWriterGlobal &global,
                             ProbeWriterLocal &local,
                             PipelineChunk &in) {
	auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, global.payload->arena_dp);
	const uint32_t tail_limit = std::max<uint32_t>(1, std::min<uint64_t>(global.payload->partitions,
		Budget(ctx)->hard_limit / (static_cast<uint64_t>(global.payload->slots) * arena->segment_size * 8u)));
	const uint64_t allocation_headroom = std::max<uint64_t>(
		static_cast<uint64_t>(global.payload->slots) *
			(arena->segment_size + sizeof(buffer::YaapSharedSegmentDesc)) * 2u,
		4u * 1024u * 1024u);
	const uint16_t item_count = local.selected ? local.selection_count : in.logical_count();
	if (!local.selected && item_count > 0) {
		if (in.has_any_dictionary())
			in.materialize_dictionaries();
		if (in.has_any_constant())
			in.materialize_constants();
	}
	uint64_t batch_hashes[PIPELINE_DEFAULT_CHUNK_SIZE];
	const bool use_batch_hashes = (!local.selected && item_count > 0);
	if (use_batch_hashes)
		HashGroupBatchLogical(global.keys, in, batch_hashes);
	for (uint16_t item = 0; item < item_count; ++item) {
		const uint16_t row_idx = local.selected ? local.selection[item] : in.physical_row(item);
		if ((item & 1023u) == 0)
			yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
		const uint64_t hash = use_batch_hashes
			? batch_hashes[item]
			: HashGroup(global.keys, in, row_idx);
		const uint32_t part = Partition(hash, global.build);
		auto &writer = local.writers[part];
		if (!DsaPointerIsValid(writer.arena_dp)) {
			uint32_t capacity = 8192;
			while (capacity > 1 && offsetof(TupleDataCollection, rows) +
				static_cast<uint64_t>(capacity) * global.layout->row_width +
				TupleDataCollectionDefaultHeapCapacity(global.layout, capacity) > arena->segment_size)
				capacity /= 2;
			buffer::YaapSegmentedTdcInit(&writer, global.payload->arena_dp,
				global.payload->layout_dp, local.slot, global.layout->row_width, capacity,
				TupleDataCollectionDefaultHeapCapacity(global.layout, capacity), global.build->owner_tag,
				"hash join radix probe input");
		}
		const uint32_t heap = TupleDataCollectionRequiredHeapBytesForChunkRow(global.layout, in, row_idx);
		if (writer.active.IsValid()) {
			auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.active);
			if (pg_atomic_read_u32(&segment->state) ==
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL)) {
				auto *tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, segment->payload_dp));
				if (!TupleDataCollectionHasSpaceForAppend(tdc, heap)) {
					buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
					SpillHybridSegment(ctx, writer.arena_dp, segment, *EnsureProbeLocalSpillStore(ctx, local));
					--local.active_tails;
				}
			}
		}
		const bool needs_segment = !writer.active.IsValid() ||
			pg_atomic_read_u32(&buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.active)->state) !=
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL);
		while (needs_segment && HashJoinProbeShouldSpillTail(local.active_tails, tail_limit,
			buffer::YaapBufferResidentBytes(Budget(ctx)),
			buffer::YaapBufferEffectiveHardLimit(Budget(ctx)), allocation_headroom)) {
			uint32_t oldest = UINT32_MAX;
			for (uint32_t i = 0; i < local.writers.size(); ++i) {
				const auto &candidate = local.writers[i];
				if (!candidate.active.IsValid())
					continue;
				auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, candidate.arena_dp, candidate.active);
				if (pg_atomic_read_u32(&segment->state) !=
					static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
					continue;
				if (oldest == UINT32_MAX || local.last_used[i] < local.last_used[oldest])
					oldest = i;
			}
			if (oldest == UINT32_MAX)
				YAAP_ERROR("pg_yaap: probe tail accounting mismatch");
			auto &victim = local.writers[oldest];
			auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, victim.arena_dp, victim.active);
			buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &victim);
			SpillHybridSegment(ctx, victim.arena_dp, segment, *EnsureProbeLocalSpillStore(ctx, local));
			--local.active_tails;
		}
		if (needs_segment && ctx.control != nullptr) {
			auto *budget = Budget(ctx);
			if (buffer::YaapBufferResidentBytes(budget) + allocation_headroom >
				buffer::YaapBufferEffectiveHardLimit(budget)) {
				uint64_t freed = 0;
				if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
					freed += yaap::postgres::InvokePgKernelCall([&]() {
						return buffer::YaapSharedSegmentArenaEvictPublished(
							ctx.dsa, budget, ctx.control->large_shared_segment_arena_root,
							&ctx.control->spill_fileset, ctx.mcxt, allocation_headroom);
					});
				if (freed < allocation_headroom && DsaPointerIsValid(ctx.control->shared_segment_arena_root))
					freed += yaap::postgres::InvokePgKernelCall([&]() {
						return buffer::YaapSharedSegmentArenaEvictPublished(
							ctx.dsa, budget, ctx.control->shared_segment_arena_root,
							&ctx.control->spill_fileset, ctx.mcxt, allocation_headroom - freed);
					});
				if (freed < allocation_headroom && DsaPointerIsValid(writer.arena_dp))
					(void) yaap::postgres::InvokePgKernelCall([&]() {
						return buffer::YaapSharedSegmentArenaEvictPublished(
							ctx.dsa, budget, writer.arena_dp,
							&ctx.control->spill_fileset, ctx.mcxt, allocation_headroom - freed);
					});
			}
		}
		buffer::YaapSegmentedRowHandle handle;
		TupleDataCollection *tdc = nullptr;
		uint8_t *row = nullptr;
		const bool appended = yaap::postgres::InvokePgKernelCall([&]() {
			return buffer::YaapSegmentedTdcAppendWithHeap(
				ctx.dsa, Budget(ctx), &writer, heap, &handle, &tdc, &row);
		});
		if (!appended)
			YAAP_ERROR("pg_yaap: probe partition append failed");
		if (needs_segment)
			++local.active_tails;
		local.last_used[part] = ++local.clock;
		ScatterGroupOnly(global.layout, tdc, row, in, row_idx);
	}
}

void PublishLocalDeferredProbeChains(ExecCtx &ctx,
                                     const ProbeWriterGlobal &global,
                                     ProbeWriterLocal &local) {
	auto *chains = Chains(ctx, global.payload);
	for (uint32_t part = 0; part < global.payload->partitions; ++part) {
		auto &writer = local.writers[part];
		if (!writer.first.IsValid())
			continue;
		buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
		auto *active_seg = buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.active);
		SpillHybridSegment(ctx, writer.arena_dp, active_seg, *EnsureProbeLocalSpillStore(ctx, local));
		auto *first_seg = buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first);
		auto &chain = chains[local.slot * global.payload->partitions + part];
		if (DsaPointerIsValid(chain.first))
			active_seg->chain_next_dp = chain.first;
		chain.first = first_seg->self_dp;
		chain.rows += writer.row_count;
		writer = buffer::YaapSegmentedTdc{};
	}
	if (local.spill_store)
		local.spill_store->Close();
}

/* Process-private state; only the POD ProbePayload is shared across workers. */
struct HybridProbeState final : OperatorState {
	ProbePayload *payload;
	buffer::YaapBufferSharedState *buffer_budget;
	ProbeWriterGlobal writer_global;
	ProbeWriterLocal writer_local;
	std::unique_ptr<OperatorState> stream_join;
	std::unique_ptr<PipelineChunk> stream_chunk;
	PipelineChunk *stream_input = nullptr;
	uint64_t chunk_charged_bytes = 0;
	bool have_stream_input = false;
	bool eof_published = false;

	HybridProbeState(ExecCtx &ctx, ExecHashJoin &join, HashJoinSharedPayload *build, ProbePayload *p)
		: payload(p)
		, buffer_budget(Budget(ctx))
		, writer_local(ctx, p->partitions) {
		writer_global.payload = p;
		writer_global.build = build;
		writer_global.layout = static_cast<const TupleDataLayout *>(dsa_get_address(ctx.dsa, p->layout_dp));
		writer_global.keys = join.left_key_layout();
		const uint64_t all = p->partitions == 64 ? UINT64_MAX : (UINT64_C(1) << p->partitions) - 1;
		if (p->initial_mask != 0 && p->initial_mask != all) {
			const uint64_t need = sizeof(PipelineChunk);
			yaap::postgres::InvokePgKernelCall([&]() {
				RuntimeAcquireExternalBytes(ctx, need, "hybrid input chunk");
			});
			chunk_charged_bytes = need;
			stream_chunk = std::make_unique<PipelineChunk>();
		}
	}

	~HybridProbeState() override {
		buffer::YaapBufferReleaseExternalBytes(buffer_budget, chunk_charged_bytes);
	}
};

void CopyHybridInputRow(ExecCtx &ctx, ExecHashJoin &join, HybridProbeState &state,
                        const TupleDataLayout *layout, const PipelineChunk &in,
                        uint16_t row, PipelineChunk &out) {
	const uint16_t dst = out.count;
	for (uint16_t i = 0; i < layout->column_count; ++i) {
		const auto &col = layout->columns[i];
		const uint16_t slot = col.src_col_idx;
		const bool row_is_null = in.is_null(slot, row);
		out.set_row_null(slot, dst, row_is_null);
		switch (col.kind) {
			case TdcColumnKind::UINT8:   out.uint8_col(slot)[dst] = in.get_uint8(slot, row); break;
			case TdcColumnKind::INT16:   out.int16_col(slot)[dst] = in.get_int16(slot, row); break;
			case TdcColumnKind::INT32:   out.int32_col(slot)[dst] = in.get_int32(slot, row); break;
			case TdcColumnKind::UINT32:  out.uint32_col(slot)[dst] = in.get_uint32(slot, row); break;
			case TdcColumnKind::INT64:   out.int64_col(slot)[dst] = in.get_int64(slot, row); break;
			case TdcColumnKind::INT128:  out.int128_col(slot)[dst] = in.get_int128(slot, row); break;
			case TdcColumnKind::FLOAT32: out.float32_col(slot)[dst] = in.get_float32(slot, row); break;
			case TdcColumnKind::FLOAT64: out.double_col(slot)[dst] = in.get_double(slot, row); break;
			case TdcColumnKind::STRING_REF:
				if (row_is_null)
					out.string_col(slot)[dst] = VecStringRef::MakeEmpty();
				else {
					const auto ref = in.get_string_ref(slot, row);
					if (!ref.is_inline()) {
						const uint64_t charge = static_cast<uint64_t>(ref.len);
						(void) join;
						yaap::postgres::InvokePgKernelCall([&]() {
							RuntimeAcquireExternalBytes(ctx, charge, "hybrid string chunk");
						});
						state.chunk_charged_bytes += charge;
					}
					out.string_col(slot)[dst] = out.store_column_string_bytes(
						slot, in.get_string_ptr(slot, row), ref.len);
				}
				break;
		}
	}
	++out.count;
}

}  // namespace

/* ----------------------------------------------------------------
 * Role 2: ExecHashJoinProbe (Pure Streaming Probe Mid-Operator)
 * ---------------------------------------------------------------- */

int ExecHashJoinProbe::MaxThreads(ExecCtx &ctx) const {
	return join_->MaxThreads(ctx);
}

std::unique_ptr<OperatorState> ExecHashJoinProbe::GetOperatorState(ExecCtx &ctx) {
	auto *p = PayloadFromOp(ctx, *this);
	auto *build = BuildPayload(ctx, *join_);
	if (p == nullptr || !p->hybrid || build == nullptr || !build->finalized)
		YAAP_ERROR("pg_yaap: hybrid hash join probe ran before build preparation completed");
	auto state = std::make_unique<HybridProbeState>(ctx, *join_, build, p);
	state->stream_join = join_->GetOperatorState(ctx);
	if (DsaPointerIsValid(p->initial_batch_dp))
		join_->SetProbeBatch(*state->stream_join, p->initial_batch_dp);
	return state;
}

OperatorResultType ExecHashJoinProbe::Execute(ExecCtx &ctx, PipelineChunk &in,
                                              PipelineChunk &out, OperatorState &op_state) {
	auto &state = static_cast<HybridProbeState &>(op_state);
	auto *p = state.payload;
	if (!HybridLive(ctx, p))
		return OperatorResultType::FINISHED;
	OperatorResultType result = OperatorResultType::NEED_MORE_INPUT;
	if (!state.have_stream_input) {
		const uint16_t in_logical = in.logical_count();
		if (in_logical == 0) {
			out.reset();
			return OperatorResultType::NEED_MORE_INPUT;
		}
		auto &global = state.writer_global;
		auto &local = state.writer_local;
		const uint64_t all = p->partitions == 64 ? UINT64_MAX : (UINT64_C(1) << p->partitions) - 1;
		uint16_t direct_rows = 0;
		local.selection_count = 0;
		if (p->initial_mask == all) {
			/* All partitions fit: probe the original input (preserving any
			 * lazy SelectionVector, Dictionary, or Constant vectors). */
			state.stream_input = &in;
			direct_rows = in_logical;
		} else {
			if (in.has_any_dictionary())
				in.materialize_dictionaries();
			if (in.has_any_constant())
				in.materialize_constants();
			if (p->initial_mask == 0) {
				state.stream_input = nullptr;
				for (uint16_t lrow = 0; lrow < in_logical; ++lrow)
					local.selection[local.selection_count++] = in.physical_row(lrow);
			} else {
				if (state.chunk_charged_bytes > sizeof(PipelineChunk)) {
					buffer::YaapBufferReleaseExternalBytes(
						state.buffer_budget, state.chunk_charged_bytes - sizeof(PipelineChunk));
					state.chunk_charged_bytes = sizeof(PipelineChunk);
				}
				state.stream_chunk->reset();
				uint64_t batch_hashes[PIPELINE_DEFAULT_CHUNK_SIZE];
				HashGroupBatchLogical(global.keys, in, batch_hashes);
				for (uint16_t lrow = 0; lrow < in_logical; ++lrow) {
					const uint16_t prow = in.physical_row(lrow);
					if ((lrow & 1023u) == 0)
						yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
					const uint32_t part = Partition(batch_hashes[lrow], global.build);
					if ((p->initial_mask >> part) & 1u)
						CopyHybridInputRow(ctx, *join_, state, global.layout, in, prow, *state.stream_chunk);
					else
						local.selection[local.selection_count++] = prow;
				}
				state.stream_input = state.stream_chunk.get();
				direct_rows = state.stream_chunk->count;
			}
		}
		if (local.selection_count != 0) {
			local.selected = true;
			AppendDeferredProbeRows(ctx, global, local, in);
			local.selected = false;
		}
		state.have_stream_input = direct_rows != 0;
	}
	if (state.have_stream_input) {
		result = join_->Execute(ctx, *state.stream_input, out, *state.stream_join);
		if (result == OperatorResultType::NEED_MORE_INPUT) {
			state.have_stream_input = false;
			if (state.stream_input == state.stream_chunk.get()) {
				if (state.chunk_charged_bytes > sizeof(PipelineChunk)) {
					buffer::YaapBufferReleaseExternalBytes(
						state.buffer_budget, state.chunk_charged_bytes - sizeof(PipelineChunk));
					state.chunk_charged_bytes = sizeof(PipelineChunk);
				}
				state.stream_chunk->reset();
			}
			state.stream_input = nullptr;
		}
	}
	return result;
}

OperatorResultType ExecHashJoinProbe::FinalExecute(ExecCtx &ctx, PipelineChunk &out,
                                                   OperatorState &op_state) {
	(void) out;
	auto &state = static_cast<HybridProbeState &>(op_state);
	auto *p = state.payload;
	if (!HybridLive(ctx, p))
		return OperatorResultType::FINISHED;
	if (!state.eof_published) {
		if (state.have_stream_input)
			YAAP_ERROR("pg_yaap: hybrid EOF reached with resumable output pending");
		PublishLocalDeferredProbeChains(ctx, state.writer_global, state.writer_local);
		state.stream_join.reset();
		state.stream_chunk.reset();
		state.stream_input = nullptr;
		buffer::YaapBufferReleaseExternalBytes(state.buffer_budget, state.chunk_charged_bytes);
		state.chunk_charged_bytes = 0;
		state.eof_published = true;
	}
	return OperatorResultType::NEED_MORE_INPUT;
}

void ExecHashJoinProbe::OnPipelineShortCircuited(ExecCtx &ctx) {
	if (!this->IsZeroOutputShortCircuited(ctx))
		return;
	if (auto *p = PayloadFromOp(ctx, *this); p != nullptr && !p->consumed) {
		pg_atomic_write_u32(&p->abandoned, 1);
		p->stage_phase = HybridStagePhase::COMPLETE;
	}
}

void ExecHashJoinProbe::ReleaseAtQueryEnd(ExecCtx &ctx) {
	ReleaseHashJoinProbePayloadAtQueryEnd(ctx, *join_);
	join_->ReleaseBuildPayloadAtQueryEnd(ctx);
}

/* ----------------------------------------------------------------
 * Role 3: ExecHashJoinSource (Genuine Child Source Pipeline Operator)
 * ---------------------------------------------------------------- */

int ExecHashJoinSource::MaxThreads(ExecCtx &ctx) const {
	return join_->MaxThreads(ctx);
}

SourceWavePlan
ExecHashJoinSource::PlanNextSourceWave(ExecCtx &ctx,
                                       uint32_t max_prep_workers,
                                       uint32_t max_emit_workers,
                                       bool sink_saturated) {
	return PlanHashJoinSourceNextWave(
		ctx, *this, *join_, max_prep_workers, max_emit_workers, sink_saturated);
}

void
ExecHashJoinSource::ExecuteOperatorWorkTask(ExecCtx &ctx,
                                            uint8_t op_work_kind,
                                            uint16_t generation,
                                            uint32_t task_index,
                                            uint32_t partition_id) {
	(void) generation;
	(void) task_index;
	(void) partition_id;
	ExecuteHashJoinSourceWorkTask(ctx, *this, *join_, op_work_kind);
}

std::unique_ptr<GlobalSourceState> ExecHashJoinSource::GetGlobalSourceState(ExecCtx &ctx) {
	auto global = std::make_unique<ProbeSourceGlobal>();
	global->payload = PayloadFromOp(ctx, *this);
	global->build = BuildPayload(ctx, *join_);
	if (global->payload == nullptr ||
	    (!global->payload->consumed && global->build == nullptr))
		YAAP_ERROR("pg_yaap: hybrid hash join source ran before probe state initialization");
	global->layout = DsaPointerIsValid(global->payload->layout_dp)
		? static_cast<const TupleDataLayout *>(dsa_get_address(ctx.dsa, global->payload->layout_dp))
		: nullptr;
	return global;
}

std::unique_ptr<LocalSourceState>
ExecHashJoinSource::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &state) {
	auto &global = static_cast<ProbeSourceGlobal &>(state);
	auto *p = global.payload;
	const dsa_pointer build_arena_dp = global.build != nullptr
		? global.build->segment_arena_dp
		: InvalidDsaPointer;
	const dsa_pointer probe_arena_dp = p != nullptr ? p->arena_dp : InvalidDsaPointer;
	auto local = std::make_unique<ProbeSourceLocal>(ctx, build_arena_dp, probe_arena_dp);
	local->payload = p;
	if (p == nullptr || !HybridLive(ctx, p))
		return local;
	if (p->stage_phase == HybridStagePhase::DRAIN_INITIAL_UNMATCHED ||
	    p->stage_phase == HybridStagePhase::BATCH_UNMATCHED) {
		local->is_unmatched_scan = true;
		local->batch_dp = (p->stage_phase == HybridStagePhase::DRAIN_INITIAL_UNMATCHED)
			? p->initial_batch_dp
			: p->current_batch_dp;
		local->join_state = join_->GetOperatorState(ctx);
	}
	return local;
}

SourceResultType
ExecHashJoinSource::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) {
	auto &global = static_cast<ProbeSourceGlobal &>(input.global_state);
	auto &local = static_cast<ProbeSourceLocal &>(input.local_state);
	auto *p = global.payload;
	if (p == nullptr || p->consumed || !HybridLive(ctx, p))
		return SourceResultType::FINISHED;

	if (local.is_unmatched_scan) {
		if (!DsaPointerIsValid(local.batch_dp) || local.join_state == nullptr)
			return SourceResultType::FINISHED;
		auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, local.batch_dp));
		while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE) {
			if (local.unmatched_cursor >= local.unmatched_end) {
				if (!HybridLive(ctx, p))
					break;
				const uint32_t start = pg_atomic_fetch_add_u32(
					&batch->unmatched_cursor, PIPELINE_DEFAULT_CHUNK_SIZE);
				if (start >= batch->row_count)
					break;
				local.unmatched_cursor = start;
				local.unmatched_end = std::min(batch->row_count, start + PIPELINE_DEFAULT_CHUNK_SIZE);
			}
			join_->DrainBuildResultRows(ctx, local.batch_dp,
				local.unmatched_cursor, local.unmatched_end,
				*local.join_state, out);
		}
		return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
	}

	if (p->stage_phase != HybridStagePhase::BATCH_PROBE)
		return SourceResultType::FINISHED;

	SourceResultType result = SourceResultType::FINISHED;
	struct ProbeSourceErrorGuard {
		ProbeSourceLocal *local_ptr = nullptr;
		bool committed = false;
		~ProbeSourceErrorGuard() noexcept
		{
			if (!committed && local_ptr != nullptr)
			{
				try
				{
					local_ptr->ReleaseReads();
					local_ptr->spill.Close();
				}
				catch (...)
				{
				}
			}
		}
	} err_guard{&local, false};

	for (;;) {
		yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
		if (!HybridLive(ctx, p))
			break;
		if (local.partition == UINT32_MAX) {
			const auto claim = ClaimPair(ctx, *join_, global, local);
			if (claim == PairClaimResult::EXHAUSTED)
				break;
			if (Pairs(ctx, p)[local.partition].rows == 0) {
				CompletePair(ctx, global, local);
				continue;
			}
		}
		if (local.have_input) {
			const auto r = join_->Execute(ctx, *local.chunk, out, *local.join_state);
			if (r == OperatorResultType::HAVE_MORE_OUTPUT) {
				result = SourceResultType::HAVE_MORE_OUTPUT;
				break;
			}
			local.have_input = false;
		}
		if (ReadProbeChunk(ctx, *join_, global, local)) {
			local.have_input = true;
			continue;
		}
		CompletePair(ctx, global, local);
	}
	err_guard.committed = true;
	return result;
}

void ExecHashJoinSource::OnPipelineShortCircuited(ExecCtx &ctx) {
	if (auto *p = PayloadFromOp(ctx, *this); p != nullptr && !p->consumed) {
		pg_atomic_write_u32(&p->abandoned, 1);
		p->stage_phase = HybridStagePhase::COMPLETE;
	}
}

void ExecHashJoinSource::ReleaseAfterConsumerRun(ExecCtx &ctx) {
	auto *p = PayloadFromOp(ctx, *this);
	if (p != nullptr && !p->consumed)
		ConsumeProbePayload(ctx, *join_, p);
	join_->ReleaseBuildPayloadAfterConsumerRun(ctx);
}

void ExecHashJoinSource::ReleaseAtQueryEnd(ExecCtx &ctx) {
	ReleaseHashJoinProbePayloadAtQueryEnd(ctx, *join_);
	join_->ReleaseBuildPayloadAtQueryEnd(ctx);
}

}  // namespace pipeline
}  // namespace pg_yaap
