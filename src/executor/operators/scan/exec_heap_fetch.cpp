#include "operators/scan/exec_heap_fetch.hpp"

extern "C" {
#include "access/heapam.h"
#include "access/htup_details.h"
#include "access/tableam.h"
#include "storage/bufmgr.h"
#include "storage/predicate.h"
#include "utils/elog.h"
#include "utils/snapmgr.h"
}

#include <algorithm>

#include "postgres/compat/pg_cpp_guard.hpp"
#include "common/exec_runtime_config.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "vector/llvmjit_deform_datachunk.h"

namespace pg_yaap {
namespace pipeline {

namespace {

static inline int16_t
ResolveFetchLeafAttno(int16_t parent_attno,
                      const int16_t *attno_map,
                      uint16_t attno_map_len) noexcept
{
	if (attno_map == nullptr)
		return parent_attno;
	if (parent_attno < 1 || static_cast<uint16_t>(parent_attno) > attno_map_len)
		return 0;
	return attno_map[parent_attno - 1];
}

static inline void *
ResolveFetchSlotDataHead(PipelineChunk &chunk,
                         uint16_t slot_idx,
                         yaap::core::PhysicalType phys)
{
	using yaap::core::PhysicalType;
	switch (yaap::core::CanonicalBankType(phys))
	{
		case PhysicalType::INT8:    return static_cast<void *>(chunk.uint8_col(slot_idx));
		case PhysicalType::INT16:   return static_cast<void *>(chunk.int16_col(slot_idx));
		case PhysicalType::INT32:   return static_cast<void *>(chunk.int32_col(slot_idx));
		case PhysicalType::UINT32:  return static_cast<void *>(chunk.uint32_col(slot_idx));
		case PhysicalType::INT64:   return static_cast<void *>(chunk.int64_col(slot_idx));
		case PhysicalType::INT128:  return static_cast<void *>(chunk.int128_col(slot_idx));
		case PhysicalType::FLOAT32: return static_cast<void *>(chunk.float32_col(slot_idx));
		case PhysicalType::FLOAT64: return static_cast<void *>(chunk.double_col(slot_idx));
		case PhysicalType::STRING:  return static_cast<void *>(chunk.string_col(slot_idx));
		default:
			YAAP_ERROR("pg_yaap: unsupported storage_phys=%u in ExecHeapFetch deform binding",
			     static_cast<unsigned>(phys));
	}
}

static bool
BuildFetchDeformProgram(const SchemaDescriptor *schema,
                        const int16_t *attno_map,
                        uint16_t attno_map_len,
                        DeformProgram &program)
{
	program.reset();
	if (schema == nullptr || schema->n_columns > kDataChunkMaxSlots)
		return false;
	const uint16_t n = schema->n_columns;
	program.reserve(n);
	for (uint16_t s = 0; s < n; ++s)
	{
		const ColumnSchema &col = schema->columns[s];
		const int16_t leaf_attno = ResolveFetchLeafAttno(col.src_attno, attno_map, attno_map_len);
		if (leaf_attno <= 0)
			return false;
		yaap::postgres::PgDeformSpec spec{};
		if (!yaap::postgres::BuildPgDeformSpec(
				col.codec,
				col.host_type_tag(),
				col.derived_typlen(),
				col.storage_phys,
				ColumnSchemaIsSingleByteChar(col),
				ColumnSchemaIsDecimal(col),
				col.logical_type,
				spec))
			return false;
		program.add_target(static_cast<int>(leaf_attno) - 1,
		                   static_cast<int>(s),
		                   spec.kind,
		                   spec.fixed_byte_len,
		                   col.chunk_slot,
		                   col.host_type_mod());
	}
	program.finalize();
	return true;
}

struct FetchReq {
	uint64_t raw_u64;
	uint16_t out_row;
};

}  /* namespace */

HeapFetchOperatorState::~HeapFetchOperatorState()
{
	single_cache.deformer.reset();
	if (single_cache.jit_context != nullptr)
	{
		pg_yaap_release_llvm_jit_context(single_cache.jit_context);
		single_cache.jit_context = nullptr;
	}
	if (single_cache.rel != nullptr)
	{
		Relation rel = single_cache.rel;
		single_cache.rel = nullptr;
		single_cache.tupdesc = nullptr;
		yaap::postgres::InvokePgCleanupNoThrow([&]() {
			relation_close(rel, AccessShareLock);
		});
	}
	for (auto &pc : part_caches)
	{
		pc.deformer.reset();
		if (pc.jit_context != nullptr)
		{
			pg_yaap_release_llvm_jit_context(pc.jit_context);
			pc.jit_context = nullptr;
		}
		if (pc.rel != nullptr)
		{
			Relation rel = pc.rel;
			pc.rel = nullptr;
			pc.tupdesc = nullptr;
			yaap::postgres::InvokePgCleanupNoThrow([&]() {
				relation_close(rel, AccessShareLock);
			});
		}
	}
}

std::unique_ptr<OperatorState>
ExecHeapFetch::GetOperatorState(ExecCtx &ctx)
{
	auto st = MakePgUnique<HeapFetchOperatorState>(ctx.mcxt, ctx.mcxt);
	if (is_partitioned_ && n_partitions_ > 0)
	{
		st->part_caches.reserve(n_partitions_);
		for (uint32_t i = 0; i < n_partitions_; ++i)
			st->part_caches.emplace_back(ctx.mcxt);
	}
	if (fetch_schema_ != nullptr && fetch_schema_->n_columns > 0)
	{
		st->cols_data.assign(fetch_schema_->n_columns, nullptr);
		st->cols_validity.assign(fetch_schema_->n_columns, nullptr);
	}
	return st;
}

HeapFetchOperatorState::PartFetchCache &
ExecHeapFetch::GetOrOpenPartitionCache(HeapFetchOperatorState &op_state,
                                       uint16_t part_idx,
                                       MemoryContext mcxt) const
{
	if (!is_partitioned_)
	{
		auto &pc = op_state.single_cache;
		if (!pc.initialized)
		{
			pc.rel = yaap::postgres::InvokePgKernelCall([&]() {
				return relation_open(relid_, AccessShareLock);
			});
			pc.tupdesc = RelationGetDescr(pc.rel);
			if (!BuildFetchDeformProgram(fetch_schema_, nullptr, 0, pc.deform_program))
				YAAP_ERROR("pg_yaap: ExecHeapFetch failed to build projection deform program");
			pc.deformer = MakePgUnique<DataChunkDeformer>(mcxt, mcxt, pc.tupdesc, &pc.deform_program);
			pc.initialized = true;
		}
		return pc;
	}

	if (partitions_ == nullptr || part_idx >= n_partitions_ || part_idx >= op_state.part_caches.size())
		YAAP_ERROR("pg_yaap: ExecHeapFetch partition index %u out of range (%u)",
		     static_cast<unsigned>(part_idx), static_cast<unsigned>(n_partitions_));

	auto &pc = op_state.part_caches[part_idx];
	if (!pc.initialized)
	{
		const SeqScanPartitionDesc &pdesc = partitions_[part_idx];
		const int16_t *attno_map = (pdesc.n_attno_map > 0 && pdesc.attno_map_byte_delta > 0)
			? reinterpret_cast<const int16_t *>(
				reinterpret_cast<const uint8_t *>(&pdesc) + pdesc.attno_map_byte_delta)
			: nullptr;
		pc.rel = yaap::postgres::InvokePgKernelCall([&]() {
			return relation_open(pdesc.relid, AccessShareLock);
		});
		pc.tupdesc = RelationGetDescr(pc.rel);
		if (!BuildFetchDeformProgram(fetch_schema_, attno_map, pdesc.n_attno_map, pc.deform_program))
			YAAP_ERROR("pg_yaap: ExecHeapFetch failed to build partition projection deform program");
		pc.deformer = MakePgUnique<DataChunkDeformer>(mcxt, mcxt, pc.tupdesc, &pc.deform_program);
		pc.initialized = true;
	}
	return pc;
}

OperatorResultType
ExecHeapFetch::ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state)
{
	auto &op_state = static_cast<HeapFetchOperatorState &>(state);
	if (chunk.logical_count() == 0)
	{
		chunk.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	if (chunk.has_selection || chunk.is_encoded())
		chunk.flatten();

	const uint16_t n = chunk.count;
	if (fetch_schema_ == nullptr || fetch_schema_->n_columns == 0)
		return OperatorResultType::HAVE_MORE_OUTPUT;
	if (rowref_chunk_slot_ >= kDataChunkMaxSlots)
		YAAP_ERROR("pg_yaap: ExecHeapFetch invalid rowref_chunk_slot=%u",
		     static_cast<unsigned>(rowref_chunk_slot_));

	/* Snapshot all 64-bit HeapRowRefs before resetting deferred output slots
	 * (in case rowref_chunk_slot_ was recycled into fetch_schema_[0]). */
	const int64_t *raw_refs = chunk.try_int64_col(rowref_chunk_slot_);
	if (raw_refs == nullptr)
		YAAP_ERROR("pg_yaap: ExecHeapFetch missing INT64 rowref column at slot %u",
		     static_cast<unsigned>(rowref_chunk_slot_));

	FetchReq reqs[PIPELINE_DEFAULT_CHUNK_SIZE];
	for (uint16_t r = 0; r < n; ++r)
	{
		reqs[r].raw_u64 = static_cast<uint64_t>(raw_refs[r]);
		reqs[r].out_row = r;
	}
	std::sort(reqs, reqs + n, [](const FetchReq &a, const FetchReq &b) noexcept {
		return a.raw_u64 < b.raw_u64;
	});

	const uint16_t ncols = fetch_schema_->n_columns;
	if (op_state.cols_data.size() < ncols)
	{
		op_state.cols_data.resize(ncols, nullptr);
		op_state.cols_validity.resize(ncols, nullptr);
	}
	for (uint16_t s = 0; s < ncols; ++s)
	{
		const ColumnSchema &col = fetch_schema_->columns[s];
		if (col.chunk_slot >= kDataChunkMaxSlots)
			YAAP_ERROR("pg_yaap: ExecHeapFetch column %u has invalid chunk_slot %u",
			     static_cast<unsigned>(s), static_cast<unsigned>(col.chunk_slot));
		chunk.col(col.chunk_slot).InitializeFlat(
			yaap::core::CanonicalBankType(col.storage_phys), false);
		chunk.col(col.chunk_slot).ResetValidityAllValid();
		chunk.clear_dec_special_bit(col.chunk_slot);
		op_state.cols_data[s] = ResolveFetchSlotDataHead(chunk, col.chunk_slot, col.storage_phys);
		op_state.cols_validity[s] = &chunk.validity(col.chunk_slot);
	}

	DeformBindings bindings{};
	bindings.columns_data = op_state.cols_data.data();
	bindings.columns_validity = op_state.cols_validity.data();
	bindings.ncolumns = ncols;
	bindings.owner_chunk = &chunk;

	Snapshot snapshot = GetActiveSnapshot();
	HeapTupleHeader page_hdrs[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint16_t page_rows[PIPELINE_DEFAULT_CHUNK_SIZE];

	uint16_t idx = 0;
	while (idx < n)
	{
		if (PipelineCancelRequestedEvery(ctx, idx))
		{
			chunk.reset_lightweight();
			return OperatorResultType::FINISHED;
		}

		uint16_t part_idx = 0;
		BlockNumber blkno = InvalidBlockNumber;
		OffsetNumber first_off = InvalidOffsetNumber;
		UnpackHeapRowRef(static_cast<int64_t>(reqs[idx].raw_u64), part_idx, blkno, first_off);
		(void) first_off;

		uint16_t run_end = static_cast<uint16_t>(idx + 1u);
		while (run_end < n)
		{
			uint16_t next_part = 0;
			BlockNumber next_blk = InvalidBlockNumber;
			OffsetNumber next_off = InvalidOffsetNumber;
			UnpackHeapRowRef(static_cast<int64_t>(reqs[run_end].raw_u64), next_part, next_blk, next_off);
			(void) next_off;
			if (next_part != part_idx || next_blk != blkno)
				break;
			++run_end;
		}

		auto &pc = GetOrOpenPartitionCache(op_state, part_idx, ctx.mcxt);
		const Oid rel_oid = RelationGetRelid(pc.rel);
		const bool check_serializable = (snapshot != nullptr) &&
			CheckForSerializableConflictOutNeeded(pc.rel, snapshot);

		volatile Buffer buf = InvalidBuffer;
		volatile bool content_locked = false;
		yaap::postgres::InvokePgTryWithCleanup(
			[&]() {
				buf = ReadBuffer(pc.rel, blkno);
				LockBuffer(buf, BUFFER_LOCK_SHARE);
				content_locked = true;

				Page page = BufferGetPage(buf);
				const OffsetNumber maxoff = PageGetMaxOffsetNumber(page);
				const bool all_visible = PageIsAllVisible(page) &&
					(snapshot == nullptr || !snapshot->takenDuringRecovery);

				uint16_t page_n = 0;
				for (uint16_t k = idx; k < run_end; ++k)
				{
					uint16_t cur_part = 0;
					BlockNumber cur_blk = InvalidBlockNumber;
					OffsetNumber offnum = InvalidOffsetNumber;
					UnpackHeapRowRef(static_cast<int64_t>(reqs[k].raw_u64), cur_part, cur_blk, offnum);
					if (unlikely(offnum < FirstOffsetNumber || offnum > maxoff))
						YAAP_ERROR("pg_yaap: ExecHeapFetch invalid offnum=%u on block %u (max=%u)",
						           static_cast<unsigned>(offnum),
						           static_cast<unsigned>(blkno),
						           static_cast<unsigned>(maxoff));

					ItemId lpp = PageGetItemId(page, offnum);
					if (unlikely(!ItemIdIsNormal(lpp)))
						YAAP_ERROR("pg_yaap: ExecHeapFetch non-normal ItemId at block=%u offnum=%u",
						           static_cast<unsigned>(blkno),
						           static_cast<unsigned>(offnum));

					HeapTupleData tup{};
					tup.t_data = reinterpret_cast<HeapTupleHeader>(PageGetItem(page, lpp));
					tup.t_len = ItemIdGetLength(lpp);
					tup.t_tableOid = rel_oid;
					ItemPointerSet(&tup.t_self, blkno, offnum);

					if (!all_visible && snapshot != nullptr &&
					    unlikely(!HeapTupleSatisfiesVisibility(&tup, snapshot, buf)))
					{
						YAAP_ERROR("pg_yaap: ExecHeapFetch tuple (%u,%u) no longer visible under active snapshot",
						           static_cast<unsigned>(blkno),
						           static_cast<unsigned>(offnum));
					}
					if (unlikely(check_serializable))
					{
						yaap::postgres::InvokePgKernelCall([&]() {
							HeapCheckForSerializableConflictOut(true, pc.rel, &tup, buf, snapshot);
						});
					}

					page_hdrs[page_n] = tup.t_data;
					page_rows[page_n] = reqs[k].out_row;
					++page_n;
				}

				/* Release BUFFER_LOCK_SHARE while retaining the buffer pin so external
				 * TOAST fetches (`pg_detoast_datum_packed`) never perform I/O under a
				 * buffer content lock, while the pin prevents page compaction/cleanup. */
				LockBuffer(buf, BUFFER_LOCK_UNLOCK);
				content_locked = false;

				pc.fetched_rows += page_n;
				if (!pc.jit_checked && pc.fetched_rows >= 64u && pc.deformer != nullptr)
				{
					pc.jit_checked = true;
					const YaapJitMode mode = (ctx.control != nullptr)
						? static_cast<YaapJitMode>(ctx.control->jit_mode)
						: static_cast<YaapJitMode>(static_cast<int>(pg_yaap::GetExecRuntimeConfig().jit_mode));
					if (mode != YAAP_JIT_OFF && pc.deform_program.ntargets >= 2)
					{
						JitDeformFunc fn = nullptr;
						void *jc = nullptr;
						const char *err = nullptr;
						uint64_t compile_ns = 0;
						bool cache_hit = false;
						if (pg_yaap_try_compile_jit_deform_to_datachunk(pc.tupdesc,
						                                                &pc.deform_program,
						                                                &fn,
						                                                &jc,
						                                                &err,
						                                                nullptr,
						                                                &compile_ns,
						                                                &cache_hit) &&
						    fn != nullptr)
						{
							pc.jit_context = jc;
							pc.deformer->set_jit_func(fn);
							if (ctx.control != nullptr)
							{
								pg_atomic_fetch_add_u32(&ctx.control->jit_compiled_count, 1);
								if (cache_hit)
									pg_atomic_fetch_add_u32(&ctx.control->jit_cache_hit_count, 1);
								else if (compile_ns > 0)
									pg_atomic_fetch_add_u64(&ctx.control->jit_compile_ns, compile_ns);
							}
						}
					}
				}
				pc.deformer->deform_tuple_headers_indexed(page_hdrs, page_rows, page_n, bindings);
			

			ReleaseBuffer(buf);
			buf = InvalidBuffer;
					},
			[&]() {
			if (BufferIsValid(buf))
			{
				if (content_locked)
					LockBuffer(buf, BUFFER_LOCK_UNLOCK);
				ReleaseBuffer(buf);
			}
					});

		idx = run_end;
	}

	return OperatorResultType::HAVE_MORE_OUTPUT;
}

OperatorResultType
ExecHeapFetch::Execute(ExecCtx &ctx,
                       PipelineChunk &in,
                       PipelineChunk &out,
                       OperatorState &state)
{
	auto &op_state = static_cast<HeapFetchOperatorState &>(state);
	if (op_state.current_input_drained)
	{
		op_state.current_input_drained = false;
		out.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	out.Reference(in);
	const OperatorResultType res = ExecuteInPlace(ctx, out, state);
	op_state.current_input_drained = (res == OperatorResultType::HAVE_MORE_OUTPUT);
	return res;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
