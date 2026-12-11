#include "operators/scan/exec_seq_scan.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/dsm_control.hpp"

extern "C" {
#include "access/heapam.h"
#include "access/htup_details.h"
#include "access/tableam.h"
#include "common/hashfn.h"
#include "common/pg_prng.h"
#include "executor/tuptable.h"
#include "executor/instrument.h"
#include "fmgr.h"
#include "storage/bufmgr.h"
#include "storage/predicate.h"
#include "storage/read_stream.h"
#include "utils/date.h"
#include "utils/elog.h"
#include "utils/numeric.h"
#include "utils/snapmgr.h"
#include "varatt.h"
#include "postgres/compat/pg_yaap_guc.h"
}

#include <algorithm>
#include <cmath>
#include <string_view>

#include "runtime/cancel.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "operators/scan/exec_seq_scan_page_prepare.hpp"
#include "operators/sort_window/exec_top_n.hpp"
#include "row_store/prefix_sort.hpp"
#include "operators/scan/exec_seq_scan_read_stream.hpp"
#include "vector/llvmjit_deform_datachunk.h"

namespace pg_yaap {
namespace pipeline {

namespace {

static SeqScanSharedPayload *
ResolveSeqScanPayload(ExecCtx &ctx, dsa_pointer dp)
{
	if (!DsaPointerIsValid(dp))
		return nullptr;
	return static_cast<SeqScanSharedPayload *>(dsa_get_address(ctx.dsa, dp));
}

static inline bool
SeqScanTraceEnabled(const ExecCtx &ctx)
{
	return ctx.control != nullptr &&
		pg_atomic_read_u32(&ctx.control->trace_execution_path) != 0;
}

static inline YaapJitMode
SeqScanJitMode(const ExecCtx &ctx)
{
	/* The session GUC is not propagated to PostgreSQL bgworker processes. */
	const int raw = ctx.control != nullptr
		? static_cast<int>(ctx.control->jit_mode)
		: pg_yaap_jit_mode;
	if (raw == YAAP_JIT_REQUIRED)
		return YAAP_JIT_REQUIRED;
	if (raw == YAAP_JIT_OFF)
		return YAAP_JIT_OFF;
	return YAAP_JIT_AUTO;
}

static constexpr BlockNumber kMinBlocksForSeqScanJit = 32768;

static inline bool
ShouldCompileSeqScanJit(const ExecCtx &ctx, const SeqScanGlobalState &global)
{
	const YaapJitMode mode = SeqScanJitMode(ctx);
	if (mode == YAAP_JIT_OFF)
		return false;
	if (mode == YAAP_JIT_REQUIRED)
		return true;
	return global.shared != nullptr &&
		global.shared->total_blocks >= kMinBlocksForSeqScanJit;
}

static void
LogSeqScanDeformerJitDecision(const ExecCtx &ctx,
							 const char *kind,
							 const DeformProgram &program,
							 bool compiled,
							 uint64_t compile_ns,
							 bool cache_hit,
							 const char *reason)
{
	if (!pg_yaap_trace_hooks && !SeqScanTraceEnabled(ctx))
		return;
	elog(LOG,
		 "pg_yaap: SeqScan %s deformer worker=%d targets=%d last_att=%d method=%s compile_ms=%.2f cache_hit=%d%s%s",
		 kind,
		 ctx.worker_index,
		 program.ntargets,
		 program.last_att_index,
		 compiled ? "LLVM JIT" : "Generic",
		 static_cast<double>(compile_ns) / 1e6,
		 cache_hit ? 1 : 0,
		 (reason != nullptr && reason[0] != '\0') ? " reason=" : "",
		 (reason != nullptr && reason[0] != '\0') ? reason : "");
}

static void
TryAttachSeqScanJitDeformer(const ExecCtx &ctx,
                            const SeqScanGlobalState &global,
                            TupleDesc tupdesc,
                            const DeformProgram &program,
                            DataChunkDeformer &deformer,
                            JitDeformFunc &out_fn,
                            JitDeformBatchFunc &out_batch_fn,
                            void *&out_ctx,
                            const char *role_name)
{
	bool compiled = false;
	bool cache_hit = false;
	uint64_t compile_ns = 0;
	const char *reason = nullptr;
	const YaapJitMode mode = SeqScanJitMode(ctx);
	const bool should_compile = ShouldCompileSeqScanJit(ctx, global);

	if (should_compile)
	{
		JitDeformFunc      fn = nullptr;
		JitDeformBatchFunc batch_fn = nullptr;
		void              *jc = nullptr;
		const char        *err = nullptr;
		if (pg_yaap_try_compile_jit_deform_to_datachunk(tupdesc,
		                                                &program,
		                                                &fn,
		                                                &jc,
		                                                &err,
		                                                &batch_fn,
		                                                &compile_ns,
		                                                &cache_hit) &&
		    fn != nullptr)
		{
			compiled = true;
			out_fn = fn;
			out_batch_fn = batch_fn;
			out_ctx = jc;
			deformer.set_jit_func(fn);
			if (batch_fn != nullptr)
				deformer.set_jit_batch_func(batch_fn);
			if (ctx.control != nullptr)
			{
				pg_atomic_fetch_add_u32(&ctx.control->jit_compiled_count, 1);
				if (cache_hit)
					pg_atomic_fetch_add_u32(&ctx.control->jit_cache_hit_count, 1);
				else if (compile_ns > 0)
					pg_atomic_fetch_add_u64(&ctx.control->jit_compile_ns, compile_ns);
			}
		}
		else
		{
			reason = (err != nullptr && err[0] != '\0')
				? err : "compile returned false without failure reason";
		}
	}
	else if (mode == YAAP_JIT_OFF)
	{
		reason = "disabled by pg_yaap.jit = 'off'";
	}
	else
	{
		reason = "skipped below kMinBlocksForSeqScanJit";
	}

	if (!compiled)
	{
		if (ctx.control != nullptr)
			pg_atomic_fetch_add_u32(&ctx.control->generic_deform_count, 1);

		const char *detail = (reason != nullptr && reason[0] != '\0')
			? reason : "unknown reason";
		if (mode == YAAP_JIT_REQUIRED)
		{
			ereport(ERROR,
					(errmsg("pg_yaap: pg_yaap.jit = 'required' failed for SeqScan %s deformer (worker=%d): %s",
							role_name,
							ctx.worker_index,
							detail)));
		}
		if (should_compile)
		{
			static bool warned_seqscan_jit_fallback = false;
			if (!warned_seqscan_jit_fallback)
			{
				warned_seqscan_jit_fallback = true;
				ereport(WARNING,
						(errmsg("pg_yaap: SeqScan deform JIT unavailable/failed (worker=%d), falling back to Generic deformer: %s",
								ctx.worker_index,
								detail)));
			}
		}
	}
	LogSeqScanDeformerJitDecision(ctx, role_name, program, compiled, compile_ns, cache_hit, reason);
}



static uint32
ComputeMaxThreadsFromPayload(const SeqScanSharedPayload *shared, const ExecCtx &ctx)
{
	if (shared == nullptr || shared->total_blocks == 0)
		return 1;

	uint32 want = (uint32) std::min<uint64>(shared->total_blocks, (uint64) UINT32_MAX);
	return (uint32) std::max(1, std::min(static_cast<int>(ExecutionWorkerCount(ctx)), (int) want));
}

/*
 * Map planner-published per-column schema metadata onto the deformer's
 * physical PgDeformKind. Delegates PG OID / codec classification cleanly
 * to the PostgreSQL adapter's BuildPgDeformSpec().
 */
static inline bool
MapColumnToDeformKind(const ColumnSchema &col,
                      yaap::postgres::PgDeformKind &out_kind,
                      uint16_t &out_fixed_len)
{
	yaap::postgres::PgDeformSpec spec{};
	if (!yaap::postgres::BuildPgDeformSpec(
			col.codec,
			static_cast<uint32_t>(col.type_oid),
			col.typlen,
			col.storage_phys,
			ColumnSchemaIsSingleByteChar(col),
			ColumnSchemaIsDecimal(col),
			col.logical_type,
			spec))
		return false;
	out_kind = spec.kind;
	out_fixed_len = spec.fixed_byte_len;
	return true;
}

static inline void *
ResolveChunkSlotDataHead(PipelineChunk &chunk, uint16_t slot_idx, yaap::core::PhysicalType phys)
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
			elog(ERROR, "pg_yaap: unsupported storage_phys=%u in SeqScan deform binding",
			     static_cast<unsigned>(phys));
	}
}

/*
 * Build per-schema-column DeformBindings for the given output chunk.
 * Invariant: BuildDeformProgramFromSchema stamps target.dst_col with the
 * source schema column index (NOT chunk_slot), and the deformer writes
 * bindings.columns_data[dst_col]. We therefore index bindings by schema
 * column index s in [0, n_columns), and route each schema column to its
 * per-storage chunk array via columns[s].chunk_slot + storage_phys.
 *
 * Heads point at row 0; the deformer offsets by row_idx.
 */
static inline void
BuildDeformBindings(const SchemaDescriptor *out_schema,
                    SeqScanLocalState &local,
                    PipelineChunk &out,
                    DeformBindings &bindings)
{
	const uint16_t n = out_schema->n_columns;
	if (n > kDataChunkMaxSlots)
		elog(ERROR, "pg_yaap: SeqScan projection schema has too many columns (%u)",
		     static_cast<unsigned>(n));
	if (local.proj_cols_data.size() < n)
	{
		local.proj_cols_data.resize(n, nullptr);
		local.proj_cols_validity.resize(n, nullptr);
	}
	bindings.columns_data = n > 0 ? local.proj_cols_data.data() : nullptr;
	bindings.columns_validity = n > 0 ? local.proj_cols_validity.data() : nullptr;
	bindings.ncolumns = n;
	bindings.owner_chunk = &out;
	for (uint16_t s = 0; s < n; ++s)
	{
		const ColumnSchema &col = out_schema->columns[s];
		const uint16_t      slot_idx = col.chunk_slot;
		if (slot_idx >= kDataChunkMaxSlots)
			elog(ERROR,
			     "pg_yaap: SeqScan projection column %u has invalid chunk slot %u",
			     static_cast<unsigned>(s),
			     static_cast<unsigned>(slot_idx));
		bindings.columns_data[s]  = ResolveChunkSlotDataHead(out, slot_idx, col.storage_phys);
		bindings.columns_validity[s] = &out.validity(slot_idx);
	}
}

static inline int16_t
ResolveLeafAttno(int16_t parent_attno,
                 const int16_t *attno_map,
                 uint16_t attno_map_len) noexcept
{
	if (attno_map == nullptr)
		return parent_attno;
	if (parent_attno < 1 || static_cast<uint16_t>(parent_attno) > attno_map_len)
		return 0;
	return attno_map[parent_attno - 1];
}

static bool
MapFilterInputToDeformKind(const FilterInputDesc &input,
                           int16_t leaf_attno,
                           TupleDesc tupdesc,
                           yaap::postgres::PgDeformKind &out_kind,
                           uint16_t &out_fixed_len)
{
	out_fixed_len = 0;
	if (leaf_attno <= 0)
		return false;

	Form_pg_attribute attr = (tupdesc != nullptr && leaf_attno <= tupdesc->natts)
		? TupleDescAttr(tupdesc, leaf_attno - 1)
		: nullptr;
	yaap::postgres::PgDeformSpec spec{};
	if (!yaap::postgres::BuildPgDeformSpecFromAttr(
			attr != nullptr ? static_cast<uint32_t>(attr->atttypid) : 0u,
			attr != nullptr ? attr->attlen : 0,
			attr != nullptr ? attr->attbyval : false,
			attr != nullptr,
			input.source_phys,
			input.source_is_single_byte_char(),
			input.source_is_decimal(),
			spec))
		return false;
	out_kind = spec.kind;
	out_fixed_len = spec.fixed_byte_len;
	return true;
}

static bool
BuildSinglePassDeformProgram(const SchemaDescriptor *out_schema,
                             const FilterInputDesc *filter_inputs,
                             uint16_t n_filter_inputs,
                             TupleDesc tupdesc,
                             MemoryContext parent_mcxt,
                             SeqScanLocalState &local)
{
	if (out_schema == nullptr || out_schema->n_columns == 0 ||
	    filter_inputs == nullptr || n_filter_inputs == 0 ||
	    n_filter_inputs > kDataChunkMaxSlots ||
	    !local.filter_eval.initialized)
		return false;

	local.single_pass_deform_program.reset();
	local.single_pass_extra_bindings.clear();

	const uint16_t n_proj = out_schema->n_columns;
	if (n_proj > kDataChunkMaxSlots)
		return false;

	uint16_t max_proj_slot = 0;
	for (uint16_t s = 0; s < n_proj; ++s)
	{
		if (out_schema->columns[s].chunk_slot >= kDataChunkMaxSlots)
			return false;
		if (out_schema->columns[s].chunk_slot > max_proj_slot)
			max_proj_slot = out_schema->columns[s].chunk_slot;
	}

	const size_t used_slots_cap = std::min<size_t>(
		kDataChunkMaxSlots,
		static_cast<size_t>(max_proj_slot) + static_cast<size_t>(n_filter_inputs) + 1u);
	std::vector<uint8_t> used_slots(used_slots_cap, 0);
	std::vector<uint16_t> slot_map(n_filter_inputs, 0);
	local.single_pass_deform_program.reserve(static_cast<size_t>(n_proj) + n_filter_inputs);

	for (uint16_t s = 0; s < n_proj; ++s)
	{
		const ColumnSchema &col = out_schema->columns[s];
		yaap::postgres::PgDeformKind kind;
		uint16_t fixed_len = 0;
		const int16_t leaf_attno = ResolveLeafAttno(col.src_attno, local.attno_map, local.attno_map_len);
		if (leaf_attno <= 0 || col.chunk_slot >= used_slots.size() ||
		    !MapColumnToDeformKind(col, kind, fixed_len))
			return false;
		used_slots[col.chunk_slot] = 1;
		local.single_pass_deform_program.add_target(
			(int) leaf_attno - 1, (int) s, kind, fixed_len, col.chunk_slot);
	}

	uint16_t next_target_idx = n_proj;
	size_t next_free_cursor = 0;
	for (uint16_t i = 0; i < n_filter_inputs; ++i)
	{
		const FilterInputDesc &fi = filter_inputs[i];

		int matched_slot = -1;
		for (uint16_t s = 0; s < n_proj; ++s)
		{
			const ColumnSchema &col = out_schema->columns[s];
			if (col.src_attno == fi.attno &&
				col.storage_phys == fi.source_phys &&
				ColumnSchemaIsDecimal(col) == fi.source_is_decimal() &&
				ColumnSchemaIsSingleByteChar(col) == fi.source_is_single_byte_char())
			{
				matched_slot = col.chunk_slot;
				break;
			}
		}
		if (matched_slot >= 0)
		{
			slot_map[i] = static_cast<uint16_t>(matched_slot);
			continue;
		}

		if (next_target_idx >= kDataChunkMaxSlots)
			return false;

		while (next_free_cursor < used_slots.size() && used_slots[next_free_cursor] != 0)
			++next_free_cursor;
		if (next_free_cursor >= used_slots.size() || next_free_cursor >= kDataChunkMaxSlots)
			return false;
		const uint16_t free_slot = static_cast<uint16_t>(next_free_cursor);
		used_slots[next_free_cursor++] = 1;

		yaap::postgres::PgDeformKind kind;
		uint16_t fixed_len = 0;
		const int16_t leaf_attno = ResolveLeafAttno(fi.attno, local.attno_map, local.attno_map_len);
		if (leaf_attno <= 0 ||
		    !MapFilterInputToDeformKind(fi, leaf_attno, tupdesc, kind, fixed_len))
			return false;
		local.single_pass_deform_program.add_target(
			(int) leaf_attno - 1, (int) next_target_idx, kind, fixed_len, free_slot);
		local.single_pass_extra_bindings.push_back(
			SeqScanLocalState::SinglePassExtraBinding{
				free_slot,
				fi.source_phys
			});
		slot_map[i] = free_slot;
		++next_target_idx;
	}

	local.single_pass_deform_program.finalize();
	local.single_pass_cols_data.assign(next_target_idx, nullptr);
	local.single_pass_cols_validity.assign(next_target_idx, nullptr);

	yaap::core::ExprProgram remapped;
	remapped.CopyOwnedFrom(local.filter_eval.local_program);
	for (yaap::core::SerializedExprStep &step : remapped.steps)
	{
		const uint8_t n_inline =
			std::min<uint8_t>(step.n_args, yaap::core::kExprStepInlineArgs);
		for (uint8_t k = 0; k < n_inline; ++k)
		{
			if (!yaap::core::IsExprScratchSlot(step.inline_args[k].slot) &&
			    step.inline_args[k].slot < n_filter_inputs)
				step.inline_args[k].slot = slot_map[step.inline_args[k].slot];
		}
		Assert(yaap::core::IsExprScratchSlot(step.out.slot));
	}
	for (yaap::core::StepOperand &arg : remapped.extra_args)
	{
		if (!yaap::core::IsExprScratchSlot(arg.slot) && arg.slot < n_filter_inputs)
			arg.slot = slot_map[arg.slot];
	}
	for (yaap::core::BoundExprDesc &expr : remapped.exprs)
	{
		if (expr.n_steps == 0 &&
		    !yaap::core::IsExprScratchSlot(expr.output_slot) &&
		    expr.output_slot < n_filter_inputs)
			expr.output_slot = slot_map[expr.output_slot];
	}
	local.single_pass_filter_eval.Init(parent_mcxt, remapped);
	return true;
}

static inline void
BuildSinglePassDeformBindings(const SchemaDescriptor *out_schema,
                              SeqScanLocalState &local,
                              PipelineChunk &out,
                              DeformBindings &bindings)
{
	const uint16_t base = out_schema->n_columns;
	const size_t total = static_cast<size_t>(base) + local.single_pass_extra_bindings.size();
	if (local.single_pass_cols_data.size() < total)
	{
		local.single_pass_cols_data.resize(total, nullptr);
		local.single_pass_cols_validity.resize(total, nullptr);
	}
	bindings.columns_data = total > 0 ? local.single_pass_cols_data.data() : nullptr;
	bindings.columns_validity = total > 0 ? local.single_pass_cols_validity.data() : nullptr;
	bindings.ncolumns = static_cast<int>(total);
	bindings.owner_chunk = &out;
	for (uint16_t s = 0; s < base; ++s)
	{
		const ColumnSchema &col = out_schema->columns[s];
		const uint16_t slot_idx = col.chunk_slot;
		if (slot_idx >= kDataChunkMaxSlots)
			elog(ERROR,
			     "pg_yaap: SeqScan projection column %u has invalid chunk slot %u",
			     static_cast<unsigned>(s),
			     static_cast<unsigned>(slot_idx));
		bindings.columns_data[s] = ResolveChunkSlotDataHead(out, slot_idx, col.storage_phys);
		bindings.columns_validity[s] = &out.validity(slot_idx);
	}
	for (size_t i = 0; i < local.single_pass_extra_bindings.size(); ++i)
	{
		const auto &extra = local.single_pass_extra_bindings[i];
		const size_t target_idx = static_cast<size_t>(base) + i;
		bindings.columns_data[target_idx] =
			ResolveChunkSlotDataHead(out, extra.chunk_slot, extra.storage_phys);
		bindings.columns_validity[target_idx] = &out.validity(extra.chunk_slot);
	}
}

/*
 * Build DeformProgram from SchemaDescriptor (projection side). Stamps
 * target.dst_col with the SCHEMA column index s, NOT chunk_slot —
 * matches the contract used by BuildDeformBindings above and consumed
 * by data_chunk_deform.cpp's `bindings.columns_data[t.dst_col]` writes.
 * att_index uses 0-based convention (PG's attnum-1) to match
 * TupleDescCompactAttr indexing inside DataChunkDeformer::deform_tuple_header.
 */
static bool
BuildProjDeformProgramFromSchema(const SchemaDescriptor *out_schema,
                                 const int16_t *attno_map,
                                 uint16_t attno_map_len,
                                 DeformProgram &program)
{
	program.reset();
	const uint16_t n = out_schema->n_columns;
	if (n > kDataChunkMaxSlots)
		return false;
	program.reserve(n);
	for (uint16_t s = 0; s < n; ++s)
	{
		const ColumnSchema &col = out_schema->columns[s];
		yaap::postgres::PgDeformKind kind;
		uint16_t            fixed_len = 0;
		const int16_t leaf_attno = ResolveLeafAttno(col.src_attno, attno_map, attno_map_len);
		if (leaf_attno <= 0)
			return false;
		if (!MapColumnToDeformKind(col, kind, fixed_len))
			return false;
		program.add_target((int) leaf_attno - 1, (int) s, kind, fixed_len, col.chunk_slot);
	}
	program.finalize();
	return true;
}

/* Build a filter-side DeformProgram from the published input vector.
 * Repeated predicates on the same column are deduplicated by the translator,
 * so each dst_col here corresponds to one decoded scratch slot. */
static bool
BuildFilterDeformProgram(const FilterInputDesc *inputs,
			        uint16_t n_inputs,
			        TupleDesc tupdesc,
			        const int16_t *attno_map,
			        uint16_t attno_map_len,
			        DeformProgram &program)
{
	program.reset();
	if (inputs == nullptr || n_inputs == 0 || n_inputs > kDataChunkMaxSlots)
		return false;
	program.reserve(n_inputs);

	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		const FilterInputDesc &input = inputs[i];
		const int16_t leaf_attno = ResolveLeafAttno(input.attno, attno_map, attno_map_len);
		if (leaf_attno <= 0)
			return false;

		yaap::postgres::PgDeformKind kind;
		uint16_t fixed_len = 0;
		if (!MapFilterInputToDeformKind(input, leaf_attno, tupdesc, kind, fixed_len))
			return false;
		program.add_target((int) leaf_attno - 1, (int) input.dst_col, kind, fixed_len, input.dst_col);
	}
	program.finalize();
	return true;
}

static inline void
ReleaseSeqScanPage(SeqScanLocalState &local)
{
	if (local.scan_desc != nullptr && BufferIsValid(local.scan_desc->rs_cbuf))
	{
		ReleaseBuffer(local.scan_desc->rs_cbuf);
		local.scan_desc->rs_cbuf = InvalidBuffer;
	}
	if (local.scan_desc != nullptr)
	{
		local.scan_desc->rs_cblock = InvalidBlockNumber;
		local.scan_desc->rs_ntuples = 0;
	}
	local.page_visible_index = 0;
}

static bool
LoadNextSeqScanPage(SeqScanLocalState& local, ExecCtx& ctx)
{
	Assert(local.scan_desc != nullptr);
	Assert(local.read_stream != nullptr);

	ReleaseSeqScanPage(local);
	if (PipelineCancelRequested(ctx))
		return false;
	local.scan_desc->rs_dir = ForwardScanDirection;

	local.scan_desc->rs_cbuf = read_stream_next_buffer(local.read_stream, NULL);

	if (!BufferIsValid(local.scan_desc->rs_cbuf))
	{
		local.scan_desc->rs_cblock = InvalidBlockNumber;
		local.scan_desc->rs_ntuples = 0;
		local.page_visible_index = 0;
		return false;
	}

	local.scan_desc->rs_cblock = BufferGetBlockNumber(local.scan_desc->rs_cbuf);

	{
		HeapScanDesc scan = local.scan_desc;
		Buffer buffer = scan->rs_cbuf;
		Snapshot snapshot = scan->rs_base.rs_snapshot;
		Page page;
		int lines;
		bool all_visible;
		const bool check_serializable = local.check_serializable;

		/*
		 * pg_yaap AP/Q1 path only needs page-at-a-time visibility state
		 * (rs_vistuples/rs_ntuples). PostgreSQL's heap_prepare_pagescan() also
		 * does opportunistic heap_page_prune_opt(), which shows up as hot work in
		 * xctrace but is maintenance, not scan correctness. Keep the pagemode
		 * visible-tuple contract and skip the prune step.
		 */
		Assert(scan->rs_base.rs_flags & SO_ALLOW_PAGEMODE);
		LockBuffer(buffer, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buffer);
		lines = PageGetMaxOffsetNumber(page);
		all_visible = PageIsAllVisible(page) && !snapshot->takenDuringRecovery;
		if (likely(all_visible))
		{
			if (likely(!check_serializable))
				scan->rs_ntuples = PgYaapCollectPageTuples<true, false>(scan,
																	 snapshot,
																	 page,
																	 buffer,
																	 scan->rs_cblock,
																	 lines);
			else
				scan->rs_ntuples = PgYaapCollectPageTuples<true, true>(scan,
																	snapshot,
																	page,
																	buffer,
																	scan->rs_cblock,
																	lines);
		}
		else
		{
			if (likely(!check_serializable))
				scan->rs_ntuples = PgYaapCollectPageTuples<false, false>(scan,
																  snapshot,
																  page,
																  buffer,
																  scan->rs_cblock,
																  lines);
			else
				scan->rs_ntuples = PgYaapCollectPageTuples<false, true>(scan,
																 snapshot,
																 page,
																 buffer,
																 scan->rs_cblock,
																 lines);
		}
		LockBuffer(buffer, BUFFER_LOCK_UNLOCK);
		if (local.bernoulli_sample_active && scan->rs_ntuples > 0)
		{
			if (local.sample_cutoff == 0)
			{
				scan->rs_ntuples = 0;
			}
			else
			{
				uint32 hashinput[3];
				hashinput[0] = scan->rs_cblock;
				hashinput[2] = local.sample_seed;
				int kept = 0;
				for (int idx = 0; idx < scan->rs_ntuples; ++idx)
				{
					const OffsetNumber offnum = scan->rs_vistuples[idx];
					hashinput[1] = offnum;
					const uint32 h = DatumGetUInt32(hash_any(
						reinterpret_cast<const unsigned char *>(hashinput),
						static_cast<int>(sizeof(hashinput))));
					if (static_cast<uint64_t>(h) < local.sample_cutoff)
						scan->rs_vistuples[kept++] = offnum;
				}
				scan->rs_ntuples = kept;
			}
		}
	}
	local.page_visible_index = 0;
	return true;
}

static bool
EnsureSeqScanPageLoaded(SeqScanLocalState &local, ExecCtx &ctx)
{
	while (true)
	{
		if (BufferIsValid(local.scan_desc->rs_cbuf) &&
			local.page_visible_index < local.scan_desc->rs_ntuples)
			return true;

		if (!LoadNextSeqScanPage(local, ctx))
			return false;
	}
}

/* Build filter-side DeformBindings against per-input scratch slots using
 * `source_decode_kind` so physical deform stride matches `BuildFilterDeformProgram`
 * across multi-row page batches (`filter_eval` promotes to `decode_kind` on read). */
static inline void
BuildFilterDeformBindings(const FilterInputDesc *inputs,
			         uint16_t n_inputs,
			         SeqScanLocalState &local,
			         DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE> &qchunk,
			         DeformBindings &bindings)
{
	size_t needed = n_inputs;
	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		if (static_cast<size_t>(inputs[i].dst_col) + 1u > needed)
			needed = static_cast<size_t>(inputs[i].dst_col) + 1u;
	}
	if (local.filter_cols_data.size() < needed)
	{
		local.filter_cols_data.resize(needed, nullptr);
		local.filter_cols_validity.resize(needed, nullptr);
	}
	bindings.columns_data = needed > 0 ? local.filter_cols_data.data() : nullptr;
	bindings.columns_validity = needed > 0 ? local.filter_cols_validity.data() : nullptr;
	bindings.ncolumns = static_cast<int>(needed);
	bindings.owner_chunk = &qchunk;
	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		const uint16_t dst = inputs[i].dst_col;
		bindings.columns_data[dst] = ResolveChunkSlotDataHead(qchunk, dst, inputs[i].source_phys);
		bindings.columns_validity[dst] = &qchunk.validity(dst);
	}
}

__attribute__((noinline)) static bool
ExtractRuntimeFilterKeySlow(HeapTupleHeader hdr,
                            OffsetNumber offnum,
                            Page page,
                            BlockNumber blkno,
                            Oid table_oid,
                            TupleDesc scan_tupdesc,
                            uint16_t attno,
                            yaap::core::PhysicalType storage_phys,
                            int64_t &key_val)
{
	using yaap::core::PhysicalType;
	ItemId lpp = PageGetItemId(page, offnum);
	HeapTupleData tuple;
	tuple.t_data = hdr;
	tuple.t_len = ItemIdGetLength(lpp);
	tuple.t_tableOid = table_oid;
	ItemPointerSet(&(tuple.t_self), blkno, offnum);
	bool isnull = false;
	Datum d = heap_getattr(&tuple, attno, scan_tupdesc, &isnull);
	if (isnull)
		return false;
	switch (storage_phys)
	{
		case PhysicalType::INT64:  key_val = DatumGetInt64(d); return true;
		case PhysicalType::INT32:  key_val = static_cast<int64_t>(DatumGetInt32(d)); return true;
		case PhysicalType::UINT32: key_val = static_cast<int64_t>(static_cast<uint32_t>(DatumGetObjectId(d))); return true;
		case PhysicalType::INT16:  key_val = static_cast<int64_t>(DatumGetInt16(d)); return true;
		case PhysicalType::INT8:   key_val = static_cast<int64_t>(DatumGetUInt8(d)); return true;
		default: return false;
	}
}

template <typename KeyT>
__attribute__((always_inline)) static inline bool
ExtractRuntimeFilterKeyTyped(HeapTupleHeader hdr,
                             OffsetNumber offnum,
                             Page page,
                             BlockNumber blkno,
                             Oid table_oid,
                             TupleDesc scan_tupdesc,
                             uint16_t attno,
                             int32_t attcacheoff,
                             yaap::core::PhysicalType storage_phys,
                             int64_t &key_val)
{
	const bool has_nulls = (hdr->t_infomask & HEAP_HASNULL) != 0;
	const uint32_t tup_natts = HeapTupleHeaderGetNatts(hdr);
	if (likely(!has_nulls && attcacheoff >= 0 && attno <= tup_natts))
	{
		const char *tup_base = reinterpret_cast<const char *>(hdr) + hdr->t_hoff;
		KeyT v;
		std::memcpy(&v, tup_base + attcacheoff, sizeof(KeyT));
		key_val = static_cast<int64_t>(v);
		return true;
	}
	return ExtractRuntimeFilterKeySlow(
		hdr, offnum, page, blkno, table_oid, scan_tupdesc, attno, storage_phys, key_val);
}

static inline bool
ExtractRuntimeFilterKey(HeapTupleHeader hdr,
                        OffsetNumber offnum,
                        Page page,
                        BlockNumber blkno,
                        Oid table_oid,
                        TupleDesc scan_tupdesc,
                        uint16_t attno,
                        int32_t attcacheoff,
                        yaap::core::PhysicalType storage_phys,
                        int64_t &key_val)
{
	using yaap::core::PhysicalType;
	switch (storage_phys)
	{
		case PhysicalType::INT64:
			return ExtractRuntimeFilterKeyTyped<int64_t>(
				hdr, offnum, page, blkno, table_oid, scan_tupdesc, attno, attcacheoff, storage_phys, key_val);
		case PhysicalType::INT32:
			return ExtractRuntimeFilterKeyTyped<int32_t>(
				hdr, offnum, page, blkno, table_oid, scan_tupdesc, attno, attcacheoff, storage_phys, key_val);
		case PhysicalType::UINT32:
			return ExtractRuntimeFilterKeyTyped<uint32_t>(
				hdr, offnum, page, blkno, table_oid, scan_tupdesc, attno, attcacheoff, storage_phys, key_val);
		case PhysicalType::INT16:
			return ExtractRuntimeFilterKeyTyped<int16_t>(
				hdr, offnum, page, blkno, table_oid, scan_tupdesc, attno, attcacheoff, storage_phys, key_val);
		case PhysicalType::INT8:
			return ExtractRuntimeFilterKeyTyped<uint8_t>(
				hdr, offnum, page, blkno, table_oid, scan_tupdesc, attno, attcacheoff, storage_phys, key_val);
		default:
			return false;
	}
}

static uint16_t
FilterPageHeadersByRuntimeFilters(HeapTupleHeader *hdrs,
                                  uint16_t n,
                                  Page page,
                                  OffsetNumber *offnums,
                                  BlockNumber blkno,
                                  Oid table_oid,
                                  SeqScanLocalState &local)
{
	if (n == 0 || local.n_active_runtime_filters == 0)
		return n;

	constexpr uint32_t kRuntimeFilterReprobeRows = 524288u;
	if (local.all_runtime_filters_disabled)
	{
		local.runtime_filter_reprobe_rows += n;
		if (local.runtime_filter_reprobe_rows < kRuntimeFilterReprobeRows)
			return n;
		local.runtime_filter_reprobe_rows = 0;
		local.all_runtime_filters_disabled = false;
		for (uint8_t rfi = 0; rfi < local.n_active_runtime_filters; ++rfi)
		{
			auto &af = local.active_runtime_filters[rfi];
			if (af.disabled)
			{
				af.disabled = false;
				af.decided = false;
				af.eval_rows = 0;
				af.pass_rows = 0;
				af.skip_rows = 0;
			}
		}
	}

	for (uint8_t rfi = 0; rfi < local.n_active_runtime_filters && n > 0; ++rfi)
	{
		auto &af = local.active_runtime_filters[rfi];
		if (af.disabled)
		{
			af.skip_rows += n;
			if (af.skip_rows < kRuntimeFilterReprobeRows)
				continue;
			af.disabled = false;
			af.decided = false;
			af.eval_rows = 0;
			af.pass_rows = 0;
			af.skip_rows = 0;
		}

		if (af.decided && af.attcacheoff >= 0)
		{
			auto filter_decided = [&](auto key_tag) {
				using KeyT = decltype(key_tag);
				uint16_t out = 0;
				if (!af.bloom_usable)
				{
					for (uint16_t i = 0; i < n; ++i)
					{
						HeapTupleHeader hdr = hdrs[i];
						const OffsetNumber offnum = offnums[i];
						int64_t key_val = 0;
						if (!ExtractRuntimeFilterKeyTyped<KeyT>(hdr, offnum, page, blkno, table_oid,
								local.scan_tupdesc, af.attno, af.attcacheoff, af.storage_phys, key_val))
							continue;
						if (!af.has_minmax || (key_val >= af.min_val && key_val <= af.max_val))
						{
							hdrs[out] = hdr;
							offnums[out] = offnum;
							++out;
						}
					}
					n = out;
					return;
				}

				uint16_t m = 0;
				uint32_t *__restrict w_idxs = local.rf_word_idxs;
				uint64_t *__restrict w_masks = local.rf_word_masks;
				uint16_t *__restrict c_pos = local.rf_cand_pos;
				for (uint16_t i = 0; i < n; ++i)
				{
					int64_t key_val = 0;
					if (!ExtractRuntimeFilterKeyTyped<KeyT>(hdrs[i], offnums[i], page, blkno, table_oid,
							local.scan_tupdesc, af.attno, af.attcacheoff, af.storage_phys, key_val))
						continue;
					if (af.has_minmax && (key_val < af.min_val || key_val > af.max_val))
						continue;
					const uint64_t h = RuntimeFilterHashKey(key_val);
					w_idxs[m] = static_cast<uint32_t>(h >> 32) & af.word_mask;
					w_masks[m] = RuntimeFilterWordMask(h);
					c_pos[m] = i;
					++m;
				}

				constexpr uint16_t kPrefetchDist = 8;
				const uint16_t pre = std::min(kPrefetchDist, m);
				for (uint16_t p = 0; p < pre; ++p)
					__builtin_prefetch(&af.words[w_idxs[p]], 0, 0);
				for (uint16_t k = 0; k < m; ++k)
				{
					if (k + kPrefetchDist < m)
						__builtin_prefetch(&af.words[w_idxs[k + kPrefetchDist]], 0, 0);
					const uint64_t word = *reinterpret_cast<const uint64_t *>(&af.words[w_idxs[k]]);
					if ((word & w_masks[k]) == w_masks[k])
					{
						const uint16_t pos = c_pos[k];
						hdrs[out] = hdrs[pos];
						offnums[out] = offnums[pos];
						++out;
					}
				}
				n = out;
			};

			using yaap::core::PhysicalType;
			switch (af.storage_phys)
			{
				case PhysicalType::INT64:  filter_decided(int64_t{});  break;
				case PhysicalType::INT32:  filter_decided(int32_t{});  break;
				case PhysicalType::UINT32: filter_decided(uint32_t{}); break;
				case PhysicalType::INT16:  filter_decided(int16_t{});  break;
				case PhysicalType::INT8:   filter_decided(uint8_t{});  break;
				default: n = 0; break;
			}
			continue;
		}

		uint16_t out = 0;
		for (uint16_t i = 0; i < n; ++i)
		{
			HeapTupleHeader hdr = hdrs[i];
			const OffsetNumber offnum = offnums[i];
			int64_t key_val = 0;
			bool passed = ExtractRuntimeFilterKey(hdr, offnum, page, blkno, table_oid,
				local.scan_tupdesc, af.attno, af.attcacheoff, af.storage_phys, key_val);
			if (passed && af.has_minmax && (key_val < af.min_val || key_val > af.max_val))
				passed = false;
			if (passed && af.bloom_usable)
			{
				const uint64_t h = RuntimeFilterHashKey(key_val);
				const uint32_t idx = static_cast<uint32_t>(h >> 32) & af.word_mask;
				const uint64_t mask = RuntimeFilterWordMask(h);
				const uint64_t word = *reinterpret_cast<const uint64_t *>(&af.words[idx]);
				if ((word & mask) != mask)
					passed = false;
			}
			if (!af.decided)
			{
				++af.eval_rows;
				if (passed)
					++af.pass_rows;
				if (af.eval_rows == 4096u)
				{
					af.decided = true;
					if (static_cast<uint64_t>(af.pass_rows) * 100ull >
					    static_cast<uint64_t>(af.eval_rows) * 85ull)
						af.disabled = true;
				}
			}
			if (passed)
			{
				hdrs[out] = hdr;
				offnums[out] = offnum;
				++out;
			}
			if (af.disabled)
			{
				const uint16_t rem = static_cast<uint16_t>(n - 1u - i);
				if (rem > 0)
				{
					if (out != i + 1u)
					{
						std::memmove(&hdrs[out], &hdrs[i + 1u], rem * sizeof(HeapTupleHeader));
						std::memmove(&offnums[out], &offnums[i + 1u], rem * sizeof(OffsetNumber));
					}
					out = static_cast<uint16_t>(out + rem);
				}
				break;
			}
		}
		n = out;
	}

	bool all_disabled = true;
	for (uint8_t rfi = 0; rfi < local.n_active_runtime_filters; ++rfi)
	{
		if (!local.active_runtime_filters[rfi].disabled)
		{
			all_disabled = false;
			break;
		}
	}
	if (all_disabled)
		local.all_runtime_filters_disabled = true;
	return n;
}

static inline uint64_t
EncodeTopNPrefixRaw(const SeqScanLocalState::ActiveTopNFilter &tf,
                    bool is_null,
                    uint64_t raw_bits) noexcept
{
	alignas(8) uint8_t buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
	uint8_t *dst = buf;
	if (tf.has_null)
	{
		*dst++ = is_null
			? (tf.nulls_first ? 0x00u : 0x01u)
			: (tf.nulls_first ? 0x01u : 0x00u);
	}
	if (is_null)
		return prefix_detail::LoadBE64(buf);

	uint8_t tmp[8];
	uint8_t need = 0;
	using yaap::core::PhysicalType;
	switch (tf.storage_phys)
	{
		case PhysicalType::INT8:
			tmp[0] = static_cast<uint8_t>(raw_bits);
			need = 1;
			break;
		case PhysicalType::INT16:
			prefix_detail::StoreBE16(tmp, static_cast<uint16_t>(raw_bits) ^ 0x8000U);
			need = 2;
			break;
		case PhysicalType::INT32:
			prefix_detail::StoreBE32(tmp, static_cast<uint32_t>(raw_bits) ^ 0x80000000U);
			need = 4;
			break;
		case PhysicalType::UINT32:
			prefix_detail::StoreBE32(tmp, static_cast<uint32_t>(raw_bits));
			need = 4;
			break;
		case PhysicalType::INT64:
			prefix_detail::StoreBE64(tmp, raw_bits ^ (UINT64_C(1) << 63));
			need = 8;
			break;
		case PhysicalType::FLOAT32:
		{
			const uint32_t u32 = static_cast<uint32_t>(raw_bits);
			float fv = 0.0f;
			std::memcpy(&fv, &u32, sizeof(fv));
			prefix_detail::StoreBE32(tmp, prefix_detail::EncodeFloat32Key(fv));
			need = 4;
			break;
		}
		case PhysicalType::FLOAT64:
		{
			double dv = 0.0;
			std::memcpy(&dv, &raw_bits, sizeof(dv));
			prefix_detail::StoreBE64(tmp, prefix_detail::EncodeFloat64Key(dv));
			need = 8;
			break;
		}
		default:
			return 0;
	}
	const uint8_t avail = static_cast<uint8_t>(
		std::min<uint8_t>(need, static_cast<uint8_t>(8 - (dst - buf))));
	std::memcpy(dst, tmp, avail);
	if (!tf.asc)
		prefix_detail::InvertBytes(dst, avail);
	return prefix_detail::LoadBE64(buf);
}

__attribute__((noinline)) static uint64_t
ExtractTopNPrefixSlow(HeapTupleHeader hdr,
                      OffsetNumber offnum,
                      Page page,
                      BlockNumber blkno,
                      Oid table_oid,
                      TupleDesc scan_tupdesc,
                      const SeqScanLocalState::ActiveTopNFilter &tf)
{
	ItemId lpp = PageGetItemId(page, offnum);
	HeapTupleData tuple;
	tuple.t_data = hdr;
	tuple.t_len = ItemIdGetLength(lpp);
	tuple.t_tableOid = table_oid;
	ItemPointerSet(&(tuple.t_self), blkno, offnum);
	bool isnull = false;
	Datum d = heap_getattr(&tuple, tf.attno, scan_tupdesc, &isnull);
	if (isnull)
		return EncodeTopNPrefixRaw(tf, true, 0);

	uint64_t raw = 0;
	using yaap::core::PhysicalType;
	switch (tf.storage_phys)
	{
		case PhysicalType::INT8:    raw = static_cast<uint64_t>(DatumGetUInt8(d)); break;
		case PhysicalType::INT16:   raw = static_cast<uint64_t>(static_cast<uint16_t>(DatumGetInt16(d))); break;
		case PhysicalType::INT32:   raw = static_cast<uint64_t>(static_cast<uint32_t>(DatumGetInt32(d))); break;
		case PhysicalType::UINT32:  raw = static_cast<uint64_t>(static_cast<uint32_t>(DatumGetObjectId(d))); break;
		case PhysicalType::INT64:   raw = static_cast<uint64_t>(DatumGetInt64(d)); break;
		case PhysicalType::FLOAT32:
		{
			float fv = DatumGetFloat4(d);
			uint32_t u32 = 0;
			std::memcpy(&u32, &fv, sizeof(u32));
			raw = static_cast<uint64_t>(u32);
			break;
		}
		case PhysicalType::FLOAT64:
		{
			double dv = DatumGetFloat8(d);
			std::memcpy(&raw, &dv, sizeof(raw));
			break;
		}
		default:
			return 0;
	}
	return EncodeTopNPrefixRaw(tf, false, raw);
}

template <typename RawT>
__attribute__((always_inline)) static inline uint64_t
ExtractTopNPrefixFast(HeapTupleHeader hdr,
                      OffsetNumber offnum,
                      Page page,
                      BlockNumber blkno,
                      Oid table_oid,
                      TupleDesc scan_tupdesc,
                      const SeqScanLocalState::ActiveTopNFilter &tf)
{
	const bool has_nulls = (hdr->t_infomask & HEAP_HASNULL) != 0;
	const uint32_t tup_natts = HeapTupleHeaderGetNatts(hdr);
	if (likely(!has_nulls && tf.attcacheoff >= 0 && tf.attno <= tup_natts))
	{
		const char *tup_base = reinterpret_cast<const char *>(hdr) + hdr->t_hoff;
		RawT v{};
		std::memcpy(&v, tup_base + tf.attcacheoff, sizeof(RawT));
		uint64_t raw = 0;
		if constexpr (sizeof(RawT) == 1)
			raw = static_cast<uint64_t>(static_cast<uint8_t>(v));
		else if constexpr (sizeof(RawT) == 2)
			raw = static_cast<uint64_t>(static_cast<uint16_t>(v));
		else if constexpr (sizeof(RawT) == 4)
		{
			uint32_t u32 = 0;
			std::memcpy(&u32, &v, sizeof(u32));
			raw = static_cast<uint64_t>(u32);
		}
		else
		{
			std::memcpy(&raw, &v, sizeof(raw));
		}
		return EncodeTopNPrefixRaw(tf, false, raw);
	}
	return ExtractTopNPrefixSlow(hdr, offnum, page, blkno, table_oid, scan_tupdesc, tf);
}

static uint16_t
FilterPageHeadersByTopNFilter(HeapTupleHeader *hdrs,
                              uint16_t n,
                              Page page,
                              OffsetNumber *offnums,
                              BlockNumber blkno,
                              Oid table_oid,
                              SeqScanLocalState &local,
                              const ExecSeqScan::TopNFilterBinding &binding,
                              dsa_area *dsa)
{
	auto &tf = local.active_topn_filter;
	if (n == 0 || !tf.active)
		return n;

	if (unlikely(tf.global_worst_w0 == nullptr))
	{
		if (binding.channel == nullptr || dsa == nullptr)
			return n;
		const dsa_pointer dp = static_cast<dsa_pointer>(
			pg_atomic_read_membarrier_u64(
				const_cast<pg_atomic_uint64 *>(&binding.channel->payload_dp)));
		if (!DsaPointerIsValid(dp))
			return n;
		const auto *sp = static_cast<const TopNSharedPayload *>(dsa_get_address(dsa, dp));
		if (sp == nullptr)
			return n;
		tf.global_worst_w0 = &sp->global_worst_w0;
	}

	const uint64_t bound_w0 = pg_atomic_read_u64(
		const_cast<pg_atomic_uint64 *>(tf.global_worst_w0));
	if (bound_w0 == UINT64_MAX)
		return n;

	auto run_typed = [&](auto tag) -> uint16_t {
		using RawT = decltype(tag);
		uint16_t out = 0;
		for (uint16_t i = 0; i < n; ++i)
		{
			const uint64_t w0 = ExtractTopNPrefixFast<RawT>(
				hdrs[i], offnums[i], page, blkno, table_oid, local.scan_tupdesc, tf);
			if (w0 <= bound_w0)
			{
				hdrs[out] = hdrs[i];
				offnums[out] = offnums[i];
				++out;
			}
		}
		return out;
	};

	using yaap::core::PhysicalType;
	switch (tf.storage_phys)
	{
		case PhysicalType::INT8:    return run_typed(uint8_t{});
		case PhysicalType::INT16:   return run_typed(uint16_t{});
		case PhysicalType::INT32:   return run_typed(uint32_t{});
		case PhysicalType::UINT32:  return run_typed(uint32_t{});
		case PhysicalType::INT64:   return run_typed(uint64_t{});
		case PhysicalType::FLOAT32: return run_typed(float{});
		case PhysicalType::FLOAT64: return run_typed(double{});
		default: return n;
	}
}

} // namespace

void
SeqScanLocalState::ResetPartitionState()
{
	ReleaseSeqScanPage(*this);
	if (proj_jit_context != nullptr)
	{
		pg_yaap_release_llvm_jit_context(proj_jit_context);
		proj_jit_context = nullptr;
		proj_jit_func = nullptr;
		proj_jit_batch_func = nullptr;
	}
	if (filter_jit_context != nullptr)
	{
		pg_yaap_release_llvm_jit_context(filter_jit_context);
		filter_jit_context = nullptr;
		filter_jit_func = nullptr;
		filter_jit_batch_func = nullptr;
	}
	if (single_pass_jit_context != nullptr)
	{
		pg_yaap_release_llvm_jit_context(single_pass_jit_context);
		single_pass_jit_context = nullptr;
		single_pass_jit_func = nullptr;
		single_pass_jit_batch_func = nullptr;
	}
	proj_deformer.reset();
	filter_deformer.reset();
	single_pass_deformer.reset();
	proj_deform_program.reset();
	filter_deform_program.reset();
	single_pass_deform_program.reset();
	proj_cols_data.clear();
	proj_cols_validity.clear();
	filter_cols_data.clear();
	filter_cols_validity.clear();
	single_pass_extra_bindings.clear();
	single_pass_cols_data.clear();
	single_pass_cols_validity.clear();
	adaptive_eval_rows = 0;
	adaptive_pass_rows = 0;
	adaptive_decision_made = false;
	use_single_pass_deform = false;
	deform_programs_built = false;
	runtime_filters_ready = false;
	n_active_runtime_filters = 0;
	all_runtime_filters_disabled = false;
	runtime_filter_empty_shortcircuit = false;
	runtime_filter_reprobe_rows = 0;
	active_topn_filter = ActiveTopNFilter{};
	attno_map = nullptr;
	attno_map_len = 0;

	if (scan_desc != nullptr)
	{
		if (read_stream != nullptr)
		{
			read_stream_end(read_stream);
			read_stream = nullptr;
			scan_desc->rs_read_stream = nullptr;
		}
		heap_endscan((TableScanDesc) scan_desc);
		scan_desc = nullptr;
	}
	read_stream_state = SeqScanReadStreamState{};
	if (rel != nullptr)
	{
		relation_close(rel, AccessShareLock);
		rel = nullptr;
	}
	scan_tupdesc = nullptr;
}

void
ExecSeqScan::CloseCurrentPartition(SeqScanLocalState &local)
{
	local.ResetPartitionState();
}

bool
ExecSeqScan::OpenNextPartition(SeqScanLocalState &local,
                                   SeqScanGlobalState &global,
                                   ExecCtx &ctx) const
{
	if (PipelineCancelRequested(ctx) || global.shared == nullptr || n_partitions_ == 0 ||
	    partitions_ == nullptr ||
	    (sample_mode_ != TableSampleModeDesc::NONE && sample_cutoff_ == 0))
	{
		local.exhausted = true;
		return false;
	}

	const SeqScanPartitionDesc *parts = partitions_;
	SeqScanPartitionRuntimeState *states = SeqScanPartitionStates(global.shared);
	if (parts == nullptr || states == nullptr)
	{
		local.exhausted = true;
		return false;
	}

	while (local.next_partition_idx < n_partitions_)
	{
		const uint32_t idx = local.next_partition_idx++;
		if (states[idx].nblocks == 0)
			continue;

		local.rel = relation_open(parts[idx].relid, AccessShareLock);
		local.scan_tupdesc = RelationGetDescr(local.rel);
		local.attno_map_len = parts[idx].n_attno_map;
		local.attno_map = (parts[idx].n_attno_map > 0 && parts[idx].attno_map_byte_delta > 0)
			? reinterpret_cast<const int16_t *>(
				reinterpret_cast<const uint8_t *>(&parts[idx]) + parts[idx].attno_map_byte_delta)
			: nullptr;
		local.read_stream_state = SeqScanReadStreamState{};
		const uint32_t eff_seed = (global.shared != nullptr) ? global.shared->sample_seed : sample_seed_;
		local.bernoulli_sample_active = (sample_mode_ == TableSampleModeDesc::BERNOULLI);
		local.sample_cutoff = sample_cutoff_;
		local.sample_seed = eff_seed;
		local.read_stream_state.system_sample_active = (sample_mode_ == TableSampleModeDesc::SYSTEM);
		local.read_stream_state.sample_cutoff = sample_cutoff_;
		local.read_stream_state.sample_seed = eff_seed;
		local.scan_desc = (HeapScanDesc) heap_beginscan(local.rel,
			GetActiveSnapshot(),
			0,
			nullptr,
			(ParallelTableScanDesc) &states[idx].pbscan,
			SO_TYPE_SEQSCAN | SO_ALLOW_PAGEMODE | SO_ALLOW_STRAT);
		if (local.scan_desc->rs_base.rs_parallel != nullptr)
			InstallParallelSeqScanReadStream(local.scan_desc, local.rel,
				local.read_stream_state, ctx.worker_index,
				ExecutionWorkerCount(ctx), SeqScanTraceEnabled(ctx));
		local.read_stream = local.scan_desc->rs_read_stream;
		if (local.read_stream == nullptr)
			elog(ERROR, "pg_yaap: SeqScan failed to initialize read stream for partition");
		local.check_serializable =
			CheckForSerializableConflictOutNeeded(local.rel, GetActiveSnapshot());
		local.page_visible_index = 0;
		local.deform_programs_built = false;
		local.runtime_filters_ready = false;
		local.exhausted = false;
		return true;
	}

	local.exhausted = true;
	return false;
}

void
ExecSeqScan::InitializeSharedSourceState(ExecCtx &ctx)
{
	dsa_pointer shared_payload_dp = DsaPointerIsValid(shared_payload_dp_) ? shared_payload_dp_ :
		LoadSharedPayloadFromDescriptor(this);
	if (DsaPointerIsValid(shared_payload_dp))
		return;

	if (is_partitioned_)
	{
		const size_t alloc_size = (n_partitions_ == 0)
			? sizeof(SeqScanSharedPayload)
			: SeqScanPartitionStatesOffset() +
			  static_cast<size_t>(n_partitions_) * sizeof(SeqScanPartitionRuntimeState);
		shared_payload_dp = dsa_allocate0(ctx.dsa, alloc_size);
		auto *payload = static_cast<SeqScanSharedPayload *>(
			dsa_get_address(ctx.dsa, shared_payload_dp));
		payload->n_partitions = n_partitions_;
		payload->sample_seed = sample_has_seed_
			? sample_seed_
			: pg_prng_uint32(&pg_global_prng_state);
		uint64_t total_blocks_u64 = 0;
		if (n_partitions_ > 0 && partitions_ != nullptr)
		{
			const SeqScanPartitionDesc *parts = partitions_;
			SeqScanPartitionRuntimeState *states = SeqScanPartitionStates(payload);
			for (uint32_t i = 0; i < n_partitions_; ++i)
			{
				Relation leaf_rel = relation_open(parts[i].relid, AccessShareLock);
				const BlockNumber nblocks = RelationGetNumberOfBlocks(leaf_rel);
				states[i].nblocks = nblocks;
				table_block_parallelscan_initialize(
					leaf_rel, (ParallelTableScanDesc) &states[i].pbscan);
				total_blocks_u64 += static_cast<uint64_t>(nblocks);
				relation_close(leaf_rel, NoLock);
			}
		}
		payload->total_blocks = total_blocks_u64 > static_cast<uint64_t>(UINT32_MAX)
			? static_cast<BlockNumber>(UINT32_MAX)
			: static_cast<BlockNumber>(total_blocks_u64);
		StoreSharedPayloadOnDescriptor(this, shared_payload_dp);
		return;
	}

	Relation rel = relation_open(relid_, AccessShareLock);
	if (rel->rd_rel != nullptr && rel->rd_rel->relkind == RELKIND_MATVIEW &&
		!RelationIsPopulated(rel))
	{
		char *relname = pstrdup(RelationGetRelationName(rel));
		relation_close(rel, AccessShareLock);
		ereport(ERROR,
				(errcode(ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE),
				 errmsg("materialized view \"%s\" has not been populated", relname),
				 errhint("Use the REFRESH MATERIALIZED VIEW command.")));
	}
	BlockNumber total = RelationGetNumberOfBlocks(rel);

	shared_payload_dp = dsa_allocate0(ctx.dsa, sizeof(SeqScanSharedPayload));
	auto *payload = static_cast<SeqScanSharedPayload *>(
		dsa_get_address(ctx.dsa, shared_payload_dp));
	table_block_parallelscan_initialize(rel, (ParallelTableScanDesc) &payload->pbscan);
	payload->total_blocks = total;
	payload->sample_seed = sample_has_seed_
		? sample_seed_
		: pg_prng_uint32(&pg_global_prng_state);
	relation_close(rel, AccessShareLock);
	StoreSharedPayloadOnDescriptor(this, shared_payload_dp);
}

std::unique_ptr<GlobalSourceState>
ExecSeqScan::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = std::make_unique<SeqScanGlobalState>();
	state->dsa = ctx.dsa;

	/* Activation publishes the shared block cursor before any RUN task
	 * attaches its own scan and stream state. */
	state->shared_payload_dp = DsaPointerIsValid(shared_payload_dp_) ? shared_payload_dp_ :
		LoadSharedPayloadFromDescriptor(this);

	state->shared = ResolveSeqScanPayload(ctx, state->shared_payload_dp);
	if (state->shared == nullptr)
		elog(ERROR, "pg_yaap: seq scan shared payload not initialized");
	state->max_threads = ComputeMaxThreadsFromPayload(state->shared, ctx);
	return state;
}

std::unique_ptr<LocalSourceState>
ExecSeqScan::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	auto &global = static_cast<SeqScanGlobalState &>(gstate);
	std::unique_ptr<SeqScanLocalState> local = std::make_unique<SeqScanLocalState>();

	if (is_partitioned_)
	{
		if (global.shared == nullptr || global.shared->total_blocks == 0 || n_partitions_ == 0)
			local->exhausted = true;
		else
			OpenNextPartition(*local, global, ctx);
		return std::unique_ptr<LocalSourceState>(std::move(local));
	}

	if (sample_mode_ != TableSampleModeDesc::NONE && sample_cutoff_ == 0)
	{
		local->exhausted = true;
		return std::unique_ptr<LocalSourceState>(std::move(local));
	}
	const uint32_t eff_seed = (global.shared != nullptr) ? global.shared->sample_seed : sample_seed_;
	local->bernoulli_sample_active = (sample_mode_ == TableSampleModeDesc::BERNOULLI);
	local->sample_cutoff = sample_cutoff_;
	local->sample_seed = eff_seed;
	local->read_stream_state.system_sample_active = (sample_mode_ == TableSampleModeDesc::SYSTEM);
	local->read_stream_state.sample_cutoff = sample_cutoff_;
	local->read_stream_state.sample_seed = eff_seed;

	local->rel = relation_open(relid_, AccessShareLock);
	local->scan_tupdesc = RelationGetDescr(local->rel);
	local->scan_desc = (HeapScanDesc) heap_beginscan(local->rel,
		GetActiveSnapshot(),
		0,
		nullptr,
		global.shared != nullptr ? (ParallelTableScanDesc) &global.shared->pbscan : nullptr,
		SO_TYPE_SEQSCAN | SO_ALLOW_PAGEMODE | SO_ALLOW_STRAT);
	if (local->scan_desc->rs_base.rs_parallel != nullptr)
		InstallParallelSeqScanReadStream(local->scan_desc, local->rel,
			local->read_stream_state, ctx.worker_index,
			ExecutionWorkerCount(ctx), SeqScanTraceEnabled(ctx));
	local->read_stream = local->scan_desc->rs_read_stream;
	if (local->read_stream == nullptr)
		elog(ERROR, "pg_yaap: SeqScan failed to initialize read stream");
	local->check_serializable =
		CheckForSerializableConflictOutNeeded(local->rel, GetActiveSnapshot());
	local->exhausted = (global.shared == nullptr || global.shared->total_blocks == 0);

	return std::unique_ptr<LocalSourceState>(std::move(local));
}

SourceResultType
ExecSeqScan::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<SeqScanGlobalState &>(input.global_state);
	auto &local = static_cast<SeqScanLocalState &>(input.local_state);
	const bool first_call = !local.diag_first_call_logged;

	if (first_call)
		local.diag_first_call_logged = true;

	out.reset_lightweight();

	for (;;)
	{
		if (local.exhausted || global.shared == nullptr)
			return SourceResultType::FINISHED;

		if (output_schema_ == nullptr)
			elog(ERROR, "pg_yaap: ExecSeqScan output_schema not bound");
		if (n_filter_inputs_ > 0 && filter_inputs_ == nullptr)
			elog(ERROR, "pg_yaap: ExecSeqScan filter_inputs not bound");

		if (!local.runtime_filters_ready)
		{
			local.n_active_runtime_filters = 0;
			local.all_runtime_filters_disabled = false;
			local.runtime_filter_empty_shortcircuit = false;
			local.runtime_filter_reprobe_rows = 0;
			for (uint8_t rfi = 0; rfi < n_runtime_filters_ && rfi < MAX_SEQ_SCAN_RUNTIME_FILTERS; ++rfi)
			{
				const auto &rf_desc = runtime_filters_[rfi];
				if (!DsaPointerIsValid(rf_desc.filter_dp))
					continue;
				const auto *rf = static_cast<const HashJoinRuntimeFilter *>(
					dsa_get_address(global.dsa, rf_desc.filter_dp));
				if (rf == nullptr || pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&rf->ready)) == 0)
					continue;
				pg_read_barrier();
				if (rf->empty_build != 0)
				{
					local.runtime_filter_empty_shortcircuit = true;
					local.exhausted = true;
					break;
				}
				if (rf->bloom_usable == 0 && rf->has_minmax == 0)
					continue;
				const int16_t leaf_attno = ResolveLeafAttno(
					static_cast<int16_t>(rf_desc.attno), local.attno_map, local.attno_map_len);
				if (leaf_attno < 1 || leaf_attno > local.scan_tupdesc->natts)
					continue;
				Form_pg_attribute attr = TupleDescAttr(local.scan_tupdesc, leaf_attno - 1);
				if (attr->attisdropped)
					continue;
				const auto rf_bank = yaap::core::CanonicalBankType(rf_desc.storage_phys);
				int16 expected_len = 0;
				switch (rf_bank)
				{
					case yaap::core::PhysicalType::INT64:  expected_len = 8; break;
					case yaap::core::PhysicalType::INT32:
					case yaap::core::PhysicalType::UINT32: expected_len = 4; break;
					case yaap::core::PhysicalType::INT16:  expected_len = 2; break;
					case yaap::core::PhysicalType::INT8:   expected_len = 1; break;
					default: continue;
				}
				CompactAttribute *cattr = TupleDescCompactAttr(local.scan_tupdesc, leaf_attno - 1);
				auto &af = local.active_runtime_filters[local.n_active_runtime_filters++];
				af = SeqScanLocalState::ActiveRuntimeFilter{};
				af.attno = static_cast<uint16_t>(leaf_attno);
				af.storage_phys = rf_bank;
				int32_t computed_off = -1;
				if (cattr->attbyval && cattr->attlen == expected_len)
				{
					if (cattr->attcacheoff >= 0)
					{
						computed_off = cattr->attcacheoff;
					}
					else
					{
						int32_t off = 0;
						bool ok = true;
						for (int a = 0; a < leaf_attno - 1; ++a)
						{
							CompactAttribute *prev = TupleDescCompactAttr(local.scan_tupdesc, a);
							if (prev->attlen <= 0)
							{
								ok = false;
								break;
							}
							off = att_nominal_alignby(off, prev->attalignby) + prev->attlen;
						}
						if (ok)
							computed_off = static_cast<int32_t>(att_nominal_alignby(off, cattr->attalignby));
					}
				}
				af.attcacheoff = computed_off;
				af.min_val = rf->min_val;
				af.max_val = rf->max_val;
				af.has_minmax = (rf->has_minmax != 0);
				af.bloom_usable = (rf->bloom_usable != 0 && DsaPointerIsValid(rf->words_dp));
				af.words = af.bloom_usable
					? static_cast<const pg_atomic_uint64 *>(dsa_get_address(global.dsa, rf->words_dp))
					: nullptr;
				af.word_mask = rf->word_mask;
			}
			local.active_topn_filter = SeqScanLocalState::ActiveTopNFilter{};
			if (!local.runtime_filter_empty_shortcircuit && topn_filter_.enabled)
			{
				const int16_t leaf_attno = ResolveLeafAttno(
					static_cast<int16_t>(topn_filter_.attno), local.attno_map, local.attno_map_len);
				if (leaf_attno >= 1 && leaf_attno <= local.scan_tupdesc->natts)
				{
					Form_pg_attribute attr = TupleDescAttr(local.scan_tupdesc, leaf_attno - 1);
					const auto tf_bank = yaap::core::CanonicalBankType(topn_filter_.storage_phys);
					int16 expected_len = 0;
					switch (tf_bank)
					{
						case yaap::core::PhysicalType::INT64:
						case yaap::core::PhysicalType::FLOAT64: expected_len = 8; break;
						case yaap::core::PhysicalType::INT32:
						case yaap::core::PhysicalType::UINT32:
						case yaap::core::PhysicalType::FLOAT32: expected_len = 4; break;
						case yaap::core::PhysicalType::INT16:   expected_len = 2; break;
						case yaap::core::PhysicalType::INT8:    expected_len = 1; break;
						default: expected_len = 0; break;
					}
					CompactAttribute *cattr = TupleDescCompactAttr(local.scan_tupdesc, leaf_attno - 1);
					if (!attr->attisdropped && expected_len > 0 && cattr->attbyval && cattr->attlen == expected_len)
					{
						int32_t computed_off = -1;
						if (cattr->attcacheoff >= 0)
						{
							computed_off = cattr->attcacheoff;
						}
						else
						{
							int32_t off = 0;
							bool ok = true;
							for (int a = 0; a < leaf_attno - 1; ++a)
							{
								CompactAttribute *prev = TupleDescCompactAttr(local.scan_tupdesc, a);
								if (prev->attlen <= 0)
								{
									ok = false;
									break;
								}
								off = att_nominal_alignby(off, prev->attalignby) + prev->attlen;
							}
							if (ok)
								computed_off = static_cast<int32_t>(att_nominal_alignby(off, cattr->attalignby));
						}
						auto &atf = local.active_topn_filter;
						atf.attno = static_cast<uint16_t>(leaf_attno);
						atf.attcacheoff = computed_off;
						atf.storage_phys = tf_bank;
						atf.asc = topn_filter_.asc;
						atf.nulls_first = topn_filter_.nulls_first;
						atf.has_null = topn_filter_.has_null;
						atf.active = true;
					}
				}
			}
			local.runtime_filters_ready = true;
		}
		if (local.runtime_filter_empty_shortcircuit)
		{
			if (is_partitioned_)
				CloseCurrentPartition(local);
			return SourceResultType::FINISHED;
		}

		const SchemaDescriptor *out_schema = output_schema_;
		const FilterInputDesc *filter_inputs = filter_inputs_;
		MemoryContext parent_mcxt = ctx.mcxt != nullptr ? ctx.mcxt : CurrentMemoryContext;

		/*
		 * First-call deformer build (and per-partition rebuild on partitioned scans).
		 * Builds BOTH projection and filter programs, lazily allocates the filter
		 * scratch chunk/program once, and JITs each independently.
		 */
		if (!local.deform_programs_built)
		{
			const bool has_filter_tape = !filter_program_.Empty();
			if (out_schema->n_columns > 0 &&
			    BuildProjDeformProgramFromSchema(out_schema, local.attno_map, local.attno_map_len, local.proj_deform_program))
			{
				local.proj_cols_data.assign(out_schema->n_columns, nullptr);
				local.proj_cols_validity.assign(out_schema->n_columns, nullptr);
				local.proj_deformer = std::make_unique<DataChunkDeformer>(local.scan_tupdesc,
				                                                           &local.proj_deform_program);
				if (!has_filter_tape)
				{
					TryAttachSeqScanJitDeformer(ctx,
					                            global,
					                            local.scan_tupdesc,
					                            local.proj_deform_program,
					                            *local.proj_deformer,
					                            local.proj_jit_func,
					                            local.proj_jit_batch_func,
					                            local.proj_jit_context,
					                            "projection");
				}
			}

			if (has_filter_tape)
			{
				if (!local.filter_eval.initialized)
				{
					local.filter_eval.Init(parent_mcxt, filter_program_);
				}
				if (local.filter_chunk == nullptr)
				{
					local.filter_chunk = std::unique_ptr<DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>>(
						new DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>());
				}
				if (n_filter_inputs_ > 0)
				{
					if (!BuildFilterDeformProgram(filter_inputs,
							n_filter_inputs_,
							local.scan_tupdesc,
							local.attno_map,
							local.attno_map_len,
							local.filter_deform_program))
						ereport(ERROR,
						        (errmsg("pg_yaap: failed to build SeqScan filter deformer")));
					local.filter_cols_data.assign(n_filter_inputs_, nullptr);
					local.filter_cols_validity.assign(n_filter_inputs_, nullptr);
					local.filter_deformer = std::make_unique<DataChunkDeformer>(local.scan_tupdesc,
										    &local.filter_deform_program);
				}
			}
			local.deform_programs_built = true;
		}

		/* The numeric vectors of this chunk are written by the deformer alone: they
		 * hold no special NUMERIC value unless a decoder notes one (below). */
		if (out.count == 0)
			ResetDeformDecimalSpecial(out, local.proj_deform_program, local.single_pass_deform_program);

		/* Pre-build filter bindings once per GetData call (heads point at row 0 of
		 * the persistent filter_chunk; the deformer always writes there). */
		DeformBindings filter_bindings;
		const bool has_filter = (!filter_program_.Empty() &&
					      local.filter_eval.initialized &&
					      local.filter_chunk != nullptr &&
					      (n_filter_inputs_ == 0 || local.filter_deformer != nullptr));
		if (has_filter && n_filter_inputs_ > 0)
			BuildFilterDeformBindings(filter_inputs, n_filter_inputs_, local, *local.filter_chunk, filter_bindings);
		DeformBindings proj_bindings;
		BuildDeformBindings(out_schema, local, out, proj_bindings);

		uint32_t tuple_checks = 0;
		bool partition_eof = false;
		const bool zero_col_output = (out_schema->n_columns == 0 || local.proj_deformer == nullptr);
		if (zero_col_output && !has_filter && local.n_active_runtime_filters == 0 && !local.active_topn_filter.active)
		{
			while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
			{
				if (PipelineCancelRequestedEvery(ctx, tuple_checks++, 63u))
				{
					ReleaseSeqScanPage(local);
					break;
				}
				if (!EnsureSeqScanPageLoaded(local, ctx))
				{
					if (is_partitioned_)
						partition_eof = true;
					else
						local.exhausted = true;
					break;
				}
				const uint32_t avail = static_cast<uint32_t>(
					local.scan_desc->rs_ntuples - local.page_visible_index);
				const uint32_t room = static_cast<uint32_t>(
					PIPELINE_DEFAULT_CHUNK_SIZE - out.count);
				const uint32_t take = std::min(avail, room);
				local.page_visible_index += static_cast<int>(take);
				out.count = static_cast<uint16_t>(out.count + take);
			}
		}
		else if (local.use_single_pass_deform && has_filter && !zero_col_output &&
		         local.single_pass_deformer != nullptr && out.count == 0)
		{
			DeformBindings single_pass_bindings;
			BuildSinglePassDeformBindings(out_schema, local, out, single_pass_bindings);
			while (out.count == 0)
			{
				while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE && !out.string_budget_reached())
				{
					if (PipelineCancelRequestedEvery(ctx, tuple_checks++, 15u))
					{
						ReleaseSeqScanPage(local);
						break;
					}
					if (!EnsureSeqScanPageLoaded(local, ctx))
					{
						if (is_partitioned_)
							partition_eof = true;
						else
							local.exhausted = true;
						break;
					}

					const uint32_t avail = static_cast<uint32_t>(
						local.scan_desc->rs_ntuples - local.page_visible_index);
					const uint32_t room = static_cast<uint32_t>(
						PIPELINE_DEFAULT_CHUNK_SIZE - out.count);
					const uint32_t take = std::min(avail, room);
					Page page = BufferGetPage(local.scan_desc->rs_cbuf);
					const Oid table_oid = RelationGetRelid(local.scan_desc->rs_base.rs_rd);
					const BlockNumber blkno = local.scan_desc->rs_cblock;
					HeapTupleHeader batch_hdrs[PIPELINE_DEFAULT_CHUNK_SIZE];
					OffsetNumber batch_offs[PIPELINE_DEFAULT_CHUNK_SIZE];
					uint16_t batch_n = 0;
					for (uint32_t b = 0; b < take; ++b)
					{
						OffsetNumber offnum = local.scan_desc->rs_vistuples[local.page_visible_index++];
						ItemId lpp = PageGetItemId(page, offnum);
						HeapTupleHeader hdr = (HeapTupleHeader) PageGetItem(page, lpp);
						if (hdr == nullptr)
							continue;
						if (__builtin_expect((hdr->t_infomask & HEAP_HASEXTERNAL) != 0, 0))
						{
							if (batch_n > 0)
							{
								--local.page_visible_index;
								break;
							}
							batch_hdrs[batch_n] = hdr;
							batch_offs[batch_n] = offnum;
							++batch_n;
							break;
						}
						batch_hdrs[batch_n] = hdr;
						batch_offs[batch_n] = offnum;
						++batch_n;
					}
					if (batch_n > 0 && local.n_active_runtime_filters > 0)
						batch_n = FilterPageHeadersByRuntimeFilters(
							batch_hdrs, batch_n, page, batch_offs, blkno, table_oid, local);
					if (batch_n > 0 && local.active_topn_filter.active)
						batch_n = FilterPageHeadersByTopNFilter(
							batch_hdrs, batch_n, page, batch_offs, blkno, table_oid, local, topn_filter_, global.dsa);
					if (batch_n > 0)
					{
						const uint16_t base_row = out.count;
						local.single_pass_deformer->deform_tuple_headers_batch(
							batch_hdrs, batch_n, base_row, single_pass_bindings);
						NoteDeformDecimalSpecial(out, local.single_pass_deform_program);
						out.count = static_cast<uint16_t>(base_row + batch_n);
					}
				}

				if (out.count == 0)
					break;

				uint16_t surviving_ids[PIPELINE_DEFAULT_CHUNK_SIZE];
				const uint16_t surviving_n = EvalExprProgramSelect(
					ctx, out, local.single_pass_filter_eval, surviving_ids);
				if (surviving_n == 0)
				{
					out.reset_lightweight();
					ResetDeformDecimalSpecial(out, local.proj_deform_program, local.single_pass_deform_program);
					if (local.exhausted || partition_eof)
						break;
					continue;
				}
				if (surviving_n < out.count)
				{
					out.set_selection(surviving_ids, surviving_n);
				}
				break;
			}
		}
		else
		{
			while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE && !out.string_budget_reached())
			{
				if (PipelineCancelRequestedEvery(ctx, tuple_checks++, 15u))
				{
					ReleaseSeqScanPage(local);
					break;
				}
				if (!EnsureSeqScanPageLoaded(local, ctx))
				{
					if (is_partitioned_)
						partition_eof = true;
					else
						local.exhausted = true;
					break;
				}

				const uint32_t avail = static_cast<uint32_t>(
					local.scan_desc->rs_ntuples - local.page_visible_index);
				const uint32_t room = static_cast<uint32_t>(
					PIPELINE_DEFAULT_CHUNK_SIZE - out.count);
				const uint32_t take = std::min(avail, room);
				Page page = BufferGetPage(local.scan_desc->rs_cbuf);
				const Oid table_oid = RelationGetRelid(local.scan_desc->rs_base.rs_rd);
				const BlockNumber blkno = local.scan_desc->rs_cblock;

				if (!has_filter)
				{
					HeapTupleHeader batch_hdrs[PIPELINE_DEFAULT_CHUNK_SIZE];
					OffsetNumber batch_offs[PIPELINE_DEFAULT_CHUNK_SIZE];
					uint16_t batch_n = 0;
					for (uint32_t b = 0; b < take; ++b)
					{
						OffsetNumber offnum = local.scan_desc->rs_vistuples[local.page_visible_index++];
						ItemId lpp = PageGetItemId(page, offnum);
						HeapTupleHeader hdr = (HeapTupleHeader) PageGetItem(page, lpp);
						if (hdr == nullptr)
							continue;
						if (__builtin_expect(!zero_col_output && (hdr->t_infomask & HEAP_HASEXTERNAL) != 0, 0))
						{
							if (batch_n > 0)
							{
								--local.page_visible_index;
								break;
							}
							batch_hdrs[batch_n] = hdr;
							batch_offs[batch_n] = offnum;
							++batch_n;
							break;
						}
						batch_hdrs[batch_n] = hdr;
						batch_offs[batch_n] = offnum;
						++batch_n;
					}
					if (batch_n > 0 && local.n_active_runtime_filters > 0)
						batch_n = FilterPageHeadersByRuntimeFilters(
							batch_hdrs, batch_n, page, batch_offs, blkno, table_oid, local);
					if (batch_n > 0 && local.active_topn_filter.active)
						batch_n = FilterPageHeadersByTopNFilter(
							batch_hdrs, batch_n, page, batch_offs, blkno, table_oid, local, topn_filter_, global.dsa);
					if (batch_n > 0)
					{
						if (zero_col_output)
						{
							out.count = static_cast<uint16_t>(out.count + batch_n);
						}
						else
						{
							const uint16_t base_row = out.count;
							if (base_row + batch_n > PIPELINE_DEFAULT_CHUNK_SIZE)
								elog(ERROR, "pg_yaap: SeqScan output chunk overflow after batch deform");
							local.proj_deformer->deform_tuple_headers_batch(
								batch_hdrs, batch_n, base_row, proj_bindings);
							NoteDeformDecimalSpecial(out, local.proj_deform_program);
							out.count = static_cast<uint16_t>(base_row + batch_n);
						}
					}
				}
				else
				{
					HeapTupleHeader cand_hdrs[PIPELINE_DEFAULT_CHUNK_SIZE];
					OffsetNumber cand_offs[PIPELINE_DEFAULT_CHUNK_SIZE];
					uint16_t cand_n = 0;
					for (uint32_t b = 0; b < take; ++b)
					{
						OffsetNumber offnum = local.scan_desc->rs_vistuples[local.page_visible_index++];
						ItemId lpp = PageGetItemId(page, offnum);
						HeapTupleHeader hdr = (HeapTupleHeader) PageGetItem(page, lpp);
						if (hdr == nullptr)
							continue;
						if (__builtin_expect((hdr->t_infomask & HEAP_HASEXTERNAL) != 0, 0))
						{
							if (cand_n > 0)
							{
								--local.page_visible_index;
								break;
							}
							cand_hdrs[cand_n] = hdr;
							cand_offs[cand_n] = offnum;
							++cand_n;
							break;
						}
						cand_hdrs[cand_n] = hdr;
						cand_offs[cand_n] = offnum;
						++cand_n;
					}
					if (cand_n > 0 && local.n_active_runtime_filters > 0)
						cand_n = FilterPageHeadersByRuntimeFilters(
							cand_hdrs, cand_n, page, cand_offs, blkno, table_oid, local);
					if (cand_n > 0 && local.active_topn_filter.active)
						cand_n = FilterPageHeadersByTopNFilter(
							cand_hdrs, cand_n, page, cand_offs, blkno, table_oid, local, topn_filter_, global.dsa);
					if (cand_n == 0)
						continue;

					/* Vectorized page-batch filter evaluation:
					 * 1) Deform filter attributes for all page candidates in one tight pass
					 * 2) Evaluate conjunctive predicates in column-major SIMD/bitmask passes
					 * 3) Deform projected columns strictly for surviving tuples */
					local.filter_chunk->reset_lightweight();
					ResetDeformDecimalSpecial(*local.filter_chunk, local.filter_deform_program,
					                          local.filter_deform_program);
					if (n_filter_inputs_ > 0)
					{
						local.filter_deformer->deform_tuple_headers_batch(
							cand_hdrs, cand_n, 0, filter_bindings);
						NoteDeformDecimalSpecial(*local.filter_chunk, local.filter_deform_program);
					}
					else
						local.filter_chunk->has_selection = false;
					local.filter_chunk->count = cand_n;

					uint16_t surviving_ids[PIPELINE_DEFAULT_CHUNK_SIZE];
					const uint16_t surviving_n = EvalExprProgramSelect(
						ctx, *local.filter_chunk, local.filter_eval, surviving_ids);

					local.adaptive_eval_rows += cand_n;
					local.adaptive_pass_rows += surviving_n;
					if (!local.adaptive_decision_made && local.adaptive_eval_rows >= 512u)
					{
						local.adaptive_decision_made = true;
						if (!zero_col_output && local.proj_deformer != nullptr &&
						    n_filter_inputs_ > 0 &&
						    static_cast<uint64_t>(local.adaptive_pass_rows) * 100ull >=
						    static_cast<uint64_t>(local.adaptive_eval_rows) * 60ull &&
						    BuildSinglePassDeformProgram(
						        out_schema, filter_inputs, n_filter_inputs_, local.scan_tupdesc, parent_mcxt, local))
						{
							local.single_pass_deformer = std::make_unique<DataChunkDeformer>(
								local.scan_tupdesc, &local.single_pass_deform_program);
							TryAttachSeqScanJitDeformer(ctx,
							                            global,
							                            local.scan_tupdesc,
							                            local.single_pass_deform_program,
							                            *local.single_pass_deformer,
							                            local.single_pass_jit_func,
							                            local.single_pass_jit_batch_func,
							                            local.single_pass_jit_context,
							                            "single_pass");
							local.use_single_pass_deform = true;
						}
						else
						{
							if (local.filter_deformer != nullptr)
							{
								TryAttachSeqScanJitDeformer(ctx,
								                            global,
								                            local.scan_tupdesc,
								                            local.filter_deform_program,
								                            *local.filter_deformer,
								                            local.filter_jit_func,
								                            local.filter_jit_batch_func,
								                            local.filter_jit_context,
								                            "filter");
							}
							if (!zero_col_output && local.proj_deformer != nullptr &&
							    static_cast<uint64_t>(local.adaptive_pass_rows) * 100ull >=
							    static_cast<uint64_t>(local.adaptive_eval_rows) * 2ull)
							{
								TryAttachSeqScanJitDeformer(ctx,
								                            global,
								                            local.scan_tupdesc,
								                            local.proj_deform_program,
								                            *local.proj_deformer,
								                            local.proj_jit_func,
								                            local.proj_jit_batch_func,
								                            local.proj_jit_context,
								                            "projection");
							}
						}
					}

					if (surviving_n == 0)
						continue;

					if (zero_col_output)
					{
						out.count = static_cast<uint16_t>(out.count + surviving_n);
					}
					else
					{
						HeapTupleHeader surv_hdrs[PIPELINE_DEFAULT_CHUNK_SIZE];
						for (uint16_t s = 0; s < surviving_n; ++s)
							surv_hdrs[s] = cand_hdrs[surviving_ids[s]];
						const uint16_t base_row = out.count;
						local.proj_deformer->deform_tuple_headers_batch(
							surv_hdrs, surviving_n, base_row, proj_bindings);
						NoteDeformDecimalSpecial(out, local.proj_deform_program);
						out.count = static_cast<uint16_t>(base_row + surviving_n);
					}
				}
			}
		}

		if (partition_eof)
		{
			CloseCurrentPartition(local);
			OpenNextPartition(local, global, ctx);
			if (out.count > 0)
			{
				if (first_call && pg_yaap_trace_execution_path)
					elog(LOG,
					     "pg_yaap: SeqScan.GetData first_call part_eof out_count=%u exhausted=%d has_filter=%d total_blocks=%u",
					     out.count,
					     local.exhausted ? 1 : 0,
					     has_filter ? 1 : 0,
					     global.shared != nullptr ? global.shared->total_blocks : 0);
				return SourceResultType::HAVE_MORE_OUTPUT;
			}
			if (!local.exhausted)
			{
				out.reset_lightweight();
				continue;
			}
			return SourceResultType::FINISHED;
		}

		const bool has_unread_on_page =
			!local.exhausted &&
			local.scan_desc != nullptr &&
			BufferIsValid(local.scan_desc->rs_cbuf) &&
			local.page_visible_index < local.scan_desc->rs_ntuples;
		if (out.count >= PIPELINE_DEFAULT_CHUNK_SIZE || (out.count > 0 && has_unread_on_page))
		{
			if (first_call && pg_yaap_trace_execution_path)
			{
				elog(LOG,
				     "pg_yaap: SeqScan.GetData first_call full_chunk=%u exhausted=%d has_filter=%d total_blocks=%u",
				     out.count,
				     local.exhausted ? 1 : 0,
				     has_filter ? 1 : 0,
				     global.shared != nullptr ? global.shared->total_blocks : 0);
			}
			return SourceResultType::HAVE_MORE_OUTPUT;
		}

		ReleaseSeqScanPage(local);
		if (first_call && pg_yaap_trace_execution_path)
			elog(LOG,
			     "pg_yaap: SeqScan.GetData first_call out_count=%u exhausted=%d has_filter=%d total_blocks=%u",
			     out.count,
			     local.exhausted ? 1 : 0,
			     has_filter ? 1 : 0,
			     global.shared != nullptr ? global.shared->total_blocks : 0);
		return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT
		                    : SourceResultType::FINISHED;
	}
}

int
ExecSeqScan::MaxThreads(ExecCtx &ctx) const
{
	/* Bug N: shared_payload_dp_ ctor field is InvalidDsaPointer until the
	 * leader self-allocates inside GetGlobalSourceState; reading it here
	 * collapsed RUN fan-out to 1 and serialized the entire scan onto
	 * worker 0 (loop_wait == active_w_task across w in {1,2,4,8}).
	 * Load-from-descriptor is the canonical cross-process channel
	 * (Bug H invariant). PipelineRunEvent::Schedule pre-invokes
	 * GetGlobalSourceState on the leader before EnqueueTasks calls
	 * MaxThreads, so the descriptor slot is populated by this point. */
	dsa_pointer dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	SeqScanSharedPayload *shared = ResolveSeqScanPayload(ctx, dp);
	return (int) ComputeMaxThreadsFromPayload(shared, ctx);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
