#include "operators/scan/scan_deform_planner.hpp"

#include <algorithm>

extern "C" {
#include "common/exec_runtime_config.hpp"
#include "postgres/compat/pg_tupdesc_compat.h"
#include "utils/elog.h"
}

#include "postgres/types/pg_edge_codec.hpp"
#include "runtime/dsm_control.hpp"
#include "vector/llvmjit_deform_datachunk.h"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap::pipeline::seq_scan_detail {

bool
SeqScanTraceEnabled(const ExecCtx &ctx) noexcept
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
		: static_cast<int>(pg_yaap::GetExecRuntimeConfig().jit_mode);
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
	if (!pg_yaap::GetExecRuntimeConfig().trace_hooks && !SeqScanTraceEnabled(ctx))
		return;
	elog(DEBUG1,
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
			YAAP_ERROR("pg_yaap: pg_yaap.jit = 'required' failed for SeqScan %s deformer (worker=%d): %s",
							role_name,
							ctx.worker_index,
							detail);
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
			col.host_type_tag(),
			col.derived_typlen(),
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
			YAAP_ERROR("pg_yaap: unsupported storage_phys=%u in SeqScan deform binding",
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
void
BuildDeformBindings(const SchemaDescriptor *out_schema,
                    SeqScanLocalState &local,
                    PipelineChunk &out,
                    DeformBindings &bindings)
{
	const uint16_t n = out_schema->n_columns;
	if (n > kDataChunkMaxSlots)
		YAAP_ERROR("pg_yaap: SeqScan projection schema has too many columns (%u)",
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
			YAAP_ERROR("pg_yaap: SeqScan projection column %u has invalid chunk slot %u",
			     static_cast<unsigned>(s),
			     static_cast<unsigned>(slot_idx));
		bindings.columns_data[s]  = ResolveChunkSlotDataHead(out, slot_idx, col.storage_phys);
		bindings.columns_validity[s] = &out.validity(slot_idx);
	}
}

int16_t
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

static inline int32_t
FilterInputNumericTypmodOverride(const FilterInputDesc &fi) noexcept
{
	if (!fi.source_is_decimal())
		return -1;
	const int prec = (fi.source_phys == yaap::core::PhysicalType::INT128) ? 38 : 18;
	return yaap::postgres::PgMakeNumericTypmod(prec, static_cast<int>(fi.numeric_scale));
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
                             SeqScanLocalState &local,
                             bool emit_rowref = false,
                             uint16_t rowref_chunk_slot = 0)
{
	if (out_schema == nullptr || out_schema->n_columns == 0 ||
	    filter_inputs == nullptr || n_filter_inputs == 0 ||
	    n_filter_inputs > kDataChunkMaxSlots ||
	    !local.filter_eval.initialized)
		return false;
	if (emit_rowref && rowref_chunk_slot >= kDataChunkMaxSlots)
		return false;

	local.single_pass_deform_program.reset();
	local.single_pass_extra_bindings.clear();

	const uint16_t n_proj = out_schema->n_columns;
	if (n_proj > kDataChunkMaxSlots)
		return false;

	uint16_t max_proj_slot = emit_rowref ? rowref_chunk_slot : 0;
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
	PgVector<uint8_t> used_slots(used_slots_cap, 0);
	if (emit_rowref)
		used_slots[rowref_chunk_slot] = 1;
	PgVector<uint16_t> slot_map(n_filter_inputs, 0);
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
			(int) leaf_attno - 1, (int) s, kind, fixed_len, col.chunk_slot, col.host_type_mod());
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
			(int) leaf_attno - 1, (int) next_target_idx, kind, fixed_len, free_slot,
			FilterInputNumericTypmodOverride(fi));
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

void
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
			YAAP_ERROR("pg_yaap: SeqScan projection column %u has invalid chunk slot %u",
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
		program.add_target((int) leaf_attno - 1, (int) s, kind, fixed_len, col.chunk_slot, col.host_type_mod());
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
		program.add_target((int) leaf_attno - 1, (int) input.dst_col, kind, fixed_len, input.dst_col,
						   FilterInputNumericTypmodOverride(input));
	}
	program.finalize();
	return true;
}

static bool
TryBuildPrewhereSplit(const FilterInputDesc *inputs,
                      uint16_t n_inputs,
                      TupleDesc tupdesc,
                      MemoryContext parent_mcxt,
                      SeqScanLocalState &local)
{
	if (inputs == nullptr || n_inputs < 2 || n_inputs > kDataChunkMaxSlots ||
	    tupdesc == nullptr || !local.filter_eval.initialized)
		return false;

	const auto &prog = local.filter_eval.local_program;
	const auto exprs = prog.ExprsView();
	const auto steps = prog.StepsView();
	const auto extra_args = prog.ExtraArgsView();
	if (exprs.size() < 2)
		return false;

	PgVector<uint16_t> preceding_varlenas(static_cast<size_t>(tupdesc->natts), 0);
	uint16_t varlena_seen = 0;
	for (int a = 0; a < tupdesc->natts; ++a)
	{
		preceding_varlenas[static_cast<size_t>(a)] = varlena_seen;
		PgYaapTupleAttr *cattr = pg_yaap_tupdesc_attr(tupdesc, a);
		if (cattr->attlen <= 0)
			++varlena_seen;
	}

	PgVector<int32_t> slot_to_input(kDataChunkMaxSlots, -1);
	PgVector<uint8_t> input_is_cheap(n_inputs, 0);
	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		const FilterInputDesc &fi = inputs[i];
		if (fi.dst_col >= kDataChunkMaxSlots || slot_to_input[fi.dst_col] >= 0)
			return false;
		slot_to_input[fi.dst_col] = static_cast<int32_t>(i);

		const int16_t leaf_attno = ResolveLeafAttno(fi.attno, local.attno_map, local.attno_map_len);
		if (leaf_attno <= 0 || leaf_attno > tupdesc->natts)
			return false;
		yaap::postgres::PgDeformKind kind;
		uint16_t fixed_len = 0;
		if (!MapFilterInputToDeformKind(fi, leaf_attno, tupdesc, kind, fixed_len))
			return false;

		using yaap::postgres::PgDeformKind;
		const bool is_fixed_scalar =
			kind == PgDeformKind::kBool1 ||
			kind == PgDeformKind::kChar1 ||
			kind == PgDeformKind::kInt16 ||
			kind == PgDeformKind::kInt32 ||
			kind == PgDeformKind::kDate32 ||
			kind == PgDeformKind::kUInt32 ||
			kind == PgDeformKind::kInt64 ||
			kind == PgDeformKind::kFloat4 ||
			kind == PgDeformKind::kFloat8;
		/* Fixed-width scalars in the fixed prefix or preceded by only a few
		 * varlena headers are still far cheaper to deform than varlena/NUMERIC
		 * filter columns (and the 512-row adaptive gate collapses if unhelpful). */
		if (is_fixed_scalar && preceding_varlenas[static_cast<size_t>(leaf_attno - 1)] <= 4u)
			input_is_cheap[i] = 1;
	}

	auto collect_expr_inputs = [&](const yaap::core::BoundExprDesc &ed,
	                               PgVector<uint8_t> &ref_mask) -> bool {
		auto mark_slot = [&](uint16_t slot) -> bool {
			if (yaap::core::IsExprScratchSlot(slot))
				return true;
			if (slot >= kDataChunkMaxSlots || slot_to_input[slot] < 0)
				return false;
			ref_mask[static_cast<size_t>(slot_to_input[slot])] = 1;
			return true;
		};
		if (ed.n_steps == 0)
			return mark_slot(ed.output_slot);
		if (static_cast<size_t>(ed.first_step_idx) + ed.n_steps > steps.size())
			return false;
		for (uint16_t s = 0; s < ed.n_steps; ++s)
		{
			const auto &st = steps[static_cast<size_t>(ed.first_step_idx) + s];
			const uint8_t n_in = std::min<uint8_t>(st.n_args, yaap::core::kExprStepInlineArgs);
			for (uint8_t k = 0; k < n_in; ++k)
			{
				if (!mark_slot(st.inline_args[k].slot))
					return false;
			}
			for (uint8_t k = yaap::core::kExprStepInlineArgs; k < st.n_args; ++k)
			{
				const size_t ea_idx = static_cast<size_t>(st.extra_args_offset) +
					(k - yaap::core::kExprStepInlineArgs);
				if (ea_idx >= extra_args.size() || !mark_slot(extra_args[ea_idx].slot))
					return false;
			}
		}
		return true;
	};

	PgVector<uint8_t> stage1_ref(n_inputs, 0);
	size_t pre_expr_count = 0;
	for (size_t e = 0; e + 1 < exprs.size(); ++e)
	{
		PgVector<uint8_t> cur_ref(n_inputs, 0);
		if (!collect_expr_inputs(exprs[e], cur_ref))
			return false;
		bool all_cheap = true;
		for (uint16_t i = 0; i < n_inputs; ++i)
		{
			if (cur_ref[i] != 0 && input_is_cheap[i] == 0)
			{
				all_cheap = false;
				break;
			}
		}
		if (!all_cheap)
			break;
		for (uint16_t i = 0; i < n_inputs; ++i)
			stage1_ref[i] |= cur_ref[i];
		pre_expr_count = e + 1;
	}
	if (pre_expr_count == 0)
		return false;

	bool has_stage1_input = false;
	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		if (stage1_ref[i] != 0)
		{
			has_stage1_input = true;
			break;
		}
	}
	if (!has_stage1_input)
		return false;

	PgVector<uint8_t> stage2_ref(n_inputs, 0);
	for (size_t e = pre_expr_count; e < exprs.size(); ++e)
	{
		if (!collect_expr_inputs(exprs[e], stage2_ref))
			return false;
	}

	bool defers_expensive_input = false;
	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		if (stage2_ref[i] != 0 && stage1_ref[i] == 0 && input_is_cheap[i] == 0)
		{
			defers_expensive_input = true;
			break;
		}
	}
	if (!defers_expensive_input)
		return false;

	local.prewhere_inputs.clear();
	local.late_filter_inputs.clear();
	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		if (stage1_ref[i] != 0)
			local.prewhere_inputs.push_back(inputs[i]);
		if (stage2_ref[i] != 0)
			local.late_filter_inputs.push_back(inputs[i]);
	}
	if (local.prewhere_inputs.empty() || local.late_filter_inputs.empty())
		return false;

	if (!BuildFilterDeformProgram(local.prewhere_inputs.data(),
	                              static_cast<uint16_t>(local.prewhere_inputs.size()),
	                              tupdesc,
	                              local.attno_map,
	                              local.attno_map_len,
	                              local.prewhere_deform_program) ||
	    !BuildFilterDeformProgram(local.late_filter_inputs.data(),
	                              static_cast<uint16_t>(local.late_filter_inputs.size()),
	                              tupdesc,
	                              local.attno_map,
	                              local.attno_map_len,
	                              local.late_filter_deform_program))
	{
		local.prewhere_inputs.clear();
		local.late_filter_inputs.clear();
		local.prewhere_deform_program.reset();
		local.late_filter_deform_program.reset();
		return false;
	}

	local.prewhere_deformer = MakePgUnique<DataChunkDeformer>(
		parent_mcxt, parent_mcxt, tupdesc, &local.prewhere_deform_program);
	local.late_filter_deformer = MakePgUnique<DataChunkDeformer>(
		parent_mcxt, parent_mcxt, tupdesc, &local.late_filter_deform_program);

	yaap::core::ExprProgram pre_prog;
	pre_prog.CopyOwnedFrom(prog);
	pre_prog.exprs.resize(pre_expr_count);
	pre_prog.max_scratch_slots = 0;
	pre_prog.max_scratch_slots = pre_prog.ComputeMaxScratchSlots();

	yaap::core::ExprProgram late_prog;
	late_prog.CopyOwnedFrom(prog);
	late_prog.exprs.assign(exprs.begin() + static_cast<std::ptrdiff_t>(pre_expr_count), exprs.end());
	late_prog.max_scratch_slots = 0;
	late_prog.max_scratch_slots = late_prog.ComputeMaxScratchSlots();

	local.prewhere_eval.Init(parent_mcxt, pre_prog);
	local.late_filter_eval.Init(parent_mcxt, late_prog);
	local.use_prewhere_split = true;
	local.prewhere_stage1_pass_rows = 0;
	return true;
}


/* Build filter-side DeformBindings against per-input scratch slots using
 * `source_decode_kind` so physical deform stride matches `BuildFilterDeformProgram`
 * across multi-row page batches (`filter_eval` promotes to `decode_kind` on read). */
void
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

void
EnsureSeqScanDeformersBuilt(const ExecCtx &ctx,
                            const SeqScanGlobalState &global,
                            SeqScanLocalState &local,
                            const SchemaDescriptor *out_schema,
                            const FilterInputDesc *filter_inputs,
                            uint16_t n_filter_inputs,
                            const yaap::core::ExprProgram &filter_program,
                            MemoryContext parent_mcxt)
{
	if (local.deform_programs_built)
		return;
	const bool has_filter_tape = !filter_program.Empty();
	if (out_schema->n_columns > 0 &&
	    BuildProjDeformProgramFromSchema(
	        out_schema, local.attno_map, local.attno_map_len, local.proj_deform_program))
	{
		local.proj_cols_data.assign(out_schema->n_columns, nullptr);
		local.proj_cols_validity.assign(out_schema->n_columns, nullptr);
		local.proj_deformer = MakePgUnique<DataChunkDeformer>(
			parent_mcxt, parent_mcxt, local.scan_tupdesc, &local.proj_deform_program);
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
			local.filter_eval.Init(parent_mcxt, filter_program);
		if (local.filter_chunk == nullptr)
			local.filter_chunk = MakePgDataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>(parent_mcxt);
		if (n_filter_inputs > 0)
		{
			if (!BuildFilterDeformProgram(filter_inputs,
			                              n_filter_inputs,
			                              local.scan_tupdesc,
			                              local.attno_map,
			                              local.attno_map_len,
			                              local.filter_deform_program))
				YAAP_ERROR("pg_yaap: failed to build SeqScan filter deformer");
			local.filter_cols_data.assign(n_filter_inputs, nullptr);
			local.filter_cols_validity.assign(n_filter_inputs, nullptr);
			local.filter_deformer = MakePgUnique<DataChunkDeformer>(
				parent_mcxt, parent_mcxt, local.scan_tupdesc, &local.filter_deform_program);
			(void) TryBuildPrewhereSplit(
				filter_inputs, n_filter_inputs, local.scan_tupdesc, parent_mcxt, local);
		}
	}
	local.deform_programs_built = true;
}

void
MaybeAdaptSeqScanDeformMode(const ExecCtx &ctx,
                            const SeqScanGlobalState &global,
                            SeqScanLocalState &local,
                            const SchemaDescriptor *out_schema,
                            const FilterInputDesc *filter_inputs,
                            uint16_t n_filter_inputs,
                            bool zero_col_output,
                            bool emit_rowref,
                            uint16_t rowref_chunk_slot,
                            MemoryContext parent_mcxt)
{
	if (local.adaptive_decision_made || local.adaptive_eval_rows < 512u)
		return;
	local.adaptive_decision_made = true;
	if (!zero_col_output && local.proj_deformer != nullptr &&
	    n_filter_inputs > 0 &&
	    static_cast<uint64_t>(local.adaptive_pass_rows) * 100ull >=
	        static_cast<uint64_t>(local.adaptive_eval_rows) * 60ull &&
	    BuildSinglePassDeformProgram(
	        out_schema, filter_inputs, n_filter_inputs, local.scan_tupdesc,
	        parent_mcxt, local, emit_rowref, rowref_chunk_slot))
	{
		local.single_pass_deformer = MakePgUnique<DataChunkDeformer>(
			parent_mcxt, parent_mcxt, local.scan_tupdesc, &local.single_pass_deform_program);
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
		local.use_prewhere_split = false;
		return;
	}

	if (local.use_prewhere_split &&
	    static_cast<uint64_t>(local.prewhere_stage1_pass_rows) * 100ull >
	        static_cast<uint64_t>(local.adaptive_eval_rows) * 85ull)
	{
		local.use_prewhere_split = false;
	}

	if (local.use_prewhere_split)
	{
		if (local.prewhere_deformer != nullptr)
		{
			TryAttachSeqScanJitDeformer(ctx,
			                            global,
			                            local.scan_tupdesc,
			                            local.prewhere_deform_program,
			                            *local.prewhere_deformer,
			                            local.prewhere_jit_func,
			                            local.prewhere_jit_batch_func,
			                            local.prewhere_jit_context,
			                            "prewhere_filter");
		}
		if (local.late_filter_deformer != nullptr &&
		    static_cast<uint64_t>(local.prewhere_stage1_pass_rows) * 100ull >=
		        static_cast<uint64_t>(local.adaptive_eval_rows) * 2ull)
		{
			TryAttachSeqScanJitDeformer(ctx,
			                            global,
			                            local.scan_tupdesc,
			                            local.late_filter_deform_program,
			                            *local.late_filter_deformer,
			                            local.late_filter_jit_func,
			                            local.late_filter_jit_batch_func,
			                            local.late_filter_jit_context,
			                            "late_filter");
		}
	}
	else if (local.filter_deformer != nullptr)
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

}  // namespace pg_yaap::pipeline::seq_scan_detail
