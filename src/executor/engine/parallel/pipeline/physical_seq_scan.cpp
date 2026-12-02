#include "parallel/pipeline/physical_seq_scan.hpp"
#include "parallel/pipeline/execution_slots.hpp"
#include "parallel/pipeline/dsm_control.hpp"

extern "C" {
#include "access/heapam.h"
#include "access/htup_details.h"
#include "access/tableam.h"
#include "catalog/pg_type_d.h"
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

extern int  pg_yaap_parallel_max_workers;
extern bool pg_yaap_jit_deform;
extern bool pg_yaap_trace_hooks;
extern bool pg_yaap_trace_execution_path;

extern Datum int8_numeric(PG_FUNCTION_ARGS);
extern Datum numeric_mul(PG_FUNCTION_ARGS);
extern Datum numeric_int8(PG_FUNCTION_ARGS);
}

#include <algorithm>
#include <cmath>
#include <string_view>

#include "parallel/pipeline/cancel.hpp"
#include "parallel/pipeline/pipeline_descriptor.hpp"
#include "parallel/pipeline/physical_seq_scan_page_prepare.hpp"
#include "parallel/pipeline/physical_seq_scan_read_stream.hpp"
#ifdef USE_LLVM
#include "llvmjit_deform_datachunk.h"
#endif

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

static inline bool
SeqScanJitDeformEnabled(const ExecCtx &ctx)
{
	/* The session GUC is not propagated to PostgreSQL bgworker processes. */
	return ctx.control != nullptr
		? ctx.control->jit_deform != 0
		: pg_yaap_jit_deform;
}

static constexpr BlockNumber kMinBlocksForSeqScanJit = 32768;

static inline bool
ShouldCompileSeqScanJit(const ExecCtx &ctx, const SeqScanGlobalState &global)
{
	return SeqScanJitDeformEnabled(ctx) &&
		global.shared != nullptr &&
		global.shared->total_blocks >= kMinBlocksForSeqScanJit;
}

static void
LogSeqScanDeformerJitDecision(const ExecCtx &ctx,
							 const char *kind,
							 const DeformProgram &program,
							 bool compiled,
							 const char *reason)
{
	if (!pg_yaap_trace_hooks && !SeqScanTraceEnabled(ctx))
		return;
	elog(LOG,
		 "pg_yaap: SeqScan %s deformer worker=%d targets=%d last_att=%d jit=%s%s%s",
		 kind,
		 ctx.worker_index,
		 program.ntargets,
		 program.last_att_index,
		 compiled ? "on" : "off",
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
                            JitContext *&out_ctx,
                            const char *role_name)
{
	bool compiled = false;
	const char *reason = nullptr;
#ifdef USE_LLVM
	if (ShouldCompileSeqScanJit(ctx, global))
	{
		JitDeformFunc      fn = nullptr;
		JitDeformBatchFunc batch_fn = nullptr;
		JitContext        *jc = nullptr;
		const char        *err = nullptr;
		if (pg_yaap_try_compile_jit_deform_to_datachunk(tupdesc,
		                                                &program,
		                                                &fn,
		                                                &jc,
		                                                &err,
		                                                &batch_fn) &&
		    fn != nullptr)
		{
			compiled = true;
			out_fn = fn;
			out_batch_fn = batch_fn;
			out_ctx = jc;
			deformer.set_jit_func(fn);
			if (batch_fn != nullptr)
				deformer.set_jit_batch_func(batch_fn);
			if (jc != nullptr)
				pg_yaap_register_llvm_jit_context(jc);
		}
		else
		{
			reason = (err != nullptr && err[0] != '\0')
				? err : "compile returned false without failure reason";
		}
	}
	else if (!SeqScanJitDeformEnabled(ctx))
	{
		reason = "disabled by pg_yaap.jit_deform";
	}
	else
	{
		reason = "skipped below kMinBlocksForSeqScanJit";
	}
#else
	(void) global;
	(void) tupdesc;
	(void) deformer;
	(void) out_fn;
	(void) out_batch_fn;
	(void) out_ctx;
#endif
	LogSeqScanDeformerJitDecision(ctx, role_name, program, compiled, reason);
}

static SchemaDescriptor *
ResolveSchemaDescriptor(dsa_area *dsa, dsa_pointer dp)
{
	if (!DsaPointerIsValid(dp))
		return nullptr;
	return static_cast<SchemaDescriptor *>(dsa_get_address(dsa, dp));
}

static FilterInputDesc *
ResolveFilterInputs(dsa_area *dsa, dsa_pointer dp)
{
	if (!DsaPointerIsValid(dp))
		return nullptr;
	return static_cast<FilterInputDesc *>(dsa_get_address(dsa, dp));
}

static FilterExprDesc *
ResolveFilterExprs(dsa_area *dsa, dsa_pointer dp)
{
	if (!DsaPointerIsValid(dp))
		return nullptr;
	return static_cast<FilterExprDesc *>(dsa_get_address(dsa, dp));
}

static FilterStep *
ResolveFilterSteps(dsa_area *dsa, dsa_pointer dp)
{
	if (!DsaPointerIsValid(dp))
		return nullptr;
	return static_cast<FilterStep *>(dsa_get_address(dsa, dp));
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
 * Map planner-published per-column decode kind onto the deformer's
 * physical decode kind. The two enums are intentionally distinct:
 * ColumnDecodeKind is the projection-layer contract (lives in the
 * descriptor IR, must stay stable across processes); DeformDecodeKind
 * is the physical decoder's per-target tag and may add new kinds
 * (e.g. kBpchar1) without touching the descriptor format. Returns
 * false for ColumnDecodeKind::NONE so caller can hard-error.
 */
static inline bool
MapColumnToDeformKind(const ColumnSchema &col,
                      DeformDecodeKind &out_kind,
                      uint16_t &out_fixed_len)
{
	using yaap::adapter::postgres::PgCodecKind;
	out_fixed_len = 0;

	if (col.codec.kind != PgCodecKind::kNone)
	{
		switch (col.codec.kind)
		{
			case PgCodecKind::kBool:
				out_kind = DeformDecodeKind::kBool1;
				return true;
			case PgCodecKind::kChar1:
				out_kind = DeformDecodeKind::kChar1;
				return true;
			case PgCodecKind::kBpchar:
				out_kind = (col.decode_kind == ColumnDecodeKind::INT32_CHAR)
					? DeformDecodeKind::kBpchar1
					: DeformDecodeKind::kStringRef;
				return true;
			case PgCodecKind::kDate:
				out_kind = DeformDecodeKind::kDate32;
				return true;
			case PgCodecKind::kInt2:
				out_kind = DeformDecodeKind::kInt16;
				return true;
			case PgCodecKind::kInt4:
				out_kind = DeformDecodeKind::kInt32;
				return true;
			case PgCodecKind::kUInt32Oid:
				out_kind = DeformDecodeKind::kUInt32;
				return true;
			case PgCodecKind::kInt8:
			case PgCodecKind::kTime:
			case PgCodecKind::kTimestamp:
			case PgCodecKind::kTimestamptz:
				out_kind = DeformDecodeKind::kInt64;
				return true;
			case PgCodecKind::kNumericScaled:
				out_kind = DeformDecodeKind::kNumeric;
				return true;
			case PgCodecKind::kFloat4:
				out_kind = DeformDecodeKind::kFloat4ToDouble;
				return true;
			case PgCodecKind::kFloat8:
				out_kind = DeformDecodeKind::kFloat8;
				return true;
			case PgCodecKind::kName:
				out_kind = DeformDecodeKind::kName;
				return true;
			case PgCodecKind::kText:
			case PgCodecKind::kVarchar:
			case PgCodecKind::kBytea:
			case PgCodecKind::kVarlenaPassThrough:
				out_kind = DeformDecodeKind::kVarlenaRaw;
				return true;
			case PgCodecKind::kUuid:
			case PgCodecKind::kFixedPassThrough:
				out_kind = DeformDecodeKind::kFixedBytes;
				out_fixed_len = col.codec.fixed_len > 0
					? col.codec.fixed_len
					: (col.typlen > 0 ? static_cast<uint16_t>(col.typlen) : 0);
				return true;
			case PgCodecKind::kByValPassThrough:
				if (col.decode_kind == ColumnDecodeKind::DOUBLE_FLOAT8)
					out_kind = (col.codec.byval_len == 4)
						? DeformDecodeKind::kFloat4ToDouble
						: DeformDecodeKind::kFloat8;
				else if (col.decode_kind == ColumnDecodeKind::INT64_INT8)
					out_kind = (col.codec.byval_len == 4)
						? DeformDecodeKind::kUInt32
						: DeformDecodeKind::kInt64;
				else if (col.codec.byval_len == 1)
					out_kind = DeformDecodeKind::kChar1;
				else if (col.codec.byval_len == 2)
					out_kind = DeformDecodeKind::kInt16;
				else
					out_kind = DeformDecodeKind::kInt32;
				return true;
			case PgCodecKind::kCString:
			case PgCodecKind::kNone:
				break;
		}
	}

	switch (col.decode_kind)
	{
		case ColumnDecodeKind::INT32_CHAR:
			out_kind = (col.type_oid == BPCHAROID)
				? DeformDecodeKind::kBpchar1
				: DeformDecodeKind::kChar1;
			return true;
		case ColumnDecodeKind::INT32_DATE:
			out_kind = DeformDecodeKind::kDate32;
			return true;
		case ColumnDecodeKind::INT32_INT4:
			if (col.type_oid == BOOLOID)
				out_kind = DeformDecodeKind::kBool1;
			else if (col.type_oid == INT2OID)
				out_kind = DeformDecodeKind::kInt16;
			else
				out_kind = DeformDecodeKind::kInt32;
			return true;
		case ColumnDecodeKind::INT64_INT8:
			out_kind = (col.type_oid == OIDOID)
				? DeformDecodeKind::kUInt32
				: DeformDecodeKind::kInt64;
			return true;
		case ColumnDecodeKind::INT64_NUMERIC_SCALED:
			out_kind = DeformDecodeKind::kNumeric;
			return true;
		case ColumnDecodeKind::DOUBLE_FLOAT8:
			out_kind = (col.type_oid == FLOAT4OID)
				? DeformDecodeKind::kFloat4ToDouble
				: DeformDecodeKind::kFloat8;
			return true;
		case ColumnDecodeKind::STRING_REF:
			if (col.type_oid == NAMEOID)
				out_kind = DeformDecodeKind::kName;
			else if (col.type_oid == UUIDOID)
			{
				out_kind = DeformDecodeKind::kFixedBytes;
				out_fixed_len = 16;
			}
			else
				out_kind = DeformDecodeKind::kStringRef;
			return true;
		case ColumnDecodeKind::NONE:
		default:
			return false;
	}
}

static inline void *
ResolveChunkSlotDataHead(PipelineChunk &chunk, uint8_t slot_idx, ColumnDecodeKind kind)
{
	switch (kind)
	{
		case ColumnDecodeKind::INT32_CHAR:
		case ColumnDecodeKind::INT32_DATE:
		case ColumnDecodeKind::INT32_INT4:
			return static_cast<void *>(chunk.int32_columns[slot_idx]);
		case ColumnDecodeKind::INT64_INT8:
		case ColumnDecodeKind::INT64_NUMERIC_SCALED:
			return static_cast<void *>(chunk.int64_columns[slot_idx]);
		case ColumnDecodeKind::DOUBLE_FLOAT8:
			return static_cast<void *>(chunk.double_columns[slot_idx]);
		case ColumnDecodeKind::STRING_REF:
			return static_cast<void *>(chunk.string_columns[slot_idx]);
		default:
			elog(ERROR, "pg_yaap: unsupported ColumnDecodeKind=%u in SeqScan deform binding",
			     static_cast<unsigned>(kind));
	}
}

/*
 * Build per-schema-column DeformBindings for the given output chunk.
 * Invariant: BuildDeformProgramFromSchema stamps target.dst_col with the
 * source schema column index (NOT chunk_slot), and the deformer writes
 * bindings.columns_data[dst_col]. We therefore index bindings by schema
 * column index s in [0, n_columns), and route each schema column to its
 * per-storage chunk array via columns[s].chunk_slot + decode_kind.
 *
 * Heads point at row 0; the deformer offsets by row_idx.
 */
static inline void
BuildDeformBindings(const SchemaDescriptor *out_schema,
                    PipelineChunk &out,
                    DeformBindings &bindings)
{
	const uint16_t n = out_schema->n_columns;
	if (n > kMaxDeformTargets)
		elog(ERROR, "pg_yaap: SeqScan projection schema has too many columns (%u)",
		     static_cast<unsigned>(n));
	bindings.ncolumns = n;
	bindings.owner_chunk = &out;
	for (uint16_t s = 0; s < n; ++s)
	{
		const ColumnSchema &col = out_schema->columns[s];
		const uint8_t       slot_idx = col.chunk_slot;
		if (slot_idx >= kDataChunkMaxSlots)
			elog(ERROR,
			     "pg_yaap: SeqScan projection column %u has invalid chunk slot %u",
			     static_cast<unsigned>(s),
			     static_cast<unsigned>(slot_idx));
		bindings.columns_data[s]  = ResolveChunkSlotDataHead(out, slot_idx, col.decode_kind);
		bindings.columns_nulls[s] = out.nulls[slot_idx];
	}
}

static bool
MapFilterInputToDeformKind(const FilterInputDesc &input,
                           TupleDesc tupdesc,
                           DeformDecodeKind &out_kind,
                           uint16_t &out_fixed_len)
{
	out_fixed_len = 0;
	if (input.attno <= 0)
		return false;

	Form_pg_attribute attr = (tupdesc != nullptr && input.attno <= tupdesc->natts)
		? TupleDescAttr(tupdesc, input.attno - 1)
		: nullptr;
	if (attr != nullptr)
	{
		switch (attr->atttypid)
		{
			case BOOLOID:
				out_kind = DeformDecodeKind::kBool1;
				return true;
			case CHAROID:
				out_kind = DeformDecodeKind::kChar1;
				return true;
			case BPCHAROID:
				out_kind = (input.source_decode_kind == ColumnDecodeKind::INT32_CHAR)
					? DeformDecodeKind::kBpchar1
					: DeformDecodeKind::kStringRef;
				return true;
			case DATEOID:
				out_kind = DeformDecodeKind::kDate32;
				return true;
			case INT2OID:
				out_kind = DeformDecodeKind::kInt16;
				return true;
			case INT4OID:
				out_kind = DeformDecodeKind::kInt32;
				return true;
			case INT8OID:
			case TIMEOID:
			case TIMESTAMPOID:
			case TIMESTAMPTZOID:
				out_kind = DeformDecodeKind::kInt64;
				return true;
			case OIDOID:
			case REGPROCOID:
			case REGPROCEDUREOID:
			case REGOPEROID:
			case REGOPERATOROID:
			case REGCLASSOID:
			case REGTYPEOID:
			case REGROLEOID:
			case REGNAMESPACEOID:
			case XIDOID:
			case CIDOID:
				out_kind = DeformDecodeKind::kUInt32;
				return true;
			case NUMERICOID:
				out_kind = DeformDecodeKind::kNumeric;
				return true;
			case FLOAT4OID:
				out_kind = DeformDecodeKind::kFloat4ToDouble;
				return true;
			case FLOAT8OID:
				out_kind = DeformDecodeKind::kFloat8;
				return true;
			case NAMEOID:
				out_kind = DeformDecodeKind::kName;
				return true;
			case UUIDOID:
				out_kind = DeformDecodeKind::kFixedBytes;
				out_fixed_len = 16;
				return true;
			case TEXTOID:
			case VARCHAROID:
			case BYTEAOID:
				out_kind = DeformDecodeKind::kVarlenaRaw;
				return true;
			default:
				break;
		}
	}

	switch (input.source_decode_kind)
	{
		case ColumnDecodeKind::INT32_CHAR:
			out_kind = (attr != nullptr && !attr->attbyval)
				? DeformDecodeKind::kBpchar1
				: DeformDecodeKind::kChar1;
			return true;
		case ColumnDecodeKind::INT32_DATE:
			out_kind = DeformDecodeKind::kDate32;
			return true;
		case ColumnDecodeKind::INT32_INT4:
			if (attr != nullptr && attr->attbyval)
			{
				if (attr->attlen == 1)
					out_kind = DeformDecodeKind::kChar1;
				else if (attr->attlen == 2)
					out_kind = DeformDecodeKind::kInt16;
				else
					out_kind = DeformDecodeKind::kInt32;
			}
			else
				out_kind = DeformDecodeKind::kInt32;
			return true;
		case ColumnDecodeKind::INT64_INT8:
			out_kind = (attr != nullptr && attr->attbyval && attr->attlen == 4)
				? DeformDecodeKind::kUInt32
				: DeformDecodeKind::kInt64;
			return true;
		case ColumnDecodeKind::INT64_NUMERIC_SCALED:
			out_kind = DeformDecodeKind::kNumeric;
			return true;
		case ColumnDecodeKind::DOUBLE_FLOAT8:
			out_kind = (attr != nullptr && attr->attlen == 4)
				? DeformDecodeKind::kFloat4ToDouble
				: DeformDecodeKind::kFloat8;
			return true;
		case ColumnDecodeKind::STRING_REF:
			if (attr != nullptr && !attr->attbyval && attr->attlen > 0)
			{
				out_kind = DeformDecodeKind::kFixedBytes;
				out_fixed_len = static_cast<uint16_t>(attr->attlen);
			}
			else
			{
				out_kind = DeformDecodeKind::kVarlenaRaw;
			}
			return true;
		default:
			return false;
	}
}

static bool
BuildSinglePassDeformProgram(const SchemaDescriptor *out_schema,
                             const FilterInputDesc *filter_inputs,
                             uint16_t n_filter_inputs,
                             TupleDesc tupdesc,
                             SeqScanLocalState &local)
{
	if (out_schema == nullptr || out_schema->n_columns == 0 ||
	    filter_inputs == nullptr || n_filter_inputs == 0 ||
	    n_filter_inputs > FILTER_MAX_INPUTS)
		return false;

	local.single_pass_deform_program.reset();
	local.single_pass_extra_count = 0;

	bool used_slots[kDataChunkMaxSlots]{};
	const uint16_t n_proj = out_schema->n_columns;
	if (n_proj > kMaxDeformTargets)
		return false;

	for (uint16_t s = 0; s < n_proj; ++s)
	{
		const ColumnSchema &col = out_schema->columns[s];
		DeformDecodeKind kind;
		uint16_t fixed_len = 0;
		if (col.src_attno <= 0 || col.chunk_slot >= kDataChunkMaxSlots ||
		    !MapColumnToDeformKind(col, kind, fixed_len))
			return false;
		used_slots[col.chunk_slot] = true;
		local.single_pass_deform_program.add_target(
			(int) col.src_attno - 1, (int) s, kind, fixed_len, col.chunk_slot);
	}

	uint16_t next_target_idx = n_proj;
	for (uint16_t i = 0; i < n_filter_inputs; ++i)
	{
		const FilterInputDesc &fi = filter_inputs[i];
		local.single_pass_filter_inputs[i] = fi;

		int matched_slot = -1;
		for (uint16_t s = 0; s < n_proj; ++s)
		{
			const ColumnSchema &col = out_schema->columns[s];
			if (col.src_attno == fi.attno && col.decode_kind == fi.source_decode_kind)
			{
				matched_slot = col.chunk_slot;
				break;
			}
		}
		if (matched_slot >= 0)
		{
			local.single_pass_filter_inputs[i].dst_col = static_cast<uint8_t>(matched_slot);
			continue;
		}

		if (next_target_idx >= kMaxDeformTargets)
			return false;

		int free_slot = -1;
		for (uint16_t slot = 0; slot < kDataChunkMaxSlots; ++slot)
		{
			if (!used_slots[slot])
			{
				free_slot = static_cast<int>(slot);
				used_slots[slot] = true;
				break;
			}
		}
		if (free_slot < 0)
			return false;

		DeformDecodeKind kind;
		uint16_t fixed_len = 0;
		if (!MapFilterInputToDeformKind(fi, tupdesc, kind, fixed_len))
			return false;
		local.single_pass_deform_program.add_target(
			(int) fi.attno - 1, (int) next_target_idx, kind, fixed_len, static_cast<uint8_t>(free_slot));
		local.single_pass_extra_bindings[local.single_pass_extra_count++] =
			SeqScanLocalState::SinglePassExtraBinding{
				static_cast<uint8_t>(free_slot),
				fi.source_decode_kind
			};
		local.single_pass_filter_inputs[i].dst_col = static_cast<uint8_t>(free_slot);
		++next_target_idx;
	}

	local.single_pass_deform_program.finalize();
	return true;
}

static inline void
BuildSinglePassDeformBindings(const SchemaDescriptor *out_schema,
                              const SeqScanLocalState &local,
                              PipelineChunk &out,
                              DeformBindings &bindings)
{
	BuildDeformBindings(out_schema, out, bindings);
	const uint16_t base = out_schema->n_columns;
	for (uint16_t i = 0; i < local.single_pass_extra_count; ++i)
	{
		const auto &extra = local.single_pass_extra_bindings[i];
		const uint16_t target_idx = base + i;
		bindings.columns_data[target_idx] =
			ResolveChunkSlotDataHead(out, extra.chunk_slot, extra.decode_kind);
		bindings.columns_nulls[target_idx] = out.nulls[extra.chunk_slot];
	}
	bindings.ncolumns = static_cast<uint16_t>(base + local.single_pass_extra_count);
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
                                  DeformProgram &program)
{
	program.reset();
	const uint16_t n = out_schema->n_columns;
	if (n > kMaxDeformTargets)
		return false;
	for (uint16_t s = 0; s < n; ++s)
	{
		const ColumnSchema &col = out_schema->columns[s];
		DeformDecodeKind    kind;
		uint16_t            fixed_len = 0;
		if (col.src_attno <= 0)
			return false;
		if (!MapColumnToDeformKind(col, kind, fixed_len))
			return false;
		program.add_target((int) col.src_attno - 1, (int) s, kind, fixed_len, col.chunk_slot);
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
			        DeformProgram &program)
{
	program.reset();
	if (inputs == nullptr || n_inputs == 0)
		return false;
	if (n_inputs > FILTER_MAX_INPUTS)
		return false;

	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		const FilterInputDesc &input = inputs[i];
		if (input.attno <= 0)
			return false;

		DeformDecodeKind kind;
		uint16_t fixed_len = 0;
		if (!MapFilterInputToDeformKind(input, tupdesc, kind, fixed_len))
			return false;
		program.add_target((int) input.attno - 1, (int) input.dst_col, kind, fixed_len, input.dst_col);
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
			         DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE> &qchunk,
			         DeformBindings &bindings)
{
	bindings.ncolumns = n_inputs;
	bindings.owner_chunk = &qchunk;
	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		const uint8_t dst = inputs[i].dst_col;
		void *data_head = nullptr;
		switch (inputs[i].source_decode_kind)
		{
			case ColumnDecodeKind::INT32_CHAR:
			case ColumnDecodeKind::INT32_DATE:
			case ColumnDecodeKind::INT32_INT4:
				data_head = static_cast<void *>(qchunk.int32_columns[dst]);
				break;
			case ColumnDecodeKind::INT64_INT8:
			case ColumnDecodeKind::INT64_NUMERIC_SCALED:
				data_head = static_cast<void *>(qchunk.int64_columns[dst]);
				break;
			case ColumnDecodeKind::DOUBLE_FLOAT8:
				data_head = static_cast<void *>(qchunk.double_columns[dst]);
				break;
			case ColumnDecodeKind::STRING_REF:
				data_head = static_cast<void *>(qchunk.string_columns[dst]);
				break;
			default:
				elog(ERROR, "pg_yaap: qual source_decode_kind=%u unsupported",
				     static_cast<unsigned>(inputs[i].source_decode_kind));
		}
		bindings.columns_data[dst]  = data_head;
		bindings.columns_nulls[dst] = qchunk.nulls[dst];
	}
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
                        bool is_int64,
                        int64_t &key_val)
{
	const bool has_nulls = (hdr->t_infomask & HEAP_HASNULL) != 0;
	const uint32_t tup_natts = HeapTupleHeaderGetNatts(hdr);
	if (likely(!has_nulls && attcacheoff >= 0 && attno <= tup_natts))
	{
		const char *tup_base = reinterpret_cast<const char *>(hdr) + hdr->t_hoff;
		if (is_int64)
		{
			std::memcpy(&key_val, tup_base + attcacheoff, sizeof(int64_t));
		}
		else
		{
			int32_t v32;
			std::memcpy(&v32, tup_base + attcacheoff, sizeof(int32_t));
			key_val = static_cast<int64_t>(v32);
		}
		return true;
	}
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
	key_val = is_int64 ? DatumGetInt64(d) : static_cast<int64_t>(DatumGetInt32(d));
	return true;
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
	if (n == 0 || local.n_active_runtime_filters == 0 || local.all_runtime_filters_disabled)
		return n;

	uint32_t word_idxs[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint64_t word_masks[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint16_t cand_pos[PIPELINE_DEFAULT_CHUNK_SIZE];

	for (uint8_t rfi = 0; rfi < local.n_active_runtime_filters && n > 0; ++rfi)
	{
		auto &af = local.active_runtime_filters[rfi];
		if (af.disabled)
			continue;

		if (af.decided && af.attcacheoff >= 0)
		{
			uint16_t out = 0;
			if (!af.bloom_usable)
			{
				for (uint16_t i = 0; i < n; ++i)
				{
					HeapTupleHeader hdr = hdrs[i];
					const OffsetNumber offnum = offnums[i];
					int64_t key_val = 0;
					if (!ExtractRuntimeFilterKey(hdr, offnum, page, blkno, table_oid,
							local.scan_tupdesc, af.attno, af.attcacheoff, af.is_int64, key_val))
						continue;
					if (!af.has_minmax || (key_val >= af.min_val && key_val <= af.max_val))
					{
						hdrs[out] = hdr;
						offnums[out] = offnum;
						++out;
					}
				}
				n = out;
				continue;
			}

			uint16_t m = 0;
			for (uint16_t i = 0; i < n; ++i)
			{
				int64_t key_val = 0;
				if (!ExtractRuntimeFilterKey(hdrs[i], offnums[i], page, blkno, table_oid,
						local.scan_tupdesc, af.attno, af.attcacheoff, af.is_int64, key_val))
					continue;
				if (af.has_minmax && (key_val < af.min_val || key_val > af.max_val))
					continue;
				const uint64_t h = RuntimeFilterHashKey(key_val);
				word_idxs[m] = static_cast<uint32_t>(h >> 32) & af.word_mask;
				word_masks[m] = RuntimeFilterWordMask(h);
				cand_pos[m] = i;
				++m;
			}

			constexpr uint16_t kPrefetchDist = 8;
			const uint16_t pre = std::min(kPrefetchDist, m);
			for (uint16_t p = 0; p < pre; ++p)
				__builtin_prefetch(&af.words[word_idxs[p]], 0, 0);
			for (uint16_t k = 0; k < m; ++k)
			{
				if (k + kPrefetchDist < m)
					__builtin_prefetch(&af.words[word_idxs[k + kPrefetchDist]], 0, 0);
				const uint64_t word = *reinterpret_cast<const uint64_t *>(&af.words[word_idxs[k]]);
				if ((word & word_masks[k]) == word_masks[k])
				{
					const uint16_t pos = cand_pos[k];
					hdrs[out] = hdrs[pos];
					offnums[out] = offnums[pos];
					++out;
				}
			}
			n = out;
			continue;
		}

		uint16_t out = 0;
		for (uint16_t i = 0; i < n; ++i)
		{
			HeapTupleHeader hdr = hdrs[i];
			const OffsetNumber offnum = offnums[i];
			int64_t key_val = 0;
			bool passed = ExtractRuntimeFilterKey(hdr, offnum, page, blkno, table_oid,
				local.scan_tupdesc, af.attno, af.attcacheoff, af.is_int64, key_val);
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

} // namespace

void
PhysicalSeqScan::InitializeSharedSourceState(ExecCtx &ctx)
{
	dsa_pointer shared_payload_dp = DsaPointerIsValid(shared_payload_dp_) ? shared_payload_dp_ :
		LoadSharedPayloadFromDescriptor(this);
	if (DsaPointerIsValid(shared_payload_dp))
		return;

	Relation rel = relation_open(relid_, AccessShareLock);
	BlockNumber total = RelationGetNumberOfBlocks(rel);

	shared_payload_dp = dsa_allocate0(ctx.dsa, sizeof(SeqScanSharedPayload));
	auto *payload = static_cast<SeqScanSharedPayload *>(
		dsa_get_address(ctx.dsa, shared_payload_dp));
	table_block_parallelscan_initialize(rel, (ParallelTableScanDesc) &payload->pbscan);
	payload->total_blocks = total;
	relation_close(rel, AccessShareLock);
	StoreSharedPayloadOnDescriptor(this, shared_payload_dp);
}

std::unique_ptr<GlobalSourceState>
PhysicalSeqScan::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = std::make_unique<SeqScanGlobalState>();
	state->dsa = ctx.dsa;
	state->desc = desc_;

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
PhysicalSeqScan::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	auto &global = static_cast<SeqScanGlobalState &>(gstate);
	std::unique_ptr<SeqScanLocalState> local = std::make_unique<SeqScanLocalState>();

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
PhysicalSeqScan::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<SeqScanGlobalState &>(input.global_state);
	auto &local = static_cast<SeqScanLocalState &>(input.local_state);
	const bool first_call = !local.diag_first_call_logged;

	if (first_call)
		local.diag_first_call_logged = true;

	out.reset_lightweight();

	if (local.exhausted || global.shared == nullptr)
		return SourceResultType::FINISHED;

	if (!local.descriptor_cache_ready)
	{
		local.out_schema_cache = ResolveSchemaDescriptor(global.dsa, output_schema_dp_);
		if (local.out_schema_cache == nullptr)
			elog(ERROR, "pg_yaap: PhysicalSeqScan output_schema_dp not published");
		local.filter_inputs_cache = ResolveFilterInputs(global.dsa, filter_inputs_dp_);
		local.filter_exprs_cache = ResolveFilterExprs(global.dsa, filter_exprs_dp_);
		local.filter_steps_cache = ResolveFilterSteps(global.dsa, filter_steps_dp_);
		local.filter_string_consts_cache = DsaPointerIsValid(filter_string_consts_dp_)
			? static_cast<const char *>(dsa_get_address(global.dsa, filter_string_consts_dp_))
			: nullptr;
		if (n_filter_inputs_ > 0 && local.filter_inputs_cache == nullptr)
			elog(ERROR, "pg_yaap: PhysicalSeqScan filter_inputs_dp not published");
		if (n_filter_exprs_ > 0 && local.filter_exprs_cache == nullptr)
			elog(ERROR, "pg_yaap: PhysicalSeqScan filter_exprs_dp not published");
		if (n_filter_steps_ > 0 && local.filter_steps_cache == nullptr)
			elog(ERROR, "pg_yaap: PhysicalSeqScan filter_steps_dp not published");
		if (filter_bool_regs_ > FILTER_MAX_BOOL_REGS)
			elog(ERROR, "pg_yaap: PhysicalSeqScan filter bool register overflow (%u)",
			     static_cast<unsigned>(filter_bool_regs_));
		local.n_active_runtime_filters = 0;
		local.all_runtime_filters_disabled = false;
		local.runtime_filter_empty_shortcircuit = false;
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
			if (rf_desc.attno < 1 || rf_desc.attno > local.scan_tupdesc->natts)
				continue;
			Form_pg_attribute attr = TupleDescAttr(local.scan_tupdesc, rf_desc.attno - 1);
			if (attr->attisdropped)
				continue;
			CompactAttribute *cattr = TupleDescCompactAttr(local.scan_tupdesc, rf_desc.attno - 1);
			auto &af = local.active_runtime_filters[local.n_active_runtime_filters++];
			af.attno = rf_desc.attno;
			af.is_int64 = (rf_desc.decode_kind == ColumnDecodeKind::INT64_INT8);
			const int16 expected_len = af.is_int64 ? 8 : 4;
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
					for (int a = 0; a < rf_desc.attno - 1; ++a)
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
		local.descriptor_cache_ready = true;
	}
	if (local.runtime_filter_empty_shortcircuit)
		return SourceResultType::FINISHED;

	SchemaDescriptor *out_schema = local.out_schema_cache;
	FilterInputDesc *filter_inputs = local.filter_inputs_cache;
	FilterExprDesc *filter_exprs = local.filter_exprs_cache;
	FilterStep *filter_steps = local.filter_steps_cache;
	const char *filter_string_consts = local.filter_string_consts_cache;

	(void) ctx;

	/*
	 * First-call deformer build. Why here (not in GetLocalSourceState):
	 * out_schema is resolved from a DSA pointer that is only valid after
	 * descriptor publish; the local-state ctor runs before that for
	 * leader-self-allocate paths. Builds BOTH projection and filter programs
	 * (filter only when published), allocates the filter scratch chunk lazily,
	 * and JITs each independently. JIT compile is opportunistic and silently
	 * falls back to native interpreter on failure. The filter deformer uses the
	 * same factory/dispatch path as projection; only the target list differs.
	 */
	if (!local.deform_programs_built)
	{
		const bool has_filter_tape = (n_filter_inputs_ > 0 && n_filter_exprs_ > 0 && n_filter_steps_ > 0);
		if (out_schema->n_columns > 0 && BuildProjDeformProgramFromSchema(out_schema, local.proj_deform_program))
		{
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

		/* Filter side: only built if a real predicate exists. Empty filter tapes
		 * skip this entire block; the inner loop calls projection directly.
		 * Both filter and projection JITs are deferred until the 512-row
		 * adaptive decision so single-pass queries don't compile throwaway
		 * LLVM functions and ultra-selective projections skip JIT. */
		if (has_filter_tape)
		{
			if (!BuildFilterDeformProgram(filter_inputs,
					n_filter_inputs_,
					local.scan_tupdesc,
					local.filter_deform_program))
				ereport(ERROR,
				        (errmsg("pg_yaap: failed to build SeqScan filter deformer")));
			local.filter_chunk = std::unique_ptr<DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>>(
				new DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>());
			local.filter_deformer = std::make_unique<DataChunkDeformer>(local.scan_tupdesc,
								    &local.filter_deform_program);
		}
		local.deform_programs_built = true;
	}

	/* Pre-build filter bindings once per GetData call (heads point at row 0 of
	 * the persistent filter_chunk; the deformer always writes there). */
	DeformBindings filter_bindings;
	const bool has_filter = (n_filter_inputs_ > 0 && n_filter_exprs_ > 0 &&
				      n_filter_steps_ > 0 && local.filter_deformer != nullptr &&
				      local.filter_chunk != nullptr);
	if (has_filter)
		BuildFilterDeformBindings(filter_inputs, n_filter_inputs_, *local.filter_chunk, filter_bindings);
	DeformBindings proj_bindings;
	BuildDeformBindings(out_schema, out, proj_bindings);

	uint32_t tuple_checks = 0;
	const bool zero_col_output = (out_schema->n_columns == 0 || local.proj_deformer == nullptr);
	if (zero_col_output && !has_filter && local.n_active_runtime_filters == 0)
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
			while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
			{
				if (PipelineCancelRequestedEvery(ctx, tuple_checks++, 15u))
				{
					ReleaseSeqScanPage(local);
					break;
				}
				if (!EnsureSeqScanPageLoaded(local, ctx))
				{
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
					batch_hdrs[batch_n] = hdr;
					batch_offs[batch_n] = offnum;
					++batch_n;
				}
				if (batch_n > 0 && local.n_active_runtime_filters > 0 && !local.all_runtime_filters_disabled)
					batch_n = FilterPageHeadersByRuntimeFilters(
						batch_hdrs, batch_n, page, batch_offs, blkno, table_oid, local);
				if (batch_n > 0)
				{
					const uint16_t base_row = out.count;
					local.single_pass_deformer->deform_tuple_headers_batch(
						batch_hdrs, batch_n, base_row, single_pass_bindings);
					out.count = static_cast<uint16_t>(base_row + batch_n);
				}
			}

			if (out.count == 0)
				break;

			uint16_t surviving_ids[PIPELINE_DEFAULT_CHUNK_SIZE];
			const uint16_t surviving_n = EvalFilterProgramVectorized(
				local.single_pass_filter_inputs,
				n_filter_inputs_,
				FilterInputSlotMode::SCRATCH_INPUT_INDEX,
				filter_exprs,
				n_filter_exprs_,
				filter_steps,
				n_filter_steps_,
				filter_string_consts,
				out,
				local.filter_eval_ws,
				surviving_ids);
			if (surviving_n == 0)
			{
				out.reset_lightweight();
				if (local.exhausted)
					break;
				continue;
			}
			if (surviving_n < out.count)
			{
				out.has_selection = true;
				out.sel.count = surviving_n;
				std::memcpy(out.sel.row_ids, surviving_ids, surviving_n * sizeof(uint16_t));
			}
			break;
		}
	}
	else
	{
		while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
		{
			if (PipelineCancelRequestedEvery(ctx, tuple_checks++, 15u))
			{
				ReleaseSeqScanPage(local);
				break;
			}
			if (!EnsureSeqScanPageLoaded(local, ctx))
			{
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
					batch_hdrs[batch_n] = hdr;
					batch_offs[batch_n] = offnum;
					++batch_n;
				}
				if (batch_n > 0 && local.n_active_runtime_filters > 0 && !local.all_runtime_filters_disabled)
					batch_n = FilterPageHeadersByRuntimeFilters(
						batch_hdrs, batch_n, page, batch_offs, blkno, table_oid, local);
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
					cand_hdrs[cand_n] = hdr;
					cand_offs[cand_n] = offnum;
					++cand_n;
				}
				if (cand_n > 0 && local.n_active_runtime_filters > 0 && !local.all_runtime_filters_disabled)
					cand_n = FilterPageHeadersByRuntimeFilters(
						cand_hdrs, cand_n, page, cand_offs, blkno, table_oid, local);
				if (cand_n == 0)
					continue;

				/* Vectorized page-batch filter evaluation:
				 * 1) Deform filter attributes for all page candidates in one tight pass
				 * 2) Evaluate conjunctive predicates in column-major SIMD/bitmask passes
				 * 3) Deform projected columns strictly for surviving tuples */
				local.filter_chunk->reset_lightweight();
				local.filter_deformer->deform_tuple_headers_batch(
					cand_hdrs, cand_n, 0, filter_bindings);
				local.filter_chunk->count = cand_n;

				uint16_t surviving_ids[PIPELINE_DEFAULT_CHUNK_SIZE];
				const uint16_t surviving_n = EvalFilterProgramVectorized(
					filter_inputs,
					n_filter_inputs_,
					FilterInputSlotMode::SCRATCH_INPUT_INDEX,
					filter_exprs,
					n_filter_exprs_,
					filter_steps,
					n_filter_steps_,
					filter_string_consts,
					*local.filter_chunk,
					local.filter_eval_ws,
					surviving_ids);

				local.adaptive_eval_rows += cand_n;
				local.adaptive_pass_rows += surviving_n;
				if (!local.adaptive_decision_made && local.adaptive_eval_rows >= 512u)
				{
					local.adaptive_decision_made = true;
					if (!zero_col_output && local.proj_deformer != nullptr &&
					    static_cast<uint64_t>(local.adaptive_pass_rows) * 100ull >=
					    static_cast<uint64_t>(local.adaptive_eval_rows) * 60ull &&
					    BuildSinglePassDeformProgram(
					        out_schema, filter_inputs, n_filter_inputs_, local.scan_tupdesc, local))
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
						TryAttachSeqScanJitDeformer(ctx,
						                            global,
						                            local.scan_tupdesc,
						                            local.filter_deform_program,
						                            *local.filter_deformer,
						                            local.filter_jit_func,
						                            local.filter_jit_batch_func,
						                            local.filter_jit_context,
						                            "filter");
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
					out.count = static_cast<uint16_t>(base_row + surviving_n);
				}
			}
		}
	}

	if (out.count >= PIPELINE_DEFAULT_CHUNK_SIZE)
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

int
PhysicalSeqScan::MaxThreads(ExecCtx &ctx) const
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
