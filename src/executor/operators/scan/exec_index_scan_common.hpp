#pragma once

/*
 * operators/scan/exec_index_scan_common.hpp
 *
 * Shared execution-layer helpers for ExecBitmapHeapScan, ExecIndexScan, and
 * ExecIndexOnlyScan:
 *   - Materializing arena-packed IndexScanKeySpec + runtime $n parameters into
 *     PostgreSQL ScanKeyData[] (including SK_SEARCHARRAY via construct_md_array)
 *   - Building heap & index-only DeformPrograms and DeformBindings
 *   - Evaluating HashJoinRuntimeFilters on candidate heap tuple batches
 *   - Attaching LLVM JIT DataChunkDeformers
 */

extern "C" {
#include "postgres.h"
#include "access/htup_details.h"
#include "access/skey.h"
#include "access/tupdesc.h"
#include "fmgr.h"
#include "storage/bufpage.h"
#include "utils/array.h"
#include "utils/elog.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
#include "postgres/compat/pg_yaap_guc.h"
}

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "postgres/types/pg_edge_codec.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "vector/data_chunk_deform.hpp"
#include "vector/llvmjit_deform_datachunk.h"
#include "vector/pg_data_chunk.hpp"

namespace pg_yaap::pipeline::scan_detail {

inline bool
ScanTraceEnabled(const ExecCtx &ctx) noexcept
{
	return ctx.control != nullptr &&
		pg_atomic_read_u32(&ctx.control->trace_execution_path) != 0;
}

inline YaapJitMode
ResolveScanJitMode(const ExecCtx &ctx) noexcept
{
	const int raw = ctx.control != nullptr
		? static_cast<int>(ctx.control->jit_mode)
		: pg_yaap_jit_mode;
	if (raw == YAAP_JIT_REQUIRED)
		return YAAP_JIT_REQUIRED;
	if (raw == YAAP_JIT_OFF)
		return YAAP_JIT_OFF;
	return YAAP_JIT_AUTO;
}

inline void
TryAttachScanJitDeformer(const ExecCtx &ctx,
                         uint32_t estimated_pages,
                         TupleDesc tupdesc,
                         const DeformProgram &program,
                         DataChunkDeformer &deformer,
                         JitDeformFunc &out_fn,
                         JitDeformBatchFunc &out_batch_fn,
                         void *&out_ctx,
                         const char *op_label)
{
	static constexpr uint32_t kMinPagesForIndexBitmapJit = 8192;
	const YaapJitMode mode = ResolveScanJitMode(ctx);
	const bool should_compile =
		(mode == YAAP_JIT_REQUIRED) ||
		(mode == YAAP_JIT_AUTO && estimated_pages >= kMinPagesForIndexBitmapJit);

	bool compiled = false;
	bool cache_hit = false;
	uint64_t compile_ns = 0;
	const char *reason = nullptr;

	if (should_compile)
	{
		JitDeformFunc fn = nullptr;
		JitDeformBatchFunc batch_fn = nullptr;
		void *jc = nullptr;
		const char *err = nullptr;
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
				? err
				: "compile returned false without failure reason";
		}
	}

	if (!compiled)
	{
		if (ctx.control != nullptr)
			pg_atomic_fetch_add_u32(&ctx.control->generic_deform_count, 1);
		if (mode == YAAP_JIT_REQUIRED)
		{
			const char *detail = (reason != nullptr && reason[0] != '\0')
				? reason
				: "unknown reason";
			ereport(ERROR,
			        (errmsg("pg_yaap: pg_yaap.jit = 'required' failed for %s deformer (worker=%d): %s",
			                op_label,
			                ctx.worker_index,
			                detail)));
		}
	}
}

inline int16_t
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

inline uint16_t
ResolveIndexOnlyAttno(int16_t parent_attno,
                      const IndexOnlyColMapSpec *col_map,
                      uint32_t n_col_map) noexcept
{
	if (parent_attno <= 0 || col_map == nullptr)
		return 0;
	const uint16_t want = static_cast<uint16_t>(parent_attno);
	for (uint32_t i = 0; i < n_col_map; ++i)
	{
		if (col_map[i].parent_attno == want)
			return col_map[i].index_attno;
	}
	return 0;
}

inline bool
MapColumnToDeformKind(const ColumnSchema &col,
                      yaap::postgres::PgDeformKind &out_kind,
                      uint16_t &out_fixed_len) noexcept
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

inline bool
MapFilterInputToDeformKind(const FilterInputDesc &input,
                           int16_t target_attno,
                           TupleDesc tupdesc,
                           yaap::postgres::PgDeformKind &out_kind,
                           uint16_t &out_fixed_len) noexcept
{
	out_fixed_len = 0;
	if (target_attno <= 0)
		return false;

	Form_pg_attribute attr = (tupdesc != nullptr && target_attno <= tupdesc->natts)
		? TupleDescAttr(tupdesc, target_attno - 1)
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

inline void *
ResolveChunkSlotDataHead(PipelineChunk &chunk,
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
			elog(ERROR, "pg_yaap: unsupported storage_phys=%u in scan deform binding",
			     static_cast<unsigned>(phys));
	}
	return nullptr;
}

inline int32_t
ScanFilterInputNumericTypmodOverride(const FilterInputDesc &fi) noexcept
{
	if (!fi.source_is_decimal())
		return -1;
	const int prec = (fi.source_phys == yaap::core::PhysicalType::INT128) ? 38 : 18;
	return yaap::postgres::PgMakeNumericTypmod(prec, static_cast<int>(fi.numeric_scale));
}

inline bool
BuildHeapProjDeformProgram(const SchemaDescriptor *out_schema,
                           const int16_t *attno_map,
                           uint16_t attno_map_len,
                           DeformProgram &program)
{
	program.reset();
	if (out_schema == nullptr || out_schema->n_columns > kDataChunkMaxSlots)
		return false;
	const uint16_t n = out_schema->n_columns;
	program.reserve(n);
	for (uint16_t s = 0; s < n; ++s)
	{
		const ColumnSchema &col = out_schema->columns[s];
		yaap::postgres::PgDeformKind kind{};
		uint16_t fixed_len = 0;
		const int16_t leaf_attno = ResolveLeafAttno(col.src_attno, attno_map, attno_map_len);
		if (leaf_attno <= 0 || !MapColumnToDeformKind(col, kind, fixed_len))
			return false;
		program.add_target(static_cast<int>(leaf_attno) - 1,
		                   static_cast<int>(s),
		                   kind,
		                   fixed_len,
		                   col.chunk_slot,
		                   col.typmod);
	}
	program.finalize();
	return true;
}

inline bool
BuildIndexOnlyProjDeformProgram(const SchemaDescriptor *out_schema,
                                const IndexOnlyColMapSpec *col_map,
                                uint32_t n_col_map,
                                DeformProgram &program)
{
	program.reset();
	if (out_schema == nullptr || out_schema->n_columns > kDataChunkMaxSlots)
		return false;
	const uint16_t n = out_schema->n_columns;
	program.reserve(n);
	for (uint16_t s = 0; s < n; ++s)
	{
		const ColumnSchema &col = out_schema->columns[s];
		yaap::postgres::PgDeformKind kind{};
		uint16_t fixed_len = 0;
		const uint16_t idx_attno = ResolveIndexOnlyAttno(col.src_attno, col_map, n_col_map);
		if (idx_attno == 0 || !MapColumnToDeformKind(col, kind, fixed_len))
			return false;
		program.add_target(static_cast<int>(idx_attno) - 1,
		                   static_cast<int>(s),
		                   kind,
		                   fixed_len,
		                   col.chunk_slot,
		                   col.typmod);
	}
	program.finalize();
	return true;
}

inline bool
BuildHeapFilterDeformProgram(const FilterInputDesc *inputs,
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
		const int16_t leaf_attno = ResolveLeafAttno(
			static_cast<int16_t>(input.attno), attno_map, attno_map_len);
		yaap::postgres::PgDeformKind kind{};
		uint16_t fixed_len = 0;
		if (leaf_attno <= 0 ||
		    !MapFilterInputToDeformKind(input, leaf_attno, tupdesc, kind, fixed_len))
			return false;
		program.add_target(static_cast<int>(leaf_attno) - 1,
		                   static_cast<int>(input.dst_col),
		                   kind,
		                   fixed_len,
		                   input.dst_col,
		                   ScanFilterInputNumericTypmodOverride(input));
	}
	program.finalize();
	return true;
}

inline bool
BuildIndexOnlyFilterDeformProgram(const FilterInputDesc *inputs,
                                  uint16_t n_inputs,
                                  TupleDesc heap_tupdesc,
                                  const int16_t *attno_map,
                                  uint16_t attno_map_len,
                                  const IndexOnlyColMapSpec *col_map,
                                  uint32_t n_col_map,
                                  DeformProgram &program)
{
	program.reset();
	if (inputs == nullptr || n_inputs == 0 || n_inputs > kDataChunkMaxSlots)
		return false;
	program.reserve(n_inputs);
	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		const FilterInputDesc &input = inputs[i];
		const uint16_t idx_attno = ResolveIndexOnlyAttno(
			static_cast<int16_t>(input.attno), col_map, n_col_map);
		const int16_t leaf_attno = ResolveLeafAttno(
			static_cast<int16_t>(input.attno), attno_map, attno_map_len);
		yaap::postgres::PgDeformKind kind{};
		uint16_t fixed_len = 0;
		/* Use heap_tupdesc so btree name_ops (stored as cstring in index tuple)
		 * still maps to PgDeformKind::kName rather than rejecting attlen == -2. */
		if (idx_attno == 0 || leaf_attno <= 0 ||
		    !MapFilterInputToDeformKind(input, leaf_attno, heap_tupdesc, kind, fixed_len))
			return false;
		program.add_target(static_cast<int>(idx_attno) - 1,
		                   static_cast<int>(input.dst_col),
		                   kind,
		                   fixed_len,
		                   input.dst_col,
		                   ScanFilterInputNumericTypmodOverride(input));
	}
	program.finalize();
	return true;
}

inline void
BindProjDeformChunk(const SchemaDescriptor *out_schema,
                    std::vector<void *> &cols_data,
                    std::vector<ValidityMask<DEFAULT_CHUNK_SIZE> *> &cols_validity,
                    PipelineChunk &out,
                    DeformBindings &bindings)
{
	const uint16_t n = out_schema->n_columns;
	if (cols_data.size() < n)
	{
		cols_data.resize(n, nullptr);
		cols_validity.resize(n, nullptr);
	}
	bindings.columns_data = n > 0 ? cols_data.data() : nullptr;
	bindings.columns_validity = n > 0 ? cols_validity.data() : nullptr;
	bindings.ncolumns = n;
	bindings.owner_chunk = &out;
	for (uint16_t s = 0; s < n; ++s)
	{
		const ColumnSchema &col = out_schema->columns[s];
		bindings.columns_data[s] = ResolveChunkSlotDataHead(out, col.chunk_slot, col.storage_phys);
		bindings.columns_validity[s] = &out.validity(col.chunk_slot);
	}
}

inline void
BindFilterDeformChunk(const FilterInputDesc *inputs,
                      uint16_t n_inputs,
                      std::vector<void *> &cols_data,
                      std::vector<ValidityMask<DEFAULT_CHUNK_SIZE> *> &cols_validity,
                      DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE> &fchunk,
                      DeformBindings &bindings)
{
	size_t needed = n_inputs;
	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		if (static_cast<size_t>(inputs[i].dst_col) + 1u > needed)
			needed = static_cast<size_t>(inputs[i].dst_col) + 1u;
	}
	if (cols_data.size() < needed)
	{
		cols_data.resize(needed, nullptr);
		cols_validity.resize(needed, nullptr);
	}
	bindings.columns_data = needed > 0 ? cols_data.data() : nullptr;
	bindings.columns_validity = needed > 0 ? cols_validity.data() : nullptr;
	bindings.ncolumns = static_cast<int>(needed);
	bindings.owner_chunk = &fchunk;
	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		const uint16_t dst = inputs[i].dst_col;
		bindings.columns_data[dst] = ResolveChunkSlotDataHead(fchunk, dst, inputs[i].source_phys);
		bindings.columns_validity[dst] = &fchunk.validity(dst);
	}
}

inline void
ResolveIndexKeyArgDatum(const IndexKeyArgSpec &as,
                        const void *plan_image_base,
                        uint32_t plan_image_bytes,
                        const ExecCtx &ctx,
                        Datum &out_datum,
                        bool &out_isnull)
{
	if (as.param_slot == UINT16_MAX)
	{
		if (as.is_const_null != 0)
		{
			out_isnull = true;
			out_datum = static_cast<Datum>(0);
			return;
		}
		out_isnull = false;
		if (as.is_byval != 0)
		{
			out_datum = static_cast<Datum>(as.inline_datum);
			return;
		}
		if (plan_image_base == nullptr || as.datum_bytes.empty() ||
		    static_cast<uint64_t>(as.datum_bytes.byte_offset) + as.datum_len > plan_image_bytes)
			elog(ERROR, "pg_yaap: out-of-bounds constant datum in IndexKeyArgSpec");
		const void *ptr = static_cast<const uint8_t *>(plan_image_base) + as.datum_bytes.byte_offset;
		out_datum = PointerGetDatum(ptr);
		return;
	}

	if (as.param_slot >= ctx.runtime_params.count || ctx.runtime_params.entries == nullptr)
		elog(ERROR, "pg_yaap: index scan runtime parameter slot %u out of range (%u)",
		     static_cast<unsigned>(as.param_slot),
		     static_cast<unsigned>(ctx.runtime_params.count));

	const yaap::core::RuntimeParamEntry &ent = ctx.runtime_params.entries[as.param_slot];
	if (ent.is_null != 0)
	{
		out_isnull = true;
		out_datum = static_cast<Datum>(0);
		return;
	}

	out_isnull = false;
	using yaap::core::PhysicalType;
	using yaap::postgres::PgEdgeCodec;

	if (as.is_decimal != 0)
	{
		if (ent.bank_type == PhysicalType::INT64)
		{
			out_datum = PgEdgeCodec::EncodeScaledInt64SlotDatum(
				as.codec, ent.val.i64, as.decimal_scale);
			return;
		}
		if (ent.bank_type == PhysicalType::INT128)
		{
			out_datum = PgEdgeCodec::EncodeWide128SlotDatum(
				as.codec, ent.val.i128, as.decimal_scale);
			return;
		}
		elog(ERROR, "pg_yaap: unexpected decimal runtime param bank %u",
		     static_cast<unsigned>(ent.bank_type));
	}

	switch (ent.bank_type)
	{
		case PhysicalType::INT8:
			out_datum = PgEdgeCodec::EncodeUInt8SlotDatum(as.codec, ent.val.u8);
			return;
		case PhysicalType::INT16:
			out_datum = PgEdgeCodec::EncodeInt16SlotDatum(as.codec, ent.val.i16);
			return;
		case PhysicalType::INT32:
			out_datum = PgEdgeCodec::EncodeInt32SlotDatum(as.codec, ent.val.i32);
			return;
		case PhysicalType::UINT32:
			out_datum = PgEdgeCodec::EncodeUInt32SlotDatum(as.codec, ent.val.u32);
			return;
		case PhysicalType::INT64:
			out_datum = PgEdgeCodec::EncodeInt64SlotDatum(as.codec, ent.val.i64);
			return;
		case PhysicalType::INT128:
			out_datum = PgEdgeCodec::EncodeWide128SlotDatum(as.codec, ent.val.i128, 0);
			return;
		case PhysicalType::FLOAT32:
			out_datum = PgEdgeCodec::EncodeFloat32SlotDatum(as.codec, ent.val.f32);
			return;
		case PhysicalType::FLOAT64:
			out_datum = PgEdgeCodec::EncodeDoubleSlotDatum(as.codec, ent.val.f64);
			return;
		case PhysicalType::STRING:
		{
			if (ent.str_len > 0 &&
			    (ctx.runtime_params.str_blob == nullptr ||
			     static_cast<uint64_t>(ent.str_offset) + ent.str_len > ctx.runtime_params.str_blob_len))
				elog(ERROR, "pg_yaap: runtime string parameter offset out of bounds");
			const char *sptr = (ent.str_len > 0)
				? (ctx.runtime_params.str_blob + ent.str_offset)
				: "";
			out_datum = PgEdgeCodec::EncodeStringSlotDatum(as.codec, sptr, ent.str_len);
			return;
		}
		default:
			elog(ERROR, "pg_yaap: unsupported runtime parameter bank %u for index scan key",
			     static_cast<unsigned>(ent.bank_type));
	}
}

/* Materializes ScanKeyData[] in `alloc_mcxt` so any FmgrInfo fn_extra, varlena
 * Datums, or SK_SEARCHARRAY ArrayType allocations live for the scan's lifetime
 * and are reclaimed automatically when `alloc_mcxt` is reset/deleted. */
inline void
MaterializeIndexScanKeys(const void *plan_image_base,
                         uint32_t plan_image_bytes,
                         const IndexScanKeySpec *specs,
                         uint32_t n_keys,
                         const ExecCtx &ctx,
                         MemoryContext alloc_mcxt,
                         std::vector<ScanKeyData> &out_keys)
{
	out_keys.clear();
	if (n_keys == 0 || specs == nullptr)
		return;

	MemoryContext target_mcxt = alloc_mcxt != nullptr ? alloc_mcxt : CurrentMemoryContext;
	MemoryContext old_mcxt = MemoryContextSwitchTo(target_mcxt);
	struct RestoreMcxtGuard {
		MemoryContext prev;
		~RestoreMcxtGuard() noexcept { MemoryContextSwitchTo(prev); }
	} guard{old_mcxt};

	out_keys.resize(n_keys);
	for (uint32_t i = 0; i < n_keys; ++i)
	{
		const IndexScanKeySpec &ks = specs[i];
		ScanKeyData &sk = out_keys[i];
		std::memset(&sk, 0, sizeof(ScanKeyData));

		switch (ks.kind)
		{
			case IndexKeyBoundKindDesc::IS_NULL:
				ScanKeyEntryInitialize(&sk,
				                       SK_ISNULL | SK_SEARCHNULL,
				                       static_cast<AttrNumber>(ks.index_attno),
				                       InvalidStrategy,
				                       InvalidOid,
				                       InvalidOid,
				                       InvalidOid,
				                       static_cast<Datum>(0));
				break;

			case IndexKeyBoundKindDesc::IS_NOT_NULL:
				ScanKeyEntryInitialize(&sk,
				                       SK_ISNULL | SK_SEARCHNOTNULL,
				                       static_cast<AttrNumber>(ks.index_attno),
				                       InvalidStrategy,
				                       InvalidOid,
				                       InvalidOid,
				                       InvalidOid,
				                       static_cast<Datum>(0));
				break;

			case IndexKeyBoundKindDesc::SCALAR_CMP:
			{
				const IndexKeyArgSpec *args = ks.args.Resolve(plan_image_base, plan_image_bytes);
				if (args == nullptr || ks.args.count != 1)
					elog(ERROR, "pg_yaap: invalid SCALAR_CMP arg slice in IndexScanKeySpec");
				Datum d = static_cast<Datum>(0);
				bool isnull = false;
				ResolveIndexKeyArgDatum(args[0], plan_image_base, plan_image_bytes, ctx, d, isnull);

				FmgrInfo finfo;
				fmgr_info_cxt(ks.op_func_oid, &finfo, target_mcxt);
				ScanKeyEntryInitializeWithInfo(&sk,
				                               isnull ? SK_ISNULL : 0,
				                               static_cast<AttrNumber>(ks.index_attno),
				                               static_cast<StrategyNumber>(ks.strategy_num),
				                               ks.subtype_oid,
				                               ks.collation_oid,
				                               &finfo,
				                               isnull ? static_cast<Datum>(0) : d);
				break;
			}

			case IndexKeyBoundKindDesc::IN_LIST:
			{
				const IndexKeyArgSpec *args = ks.args.Resolve(plan_image_base, plan_image_bytes);
				const uint32_t m = ks.args.count;
				if (args == nullptr || m == 0)
					elog(ERROR, "pg_yaap: invalid IN_LIST arg slice in IndexScanKeySpec");

				Datum *elems = static_cast<Datum *>(palloc(sizeof(Datum) * m));
				bool *nulls = static_cast<bool *>(palloc(sizeof(bool) * m));
				for (uint32_t k = 0; k < m; ++k)
				{
					ResolveIndexKeyArgDatum(
						args[k], plan_image_base, plan_image_bytes, ctx, elems[k], nulls[k]);
				}

				int16 elmlen = 0;
				bool elmbyval = false;
				char elmalign = 'i';
				get_typlenbyvalalign(ks.rhs_type_oid, &elmlen, &elmbyval, &elmalign);

				int dims[1] = {static_cast<int>(m)};
				int lbs[1] = {1};
				ArrayType *arr = construct_md_array(
					elems, nulls, 1, dims, lbs, ks.rhs_type_oid, elmlen, elmbyval, elmalign);
				pfree(elems);
				pfree(nulls);

				FmgrInfo finfo;
				fmgr_info_cxt(ks.op_func_oid, &finfo, target_mcxt);
				ScanKeyEntryInitializeWithInfo(&sk,
				                               SK_SEARCHARRAY,
				                               static_cast<AttrNumber>(ks.index_attno),
				                               static_cast<StrategyNumber>(ks.strategy_num),
				                               ks.subtype_oid,
				                               ks.collation_oid,
				                               &finfo,
				                               PointerGetDatum(arr));
				break;
			}
		}
	}
}

/* ActiveScanRuntimeFilter struct is declared in exec_bitmap_heap_scan.hpp if already included;
 * guard its definition so exec_index_scan.cpp can also include this header standalone. */
#ifndef PG_YAAP_ACTIVE_SCAN_RUNTIME_FILTER_DEFINED
#define PG_YAAP_ACTIVE_SCAN_RUNTIME_FILTER_DEFINED
struct ActiveScanRuntimeFilter {
	const pg_atomic_uint64  *words = nullptr;
	uint32_t                 word_mask = 0;
	int64_t                  min_val = 0;
	int64_t                  max_val = 0;
	uint16_t                 attno = 0;
	int32_t                  attcacheoff = -1;
	yaap::core::PhysicalType storage_phys = yaap::core::PhysicalType::INT32;
	bool                     bloom_usable = false;
	bool                     has_minmax = false;
};
#endif

inline bool
ExtractHeapRuntimeFilterKey(HeapTupleHeader hdr,
                            OffsetNumber offnum,
                            Page page,
                            BlockNumber blkno,
                            Oid table_oid,
                            TupleDesc scan_tupdesc,
                            const ActiveScanRuntimeFilter &af,
                            int64_t &out_val)
{
	using yaap::core::PhysicalType;
	const bool has_nulls = (hdr->t_infomask & HEAP_HASNULL) != 0;
	const uint32_t tup_natts = HeapTupleHeaderGetNatts(hdr);
	if (likely(!has_nulls && af.attcacheoff >= 0 && af.attno <= tup_natts))
	{
		const char *base = reinterpret_cast<const char *>(hdr) + hdr->t_hoff + af.attcacheoff;
		switch (af.storage_phys)
		{
			case PhysicalType::INT64:  { int64_t  v; std::memcpy(&v, base, 8); out_val = v; return true; }
			case PhysicalType::INT32:  { int32_t  v; std::memcpy(&v, base, 4); out_val = v; return true; }
			case PhysicalType::UINT32: { uint32_t v; std::memcpy(&v, base, 4); out_val = v; return true; }
			case PhysicalType::INT16:  { int16_t  v; std::memcpy(&v, base, 2); out_val = v; return true; }
			case PhysicalType::INT8:   { uint8_t  v; std::memcpy(&v, base, 1); out_val = v; return true; }
			default: return false;
		}
	}

	ItemId lpp = PageGetItemId(page, offnum);
	HeapTupleData tuple;
	tuple.t_data = hdr;
	tuple.t_len = ItemIdGetLength(lpp);
	tuple.t_tableOid = table_oid;
	ItemPointerSet(&(tuple.t_self), blkno, offnum);
	bool isnull = false;
	Datum d = heap_getattr(&tuple, af.attno, scan_tupdesc, &isnull);
	if (isnull)
		return false;
	switch (af.storage_phys)
	{
		case PhysicalType::INT64:  out_val = DatumGetInt64(d); return true;
		case PhysicalType::INT32:  out_val = static_cast<int64_t>(DatumGetInt32(d)); return true;
		case PhysicalType::UINT32: out_val = static_cast<int64_t>(static_cast<uint32_t>(DatumGetObjectId(d))); return true;
		case PhysicalType::INT16:  out_val = static_cast<int64_t>(DatumGetInt16(d)); return true;
		case PhysicalType::INT8:   out_val = static_cast<int64_t>(DatumGetUInt8(d)); return true;
		default: return false;
	}
}

inline bool
BindActiveRuntimeFilters(dsa_area *dsa,
                         const SeqScanRuntimeFilterDesc *descs,
                         uint8_t n_descs,
                         TupleDesc scan_tupdesc,
                         const int16_t *attno_map,
                         uint16_t attno_map_len,
                         ActiveScanRuntimeFilter *out_active,
                         uint8_t &out_n_active,
                         bool &out_empty_shortcircuit)
{
	out_n_active = 0;
	out_empty_shortcircuit = false;
	if (dsa == nullptr || descs == nullptr || scan_tupdesc == nullptr)
		return true;

	for (uint8_t rfi = 0; rfi < n_descs && rfi < MAX_SEQ_SCAN_RUNTIME_FILTERS; ++rfi)
	{
		const auto &rf_desc = descs[rfi];
		if (!DsaPointerIsValid(rf_desc.filter_dp))
			continue;
		const auto *rf = static_cast<const HashJoinRuntimeFilter *>(
			dsa_get_address(dsa, rf_desc.filter_dp));
		if (rf == nullptr || pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&rf->ready)) == 0)
			continue;
		pg_read_barrier();
		if (rf->empty_build != 0)
		{
			out_empty_shortcircuit = true;
			return true;
		}
		if (rf->bloom_usable == 0 && rf->has_minmax == 0)
			continue;
		const int16_t leaf_attno = ResolveLeafAttno(
			static_cast<int16_t>(rf_desc.attno), attno_map, attno_map_len);
		if (leaf_attno < 1 || leaf_attno > scan_tupdesc->natts)
			continue;
		Form_pg_attribute attr = TupleDescAttr(scan_tupdesc, leaf_attno - 1);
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
		CompactAttribute *cattr = TupleDescCompactAttr(scan_tupdesc, leaf_attno - 1);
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
					CompactAttribute *prev = TupleDescCompactAttr(scan_tupdesc, a);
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

		auto &af = out_active[out_n_active++];
		af = ActiveScanRuntimeFilter{};
		af.attno = static_cast<uint16_t>(leaf_attno);
		af.attcacheoff = computed_off;
		af.storage_phys = rf_bank;
		af.min_val = rf->min_val;
		af.max_val = rf->max_val;
		af.has_minmax = (rf->has_minmax != 0);
		af.bloom_usable = (rf->bloom_usable != 0 && DsaPointerIsValid(rf->words_dp));
		af.words = af.bloom_usable
			? static_cast<const pg_atomic_uint64 *>(dsa_get_address(dsa, rf->words_dp))
			: nullptr;
		af.word_mask = rf->word_mask;
	}
	return true;
}

inline uint16_t
FilterHeapCandidatesByRuntimeFilters(HeapTupleHeader *hdrs,
                                     OffsetNumber *offnums,
                                     uint16_t n,
                                     Page page,
                                     BlockNumber blkno,
                                     Oid table_oid,
                                     TupleDesc scan_tupdesc,
                                     const ActiveScanRuntimeFilter *filters,
                                     uint8_t n_filters)
{
	if (n == 0 || n_filters == 0 || filters == nullptr)
		return n;

	for (uint8_t rfi = 0; rfi < n_filters && n > 0; ++rfi)
	{
		const auto &af = filters[rfi];
		uint16_t out = 0;
		for (uint16_t i = 0; i < n; ++i)
		{
			int64_t key_val = 0;
			if (!ExtractHeapRuntimeFilterKey(
					hdrs[i], offnums[i], page, blkno, table_oid, scan_tupdesc, af, key_val))
				continue;
			if (af.has_minmax && (key_val < af.min_val || key_val > af.max_val))
				continue;
			if (af.bloom_usable && af.words != nullptr)
			{
				const uint64_t h = RuntimeFilterHashKey(key_val);
				const uint32_t idx = static_cast<uint32_t>(h >> 32) & af.word_mask;
				const uint64_t mask = RuntimeFilterWordMask(h);
				const uint64_t word = *reinterpret_cast<const uint64_t *>(&af.words[idx]);
				if ((word & mask) != mask)
					continue;
			}
			hdrs[out] = hdrs[i];
			offnums[out] = offnums[i];
			++out;
		}
		n = out;
	}
	return n;
}

}  // namespace pg_yaap::pipeline::scan_detail
