#pragma once

/*
 * operators/aggregate/fused_preagg_jit.hpp
 *
 * Step 2 Cross-Operator Micro-Fusion Host Helper:
 *   Fuses trailing [Filter?] -> [Projection?] pipeline stages directly into
 *   Aggregate Sinks (Single-State Register-Resident Aggregate, Direct-Indexed
 *   Perfect-Hash Aggregate, and Worker-Local L1 Hash Pre-Aggregation Cache),
 *   eliminating intermediate DataChunk column writes and SelectionVector copies.
 */

#include "jit/expr_jit_lowering.hpp"
#include "jit/yaap_jit_abi.h"
#include "jit/yaap_jit_abi_bridge.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/pipeline_expr_eval.hpp"
#include "vector/yaap_jit_kernel_host.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include <algorithm>
#include <cstdint>
#include <vector>

namespace pg_yaap {
namespace pipeline {

struct FusedPreAggPlanCache {
	uint64_t                                epoch = 0;
	const yaap::core::ExprProgram          *filter_prog_id = nullptr;
	const yaap::core::ExprProgram          *proj_prog_id = nullptr;
	bool                                    analyzed = false;
	bool                                    eligible = false;
	bool                                    compile_failed = false;
	bool                                    uses_decimal = false;
	bool                                    may_produce_null = false;
	uint8_t                                 mode = 0;
	uint8_t                                 row_has_validity = 0;
	uint8_t                                 check_perfect_key_nulls = 0;
	uint32_t                                row_width = 0;
	uint32_t                                row_validity_offset = 0;
	uint32_t                                observed_chunks = 0;
	yaap::core::jit::LoweredExprJitPlan     prefix_plan;
	std::vector<YaapFusedGroupKeyABI>       group_keys;
	std::vector<YaapFusedAggSlotABI>        aggs;
	YaapCompiledFusedPreAggFn               dense_fn = nullptr;
	YaapCompiledFusedPreAggFn               general_fn = nullptr;

	void Reset() noexcept
	{
		*this = FusedPreAggPlanCache{};
	}
};

namespace fused_preagg_detail {

inline bool
MapAggPhysToJit(yaap::core::PhysicalType phys, uint8_t &out_phys) noexcept
{
	switch (yaap::core::CanonicalBankType(phys))
	{
		case yaap::core::PhysicalType::INT8:   out_phys = YAAP_AGG_IN_UINT8;  return true;
		case yaap::core::PhysicalType::INT16:  out_phys = YAAP_AGG_IN_INT16;  return true;
		case yaap::core::PhysicalType::INT32:  out_phys = YAAP_AGG_IN_INT32;  return true;
		case yaap::core::PhysicalType::UINT32: out_phys = YAAP_AGG_IN_UINT32; return true;
		case yaap::core::PhysicalType::INT64:  out_phys = YAAP_AGG_IN_INT64;  return true;
		default: return false;
	}
}

inline bool
MapTdcKeyToPreAggKind(const TdcColumnDesc &col, uint8_t &out_kind) noexcept
{
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:   out_kind = YAAP_PREAGG_KEY_UINT8;   return true;
		case TdcColumnKind::INT16:   out_kind = YAAP_PREAGG_KEY_INT16;   return true;
		case TdcColumnKind::INT32:   out_kind = YAAP_PREAGG_KEY_INT32;   return true;
		case TdcColumnKind::UINT32:  out_kind = YAAP_PREAGG_KEY_UINT32;  return true;
		case TdcColumnKind::INT64:   out_kind = YAAP_PREAGG_KEY_INT64;   return true;
		case TdcColumnKind::FLOAT64: out_kind = YAAP_PREAGG_KEY_FLOAT64; return true;
		case TdcColumnKind::STRING_REF:
			if ((col.flags & (kTdcColFlagIsInterval | kTdcColFlagIsTimetz)) != 0)
				return false;
			out_kind = YAAP_PREAGG_KEY_STRING_INLINE12;
			return true;
		default:
			return false;
	}
}

inline bool
BuildFusedPreAggPlan(const TupleDataLayout *layout,
					 YaapFusedPreAggMode mode,
					 uint32_t perfect_capacity,
					 const yaap::core::ExprProgram *flt_prog,
					 const yaap::core::ExprProgram *prj_prog,
					 FusedPreAggPlanCache &st)
{
	if (layout == nullptr || layout->aggregate_count == 0 || layout->aggregate_count > 32)
		return false;

	const bool check_nulls = (layout->validity_width > 0);
	if (mode == YAAP_PREAGG_SINGLE_STATE)
	{
		if (layout->column_count != 0)
			return false;
	}
	else if (mode == YAAP_PREAGG_PERFECT_HASH)
	{
		if (layout->column_count == 0 || layout->column_count > 2)
			return false;
		for (uint16_t k = 0; k < layout->column_count; ++k)
		{
			if (layout->columns[k].kind != TdcColumnKind::UINT8)
				return false;
		}
		const uint32_t max_code = check_nulls ? 256u : 255u;
		const uint32_t min_cap = (layout->column_count == 1)
			? (max_code + 1u)
			: (max_code * 257u + max_code + 1u);
		if (perfect_capacity < min_cap)
			return false;
	}
	else if (mode == YAAP_PREAGG_L1_HASH_TABLE)
	{
		if (layout->column_count == 0 || layout->column_count > 8)
			return false;
	}
	else
	{
		return false;
	}

	/* First probe lowering with emit_proj_col_stores = (mode == L1_HASH_TABLE);
	 * for PERFECT_HASH, only emit stores if a group key itself is projected. */
	bool emit_stores = (mode == YAAP_PREAGG_L1_HASH_TABLE);
	yaap::core::jit::LoweredExprJitPlan plan =
		yaap::core::jit::LowerFusedPreAggPrefixForJit(flt_prog, prj_prog, emit_stores);
	if (!plan.eligible)
		return false;

	auto find_proj_out = [&](uint16_t chunk_slot) -> const yaap::core::jit::JitOutputSlotDesc * {
		for (const auto &od : plan.out_slots)
		{
			if (od.chunk_slot == chunk_slot)
				return &od;
		}
		return nullptr;
	};

	if (mode == YAAP_PREAGG_PERFECT_HASH && prj_prog != nullptr && !prj_prog->Empty())
	{
		bool any_gk_projected = false;
		for (uint16_t k = 0; k < layout->column_count; ++k)
		{
			if (find_proj_out(layout->columns[k].src_col_idx) != nullptr)
			{
				any_gk_projected = true;
				break;
			}
		}
		if (any_gk_projected)
		{
			emit_stores = true;
			plan = yaap::core::jit::LowerFusedPreAggPrefixForJit(flt_prog, prj_prog, /*emit_proj_col_stores=*/true);
			if (!plan.eligible)
				return false;
		}
	}

	auto ensure_in_col = [&](uint16_t chunk_slot) -> uint16_t {
		for (uint16_t i = 0; i < plan.in_chunk_slots.size(); ++i)
		{
			if (plan.in_chunk_slots[i] == chunk_slot)
				return i;
		}
		const uint16_t idx = static_cast<uint16_t>(plan.in_chunk_slots.size());
		plan.in_chunk_slots.push_back(chunk_slot);
		return idx;
	};

	/* Bind group keys */
	std::vector<YaapFusedGroupKeyABI> gkeys;
	gkeys.reserve(layout->column_count);
	for (uint16_t k = 0; k < layout->column_count; ++k)
	{
		const TdcColumnDesc &col = layout->columns[k];
		if (col.src_col_idx >= kDataChunkMaxSlots)
			return false;
		uint8_t kk = 0;
		if (!MapTdcKeyToPreAggKind(col, kk))
			return false;
		if ((col.flags & kTdcColFlagIsDecimal) != 0)
			plan.uses_decimal = true;

		YaapFusedGroupKeyABI gk{};
		gk.key_kind = kk;
		gk.null_bit_idx = k;
		gk.row_offset = col.offset;
		if (const auto *od = find_proj_out(col.src_col_idx))
		{
			if (kk == YAAP_PREAGG_KEY_STRING_INLINE12)
				return false;
			if (od->ptype != yaap::core::CanonicalBankType(TdcKindToPhysicalType(col.kind)))
				return false;
			gk.src_is_reg = 1;
			gk.src_idx = od->src_reg;
		}
		else
		{
			gk.src_is_reg = 0;
			gk.src_idx = ensure_in_col(col.src_col_idx);
		}
		gkeys.push_back(gk);
	}

	/* Bind aggregates */
	const TdcAggregateDesc *tdc_aggs = layout->aggregates();
	std::vector<YaapFusedAggSlotABI> jaggs;
	jaggs.reserve(layout->aggregate_count);
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = tdc_aggs[a];
		if (agg.filter_col_idx != UINT16_MAX || agg.agg_flags != 0)
			return false;
		switch (agg.kind)
		{
			case TdcAggKind::SUM_INT64:
			case TdcAggKind::COUNT_STAR:
			case TdcAggKind::COUNT_NONNULL:
			case TdcAggKind::SUM_NUMERIC:
			case TdcAggKind::AVG_NUMERIC:
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MIN_NUMERIC:
			case TdcAggKind::MAX_INT64:
			case TdcAggKind::MAX_NUMERIC:
				break;
			default:
				return false;
		}
		if (agg.kind == TdcAggKind::SUM_NUMERIC ||
			agg.kind == TdcAggKind::AVG_NUMERIC ||
			agg.kind == TdcAggKind::MIN_NUMERIC ||
			agg.kind == TdcAggKind::MAX_NUMERIC ||
			(agg.input_flags & kTdcColFlagIsDecimal) != 0)
		{
			plan.uses_decimal = true;
		}

		YaapFusedAggSlotABI ja{};
		ja.kind = static_cast<uint8_t>(agg.kind);
		ja.state_offset = agg.offset;
		if (agg.kind == TdcAggKind::COUNT_STAR)
		{
			ja.input_phys = YAAP_AGG_IN_INT64;
			ja.src_is_reg = 0;
			ja.src_idx = 0;
			jaggs.push_back(ja);
			continue;
		}
		if (agg.src_col_idx >= kDataChunkMaxSlots)
			return false;
		if (!MapAggPhysToJit(agg.input_phys, ja.input_phys))
			return false;

		if (const auto *od = find_proj_out(agg.src_col_idx))
		{
			if (od->ptype != yaap::core::CanonicalBankType(agg.input_phys))
				return false;
			ja.src_is_reg = 1;
			ja.src_idx = od->src_reg;
		}
		else
		{
			ja.src_is_reg = 0;
			ja.src_idx = ensure_in_col(agg.src_col_idx);
		}
		jaggs.push_back(ja);
	}

	/* When output column stores are active, reject in-place slot aliasing between
	 * read input slices and written output slices so BindWriteFlatColumnSlice
	 * never mutates an active input column's validity/encoding before read. */
	if (!emit_stores)
	{
		plan.out_slots.clear();
	}
	else
	{
		for (const auto &od : plan.out_slots)
		{
			for (uint16_t in_s : plan.in_chunk_slots)
			{
				if (od.chunk_slot == in_s)
					return false;
			}
		}
	}

	bool may_null = false;
	for (const YaapMicroInstABI &inst : plan.insts)
	{
		if (inst.op == YAAP_MICRO_CONST_NULL)
		{
			may_null = true;
			break;
		}
	}

	st.mode = static_cast<uint8_t>(mode);
	st.row_has_validity = check_nulls ? 1u : 0u;
	st.check_perfect_key_nulls = check_nulls ? 1u : 0u;
	st.row_width = layout->row_width;
	st.row_validity_offset = check_nulls ? TupleDataLayoutValidityOffset(layout) : 0u;
	st.uses_decimal = plan.uses_decimal;
	st.may_produce_null = may_null;
	st.prefix_plan = std::move(plan);
	st.group_keys = std::move(gkeys);
	st.aggs = std::move(jaggs);
	return true;
}

inline bool
EnsureFusedPreAggCompiled(const TupleDataLayout *layout,
						  YaapFusedPreAggMode mode,
						  uint32_t perfect_capacity,
						  ExprEvalScratchState *filter_scratch,
						  ExprEvalScratchState *proj_scratch,
						  FusedPreAggPlanCache &st)
{
	if (!pg_yaap_jit_is_enabled())
		return false;

	const uint64_t cur_epoch = pg_yaap_jit_kernel_cache_epoch();
	const yaap::core::ExprProgram *flt_prog =
		(filter_scratch != nullptr && !filter_scratch->local_program.Empty())
			? &filter_scratch->local_program : nullptr;
	const yaap::core::ExprProgram *prj_prog =
		(proj_scratch != nullptr && !proj_scratch->local_program.Empty())
			? &proj_scratch->local_program : nullptr;
	if (flt_prog == nullptr && prj_prog == nullptr)
		return false;

	if (!st.analyzed || st.epoch != cur_epoch ||
		st.filter_prog_id != flt_prog || st.proj_prog_id != prj_prog)
	{
		st.Reset();
		st.epoch = cur_epoch;
		st.filter_prog_id = flt_prog;
		st.proj_prog_id = prj_prog;
		st.analyzed = true;
		st.eligible = BuildFusedPreAggPlan(layout, mode, perfect_capacity, flt_prog, prj_prog, st);
	}
	if (!st.eligible || st.compile_failed)
		return false;
	if (st.uses_decimal && yaap::core::decimal_special::Seen())
		return false;

	++st.observed_chunks;
	if (st.dense_fn == nullptr || st.general_fn == nullptr)
	{
		const bool should_compile = pg_yaap_jit_should_compile_adaptive(st.observed_chunks);
		YaapFusedPreAggJitRequest req{};
		req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		req.mode = st.mode;
		req.row_has_validity = st.row_has_validity;
		req.check_perfect_key_nulls = st.check_perfect_key_nulls;
		req.row_width = st.row_width;
		req.row_validity_offset = st.row_validity_offset;
		req.num_regs = st.prefix_plan.num_regs;
		req.num_in_cols = static_cast<uint16_t>(st.prefix_plan.in_chunk_slots.size());
		req.num_out_cols = static_cast<uint16_t>(st.prefix_plan.out_slots.size());
		req.num_group_keys = static_cast<uint16_t>(st.group_keys.size());
		req.num_aggs = static_cast<uint16_t>(st.aggs.size());
		req.num_insts = static_cast<uint32_t>(st.prefix_plan.insts.size());
		req.insts = st.prefix_plan.insts.data();
		req.group_keys = st.group_keys.empty() ? nullptr : st.group_keys.data();
		req.aggs = st.aggs.data();

		if (!pg_yaap_get_or_compile_fused_preagg_kernel(
				&req, !should_compile, &st.dense_fn, &st.general_fn) ||
			st.dense_fn == nullptr || st.general_fn == nullptr)
		{
			if (should_compile)
				st.compile_failed = true;
			return false;
		}
	}
	return true;
}

inline bool
BindFusedPreAggSlices(ExecCtx &ctx,
					  PipelineChunk &chunk,
					  const FusedPreAggPlanCache &st,
					  YaapColumnSliceABI *in_slices,
					  YaapColumnSliceABI *out_slices,
					  bool &out_all_dense_nonnull)
{
	const auto &plan = st.prefix_plan;
	const uint16_t n_in = static_cast<uint16_t>(plan.in_chunk_slots.size());
	const uint16_t n_out = static_cast<uint16_t>(plan.out_slots.size());

	bool all_dense = !chunk.has_selection && !st.may_produce_null;
	for (uint16_t i = 0; i < n_in; ++i)
	{
		in_slices[i] = yaap::core::jit::BindReadColumnSlice(chunk, plan.in_chunk_slots[i]);
		if (st.uses_decimal && (in_slices[i].flags & YAAP_COL_SLICE_FLAG_DEC_MAY_SPECIAL) != 0)
			return false;
		if ((in_slices[i].flags & (YAAP_COL_SLICE_FLAG_CONSTANT | YAAP_COL_SLICE_FLAG_DICTIONARY)) != 0 ||
			(in_slices[i].flags & YAAP_COL_SLICE_FLAG_ALL_VALID) == 0)
			all_dense = false;
	}
	if (all_dense && !plan.used_param_indices.empty() && ctx.runtime_params.entries != nullptr)
	{
		for (uint32_t p : plan.used_param_indices)
		{
			if (p >= ctx.runtime_params.count ||
				ctx.runtime_params.entries[p].is_null ||
				(st.uses_decimal && ctx.runtime_params.entries[p].is_decimal_special))
			{
				all_dense = false;
				break;
			}
		}
	}

	for (uint16_t i = 0; i < n_out; ++i)
	{
		const auto &od = plan.out_slots[i];
		out_slices[i] = yaap::core::jit::BindWriteFlatColumnSlice(
			chunk, od.chunk_slot, od.ptype, /*with_writable_validity=*/!all_dense);
	}
	out_all_dense_nonnull = all_dense;
	return true;
}

[[noreturn]] inline void
ReportFusedPreAggKernelError(int32_t status, const YaapJitErrorSlotABI &err_slot)
{
	try
	{
		yaap::core::jit::ThrowIfJitKernelFailed(status, &err_slot);
	}
	catch (const yaap::core::CoreEvalError &e)
	{
		ereport(ERROR,
				(errcode(e.host_sqlstate() != 0 ? e.host_sqlstate() : SqlStateForCoreError(e.code())),
				 errmsg("%s", e.what() != nullptr ? e.what() : "fused filter/projection/pre-agg JIT failed")));
	}
	elog(ERROR, "pg_yaap: fused filter/projection/pre-agg JIT failed (status=%d)", status);
}

}  // namespace fused_preagg_detail

}  // namespace pipeline
}  // namespace pg_yaap
