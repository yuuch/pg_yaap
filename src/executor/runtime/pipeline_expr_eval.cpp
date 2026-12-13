#include "runtime/pipeline_expr_eval.hpp"
#include "runtime/dsm_control.hpp"
#include "jit/yaap_jit_abi_bridge.hpp"
#include "vector/yaap_jit_kernel_host.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
#include "utils/memutils.h"
}

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace pg_yaap {
namespace pipeline {

namespace {

using yaap::core::CoreErrorCode;
using yaap::core::CoreEvalError;
using yaap::core::EvalBatch;
using yaap::core::EvalBatchArena;
using yaap::core::EvalCtx;
using yaap::core::ExprExecutor;

static EvalBatch
MakeEvalBatch(PipelineChunk &chunk, EvalBatchArena &arena) noexcept
{
	EvalBatch batch;
	batch.physical_count = chunk.count;
	batch.has_selection = chunk.has_selection;
	batch.sel_rows = chunk.has_selection ? chunk.sel_rows() : nullptr;
	batch.sel_count = chunk.sel.count;
	batch.arena = &arena;
	return batch;
}

static EvalCtx
MakeEvalCtx(ExecCtx &ctx, const PipelineChunk &chunk, ExprEvalScratchState &scratch) noexcept
{
	EvalCtx eval_ctx;
	eval_ctx.host_scratch_context = scratch.scratch_mcxt;
	eval_ctx.host_exec_state = ctx.control;
	eval_ctx.mask_frame_pool = &scratch.bank.mask_frame_pool;
	eval_ctx.active_rows_override = nullptr;
	eval_ctx.active_count_override = 0;
	eval_ctx.partial_selection = chunk.has_selection;
	eval_ctx.runtime_params = ctx.runtime_params;
	return eval_ctx;
}

/*
 * Phase 1 + Phase 4 Adaptive PIC Expression JIT dispatch.
 * Returns true if executed via compiled kernel (outputs / out_rows populated);
 * returns false to fall through transparently to the vectorized interpreter.
 */
static bool
TryExecuteExprJit(ExecCtx &ctx,
				  PipelineChunk &chunk,
				  ExprEvalScratchState &scratch,
				  bool is_select,
				  uint16_t *out_rows,
				  uint16_t *out_count)
{
	if (!pg_yaap_jit_is_enabled())
		return false;

	if (!scratch.jit_analyzed)
	{
		scratch.jit_analyzed = true;
		scratch.jit_plan = yaap::core::jit::LowerExprProgramForJit(
			scratch.local_program, is_select);
	}
	if (!scratch.jit_plan.eligible)
		return false;

	/* Guard against special Decimal values (NaN / +-Infinity) */
	if (scratch.jit_plan.uses_decimal && yaap::core::decimal_special::Seen())
		return false;

	const uint64_t cur_epoch = pg_yaap_jit_kernel_cache_epoch();
	if (scratch.jit_epoch != cur_epoch)
	{
		scratch.jit_epoch = cur_epoch;
		scratch.jit_dense_fn = nullptr;
		scratch.jit_general_fn = nullptr;
		scratch.jit_compile_failed = false;
	}
	if (scratch.jit_compile_failed)
		return false;

	++scratch.jit_observed_chunks;
	if (scratch.jit_dense_fn == nullptr)
	{
		const bool should_compile =
			pg_yaap_jit_should_compile_adaptive(scratch.jit_observed_chunks);
		const YaapPicMicroProgramRequest req =
			scratch.jit_plan.MakeRequest(YAAP_JIT_OPT_LIGHT_O1);
		if (!pg_yaap_get_or_compile_micro_kernel(
				&req,
				scratch.jit_plan.structural_hash,
				/*cache_only=*/!should_compile,
				&scratch.jit_dense_fn,
				&scratch.jit_general_fn))
		{
			if (should_compile)
				scratch.jit_compile_failed = true;
			return false;
		}
	}

	const auto &plan = scratch.jit_plan;
	const uint16_t n_in = static_cast<uint16_t>(plan.in_chunk_slots.size());
	const uint16_t n_out = static_cast<uint16_t>(plan.out_slots.size());

	YaapColumnSliceABI in_slices_stack[32];
	std::vector<YaapColumnSliceABI> in_slices_heap;
	YaapColumnSliceABI *in_slices = in_slices_stack;
	if (n_in > 32)
	{
		in_slices_heap.resize(n_in);
		in_slices = in_slices_heap.data();
	}

	bool all_dense_nonnull = !chunk.has_selection && !plan.may_produce_null;
	for (uint16_t i = 0; i < n_in; ++i)
	{
		in_slices[i] = yaap::core::jit::BindReadColumnSlice(chunk, plan.in_chunk_slots[i]);
		if (plan.uses_decimal &&
			(in_slices[i].flags & YAAP_COL_SLICE_FLAG_DEC_MAY_SPECIAL) != 0)
			return false;
		if ((in_slices[i].flags & (YAAP_COL_SLICE_FLAG_CONSTANT | YAAP_COL_SLICE_FLAG_DICTIONARY)) != 0 ||
			(in_slices[i].flags & YAAP_COL_SLICE_FLAG_ALL_VALID) == 0)
			all_dense_nonnull = false;
	}

	/* Check runtime params nullability only for params actually referenced by this plan */
	if (all_dense_nonnull && !plan.used_param_indices.empty() && ctx.runtime_params.entries != nullptr)
	{
		for (uint32_t p : plan.used_param_indices)
		{
			if (p >= ctx.runtime_params.count ||
				ctx.runtime_params.entries[p].is_null ||
				(plan.uses_decimal && ctx.runtime_params.entries[p].is_decimal_special))
			{
				all_dense_nonnull = false;
				break;
			}
		}
	}

	YaapColumnSliceABI out_slices_stack[32];
	std::vector<YaapColumnSliceABI> out_slices_heap;
	YaapColumnSliceABI *out_slices = (n_out > 0) ? out_slices_stack : nullptr;
	if (n_out > 32)
	{
		out_slices_heap.resize(n_out);
		out_slices = out_slices_heap.data();
	}
	for (uint16_t i = 0; i < n_out; ++i)
	{
		const auto &od = plan.out_slots[i];
		out_slices[i] = yaap::core::jit::BindWriteFlatColumnSlice(
			chunk, od.chunk_slot, od.ptype, /*with_writable_validity=*/!all_dense_nonnull);
	}

	EvalCtx eval_ctx = MakeEvalCtx(ctx, chunk, scratch);
	YaapJitErrorSlotABI err_slot{};
	YaapJitRuntimeContext jctx =
		yaap::core::jit::MakeJitRuntimeContext(eval_ctx, &chunk, &err_slot);

	const uint16_t active_count = chunk.logical_count();
	const uint16_t *sel_in = chunk.has_selection ? chunk.sel_rows() : nullptr;
	uint16_t local_out_count = 0;

	YaapCompiledBatchKernelFn fn =
		all_dense_nonnull ? scratch.jit_dense_fn : scratch.jit_general_fn;
	const int32_t status = fn(
		&jctx,
		in_slices,
		out_slices,
		sel_in,
		is_select ? out_rows : nullptr,
		active_count,
		&local_out_count);

	if (status == YAAP_JIT_STATUS_DECIMAL_SPECIAL_FALLBACK ||
		status == YAAP_JIT_STATUS_ENCODED_VECTOR_FALLBACK)
		return false;

	if (status != YAAP_JIT_STATUS_OK)
	{
		try
		{
			yaap::core::jit::ThrowIfJitKernelFailed(status, &err_slot);
		}
		catch (const CoreEvalError &e)
		{
			ereport(ERROR,
					(errcode(e.host_sqlstate() != 0 ? e.host_sqlstate() : SqlStateForCoreError(e.code())),
					 errmsg("%s", e.what() != nullptr ? e.what() : "compiled expression evaluation failed")));
		}
	}

	/* Refresh all_valid metadata on written output columns when general_fn ran */
	if (!all_dense_nonnull)
	{
		for (uint16_t i = 0; i < n_out; ++i)
		{
			ColumnVector *col = chunk.try_col(plan.out_slots[i].chunk_slot);
			if (col != nullptr && col->try_validity() != nullptr)
				const_cast<yaap::core::EvalValidityMask *>(col->try_validity())->recompute_all_valid(chunk.count);
		}
	}

	if (out_count != nullptr)
		*out_count = local_out_count;
	return true;
}

}  /* namespace */

int
SqlStateForCoreError(CoreErrorCode code) noexcept
{
	switch (code)
	{
		case CoreErrorCode::DIVISION_BY_ZERO:
			return ERRCODE_DIVISION_BY_ZERO;
		case CoreErrorCode::NUMERIC_OUT_OF_RANGE:
			return ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE;
		case CoreErrorCode::INVALID_TEXT_REPRESENTATION:
			return ERRCODE_INVALID_TEXT_REPRESENTATION;
		case CoreErrorCode::INVALID_ESCAPE_SEQUENCE:
			return ERRCODE_INVALID_ESCAPE_SEQUENCE;
		case CoreErrorCode::INTERNAL:
		default:
			return ERRCODE_INTERNAL_ERROR;
	}
}

ExprEvalScratchState::~ExprEvalScratchState()
{
	Destroy();
}

void
ExprEvalScratchState::ResetScratchEphemeralState() noexcept
{
	bank.ResetEphemeralState();
}

void
ExprEvalScratchState::Destroy() noexcept
{
	local_program.ClearResolvedBindings();
	bank.Destroy();
	if (buf_mcxt != nullptr)
	{
		MemoryContextDelete(buf_mcxt);
		buf_mcxt = nullptr;
	}
	if (scratch_mcxt != nullptr)
	{
		MemoryContextDelete(scratch_mcxt);
		scratch_mcxt = nullptr;
	}
	jit_epoch = 0;
	jit_analyzed = false;
	jit_compile_failed = false;
	jit_observed_chunks = 0;
	jit_plan = yaap::core::jit::LoweredExprJitPlan{};
	jit_dense_fn = nullptr;
	jit_general_fn = nullptr;
	jit_fused_epoch = 0;
	jit_fused_analyzed = false;
	jit_fused_failed = false;
	jit_fused_observed_chunks = 0;
	jit_fused_plan = yaap::core::jit::LoweredExprJitPlan{};
	jit_fused_dense_fn = nullptr;
	jit_fused_general_fn = nullptr;
	initialized = false;
}

void
ExprEvalScratchState::Init(MemoryContext parent_mcxt, const yaap::core::ExprProgram &program)
{
	Destroy();
	if (parent_mcxt != nullptr)
	{
		scratch_mcxt = AllocSetContextCreate(
			parent_mcxt, "YAAP expr scratch", ALLOCSET_DEFAULT_SIZES);
		buf_mcxt = AllocSetContextCreate(
			parent_mcxt, "YAAP expr scratch buffers", ALLOCSET_DEFAULT_SIZES);
	}
	if (program.has_external_view)
		local_program.BindExternalView(program.external_view, program.max_scratch_slots);
	else
		local_program.CopyOwnedFrom(program);
	const uint16_t needed_scratch = local_program.max_scratch_slots > 0
		? local_program.max_scratch_slots
		: local_program.ComputeMaxScratchSlots();
	local_program.max_scratch_slots = needed_scratch;
	bank.Init(&PgChunkAllocatorOps(), buf_mcxt, /*own_buffers=*/(buf_mcxt == nullptr), needed_scratch);

	bool ok = true;
	CoreErrorCode err_code = CoreErrorCode::INTERNAL;
	int host_sqlstate = 0;
	char err_buf[512];
	err_buf[0] = '\0';
	try
	{
		local_program.ResolveBindings(nullptr, buf_mcxt);
		initialized = true;
	}
	catch (const CoreEvalError &e)
	{
		ok = false;
		err_code = e.code();
		host_sqlstate = e.host_sqlstate();
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "expr binding failed");
	}
	catch (const std::exception &e)
	{
		ok = false;
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "expr init failed");
	}
	if (!ok)
	{
		Destroy();
		ereport(ERROR,
				(errcode(host_sqlstate != 0 ? host_sqlstate : SqlStateForCoreError(err_code)),
				 errmsg("pg_yaap: %s", err_buf)));
	}
}

void
EvalExprProgramExecute(ExecCtx &ctx, PipelineChunk &chunk, ExprEvalScratchState &scratch)
{
	if (chunk.logical_count() == 0)
		return;
	if (!scratch.initialized)
		elog(ERROR, "pg_yaap: ExprProgram executed before state initialization");

	if (TryExecuteExprJit(ctx, chunk, scratch, /*is_select=*/false, nullptr, nullptr))
	{
		if (chunk.has_any_dictionary())
			chunk.materialize_dictionaries();
		if (chunk.has_any_constant())
			chunk.materialize_constants();
		return;
	}

	EvalBatchArena arena(chunk, &scratch.bank);
	EvalCtx eval_ctx = MakeEvalCtx(ctx, chunk, scratch);
	EvalBatch batch = MakeEvalBatch(chunk, arena);

	bool ok = true;
	CoreErrorCode err_code = CoreErrorCode::INTERNAL;
	int host_sqlstate = 0;
	char err_buf[512];
	err_buf[0] = '\0';
	try
	{
		const auto &prog = scratch.local_program;
		const auto exprs = prog.ExprsView();
		const auto steps = prog.StepsView();
		for (const auto &expr : exprs)
		{
			if (static_cast<size_t>(expr.first_step_idx) + static_cast<size_t>(expr.n_steps) >
				steps.size())
			{
				throw CoreEvalError(CoreErrorCode::INTERNAL,
									"projection step range exceeds program step tape");
			}
			scratch.ResetScratchEphemeralState();
			if (expr.n_steps == 0)
				continue;
			ExprExecutor::ExecuteRange(
				eval_ctx, batch, prog, expr.first_step_idx, expr.n_steps);
		}
		scratch.ResetScratchEphemeralState();
		if (chunk.has_any_dictionary())
			chunk.materialize_dictionaries();
		if (chunk.has_any_constant())
			chunk.materialize_constants();
	}
	catch (const CoreEvalError &e)
	{
		ok = false;
		err_code = e.code();
		host_sqlstate = e.host_sqlstate();
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "expression evaluation failed");
	}
	catch (const std::length_error &e)
	{
		ok = false;
		host_sqlstate = ERRCODE_PROGRAM_LIMIT_EXCEEDED;
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "expression evaluation program limit exceeded");
	}
	catch (const std::bad_alloc &)
	{
		ok = false;
		host_sqlstate = ERRCODE_OUT_OF_MEMORY;
		std::snprintf(err_buf, sizeof(err_buf), "pg_yaap: out of memory during expression evaluation");
	}
	catch (const std::exception &e)
	{
		ok = false;
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "expression evaluation exception");
	}
	catch (...)
	{
		ok = false;
		std::snprintf(err_buf, sizeof(err_buf), "pg_yaap: unexpected expression evaluation exception");
	}
	if (!ok)
	{
		ereport(ERROR,
				(errcode(host_sqlstate != 0 ? host_sqlstate : SqlStateForCoreError(err_code)),
				 errmsg("%s", err_buf)));
	}
}


int32_t
TryEvalFusedFilterProjectionJit(ExecCtx &ctx,
								PipelineChunk &chunk,
								ExprEvalScratchState &filter_scratch,
								const yaap::core::ExprProgram &proj_program,
								uint16_t *out_rows)
{
	if (!pg_yaap_jit_is_enabled() ||
		chunk.logical_count() == 0 || out_rows == nullptr)
		return -1;

	if (!filter_scratch.jit_fused_analyzed)
	{
		filter_scratch.jit_fused_analyzed = true;
		filter_scratch.jit_fused_plan = yaap::core::jit::LowerFusedFilterProjForJit(
			filter_scratch.local_program, proj_program, /*compact_output=*/false);
	}
	if (!filter_scratch.jit_fused_plan.eligible)
		return -1;
	if (filter_scratch.jit_fused_plan.uses_decimal && yaap::core::decimal_special::Seen())
		return -1;

	const uint64_t cur_epoch = pg_yaap_jit_kernel_cache_epoch();
	if (filter_scratch.jit_fused_epoch != cur_epoch)
	{
		filter_scratch.jit_fused_epoch = cur_epoch;
		filter_scratch.jit_fused_dense_fn = nullptr;
		filter_scratch.jit_fused_general_fn = nullptr;
		filter_scratch.jit_fused_failed = false;
	}
	if (filter_scratch.jit_fused_failed)
		return -1;

	++filter_scratch.jit_fused_observed_chunks;
	if (filter_scratch.jit_fused_dense_fn == nullptr)
	{
		const bool should_compile =
			pg_yaap_jit_should_compile_adaptive(filter_scratch.jit_fused_observed_chunks);
		const YaapPicMicroProgramRequest req =
			filter_scratch.jit_fused_plan.MakeRequest(YAAP_JIT_OPT_LIGHT_O1);
		if (!pg_yaap_get_or_compile_micro_kernel(
				&req,
				filter_scratch.jit_fused_plan.structural_hash,
				/*cache_only=*/!should_compile,
				&filter_scratch.jit_fused_dense_fn,
				&filter_scratch.jit_fused_general_fn))
		{
			if (should_compile)
				filter_scratch.jit_fused_failed = true;
			return -1;
		}
	}

	const auto &plan = filter_scratch.jit_fused_plan;
	const uint16_t n_in = static_cast<uint16_t>(plan.in_chunk_slots.size());
	const uint16_t n_out = static_cast<uint16_t>(plan.out_slots.size());

	YaapColumnSliceABI in_slices_stack[32];
	std::vector<YaapColumnSliceABI> in_slices_heap;
	YaapColumnSliceABI *in_slices = in_slices_stack;
	if (n_in > 32) { in_slices_heap.resize(n_in); in_slices = in_slices_heap.data(); }

	bool all_dense_nonnull = !chunk.has_selection && !plan.may_produce_null;
	for (uint16_t i = 0; i < n_in; ++i)
	{
		in_slices[i] = yaap::core::jit::BindReadColumnSlice(chunk, plan.in_chunk_slots[i]);
		if (plan.uses_decimal && (in_slices[i].flags & YAAP_COL_SLICE_FLAG_DEC_MAY_SPECIAL) != 0)
			return -1;
		if ((in_slices[i].flags & (YAAP_COL_SLICE_FLAG_CONSTANT | YAAP_COL_SLICE_FLAG_DICTIONARY)) != 0 ||
			(in_slices[i].flags & YAAP_COL_SLICE_FLAG_ALL_VALID) == 0)
			all_dense_nonnull = false;
	}
	if (all_dense_nonnull && !plan.used_param_indices.empty() && ctx.runtime_params.entries != nullptr)
	{
		for (uint32_t p : plan.used_param_indices)
		{
			if (p >= ctx.runtime_params.count ||
				ctx.runtime_params.entries[p].is_null ||
				(plan.uses_decimal && ctx.runtime_params.entries[p].is_decimal_special))
			{
				all_dense_nonnull = false;
				break;
			}
		}
	}

	YaapColumnSliceABI out_slices_stack[32];
	std::vector<YaapColumnSliceABI> out_slices_heap;
	YaapColumnSliceABI *out_slices = (n_out > 0) ? out_slices_stack : nullptr;
	if (n_out > 32) { out_slices_heap.resize(n_out); out_slices = out_slices_heap.data(); }
	for (uint16_t i = 0; i < n_out; ++i)
	{
		const auto &od = plan.out_slots[i];
		out_slices[i] = yaap::core::jit::BindWriteFlatColumnSlice(
			chunk, od.chunk_slot, od.ptype, /*with_writable_validity=*/!all_dense_nonnull);
	}

	EvalCtx eval_ctx = MakeEvalCtx(ctx, chunk, filter_scratch);
	YaapJitErrorSlotABI err_slot{};
	YaapJitRuntimeContext jctx =
		yaap::core::jit::MakeJitRuntimeContext(eval_ctx, &chunk, &err_slot);

	const uint16_t active_count = chunk.logical_count();
	const uint16_t *sel_in = chunk.has_selection ? chunk.sel_rows() : nullptr;
	uint16_t local_out_count = 0;

	YaapCompiledBatchKernelFn fn =
		all_dense_nonnull ? filter_scratch.jit_fused_dense_fn : filter_scratch.jit_fused_general_fn;
	const int32_t status = fn(
		&jctx, in_slices, out_slices, sel_in, out_rows, active_count, &local_out_count);

	if (status == YAAP_JIT_STATUS_DECIMAL_SPECIAL_FALLBACK ||
		status == YAAP_JIT_STATUS_ENCODED_VECTOR_FALLBACK)
		return -1;

	if (status != YAAP_JIT_STATUS_OK)
	{
		try { yaap::core::jit::ThrowIfJitKernelFailed(status, &err_slot); }
		catch (const CoreEvalError &e)
		{
			ereport(ERROR,
					(errcode(e.host_sqlstate() != 0 ? e.host_sqlstate() : SqlStateForCoreError(e.code())),
					 errmsg("%s", e.what() != nullptr ? e.what() : "fused filter+projection JIT failed")));
		}
	}

	if (!all_dense_nonnull)
	{
		for (uint16_t i = 0; i < n_out; ++i)
		{
			ColumnVector *col = chunk.try_col(plan.out_slots[i].chunk_slot);
			if (col != nullptr && col->try_validity() != nullptr)
				const_cast<yaap::core::EvalValidityMask *>(col->try_validity())->recompute_all_valid(chunk.count);
		}
	}
	if (chunk.has_any_dictionary())
		chunk.materialize_dictionaries();
	if (chunk.has_any_constant())
		chunk.materialize_constants();
	return static_cast<int32_t>(local_out_count);
}

uint16_t
EvalExprProgramSelect(ExecCtx &ctx,
					  PipelineChunk &chunk,
					  ExprEvalScratchState &scratch,
					  uint16_t *out_rows)
{
	if (chunk.logical_count() == 0 || out_rows == nullptr)
		return 0;
	if (!scratch.initialized)
		elog(ERROR, "pg_yaap: ExprProgram selected before state initialization");

	uint16_t jit_out_count = 0;
	if (TryExecuteExprJit(ctx, chunk, scratch, /*is_select=*/true, out_rows, &jit_out_count))
		return jit_out_count;

	EvalBatchArena arena(chunk, &scratch.bank);
	EvalCtx eval_ctx = MakeEvalCtx(ctx, chunk, scratch);
	EvalBatch batch = MakeEvalBatch(chunk, arena);

	uint16_t out_count = 0;
	bool ok = true;
	CoreErrorCode err_code = CoreErrorCode::INTERNAL;
	int host_sqlstate = 0;
	char err_buf[512];
	err_buf[0] = '\0';
	try
	{
		scratch.ResetScratchEphemeralState();
		out_count = ExprExecutor::Select(eval_ctx, batch, scratch.local_program, out_rows);
	}
	catch (const CoreEvalError &e)
	{
		ok = false;
		err_code = e.code();
		host_sqlstate = e.host_sqlstate();
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "filter selection evaluation failed");
	}
	catch (const std::length_error &e)
	{
		ok = false;
		host_sqlstate = ERRCODE_PROGRAM_LIMIT_EXCEEDED;
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "filter selection program limit exceeded");
	}
	catch (const std::bad_alloc &)
	{
		ok = false;
		host_sqlstate = ERRCODE_OUT_OF_MEMORY;
		std::snprintf(err_buf, sizeof(err_buf), "pg_yaap: out of memory during filter evaluation");
	}
	catch (const std::exception &e)
	{
		ok = false;
		std::snprintf(err_buf, sizeof(err_buf), "%s",
					  e.what() != nullptr ? e.what() : "filter selection evaluation exception");
	}
	catch (...)
	{
		ok = false;
		std::snprintf(err_buf, sizeof(err_buf), "pg_yaap: unexpected filter evaluation exception");
	}
	if (!ok)
	{
		ereport(ERROR,
				(errcode(host_sqlstate != 0 ? host_sqlstate : SqlStateForCoreError(err_code)),
				 errmsg("%s", err_buf)));
	}
	return out_count;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
