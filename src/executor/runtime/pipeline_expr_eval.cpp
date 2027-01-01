#include "runtime/pipeline_expr_eval.hpp"

#include "common/exec_error.hpp"
#include "common/yaap_atomics.hpp"
#include "runtime/dsm_control.hpp"
#include "types/decimal.hpp"
#include "vector/allocator.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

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
	eval_ctx.host_scratch_context = scratch.scratch_mcxt.get();
	eval_ctx.host_exec_state = ctx.control;
	eval_ctx.mask_frame_pool = &scratch.bank.mask_frame_pool;
	eval_ctx.active_rows_override = nullptr;
	eval_ctx.active_count_override = 0;
	eval_ctx.partial_selection = chunk.has_selection;
	eval_ctx.runtime_params = ctx.runtime_params;
	return eval_ctx;
}

}  /* namespace */

int
SqlStateForCoreError(CoreErrorCode code) noexcept
{
	switch (code)
	{
		case CoreErrorCode::DIVISION_BY_ZERO:
			return YaapSqlState::kDivisionByZero;
		case CoreErrorCode::NUMERIC_OUT_OF_RANGE:
			return YaapSqlState::kNumericValueOutOfRange;
		case CoreErrorCode::INVALID_TEXT_REPRESENTATION:
			return YaapSqlState::kInvalidTextRepresentation;
		case CoreErrorCode::INVALID_ESCAPE_SEQUENCE:
			return YaapSqlState::kInvalidEscapeSequence;
		case CoreErrorCode::INTERNAL:
		default:
			return YaapSqlState::kInternalError;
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
	/* Release all container backing buffers in bank BEFORE deleting buf_mcxt. */
	bank.Destroy();
	buf_mcxt.Reset();
	scratch_mcxt.Reset();
	initialized = false;
}

void
ExprEvalScratchState::Init(YaapMemoryContext parent_mcxt, const yaap::core::ExprProgram &program)
{
	Destroy();
	if (parent_mcxt != nullptr)
	{
		scratch_mcxt = ScopedHostMemoryContext::Create(
			parent_mcxt, "YAAP expr scratch");
		buf_mcxt = ScopedHostMemoryContext::Create(
			parent_mcxt, "YAAP expr scratch buffers");
	}
	if (program.has_external_view)
		local_program.BindExternalView(program.external_view, program.max_scratch_slots);
	else
		local_program.CopyOwnedFrom(program);
	const uint16_t needed_scratch = local_program.max_scratch_slots > 0
		? local_program.max_scratch_slots
		: local_program.ComputeMaxScratchSlots();
	local_program.max_scratch_slots = needed_scratch;
	bank.Init(::yaap::core::GetDefaultChunkAllocatorOps(),
	          buf_mcxt.get(),
	          /*own_buffers=*/(!buf_mcxt),
	          needed_scratch);

	bool ok = true;
	CoreErrorCode err_code = CoreErrorCode::INTERNAL;
	int host_sqlstate = 0;
	char err_buf[512];
	err_buf[0] = '\0';
	try
	{
		local_program.ResolveBindings(nullptr, buf_mcxt.get());
		initialized = true;
	}
	catch (::yaap::core::HostSqlError &)
	{
		Destroy();
		throw;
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
		YaapThrowError(host_sqlstate != 0 ? host_sqlstate : SqlStateForCoreError(err_code),
		               "pg_yaap: %s", err_buf);
	}
}

namespace {

[[noreturn]] void
RaiseExprEvalError(int host_sqlstate, CoreErrorCode err_code, const char *err_buf)
{
	const int final_sqlstate =
		host_sqlstate != 0 ? host_sqlstate : SqlStateForCoreError(err_code);
	if (host_sqlstate == 0 && err_code == CoreErrorCode::INTERNAL &&
	    std::strncmp(err_buf, "pg_yaap:", 8) != 0)
	{
		YaapThrowError(final_sqlstate, "pg_yaap: %s", err_buf);
	}
	YaapThrowError(final_sqlstate, "%s", err_buf);
}

}  // namespace

void
EvalExprProgramExecute(ExecCtx &ctx, PipelineChunk &chunk, ExprEvalScratchState &scratch)
{
	if (chunk.logical_count() == 0)
		return;
	if (!scratch.initialized)
		YaapThrowInternalError("pg_yaap: ExprProgram executed before state initialization");
	YAAP_ASSERT(yaap::core::decimal_special::IsAttached());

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
		for (size_t i = 0; i < exprs.size(); ++i)
		{
			const auto &expr = exprs[i];
			if (static_cast<size_t>(expr.first_step_idx) + static_cast<size_t>(expr.n_steps) >
			    steps.size())
			{
				throw CoreEvalError(CoreErrorCode::INTERNAL,
				                    "projection step range exceeds program step tape");
			}
			scratch.ResetScratchEphemeralState();
			if (expr.n_steps == 0)
				continue;
			ExprExecutor::ExecuteExpr(eval_ctx, batch, prog, i);
		}
		scratch.ResetScratchEphemeralState();
	}
	catch (::yaap::core::HostSqlError &)
	{
		throw;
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
		host_sqlstate = YaapSqlState::kProgramLimitExceeded;
		std::snprintf(err_buf, sizeof(err_buf), "%s",
		              e.what() != nullptr ? e.what() : "expression evaluation program limit exceeded");
	}
	catch (const std::bad_alloc &)
	{
		ok = false;
		host_sqlstate = YaapSqlState::kOutOfMemory;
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
		RaiseExprEvalError(host_sqlstate, err_code, err_buf);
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
		YaapThrowInternalError("pg_yaap: ExprProgram selected before state initialization");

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
		YAAP_ASSERT(yaap::core::decimal_special::IsAttached());
		out_count = ExprExecutor::Select(eval_ctx, batch, scratch.local_program, out_rows);
	}
	catch (::yaap::core::HostSqlError &)
	{
		throw;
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
		host_sqlstate = YaapSqlState::kProgramLimitExceeded;
		std::snprintf(err_buf, sizeof(err_buf), "%s",
		              e.what() != nullptr ? e.what() : "filter selection program limit exceeded");
	}
	catch (const std::bad_alloc &)
	{
		ok = false;
		host_sqlstate = YaapSqlState::kOutOfMemory;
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
		RaiseExprEvalError(host_sqlstate, err_code, err_buf);
	return out_count;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
