#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"
#include "operators/filter_proj/exec_limit.hpp"

#include <algorithm>
#include <cstring>
#include "common/dsa_allocation.hpp"
namespace pg_yaap {
namespace pipeline {

void
ExecLimit::InitializeSharedOperatorState(ExecCtx &ctx)
{
	if (limit_param_slot_ != UINT16_MAX && ctx.runtime_params.entries != nullptr)
	{
		bool dummy_null = false;
		uint64_t dummy_val = 0;
		ResolveRuntimeLimitParam(ctx.runtime_params, limit_param_slot_, /*is_offset=*/false, dummy_null, dummy_val);
	}
	if (offset_param_slot_ != UINT16_MAX && ctx.runtime_params.entries != nullptr)
	{
		bool dummy_null = false;
		uint64_t dummy_val = 0;
		ResolveRuntimeLimitParam(ctx.runtime_params, offset_param_slot_, /*is_offset=*/true, dummy_null, dummy_val);
	}
	if (ctx.dsa == nullptr)
		return;
	YaapShmemPtr sp_dp = LoadSharedPayloadFromDescriptor(this);
	if (!ShmemPtrIsValid(sp_dp))
		sp_dp = shared_payload_dp_;
	if (!ShmemPtrIsValid(sp_dp))
	{
		sp_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(LimitSharedPayload));
		StoreSharedPayloadOnDescriptor(this, sp_dp);
		auto *payload = static_cast<LimitSharedPayload *>(YaapShmemGetAddress(ctx.dsa, sp_dp));
		if (payload != nullptr)
			YaapAtomicInit(&payload->claimed_rows, 0);
	}
	shared_payload_dp_ = sp_dp;
}

std::unique_ptr<OperatorState>
ExecLimit::GetOperatorState(ExecCtx &ctx)
{
	YaapShmemPtr sp_dp = LoadSharedPayloadFromDescriptor(this);
	if (!ShmemPtrIsValid(sp_dp))
		sp_dp = shared_payload_dp_;
	if (!ShmemPtrIsValid(sp_dp) || ctx.dsa == nullptr)
		YaapThrowInternalError("pg_yaap: limit shared payload missing");
	auto *payload = static_cast<LimitSharedPayload *>(YaapShmemGetAddress(ctx.dsa, sp_dp));
	if (payload == nullptr)
		YaapThrowInternalError("pg_yaap: limit shared payload resolve failed");
	auto st = MakePgUnique<LimitOperatorState>(ctx.mcxt);
	st->shared_payload = payload;
	st->limit_offset = limit_offset_;
	switch (limit_mode_)
	{
		case LimitMode::NONE:
			st->has_limit = false;
			st->limit_count = 0;
			break;
		case LimitMode::STATIC:
			st->has_limit = true;
			st->limit_count = limit_count_;
			break;
		case LimitMode::PARAM:
		{
			YAAP_ASSERT(limit_param_slot_ != UINT16_MAX);
			bool is_null = false;
			uint64_t val = 0;
			ResolveRuntimeLimitParam(ctx.runtime_params, limit_param_slot_, /*is_offset=*/false, is_null, val);
			st->has_limit = !is_null;
			st->limit_count = is_null ? 0 : val;
			break;
		}
	}
	if (offset_param_slot_ != UINT16_MAX)
	{
		bool is_null = false;
		uint64_t val = 0;
		ResolveRuntimeLimitParam(ctx.runtime_params, offset_param_slot_, /*is_offset=*/true, is_null, val);
		st->limit_offset = is_null ? 0 : val;
	}
	return st;
}

OperatorResultType
ExecLimit::ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state)
{
	(void) ctx;
	auto &op_state = static_cast<LimitOperatorState &>(state);
	const uint16_t in_logical = chunk.logical_count();
	if (in_logical == 0)
	{
		chunk.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	if (op_state.shared_payload == nullptr)
		YaapThrowInternalError("pg_yaap: limit operator state missing shared payload");

	const bool has_limit = op_state.has_limit;
	const uint64_t limit_count = op_state.limit_count;
	const uint64_t limit_offset = op_state.limit_offset;
	if (has_limit && limit_count == 0)
	{
		chunk.reset_lightweight();
		return OperatorResultType::FINISHED;
	}
	const uint64_t end_target = has_limit
		? ((limit_offset <= UINT64_MAX - limit_count)
			? (limit_offset + limit_count)
			: UINT64_MAX)
		: UINT64_MAX;

	if (has_limit && YaapAtomicRead(&op_state.shared_payload->claimed_rows) >= end_target)
	{
		chunk.reset_lightweight();
		return OperatorResultType::FINISHED;
	}

	const uint64_t prev = YaapAtomicFetchAdd(
		&op_state.shared_payload->claimed_rows, static_cast<int64_t>(in_logical));
	if (has_limit && prev >= end_target)
	{
		chunk.reset_lightweight();
		return OperatorResultType::FINISHED;
	}
	if (prev <= UINT64_MAX - in_logical && prev + in_logical <= limit_offset)
	{
		chunk.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}

	const uint16_t keep_begin = (prev < limit_offset)
		? static_cast<uint16_t>(limit_offset - prev)
		: 0;
	const uint16_t keep_end = has_limit
		? static_cast<uint16_t>(std::min<uint64_t>(in_logical, end_target - prev))
		: in_logical;
	if (keep_begin >= keep_end)
	{
		chunk.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	const uint16_t keep_len = keep_end - keep_begin;
	if (keep_begin > 0 || keep_len < in_logical)
	{
		if (!chunk.has_selection)
		{
			if (keep_begin == 0)
			{
				chunk.count = keep_len;
			}
			else
			{
				uint16_t *dst = chunk.mutable_sel_rows();
				for (uint16_t i = 0; i < keep_len; ++i)
					dst[i] = static_cast<uint16_t>(keep_begin + i);
				chunk.sel.count = keep_len;
				chunk.has_selection = true;
			}
		}
		else
		{
			if (keep_begin > 0)
			{
				uint16_t *dst = chunk.mutable_sel_rows(in_logical);
				std::memmove(dst, dst + keep_begin, keep_len * sizeof(uint16_t));
			}
			chunk.sel.count = keep_len;
		}
	}

	return OperatorResultType::HAVE_MORE_OUTPUT;
}

OperatorResultType
ExecLimit::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
{
	auto &op_state = static_cast<LimitOperatorState &>(state);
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

void
ExecLimit::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	if (ctx.dsa == nullptr)
		return;
	YaapShmemPtr sp_dp = shared_channel() != nullptr
		? LoadSharedPayloadFromDescriptor(this)
		: shared_payload_dp_;
	shared_payload_dp_ = kInvalidShmemPtr;
	if (ShmemPtrIsValid(sp_dp))
	{
		RunCleanupNoThrow([&]() {
			YaapShmemFree(ctx.dsa, sp_dp);
		});
		ClearSharedPayloadOnDescriptor(this);
	}
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
