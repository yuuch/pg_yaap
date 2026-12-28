#pragma once

extern "C" {
#include "postgres.h"
#include "miscadmin.h"
#include "storage/procarray.h"
}

#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/dsm_control.hpp"
#include "common/pipeline_types.hpp"

namespace pg_yaap {
namespace pipeline {

static inline bool
PipelineCancelRequested(ExecCtx &ctx)
{
	if (ctx.control != nullptr &&
		pg_atomic_read_u32(&ctx.control->shutdown_requested) != 0)
		return true;
	/* BackendPidGetProc acquires ProcArrayLock globally across backends; probe
	 * it periodically per worker process instead of on every chunk/row check. */
	static uint32_t s_leader_liveness_tick = 0;
	if (ctx.control != nullptr &&
		ctx.control->leader_pid != 0 &&
		ctx.control->leader_pid != MyProcPid &&
		(++s_leader_liveness_tick & 1023u) == 0 &&
		BackendPidGetProc(ctx.control->leader_pid) == nullptr)
		return true;
	if (unlikely(InterruptPending))
		yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
	return false;
}

static inline bool
PipelineCancelRequestedEvery(ExecCtx &ctx, uint32_t counter,
                             uint32_t mask = 63u)
{
	if ((counter & mask) != 0)
		return false;
	return PipelineCancelRequested(ctx);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
