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
LatchShutdownIfLeaderDead(PipelineSharedControl *ctl)
{
	if (ctl == nullptr || ctl->leader_pid == 0 || ctl->leader_pid == MyProcPid)
		return false;
	if (BackendPidGetProc(ctl->leader_pid) != nullptr)
		return false;
	pg_atomic_write_membarrier_u32(&ctl->shutdown_requested, 1u);
	return true;
}

static inline bool
PipelineCancelRequested(ExecCtx &ctx)
{
	if (ctx.control != nullptr &&
		pg_atomic_read_u32(&ctx.control->shutdown_requested) != 0)
		return true;
	/* BackendPidGetProc acquires ProcArrayLock globally across backends; probe
	 * it periodically per worker process instead of on every chunk/row check.
	 * Latch shutdown_requested on leader disappearance so task-completion hooks
	 * observe cancellation deterministically and never mark truncated tasks OK. */
	static uint32_t s_leader_liveness_tick = 0;
	if (ctx.control != nullptr &&
		(++s_leader_liveness_tick & 1023u) == 0 &&
		LatchShutdownIfLeaderDead(ctx.control))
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
