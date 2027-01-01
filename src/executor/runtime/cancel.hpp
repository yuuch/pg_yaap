#pragma once

#include "common/exec_host_runtime.hpp"
#include "common/pipeline_types.hpp"
#include "common/yaap_atomics.hpp"
#include "runtime/dsm_control.hpp"

namespace pg_yaap {
namespace pipeline {

static inline bool
LatchShutdownIfLeaderDead(PipelineSharedControl *ctl)
{
	const auto &ops = GetExecHostRuntimeOps();
	if (ctl == nullptr || ctl->leader_pid == 0 || ctl->leader_pid == ops.current_process_pid())
		return false;
	if (ops.is_process_alive(ctl->leader_pid))
		return false;
	YaapAtomicWriteMembarrier(&ctl->shutdown_requested, 1u);
	return true;
}

static inline bool
PipelineCancelRequested(ExecCtx &ctx)
{
	if (ctx.control != nullptr &&
	    YaapAtomicRead(&ctx.control->shutdown_requested) != 0)
		return true;
	/* Process liveness checks may acquire a global process-table lock on the host;
	 * probe periodically per worker process instead of on every chunk/row check. */
	thread_local uint32_t s_leader_liveness_tick = 0;
	if (ctx.control != nullptr &&
	    (++s_leader_liveness_tick & 1023u) == 0 &&
	    LatchShutdownIfLeaderDead(ctx.control))
		return true;
	YaapCheckForInterrupts();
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
