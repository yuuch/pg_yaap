#pragma once

/*
 * runtime/epoch_task_loop.hpp
 *
 * Shared epoch task execution loop and runtime parameter binding helper used
 * symmetrically by both the parallel leader (when leader participation is
 * active) and background parallel workers.
 */

#include <cstdint>

#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/execution_trace.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/pipeline_dsm_lookup.hpp"
#include "runtime/task.hpp"
#include "runtime/task_scheduler.hpp"

namespace pg_yaap {
namespace pipeline {

inline void
BindRuntimeParamsToExecCtx(ExecCtx &exec_ctx,
                           YaapShmemArea *dsa,
                           const PipelineSharedControl *ctl) noexcept
{
	if (dsa != nullptr && ctl != nullptr &&
	    ctl->num_runtime_params > 0 &&
	    ShmemPtrIsValid(ctl->runtime_params_root))
	{
		exec_ctx.runtime_params.entries = static_cast<const yaap::core::RuntimeParamEntry *>(
			YaapShmemGetAddress(dsa, ctl->runtime_params_root));
		exec_ctx.runtime_params.count = ctl->num_runtime_params;
		if (ctl->runtime_param_str_bytes > 0 &&
		    ShmemPtrIsValid(ctl->runtime_param_str_root))
		{
			exec_ctx.runtime_params.str_blob = static_cast<const char *>(
				YaapShmemGetAddress(dsa, ctl->runtime_param_str_root));
			exec_ctx.runtime_params.str_blob_len = ctl->runtime_param_str_bytes;
		}
	}
}

inline TaskExecutionResult
ExecutePoppedTaskBody(const TaskDescriptor &desc,
                      Pipeline *pipeline,
                      WorkerTaskRuntime *rt)
{
	switch (static_cast<EventAction>(desc.action))
	{
		case EventAction::PIPELINE_RUN:
		{
			PipelineRunTask task(desc.event_id,
			                     pipeline,
			                     rt,
			                     desc.task_index);
			return task.Execute();
		}
		case EventAction::OPERATOR_WORK:
		{
			OperatorWorkTask task(desc.event_id,
			                      pipeline,
			                      rt,
			                      desc.task_index,
			                      desc.partition_id,
			                      static_cast<EventStageRole>(desc.stage_role),
			                      desc.stage_op_idx,
			                      desc.op_work_kind,
			                      desc.generation);
			return task.Execute();
		}
		case EventAction::SINK_COMBINE:
		{
			PipelineCombineTask task(desc.event_id,
			                         pipeline,
			                         rt,
			                         desc.task_index,
			                         desc.partition_id);
			return task.Execute();
		}
		case EventAction::SINK_FINALIZE:
		{
			PipelineFinalizeTask task(desc.event_id,
			                          pipeline,
			                          rt,
			                          desc.task_index,
			                          desc.partition_id);
			return task.Execute();
		}
		case EventAction::BARRIER:
			return TaskExecutionResult::TASK_FINISHED;
	}
	return TaskExecutionResult::TASK_ERROR;
}

template <typename Hooks>
inline void
ExecuteSinglePoppedTask(const TaskDescriptor &desc,
                        Pipeline *pipeline,
                        WorkerTaskRuntime &rt,
                        TaskScheduler &scheduler,
                        Hooks &hooks)
{
	YaapTraceSetCurrentTask(desc.pipeline_id, desc.task_index, desc.event_id);
	YaapTraceScope task_trace_scope = YaapTraceBegin(
		YaapTraceEventType::TASK_EXECUTE,
		YaapTraceCategory::EXECUTION,
		desc.pipeline_id,
		desc.task_index,
		YaapTracePackTaskArg(desc.event_id, desc.action, desc.partition_id,
		                     YaapTraceTaskOutcome::OK));
	try
	{
		if (ExecutePoppedTaskBody(desc, pipeline, &rt) != TaskExecutionResult::TASK_FINISHED)
			YaapThrowInternalError("pg_yaap: pipeline task failed on pipeline %u", desc.pipeline_id);
		const YaapTraceTaskOutcome outcome = hooks.IsCancelled()
			? YaapTraceTaskOutcome::CANCELLED
			: YaapTraceTaskOutcome::OK;
		YaapTraceEnd(&task_trace_scope,
		             YaapTracePackTaskArg(desc.event_id, desc.action, desc.partition_id, outcome));
		YaapTraceClearCurrentTask();
		YaapCheckForInterrupts();
		if (!hooks.IsCancelled())
		{
			scheduler.CompleteTask(desc.event_id);
			hooks.OnTaskCompleted();
		}
	}
	catch (const YaapExecError &e)
	{
		const YaapTraceTaskOutcome outcome = (e.sqlstate() == YaapSqlState::kQueryCanceled)
			? YaapTraceTaskOutcome::CANCELLED
			: YaapTraceTaskOutcome::FAILED;
		YaapTraceEnd(&task_trace_scope,
		             YaapTracePackTaskArg(desc.event_id, desc.action, desc.partition_id, outcome));
		YaapTraceClearCurrentTask();
		hooks.OnTaskException();
		throw;
	}
	catch (...)
	{
		YaapTraceEnd(&task_trace_scope,
		             YaapTracePackTaskArg(desc.event_id, desc.action, desc.partition_id,
		                                  YaapTraceTaskOutcome::FAILED));
		YaapTraceClearCurrentTask();
		hooks.OnTaskException();
		throw;
	}
}

template <typename Hooks>
inline void
RunEpochTaskWorkerLoop(WorkerTaskRuntime &rt,
                       DsmTaskQueue &queue,
                       PipelineDsmLookup<Pipeline> &lookup,
                       TaskScheduler &scheduler,
                       uint32_t worker_slot,
                       uint32_t wait_event_id,
                       Hooks &&hooks)
{
	const auto &host_ops = GetExecHostRuntimeOps();
	for (;;)
	{
		host_ops.reset_local_latch();
		YaapCheckForInterrupts();
		if (hooks.PollAndShouldStop())
			break;

		const bool advanced = scheduler.Advance();
		if (hooks.ShouldAbortBeforeDequeue())
			break;
		TaskDescriptor desc;
		if (!queue.TryPop(&desc))
		{
			if (advanced || scheduler.Advance())
				continue;
			if (hooks.PollWhileEmptyAndShouldStop())
				break;

			queue.SetWorkerSleeping(worker_slot, true);
			if (hooks.PollWhileEmptyAndShouldStop())
			{
				queue.SetWorkerSleeping(worker_slot, false);
				if (queue.HasPendingTasks())
					queue.WakeIdleWorkers(1);
				break;
			}
			if (queue.HasPendingTasks() || scheduler.Advance())
			{
				queue.SetWorkerSleeping(worker_slot, false);
				continue;
			}

			bool postmaster_died = false;
			{
				YaapTraceScoped idle_scope(YaapTraceEventType::WORKER_IDLE,
				                           YaapTraceCategory::SCHEDULER);
				postmaster_died = host_ops.wait_local_latch(1000L, wait_event_id);
			}
			queue.SetWorkerSleeping(worker_slot, false);
			if (postmaster_died && hooks.OnPostmasterDeath())
				break;
			if (hooks.PollAndShouldStop())
				break;
			continue;
		}

		YAAP_TRACE_INSTANT(YaapTraceEventType::TASK_DEQUEUE,
		                   YaapTraceCategory::SCHEDULER,
		                   desc.pipeline_id,
		                   desc.task_index,
		                   YaapTracePackTaskArg(desc.event_id, desc.action, desc.partition_id));

		Pipeline *pipeline = lookup.Resolve(desc.pipeline_id);
		if (pipeline == nullptr)
			YaapThrowInternalError("pg_yaap executor slot %u: unknown pipeline_id %u",
			                       worker_slot, desc.pipeline_id);

		ExecuteSinglePoppedTask(desc, pipeline, rt, scheduler, hooks);
	}
	queue.SetWorkerSleeping(worker_slot, false);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
