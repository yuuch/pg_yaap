/*
 * pipeline_worker_main.cpp
 */

extern "C" {
#include "postgres.h"
#include "access/parallel.h"
#include "access/xact.h"
#include "catalog/namespace.h"
#include "miscadmin.h"
#include "libpq/pqsignal.h"
#include "tcop/tcopprot.h"
#include "pgstat.h"  // IWYU pragma: keep
#include "portability/instr_time.h"
#include "postmaster/bgworker.h"
#include "storage/dsm.h"
#include "storage/ipc.h"  // IWYU pragma: keep
#include "storage/latch.h"
#include "storage/proc.h"  // IWYU pragma: keep
#include "storage/procarray.h"
#include "storage/shm_toc.h"
#include "storage/spin.h"
#include "utils/dsa.h"
#include "utils/elog.h"
#include "utils/guc.h"
#include "utils/memutils.h"
#include "utils/snapmgr.h"
#include "utils/inval.h"
#include "storage/sharedfileset.h"
}

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "core/memory.hpp"  // IWYU pragma: keep
#include "parallel/pipeline/dsm_control.hpp"
#include "parallel/pipeline/dsm_task_queue.hpp"
#include "parallel/pipeline/pipeline.hpp"
#include "parallel/pipeline/pipeline_descriptor.hpp"
#include "parallel/pipeline/pipeline_dsm_lookup.hpp"
#include "parallel/pipeline/execution_trace.hpp"
#include "parallel/pipeline/task.hpp"
#include "parallel/pipeline/task_scheduler.hpp"
#include "parallel/pipeline/types.hpp"
#include "parallel/pipeline/worker_error.hpp"

namespace pg_yaap {
namespace pipeline {

extern "C" PGDLLEXPORT void
pg_yaap_parallel_worker_main(dsm_segment *parallel_seg, shm_toc *parallel_toc);

extern "C" void
pg_yaap_proc_exit_release_jit_contexts(int code, Datum arg);

namespace {

static uint32 wait_event_extension = 0;
static inline bool
WorkerShutdownRequested(PipelineSharedControl *ctl)
{
	if (pg_atomic_read_u32(&ctl->shutdown_requested) != 0)
		return true;
	if (WorkerErrorPending(ctl))
		return true;
	return ctl->leader_pid != 0 && BackendPidGetProc(ctl->leader_pid) == nullptr;
}

static void
ReportWorkerFailure(PipelineSharedControl *ctl, const char *message)
{
	if (ctl == nullptr)
		return;

	ReportWorkerError(ctl, "%s", message != nullptr ? message : "(no message)");
	pg_atomic_write_u32(&ctl->shutdown_requested, 1u);
	PGPROC *leader = BackendPidGetProc(ctl->leader_pid);
	if (leader != nullptr)
		SetLatch(&leader->procLatch);
}

static void
ExecuteWorkerQueryAttached(dsm_segment *seg,
						   shm_toc *toc,
						   PipelineSharedControl *ctl,
						   void *dsa_buf,
						   void *queue_buf,
						   int32_t worker_index,
						   volatile bool *dsm_detached_out)
{
	dsa_area *dsa = dsa_attach_in_place(dsa_buf, seg);
	PGPROC *leader_proc = BackendPidGetProc(ctl->leader_pid);
	if (leader_proc == nullptr)
		ereport(ERROR, (errmsg("pg_yaap worker could not find leader process")));

	DsmTaskQueue *queue = DsmTaskQueue::AttachInPlace(queue_buf);
	SharedFileSetAttach(&ctl->spill_fileset, seg);

	Assert(worker_index >= 0);

	MemoryContext prev_mcxt = CurrentMemoryContext;
	MemoryContext worker_mcxt = AllocSetContextCreate(TopMemoryContext,
	                                                 "pg_yaap worker",
	                                                 ALLOCSET_DEFAULT_SIZES);
	MemoryContextSwitchTo(worker_mcxt);
	if (wait_event_extension == 0)
		wait_event_extension = WaitEventExtensionNew("pg_yaap worker");

	{
		WorkerTaskRuntime rt;
		rt.exec_ctx = ExecCtx{worker_mcxt, dsa, worker_index, ctl};
		rt.control = ctl;
		YaapTraceAttachProcess(ctl, dsa, worker_index, MyProcPid);
		YAAP_TRACE_INSTANT(YaapTraceEventType::WORKER_START,
		                   YaapTraceCategory::EXECUTION,
		                   YAAP_TRACE_INVALID_ID,
		                   YAAP_TRACE_INVALID_ID,
		                   0);
		PipelineDsmLookup<Pipeline> lookup(worker_mcxt);

		PgVector<std::unique_ptr<Pipeline>> owned_pipelines{
			PgMemoryContextAllocator<std::unique_ptr<Pipeline>>(worker_mcxt)};
		WorkerReconstructPipelines(ctl, rt.exec_ctx, owned_pipelines);
		for (auto &pipeline : owned_pipelines)
			lookup.Register(pipeline->id, pipeline.get());

		TaskScheduler scheduler(rt.exec_ctx, *queue, lookup);
		queue->EnableSleepTracking();

		/* A ready worker has a PGPROC and can resolve every pipeline. */
		auto *ready_array = static_cast<pg_atomic_uint32 *>(
			shm_toc_lookup(toc, PIPELINE_DSM_KEY_WORKER_READY, false));
		Assert(worker_index < ctl->num_workers);
		pg_atomic_write_membarrier_u32(&ready_array[worker_index], 1);
		SetLatch(&leader_proc->procLatch);

		for (;;)
		{
			ResetLatch(MyLatch);
			CHECK_FOR_INTERRUPTS();
			if (WorkerShutdownRequested(ctl))
				break;

			const bool advanced = scheduler.Advance();
			TaskDescriptor desc;
			if (!queue->TryPop(&desc))
			{
				/* If the bounded queue was full during the first Advance() and
				 * just drained before TryPop(), publish pending cursor tasks
				 * immediately instead of waiting for the Latch timeout. */
				if (advanced || scheduler.Advance())
					continue;
				queue->SetWorkerSleeping(static_cast<uint32_t>(worker_index), true);
				if (WorkerShutdownRequested(ctl))
				{
					queue->SetWorkerSleeping(static_cast<uint32_t>(worker_index), false);
					break;
				}
				if (queue->HasPendingTasks() || scheduler.Advance())
				{
					queue->SetWorkerSleeping(static_cast<uint32_t>(worker_index), false);
					continue;
				}
				int rc;
				{
					YaapTraceScoped idle_scope(YaapTraceEventType::WORKER_IDLE,
					                           YaapTraceCategory::SCHEDULER);
					rc = WaitLatch(MyLatch,
					               WL_LATCH_SET | WL_EXIT_ON_PM_DEATH | WL_TIMEOUT,
					               1000,
					               wait_event_extension);
				}
				queue->SetWorkerSleeping(static_cast<uint32_t>(worker_index), false);
				if (rc & WL_POSTMASTER_DEATH)
					break;
				if (WorkerShutdownRequested(ctl))
					break;
				continue;
			}
			if (WorkerShutdownRequested(ctl))
				break;

			YAAP_TRACE_INSTANT(YaapTraceEventType::TASK_DEQUEUE,
			                   YaapTraceCategory::SCHEDULER,
			                   desc.pipeline_id,
			                   desc.task_index,
			                   YaapTracePackTaskArg(desc.event_id, desc.kind, desc.partition_id));

			Pipeline *pipeline = lookup.Resolve(desc.pipeline_id);
			if (pipeline == nullptr)
			{
				ReportWorkerError(ctl, "pg_yaap worker %d: unknown pipeline_id %u",
					worker_index, desc.pipeline_id);
				break;
			}

			std::unique_ptr<Task> task;
			switch (static_cast<TaskKind>(desc.kind))
			{
				case TaskKind::RUN:
					task = std::make_unique<PipelineRunTask>(desc.event_id,
					                                        pipeline,
					                                        &rt,
					                                        desc.task_index,
					                                        static_cast<RunSubKind>(desc.sub_kind),
					                                        desc.stage_op);
					break;
				case TaskKind::COMBINE:
					task = std::make_unique<PipelineCombineTask>(desc.event_id,
					                                            pipeline,
					                                            &rt,
					                                            desc.task_index,
					                                            desc.partition_id);
					break;
				case TaskKind::FINALIZE:
					task = std::make_unique<PipelineFinalizeTask>(desc.event_id,
						pipeline, &rt, desc.task_index, desc.partition_id);
					break;
			}

			YaapTraceScope task_trace_scope = YaapTraceBegin(
				YaapTraceEventType::TASK_EXECUTE,
				YaapTraceCategory::EXECUTION,
				desc.pipeline_id,
				desc.task_index,
				YaapTracePackTaskArg(desc.event_id, desc.kind, desc.partition_id,
				                     YaapTraceTaskOutcome::OK));
			PG_TRY();
			{
				if (task->Execute() != TaskExecutionResult::TASK_FINISHED)
					ereport(ERROR, (errmsg("pg_yaap: whole pipeline task did not finish")));
				const YaapTraceTaskOutcome outcome = WorkerShutdownRequested(ctl)
					? YaapTraceTaskOutcome::CANCELLED
					: YaapTraceTaskOutcome::OK;
				YaapTraceEnd(&task_trace_scope,
				             YaapTracePackTaskArg(desc.event_id, desc.kind, desc.partition_id, outcome));
				CHECK_FOR_INTERRUPTS();
				if (!WorkerShutdownRequested(ctl))
					scheduler.CompleteTask(desc.event_id);
			}
			PG_CATCH();
			{
				ErrorData *edata = CopyErrorData();
				const YaapTraceTaskOutcome outcome = (edata->sqlerrcode == ERRCODE_QUERY_CANCELED)
					? YaapTraceTaskOutcome::CANCELLED
					: YaapTraceTaskOutcome::FAILED;
				YaapTraceEnd(&task_trace_scope,
				             YaapTracePackTaskArg(desc.event_id, desc.kind, desc.partition_id, outcome));
				ReportWorkerError(ctl,
					"worker=%d kind=%u pipeline=%u partition=%u: %s%s%s",
					worker_index, desc.kind, desc.pipeline_id, desc.partition_id,
					edata->message ? edata->message : "(no message)",
					edata->detail ? " | " : "",
					edata->detail ? edata->detail : "");
				FreeErrorData(edata);
				pg_atomic_write_u32(&ctl->shutdown_requested, 1u);
				PGPROC *leader = BackendPidGetProc(ctl->leader_pid);
				if (leader != nullptr)
					SetLatch(&leader->procLatch);
				PG_RE_THROW();
			}
			PG_END_TRY();
		}

		YAAP_TRACE_INSTANT(YaapTraceEventType::WORKER_EXIT,
		                   YaapTraceCategory::EXECUTION,
		                   YAAP_TRACE_INVALID_ID,
		                   YAAP_TRACE_INVALID_ID,
		                   0);
		YaapTraceDetachProcess(false);

		rt.per_pipeline.clear();
		owned_pipelines.clear();
	}

	pg_yaap_proc_exit_release_jit_contexts(0, (Datum) 0);
	MemoryContextSwitchTo(prev_mcxt);
	MemoryContextDelete(worker_mcxt);

	dsa_detach(dsa);
	if (dsm_detached_out != nullptr)
		*dsm_detached_out = true;
	dsm_detach(seg);

}

}  /* namespace */

/* Entry called by PostgreSQL after it restores the parallel transaction. */
extern "C" PGDLLEXPORT void
pg_yaap_parallel_worker_main(dsm_segment *parallel_seg, shm_toc *parallel_toc)
{
    (void) parallel_seg;
    dsm_handle handle = *static_cast<dsm_handle *>(shm_toc_lookup(parallel_toc, 0x59414150, false));
    dsm_segment *seg = dsm_attach(handle);
    if (seg == nullptr)
        ereport(ERROR, (errmsg("pg_yaap parallel worker could not attach runtime DSM")));
    dsm_pin_mapping(seg);
    shm_toc *toc = shm_toc_attach(PIPELINE_DSM_MAGIC, dsm_segment_address(seg));
    if (toc == nullptr)
        ereport(ERROR, (errmsg("pg_yaap parallel worker runtime DSM has invalid magic")));
    PipelineSharedControl *ctl = static_cast<PipelineSharedControl *>(shm_toc_lookup(toc, PIPELINE_DSM_KEY_CONTROL, false));
    void *dsa_buf = shm_toc_lookup(toc, PIPELINE_DSM_KEY_DSA, false);
    void *queue_buf = shm_toc_lookup(toc, PIPELINE_DSM_KEY_TASK_QUEUE, false);
    volatile bool detached = false;
    PG_TRY();
    {
        ExecuteWorkerQueryAttached(seg, toc, ctl, dsa_buf, queue_buf,
                                   ParallelWorkerNumber, &detached);
    }
    PG_CATCH();
    {
        ErrorData *edata = CopyErrorData();
        if (!detached)
            ReportWorkerFailure(ctl, edata->message);
        FreeErrorData(edata);
        pg_yaap_proc_exit_release_jit_contexts(1, (Datum) 0);
        PG_RE_THROW();
    }
    PG_END_TRY();
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
