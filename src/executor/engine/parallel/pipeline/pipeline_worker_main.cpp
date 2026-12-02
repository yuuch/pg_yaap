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
#include "parallel/pipeline/pipeline_worker_pool.hpp"
#include "parallel/pipeline/execution_trace.hpp"
#include "parallel/pipeline/task.hpp"
#include "parallel/pipeline/task_scheduler.hpp"
#include "parallel/pipeline/types.hpp"
#include "parallel/pipeline/worker_error.hpp"

namespace pg_yaap {
namespace pipeline {

extern "C" PGDLLEXPORT void
pg_yaap_pipeline_worker_main(Datum main_arg);

extern "C" PGDLLEXPORT void
pg_yaap_pool_worker_main(Datum main_arg);

extern "C" void
pg_yaap_proc_exit_release_jit_contexts(int code, Datum arg);

namespace {

static uint32 wait_event_extension = 0;
static uint32 pool_idle_wait_event_id = 0;

struct WorkerPoolExitCtx {
	YaapWorkerPoolShared *pool;
	uint32_t              slot_id;
	uint32_t              generation;
};

static WorkerPoolExitCtx g_pool_exit_ctx{nullptr, 0, 0};

static void
pg_yaap_pool_worker_shmem_exit(int /*code*/, Datum /*arg*/)
{
	YaapWorkerPoolShared *pool = g_pool_exit_ctx.pool;
	const uint32_t slot_id = g_pool_exit_ctx.slot_id;
	const uint32_t gen = g_pool_exit_ctx.generation;
	if (pool == nullptr || slot_id >= MAX_YAAP_POOL_SLOTS)
		return;

	pid_t notify_leader = 0;
	YaapWorkerPoolSlot &slot = pool->slots[slot_id];
	SpinLockAcquire(&pool->mutex);
	if (slot.generation == gen && slot.worker_pid == MyProcPid)
	{
		notify_leader = slot.leader_pid;
		pg_atomic_write_u32(&slot.state, YAAP_POOL_EMPTY);
		slot.db_oid = InvalidOid;
		slot.library_path[0] = '\0';
		slot.worker_pid = 0;
		slot.leader_pid = 0;
		slot.query_dsm_handle = DSM_HANDLE_INVALID;
		slot.query_worker_index = 0;
		slot.dispatch_epoch = 0;
		pg_atomic_write_u32(&slot.terminate_flag, 0);
	}
	SpinLockRelease(&pool->mutex);

	if (notify_leader > 0)
	{
		PGPROC *lp = BackendPidGetProc(notify_leader);
		if (lp != nullptr)
			SetLatch(&lp->procLatch);
	}
}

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

static PipelineSharedControl *volatile g_active_worker_ctl = nullptr;

static void
pg_yaap_active_query_worker_shmem_exit(int /*code*/, Datum /*arg*/)
{
	PipelineSharedControl *ctl = g_active_worker_ctl;
	g_active_worker_ctl = nullptr;
	if (ctl == nullptr)
		return;
	YAAP_TRACE_INSTANT(YaapTraceEventType::WORKER_EXIT,
	                   YaapTraceCategory::EXECUTION,
	                   YAAP_TRACE_INVALID_ID,
	                   YAAP_TRACE_INVALID_ID,
	                   1);
	YaapTraceDetachProcess(true);
	if (pg_atomic_read_u32(&ctl->shutdown_requested) == 0)
	{
		ReportWorkerError(ctl, "pg_yaap worker (pid %d) terminated unexpectedly",
		                  static_cast<int>(MyProcPid));
		pg_atomic_write_u32(&ctl->shutdown_requested, 1u);
		PGPROC *leader = BackendPidGetProc(ctl->leader_pid);
		if (leader != nullptr)
			SetLatch(&leader->procLatch);
	}
}

static void
ExecuteWorkerQueryAttached(dsm_segment *seg,
						   shm_toc *toc,
						   PipelineSharedControl *ctl,
						   void *dsa_buf,
						   void *queue_buf,
						   int32_t worker_index,
						   bool invalidate_syscache,
						   bool is_pooled,
						   volatile bool *dsm_detached_out)
{
	Oid saved_uid = InvalidOid;
	int saved_sec = 0;
	GetUserIdAndSecContext(&saved_uid, &saved_sec);
	const int guc_nestlevel = is_pooled ? NewGUCNestLevel() : 0;

	dsa_area *dsa = dsa_attach_in_place(dsa_buf, seg);
	g_active_worker_ctl = ctl;
	if (!DsaPointerIsValid(ctl->snapshot_root))
		ereport(ERROR, (errmsg("pg_yaap worker has no serialized leader snapshot")));
	Snapshot worker_snapshot = RestoreSnapshot(
		static_cast<char *>(dsa_get_address(dsa, ctl->snapshot_root)));
	PGPROC *leader_proc = BackendPidGetProc(ctl->leader_pid);
	if (leader_proc == nullptr)
		ereport(ERROR, (errmsg("pg_yaap worker could not find leader process for snapshot restore")));
	RestoreTransactionSnapshot(worker_snapshot, leader_proc);
	PushActiveSnapshot(worker_snapshot);
	if (invalidate_syscache)
		InvalidateSystemCaches();
	else
		AcceptInvalidationMessages();

	InitializingParallelWorker = true;
	if (DsaPointerIsValid(ctl->guc_state_root))
		RestoreGUCState(dsa_get_address(dsa, ctl->guc_state_root));
	SetUserIdAndSecContext(ctl->current_user_id, ctl->sec_context);
	SetTempNamespaceState(ctl->temp_namespace_id, ctl->temp_toast_namespace_id);
	InitializingParallelWorker = false;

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
		g_active_worker_ctl = nullptr;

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
	if (is_pooled)
		AtEOXact_GUC(false, guc_nestlevel);
	SetTempNamespaceState(InvalidOid, InvalidOid);
	SetUserIdAndSecContext(saved_uid, saved_sec);
	PopActiveSnapshot();
	CommitTransactionCommand();
}

}  /* namespace */

extern "C" PGDLLEXPORT void
pg_yaap_pipeline_worker_main(Datum main_arg)
{
	pqsignal(SIGTERM, die);
	BackgroundWorkerUnblockSignals();
	before_shmem_exit(pg_yaap_proc_exit_release_jit_contexts, (Datum) 0);
	dsm_handle handle = DatumGetUInt32(main_arg);
	dsm_segment *seg = dsm_attach(handle);
	if (seg == nullptr)
		ereport(ERROR,
				(errmsg("pg_yaap worker could not attach DSM segment 0x%08x",
						handle)));
	dsm_pin_mapping(seg);

	shm_toc *toc = shm_toc_attach(PIPELINE_DSM_MAGIC, dsm_segment_address(seg));
	if (toc == nullptr)
		ereport(ERROR,
				(errmsg("pg_yaap worker shm_toc_attach failed (bad magic in DSM 0x%08x)",
						handle)));

	PipelineSharedControl *ctl = static_cast<PipelineSharedControl *>(
		shm_toc_lookup(toc, PIPELINE_DSM_KEY_CONTROL, false));
	void *dsa_buf = shm_toc_lookup(toc, PIPELINE_DSM_KEY_DSA, false);
	void *queue_buf = shm_toc_lookup(toc, PIPELINE_DSM_KEY_TASK_QUEUE, false);

	if (ctl->magic != PIPELINE_DSM_MAGIC)
		ereport(ERROR,
				(errmsg("pg_yaap worker attached to DSM with bad magic 0x%08x",
						ctl->magic)));

	const Oid authenticated_user_id = ctl->authenticated_user_id;
	volatile bool dsm_detached = false;

	PG_TRY();
	{
		InitializingParallelWorker = true;
		/* Mirror PG parallel.c: establish user/role identity before InitPostgres
		 * so InitializeSessionUserId does not overwrite session authorization,
		 * and keep InitializingParallelWorker set while restoring GUC state. */
		SetAuthenticatedUserId(ctl->authenticated_user_id);
		SetSessionAuthorization(ctl->session_user_id, ctl->session_user_is_superuser);
		SetCurrentRoleId(ctl->outer_user_id, ctl->role_is_superuser);
		BackgroundWorkerInitializeConnectionByOid(
			ctl->db_oid,
			ctl->authenticated_user_id,
			BGWORKER_BYPASS_ALLOWCONN | BGWORKER_BYPASS_ROLELOGINCHECK);
		before_shmem_exit(pg_yaap_active_query_worker_shmem_exit, (Datum) 0);
		StartTransactionCommand();
		int32_t worker_index = -1;
		std::memcpy(&worker_index, MyBgworkerEntry->bgw_extra, sizeof(int32_t));
		ExecuteWorkerQueryAttached(seg,
								   toc,
								   ctl,
								   dsa_buf,
								   queue_buf,
								   worker_index,
								   true,
								   false,
								   &dsm_detached);
	}
	PG_CATCH();
	{
		InitializingParallelWorker = false;
		g_active_worker_ctl = nullptr;
		ErrorData *edata = CopyErrorData();
		if (!dsm_detached)
		{
			YAAP_TRACE_INSTANT(YaapTraceEventType::WORKER_EXIT,
			                   YaapTraceCategory::EXECUTION,
			                   YAAP_TRACE_INVALID_ID,
			                   YAAP_TRACE_INVALID_ID,
			                   1);
			YaapTraceDetachProcess(true);
			ReportWorkerFailure(ctl, edata->message);
		}
		FreeErrorData(edata);
		FlushErrorState();
		SetUserIdAndSecContext(authenticated_user_id, 0);
		/* Drain the YAAP registry while its ResourceOwner is still alive.
		 * Abort frees registered contexts without removing YAAP pointers;
		 * letting the exit callback see them would double-release LLVM. */
		pg_yaap_proc_exit_release_jit_contexts(1, (Datum) 0);
		AbortCurrentTransaction();
		proc_exit(1);
	}
	PG_END_TRY();
}

extern "C" PGDLLEXPORT void
pg_yaap_pool_worker_main(Datum main_arg)
{
	pqsignal(SIGTERM, die);
	BackgroundWorkerUnblockSignals();
	before_shmem_exit(pg_yaap_proc_exit_release_jit_contexts, (Datum) 0);

	const uint32_t slot_id = DatumGetUInt32(main_arg);
	if (slot_id >= MAX_YAAP_POOL_SLOTS)
		return;

	YaapWorkerPoolShared *pool = GetYaapWorkerPoolShared();
	if (pool == nullptr)
		return;

	YaapWorkerPoolSlot &slot = pool->slots[slot_id];
	uint32_t my_gen = 0;
	Oid db_oid = InvalidOid;
	bool slot_valid = false;
	pid_t initial_notify = 0;

	SpinLockAcquire(&pool->mutex);
	if (pg_atomic_read_u32(&slot.state) == YAAP_POOL_STARTING &&
		slot.db_oid != InvalidOid &&
		pg_atomic_read_u32(&slot.terminate_flag) == 0)
	{
		my_gen = slot.generation;
		db_oid = slot.db_oid;
		initial_notify = slot.leader_pid;
		slot.worker_pid = MyProcPid;
		g_pool_exit_ctx.pool = pool;
		g_pool_exit_ctx.slot_id = slot_id;
		g_pool_exit_ctx.generation = my_gen;
		slot_valid = true;
	}
	SpinLockRelease(&pool->mutex);

	if (!slot_valid)
		return;

	before_shmem_exit(pg_yaap_pool_worker_shmem_exit, (Datum) 0);

	PG_TRY();
	{
		BackgroundWorkerInitializeConnectionByOid(db_oid, InvalidOid, 0);
		before_shmem_exit(pg_yaap_active_query_worker_shmem_exit, (Datum) 0);
		if (pool_idle_wait_event_id == 0)
			pool_idle_wait_event_id = WaitEventExtensionNew("pg_yaap pool idle");
	}
	PG_CATCH();
	{
		ErrorData *edata = CopyErrorData();
		FreeErrorData(edata);
		FlushErrorState();
		if (initial_notify > 0)
		{
			PGPROC *lp = BackendPidGetProc(initial_notify);
			if (lp != nullptr)
				SetLatch(&lp->procLatch);
		}
		pg_yaap_proc_exit_release_jit_contexts(1, (Datum) 0);
		proc_exit(1);
	}
	PG_END_TRY();

	bool caches_warmed = false;
	for (;;)
	{
		if (ProcDiePending)
			break;
		ResetLatch(MyLatch);

		dsm_handle query_handle = DSM_HANDLE_INVALID;
		int32_t query_worker_index = 0;
		uint64_t query_epoch = 0;
		pid_t notify_leader = 0;
		bool should_run = false;
		bool should_exit = false;

		SpinLockAcquire(&pool->mutex);
		const uint32_t st = pg_atomic_read_u32(&slot.state);
		if (slot.generation != my_gen ||
			pg_atomic_read_u32(&slot.terminate_flag) != 0)
		{
			should_exit = true;
		}
		else if (st == YAAP_POOL_STARTING || st == YAAP_POOL_ASSIGNED)
		{
			query_handle = slot.query_dsm_handle;
			query_worker_index = slot.query_worker_index;
			query_epoch = slot.dispatch_epoch;
			notify_leader = slot.leader_pid;
			pg_atomic_write_u32(&slot.state, YAAP_POOL_RUNNING);
			should_run = true;
		}
		SpinLockRelease(&pool->mutex);

		if (should_exit || ProcDiePending)
			break;

		if (!should_run)
		{
			const int rc = WaitLatch(MyLatch,
									 WL_LATCH_SET | WL_EXIT_ON_PM_DEATH | WL_TIMEOUT,
									 1000,
									 pool_idle_wait_event_id);
			if (rc & WL_POSTMASTER_DEATH)
				break;
			if (ProcDiePending)
				break;
			continue;
		}

		if (query_handle == DSM_HANDLE_INVALID)
		{
			SpinLockAcquire(&pool->mutex);
			if (slot.generation == my_gen)
			{
				pg_atomic_write_u64(&slot.done_epoch, query_epoch);
				pg_write_barrier();
				pg_atomic_write_u32(&slot.state, YAAP_POOL_IDLE);
			}
			SpinLockRelease(&pool->mutex);
			if (notify_leader > 0)
			{
				PGPROC *lp = BackendPidGetProc(notify_leader);
				if (lp != nullptr)
					SetLatch(&lp->procLatch);
			}
			continue;
		}

		PipelineSharedControl *volatile active_ctl = nullptr;
		volatile bool dsm_detached = false;
		PG_TRY();
		{
			StartTransactionCommand();
			dsm_segment *seg = dsm_attach(query_handle);
			if (seg == nullptr)
				ereport(ERROR,
						(errmsg("pg_yaap pool worker could not attach DSM segment 0x%08x",
								query_handle)));

			shm_toc *toc = shm_toc_attach(PIPELINE_DSM_MAGIC, dsm_segment_address(seg));
			if (toc == nullptr)
				ereport(ERROR,
						(errmsg("pg_yaap pool worker shm_toc_attach failed (0x%08x)",
								query_handle)));

			PipelineSharedControl *ctl = static_cast<PipelineSharedControl *>(
				shm_toc_lookup(toc, PIPELINE_DSM_KEY_CONTROL, false));
			void *dsa_buf = shm_toc_lookup(toc, PIPELINE_DSM_KEY_DSA, false);
			void *queue_buf = shm_toc_lookup(toc, PIPELINE_DSM_KEY_TASK_QUEUE, false);
			if (ctl == nullptr || ctl->magic != PIPELINE_DSM_MAGIC)
				ereport(ERROR,
						(errmsg("pg_yaap pool worker invalid DSM control magic")));

			active_ctl = ctl;
			ExecuteWorkerQueryAttached(seg,
									   toc,
									   ctl,
									   dsa_buf,
									   queue_buf,
									   query_worker_index,
									   !caches_warmed,
									   true,
									   &dsm_detached);
			caches_warmed = true;
			active_ctl = nullptr;
			MemoryContextSwitchTo(TopMemoryContext);
		}
		PG_CATCH();
		{
			InitializingParallelWorker = false;
			g_active_worker_ctl = nullptr;
			ErrorData *edata = CopyErrorData();
			if (!dsm_detached)
			{
				YAAP_TRACE_INSTANT(YaapTraceEventType::WORKER_EXIT,
								   YaapTraceCategory::EXECUTION,
								   YAAP_TRACE_INVALID_ID,
								   YAAP_TRACE_INVALID_ID,
								   1);
				YaapTraceDetachProcess(true);
				ReportWorkerFailure(active_ctl, edata->message);
			}
			FreeErrorData(edata);
			FlushErrorState();
			pg_yaap_proc_exit_release_jit_contexts(1, (Datum) 0);
			AbortCurrentTransaction();
			proc_exit(1);
		}
		PG_END_TRY();

		SpinLockAcquire(&pool->mutex);
		if (slot.generation == my_gen)
		{
			pg_atomic_write_u64(&slot.done_epoch, query_epoch);
			pg_write_barrier();
			pg_atomic_write_u32(&slot.state, YAAP_POOL_IDLE);
		}
		SpinLockRelease(&pool->mutex);

		if (notify_leader > 0)
		{
			PGPROC *lp = BackendPidGetProc(notify_leader);
			if (lp != nullptr)
				SetLatch(&lp->procLatch);
		}
	}
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
