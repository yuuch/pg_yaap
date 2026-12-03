extern "C" {
#include "postgres.h"
#include "catalog/namespace.h"
#include "miscadmin.h"
#include "pgstat.h"
#include "portability/instr_time.h"
#include "postmaster/bgworker.h"
#include "storage/dsm.h"
#include "storage/ipc.h"
#include "storage/latch.h"
#include "storage/proc.h"
#include "storage/procarray.h"
#include "storage/shm_toc.h"
#include "utils/dsa.h"
#include "utils/elog.h"
#include "utils/guc.h"
#include "utils/memutils.h"
#include "utils/snapmgr.h"
#include "utils/timestamp.h"
#include "utils/wait_event.h"
}

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "optimizer_registry.hpp"

#include "parallel/pipeline/dsm_control.hpp"
#include "parallel/pipeline/dsm_task_queue.hpp"
#include "parallel/pipeline/meta_pipeline.hpp"
#include "parallel/pipeline/physical_operator.hpp"
#include "parallel/pipeline/pipeline.hpp"
#include "parallel/pipeline/pipeline_descriptor.hpp"
#include "parallel/pipeline/pipeline_dsm_lookup.hpp"
#include "parallel/pipeline/pipeline_leader.hpp"
#include "parallel/pipeline/pipeline_worker_pool.hpp"
#include "parallel/pipeline/execution_trace.hpp"
#include "parallel/pipeline/query_state.hpp"
#include "parallel/pipeline/runtime_dsm.hpp"
#include "parallel/pipeline/task.hpp"
#include "parallel/pipeline/task_scheduler.hpp"
#include "parallel/pipeline/types.hpp"
#include "parallel/pipeline/worker_error.hpp"

extern "C" {
extern int pg_yaap_parallel_max_workers;
extern bool pg_yaap_leader_participation;
extern bool pg_yaap_worker_pool_enabled;
extern bool pg_yaap_trace_hooks;
extern char pg_yaap_bgworker_library_path[];
extern bool pg_yaap_trace_execution_path;
extern void pg_yaap_proc_exit_release_jit_contexts(int code, Datum arg);
}

namespace pg_yaap {
namespace pipeline {

namespace {

struct LeaderCleanupState {
	PipelineSharedControl *control = nullptr;
	PgVector<BackgroundWorkerHandle *> *handles = nullptr;
	YaapWorkerPoolShared *pool = nullptr;
	std::vector<YaapPoolWorkerLease> *leases = nullptr;
	uint32 wait_event_id = 0;
	PgYaapQueryState *state = nullptr;
};

static void
WakeStartedWorkers(const PgVector<BackgroundWorkerHandle *> &handles)
{
	for (BackgroundWorkerHandle *handle : handles)
	{
		if (handle == nullptr)
			continue;

		pid_t pid = 0;
		if (GetBackgroundWorkerPid(handle, &pid) != BGWH_STARTED)
			continue;

		PGPROC *proc = BackendPidGetProc(pid);
		if (proc != nullptr)
			SetLatch(&proc->procLatch);
	}
}

static bool
WaitForBackgroundWorkerShutdownTimed(BackgroundWorkerHandle *handle, long timeout_ms)
{
	long waited_ms = 0;
	while (waited_ms < timeout_ms)
	{
		pid_t pid = 0;
		BgwHandleStatus status = GetBackgroundWorkerPid(handle, &pid);
		if (status == BGWH_STOPPED || status == BGWH_POSTMASTER_DIED)
			return true;

		const long step_ms = 10;
		int rc = WaitLatch(MyLatch,
					   WL_LATCH_SET | WL_POSTMASTER_DEATH | WL_TIMEOUT,
					   step_ms,
					   WAIT_EVENT_BGWORKER_SHUTDOWN);
		ResetLatch(MyLatch);
		if (rc & WL_POSTMASTER_DEATH)
			return true;
		waited_ms += step_ms;
	}
	return false;
}

static void
DetectUnexpectedWorkerExit(PipelineSharedControl *control,
							 const PgVector<BackgroundWorkerHandle *> &handles)
{
	if (control == nullptr || WorkerErrorPending(control))
		return;
	for (size_t i = 0; i < handles.size(); ++i)
	{
		BackgroundWorkerHandle *handle = handles[i];
		if (handle == nullptr)
			continue;
		pid_t pid = 0;
		const BgwHandleStatus status = GetBackgroundWorkerPid(handle, &pid);
		if (status != BGWH_STOPPED && status != BGWH_POSTMASTER_DIED)
			continue;
		ReportWorkerError(control,
			"pg_yaap worker %zu (pid %d) exited unexpectedly",
			i, static_cast<int>(pid));
		return;
	}
}

static void
DetectUnexpectedPooledWorkerExit(PipelineSharedControl *control,
								 YaapWorkerPoolShared *pool,
								 const std::vector<YaapPoolWorkerLease> &leases)
{
	if (control == nullptr || pool == nullptr || WorkerErrorPending(control))
		return;
	if (pg_atomic_read_u32(&control->events_remaining) == 0)
		return;
	for (size_t i = 0; i < leases.size(); ++i)
	{
		if (IsPooledWorkerSlotLive(pool, leases[i]))
			continue;
		ReportWorkerError(control,
			"pg_yaap pooled worker %zu (slot %u, pid %d) exited unexpectedly",
			i, leases[i].slot_id, static_cast<int>(leases[i].pid));
		return;
	}
}

static void
SignalShutdownAndWait(const LeaderCleanupState &cleanup,
					  bool terminate_workers = false)
{
	if (cleanup.control != nullptr)
		pg_atomic_write_u32(&cleanup.control->shutdown_requested, 1u);

	if (cleanup.pool != nullptr && cleanup.leases != nullptr && !cleanup.leases->empty())
	{
		WaitPooledWorkersDone(cleanup.pool, *cleanup.leases, terminate_workers,
							  cleanup.wait_event_id);
	}
	else if (cleanup.handles != nullptr)
	{
		WakeStartedWorkers(*cleanup.handles);
		if (terminate_workers)
		{
			for (BackgroundWorkerHandle *handle : *cleanup.handles)
			{
				if (handle != nullptr)
					(void) WaitForBackgroundWorkerShutdownTimed(handle, 250);
			}
			for (BackgroundWorkerHandle *handle : *cleanup.handles)
			{
				if (handle != nullptr)
				{
					pid_t pid = 0;
					BgwHandleStatus status = GetBackgroundWorkerPid(handle, &pid);
					if (status == BGWH_STARTED)
						TerminateBackgroundWorker(handle);
				}
			}
		}
		for (BackgroundWorkerHandle *handle : *cleanup.handles)
		{
			if (handle == nullptr)
				continue;
			WaitForBackgroundWorkerShutdown(handle);
		}
	}

	/* Invariant: DSA stays mapped after this returns. The success path drains
	 * the global TDC via OutputSink::EmitGlobalTdcToDest after worker join,
	 * which dereferences DSA-resident schema/layout/payload. Destruction is
	 * the caller's responsibility (see ShutdownAndDestroy below). */
}

static void
ShutdownAndDestroy(const LeaderCleanupState &cleanup,
				   bool terminate_workers = false)
{
	SignalShutdownAndWait(cleanup, terminate_workers);
	YaapTraceCollectAndExport(cleanup.control,
		cleanup.state ? cleanup.state->runtime_dsa : nullptr, false);
	if (cleanup.state != nullptr)
		DestroyRuntimeDsm(cleanup.state);
}

static void
DestroyLeaderMemoryContext(MemoryContext old_mcxt, MemoryContext leader_mcxt)
{
	MemoryContextSwitchTo(old_mcxt);
	if (leader_mcxt != nullptr)
		MemoryContextDelete(leader_mcxt);
}

/*
 * Bug L: stack-local C++ containers in PgYaapPipelineRun hold storage
 * palloc'd in leader_mcxt; their destructors call pfree(), which reads the
 * owning context from the chunk header (mcxt.c:1619). If leader_mcxt has
 * already been MemoryContextDelete'd, that lookup hits freed memory and
 * corrupts the parent context's freelist → next AllocSetAlloc SEGVs at
 * aset.c:1060. The guard ties teardown to scope-exit so it runs AFTER
 * containers declared later in the same scope are destroyed.
 *
 * PG_CATCH path: PG_RE_THROW longjmps over destructors, so PG_CATCH must
 * call DestroyLeaderMemoryContext explicitly and Disarm() the guard.
 */
class LeaderMemoryContextGuard
{
public:
	LeaderMemoryContextGuard(MemoryContext old_mcxt, MemoryContext leader_mcxt)
		: old_mcxt_(old_mcxt), leader_mcxt_(leader_mcxt) {}

	~LeaderMemoryContextGuard()
	{
		if (armed_)
			DestroyLeaderMemoryContext(old_mcxt_, leader_mcxt_);
	}

	void Disarm() noexcept { armed_ = false; }

	LeaderMemoryContextGuard(const LeaderMemoryContextGuard &) = delete;
	LeaderMemoryContextGuard &operator=(const LeaderMemoryContextGuard &) = delete;

private:
	MemoryContext old_mcxt_;
	MemoryContext leader_mcxt_;
	bool armed_ = true;
};

static bool
FailEarly(const char **failure_reason,
		  const char *reason,
		  const LeaderCleanupState &cleanup,
		  PgYaapQueryState *state)
{
	if (failure_reason != nullptr)
	{
		/* A worker's diagnostic may live in the DSM we are about to unmap.
		 * Return a copy that also outlives the leader's local context. */
		*failure_reason = MemoryContextStrdup(state->context, reason);
	}
	if (state != nullptr)
	{
		state->parallel_plan = nullptr;
		state->parallel_scheduler = nullptr;
	}
	ShutdownAndDestroy(cleanup);
	return false;
}

static void
ReleaseOperatorsAtQueryEnd(ExecCtx &ctx, MetaPipelineBundle &bundle)
{
	std::vector<PhysicalOperator *> seen;
	auto visit = [&](PhysicalOperator *op) {
		if (op == nullptr)
			return;
		if (std::find(seen.begin(), seen.end(), op) == seen.end())
		{
			seen.push_back(op);
			op->ReleaseAtQueryEnd(ctx);
		}
	};
	for (auto &pipeline_uptr : bundle.pipelines)
	{
		for (PhysicalOperator *op : pipeline_uptr->ops)
			visit(op);
		visit(pipeline_uptr->source);
		visit(pipeline_uptr->sink);
	}
}

static void
RaiseWorkerFailure(PipelineSharedControl *control,
			   const PgVector<BackgroundWorkerHandle *> &handles,
			   PgYaapQueryState *state)
{
	/*
	 * Snapshot the worker error message into stack memory before throwing.
	 * After ereport(ERROR), the surrounding PG_CATCH (in PgYaapPipelineRun)
	 * will run SignalShutdownAndWait → DestroyRuntimeDsm, which detaches the
	 * DSM segment that backs `control->worker_error_msg`. We must NOT do
	 * cleanup here ourselves: doing so would leave the PG_CATCH path with
	 * a stale `cleanup.control` pointing into an unmapped DSM segment and
	 * SIGSEGV on the second `pg_atomic_write_u32(&control->shutdown_requested,...)`.
	 *
	 * Sole responsibility for cleanup belongs to PG_CATCH. We only ereport.
	 *
	 * Unused parameters (handles, state) are retained for caller-site
	 * symmetry and to make the cleanup-ownership contract obvious at the
	 * call site (line ~608).
	 */
	(void) handles;
	(void) state;

	char errmsg_buf[PIPELINE_WORKER_ERROR_MSG_LEN];
	const char *message = WorkerErrorMessage(control);
	/* A reporter may have died while owning WRITING. Never read its partial
	 * buffer, and do not wait forever for a READY it can no longer publish. */
	std::snprintf(errmsg_buf, sizeof(errmsg_buf), "%s",
		message != nullptr ? message : "worker failed while publishing its diagnostic");

	ereport(ERROR,
			(errcode(ERRCODE_INTERNAL_ERROR),
			 errmsg("pg_yaap worker reported failure: %s",
					errmsg_buf[0] != '\0' ? errmsg_buf : "(no message)")));
}

}  /* namespace */

bool
PgYaapPipelineRun(QueryDesc *queryDesc,
					PgYaapQueryState *state,
					const char **failure_reason)
{
	static uint32 wait_event_id = 0;

	if (failure_reason != nullptr)
		*failure_reason = nullptr;

	if (queryDesc == nullptr)
	{
		if (failure_reason != nullptr)
			*failure_reason = "pg_yaap: QueryDesc is null";
		return false;
	}
	if (state == nullptr)
	{
		if (failure_reason != nullptr)
			*failure_reason = "pg_yaap: query state is null";
		return false;
	}
	if (state->parallel_plan == nullptr)
	{
		if (failure_reason != nullptr)
			*failure_reason = "pg_yaap: parallel_plan is null";
		return false;
	}

	MemoryContext old_mcxt = CurrentMemoryContext;
	std::vector<YaapPoolWorkerLease> pool_leases;
	MemoryContext leader_mcxt = AllocSetContextCreate(CurrentMemoryContext,
									 "pg_yaap leader",
									 ALLOCSET_DEFAULT_SIZES);
	MemoryContextSwitchTo(leader_mcxt);

	LeaderMemoryContextGuard mcxt_guard{old_mcxt, leader_mcxt};

	LeaderCleanupState cleanup{};
	cleanup.state = state;
	cleanup.leases = &pool_leases;

	auto *root = static_cast<PhysicalOperator *>(state->parallel_plan);
	state->parallel_plan = nullptr;

	std::unique_ptr<MetaPipelineBundle> bundle;
	PipelineSharedControl *control = nullptr;
	DsmTaskQueue *queue = nullptr;
	dsa_area *dsa = nullptr;
	shm_toc *toc = nullptr;
	PgVector<BackgroundWorkerHandle *> handles{
		PgMemoryContextAllocator<BackgroundWorkerHandle *>(leader_mcxt)};
	PgVector<pid_t> registered_pids{
		PgMemoryContextAllocator<pid_t>(leader_mcxt)};

	cleanup.handles = &handles;
	volatile bool leader_snapshot_pushed = false;

	bool success = false;
	PG_TRY();
	{
		/* Return from the lambda, then restore PG exception stacks at END_TRY. */
		success = [&]() -> bool {
		if (wait_event_id == 0)
			wait_event_id = WaitEventExtensionNew("pg_yaap leader");
		cleanup.wait_event_id = wait_event_id;

		if (pg_yaap_trace_execution_path)
			elog(LOG, "pg_yaap pipeline leader: before MetaPipeline::Build");
		bundle = MetaPipeline::Build(std::unique_ptr<PhysicalOperator>(root));
		root = nullptr;
		if (bundle == nullptr)
		{
			return FailEarly(failure_reason, "pg_yaap: MetaPipeline::Build returned null", cleanup, state);
		}
		if (bundle->pipelines.empty())
		{
			return FailEarly(failure_reason, "pg_yaap: BuildPipelines produced no pipelines", cleanup, state);
		}

		for (size_t i = 0; i < bundle->pipelines.size(); ++i)
			Assert(bundle->pipelines[i]->id == static_cast<PipelineId>(i));
		if (pg_yaap_trace_execution_path)
			elog(LOG, "pg_yaap pipeline leader: built pipelines=%zu", bundle->pipelines.size());

		const int bgworker_count = pg_yaap_parallel_max_workers;
		if (bgworker_count <= 0)
		{
			return FailEarly(failure_reason, "pg_yaap: pg_yaap.parallel_max_workers must be >= 1", cleanup, state);
		}
		if (state->runtime_dsm == nullptr || state->runtime_dsa == nullptr)
		{
			const char *err = nullptr;
			if (!CreateRuntimeDsm(state, &err))
			{
				return FailEarly(failure_reason, err != nullptr ? err : "pg_yaap: runtime DSM creation failed", cleanup, state);
			}
		}

		toc = shm_toc_attach(PIPELINE_DSM_MAGIC,
						  dsm_segment_address(state->runtime_dsm));
		if (toc == nullptr)
		{
			return FailEarly(failure_reason, "pg_yaap: failed to attach runtime shm_toc", cleanup, state);
		}

		control = static_cast<PipelineSharedControl *>(
			shm_toc_lookup(toc, PIPELINE_DSM_KEY_CONTROL, false));
		void *queue_buf = shm_toc_lookup(toc, PIPELINE_DSM_KEY_TASK_QUEUE, false);
		dsa = state->runtime_dsa;
		queue = DsmTaskQueue::AttachInPlace(queue_buf);

		cleanup.control = control;

		Assert(control != nullptr);
		Assert(dsa != nullptr);
		Assert(queue != nullptr);
		Assert(control->magic == PIPELINE_DSM_MAGIC);
		Assert(control->leader_pid == MyProcPid);
		OptimizerPlanBundle *opt_bundle =
			(queryDesc != nullptr && queryDesc->plannedstmt != nullptr)
				? LookupOptimizerPlanBundle(queryDesc->plannedstmt)
				: nullptr;
		const bool force_leader_only = (opt_bundle != nullptr && opt_bundle->requires_leader_only);
		control->num_workers = force_leader_only ? 1 : bgworker_count;
		control->authenticated_user_id = GetAuthenticatedUserId();
		control->session_user_id = GetSessionUserId();
		control->outer_user_id = GetCurrentRoleId();
		GetUserIdAndSecContext(&control->current_user_id, &control->sec_context);
		control->session_user_is_superuser = GetSessionUserIsSuperuser();
		control->role_is_superuser = current_role_is_superuser;
		GetTempNamespaceState(&control->temp_namespace_id, &control->temp_toast_namespace_id);

		const Size guc_len = EstimateGUCStateSpace();
		control->guc_state_root = (guc_len > 0) ? dsa_allocate(dsa, guc_len) : InvalidDsaPointer;
		if (DsaPointerIsValid(control->guc_state_root))
		{
			SerializeGUCState(guc_len,
				static_cast<char *>(dsa_get_address(dsa, control->guc_state_root)));
		}

		Snapshot leader_snapshot = queryDesc != nullptr ? queryDesc->snapshot : nullptr;
		if (leader_snapshot == nullptr)
			return FailEarly(failure_reason, "pg_yaap: query has no snapshot to share with workers", cleanup, state);
		Size snapshot_size = EstimateSnapshotSpace(leader_snapshot);
		control->snapshot_root = dsa_allocate(dsa, snapshot_size);
		SerializeSnapshot(leader_snapshot,
			static_cast<char *>(dsa_get_address(dsa, control->snapshot_root)));

		control->pipelines_root = LeaderSerializePipelines(*bundle, dsa);
		control->num_pipelines = static_cast<int32>(bundle->pipelines.size());
		if (pg_yaap_trace_execution_path)
			elog(LOG, "pg_yaap pipeline leader: serialized pipelines root=%llu count=%d",
				 static_cast<unsigned long long>(control->pipelines_root),
				 control->num_pipelines);

		ExecCtx leader_ctx{leader_mcxt, dsa, LEADER_WORKER_INDEX, control};
		TaskScheduler::BuildEvents(*bundle, leader_ctx);
		pg_atomic_write_u32(&control->trace_execution_path,
							 pg_yaap_trace_execution_path ? 1u : 0u);
		YaapTraceInitQuery(control, dsa, static_cast<uint32_t>(control->num_workers));
		YaapTraceScope query_trace_scope = YaapTraceBegin(
			YaapTraceEventType::QUERY_EXECUTE, YaapTraceCategory::EXECUTION);

		/* Shared payload publication happens during descriptor serialization;
		 * there is no separate leader pre-bind virtual in the current operator
		 * base. */

		const int target_bgworkers = force_leader_only
			? 0
			: (pg_yaap_leader_participation ? std::max(0, bgworker_count - 1) : bgworker_count);
		const bool use_worker_pool = pg_yaap_worker_pool_enabled;
		YaapWorkerPoolShared *worker_pool = use_worker_pool ? GetYaapWorkerPoolShared() : nullptr;
		const char *lib_path = (pg_yaap_bgworker_library_path[0] != '\0')
			? pg_yaap_bgworker_library_path
			: "pg_yaap";

		auto *ready_array = static_cast<pg_atomic_uint32 *>(
			shm_toc_lookup(toc, PIPELINE_DSM_KEY_WORKER_READY, false));
		Assert(ready_array != nullptr);

		if (target_bgworkers > 0 && use_worker_pool && worker_pool != nullptr)
		{
			cleanup.pool = worker_pool;
			AcquirePooledWorkers(MyDatabaseId,
								 lib_path,
								 target_bgworkers,
								 dsm_segment_handle(state->runtime_dsm),
								 MyProcPid,
								 pool_leases);
			if (pool_leases.empty() && !pg_yaap_leader_participation)
				return FailEarly(failure_reason, "pg_yaap: no pipeline worker slots available", cleanup, state);

			registered_pids.assign(pool_leases.size(), 0);
			for (size_t i = 0; i < pool_leases.size(); ++i)
			{
				YaapPoolWorkerLease &lease = pool_leases[i];
				if (lease.from_spawn)
				{
					pid_t worker_pid = 0;
					BgwHandleStatus status = WaitForBackgroundWorkerStartup(lease.handle, &worker_pid);
					if (status != BGWH_STARTED)
					{
						const char *reason = (status == BGWH_POSTMASTER_DIED)
							? "pg_yaap: postmaster died while starting pooled pipeline worker"
							: "pg_yaap: pooled pipeline worker exited before startup completed";
						return FailEarly(failure_reason, reason, cleanup, state);
					}
					lease.pid = worker_pid;
				}

				const int32_t widx = lease.worker_index;
				while (pg_atomic_read_membarrier_u32(&ready_array[widx]) == 0)
				{
					ResetLatch(MyLatch);
					CHECK_FOR_INTERRUPTS();

					if (!IsPooledWorkerSlotLive(worker_pool, lease))
					{
						const char *message = WorkerErrorMessage(control);
						if (message != nullptr && message[0] != '\0')
							return FailEarly(failure_reason, message, cleanup, state);
						return FailEarly(failure_reason, "pg_yaap: pooled pipeline worker exited before reporting ready", cleanup, state);
					}

					if (pg_atomic_read_membarrier_u32(&ready_array[widx]) != 0)
						break;

					int rc;
					{
						YaapTraceScoped wait_scope(
							YaapTraceEventType::LEADER_WAIT,
							YaapTraceCategory::SCHEDULER,
							YAAP_TRACE_INVALID_ID,
							YAAP_TRACE_INVALID_ID,
							static_cast<uint64_t>(YaapTraceLeaderWaitKind::WORKER_READY));
						rc = WaitLatch(MyLatch,
									   WL_LATCH_SET | WL_EXIT_ON_PM_DEATH | WL_TIMEOUT,
									   1000,
									   wait_event_id);
					}
					if (rc & WL_POSTMASTER_DEATH)
						return FailEarly(failure_reason, "pg_yaap: postmaster died while waiting for pooled worker ready", cleanup, state);
				}

				if (lease.pid <= 0 && lease.slot_id < MAX_YAAP_POOL_SLOTS)
					lease.pid = worker_pool->slots[lease.slot_id].worker_pid;

				PGPROC *proc = BackendPidGetProc(lease.pid);
				if (proc == nullptr)
					return FailEarly(failure_reason, "pg_yaap: BackendPidGetProc returned null after pooled worker ready", cleanup, state);

				registered_pids[static_cast<size_t>(widx)] = lease.pid;
			}
		}
		else
		{
			handles.reserve(static_cast<size_t>(target_bgworkers));
			for (int worker_index = 0; worker_index < target_bgworkers; ++worker_index)
			{
				BackgroundWorker bgw{};
				BackgroundWorkerHandle *handle = nullptr;

				bgw.bgw_flags = BGWORKER_SHMEM_ACCESS |
							BGWORKER_BACKEND_DATABASE_CONNECTION;
				bgw.bgw_start_time = BgWorkerStart_RecoveryFinished;
				bgw.bgw_restart_time = BGW_NEVER_RESTART;
				std::snprintf(bgw.bgw_library_name,
						  MAXPGPATH,
						  "%s",
						  lib_path);
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: launching worker with library=%s", bgw.bgw_library_name);
				std::snprintf(bgw.bgw_function_name, BGW_MAXLEN,
						  "pg_yaap_pipeline_worker_main");
				std::snprintf(bgw.bgw_name, BGW_MAXLEN,
						  "pg_yaap worker %d", worker_index);
				std::snprintf(bgw.bgw_type, BGW_MAXLEN, "pg_yaap worker");
				bgw.bgw_main_arg = UInt32GetDatum(dsm_segment_handle(state->runtime_dsm));
				bgw.bgw_notify_pid = MyProcPid;
				std::memcpy(bgw.bgw_extra, &worker_index, sizeof(int32_t));

				if (!RegisterDynamicBackgroundWorker(&bgw, &handle))
					break;

				handles.push_back(handle);
			}

			registered_pids.reserve(handles.size() + 1u);

			for (size_t worker_idx = 0; worker_idx < handles.size(); ++worker_idx)
			{
				BackgroundWorkerHandle *handle = handles[worker_idx];
				pid_t worker_pid = 0;
				BgwHandleStatus status = WaitForBackgroundWorkerStartup(handle, &worker_pid);

				if (status != BGWH_STARTED)
				{
					const char *reason = (status == BGWH_POSTMASTER_DIED)
						? "pg_yaap: postmaster died while starting pipeline worker"
						: "pg_yaap: pipeline worker exited before startup completed";
					return FailEarly(failure_reason, reason, cleanup, state);
				}

				/*
				 * BGWH_STARTED means the postmaster has assigned slot->pid only;
				 * the worker may not yet have completed InitProcessPhase2, so its
				 * PGPROC may not yet be visible to BackendPidGetProc. Wait for the
				 * worker to publish readiness after setting up its PG connection
				 * and reconstructing the pipelines. Detect early worker death
				 * via BGWH_STOPPED.
				 */
				while (pg_atomic_read_membarrier_u32(&ready_array[worker_idx]) == 0)
				{
					ResetLatch(MyLatch);
					CHECK_FOR_INTERRUPTS();

					pid_t poll_pid = 0;
					BgwHandleStatus poll_status = GetBackgroundWorkerPid(handle, &poll_pid);
					if (poll_status == BGWH_STOPPED)
					{
						const char *message = WorkerErrorMessage(control);
						if (message != nullptr && message[0] != '\0')
							return FailEarly(failure_reason, message, cleanup, state);
						return FailEarly(failure_reason, "pg_yaap: pipeline worker exited before reporting ready", cleanup, state);
					}
					if (poll_status == BGWH_POSTMASTER_DIED)
					{
						return FailEarly(failure_reason, "pg_yaap: postmaster died while waiting for worker ready", cleanup, state);
					}

					if (pg_atomic_read_membarrier_u32(&ready_array[worker_idx]) != 0)
						break;

					int rc;
					{
						YaapTraceScoped wait_scope(
							YaapTraceEventType::LEADER_WAIT,
							YaapTraceCategory::SCHEDULER,
							YAAP_TRACE_INVALID_ID,
							YAAP_TRACE_INVALID_ID,
							static_cast<uint64_t>(YaapTraceLeaderWaitKind::WORKER_READY));
						rc = WaitLatch(MyLatch,
									   WL_LATCH_SET | WL_EXIT_ON_PM_DEATH | WL_TIMEOUT,
									   1000,
									   wait_event_id);
					}
					if (rc & WL_POSTMASTER_DEATH)
					{
						return FailEarly(failure_reason, "pg_yaap: postmaster died while waiting for worker ready", cleanup, state);
					}
				}

				PGPROC *proc = BackendPidGetProc(worker_pid);
				if (proc == nullptr)
				{
					return FailEarly(failure_reason, "pg_yaap: BackendPidGetProc returned null after worker ready", cleanup, state);
				}

				registered_pids.push_back(worker_pid);
			}
		}

		const bool leader_participates = force_leader_only || pg_yaap_leader_participation ||
			(cleanup.pool != nullptr ? pool_leases.empty() : handles.empty());

		int leader_exec_idx = LEADER_WORKER_INDEX;
		if (leader_participates)
		{
			leader_exec_idx = static_cast<int>(registered_pids.size());
			registered_pids.push_back(MyProcPid);
		}

		/* The successful registrations form a dense prefix. Size the task
		 * cohorts from that ready set before publishing any work. */
		control->num_workers = static_cast<int>(registered_pids.size());
		if (pg_yaap_trace_execution_path)
			elog(LOG, "pg_yaap pipeline leader: workers requested=%d ready=%d leader_exec=%d",
				bgworker_count, control->num_workers, leader_participates ? 1 : 0);

		/* Register worker latches before publishing the graph. */
		queue->RegisterWorkerPids(registered_pids.data(),
						 static_cast<uint32>(registered_pids.size()));
		queue->EnableSleepTracking();
		pg_atomic_write_membarrier_u32(&control->scheduler_started, 1);

		if (leader_participates)
		{
			WorkerTaskRuntime leader_rt;
			leader_rt.exec_ctx = ExecCtx{leader_mcxt, dsa, leader_exec_idx, control};
			leader_rt.control = control;
			PipelineDsmLookup<Pipeline> exec_lookup(leader_mcxt);
			PgVector<std::unique_ptr<Pipeline>> exec_pipelines{
				PgMemoryContextAllocator<std::unique_ptr<Pipeline>>(leader_mcxt)};
			WorkerReconstructPipelines(control, leader_rt.exec_ctx, exec_pipelines);
			for (auto &p : exec_pipelines)
				exec_lookup.Register(p->id, p.get());
			TaskScheduler scheduler(leader_rt.exec_ctx, *queue, exec_lookup);

			YaapTraceAttachProcess(control, dsa, leader_exec_idx, MyProcPid);
			YAAP_TRACE_INSTANT(YaapTraceEventType::WORKER_START,
			                   YaapTraceCategory::EXECUTION,
			                   YAAP_TRACE_INVALID_ID,
			                   YAAP_TRACE_INVALID_ID,
			                   0);
			PushActiveSnapshot(leader_snapshot);
			leader_snapshot_pushed = true;

			scheduler.Advance();
			for (;;)
			{
				ResetLatch(MyLatch);
				CHECK_FOR_INTERRUPTS();
				if (cleanup.pool != nullptr && !pool_leases.empty())
					DetectUnexpectedPooledWorkerExit(control, cleanup.pool, pool_leases);
				else
					DetectUnexpectedWorkerExit(control, handles);
				if (WorkerErrorPending(control))
					RaiseWorkerFailure(control, handles, state);
				if (pg_atomic_read_membarrier_u32(&control->events_remaining) == 0)
					break;

				const bool advanced = scheduler.Advance();
				TaskDescriptor desc;
				if (!queue->TryPop(&desc))
				{
					if (advanced || scheduler.Advance())
						continue;
					if (pg_atomic_read_membarrier_u32(&control->events_remaining) == 0)
						break;
					queue->SetWorkerSleeping(static_cast<uint32_t>(leader_exec_idx), true);
					if (cleanup.pool != nullptr && !pool_leases.empty())
						DetectUnexpectedPooledWorkerExit(control, cleanup.pool, pool_leases);
					else
						DetectUnexpectedWorkerExit(control, handles);
					if (WorkerErrorPending(control))
					{
						queue->SetWorkerSleeping(static_cast<uint32_t>(leader_exec_idx), false);
						RaiseWorkerFailure(control, handles, state);
					}
					if (pg_atomic_read_membarrier_u32(&control->events_remaining) == 0 ||
						queue->HasPendingTasks() || scheduler.Advance())
					{
						queue->SetWorkerSleeping(static_cast<uint32_t>(leader_exec_idx), false);
						continue;
					}
					int rc;
					{
						YaapTraceScoped idle_scope(YaapTraceEventType::WORKER_IDLE,
						                           YaapTraceCategory::SCHEDULER);
						rc = WaitLatch(MyLatch,
						               WL_LATCH_SET | WL_EXIT_ON_PM_DEATH | WL_TIMEOUT,
						               1000,
						               wait_event_id);
					}
					queue->SetWorkerSleeping(static_cast<uint32_t>(leader_exec_idx), false);
					if (rc & WL_POSTMASTER_DEATH)
					{
						cleanup.control = control;
						ShutdownAndDestroy(cleanup);
						proc_exit(1);
					}
					continue;
				}

				YAAP_TRACE_INSTANT(YaapTraceEventType::TASK_DEQUEUE,
				                   YaapTraceCategory::SCHEDULER,
				                   desc.pipeline_id,
				                   desc.task_index,
				                   YaapTracePackTaskArg(desc.event_id, desc.kind, desc.partition_id));
				Pipeline *pipeline = exec_lookup.Resolve(desc.pipeline_id);
				if (pipeline == nullptr)
					ereport(ERROR, (errmsg("pg_yaap leader executor: unknown pipeline_id %u", desc.pipeline_id)));

				std::unique_ptr<Task> task;
				switch (static_cast<TaskKind>(desc.kind))
				{
					case TaskKind::RUN:
						task = std::make_unique<PipelineRunTask>(
							desc.event_id, pipeline, &leader_rt, desc.task_index,
							static_cast<RunSubKind>(desc.sub_kind), desc.stage_op);
						break;
					case TaskKind::COMBINE:
						task = std::make_unique<PipelineCombineTask>(
							desc.event_id, pipeline, &leader_rt, desc.task_index, desc.partition_id);
						break;
					case TaskKind::FINALIZE:
						task = std::make_unique<PipelineFinalizeTask>(
							desc.event_id, pipeline, &leader_rt, desc.task_index, desc.partition_id);
						break;
				}

				YaapTraceScope task_trace_scope = YaapTraceBegin(
					YaapTraceEventType::TASK_EXECUTE,
					YaapTraceCategory::EXECUTION,
					desc.pipeline_id,
					desc.task_index,
					YaapTracePackTaskArg(desc.event_id, desc.kind, desc.partition_id,
					                     YaapTraceTaskOutcome::OK));
				if (task->Execute() != TaskExecutionResult::TASK_FINISHED)
				{
					YaapTraceEnd(&task_trace_scope,
					             YaapTracePackTaskArg(desc.event_id, desc.kind, desc.partition_id,
					                                  YaapTraceTaskOutcome::FAILED));
					ereport(ERROR, (errmsg("pg_yaap leader task failed on pipeline %u", desc.pipeline_id)));
				}
				YaapTraceEnd(&task_trace_scope,
				             YaapTracePackTaskArg(desc.event_id, desc.kind, desc.partition_id,
				                                  YaapTraceTaskOutcome::OK));
				scheduler.CompleteTask(desc.event_id);
			}

			PopActiveSnapshot();
			leader_snapshot_pushed = false;
			YAAP_TRACE_INSTANT(YaapTraceEventType::WORKER_EXIT,
			                   YaapTraceCategory::EXECUTION,
			                   YAAP_TRACE_INVALID_ID,
			                   YAAP_TRACE_INVALID_ID,
			                   0);
			YaapTraceDetachProcess(false);
			YaapTraceAttachProcess(control, dsa, LEADER_WORKER_INDEX, MyProcPid);
		}
		else
		{
			PipelineDsmLookup<Pipeline> leader_lookup(leader_mcxt);
			for (auto &p : bundle->pipelines)
				leader_lookup.Register(p->id, p.get());
			TaskScheduler leader_sched(leader_ctx, *queue, leader_lookup);
			/* Pre-activate ready root pipelines and enqueue initial tasks before
			 * waking workers so workers start executing immediately without contention. */
			if (!leader_sched.Advance())
				queue->WakeRegisteredWorkers();

			for (;;)
			{
				ResetLatch(MyLatch);
				CHECK_FOR_INTERRUPTS();

				if (cleanup.pool != nullptr && !pool_leases.empty())
					DetectUnexpectedPooledWorkerExit(control, cleanup.pool, pool_leases);
				else
					DetectUnexpectedWorkerExit(control, handles);
				if (WorkerErrorPending(control))
					RaiseWorkerFailure(control, handles, state);
				if (pg_atomic_read_membarrier_u32(&control->events_remaining) == 0)
					break;
				(void) leader_sched.Advance();
				if (pg_atomic_read_membarrier_u32(&control->events_remaining) == 0)
					break;

				int rc;
				{
					YaapTraceScoped wait_scope(
						YaapTraceEventType::LEADER_WAIT,
						YaapTraceCategory::SCHEDULER,
						YAAP_TRACE_INVALID_ID,
						YAAP_TRACE_INVALID_ID,
						static_cast<uint64_t>(YaapTraceLeaderWaitKind::EVENT_DAG));
					rc = WaitLatch(MyLatch,
								   WL_LATCH_SET | WL_EXIT_ON_PM_DEATH | WL_TIMEOUT,
								   1000,
								   wait_event_id);
				}
				if (rc & WL_POSTMASTER_DEATH)
				{
					cleanup.control = control;
					ShutdownAndDestroy(cleanup);
					proc_exit(1);
				}
			}
		}

		/*
		 * Successful completion path: all events FINISHED. Workers are still
		 * blocked in their main-loop WaitLatch (TryPop returned empty
		 * + nobody SetLatch'd them since the queue is permanently drained).
		 * We must signal shutdown and wake them, otherwise
		 * WaitForBackgroundWorkerShutdown below blocks forever.
		 *
		 * SignalShutdownAndWait does exactly this: writes shutdown_requested=1,
		 * wakes every started worker latch, then waits for BGWH_STOPPED on each
		 * handle. Mirrors the error/PG_CATCH paths which already use it.
		 */
		SignalShutdownAndWait(cleanup);
		ReleaseOperatorsAtQueryEnd(leader_ctx, *bundle);
		CHECK_FOR_INTERRUPTS();

		{
			YaapTraceScoped emit_scope(
				YaapTraceEventType::OUTPUT_EMIT,
				YaapTraceCategory::EXECUTION);
			for (const auto &pipeline : bundle->pipelines)
			{
				if (pipeline->sink != nullptr)
				{
					pipeline->sink->BindQueryDest(queryDesc);
					(void) pipeline->sink->EmitQueryResult(leader_ctx);
				}
			}
		}

		if (WorkerErrorPending(control))
			RaiseWorkerFailure(control, handles, state);

		if (pg_yaap_trace_execution_path)
		{
			const uint32 jit_compiled = pg_atomic_read_u32(&control->jit_compiled_count);
			const uint32 jit_cache_hits = pg_atomic_read_u32(&control->jit_cache_hit_count);
			const uint32 generic_count = pg_atomic_read_u32(&control->generic_deform_count);
			const uint64 compile_ns = pg_atomic_read_u64(&control->jit_compile_ns);
			if (jit_compiled > 0 || generic_count > 0)
			{
				const char *deform_method = jit_compiled > 0 ? "LLVM JIT" : "Generic";
				elog(LOG,
					 "pg_yaap pipeline deform summary: Deform Method=%s, "
					 "JIT Compilation Time=%.2f ms, compiled=%u, cache_hits=%u, generic=%u",
					 deform_method,
					 static_cast<double>(compile_ns) / 1e6,
					 jit_compiled,
					 jit_cache_hits,
					 generic_count);
			}
		}

		/* Close QUERY_EXECUTE before trace file export so JSON I/O is excluded. */
		YaapTraceEnd(&query_trace_scope);
		YaapTraceCollectAndExport(control, dsa, true);

		CHECK_FOR_INTERRUPTS();
		DestroyRuntimeDsm(state);
		state->parallel_scheduler = nullptr;
		return true;
		}();
	}
	PG_CATCH();
	{
		/* Preserve the query error while best-effort trace export handles
		 * and flushes any error of its own. Keep the saved ErrorData in a
		 * query context that survives FlushErrorState and DSM teardown. */
		MemoryContextSwitchTo(leader_mcxt);
		ErrorData *query_error = CopyErrorData();
		FlushErrorState();
		if (leader_snapshot_pushed)
		{
			PopActiveSnapshot();
			leader_snapshot_pushed = false;
		}
		state->parallel_plan = nullptr;
		state->parallel_scheduler = nullptr;
		/* These handles live in escaped cleanup/query state; stack locals
		 * assigned inside PG_TRY are indeterminate after longjmp. */
		PipelineSharedControl *error_control = cleanup.control;
		dsa_area *error_dsa = cleanup.state ? cleanup.state->runtime_dsa : nullptr;
		if (state->runtime_dsm != nullptr) {
			shm_toc *error_toc = shm_toc_attach(PIPELINE_DSM_MAGIC, dsm_segment_address(state->runtime_dsm));
			if (error_toc != nullptr)
				error_control = static_cast<PipelineSharedControl *>(shm_toc_lookup(error_toc, PIPELINE_DSM_KEY_CONTROL, false));
			cleanup.control = error_control;
		}
		SignalShutdownAndWait(cleanup, true);
		YaapTraceCollectAndExport(error_control, error_dsa, false);
		if (cleanup.state != nullptr)
			DestroyRuntimeDsm(cleanup.state);
		/* PG_RE_THROW skips operator destructors. Drain the raw-pointer
		 * registry before transaction abort releases its ResourceOwner. */
		pg_yaap_proc_exit_release_jit_contexts(1, (Datum) 0);
		/*
		 * Bug L: do NOT DestroyLeaderMemoryContext here. PG_RE_THROW
		 * longjmps over C++ destructors, so PgVector containers above
		 * never pfree(). leader_mcxt is a child of the caller's context
		 * and dies on AbortCurrentTransaction / ExecutorEnd cleanup.
		 */
		ReThrowError(query_error);
	}
	PG_END_TRY();
	return success;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
