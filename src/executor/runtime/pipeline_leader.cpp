extern "C" {
#include "postgres.h"
#include "access/parallel.h"
#include "access/xact.h"
#include "catalog/namespace.h"
#include "executor/instrument.h"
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
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "common/pg_interrupts.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/epoch_task_loop.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/leader_output_session.hpp"
#include "runtime/operator_factory.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/plan/compiled_plan_header.hpp"
#include "runtime/plan_publication.hpp"
#include "runtime/pipeline_dsm_lookup.hpp"
#include "runtime/pipeline_leader.hpp"
#include "runtime/execution_trace.hpp"
#include "common/query_state.hpp"
#include "runtime/runtime_dsm.hpp"
#include "runtime/task.hpp"
#include "runtime/task_scheduler.hpp"
#include "common/pipeline_types.hpp"

extern "C" {
#include "tcop/dest.h"
}

#include "common/exec_runtime_config.hpp"
#include "vector/llvmjit_deform_datachunk.h"

namespace pg_yaap {
namespace pipeline {

namespace {

struct LeaderCleanupState {
	ParallelContext *parallel_context = nullptr;
	bool parallel_mode = false;
	PipelineSharedControl *control = nullptr;
	PgVector<BackgroundWorkerHandle *> *handles = nullptr;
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

static void
SignalShutdownAndWaitRaw(LeaderCleanupState &cleanup,
						 bool terminate_workers = false)
{
	if (cleanup.control != nullptr)
		pg_atomic_write_membarrier_u32(&cleanup.control->shutdown_requested, 1u);

	if (cleanup.parallel_context != nullptr)
	{
		/* Wake idle workers directly even on the forced-termination path so
		 * WaitLatch sleepers observe shutdown_requested immediately without
		 * waiting for Postmaster SIGTERM relay; DestroyParallelContext then
		 * detaches error queues and waits synchronously for all workers to exit. */
		if (cleanup.handles != nullptr)
			WakeStartedWorkers(*cleanup.handles);
		if (!terminate_workers)
			WaitForParallelWorkersToFinish(cleanup.parallel_context);
		ParallelContext *pcxt = cleanup.parallel_context;
		cleanup.parallel_context = nullptr;
		DestroyParallelContext(pcxt);
	}
	if (cleanup.parallel_mode)
	{
		cleanup.parallel_mode = false;
		ExitParallelMode();
	}

	/* Invariant: DSA stays mapped after this returns. The success path drains
	 * the global TDC via OutputSink::EmitGlobalTdcToDest after worker join,
	 * which dereferences DSA-resident schema/layout/payload. Destruction is
	 * the caller's responsibility (see ShutdownAndDestroy below). */
}

static void
SignalShutdownAndWait(LeaderCleanupState &cleanup,
					  bool terminate_workers = false)
{
	/* WaitForParallelWorkersToFinish drains worker error_mqh queues via
	 * HandleParallelMessages() and calls ReThrowError() (siglongjmp) when a
	 * worker raised an error. Isolate inside InvokePgKernelCall so the
	 * worker's exact ErrorData (SQLSTATE, message, detail, hint, context) is
	 * captured into PgKernelErrorException and C++ frames unwind cleanly. */
	yaap::postgres::InvokePgKernelCall([&]() {
		SignalShutdownAndWaitRaw(cleanup, terminate_workers);
	});
}

static void
ShutdownAndDestroy(LeaderCleanupState &cleanup,
				   bool terminate_workers = false)
{
	SignalShutdownAndWait(cleanup, terminate_workers);
	YaapTraceCollectAndExport(cleanup.control,
		cleanup.state ? cleanup.state->runtime_dsa : nullptr, false);
	cleanup.control = nullptr;
	yaap::core::decimal_special::Detach();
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
		  LeaderCleanupState &cleanup,
		  PgYaapQueryState *state)
{
	if (failure_reason != nullptr)
	{
		/* A worker's diagnostic may live in the DSM we are about to unmap.
		 * Return a copy that also outlives the leader's local context. */
		*failure_reason = yaap::postgres::InvokePgKernelCall([&]() {
			return MemoryContextStrdup(state->context, reason);
		});
	}
	if (state != nullptr)
	{
		state->parallel_plan = nullptr;
		state->plan_mode = PG_YAAP_PLAN_NONE;
	}
	ShutdownAndDestroy(cleanup);
	return false;
}

static void
ReleaseOperatorsAtQueryEnd(ExecCtx &ctx,
                           const PgVector<std::unique_ptr<Pipeline>> &pipelines)
{
	PgVector<OperatorId> seen_ids{PgMemoryContextAllocator<OperatorId>(ctx.mcxt)};
	PgVector<ExecOperator *> seen_ptrs{PgMemoryContextAllocator<ExecOperator *>(ctx.mcxt)};
	auto visit = [&](ExecOperator *op) {
		if (op == nullptr)
			return;
		const OperatorId oid = op->operator_id();
		if (oid != kInvalidRuntimeId)
		{
			if (std::find(seen_ids.begin(), seen_ids.end(), oid) != seen_ids.end())
				return;
			seen_ids.push_back(oid);
			op->ReleaseAtQueryEnd(ctx);
			return;
		}
		if (std::find(seen_ptrs.begin(), seen_ptrs.end(), op) == seen_ptrs.end())
		{
			seen_ptrs.push_back(op);
			op->ReleaseAtQueryEnd(ctx);
		}
	};
	for (const auto &pipeline_uptr : pipelines)
	{
		if (pipeline_uptr == nullptr)
			continue;
		for (ExecOperator *op : pipeline_uptr->ops)
			visit(op);
		visit(pipeline_uptr->source);
		visit(pipeline_uptr->sink);
	}
}

static void
CheckWorkerFailure(PipelineSharedControl *control,
                   const PgVector<BackgroundWorkerHandle *> &handles,
                   LeaderCleanupState &cleanup)
{
	bool failed = pg_atomic_read_u32(&control->shutdown_requested) != 0;
	for (BackgroundWorkerHandle *handle : handles)
	{
		pid_t pid = 0;
		if (handle != nullptr && GetBackgroundWorkerPid(handle, &pid) == BGWH_STOPPED)
			failed = true;
	}
	if (!failed)
		return;

	/* Drain PostgreSQL's error queues first so worker SQLSTATE and diagnostics
	 * survive. A clean premature exit still requires an explicit error. */
	SignalShutdownAndWait(cleanup);
	YAAP_ERROR("pg_yaap parallel worker exited unexpectedly");
}

static void
FormatEpochPipelineStats(const void *plan_base,
                         uint32_t plan_bytes,
                         dsa_area *dsa,
                         PipelineSharedControl *control,
                         bool include_epoch_header,
                         uint32_t epoch_index,
                         PgString &out)
{
	if (plan_base == nullptr || plan_bytes < sizeof(CompiledPlanHeader) || control == nullptr)
		return;
	const auto *hdr = static_cast<const CompiledPlanHeader *>(plan_base);
	const auto pipelines = hdr->pipelines.ResolveSpan(plan_base, plan_bytes);
	const auto stages = hdr->stages.ResolveSpan(plan_base, plan_bytes);
	auto *stage_slots = (dsa != nullptr && DsaPointerIsValid(control->stage_slots_root))
		? static_cast<StageExecSlot *>(dsa_get_address(dsa, control->stage_slots_root))
		: nullptr;
	auto *channels = (dsa != nullptr && DsaPointerIsValid(control->shared_channels_root))
		? static_cast<SharedChannelState *>(dsa_get_address(dsa, control->shared_channels_root))
		: nullptr;
	char num_buf[128];
	for (const PipelineSpec &ps : pipelines)
	{
		if (ps.stage_count == 0)
			continue;
		if (include_epoch_header)
			std::snprintf(num_buf, sizeof(num_buf), "\n[Epoch %u] Pipeline %u: ",
			              epoch_index, ps.pipeline_id);
		else
			std::snprintf(num_buf, sizeof(num_buf), "\nPipeline %u: ", ps.pipeline_id);
		out += num_buf;
		for (uint32_t i = 0; i < ps.stage_count; ++i)
		{
			const OpDescriptor &op = stages[ps.stage_offset + i];
			if (i > 0)
				out += " -> ";
			uint64 rows = 0;
			uint64 calls = 0;
			uint64 ns = 0;
			if (stage_slots != nullptr && op.stage_id < control->num_stages)
			{
				OpRuntimeStats &st = stage_slots[op.stage_id].stats;
				rows = pg_atomic_read_u64(&st.rows_out);
				calls = pg_atomic_read_u64(&st.calls);
				ns = pg_atomic_read_u64(&st.elapsed_ns);
			}
			out += OpKindName(op.kind);
			std::snprintf(num_buf, sizeof(num_buf), "(rows=%llu, calls=%llu",
			              static_cast<unsigned long long>(rows),
			              static_cast<unsigned long long>(calls));
			out += num_buf;
			if (op.kind == OpKind::HEAP_FETCH)
			{
				if (const auto *fs = ResolveArenaSchema(plan_base, plan_bytes, op.body.heap_fetch.fetch_schema);
				    fs != nullptr)
				{
					std::snprintf(num_buf, sizeof(num_buf), ", deferred_cols=%u", fs->n_columns);
					out += num_buf;
				}
			}
			if (channels != nullptr && op.shared_channel_id < control->num_shared_channels)
			{
				const dsa_pointer pdp = static_cast<dsa_pointer>(
					pg_atomic_read_u64(&channels[op.shared_channel_id].payload_dp));
				if (DsaPointerIsValid(pdp))
				{
					AppendOperatorCustomStats(op.kind, dsa, pdp, out);
				}
			}
			if (control->instrument_timing != 0)
			{
				char ms_buf[32];
				std::snprintf(ms_buf, sizeof(ms_buf), "%.3f",
							  static_cast<double>(ns) / 1e6);
				out += ", time_ms=";
				out += ms_buf;
			}
			out += ")";
		}
	}
}

static bool
RunPipelineEngineInternal(QueryDesc *queryDesc,
                          PgYaapQueryState *state,
                          yaap::core::FrozenCompiledPlan initial_plan,
                          CallableRef<bool(PipelineEpochRunner &)> driver,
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
	if (initial_plan.empty() && !driver)
	{
		if (failure_reason != nullptr)
			*failure_reason = "pg_yaap: parallel_plan is null";
		return false;
	}

	MemoryContext volatile old_mcxt = CurrentMemoryContext;
	MemoryContext volatile leader_mcxt = AllocSetContextCreate(old_mcxt,
									 "pg_yaap leader",
									 ALLOCSET_DEFAULT_SIZES);
	MemoryContextSwitchTo(leader_mcxt);

	LeaderMemoryContextGuard mcxt_guard{old_mcxt, leader_mcxt};

	LeaderCleanupState cleanup{};
	cleanup.state = state;

	yaap::core::FrozenCompiledPlan final_plan_image;
	PgVector<std::unique_ptr<Pipeline>> final_exec_pipelines{
		PgMemoryContextAllocator<std::unique_ptr<Pipeline>>(leader_mcxt)};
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
	volatile bool jit_exec_active = true;
	pg_yaap_jit_enter_execution();
	std::unique_ptr<AbstractLeaderOutputSession> const leader_session_owner =
		CreateLeaderOutputSession(leader_mcxt);
	AbstractLeaderOutputSession &leader_session = *leader_session_owner;

	bool success = false;
	const auto saved_dec_special = yaap::core::decimal_special::CaptureState();
	PG_TRY();
	{
		/* Return from the lambda, then restore PG exception stacks at END_TRY. */
		success = yaap::postgres::InvokeWithCppToPgBridge([&]() -> bool {
		if (wait_event_id == 0)
			wait_event_id = yaap::postgres::InvokePgKernelCall([]() {
				return pg_yaap_compat_wait_event_extension_new("pg_yaap leader");
			});
		cleanup.wait_event_id = wait_event_id;

		const int bgworker_count = pg_yaap::GetExecRuntimeConfig().parallel_max_workers;
		if (bgworker_count < 0)
			return FailEarly(failure_reason, "pg_yaap: pg_yaap.parallel_max_workers must be >= 0", cleanup, state);
		if (state->runtime_dsm == nullptr || state->runtime_dsa == nullptr)
		{
			const char *err = nullptr;
			if (!CreateRuntimeDsm(state, &err))
				return FailEarly(failure_reason, err != nullptr ? err : "pg_yaap: runtime DSM creation failed", cleanup, state);
		}

		toc = shm_toc_attach(PIPELINE_DSM_MAGIC, dsm_segment_address(state->runtime_dsm));
		if (toc == nullptr)
			return FailEarly(failure_reason, "pg_yaap: failed to attach runtime shm_toc", cleanup, state);

		control = static_cast<PipelineSharedControl *>(
			shm_toc_lookup(toc, PIPELINE_DSM_KEY_CONTROL, false));
		void *queue_buf = shm_toc_lookup(toc, PIPELINE_DSM_KEY_TASK_QUEUE, false);
		dsa = state->runtime_dsa;
		queue = DsmTaskQueue::AttachInPlace(queue_buf);

		if (control == nullptr || dsa == nullptr || queue == nullptr ||
		    control->magic != PIPELINE_DSM_MAGIC || control->leader_pid != MyProcPid) [[unlikely]]
			return FailEarly(failure_reason, "pg_yaap: invalid runtime DSM control state", cleanup, state);

		cleanup.control = control;
		yaap::core::decimal_special::ScopedAttach decimal_special_scope(
			pipeline::DecimalSpecialSharedFlag(control));

		const bool dest_needs_pre_parallel_startup =
			(queryDesc->dest != nullptr &&
			 queryDesc->dest->mydest != DestRemote &&
			 queryDesc->dest->mydest != DestRemoteSimple &&
			 queryDesc->dest->mydest != DestRemoteExecute &&
			 queryDesc->dest->mydest != DestNone &&
			 queryDesc->dest->mydest != DestDebug &&
			 queryDesc->dest->mydest != DestTuplestore);
		const bool force_leader_only = (bgworker_count == 0) ||
			state->requires_leader_only ||
			(initial_plan.empty() && dest_needs_pre_parallel_startup);
		control->num_workers = force_leader_only ? 1 : bgworker_count;
		Snapshot leader_snapshot = queryDesc != nullptr ? queryDesc->snapshot : nullptr;
		if (leader_snapshot == nullptr)
			return FailEarly(failure_reason, "pg_yaap: query has no snapshot to share with workers", cleanup, state);

		const bool inst_enabled = (queryDesc != nullptr && queryDesc->instrument_options != 0);
		const bool inst_timing = inst_enabled && ((queryDesc->instrument_options & INSTRUMENT_TIMER) != 0);
		control->instrument_enabled = inst_enabled ? 1 : 0;
		control->instrument_timing = inst_timing ? 1 : 0;
		state->explain_analyze_stats = nullptr;

		pg_atomic_init_u32(&control->epoch_state, EpochStateValue(0u, EpochPhase::IDLE));
		pg_atomic_init_u32(&control->workers_in_epoch, 0);
		pg_atomic_init_u32(&control->shutdown_requested, 0);

		ExecCtx base_leader_ctx{leader_mcxt, dsa, LEADER_WORKER_INDEX, control};
		pg_atomic_write_u32(&control->trace_execution_path,
							 pg_yaap::GetExecRuntimeConfig().trace_execution_path ? 1u : 0u);
		YaapTraceInitQuery(control, dsa, static_cast<uint32_t>(control->num_workers));
		YaapTraceScope query_trace_scope = YaapTraceBegin(
			YaapTraceEventType::QUERY_EXECUTE, YaapTraceCategory::EXECUTION);

		const int target_bgworkers = force_leader_only ? 0 : bgworker_count;
		const char *lib_path = (pg_yaap::GetExecRuntimeConfig().bgworker_library_path[0] != '\0')
			? pg_yaap::GetExecRuntimeConfig().bgworker_library_path
			: "pg_yaap";

		if (!initial_plan.empty())
		{
			(void) PublishPlanImage(initial_plan, dsa, control, nullptr);
			uint32_t output_meta_pipeline_id = 0;
			const SchemaDescriptor *out_schema = nullptr;
			const TupleDataLayout *out_layout = nullptr;
			dsa_pointer out_layout_dp = InvalidDsaPointer;
			dsa_pointer out_payload_dp = InvalidDsaPointer;
			if (FindPublishedOutputSink(dsa, control,
			                            output_meta_pipeline_id,
			                            out_schema,
			                            out_layout,
			                            out_layout_dp,
			                            out_payload_dp))
			{
				leader_session.Init(
					base_leader_ctx,
					queryDesc,
					control,
					queue,
					output_meta_pipeline_id,
					target_bgworkers > 0,
					out_schema,
					out_layout,
					out_layout_dp,
					out_payload_dp);
				leader_session.Startup();
			}
		}

		auto *ready_array = static_cast<pg_atomic_uint32 *>(
			shm_toc_lookup(toc, PIPELINE_DSM_KEY_WORKER_READY, false));
		Assert(ready_array != nullptr);

		if (target_bgworkers > 0)
		{
			yaap::postgres::InvokePgKernelCall([]() { EnterParallelMode(); });
			cleanup.parallel_mode = true;
			ParallelContext *pcxt = yaap::postgres::InvokePgKernelCall([&]() {
				return CreateParallelContext(lib_path,
					"pg_yaap_parallel_worker_main", target_bgworkers);
			});
			cleanup.parallel_context = pcxt;
			shm_toc_estimate_chunk(&pcxt->estimator, sizeof(dsm_handle));
			shm_toc_estimate_keys(&pcxt->estimator, 1);
			yaap::postgres::InvokePgKernelCall([&]() { PushActiveSnapshot(leader_snapshot); });
			try
			{
				yaap::postgres::InvokePgKernelCall([&]() { InitializeParallelDSM(pcxt); });
			}
			catch (...)
			{
				yaap::postgres::InvokePgKernelCall([]() { PopActiveSnapshot(); });
				throw;
			}
			yaap::postgres::InvokePgKernelCall([]() { PopActiveSnapshot(); });
			dsm_handle *runtime_handle = static_cast<dsm_handle *>(
				yaap::postgres::InvokePgKernelCall([&]() {
					return shm_toc_allocate(pcxt->toc, sizeof(dsm_handle));
				}));
			*runtime_handle = dsm_segment_handle(state->runtime_dsm);
			yaap::postgres::InvokePgKernelCall([&]() {
				shm_toc_insert(pcxt->toc, kRuntimeDsmTocKey, runtime_handle);
				LaunchParallelWorkers(pcxt);
			});
			for (int i = 0; i < pcxt->nworkers_launched; ++i)
				handles.push_back(pcxt->worker[i].bgwhandle);

			if (handles.empty())
			{
				/* Zero background workers launched (e.g. max_parallel_workers
				 * exhausted). Tear down the unused ParallelContext and leave
				 * parallel mode immediately so single-process leader execution
				 * and DestReceiver callbacks do not run under IsInParallelMode(). */
				yaap::postgres::InvokePgKernelCall([&]() {
					if (cleanup.parallel_context != nullptr)
					{
						DestroyParallelContext(cleanup.parallel_context);
						cleanup.parallel_context = nullptr;
					}
					if (cleanup.parallel_mode)
					{
						ExitParallelMode();
						cleanup.parallel_mode = false;
					}
				});
			}

			registered_pids.reserve(handles.size() + 1u);
			for (size_t worker_idx = 0; worker_idx < handles.size(); ++worker_idx)
			{
				BackgroundWorkerHandle *handle = handles[worker_idx];
				pid_t worker_pid = 0;
				BgwHandleStatus status = yaap::postgres::InvokePgKernelCall([&]() {
					return WaitForBackgroundWorkerStartup(handle, &worker_pid);
				});

				if (status != BGWH_STARTED)
				{
					const char *reason = (status == BGWH_POSTMASTER_DIED)
						? "pg_yaap: postmaster died while starting pipeline worker"
						: "pg_yaap: pipeline worker exited before startup completed";
					return FailEarly(failure_reason, reason, cleanup, state);
				}

				while (pg_atomic_read_membarrier_u32(&ready_array[worker_idx]) == 0)
				{
					ResetLatch(MyLatch);
					yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });

					pid_t poll_pid = 0;
					BgwHandleStatus poll_status = GetBackgroundWorkerPid(handle, &poll_pid);
					if (poll_status == BGWH_STOPPED)
					{
						SignalShutdownAndWait(cleanup);
						return FailEarly(failure_reason, "pg_yaap: pipeline worker exited before reporting ready", cleanup, state);
					}
					if (poll_status == BGWH_POSTMASTER_DIED)
						return FailEarly(failure_reason, "pg_yaap: postmaster died while waiting for worker ready", cleanup, state);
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
						return FailEarly(failure_reason, "pg_yaap: postmaster died while waiting for worker ready", cleanup, state);
				}

				PGPROC *proc = BackendPidGetProc(worker_pid);
				if (proc == nullptr)
					return FailEarly(failure_reason, "pg_yaap: BackendPidGetProc returned null after worker ready", cleanup, state);
				registered_pids.push_back(worker_pid);
			}
		}

		const bool leader_participates = force_leader_only || handles.empty();
		leader_session.SetRingNeeded(!handles.empty());

		int leader_exec_idx = LEADER_WORKER_INDEX;
		if (leader_participates)
		{
			leader_exec_idx = static_cast<int>(registered_pids.size());
			registered_pids.push_back(MyProcPid);
		}

		control->num_workers = static_cast<int>(registered_pids.size());
		if (pg_yaap::GetExecRuntimeConfig().trace_execution_path)
			elog(DEBUG1, "pg_yaap pipeline leader: workers requested=%d ready=%d leader_exec=%d",
				bgworker_count, control->num_workers, leader_participates ? 1 : 0);

		queue->RegisterWorkerPids(registered_pids.data(),
						 static_cast<uint32>(registered_pids.size()));
		queue->EnableSleepTracking();

		yaap::postgres::InvokePgKernelCall([&]() { PushActiveSnapshot(leader_snapshot); });
		leader_snapshot_pushed = true;

		if (leader_participates)
		{
			YaapTraceAttachProcess(control, dsa, leader_exec_idx, MyProcPid);
			YAAP_TRACE_INSTANT(YaapTraceEventType::WORKER_START,
			                   YaapTraceCategory::EXECUTION,
			                   YAAP_TRACE_INVALID_ID,
			                   YAAP_TRACE_INVALID_ID,
			                   0);
		}

		struct EpochRunnerImpl final : public PipelineEpochRunner {
			QueryDesc *queryDesc;
			PgYaapQueryState *state;
			PipelineSharedControl *control;
			DsmTaskQueue *queue;
			dsa_area *dsa_val;
			MemoryContext leader_mcxt_val;
			LeaderCleanupState &cleanup;
			const PgVector<BackgroundWorkerHandle *> &handles;
			AbstractLeaderOutputSession &leader_session;
			uint32 wait_event_id;
			bool leader_participates;
			int leader_exec_idx;
			const char **failure_reason;
			yaap::core::FrozenCompiledPlan &final_plan_image;
			PgVector<std::unique_ptr<Pipeline>> &final_exec_pipelines;
			ExecCtx base_ctx;
			uint64_t total_shared_init_ns = 0;
			uint64_t total_attach_ns = 0;
			uint64_t total_exec_ns = 0;
			uint32_t epoch_counter = 0;
			PgString accumulated_epoch_stats;

			EpochRunnerImpl(QueryDesc *qd, PgYaapQueryState *st, PipelineSharedControl *ctl,
			                DsmTaskQueue *q, dsa_area *d, MemoryContext lm, LeaderCleanupState &cl,
			                const PgVector<BackgroundWorkerHandle *> &h, AbstractLeaderOutputSession &ls,
			                uint32 we, bool lp, int lei, const char **fr,
			                yaap::core::FrozenCompiledPlan &fpi,
			                PgVector<std::unique_ptr<Pipeline>> &fep, ExecCtx bc)
				: queryDesc(qd), state(st), control(ctl), queue(q), dsa_val(d), leader_mcxt_val(lm),
				  cleanup(cl), handles(h), leader_session(ls), wait_event_id(we),
				  leader_participates(lp), leader_exec_idx(lei), failure_reason(fr),
				  final_plan_image(fpi), final_exec_pipelines(fep), base_ctx(bc),
				  accumulated_epoch_stats(PgMemoryContextAllocator<char>(lm)) {}

			ExecCtx &leader_ctx() override { return base_ctx; }
			dsa_area *dsa() override { return dsa_val; }
			MemoryContext leader_mcxt() override { return leader_mcxt_val; }

			bool RunPreparedPlan(yaap::core::FrozenCompiledPlan epoch_plan,
			                     MemoryContext bundle_mcxt,
			                     bool is_final_output_epoch,
			                     const ExternalSpoolMap *external_spools = nullptr)
			{
				++epoch_counter;
				using Clock = std::chrono::steady_clock;
				const auto t_shared_start = Clock::now();
				ExecCtx epoch_ctx{bundle_mcxt, dsa_val, LEADER_WORKER_INDEX, control};
				control->active_exclusive_run = INVALID_EVENT_ID;
				yaap::postgres::InvokePgKernelCall([&]() {
					TaskScheduler::BuildEvents(epoch_plan.data(), epoch_plan.size(), epoch_ctx);
				});

				const void *plan_image_base = (is_final_output_epoch && DsaPointerIsValid(control->plan_image_aligned_dp))
					? ResolvePlanImageBase(dsa_val, control)
					: PublishPlanImage(epoch_plan, dsa_val, control, external_spools);
				if (is_final_output_epoch && !leader_session.started())
				{
					uint32_t output_meta_pipeline_id = 0;
					const SchemaDescriptor *out_schema = nullptr;
					const TupleDataLayout *out_layout = nullptr;
					dsa_pointer out_layout_dp = InvalidDsaPointer;
					dsa_pointer out_payload_dp = InvalidDsaPointer;
					if (FindPublishedOutputSink(dsa_val, control,
					                            output_meta_pipeline_id,
					                            out_schema,
					                            out_layout,
					                            out_layout_dp,
					                            out_payload_dp))
					{
						leader_session.Init(
							epoch_ctx,
							queryDesc,
							control,
							queue,
							output_meta_pipeline_id,
							!handles.empty(),
							out_schema,
							out_layout,
							out_layout_dp,
							out_payload_dp);
						leader_session.Startup();
					}
				}
				const uint32_t plan_image_bytes = epoch_plan.size();
				const auto t_attach_start = Clock::now();
				total_shared_init_ns += static_cast<uint64_t>(
					std::chrono::duration_cast<std::chrono::nanoseconds>(t_attach_start - t_shared_start).count());

				const uint32_t next_epoch =
					EpochStateEpoch(pg_atomic_read_u32(&control->epoch_state)) + 1u;
				if (next_epoch >= (1u << 31))
					YAAP_ERROR("pg_yaap: pipeline epoch counter overflow");
				pg_atomic_write_membarrier_u32(&control->epoch_state,
				                               EpochStateValue(next_epoch, EpochPhase::ACTIVE));
				if (!handles.empty())
					WakeStartedWorkers(handles);

				{
				ExecCtx attach_ctx{
					bundle_mcxt,
					dsa_val,
					leader_participates ? leader_exec_idx : LEADER_WORKER_INDEX,
					control};
				if (leader_participates && is_final_output_epoch)
				{
					attach_ctx.poll_leader_arg = &leader_session;
					attach_ctx.poll_leader_hook = [](void *arg) {
						(void) static_cast<AbstractLeaderOutputSession *>(arg)->DrainReadyRingSlots();
					};
				}
				BindRuntimeParamsToExecCtx(attach_ctx, dsa_val, control);
				PgVector<std::unique_ptr<Pipeline>> exec_pipelines{
					PgMemoryContextAllocator<std::unique_ptr<Pipeline>>(bundle_mcxt)};
				AttachOperatorKernels(plan_image_base, plan_image_bytes, control, attach_ctx, exec_pipelines);
				const auto t_exec_start = Clock::now();
				total_attach_ns += static_cast<uint64_t>(
					std::chrono::duration_cast<std::chrono::nanoseconds>(t_exec_start - t_attach_start).count());

				PipelineDsmLookup<Pipeline> exec_lookup(bundle_mcxt);
				for (auto &p : exec_pipelines)
				{
					if (is_final_output_epoch && p != nullptr && p->sink != nullptr)
						p->sink->BindLeaderOutputSession(&leader_session);
					exec_lookup.Register(p->id, p.get());
				}

				if (leader_participates)
				{
					WorkerTaskRuntime leader_rt{attach_ctx, control};
					leader_rt.poll_leader_arg = &leader_session;
					leader_rt.poll_leader_hook = [](void *arg) {
						(void) static_cast<AbstractLeaderOutputSession *>(arg)->DrainReadyRingSlots();
					};
					TaskScheduler scheduler(leader_rt.exec_ctx, *queue, exec_lookup);
					yaap::postgres::InvokePgKernelCall([&]() { (void) scheduler.Advance(); });
					struct LeaderEpochHooks {
						PipelineSharedControl *control;
						const PgVector<BackgroundWorkerHandle *> &handles;
						LeaderCleanupState &cleanup;
						AbstractLeaderOutputSession &leader_session;
						bool is_final_output_epoch;

						bool PollAndShouldStop() const {
							CheckWorkerFailure(control, handles, cleanup);
							if (is_final_output_epoch)
								(void) leader_session.DrainReadyRingSlots();
							return pg_atomic_read_membarrier_u32(&control->events_remaining) == 0;
						}
						bool PollWhileEmptyAndShouldStop() const {
							CheckWorkerFailure(control, handles, cleanup);
							if (is_final_output_epoch)
								(void) leader_session.DrainReadyRingSlots();
							return pg_atomic_read_membarrier_u32(&control->events_remaining) == 0;
						}
						bool OnPostmasterDeath() const {
							cleanup.control = control;
							ShutdownAndDestroy(cleanup);
							proc_exit(1);
							return true;
						}
						bool ShouldAbortBeforeDequeue() const { return false; }
						bool IsCancelled() const { return false; }
						void OnTaskCompleted() const {
							if (is_final_output_epoch)
								(void) leader_session.DrainReadyRingSlots();
						}
						void OnTaskException() const {}
					};
					RunEpochTaskWorkerLoop(leader_rt, *queue, exec_lookup, scheduler,
					                       static_cast<uint32_t>(leader_exec_idx),
					                       wait_event_id,
					                       LeaderEpochHooks{control, handles, cleanup,
					                                        leader_session, is_final_output_epoch});
				}
				else
				{
					TaskScheduler leader_sched(attach_ctx, *queue, exec_lookup);
					if (!yaap::postgres::InvokePgKernelCall([&]() { return leader_sched.Advance(); }))
						queue->WakeRegisteredWorkers();

					for (;;)
					{
						ResetLatch(MyLatch);
						yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });

						CheckWorkerFailure(control, handles, cleanup);
						if (is_final_output_epoch)
							(void) leader_session.DrainReadyRingSlots();
						if (pg_atomic_read_membarrier_u32(&control->events_remaining) == 0)
							break;
						yaap::postgres::InvokePgKernelCall([&]() { (void) leader_sched.Advance(); });
						if (pg_atomic_read_membarrier_u32(&control->events_remaining) == 0)
							break;
						if (is_final_output_epoch)
							(void) leader_session.DrainReadyRingSlots();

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

				total_exec_ns += static_cast<uint64_t>(
					std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t_exec_start).count());
				const uint32_t closing_epoch =
					EpochStateEpoch(pg_atomic_read_u32(&control->epoch_state));
				(void) pg_atomic_exchange_u32(&control->epoch_state,
				                              EpochStateValue(closing_epoch, EpochPhase::IDLE));
				if (!handles.empty())
				{
					WakeStartedWorkers(handles);
					while (pg_atomic_read_membarrier_u32(&control->workers_in_epoch) != 0)
					{
						ResetLatch(MyLatch);
						yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
						CheckWorkerFailure(control, handles, cleanup);
						if (pg_atomic_read_membarrier_u32(&control->workers_in_epoch) == 0)
							break;
						auto barrier_wait = YaapTraceWaitBegin(
							YaapTraceCategory::SYNC,
							YaapTraceWaitKind::EPOCH_BARRIER,
							epoch_counter);
						int rc = WaitLatch(MyLatch,
						                   WL_LATCH_SET | WL_EXIT_ON_PM_DEATH | WL_TIMEOUT,
						                   100,
						                   wait_event_id);
						YaapTraceWaitEnd(&barrier_wait);
						if (rc & WL_POSTMASTER_DEATH)
						{
							cleanup.control = control;
							ShutdownAndDestroy(cleanup);
							proc_exit(1);
						}
					}
				}
				control->active_exclusive_run = INVALID_EVENT_ID;

				if (is_final_output_epoch)
				{
					final_plan_image = std::move(epoch_plan);
					final_exec_pipelines = std::move(exec_pipelines);
				}
				else
				{
					if (control->instrument_enabled != 0)
					{
						FormatEpochPipelineStats(plan_image_base, plan_image_bytes,
						                         dsa_val, control,
						                         /*include_epoch_header=*/true,
						                         epoch_counter,
						                         accumulated_epoch_stats);
					}
					ReleaseOperatorsAtQueryEnd(epoch_ctx, exec_pipelines);
				}
				} /* exec_lookup & exec_pipelines destruct while bundle_mcxt is alive */

				if (!is_final_output_epoch)
				{
					epoch_plan = yaap::core::FrozenCompiledPlan{};
					yaap::postgres::InvokePgKernelCall([&]() {
						if (DsaPointerIsValid(control->event_states_root))
						{
							dsa_free(dsa_val, control->event_states_root);
							control->event_states_root = InvalidDsaPointer;
						}
						if (DsaPointerIsValid(control->event_successors_root))
						{
							dsa_free(dsa_val, control->event_successors_root);
							control->event_successors_root = InvalidDsaPointer;
						}
						if (DsaPointerIsValid(control->event_drain_order_root))
						{
							dsa_free(dsa_val, control->event_drain_order_root);
							control->event_drain_order_root = InvalidDsaPointer;
						}
						if (DsaPointerIsValid(control->meta_pipeline_states_root))
						{
							dsa_free(dsa_val, control->meta_pipeline_states_root);
							control->meta_pipeline_states_root = InvalidDsaPointer;
						}
						if (DsaPointerIsValid(control->meta_slot_locks_root))
						{
							dsa_free(dsa_val, control->meta_slot_locks_root);
							control->meta_slot_locks_root = InvalidDsaPointer;
						}
						control->event_count = 0;
						control->meta_pipeline_count = 0;
						FreePublishedPlanImage(dsa_val, control);
						MemoryContextSwitchTo(leader_mcxt_val);
						MemoryContextDelete(bundle_mcxt);
						dsa_trim(dsa_val);
					});
					yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
				}
				return true;
			}

			bool RunEpoch(yaap::core::FrozenCompiledPlan epoch_plan,
			              bool is_final_output_epoch,
			              const ExternalSpoolMap *external_spools = nullptr) override
			{
				if (epoch_plan.empty())
				{
					if (failure_reason != nullptr)
						*failure_reason = "pg_yaap: epoch compiled plan is empty";
					return false;
				}
				MemoryContext target_mcxt = is_final_output_epoch
					? leader_mcxt_val
					: yaap::postgres::InvokePgKernelCall([&]() {
						  return AllocSetContextCreate(leader_mcxt_val, "pg_yaap leader epoch", ALLOCSET_DEFAULT_SIZES);
					  });
				MemoryContextSwitchTo(target_mcxt);
				const bool ok = RunPreparedPlan(std::move(epoch_plan), target_mcxt, is_final_output_epoch, external_spools);
				MemoryContextSwitchTo(leader_mcxt_val);
				return ok;
			}
		};

		EpochRunnerImpl runner(queryDesc, state, control, queue, dsa, leader_mcxt,
		                       cleanup, handles, leader_session, wait_event_id,
		                       leader_participates, leader_exec_idx, failure_reason,
		                       final_plan_image, final_exec_pipelines, base_leader_ctx);

		bool run_ok = false;
		if (!initial_plan.empty())
			run_ok = runner.RunPreparedPlan(std::move(initial_plan), leader_mcxt, true);
		else
			run_ok = driver(runner);

		if (leader_participates)
		{
			YAAP_TRACE_INSTANT(YaapTraceEventType::WORKER_EXIT,
			                   YaapTraceCategory::EXECUTION,
			                   YAAP_TRACE_INVALID_ID,
			                   YAAP_TRACE_INVALID_ID,
			                   0);
			YaapTraceDetachProcess(false);
			YaapTraceAttachProcess(control, dsa, LEADER_WORKER_INDEX, MyProcPid);
		}
		if (leader_snapshot_pushed)
		{
			yaap::postgres::InvokePgKernelCall([]() { PopActiveSnapshot(); });
			leader_snapshot_pushed = false;
		}
		if (!run_ok)
		{
			return FailEarly(failure_reason,
				failure_reason != nullptr && *failure_reason != nullptr
					? *failure_reason
					: "pg_yaap: driver failed",
				cleanup, state);
		}

		SignalShutdownAndWait(cleanup);
		yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
		(void) leader_session.DrainReadyRingSlots();
		if (!final_exec_pipelines.empty())
		{
			ReleaseOperatorsAtQueryEnd(base_leader_ctx, final_exec_pipelines);
			final_exec_pipelines.clear();
		}
		leader_session.Shutdown();


		if (pg_yaap::GetExecRuntimeConfig().trace_execution_path)
		{
			const uint32 jit_compiled = pg_atomic_read_u32(&control->jit_compiled_count);
			const uint32 jit_cache_hits = pg_atomic_read_u32(&control->jit_cache_hit_count);
			const uint32 generic_count = pg_atomic_read_u32(&control->generic_deform_count);
			const uint64 compile_ns = pg_atomic_read_u64(&control->jit_compile_ns);
			if (jit_compiled > 0 || generic_count > 0)
			{
				const char *deform_method = jit_compiled > 0 ? "LLVM JIT" : "Generic";
				elog(DEBUG1,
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

		if (control->instrument_enabled != 0 && state->context != nullptr)
		{
			PgString out{PgMemoryContextAllocator<char>(leader_mcxt)};
			out.reserve(512);
			char hdr_buf[128];
			std::snprintf(hdr_buf, sizeof(hdr_buf),
			              "\nWorkers: %d (bgworkers=%zu, leader=%s)",
			              control->num_workers, handles.size(),
			              leader_participates ? "on" : "off");
			out += hdr_buf;
			if (control->instrument_timing != 0)
			{
				char tbuf[256];
				std::snprintf(tbuf, sizeof(tbuf),
					"\nStages(ms): LogicalOpt=%.3f, PhysPlan=%.3f, PhysCompile=%.3f, RuntimeBind=%.3f, SharedInit=%.3f, Attach=%.3f, Exec=%.3f",
					static_cast<double>(state->plan_logical_opt_ns) / 1e6,
					static_cast<double>(state->plan_physical_plan_ns) / 1e6,
					static_cast<double>(state->plan_physical_compile_ns) / 1e6,
					static_cast<double>(state->exec_runtime_bind_ns) / 1e6,
					static_cast<double>(runner.total_shared_init_ns) / 1e6,
					static_cast<double>(runner.total_attach_ns) / 1e6,
					static_cast<double>(runner.total_exec_ns) / 1e6);
				out += tbuf;
			}
			out += runner.accumulated_epoch_stats;
			const void *plan_base = !final_plan_image.empty()
				? static_cast<const void *>(final_plan_image.data())
				: ResolvePlanImageBase(dsa, control);
			const uint32_t plan_bytes = !final_plan_image.empty()
				? final_plan_image.size()
				: control->plan_image_bytes;
			FormatEpochPipelineStats(plan_base, plan_bytes, dsa, control,
			                         runner.epoch_counter > 1,
			                         runner.epoch_counter,
			                         out);
			state->explain_analyze_stats = yaap::postgres::InvokePgKernelCall([&]() {
				return MemoryContextStrdup(state->context, out.c_str());
			});
		}

		yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
		cleanup.control = nullptr;
		if (jit_exec_active)
		{
			jit_exec_active = false;
			pg_yaap_jit_leave_execution();
		}
		DestroyRuntimeDsm(state);
		state->plan_mode = PG_YAAP_PLAN_NONE;
		yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
		return true;
		});
	}
	PG_CATCH();
	{
		/* Capture the primary query error into its own TopMemoryContext child
		 * under an isolated PG_TRY before any teardown call can invoke
		 * FlushErrorState() (e.g. trace export or InvokePgCleanupNoThrow) or
		 * fail with OOM inside leader_mcxt. */
		const int fallback_sqlstate = geterrcode();
		ErrorData *query_error = yaap::postgres::CaptureErrorDataInOwnContext();
		FlushErrorState();
		/* Switch out of ErrorContext immediately so teardown allocations stay
		 * in leader_mcxt (never ErrorContext, edata_mcxt, or a surviving caller
		 * subtransaction context). Switch back to old_mcxt before rethrowing. */
		MemoryContextSwitchTo(leader_mcxt);
		pg_yaap::HoldInterrupts();
		if (leader_snapshot_pushed)
		{
			leader_snapshot_pushed = false;
			yaap::postgres::InvokePgCleanupNoThrow([]() { PopActiveSnapshot(); });
		}
		leader_session.CleanupOnError();
		state->parallel_plan = nullptr;
		state->plan_mode = PG_YAAP_PLAN_NONE;
		/* Only touch DSM-resident control/DSA when runtime_dsm is still mapped;
		 * DestroyRuntimeDsm may have already unmapped it before the throw. */
		PipelineSharedControl *error_control = nullptr;
		dsa_area *error_dsa = (state->runtime_dsm != nullptr) ? state->runtime_dsa : nullptr;
		if (state->runtime_dsm != nullptr)
		{
			yaap::postgres::InvokePgCleanupNoThrow([&]() {
				shm_toc *error_toc = shm_toc_attach(
					PIPELINE_DSM_MAGIC, dsm_segment_address(state->runtime_dsm));
				if (error_toc != nullptr)
					error_control = static_cast<PipelineSharedControl *>(
						shm_toc_lookup(error_toc, PIPELINE_DSM_KEY_CONTROL, true));
			});
		}
		cleanup.control = error_control;
		yaap::postgres::InvokePgCleanupNoThrow([&]() {
			SignalShutdownAndWaitRaw(cleanup, true);
		});
		if (cleanup.parallel_mode)
		{
			cleanup.parallel_mode = false;
			yaap::postgres::InvokePgCleanupNoThrow([]() { ExitParallelMode(); });
		}
		YaapTraceCollectAndExport(error_control, error_dsa, false);
		cleanup.control = nullptr;
		if (cleanup.state != nullptr)
			DestroyRuntimeDsm(cleanup.state);
		/* ReThrow skips operator destructors. Drain the raw-pointer
		 * registry before transaction abort releases its ResourceOwner. */
		if (jit_exec_active)
		{
			jit_exec_active = false;
			pg_yaap_jit_leave_execution();
		}
		yaap::core::decimal_special::RestoreState(saved_dec_special);
		/*
		 * Bug L: do NOT DestroyLeaderMemoryContext here. ReThrow
		 * longjmps over C++ destructors, so PgVector containers above
		 * never pfree(). leader_mcxt is a child of the caller's context
		 * and dies on AbortCurrentTransaction / ExecutorEnd cleanup;
		 * switch CurrentMemoryContext back to old_mcxt for subxact callers.
		 */
		MemoryContextSwitchTo(old_mcxt);
		pg_yaap::ResumeInterrupts();
		yaap::postgres::ReThrowTopMemoryErrorData(query_error, fallback_sqlstate);
	}
	PG_END_TRY();
	if (jit_exec_active)
	{
		jit_exec_active = false;
		pg_yaap_jit_leave_execution();
	}
	return success;
}

}  /* namespace */

bool
PgYaapPipelineRun(QueryDesc *queryDesc,
                  PgYaapQueryState *state,
                  const char **failure_reason)
{
	if (failure_reason != nullptr)
		*failure_reason = nullptr;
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
	std::unique_ptr<QueryCompiledPlanHolder> owned_plan(
		static_cast<QueryCompiledPlanHolder *>(state->parallel_plan));
	state->parallel_plan = nullptr;
	yaap::core::FrozenCompiledPlan initial_plan = std::move(owned_plan->plan);
	owned_plan.reset();
	return RunPipelineEngineInternal(
		queryDesc, state, std::move(initial_plan), {}, failure_reason);
}

bool
PgYaapPipelineRunWithDriver(QueryDesc *queryDesc,
                            PgYaapQueryState *state,
                            CallableRef<bool(PipelineEpochRunner &)> driver,
                            const char **failure_reason)
{
	if (failure_reason != nullptr)
		*failure_reason = nullptr;
	if (!driver)
	{
		if (failure_reason != nullptr)
			*failure_reason = "pg_yaap: missing pipeline epoch driver";
		return false;
	}
	return RunPipelineEngineInternal(queryDesc, state, yaap::core::FrozenCompiledPlan{}, driver, failure_reason);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
