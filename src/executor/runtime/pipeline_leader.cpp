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

#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/meta_pipeline.hpp"
#include "runtime/physical_operator.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/pipeline_dsm_lookup.hpp"
#include "runtime/pipeline_leader.hpp"
#include "runtime/execution_trace.hpp"
#include "common/query_state.hpp"
#include "runtime/runtime_dsm.hpp"
#include "runtime/task.hpp"
#include "runtime/task_scheduler.hpp"
#include "operators/sink/output_sink.hpp"
#include "common/pipeline_types.hpp"

extern "C" {
#include "tcop/dest.h"
}

#include "postgres/compat/pg_yaap_guc.h"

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
SignalShutdownAndWait(LeaderCleanupState &cleanup,
					  bool terminate_workers = false)
{
	if (cleanup.control != nullptr)
		pg_atomic_write_u32(&cleanup.control->shutdown_requested, 1u);

	if (cleanup.parallel_context != nullptr)
	{
		if (!terminate_workers)
		{
			if (cleanup.handles != nullptr)
				WakeStartedWorkers(*cleanup.handles);
			WaitForParallelWorkersToFinish(cleanup.parallel_context);
		}
		DestroyParallelContext(cleanup.parallel_context);
		cleanup.parallel_context = nullptr;
	}
	if (cleanup.parallel_mode)
	{
		ExitParallelMode();
		cleanup.parallel_mode = false;
	}

	/* Invariant: DSA stays mapped after this returns. The success path drains
	 * the global TDC via OutputSink::EmitGlobalTdcToDest after worker join,
	 * which dereferences DSA-resident schema/layout/payload. Destruction is
	 * the caller's responsibility (see ShutdownAndDestroy below). */
}

static void
ShutdownAndDestroy(LeaderCleanupState &cleanup,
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
		  LeaderCleanupState &cleanup,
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
	PgVector<PhysicalOperator *> seen_ptrs{PgMemoryContextAllocator<PhysicalOperator *>(ctx.mcxt)};
	auto visit = [&](PhysicalOperator *op) {
		if (op == nullptr)
			return;
		const OpDescriptor *desc = GetOperatorDescriptor(op);
		if (desc != nullptr && desc->operator_id != kInvalidRuntimeId)
		{
			if (std::find(seen_ids.begin(), seen_ids.end(), desc->operator_id) != seen_ids.end())
				return;
			seen_ids.push_back(desc->operator_id);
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
		for (PhysicalOperator *op : pipeline_uptr->ops)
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
	ereport(ERROR, (errmsg("pg_yaap parallel worker exited unexpectedly")));
}

static OutputSink *
FindBundleOutputSink(MetaPipelineBundle &bundle, uint32_t &out_run_event_id)
{
	out_run_event_id = 0;
	for (size_t i = 0; i < bundle.pipelines.size(); ++i)
	{
		Pipeline *p = bundle.pipelines[i].get();
		if (p != nullptr && p->sink != nullptr &&
			p->sink->type() == PhysicalOperatorType::OUTPUT)
		{
			out_run_event_id = static_cast<uint32_t>(p->id) * 3u;
			return static_cast<OutputSink *>(p->sink);
		}
	}
	return nullptr;
}

static bool
RunPipelineEngineInternal(QueryDesc *queryDesc,
                          PgYaapQueryState *state,
                          std::unique_ptr<PhysicalOperator> initial_single_root,
                          const std::function<bool(PipelineEpochRunner &)> &driver,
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
	if (!initial_single_root && !driver)
	{
		if (failure_reason != nullptr)
			*failure_reason = "pg_yaap: parallel_plan is null";
		return false;
	}

	MemoryContext old_mcxt = CurrentMemoryContext;
	MemoryContext leader_mcxt = AllocSetContextCreate(CurrentMemoryContext,
									 "pg_yaap leader",
									 ALLOCSET_DEFAULT_SIZES);
	MemoryContextSwitchTo(leader_mcxt);

	LeaderMemoryContextGuard mcxt_guard{old_mcxt, leader_mcxt};

	LeaderCleanupState cleanup{};
	cleanup.state = state;

	yaap::core::FrozenCompiledPlan final_plan_image;
	PgVector<std::unique_ptr<Pipeline>> final_exec_pipelines{
		PgMemoryContextAllocator<std::unique_ptr<Pipeline>>(leader_mcxt)};
	std::unique_ptr<MetaPipelineBundle> prebuilt_bundle;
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
	LeaderOutputSession leader_session;

	bool success = false;
	PG_TRY();
	{
		/* Return from the lambda, then restore PG exception stacks at END_TRY. */
		success = yaap::postgres::InvokeWithCppToPgBridge([&]() -> bool {
		if (wait_event_id == 0)
			wait_event_id = WaitEventExtensionNew("pg_yaap leader");
		cleanup.wait_event_id = wait_event_id;

		if (initial_single_root != nullptr)
		{
			if (pg_yaap_trace_execution_path)
				elog(LOG, "pg_yaap pipeline leader: before MetaPipeline::Build");
			prebuilt_bundle = MetaPipeline::Build(std::move(initial_single_root));
			if (prebuilt_bundle == nullptr)
				return FailEarly(failure_reason, "pg_yaap: MetaPipeline::Build returned null", cleanup, state);
			if (prebuilt_bundle->pipelines.empty())
				return FailEarly(failure_reason, "pg_yaap: BuildPipelines produced no pipelines", cleanup, state);
			for (size_t i = 0; i < prebuilt_bundle->pipelines.size(); ++i)
				Assert(prebuilt_bundle->pipelines[i]->id == static_cast<PipelineId>(i));
			if (pg_yaap_trace_execution_path)
				elog(LOG, "pg_yaap pipeline leader: built pipelines=%zu", prebuilt_bundle->pipelines.size());
		}

		const int bgworker_count = pg_yaap_parallel_max_workers;
		if (bgworker_count <= 0)
			return FailEarly(failure_reason, "pg_yaap: pg_yaap.parallel_max_workers must be >= 1", cleanup, state);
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

		cleanup.control = control;
		yaap::core::decimal_special::ScopedAttach decimal_special_scope(
			pipeline::DecimalSpecialSharedFlag(control));

		Assert(control != nullptr);
		Assert(dsa != nullptr);
		Assert(queue != nullptr);
		Assert(control->magic == PIPELINE_DSM_MAGIC);
		Assert(control->leader_pid == MyProcPid);

		const bool dest_needs_pre_parallel_startup =
			(queryDesc->dest != nullptr &&
			 queryDesc->dest->mydest != DestRemote &&
			 queryDesc->dest->mydest != DestRemoteSimple &&
			 queryDesc->dest->mydest != DestRemoteExecute &&
			 queryDesc->dest->mydest != DestNone &&
			 queryDesc->dest->mydest != DestDebug &&
			 queryDesc->dest->mydest != DestTuplestore);
		const bool force_leader_only = state->requires_leader_only ||
			(prebuilt_bundle == nullptr && dest_needs_pre_parallel_startup);
		control->num_workers = force_leader_only ? 1 : bgworker_count;
		Snapshot leader_snapshot = queryDesc != nullptr ? queryDesc->snapshot : nullptr;
		if (leader_snapshot == nullptr)
			return FailEarly(failure_reason, "pg_yaap: query has no snapshot to share with workers", cleanup, state);

		const bool inst_enabled = (queryDesc != nullptr && queryDesc->instrument_options != 0);
		const bool inst_timing = inst_enabled && ((queryDesc->instrument_options & INSTRUMENT_TIMER) != 0);
		control->instrument_enabled = inst_enabled ? 1 : 0;
		control->instrument_timing = inst_timing ? 1 : 0;
		state->explain_analyze_stats = nullptr;

		pg_atomic_init_u32(&control->plan_epoch, 0);
		pg_atomic_init_u32(&control->epoch_active, 0);
		pg_atomic_init_u32(&control->workers_in_epoch, 0);
		pg_atomic_init_u32(&control->scheduler_started, 0);
		pg_atomic_init_u32(&control->shutdown_requested, 0);

		ExecCtx base_leader_ctx{leader_mcxt, dsa, LEADER_WORKER_INDEX, control};
		pg_atomic_write_u32(&control->trace_execution_path,
							 pg_yaap_trace_execution_path ? 1u : 0u);
		YaapTraceInitQuery(control, dsa, static_cast<uint32_t>(control->num_workers));
		YaapTraceScope query_trace_scope = YaapTraceBegin(
			YaapTraceEventType::QUERY_EXECUTE, YaapTraceCategory::EXECUTION);

		const int target_bgworkers = force_leader_only
			? 0
			: (pg_yaap_leader_participation ? std::max(0, bgworker_count - 1) : bgworker_count);
		const char *lib_path = (pg_yaap_bgworker_library_path[0] != '\0')
			? pg_yaap_bgworker_library_path
			: "pg_yaap";

		if (prebuilt_bundle != nullptr)
		{
			uint32_t output_run_event_id = 0;
			OutputSink *bundle_output_sink = FindBundleOutputSink(*prebuilt_bundle, output_run_event_id);
			if (bundle_output_sink != nullptr)
			{
				leader_session.Init(
					base_leader_ctx,
					queryDesc,
					control,
					queue,
					output_run_event_id,
					target_bgworkers > 0,
					bundle_output_sink->input_schema_dp(),
					bundle_output_sink->layout_dp(),
					bundle_output_sink->shared_payload_dp());
				bundle_output_sink->BindLeaderOutputSession(&leader_session);
				leader_session.Startup();
			}
		}

		auto *ready_array = static_cast<pg_atomic_uint32 *>(
			shm_toc_lookup(toc, PIPELINE_DSM_KEY_WORKER_READY, false));
		Assert(ready_array != nullptr);

		if (target_bgworkers > 0)
		{
			EnterParallelMode();
			cleanup.parallel_mode = true;
			ParallelContext *pcxt = CreateParallelContext(lib_path,
				"pg_yaap_parallel_worker_main", target_bgworkers);
			cleanup.parallel_context = pcxt;
			shm_toc_estimate_chunk(&pcxt->estimator, sizeof(dsm_handle));
			shm_toc_estimate_keys(&pcxt->estimator, 1);
			PushActiveSnapshot(leader_snapshot);
			PG_TRY();
			{
				InitializeParallelDSM(pcxt);
			}
			PG_FINALLY();
			{
				PopActiveSnapshot();
			}
			PG_END_TRY();
			dsm_handle *runtime_handle = static_cast<dsm_handle *>(shm_toc_allocate(pcxt->toc, sizeof(dsm_handle)));
			*runtime_handle = dsm_segment_handle(state->runtime_dsm);
			shm_toc_insert(pcxt->toc, kRuntimeDsmTocKey, runtime_handle);
			LaunchParallelWorkers(pcxt);
			for (int i = 0; i < pcxt->nworkers_launched; ++i)
				handles.push_back(pcxt->worker[i].bgwhandle);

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

				while (pg_atomic_read_membarrier_u32(&ready_array[worker_idx]) == 0)
				{
					ResetLatch(MyLatch);
					CHECK_FOR_INTERRUPTS();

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

		const bool leader_participates = force_leader_only || pg_yaap_leader_participation ||
			handles.empty();
		leader_session.SetRingNeeded(!handles.empty());

		int leader_exec_idx = LEADER_WORKER_INDEX;
		if (leader_participates)
		{
			leader_exec_idx = static_cast<int>(registered_pids.size());
			registered_pids.push_back(MyProcPid);
		}

		control->num_workers = static_cast<int>(registered_pids.size());
		if (pg_yaap_trace_execution_path)
			elog(LOG, "pg_yaap pipeline leader: workers requested=%d ready=%d leader_exec=%d",
				bgworker_count, control->num_workers, leader_participates ? 1 : 0);

		queue->RegisterWorkerPids(registered_pids.data(),
						 static_cast<uint32>(registered_pids.size()));
		queue->EnableSleepTracking();

		PushActiveSnapshot(leader_snapshot);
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
			LeaderOutputSession &leader_session;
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

			EpochRunnerImpl(QueryDesc *qd, PgYaapQueryState *st, PipelineSharedControl *ctl,
			                DsmTaskQueue *q, dsa_area *d, MemoryContext lm, LeaderCleanupState &cl,
			                const PgVector<BackgroundWorkerHandle *> &h, LeaderOutputSession &ls,
			                uint32 we, bool lp, int lei, const char **fr,
			                yaap::core::FrozenCompiledPlan &fpi,
			                PgVector<std::unique_ptr<Pipeline>> &fep, ExecCtx bc)
				: queryDesc(qd), state(st), control(ctl), queue(q), dsa_val(d), leader_mcxt_val(lm),
				  cleanup(cl), handles(h), leader_session(ls), wait_event_id(we),
				  leader_participates(lp), leader_exec_idx(lei), failure_reason(fr),
				  final_plan_image(fpi), final_exec_pipelines(fep), base_ctx(bc) {}

			ExecCtx &leader_ctx() override { return base_ctx; }
			dsa_area *dsa() override { return dsa_val; }
			MemoryContext leader_mcxt() override { return leader_mcxt_val; }

			bool RunPreparedBundle(std::unique_ptr<MetaPipelineBundle> epoch_bundle,
			                       MemoryContext bundle_mcxt,
			                       bool is_final_output_epoch)
			{
				using Clock = std::chrono::steady_clock;
				const auto t_shared_start = Clock::now();
				ExecCtx epoch_ctx{bundle_mcxt, dsa_val, LEADER_WORKER_INDEX, control};
				yaap::core::FrozenCompiledPlan epoch_plan = CompilePlanImage(*epoch_bundle, dsa_val);
				control->active_exclusive_run = INVALID_EVENT_ID;
				TaskScheduler::BuildEvents(*epoch_bundle, epoch_ctx);

				if (is_final_output_epoch && !leader_session.started())
				{
					uint32_t output_run_event_id = 0;
					OutputSink *bundle_output_sink = FindBundleOutputSink(*epoch_bundle, output_run_event_id);
					if (bundle_output_sink != nullptr)
					{
						leader_session.Init(
							epoch_ctx,
							queryDesc,
							control,
							queue,
							output_run_event_id,
							!handles.empty(),
							bundle_output_sink->input_schema_dp(),
							bundle_output_sink->layout_dp(),
							bundle_output_sink->shared_payload_dp());
						bundle_output_sink->BindLeaderOutputSession(&leader_session);
						leader_session.Startup();
					}
				}

				/* Transient MetaPipelineBundle is no longer needed once compiled. */
				epoch_bundle.reset();

				const bool publish_to_dsa = !handles.empty();
				const void *plan_image_base = PublishPlanImage(
					epoch_plan, dsa_val, control, publish_to_dsa);
				const uint32_t plan_image_bytes = epoch_plan.size();
				const auto t_attach_start = Clock::now();
				total_shared_init_ns += static_cast<uint64_t>(
					std::chrono::duration_cast<std::chrono::nanoseconds>(t_attach_start - t_shared_start).count());

				pg_atomic_write_membarrier_u32(&control->scheduler_started, 1);
				pg_atomic_add_fetch_u32(&control->plan_epoch, 1);
				pg_atomic_write_membarrier_u32(&control->epoch_active, 1);
				if (!handles.empty())
					WakeStartedWorkers(handles);

				{
				ExecCtx attach_ctx{
					bundle_mcxt,
					dsa_val,
					leader_participates ? leader_exec_idx : LEADER_WORKER_INDEX,
					control};
				if (dsa_val != nullptr && control != nullptr &&
					control->num_runtime_params > 0 &&
					DsaPointerIsValid(control->runtime_params_root))
				{
					attach_ctx.runtime_params.entries = static_cast<const yaap::core::RuntimeParamEntry *>(
						dsa_get_address(dsa_val, control->runtime_params_root));
					attach_ctx.runtime_params.count = control->num_runtime_params;
					if (control->runtime_param_str_bytes > 0 &&
						DsaPointerIsValid(control->runtime_param_str_root))
					{
						attach_ctx.runtime_params.str_blob = static_cast<const char *>(
							dsa_get_address(dsa_val, control->runtime_param_str_root));
						attach_ctx.runtime_params.str_blob_len = control->runtime_param_str_bytes;
					}
				}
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
					WorkerTaskRuntime leader_rt;
					leader_rt.exec_ctx = attach_ctx;
					leader_rt.control = control;
					leader_rt.poll_leader_arg = &leader_session;
					leader_rt.poll_leader_hook = [](void *arg) {
						(void) static_cast<LeaderOutputSession *>(arg)->DrainReadyRingSlots();
					};
					TaskScheduler scheduler(leader_rt.exec_ctx, *queue, exec_lookup);

					scheduler.Advance();
					for (;;)
					{
						ResetLatch(MyLatch);
						CHECK_FOR_INTERRUPTS();
						CheckWorkerFailure(control, handles, cleanup);
						if (is_final_output_epoch)
							(void) leader_session.DrainReadyRingSlots();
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
							CheckWorkerFailure(control, handles, cleanup);
							if (is_final_output_epoch)
								(void) leader_session.DrainReadyRingSlots();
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
						if (is_final_output_epoch)
							(void) leader_session.DrainReadyRingSlots();
					}
					queue->SetWorkerSleeping(static_cast<uint32_t>(leader_exec_idx), false);
				}
				else
				{
					TaskScheduler leader_sched(attach_ctx, *queue, exec_lookup);
					if (!leader_sched.Advance())
						queue->WakeRegisteredWorkers();

					for (;;)
					{
						ResetLatch(MyLatch);
						CHECK_FOR_INTERRUPTS();

						CheckWorkerFailure(control, handles, cleanup);
						if (is_final_output_epoch)
							(void) leader_session.DrainReadyRingSlots();
						if (pg_atomic_read_membarrier_u32(&control->events_remaining) == 0)
							break;
						(void) leader_sched.Advance();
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
				(void) pg_atomic_exchange_u32(&control->epoch_active, 0);
				pg_atomic_write_membarrier_u32(&control->scheduler_started, 0);
				if (!handles.empty())
				{
					WakeStartedWorkers(handles);
					while (pg_atomic_read_membarrier_u32(&control->workers_in_epoch) != 0)
					{
						ResetLatch(MyLatch);
						CHECK_FOR_INTERRUPTS();
						CheckWorkerFailure(control, handles, cleanup);
						if (pg_atomic_read_membarrier_u32(&control->workers_in_epoch) == 0)
							break;
						int rc = WaitLatch(MyLatch,
						                   WL_LATCH_SET | WL_EXIT_ON_PM_DEATH | WL_TIMEOUT,
						                   100,
						                   wait_event_id);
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
					ReleaseOperatorsAtQueryEnd(epoch_ctx, exec_pipelines);
				}
				} /* exec_lookup & exec_pipelines destruct while bundle_mcxt is alive */

				if (!is_final_output_epoch)
				{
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
					FreePublishedPlanImage(dsa_val, epoch_plan.data(), epoch_plan.size(), control);
					epoch_plan = yaap::core::FrozenCompiledPlan{};
					MemoryContextSwitchTo(leader_mcxt_val);
					MemoryContextDelete(bundle_mcxt);
					dsa_trim(dsa_val);
					CHECK_FOR_INTERRUPTS();
				}
				return true;
			}

			bool RunEpoch(std::unique_ptr<PhysicalOperator> epoch_root,
			              bool is_final_output_epoch) override
			{
				if (!epoch_root)
				{
					if (failure_reason != nullptr)
						*failure_reason = "pg_yaap: epoch physical plan is null";
					return false;
				}
				MemoryContext target_mcxt = is_final_output_epoch
					? leader_mcxt_val
					: AllocSetContextCreate(leader_mcxt_val, "pg_yaap leader epoch", ALLOCSET_DEFAULT_SIZES);
				MemoryContext prev_mcxt = MemoryContextSwitchTo(target_mcxt);
				auto epoch_bundle = MetaPipeline::Build(std::move(epoch_root));
				if (epoch_bundle == nullptr || epoch_bundle->pipelines.empty())
				{
					if (failure_reason != nullptr)
						*failure_reason = "pg_yaap: epoch MetaPipeline::Build failed";
					MemoryContextSwitchTo(prev_mcxt);
					if (!is_final_output_epoch)
						MemoryContextDelete(target_mcxt);
					return false;
				}
				for (size_t i = 0; i < epoch_bundle->pipelines.size(); ++i)
					Assert(epoch_bundle->pipelines[i]->id == static_cast<PipelineId>(i));
				const bool ok = RunPreparedBundle(std::move(epoch_bundle), target_mcxt, is_final_output_epoch);
				MemoryContextSwitchTo(leader_mcxt_val);
				return ok;
			}
		};

		EpochRunnerImpl runner(queryDesc, state, control, queue, dsa, leader_mcxt,
		                       cleanup, handles, leader_session, wait_event_id,
		                       leader_participates, leader_exec_idx, failure_reason,
		                       final_plan_image, final_exec_pipelines, base_leader_ctx);

		bool run_ok = false;
		if (prebuilt_bundle != nullptr)
			run_ok = runner.RunPreparedBundle(std::move(prebuilt_bundle), leader_mcxt, true);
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
			PopActiveSnapshot();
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
		CHECK_FOR_INTERRUPTS();
		(void) leader_session.DrainReadyRingSlots();
		if (!final_exec_pipelines.empty())
		{
			ReleaseOperatorsAtQueryEnd(base_leader_ctx, final_exec_pipelines);
			final_exec_pipelines.clear();
		}
		leader_session.Shutdown();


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

		if (control->instrument_enabled != 0 && state->context != nullptr)
		{
			std::string out;
			out.reserve(512);
			out += "\nWorkers: " + std::to_string(control->num_workers) +
				   " (bgworkers=" + std::to_string(handles.size()) +
				   ", leader=" + std::string(leader_participates ? "on" : "off") + ")";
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
			const void *plan_base = !final_plan_image.empty()
				? static_cast<const void *>(final_plan_image.data())
				: ResolvePlanImageBase(dsa, control);
			const uint32_t plan_bytes = !final_plan_image.empty()
				? final_plan_image.size()
				: control->plan_image_bytes;
			if (plan_base != nullptr && plan_bytes >= sizeof(CompiledPlanHeader))
			{
				const auto *hdr = static_cast<const CompiledPlanHeader *>(plan_base);
				const PipelineSpec *pipelines = hdr->pipelines.Resolve(plan_base, plan_bytes);
				const OpDescriptor *stages = hdr->stages.Resolve(plan_base, plan_bytes);
				auto *stage_slots = DsaPointerIsValid(control->stage_slots_root)
					? static_cast<StageExecSlot *>(dsa_get_address(dsa, control->stage_slots_root))
					: nullptr;
				for (uint32_t p = 0; p < hdr->pipelines.count; ++p)
				{
					const PipelineSpec &ps = pipelines[p];
					if (ps.stage_count == 0)
						continue;
					out += "\nPipeline " + std::to_string(ps.pipeline_id) + ": ";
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
						out += "(rows=" + std::to_string(rows) +
							   ", calls=" + std::to_string(calls);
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
			state->explain_analyze_stats = MemoryContextStrdup(state->context, out.c_str());
		}

		CHECK_FOR_INTERRUPTS();
		DestroyRuntimeDsm(state);
		state->plan_mode = PG_YAAP_PLAN_NONE;
		return true;
		});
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
		leader_session.CleanupOnError();
		state->parallel_plan = nullptr;
		state->plan_mode = PG_YAAP_PLAN_NONE;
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
		HOLD_INTERRUPTS();
		SignalShutdownAndWait(cleanup, true);
		YaapTraceCollectAndExport(error_control, error_dsa, false);
		if (cleanup.state != nullptr)
			DestroyRuntimeDsm(cleanup.state);
		/* PG_RE_THROW skips operator destructors. Drain the raw-pointer
		 * registry before transaction abort releases its ResourceOwner. */
		pg_yaap_proc_exit_release_jit_contexts(1, (Datum) 0);
		yaap::core::decimal_special::Detach();
		/*
		 * Bug L: do NOT DestroyLeaderMemoryContext here. PG_RE_THROW
		 * longjmps over C++ destructors, so PgVector containers above
		 * never pfree(). leader_mcxt is a child of the caller's context
		 * and dies on AbortCurrentTransaction / ExecutorEnd cleanup.
		 */
		RESUME_INTERRUPTS();
		ReThrowError(query_error);
	}
	PG_END_TRY();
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
	auto *root = static_cast<PhysicalOperator *>(state->parallel_plan);
	state->parallel_plan = nullptr;
	return RunPipelineEngineInternal(
		queryDesc, state, std::unique_ptr<PhysicalOperator>(root), {}, failure_reason);
}

bool
PgYaapPipelineRunWithDriver(QueryDesc *queryDesc,
                            PgYaapQueryState *state,
                            const std::function<bool(PipelineEpochRunner &)> &driver,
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
	return RunPipelineEngineInternal(queryDesc, state, nullptr, driver, failure_reason);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
