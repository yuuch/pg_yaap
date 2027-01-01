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
#include "pgstat.h"
#include "utils/wait_event.h"  // IWYU pragma: keep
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

#include "common/pg_interrupts.hpp"
#include "common/memory.hpp"  // IWYU pragma: keep
#include "postgres/compat/pg_chunk_allocator.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "common/exec_runtime_config.hpp"
#include "vector/llvmjit_deform_datachunk.h"
#include "runtime/cancel.hpp"
#include "host_adapter_init.h"
#include "pg_runtime_dsm.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/epoch_task_loop.hpp"
#include "runtime/operator_factory.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/pipeline_dsm_lookup.hpp"
#include "runtime/plan_publication.hpp"
#include "buffer_manager/yaap_buffer_shared.hpp"
#include "runtime/execution_trace.hpp"
#include "runtime/task.hpp"
#include "runtime/task_scheduler.hpp"
#include "common/pipeline_types.hpp"

namespace pg_yaap {
namespace pipeline {

extern "C" PGDLLEXPORT void
pg_yaap_parallel_worker_main(dsm_segment *parallel_seg, shm_toc *parallel_toc);

namespace {

static uint32 wait_event_extension = 0;

static inline bool
WorkerShutdownRequested(PipelineSharedControl *ctl,
                        bool force_leader_probe = false)
{
	if (YaapAtomicRead(&ctl->shutdown_requested) != 0)
		return true;
	static uint32_t s_worker_poll_tick = 0;
	if (force_leader_probe || ((++s_worker_poll_tick & 63u) == 0))
		return LatchShutdownIfLeaderDead(ctl);
	return false;
}

static void
ReportWorkerFailure(PipelineSharedControl *ctl)
{
	if (ctl == nullptr)
		return;

	YaapAtomicWriteMembarrier(&ctl->shutdown_requested, 1u);
	WakeProcessByPid(ctl->leader_pid);
}

static inline bool
TryEnterWorkerEpoch(PipelineSharedControl *ctl, uint32_t target_epoch) noexcept
{
	/* Ordering invariant: publish membership BEFORE re-checking epoch_state
	 * so the leader's IDLE store + workers_in_epoch == 0 barrier cannot miss us. */
	YaapAtomicFetchAdd(&ctl->workers_in_epoch, 1);
	if (WorkerShutdownRequested(ctl) ||
	    YaapAtomicReadMembarrier(&ctl->epoch_state) !=
	        EpochStateValue(target_epoch, EpochPhase::ACTIVE))
	{
		if (YaapAtomicSubFetch(&ctl->workers_in_epoch, 1) == 0)
			WakeProcessByPid(ctl->leader_pid);
		return false;
	}
	return true;
}

static inline void
LeaveWorkerEpoch(PipelineSharedControl *ctl) noexcept
{
	if (YaapAtomicSubFetch(&ctl->workers_in_epoch, 1) == 0)
		WakeProcessByPid(ctl->leader_pid);
}

static void
ExecuteWorkerQueryAttached(dsm_segment *seg,
						   shm_toc *toc,
						   PipelineSharedControl *ctl,
						   void *dsa_buf,
						   void *queue_buf,
						   int32_t worker_index,
						   dsa_area *volatile *dsa_out,
						   volatile bool *dsm_detached_out,
						   const buffer::YaapBufferSharedState *volatile *registered_bstate_out)
{
	pg_yaap::SetExecRuntimeConfig(ctl->runtime_config);
	dsa_area *dsa = yaap::postgres::InvokePgKernelCall([&]() {
		/* Allocate struct dsa_area in TopMemoryContext and pin its mapping to
		 * match dsm_pin_mapping(seg), keeping extra dynamic DSA segments under
		 * explicit worker detach control rather than TopTransactionResourceOwner. */
		MemoryContext old_mcxt = MemoryContextSwitchTo(TopMemoryContext);
		dsa_area *attached = dsa_attach_in_place(dsa_buf, seg);
		MemoryContextSwitchTo(old_mcxt);
		dsa_pin_mapping(attached);
		return attached;
	});
	if (dsa_out != nullptr)
		*dsa_out = dsa;
	buffer::YaapBufferSharedState *bstate = nullptr;
	if (DsaPointerIsValid(ctl->buffer_state_root))
	{
		bstate = static_cast<buffer::YaapBufferSharedState *>(
			dsa_get_address(dsa, ctl->buffer_state_root));
		if (bstate != nullptr && bstate->global_hard_limit > 0)
			buffer::YaapBufferPreattachGlobalBudget(/*warn_if_local=*/false);
	}
	PGPROC *leader_proc = BackendPidGetProc(ctl->leader_pid);
	if (leader_proc == nullptr)
		YAAP_ERROR("pg_yaap worker could not find leader process");

	DsmTaskQueue *queue = DsmTaskQueue::AttachInPlace(queue_buf);
	yaap::postgres::InvokePgKernelCall([&]() {
		SharedFileSetAttach(ctl->spill_fileset_ptr(), seg);
	});
	/* Keep local spill fileset registration POD-managed (no non-trivial RAII
	 * destructor across the epoch PG_TRY/PG_RE_THROW boundary below). Outer
	 * pg_yaap_parallel_worker_main PG_CATCH unregisters via registered_bstate_out
	 * on any C++ exception or PG ereport(ERROR) exit path. */
	if (bstate != nullptr)
	{
		buffer::YaapBufferRegisterLocalSpillFileSet(bstate, ctl->spill_fileset_ptr());
		if (registered_bstate_out != nullptr)
			*registered_bstate_out = bstate;
	}

	if (worker_index < 0) [[unlikely]]
		YAAP_ERROR("pg_yaap worker received negative worker index %d", worker_index);

	/*
	 * ParallelWorkerMain runs pg_yaap_parallel_worker_main strictly inside the
	 * restored parallel transaction (TopTransactionContext) and never commits
	 * mid-entry. Parenting worker_mcxt under prev_mcxt relies on that invariant
	 * so transaction/worker cleanup reclaims it (and child epoch_mcxt) if an
	 * error exits via PG_RE_THROW() before MemoryContextDelete(worker_mcxt).
	 */
	Assert(IsTransactionState());
	MemoryContext prev_mcxt = CurrentMemoryContext;
	Assert(prev_mcxt != nullptr && prev_mcxt != TopMemoryContext);
	MemoryContext worker_mcxt = AllocSetContextCreate(prev_mcxt,
	                                                 "pg_yaap worker",
	                                                 ALLOCSET_DEFAULT_SIZES);
	MemoryContextSwitchTo(worker_mcxt);
	if (wait_event_extension == 0)
		wait_event_extension = pg_yaap_compat_wait_event_extension_new("pg_yaap worker");

	{
		/* This thread reports and reads the query's special NUMERIC values
		 * (yaap::core::decimal_special) until this scope exits (or PG_CATCH
		 * detaches explicitly before PG_RE_THROW longjmps). */
		yaap::core::decimal_special::ScopedAttach decimal_special_scope(
			pipeline::DecimalSpecialSharedFlag(ctl));
		YaapTraceAttachProcess(ctl, dsa, worker_index, MyProcPid);
		YAAP_TRACE_INSTANT(YaapTraceEventType::WORKER_START,
		                   YaapTraceCategory::EXECUTION,
		                   YAAP_TRACE_INVALID_ID,
		                   YAAP_TRACE_INVALID_ID,
		                   0);

		queue->EnableSleepTracking();

		/* A ready worker has a PGPROC and can run epochs as published. */
		auto *ready_array = static_cast<YaapAtomicU32 *>(
			shm_toc_lookup(toc, PIPELINE_DSM_KEY_WORKER_READY, false));
		if (worker_index >= ctl->num_workers) [[unlikely]]
			YAAP_ERROR("pg_yaap worker index %d out of range (num_workers=%d)",
			           worker_index, ctl->num_workers);
		YaapAtomicWriteMembarrier(&ready_array[worker_index], 1);
		SetLatch(&leader_proc->procLatch);

		volatile uint32_t local_epoch = 0;
		for (;;)
		{
			uint32_t target_epoch = 0;
			for (;;)
			{
				ResetLatch(MyLatch);
				yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
				if (WorkerShutdownRequested(ctl, /*force_leader_probe=*/true))
					break;
				const uint32_t st = YaapAtomicReadMembarrier(&ctl->epoch_state);
				if (EpochStateIsActive(st) && EpochStateEpoch(st) > local_epoch)
				{
					target_epoch = EpochStateEpoch(st);
					break;
				}
				int rc;
				{
					YaapTraceScoped idle_scope(YaapTraceEventType::WORKER_IDLE,
					                           YaapTraceCategory::SCHEDULER);
					rc = WaitLatch(MyLatch,
					               WL_LATCH_SET | WL_EXIT_ON_PM_DEATH | WL_TIMEOUT,
					               100,
					               wait_event_extension);
				}
				if (rc & WL_POSTMASTER_DEATH)
					proc_exit(1);
			}
			if (WorkerShutdownRequested(ctl, /*force_leader_probe=*/true) || target_epoch == 0)
				break;

			if (!TryEnterWorkerEpoch(ctl, target_epoch))
			{
				local_epoch = std::max(static_cast<uint32_t>(local_epoch), target_epoch);
				continue;
			}
			local_epoch = target_epoch;

			MemoryContext volatile epoch_mcxt = nullptr;
			volatile bool in_epoch = true;

			PG_TRY();
			{
				MemoryContext mcxt = AllocSetContextCreate(worker_mcxt,
				                                           "pg_yaap worker epoch",
				                                           ALLOCSET_DEFAULT_SIZES);
				epoch_mcxt = mcxt;
				MemoryContextSwitchTo(mcxt);
				yaap::postgres::InvokeWithCppToPgBridge([&]() {
				ExecCtx worker_exec_ctx{mcxt, dsa, worker_index, ctl};
				BindRuntimeParamsToExecCtx(worker_exec_ctx, dsa, ctl);
				WorkerTaskRuntime rt{worker_exec_ctx, ctl};

				PipelineDsmLookup<Pipeline> lookup(mcxt);
				PgVector<std::unique_ptr<Pipeline>> owned_pipelines{
					PgMemoryContextAllocator<std::unique_ptr<Pipeline>>(mcxt)};
				const void *plan_image_base = ResolvePlanImageBase(dsa, ctl);
				AttachOperatorKernels(plan_image_base, ctl->plan_image_bytes,
				                      ctl, rt.exec_ctx, owned_pipelines);
				for (auto &pipeline : owned_pipelines)
					lookup.Register(pipeline->id, pipeline.get());

				TaskScheduler scheduler(rt.exec_ctx, *queue, lookup);
				struct WorkerEpochHooks {
					PipelineSharedControl *ctl;
					bool PollAndShouldStop() const {
						return WorkerShutdownRequested(ctl) ||
						       !EpochStateIsActive(YaapAtomicReadMembarrier(&ctl->epoch_state));
					}
					bool PollWhileEmptyAndShouldStop() const {
						return WorkerShutdownRequested(ctl, /*force_leader_probe=*/true) ||
						       !EpochStateIsActive(YaapAtomicReadMembarrier(&ctl->epoch_state)) ||
						       YaapAtomicReadMembarrier(&ctl->events_remaining) == 0;
					}
					bool OnPostmasterDeath() const {
						proc_exit(1);
						return true;
					}
					bool ShouldAbortBeforeDequeue() const { return WorkerShutdownRequested(ctl); }
					bool IsCancelled() const { return WorkerShutdownRequested(ctl); }
					void OnTaskCompleted() const {}
					void OnTaskException() const {
						YaapAtomicWriteMembarrier(&ctl->shutdown_requested, 1u);
						/* The control block goes away with this query: stop writing to it. */
						yaap::core::decimal_special::Detach();
						WakeProcessByPid(ctl->leader_pid);
					}
				};
				RunEpochTaskWorkerLoop(rt, *queue, lookup, scheduler,
				                       static_cast<uint32_t>(worker_index),
				                       wait_event_extension,
				                       WorkerEpochHooks{ctl});
				rt.per_pipeline.clear();
				owned_pipelines.clear();
				});
				/* Delete epoch_mcxt inside PG_TRY (after all C++ containers allocated
				 * in mcxt have destructed) so any MemoryContext callback error still
				 * unwinds through PG_CATCH below and decrements workers_in_epoch. */
				MemoryContextSwitchTo(worker_mcxt);
				if (epoch_mcxt != nullptr)
				{
					MemoryContext to_delete = epoch_mcxt;
					epoch_mcxt = nullptr;
					MemoryContextDelete(to_delete);
				}
			}
			PG_CATCH();
			{
				pg_yaap::HoldInterrupts();
				queue->SetWorkerSleeping(static_cast<uint32_t>(worker_index), false);
				/* Publish shutdown_requested BEFORE decrementing workers_in_epoch so a
				 * leader waiting at the epoch-drain barrier observes the failure before
				 * seeing workers_in_epoch == 0. */
				YaapAtomicWriteMembarrier(&ctl->shutdown_requested, 1u);
				if (in_epoch)
				{
					in_epoch = false;
					LeaveWorkerEpoch(ctl);
				}
				yaap::core::decimal_special::Detach();
				if (registered_bstate_out != nullptr)
					*registered_bstate_out = nullptr;
				buffer::YaapBufferUnregisterLocalSpillFileSet(bstate);
				YAAP_TRACE_INSTANT(YaapTraceEventType::WORKER_EXIT,
				                   YaapTraceCategory::EXECUTION,
				                   YAAP_TRACE_INVALID_ID,
				                   YAAP_TRACE_INVALID_ID,
				                   1);
				YaapTraceDetachProcess(true);
				WakeProcessByPid(ctl->leader_pid);
				pg_yaap::ResumeInterrupts();
				PG_RE_THROW();
			}
			PG_END_TRY();

			in_epoch = false;
			LeaveWorkerEpoch(ctl);
		}

		YAAP_TRACE_INSTANT(YaapTraceEventType::WORKER_EXIT,
		                   YaapTraceCategory::EXECUTION,
		                   YAAP_TRACE_INVALID_ID,
		                   YAAP_TRACE_INVALID_ID,
		                   0);
		YaapTraceDetachProcess(false);
	}

	MemoryContextSwitchTo(prev_mcxt);
	MemoryContextDelete(worker_mcxt);

	if (registered_bstate_out != nullptr)
		*registered_bstate_out = nullptr;
	buffer::YaapBufferUnregisterLocalSpillFileSet(bstate);
	if (dsa_out != nullptr)
		*dsa_out = nullptr;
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
    pg_yaap_init_host_adapter();
    yaap::postgres::RegisterPgChunkAllocator();
    dsm_handle handle = *static_cast<dsm_handle *>(shm_toc_lookup(parallel_toc, kRuntimeDsmTocKey, false));
    dsm_segment *seg = dsm_attach(handle);
    if (seg == nullptr)
        ereport(ERROR, (errmsg("pg_yaap parallel worker could not attach runtime DSM")));
    dsm_pin_mapping(seg);
    shm_toc *toc = shm_toc_attach(PIPELINE_DSM_MAGIC, dsm_segment_address(seg));
    if (toc == nullptr)
    {
        dsm_detach(seg);
        ereport(ERROR, (errmsg("pg_yaap parallel worker runtime DSM has invalid magic")));
    }
    PipelineSharedControl *ctl = static_cast<PipelineSharedControl *>(shm_toc_lookup(toc, PIPELINE_DSM_KEY_CONTROL, false));
    void *dsa_buf = shm_toc_lookup(toc, PIPELINE_DSM_KEY_DSA, false);
    void *queue_buf = shm_toc_lookup(toc, PIPELINE_DSM_KEY_TASK_QUEUE, false);
    MemoryContext old_mcxt = CurrentMemoryContext;
    dsa_area *volatile attached_dsa = nullptr;
    volatile bool detached = false;
    volatile bool jit_exec_active = true;
    const buffer::YaapBufferSharedState *volatile registered_bstate = nullptr;
    pg_yaap_jit_enter_execution();
    PG_TRY();
    {
        yaap::postgres::InvokeWithCppToPgBridge([&]() {
            ExecuteWorkerQueryAttached(seg, toc, ctl, dsa_buf, queue_buf,
                                       ParallelWorkerNumber, &attached_dsa, &detached,
                                       &registered_bstate);
        });
        if (jit_exec_active)
        {
            jit_exec_active = false;
            pg_yaap_jit_leave_execution();
        }
    }
    PG_CATCH();
    {
        const int fallback_sqlstate = geterrcode();
        ErrorData *worker_error = yaap::postgres::CaptureErrorDataInOwnContext();
        FlushErrorState();
        MemoryContextSwitchTo(old_mcxt);
        pg_yaap::HoldInterrupts();
        yaap::core::decimal_special::Detach();
        if (registered_bstate != nullptr)
        {
            const buffer::YaapBufferSharedState *bs = registered_bstate;
            registered_bstate = nullptr;
            buffer::YaapBufferUnregisterLocalSpillFileSet(bs);
        }
        YaapTraceDetachProcess(true);
        if (!detached)
            ReportWorkerFailure(ctl);
        if (jit_exec_active)
        {
            jit_exec_active = false;
            pg_yaap_jit_leave_execution();
        }
        if (attached_dsa != nullptr)
        {
            dsa_area *to_detach_dsa = attached_dsa;
            attached_dsa = nullptr;
            yaap::postgres::InvokePgCleanupNoThrow([&]() {
                dsa_detach(to_detach_dsa);
            });
        }
        if (!detached && seg != nullptr)
        {
            detached = true;
            yaap::postgres::InvokePgCleanupNoThrow([&]() {
                dsm_detach(seg);
            });
        }
        pg_yaap::ResumeInterrupts();
        yaap::postgres::ReThrowTopMemoryErrorData(worker_error, fallback_sqlstate);
    }
    PG_END_TRY();
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
