extern "C" {
#include "postgres.h"

#include "miscadmin.h"
#include "storage/dsm.h"
#include "storage/lwlock.h"
#include "storage/shm_toc.h"
#include "utils/dsa.h"
#include "postgres/compat/pg_dsm_compat.h"
}

#include <cstring>
#include <new>
#include <algorithm>

#include "common/dsa_allocation.hpp"
#include "common/pg_interrupts.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "runtime/runtime_dsm.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "common/trace_probe.hpp"
#include "buffer_manager/yaap_buffer_shared.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"

#include "common/exec_runtime_config.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap {
namespace pipeline {

static constexpr uint32_t kRuntimeTaskQueueCapacity = 64;
static constexpr uint32_t kSharedSegmentSizeBytes    = 256u * 1024u;
/* Keep wide-row spill granularity small enough to leave headroom under the
 * query DSA limit; rows still remain append-only and segment-backed. */
static constexpr uint32_t kLargeSharedSegmentSizeBytes = 1u * 1024u * 1024u;
static constexpr int      kRuntimeTocNumKeys        = 4;

static void
RuntimeDsmOnDetach(dsm_segment *seg, Datum arg)
{
	auto *state = reinterpret_cast<PgYaapQueryState *>(DatumGetPointer(arg));
	if (state == nullptr || state->runtime_dsm != seg)
		return;
	if (state->runtime_dsa != nullptr)
	{
		dsa_area *dsa = state->runtime_dsa;
		state->runtime_dsa = nullptr;
		shm_toc *toc = shm_toc_attach(PIPELINE_DSM_MAGIC, dsm_segment_address(seg));
		if (toc != nullptr)
		{
			auto *control = static_cast<PipelineSharedControl *>(
				shm_toc_lookup(toc, PIPELINE_DSM_KEY_CONTROL, true));
			if (control != nullptr && DsaPointerIsValid(control->buffer_state_root))
			{
				buffer::YaapBufferSharedState *buffer_state = nullptr;
				yaap::postgres::InvokePgCleanupNoThrow([&]() {
					buffer_state = static_cast<buffer::YaapBufferSharedState *>(
						dsa_get_address(dsa, control->buffer_state_root));
				});
				buffer::YaapBufferUnregisterLocalSpillFileSet(buffer_state);
				buffer::YaapBufferReleaseAllGlobalBytes(buffer_state);
			}
		}
		yaap::postgres::InvokePgCleanupNoThrow([&]() {
			dsa_detach(dsa);
		});
	}
	state->runtime_dsm = nullptr;
}

bool
CreateRuntimeDsm(PgYaapQueryState *state, const char **error_out)
{
	Assert(state != nullptr);
	Assert(state->runtime_dsm == nullptr);
	Assert(state->runtime_dsa == nullptr);
	const uint64_t configured_bytes = static_cast<uint64_t>(pg_yaap::GetExecRuntimeConfig().memory_limit_mb) *
		1024u * 1024u;
	if (configured_bytes > static_cast<uint64_t>(SIZE_MAX))
	{
		if (error_out != nullptr)
			*error_out = "pg_yaap: memory_limit exceeds addressable size";
		return false;
	}
	const size_t runtime_dsa_limit = static_cast<size_t>(configured_bytes);
	/* A budget is a ceiling, not a reservation. In particular mmap DSM
	 * creation writes every byte of its backing file before we can run. Let
	 * DSA add segments on demand instead of zero-filling the query limit. */
	const size_t runtime_dsa_size = std::min(runtime_dsa_limit,
		std::max<size_t>(dsa_minimum_size(), 4u * 1024u * 1024u));
	const uint64_t soft_limit = runtime_dsa_limit * 3 / 4;

	const int num_workers = std::max(1, pg_yaap::GetExecRuntimeConfig().parallel_max_workers);
	shm_toc_estimator estimator;
	shm_toc_initialize_estimator(&estimator);
	shm_toc_estimate_chunk(&estimator, sizeof(PipelineSharedControl));
	shm_toc_estimate_chunk(&estimator, runtime_dsa_size);
	shm_toc_estimate_chunk(&estimator,
						   DsmTaskQueue::EstimateSize(kRuntimeTaskQueueCapacity, num_workers));
	const Size worker_ready_bytes =
		static_cast<Size>(num_workers) * sizeof(pg_atomic_uint32);
	shm_toc_estimate_chunk(&estimator, worker_ready_bytes);
	shm_toc_estimate_keys(&estimator, kRuntimeTocNumKeys);
	const Size segsize = shm_toc_estimate(&estimator);

	/* The payload budget and total DSA segment ceiling are separate. Keep
	 * a bounded metadata/headroom allowance above the payload budget. */
	const size_t control_bytes = segsize - runtime_dsa_size;
	const uint64_t dsa_headroom = std::min<uint64_t>(
		std::max<uint64_t>(runtime_dsa_limit / 2, UINT64CONST(16) * 1024u * 1024u),
		UINT64CONST(4) * 1024u * 1024u * 1024u);
	const uint64_t dsa_limit = runtime_dsa_limit + dsa_headroom > control_bytes
		? runtime_dsa_limit + dsa_headroom - control_bytes
		: runtime_dsa_limit;
	if (dsa_limit > static_cast<uint64_t>(SIZE_MAX))
	{
		if (error_out != nullptr)
			*error_out = "pg_yaap: memory_limit exceeds addressable DSA capacity";
		return false;
	}

	dsm_segment *seg = yaap::postgres::InvokePgKernelCall([&]() {
		return dsm_create(segsize, DSM_CREATE_NULL_IF_MAXSEGMENTS);
	});
	if (seg == nullptr)
	{
		if (error_out != nullptr)
			*error_out = "pg_yaap: dsm_create returned NULL (max DSM segments exhausted)";
		return false;
	}

	try
	{
		shm_toc *toc = shm_toc_create(PIPELINE_DSM_MAGIC,
									  dsm_segment_address(seg),
									  segsize);

		void *control_mem = shm_toc_allocate(toc, sizeof(PipelineSharedControl));
		auto *control = new (control_mem) PipelineSharedControl();
		control->magic = PIPELINE_DSM_MAGIC;
		control->num_pipelines = 0;
		control->plan_image_root = InvalidDsaPointer;
		control->plan_image_aligned_dp = InvalidDsaPointer;
		control->plan_image_bytes = 0;
		control->plan_image_align_pad = 0;
		control->stage_slots_root = InvalidDsaPointer;
		control->num_stages = 0;
		control->shared_channels_root = InvalidDsaPointer;
		control->num_shared_channels = 0;
		control->runtime_filters_root = InvalidDsaPointer;
		control->num_runtime_filters = 0;
		control->runtime_params_root = InvalidDsaPointer;
		control->num_runtime_params = 0;
		control->runtime_param_str_root = InvalidDsaPointer;
		control->runtime_param_str_bytes = 0;
		control->leader_pid = MyProcPid;
		pg_atomic_init_u32(&control->shutdown_requested, 0);
		control->meta_pipeline_states_root = InvalidDsaPointer;
		control->meta_slot_locks_root = InvalidDsaPointer;
		control->meta_pipeline_count = 0;
		control->event_states_root = InvalidDsaPointer;
		control->event_successors_root = InvalidDsaPointer;
		control->event_drain_order_root = InvalidDsaPointer;
		control->event_count = 0;
		control->num_workers = num_workers;
		control->runtime_config = pg_yaap::GetExecRuntimeConfig();
		control->jit_mode = static_cast<uint8>(pg_yaap::GetExecRuntimeConfig().jit_mode);
		pg_atomic_init_u64(&control->jit_compile_ns, 0);
		pg_atomic_init_u32(&control->jit_compiled_count, 0);
		pg_atomic_init_u32(&control->jit_cache_hit_count, 0);
		pg_atomic_init_u32(&control->generic_deform_count, 0);
		pg_atomic_init_u32(&control->decimal_special_seen, 0);
		pg_atomic_init_u32(&control->trace_mode, 0);
		pg_atomic_init_u32(&control->trace_execution_path, 0);
		control->trace_root = InvalidDsaPointer;
		control->buffer_state_root = InvalidDsaPointer;
		control->shared_segment_arena_root = InvalidDsaPointer;
		control->large_shared_segment_arena_root = InvalidDsaPointer;
		pg_atomic_init_u32(&control->next_partition_probe_arena_id, 3);
		pg_atomic_init_u64(&control->hybrid_resident_bytes, 0);
		control->spill_fileset_initialized = 0;
		shm_toc_insert(toc, PIPELINE_DSM_KEY_CONTROL, control);

		void *ready_mem = shm_toc_allocate(toc, worker_ready_bytes);
		auto *ready_array = static_cast<pg_atomic_uint32 *>(ready_mem);
		for (int i = 0; i < num_workers; ++i)
			pg_atomic_init_u32(&ready_array[i], 0);
		shm_toc_insert(toc, PIPELINE_DSM_KEY_WORKER_READY, ready_mem);

		void *dsa_place = shm_toc_allocate(toc, runtime_dsa_size);
		int tranche_id = pg_yaap::GetExecRuntimeConfig().runtime_dsa_tranche_id;
		dsa_area *area = nullptr;
		yaap::postgres::InvokePgKernelCall([&]() {
			/* PostgreSQL's create_internal() pallocs struct dsa_area (~40 KiB)
			 * in CurrentMemoryContext. Allocate it in TopMemoryContext so
			 * RuntimeDsmOnDetach / DestroyRuntimeDsm never dereference a freed
			 * subtransaction or caller MemoryContext on abort. */
			MemoryContext prev_mcxt = MemoryContextSwitchTo(TopMemoryContext);
			area = dsa_create_in_place(dsa_place,
									   runtime_dsa_size,
									   tranche_id,
									   seg);
			MemoryContextSwitchTo(prev_mcxt);
			dsa_pin_mapping(area);
			/* Publish ownership and register detach callback immediately after
			 * dsa_pin_mapping() detaches `area` from CurrentResourceOwner so any
			 * subsequent PG error or C++ exception during init still detaches `area`
			 * and releases its TopMemoryContext control block. */
			state->runtime_dsm = seg;
			state->runtime_dsa = area;
			on_dsm_detach(seg, RuntimeDsmOnDetach, PointerGetDatum(state));
		});

		control->dsa_limit_bytes = dsa_limit;
		dsa_set_size_limit(area, static_cast<size_t>(dsa_limit));
		shm_toc_insert(toc, PIPELINE_DSM_KEY_DSA, dsa_place);

		const uint64_t global_hard_limit = pg_yaap::GetExecRuntimeConfig().global_memory_limit_mb > 0
			? static_cast<uint64_t>(pg_yaap::GetExecRuntimeConfig().global_memory_limit_mb) * 1024u * 1024u
			: 0;
		if (global_hard_limit > 0)
			buffer::YaapBufferPreattachGlobalBudget();

		dsa_pointer buffer_state_dp = YaapDsaAllocateZero(area, sizeof(buffer::YaapBufferSharedState));
		auto *buffer_state = static_cast<buffer::YaapBufferSharedState *>(
			dsa_get_address(area, buffer_state_dp));
		const uint64_t hard_payload_limit = runtime_dsa_limit > control_bytes
			? runtime_dsa_limit - control_bytes
			: runtime_dsa_limit / 2;
		buffer::YaapBufferSharedStateInit(buffer_state,
									  hard_payload_limit,
									  std::min(soft_limit, hard_payload_limit),
									  global_hard_limit);
		control->buffer_state_root = buffer_state_dp;
		control->shared_segment_arena_root = buffer::YaapSharedSegmentArenaCreate(
			area, buffer_state, 1, kSharedSegmentSizeBytes);
		control->large_shared_segment_arena_root = buffer::YaapSharedSegmentArenaCreate(
			area, buffer_state, 2, kLargeSharedSegmentSizeBytes);
		buffer::YaapBufferRegisterArenas(buffer_state,
										 control->shared_segment_arena_root,
										 control->large_shared_segment_arena_root);
		yaap::postgres::InvokePgKernelCall([&]() {
			SharedFileSetInit(&control->spill_fileset, seg);
		});
		control->spill_fileset_initialized = 1;
		buffer::YaapBufferRegisterLocalSpillFileSet(buffer_state, &control->spill_fileset);

		void *queue_mem = shm_toc_allocate(toc,
										   DsmTaskQueue::EstimateSize(kRuntimeTaskQueueCapacity, num_workers));
		(void) DsmTaskQueue::InitInPlace(queue_mem, kRuntimeTaskQueueCapacity, num_workers);
		shm_toc_insert(toc, PIPELINE_DSM_KEY_TASK_QUEUE, queue_mem);
	}
	catch (...)
	{
		if (state->runtime_dsm != nullptr)
			DestroyRuntimeDsm(state);
		else
			yaap::postgres::InvokePgCleanupNoThrow([&]() { dsm_detach(seg); });
		throw;
	}

	return true;
}

void
DestroyRuntimeDsm(PgYaapQueryState *state) noexcept
{
	if (state == nullptr)
		return;
	pg_yaap::HoldInterrupts();
	/* DestroyRuntimeDsm may run inside a MemoryContextCallback during abort or
	 * reset where throwing is forbidden. Wrap each cleanup phase in
	 * InvokePgCleanupNoThrow so CurrentMemoryContext and InterruptHoldoffCount
	 * are always restored on error and dsa_detach/dsm_detach always execute. */
	if (state->runtime_dsm != nullptr && state->runtime_dsa != nullptr)
	{
		dsm_segment *seg = state->runtime_dsm;
		yaap::postgres::InvokePgCleanupNoThrow([seg, state]() {
			cancel_on_dsm_detach(seg, RuntimeDsmOnDetach, PointerGetDatum(state));
		});
		shm_toc *toc = shm_toc_attach(PIPELINE_DSM_MAGIC, dsm_segment_address(seg));
		auto *control = (toc != nullptr)
			? static_cast<PipelineSharedControl *>(
				shm_toc_lookup(toc, PIPELINE_DSM_KEY_CONTROL, true))
			: nullptr;
		if (control != nullptr)
		{
			buffer::YaapBufferSharedState *buffer_state = nullptr;
			if (DsaPointerIsValid(control->buffer_state_root))
			{
				yaap::postgres::InvokePgCleanupNoThrow([&]() {
					buffer_state = static_cast<buffer::YaapBufferSharedState *>(
						dsa_get_address(state->runtime_dsa, control->buffer_state_root));
				});
			}
			buffer::YaapBufferUnregisterLocalSpillFileSet(buffer_state);
			buffer::YaapBufferReleaseAllGlobalBytes(buffer_state);
			if (buffer_state != nullptr && pg_yaap::GetExecRuntimeConfig().trace_execution_path)
			{
				yaap::postgres::InvokePgCleanupNoThrow([&]() {
					auto *small_arena = buffer::YaapSharedSegmentArenaResolve(
						state->runtime_dsa, control->shared_segment_arena_root);
					auto *large_arena = buffer::YaapSharedSegmentArenaResolve(
						state->runtime_dsa, control->large_shared_segment_arena_root);
					ereport(DEBUG1, (errmsg("pg_yaap memory resident=%llu peak=%llu spill=%llu allocations=%llu pressure_epoch=%llu dsa_total=%zu payload_limit=%llu dsa_limit=%llu seg256k=(cnt=%u next=%u free=%u) seg1m=(cnt=%u next=%u free=%u)",
						(unsigned long long) buffer::YaapBufferResidentBytes(buffer_state),
						(unsigned long long) pg_atomic_read_u64(&buffer_state->peak_resident_bytes),
						(unsigned long long) pg_atomic_read_u64(&buffer_state->spill_bytes),
						(unsigned long long) pg_atomic_read_u64(&buffer_state->allocation_count),
						(unsigned long long) pg_atomic_read_u64(&buffer_state->pressure_epoch),
						pg_yaap_compat_dsa_get_total_size(state->runtime_dsa),
						(unsigned long long) buffer_state->hard_limit,
						(unsigned long long) control->dsa_limit_bytes,
						small_arena ? small_arena->segment_count : 0u,
						small_arena ? small_arena->next_segment_id : 0u,
						small_arena ? small_arena->free_segment_count : 0u,
						large_arena ? large_arena->segment_count : 0u,
						large_arena ? large_arena->next_segment_id : 0u,
						large_arena ? large_arena->free_segment_count : 0u)));
				});
			}
			/* state->runtime_dsa is strictly per-query; dsa_detach/dsm_detach
			 * below reclaim all arena slabs in O(1) without walking up to 150K+
			 * segments for individual dsa_free() calls. Only spill files need
			 * explicit unlinking. */
			if (control->spill_fileset_initialized != 0)
			{
				yaap::postgres::InvokePgCleanupNoThrow([&]() {
					SharedFileSetDeleteAll(&control->spill_fileset);
				});
			}
		}
	}
	if (state->runtime_dsa != nullptr)
	{
		dsa_area *dsa = state->runtime_dsa;
		state->runtime_dsa = nullptr;
		yaap::postgres::InvokePgCleanupNoThrow([dsa]() {
			dsa_detach(dsa);
		});
	}
	if (state->runtime_dsm != nullptr)
	{
		dsm_segment *seg = state->runtime_dsm;
		state->runtime_dsm = nullptr;
		yaap::postgres::InvokePgCleanupNoThrow([seg]() {
			dsm_detach(seg);
		});
	}
	pg_yaap::ResumeInterrupts();
}

void
RuntimeAcquireExternalBytes(ExecCtx &ctx, uint64_t bytes, const char *what)
{
	if (bytes == 0 || ctx.dsa == nullptr || ctx.control == nullptr ||
		!DsaPointerIsValid(ctx.control->buffer_state_root))
		return;

	auto *budget = static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
	if (budget == nullptr)
		return;

	uint32_t empty_retries = 0;
	while (!buffer::YaapBufferTryChargeExternalBytes(budget, bytes))
	{
		yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
		uint64_t freed = 0;
		const uint64_t target = std::max<uint64_t>(bytes, 8u * 1024u * 1024u);
		if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
		{
			freed += buffer::YaapSharedSegmentArenaEvictPublished(
				ctx.dsa,
				budget,
				ctx.control->large_shared_segment_arena_root,
				&ctx.control->spill_fileset,
				ctx.mcxt,
				target);
		}
		if (freed < target && DsaPointerIsValid(ctx.control->shared_segment_arena_root))
		{
			freed += buffer::YaapSharedSegmentArenaEvictPublished(
				ctx.dsa,
				budget,
				ctx.control->shared_segment_arena_root,
				&ctx.control->spill_fileset,
				ctx.mcxt,
				target - freed);
		}
		if (freed > 0)
		{
			empty_retries = 0;
			continue;
		}
		if (++empty_retries >= 100)
		{
			YAAP_ERROR_CODE(ERRCODE_OUT_OF_MEMORY,
				 "pg_yaap: %s exceeds query memory limit (req=%llu res=%llu hard=%llu)",
				 what != nullptr ? what : "runtime reservation",
				 (unsigned long long) bytes,
				 (unsigned long long) buffer::YaapBufferResidentBytes(budget),
				 (unsigned long long) budget->hard_limit);
		}
		YaapTraceWaitScope backoff_scope = YaapTraceWaitBegin(
			YaapTraceCategory::MEMORY,
			YaapTraceWaitKind::MEMORY_RESERVATION_BACKOFF,
			bytes);
		pg_usleep(200L);
		YaapTraceWaitEnd(&backoff_scope);
	}
}

void
RuntimeReleaseExternalBytes(ExecCtx &ctx, uint64_t bytes)
{
	if (bytes == 0 || ctx.dsa == nullptr || ctx.control == nullptr ||
		!DsaPointerIsValid(ctx.control->buffer_state_root))
		return;

	auto *budget = static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
	if (budget != nullptr)
		buffer::YaapBufferReleaseExternalBytes(budget, bytes);
}

bool
RuntimeOverSoftMemoryLimit(const ExecCtx &ctx)
{
	return PipelineMemoryOverSoftLimit(ctx.dsa, ctx.control);
}

static constexpr uint8_t kTdcFlagBudgetCharged = 1u;

dsa_pointer
AllocateChargedTdc(ExecCtx &ctx,
                   uint32_t row_capacity,
                   uint32_t row_width,
                   dsa_pointer layout_dp,
                   uint32_t heap_capacity,
                   const char *what)
{
	const size_t raw_bytes = TupleDataCollectionCheckedAllocSize(
		row_capacity, row_width, heap_capacity);
	const uint64_t charged_bytes = YaapDsaSafeAllocBytes(raw_bytes);
	RuntimeAcquireExternalBytes(ctx, charged_bytes, what);
	dsa_pointer dp = InvalidDsaPointer;
	try
	{
		dp = TupleDataCollectionAllocate(ctx.dsa, row_capacity, row_width, heap_capacity);
	}
	catch (...)
	{
		RuntimeReleaseExternalBytes(ctx, charged_bytes);
		throw;
	}
	auto *tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, dp));
	TupleDataCollectionInit(tdc, row_capacity, row_width, layout_dp, heap_capacity);
	tdc->_pad[0] = kTdcFlagBudgetCharged;
	return dp;
}

void
FreeChargedTdc(ExecCtx &ctx, dsa_pointer tdc_dp)
{
	if (ctx.dsa == nullptr || !DsaPointerIsValid(tdc_dp))
		return;
	auto *tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, tdc_dp));
	uint64_t release_bytes = 0;
	if (tdc != nullptr && (tdc->_pad[0] & kTdcFlagBudgetCharged) != 0)
	{
		release_bytes = YaapDsaSafeAllocBytes(TupleDataCollectionAllocSize(
			tdc->row_capacity, tdc->row_width, tdc->heap_capacity));
	}
	yaap::postgres::InvokePgKernelCall([&]() {
		dsa_free(ctx.dsa, tdc_dp);
	});
	if (release_bytes > 0)
		RuntimeReleaseExternalBytes(ctx, release_bytes);
}

}
}
