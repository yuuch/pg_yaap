extern "C" {
#include "postgres.h"

#include "miscadmin.h"
#include "storage/dsm.h"
#include "storage/lwlock.h"
#include "storage/sharedfileset.h"
#include "storage/shm_toc.h"
#include "utils/dsa.h"
#include "postgres/compat/pg_dsm_compat.h"
}

#include <algorithm>
#include <cstring>
#include <new>

#include "buffer_manager/yaap_buffer_shared.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "common/dsa_allocation.hpp"
#include "common/exec_runtime_config.hpp"
#include "common/pg_interrupts.hpp"
#include "common/trace_probe.hpp"
#include "pg_runtime_dsm.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/plan_publication.hpp"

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
		static_cast<Size>(num_workers) * sizeof(YaapAtomicU32);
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
		YaapAtomicInit(&control->shutdown_requested, 0);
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
		YaapAtomicInit(&control->jit_compile_ns, 0);
		YaapAtomicInit(&control->jit_compiled_count, 0);
		YaapAtomicInit(&control->jit_cache_hit_count, 0);
		YaapAtomicInit(&control->generic_deform_count, 0);
		__atomic_store_n(&control->decimal_special_seen, 0u, __ATOMIC_RELAXED);
		YaapAtomicInit(&control->trace_mode, 0);
		YaapAtomicInit(&control->trace_execution_path, 0);
		control->trace_root = InvalidDsaPointer;
		control->buffer_state_root = InvalidDsaPointer;
		control->shared_segment_arena_root = InvalidDsaPointer;
		control->large_shared_segment_arena_root = InvalidDsaPointer;
		YaapAtomicInit(&control->next_partition_probe_arena_id, 3);
		YaapAtomicInit(&control->hybrid_resident_bytes, 0);
		control->spill_fileset_initialized = 0;
		shm_toc_insert(toc, PIPELINE_DSM_KEY_CONTROL, control);

		void *ready_mem = shm_toc_allocate(toc, worker_ready_bytes);
		auto *ready_array = static_cast<YaapAtomicU32 *>(ready_mem);
		for (int i = 0; i < num_workers; ++i)
			YaapAtomicInit(&ready_array[i], 0);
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
			static_assert(sizeof(SharedFileSet) <= kYaapInlineSpillFileSetBytes, "SharedFileSet exceeds inline storage");
			SharedFileSetInit(control->raw_spill_fileset_ptr(), seg);
		});
		control->spill_fileset_initialized = 1;
		buffer::YaapBufferRegisterLocalSpillFileSet(buffer_state, control->spill_fileset_ptr());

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
						(unsigned long long) YaapAtomicRead(&buffer_state->peak_resident_bytes),
						(unsigned long long) YaapAtomicRead(&buffer_state->spill_bytes),
						(unsigned long long) YaapAtomicRead(&buffer_state->allocation_count),
						(unsigned long long) YaapAtomicRead(&buffer_state->pressure_epoch),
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
			if (control->spill_fileset_initialized != 0)
			{
				yaap::postgres::InvokePgCleanupNoThrow([&]() {
					SharedFileSetDeleteAll(control->spill_fileset_ptr());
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

bool
PublishEvaluatedRuntimeParams(PgYaapQueryState *state,
                              const yaap::core::RuntimeParamSpec *specs,
                              const yaap::core::Value *values,
                              size_t count)
{
	if (state == nullptr || state->runtime_dsa == nullptr || state->runtime_dsm == nullptr)
		return count == 0;

	PipelineSharedControl *control = yaap::postgres::InvokePgKernelCall([&]() -> PipelineSharedControl * {
		shm_toc *toc = shm_toc_attach(
			PIPELINE_DSM_MAGIC, dsm_segment_address(state->runtime_dsm));
		if (toc == nullptr)
			return nullptr;
		return static_cast<PipelineSharedControl *>(
			shm_toc_lookup(toc, PIPELINE_DSM_KEY_CONTROL, true));
	});
	if (control == nullptr)
		return count == 0;

	return PublishEvaluatedRuntimeParamsInShmem(
		state->runtime_dsa, control, specs, values, count);
}

}  // namespace pipeline
}  // namespace pg_yaap
