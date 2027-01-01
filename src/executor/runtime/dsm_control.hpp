#pragma once

#include <cstddef>
#include <cstdint>
#include <sys/types.h>

#include "buffer_manager/yaap_buffer_shared.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/exec_runtime_config.hpp"
#include "common/yaap_atomics.hpp"
#include "runtime/dsm_task_queue.hpp"

namespace pg_yaap {
namespace pipeline {

/*
 * shm_toc keys for the MetaPipeline runtime DSM segment.
 * Workers attach to the shared segment and reconstruct ExecOperator
 * instances from the shared-memory FrozenCompiledPlan reachable via
 * PipelineSharedControl::plan_image_root. Keys use the 0xD800000000000000
 * high-bit range; retired keys 0x...0002..0007 must not be reused.
 */
static constexpr uint64_t PIPELINE_DSM_KEY_CONTROL      = UINT64_C(0xD800000000000001);
static constexpr uint64_t PIPELINE_DSM_KEY_DSA          = UINT64_C(0xD800000000000008);
static constexpr uint64_t PIPELINE_DSM_KEY_TASK_QUEUE   = UINT64_C(0xD800000000000009);
static constexpr uint64_t PIPELINE_DSM_KEY_WORKER_READY = UINT64_C(0xD80000000000000A);

static constexpr uint32_t PIPELINE_DSM_MAGIC = 0x56505043u;

/* Inline opaque storage capacity reserved inside PipelineSharedControl for
 * the host query-scoped SharedFileSet (verified via static_assert at the host
 * adapter boundary). */
static constexpr size_t kYaapInlineSpillFileSetBytes = 16384u;

enum class EpochPhase : uint32_t {
	IDLE   = 0,  /* no epoch active (plan/scheduler not running) */
	ACTIVE = 1,  /* epoch published, scheduler started, workers may enter/run */
};

static inline constexpr uint32_t
EpochStateValue(uint32_t epoch, EpochPhase phase) noexcept
{
	return (epoch << 1) | static_cast<uint32_t>(phase);
}

static inline constexpr uint32_t
EpochStateEpoch(uint32_t state) noexcept
{
	return state >> 1;
}

static inline constexpr bool
EpochStateIsActive(uint32_t state) noexcept
{
	return (state & 1u) != 0;
}

/*
 * Per-query control block published at PIPELINE_DSM_KEY_CONTROL.
 */
struct PipelineSharedControl
{
	uint32_t         magic;                  /* == PIPELINE_DSM_MAGIC */
	int32_t          num_pipelines;          /* length of PipelineSpec[] inside CompiledPlanImage */
	YaapShmemPtr     plan_image_root;        /* shared-memory allocation holding 64B-aligned CompiledPlanImage */
	YaapShmemPtr     plan_image_aligned_dp;  /* 64B-aligned base pointer (plan_image_root + pad) */
	uint32_t         plan_image_bytes;       /* frozen image byte size (multiple of 64) */
	uint32_t         plan_image_align_pad;   /* byte offset [0..63] inside plan_image_root to 64B base */
	YaapShmemPtr     stage_slots_root;       /* StageExecSlot[num_stages] */
	uint32_t         num_stages;             /* dense StageId count across all pipelines */
	YaapShmemPtr     shared_channels_root;   /* SharedChannelState[num_shared_channels] */
	uint32_t         num_shared_channels;    /* dense SharedChannelId count across all pipelines */
	YaapShmemPtr     runtime_filters_root;   /* YaapShmemPtr[num_runtime_filters] */
	uint32_t         num_runtime_filters;    /* runtime Bloom/MinMax filters materialized per epoch */
	YaapShmemPtr     runtime_params_root;    /* RuntimeParamEntry[num_runtime_params] */
	uint32_t         num_runtime_params;
	YaapShmemPtr     runtime_param_str_root; /* char[runtime_param_str_bytes] */
	uint32_t         runtime_param_str_bytes;

	pid_t            leader_pid;
	YaapAtomicU32    shutdown_requested;

	YaapShmemPtr     meta_pipeline_states_root; /* MetaPipelineShmState[meta_pipeline_count] */
	YaapShmemPtr     meta_slot_locks_root;      /* YaapAtomicU32[meta_pipeline_count * slot_cap] */
	uint32_t         meta_pipeline_count;

	YaapShmemPtr     event_states_root;
	YaapShmemPtr     event_successors_root;
	YaapShmemPtr     event_drain_order_root;
	uint32_t         event_count;
	YaapAtomicU32    events_remaining;
	YaapAtomicU32    scheduler_busy;
	YaapAtomicU32    scheduler_dirty;
	uint32_t         active_exclusive_run;
	/*
	 * Single atomic word encoding (epoch_generation << 1) | EpochPhase.
	 * Drain invariant: workers increment workers_in_epoch BEFORE re-checking
	 * epoch_state == ACTIVE(target_epoch); leader stores IDLE(epoch) with a
	 * full barrier and then waits until workers_in_epoch == 0.
	 */
	YaapAtomicU32    epoch_state;
	YaapAtomicU32    workers_in_epoch;

	int32_t          num_workers;
	pg_yaap::ExecRuntimeConfig runtime_config;
	uint8_t          jit_mode;
	uint8_t          instrument_enabled;
	uint8_t          instrument_timing;
	YaapAtomicU64    jit_compile_ns;
	YaapAtomicU32    jit_compiled_count;
	YaapAtomicU32    jit_cache_hit_count;
	YaapAtomicU32    generic_deform_count;
	/*
	 * Set (once) via __atomic builtins by whichever process of the query first
	 * decodes or computes a special NUMERIC value (-Infinity / Infinity / NaN);
	 * see yaap::core::decimal_special.
	 */
	uint32_t         decimal_special_seen;

	YaapAtomicU32    trace_mode;
	YaapAtomicU32    trace_execution_path;
	YaapShmemPtr     trace_root;

	uint64_t         dsa_limit_bytes = 0;
	YaapShmemPtr     buffer_state_root;
	YaapShmemPtr     shared_segment_arena_root;
	YaapShmemPtr     large_shared_segment_arena_root;
	YaapAtomicU32    next_partition_probe_arena_id;
	YaapAtomicU64    hybrid_resident_bytes;
	uint8_t          spill_fileset_initialized;
	alignas(kYaapMaxAlign) uint8_t spill_fileset_storage[kYaapInlineSpillFileSetBytes];

	YaapSpillFileSet *raw_spill_fileset_ptr() noexcept
	{
		return reinterpret_cast<YaapSpillFileSet *>(&spill_fileset_storage[0]);
	}

	YaapSpillFileSet *spill_fileset_ptr() noexcept
	{
		return reinterpret_cast<YaapSpillFileSet *>(&spill_fileset_storage[0]);
	}
};

inline uint32_t *
DecimalSpecialSharedFlag(PipelineSharedControl *control) noexcept
{
	return control != nullptr ? &control->decimal_special_seen : nullptr;
}

/* Shared MetaPipeline lifecycle state across all producer pipelines sharing one
 * logical sink. Coordinates exclusive partial-state slot leases [0, slot_capacity),
 * early sink saturation propagation, and single-Finalize enforcement. */
struct MetaPipelineShmState
{
	uint32_t      meta_pipeline_id;
	int32_t       sink_pipeline_id;
	uint32_t      slot_capacity;
	uint32_t      slot_locks_offset;
	YaapAtomicU32 used_slot_count;
	YaapAtomicU32 sink_saturated;
	YaapAtomicU32 finalized_once;
};

enum class SharedEventPhase : uint8_t { WAITING, RUNNING, FINISHED };

/* Scheduler-owned explicit Event DAG node state. */
struct EventShmState
{
	uint32_t         successor_offset;
	uint32_t         successor_count;
	uint32_t         dependencies_remaining;
	uint32_t         distance_to_sink;
	int32_t          pipeline_id;
	uint32_t         meta_pipeline_id;
	uint32_t         target_stage_id;
	uint32_t         operator_id;
	SharedEventPhase phase;
	EventAction      action;
	EventStageRole   stage_role;
	bool             partitioned;
	uint16_t         stage_op_idx;
	uint16_t         current_generation;
	uint8_t          current_dispatch_action;
	uint8_t          current_op_work_kind;
	uint16_t         _pad0;
	uint32_t         task_count;
	uint32_t         next_task;
	uint32_t         max_concurrency;
	uint32_t         stream_task_count;
	YaapAtomicU32    tasks_remaining;
	YaapAtomicU32    tasks_in_flight;
	YaapAtomicU32    pipeline_early_finished;
	int32_t          activated_by;
	int32_t          completed_by;
};

inline bool
PipelineMemoryOverSoftLimit(YaapShmemArea *dsa, const PipelineSharedControl *control)
{
	if (dsa == nullptr || control == nullptr || !ShmemPtrIsValid(control->buffer_state_root))
		return false;
	const auto *state = static_cast<const buffer::YaapBufferSharedState *>(
		YaapShmemGetAddress(dsa, control->buffer_state_root));
	if (state == nullptr)
		return false;
	return buffer::YaapBufferOverSoftLimit(state);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
