#pragma once

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "utils/dsa.h"
#include "storage/sharedfileset.h"
}

#include <sys/types.h>  /* pid_t */

#include "buffer_manager/yaap_buffer_shared.hpp"
#include "common/exec_runtime_config.hpp"
#include "runtime/dsm_task_queue.hpp"

struct PGPROC;

namespace pg_yaap {
namespace pipeline {

/*
 * shm_toc keys for the MetaPipeline runtime DSM segment.
 * Workers attach to the shared segment and reconstruct ExecOperator
 * instances from the DSA-resident FrozenCompiledPlan reachable via
 * PipelineSharedControl::plan_image_root. Keys use the 0xD800000000000000
 * high-bit range; retired keys 0x...0002..0007 must not be reused.
 */
static constexpr uint64 PIPELINE_DSM_KEY_CONTROL      = UINT64CONST(0xD800000000000001);
static constexpr uint64 PIPELINE_DSM_KEY_DSA          = UINT64CONST(0xD800000000000008);
static constexpr uint64 PIPELINE_DSM_KEY_TASK_QUEUE   = UINT64CONST(0xD800000000000009);
/*
 * Per-worker startup-ready bit array:
 * pg_atomic_uint32[control->num_workers] in DSM. Workers set their slot to 1
 * AFTER BackgroundWorkerInitializeConnectionByOid() returns, making PGPROC
 * discoverable via BackendPidGetProc.
 */
static constexpr uint64 PIPELINE_DSM_KEY_WORKER_READY = UINT64CONST(0xD80000000000000A);

static constexpr uint32 PIPELINE_DSM_MAGIC = 0x56505043;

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
	uint32           magic;                /* == PIPELINE_DSM_MAGIC */
	int32            num_pipelines;        /* length of PipelineSpec[] inside CompiledPlanImage */
	dsa_pointer      plan_image_root;      /* DSA allocation holding 64B-aligned CompiledPlanImage */
	dsa_pointer      plan_image_aligned_dp;/* 64B-aligned base dsa_pointer (plan_image_root + pad) */
	uint32           plan_image_bytes;     /* frozen image byte size (multiple of 64) */
	uint32           plan_image_align_pad; /* byte offset [0..63] inside plan_image_root to 64B base */
	dsa_pointer      stage_slots_root;     /* DSA pointer to StageExecSlot[num_stages] */
	uint32           num_stages;           /* dense StageId count across all pipelines */
	dsa_pointer      shared_channels_root; /* DSA pointer to SharedChannelState[num_shared_channels] */
	uint32           num_shared_channels;  /* dense SharedChannelId count across all pipelines */
	dsa_pointer      runtime_filters_root; /* DSA pointer to dsa_pointer[num_runtime_filters] */
	uint32           num_runtime_filters;  /* runtime Bloom/MinMax filters materialized per epoch */
	dsa_pointer      runtime_params_root;  /* DSA pointer to RuntimeParamEntry[num_runtime_params] */
	uint32           num_runtime_params;
	dsa_pointer      runtime_param_str_root; /* DSA pointer to char[runtime_param_str_bytes] */
	uint32           runtime_param_str_bytes;

	pid_t            leader_pid;
	struct PGPROC   *leader_proc;
	pg_atomic_uint32 shutdown_requested;

	dsa_pointer      meta_pipeline_states_root; /* MetaPipelineShmState[meta_pipeline_count] */
	dsa_pointer      meta_slot_locks_root;      /* pg_atomic_uint32[meta_pipeline_count * slot_cap] */
	uint32           meta_pipeline_count;

	dsa_pointer      event_states_root;
	dsa_pointer      event_successors_root;
	dsa_pointer      event_drain_order_root;
	uint32           event_count;
	pg_atomic_uint32 events_remaining;
	pg_atomic_uint32 scheduler_busy;
	pg_atomic_uint32 scheduler_dirty;
	uint32           active_exclusive_run;
	/*
	 * Single atomic word encoding (epoch_generation << 1) | EpochPhase.
	 * Replaces the former separate scheduler_started / epoch_active / plan_epoch
	 * atomics so workers never observe a torn (active, epoch) pair.
	 * Drain invariant: workers increment workers_in_epoch BEFORE re-checking
	 * epoch_state == ACTIVE(target_epoch); leader stores IDLE(epoch) with a
	 * full barrier and then waits until workers_in_epoch == 0.
	 */
	pg_atomic_uint32 epoch_state;
	pg_atomic_uint32 workers_in_epoch;

	int32            num_workers;
	/* Backend-local execution settings captured before bgworker launch. */
	pg_yaap::ExecRuntimeConfig runtime_config;
	uint8            jit_mode;
	uint8            instrument_enabled;
	uint8            instrument_timing;
	/* Aggregate SeqScan deform JIT telemetry recorded across workers. */
	pg_atomic_uint64 jit_compile_ns;
	pg_atomic_uint32 jit_compiled_count;
	pg_atomic_uint32 jit_cache_hit_count;
	pg_atomic_uint32 generic_deform_count;
	/*
	 * Set (once) by whichever process of the query first decodes or computes a
	 * special NUMERIC value (-Infinity / Infinity / NaN); see
	 * yaap::core::decimal_special.  While it is 0 the DECIMAL kernels skip
	 * their special-value paths.
	 */
	pg_atomic_uint32 decimal_special_seen;

	/*
	 * Optional per-query Execution Trace storage (OFF=0, BASIC=1, DETAIL=2).
	 * Leader allocates per-process append-only buffers before launching workers
	 * and publishes trace_root with a write barrier before setting trace_mode.
	 */
	pg_atomic_uint32 trace_mode;
	pg_atomic_uint32 trace_execution_path;
	dsa_pointer      trace_root;

	/* Query-scoped accounting for DSA-backed breaker storage. */
	uint64_t         dsa_limit_bytes = 0;
	dsa_pointer      buffer_state_root;
	/* Stable root for lazy shared breaker segments. */
	dsa_pointer      shared_segment_arena_root;
	dsa_pointer      large_shared_segment_arena_root;
	pg_atomic_uint32 next_partition_probe_arena_id;
	/* Logical reservations for simultaneously resident hybrid initial batches. */
	pg_atomic_uint64 hybrid_resident_bytes;
	/* Set to 1 once spill_fileset has been initialized via SharedFileSetInit(). */
	uint8            spill_fileset_initialized;
	/* Query-scoped spill namespace; initialized by the leader in DSM. */
	SharedFileSet    spill_fileset;
};

inline uint32_t *
DecimalSpecialSharedFlag(PipelineSharedControl *control) noexcept
{
	return control != nullptr ? const_cast<uint32_t *>(&control->decimal_special_seen.value) : nullptr;
}

/* Shared MetaPipeline lifecycle state across all producer pipelines sharing one
 * logical sink. Coordinates exclusive partial-state slot leases [0, slot_capacity),
 * early sink saturation propagation, and single-Finalize enforcement. */
struct MetaPipelineShmState
{
	uint32_t         meta_pipeline_id;
	int32_t          sink_pipeline_id;
	uint32_t         slot_capacity;
	uint32_t         slot_locks_offset;
	pg_atomic_uint32 used_slot_count;
	pg_atomic_uint32 sink_saturated;
	pg_atomic_uint32 finalized_once;
};

enum class SharedEventPhase : uint8_t { WAITING, RUNNING, FINISHED };

/* Scheduler-owned explicit Event DAG node state. */
struct EventShmState
{
	uint32_t         successor_offset;
	uint32_t         successor_count;
	uint32_t         dependencies_remaining;
	/* Explicit reverse-topological distance to terminal event (0 = terminal root);
	 * smaller values are closer to output for drain-first scheduling. */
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
	pg_atomic_uint32 tasks_remaining;
	pg_atomic_uint32 tasks_in_flight;
	/* Per-PIPELINE_RUN early finish (e.g. mid-op ExecLimit reached LIMIT 0/N);
	 * scoped strictly to this pipeline event so sibling pipelines sharing the
	 * same MetaPipeline sink (such as UNION ALL branches) keep running. */
	pg_atomic_uint32 pipeline_early_finished;
	int32_t          activated_by;
	int32_t          completed_by;
};

inline bool
PipelineMemoryOverSoftLimit(dsa_area *dsa, const PipelineSharedControl *control)
{
	if (dsa == nullptr || control == nullptr || !DsaPointerIsValid(control->buffer_state_root))
		return false;
	const auto *state = static_cast<const buffer::YaapBufferSharedState *>(
		dsa_get_address(dsa, control->buffer_state_root));
	if (state == nullptr)
		return false;
	return pg_atomic_read_u64(const_cast<pg_atomic_uint64 *>(&state->resident_bytes)) >=
		state->soft_limit;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
