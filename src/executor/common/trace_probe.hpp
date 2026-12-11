#pragma once

/*
 * common/trace_probe.hpp
 *
 * Low-level, zero-upper-dependency Execution Trace & Profiling probe header.
 *
 * Placed in src/executor/common/ so lower layers (buffer_manager/, row_store/,
 * vector/) and operators/ can emit trace and wait instrumentation events
 * without depending on runtime/, operators/, or compiler/ (enforced by
 * scripts/check_layer_deps.sh).
 *
 * Design principles:
 *   - Pure user-space, cross-platform (Linux + macOS), zero external deps.
 *   - Two process-local pointers (g_yaap_trace_local & g_yaap_trace_detail_local)
 *     keep OFF and BASIC fast paths to a single null-pointer check.
 *   - Asymmetric clock sampling: CLOCK_MONOTONIC only for Instant events;
 *     CLOCK_MONOTONIC + CLOCK_THREAD_CPUTIME_ID for Duration and Wait events.
 *   - PG siglongjmp-safe: Wait scopes are plain stack POD structs with no
 *     mutable runtime nesting stack; exclusive wait attribution happens offline
 *     during Chrome Trace JSON export.
 */

#include <cstdint>
#include <ctime>

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
}

#include "common/pipeline_types.hpp"

namespace pg_yaap {
namespace pipeline {

static constexpr uint32_t YAAP_TRACE_FORMAT_VERSION = 2u;
static constexpr uint32_t YAAP_TRACE_INVALID_ID     = UINT32_MAX;

/* Trace / Profiling verbosity level (mirrors pg_yaap.trace_mode GUC). */
enum class YaapTraceLevel : uint32_t {
	OFF    = 0,
	BASIC  = 1,
	DETAIL = 2,
};

/* Event categories exported to Chrome Trace JSON / Perfetto. */
enum class YaapTraceCategory : uint32_t {
	EXECUTION = 0,
	SCHEDULER = 1,
	IO        = 2,
	MEMORY    = 3,
	SYNC      = 4,
};

/* Execution trace event types. */
enum class YaapTraceEventType : uint32_t {
	QUERY_EXECUTE     = 1,   /* Leader: overall query execution interval (ph: X) */
	OUTPUT_EMIT       = 2,   /* Leader: OutputSink emit to client (ph: X) */
	LEADER_WAIT       = 3,   /* Leader: WaitLatch for worker ready or DAG completion (ph: X) */
	WORKER_START      = 4,   /* Worker: attached and ready to run tasks (ph: i) */
	WORKER_EXIT       = 5,   /* Worker: leaving main execution loop (ph: i) */
	WORKER_IDLE       = 6,   /* Worker: WaitLatch waiting for ready tasks (ph: X) */
	PIPELINE_READY    = 7,   /* Scheduler: pipeline RUN dependencies satisfied (ph: i) */
	PIPELINE_SCHEDULE = 8,   /* Scheduler: pipeline RUN tasks scheduled (ph: i) */
	PIPELINE_FINISH   = 9,   /* Scheduler: pipeline FINALIZE completed (ph: i) */
	EVENT_SCHEDULE    = 10,  /* Scheduler: Event DAG node activated (ph: i) */
	EVENT_FINISH      = 11,  /* Scheduler: Event DAG node finished (ph: i) */
	TASK_ENQUEUE      = 12,  /* Scheduler: TaskDescriptor pushed to DsmTaskQueue (ph: i) */
	TASK_DEQUEUE      = 13,  /* Worker: TaskDescriptor popped from DsmTaskQueue (ph: i) */
	TASK_EXECUTE      = 14,  /* Worker: actual execution interval of one task (ph: X) */
	WAIT_EVENT        = 15,  /* DETAIL: explicit coarse-grained wait interval (ph: X) */
};

/* Explicit wait subtypes recorded under WAIT_EVENT in DETAIL mode. */
enum class YaapTraceWaitKind : uint32_t {
	NONE                       = 0,
	SPILL_WRITE                = 1,
	SPILL_READ                 = 2,
	SPILL_PREFETCH             = 3,
	MEMORY_EVICT               = 4,
	SEGMENT_RELOAD             = 5,
	MEMORY_RESERVATION_BACKOFF = 6,
	LWLOCK_CONTENDED           = 7,
	OUTPUT_RING_BACKPRESSURE   = 8,
	EPOCH_BARRIER              = 9,
	COUNT                      = 10,
};

/* Compact lock-site identifier stored in YaapTraceEvent::arg for LWLOCK_CONTENDED. */
enum class YaapTraceLockSite : uint32_t {
	UNKNOWN                  = 0,
	OUTPUT_SINK              = 1,
	HASH_AGGREGATE           = 2,
	HASH_AGGREGATE_PARTITION = 3,
	HASH_JOIN                = 4,
	CROSS_PRODUCT            = 5,
	ORDER                    = 6,
	TOP_N                    = 7,
	RANGE_JOIN               = 8,
};

/* Bit flags for YaapTraceEvent::flags. */
static constexpr uint32_t YAAP_TRACE_FLAG_HAS_CPU_TIME = 1u << 0;

/* Task execution outcome packed into YaapTraceEvent::arg. */
enum class YaapTraceTaskOutcome : uint8_t {
	OK        = 0,
	FAILED    = 1,
	CANCELLED = 2,
};

/* Leader wait subtype packed into LEADER_WAIT arg. */
enum class YaapTraceLeaderWaitKind : uint64_t {
	WORKER_READY = 0,
	EVENT_DAG    = 1,
};

/* Compact helpers for packing/unpacking YaapTraceEvent::arg without strings. */
inline constexpr uint64_t
YaapTracePackTaskArg(uint32_t event_id,
                     uint8_t task_kind,
                     uint32_t partition_id = YAAP_TRACE_INVALID_ID,
                     YaapTraceTaskOutcome outcome = YaapTraceTaskOutcome::OK) noexcept
{
	return (static_cast<uint64_t>(partition_id) << 32) |
		(static_cast<uint64_t>(static_cast<uint8_t>(outcome) & 0x0Fu) << 28) |
		(static_cast<uint64_t>(task_kind & 0x0Fu) << 24) |
		static_cast<uint64_t>(event_id & 0x00FFFFFFu);
}

inline constexpr uint32_t
YaapTraceUnpackTaskEventId(uint64_t arg) noexcept
{
	return static_cast<uint32_t>(arg & 0x00FFFFFFu);
}

inline constexpr uint8_t
YaapTraceUnpackTaskKind(uint64_t arg) noexcept
{
	return static_cast<uint8_t>((arg >> 24) & 0x0Fu);
}

inline constexpr YaapTraceTaskOutcome
YaapTraceUnpackTaskOutcome(uint64_t arg) noexcept
{
	return static_cast<YaapTraceTaskOutcome>((arg >> 28) & 0x0Fu);
}

inline constexpr uint32_t
YaapTraceUnpackTaskPartitionId(uint64_t arg) noexcept
{
	return static_cast<uint32_t>(arg >> 32);
}

inline constexpr uint64_t
YaapTracePackEventArg(uint8_t task_kind, uint32_t task_count) noexcept
{
	return (static_cast<uint64_t>(task_count) << 32) |
		static_cast<uint64_t>(task_kind & 0xFFu);
}

inline constexpr uint8_t
YaapTraceUnpackEventKind(uint64_t arg) noexcept
{
	return static_cast<uint8_t>(arg & 0xFFu);
}

inline constexpr uint32_t
YaapTraceUnpackEventTaskCount(uint64_t arg) noexcept
{
	return static_cast<uint32_t>(arg >> 32);
}

/*
 * Cache-line-sized (64B) shared-memory Trace Event record (POD, no pointers).
 * Wall timestamps are relative to shared->origin_ns; CPU timestamps are
 * relative to the owning slot's cpu_origin_ns.
 */
struct alignas(64) YaapTraceEvent {
	uint64_t timestamp_ns;      /* Monotonic wall start relative to query origin */
	uint64_t duration_ns;       /* Wall duration (0 for Instant events) */
	uint64_t cpu_timestamp_ns;  /* Thread CPU start relative to slot cpu_origin_ns */
	uint64_t cpu_duration_ns;   /* Thread on-CPU duration (0 for Instant events) */
	uint64_t arg;               /* Compact payload (task info / wait bytes / site_id) */
	uint32_t event_type;        /* YaapTraceEventType */
	uint32_t category;          /* YaapTraceCategory */
	uint32_t pipeline_id;       /* Explicit or inherited from current Task */
	uint32_t task_id;           /* Explicit or inherited from current Task */
	uint32_t wait_kind;         /* YaapTraceWaitKind (0 for non-wait events) */
	uint32_t flags;             /* YAAP_TRACE_FLAG_* bitmask */
};
static_assert(sizeof(YaapTraceEvent) == 64, "YaapTraceEvent must fit in one 64B cache line");
static_assert(alignof(YaapTraceEvent) == 64, "YaapTraceEvent must be 64-byte aligned");

/* Lifecycle state of a per-process Trace Buffer. */
enum class YaapTraceBufferState : uint32_t {
	UNUSED    = 0,
	ACTIVE    = 1,
	FINALIZED = 2,
	ABORTED   = 3,
};

/*
 * Per-process Trace Buffer header stored in query DSA.
 * Cache-line aligned so each process writes exclusively to its own cache lines.
 */
struct alignas(PG_CACHE_LINE_SIZE) YaapTraceBufferHeader {
	uint32_t         format_version;
	uint32_t         state;                  /* YaapTraceBufferState */
	uint64_t         execution_id;
	int32_t          worker_id;              /* LEADER_WORKER_INDEX (-1) or 0..N-1 */
	int32_t          pid;                    /* OS process ID */
	uint32_t         capacity;               /* Maximum YaapTraceEvent entries */
	uint32_t         cpu_clock_available;    /* 1 if CLOCK_THREAD_CPUTIME_ID succeeded */
	pg_atomic_uint64 event_count;            /* Published event count [0..capacity] */
	pg_atomic_uint64 dropped_count;          /* Events dropped when buffer full */
	uint64_t         cpu_origin_ns;          /* Slot-local CLOCK_THREAD_CPUTIME_ID origin */
	uint64_t         rusage_user_ns;         /* Accumulated getrusage user CPU ns */
	uint64_t         rusage_sys_ns;          /* Accumulated getrusage system CPU ns */
	uint64_t         voluntary_ctxt_switches;
	uint64_t         involuntary_ctxt_switches;
	uint64_t         minor_page_faults;
	uint64_t         major_page_faults;
	uint32_t         cpu_origin_initialized; /* 1 once cpu_origin_ns is anchored */
	uint32_t         _pad0;
};
static_assert(sizeof(YaapTraceBufferHeader) % PG_CACHE_LINE_SIZE == 0,
              "YaapTraceBufferHeader must be a multiple of PG_CACHE_LINE_SIZE");

/*
 * Cross-platform monotonic wall + thread CPU time capture.
 */
struct YaapTraceTimePoint {
	uint64_t monotonic_ns = 0;
	uint64_t cpu_ns       = 0;
	bool     cpu_valid    = false;
};

inline uint64_t
YaapTraceNow() noexcept
{
	struct timespec ts;
	if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
		return 0;
	return static_cast<uint64_t>(ts.tv_sec) * UINT64_C(1000000000) +
		static_cast<uint64_t>(ts.tv_nsec);
}

inline uint64_t
YaapTraceThreadCpuNow(bool *ok = nullptr) noexcept
{
	struct timespec ts;
	if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0)
	{
		if (ok != nullptr)
			*ok = false;
		return 0;
	}
	if (ok != nullptr)
		*ok = true;
	return static_cast<uint64_t>(ts.tv_sec) * UINT64_C(1000000000) +
		static_cast<uint64_t>(ts.tv_nsec);
}

inline YaapTraceTimePoint
YaapTraceCaptureTime() noexcept
{
	YaapTraceTimePoint tp{};
	tp.monotonic_ns = YaapTraceNow();
	tp.cpu_ns = YaapTraceThreadCpuNow(&tp.cpu_valid);
	return tp;
}

/*
 * Process-local handle to the currently attached per-process Trace Buffer.
 */
struct YaapTraceLocalState {
	YaapTraceBufferHeader *header = nullptr;
	YaapTraceEvent        *events = nullptr;
	uint64_t               origin_ns = 0;
	uint64_t               cpu_origin_ns = 0;
	uint64_t               event_count = 0;
	uint64_t               dropped_count = 0;
	uint32_t               capacity = 0;
	YaapTraceLevel         mode = YaapTraceLevel::OFF;
	bool                   cpu_clock_available = false;

	/* Implicit task context propagated to nested DETAIL wait probes. */
	uint32_t               current_pipeline_id = YAAP_TRACE_INVALID_ID;
	uint32_t               current_task_id = YAAP_TRACE_INVALID_ID;
	uint32_t               current_event_id = YAAP_TRACE_INVALID_ID;

	/* Baseline getrusage(RUSAGE_SELF) snapshot for the current attach window. */
	bool                   rusage_start_valid = false;
	uint64_t               rusage_start_user_ns = 0;
	uint64_t               rusage_start_sys_ns = 0;
	uint64_t               rusage_start_nvcsw = 0;
	uint64_t               rusage_start_nivcsw = 0;
	uint64_t               rusage_start_minflt = 0;
	uint64_t               rusage_start_majflt = 0;
};

/*
 * Dual process-local pointers for zero-overhead gating:
 *   - g_yaap_trace_local:        non-null in BASIC and DETAIL modes.
 *   - g_yaap_trace_detail_local: non-null ONLY in DETAIL mode.
 */
extern YaapTraceLocalState *g_yaap_trace_local;
extern YaapTraceLocalState *g_yaap_trace_detail_local;

inline bool
YaapTraceIsEnabled() noexcept
{
	return g_yaap_trace_local != nullptr;
}

inline bool
YaapTraceIsDetailEnabled() noexcept
{
	return g_yaap_trace_detail_local != nullptr;
}

inline void
YaapTraceSetCurrentTask(uint32_t pipeline_id,
                        uint32_t task_id,
                        uint32_t event_id) noexcept
{
	if (unlikely(g_yaap_trace_local != nullptr))
	{
		g_yaap_trace_local->current_pipeline_id = pipeline_id;
		g_yaap_trace_local->current_task_id = task_id;
		g_yaap_trace_local->current_event_id = event_id;
	}
}

inline void
YaapTraceClearCurrentTask() noexcept
{
	if (unlikely(g_yaap_trace_local != nullptr))
	{
		g_yaap_trace_local->current_pipeline_id = YAAP_TRACE_INVALID_ID;
		g_yaap_trace_local->current_task_id = YAAP_TRACE_INVALID_ID;
		g_yaap_trace_local->current_event_id = YAAP_TRACE_INVALID_ID;
	}
}

/* Core recording primitives implemented in runtime/execution_trace.cpp. */
void YaapTraceRecordInstantImpl(YaapTraceEventType event_type,
                                YaapTraceCategory category,
                                uint32_t pipeline_id,
                                uint32_t task_id,
                                uint64_t arg) noexcept;

void YaapTraceRecordDurationImpl(YaapTraceEventType event_type,
                                 YaapTraceCategory category,
                                 uint32_t pipeline_id,
                                 uint32_t task_id,
                                 const YaapTraceTimePoint &begin_time,
                                 const YaapTraceTimePoint &end_time,
                                 uint64_t arg,
                                 YaapTraceWaitKind wait_kind = YaapTraceWaitKind::NONE) noexcept;

/* Wall-only overload kept for synthetic/manual duration recording (tests). */
void YaapTraceRecordDurationWallImpl(YaapTraceEventType event_type,
                                     YaapTraceCategory category,
                                     uint32_t pipeline_id,
                                     uint32_t task_id,
                                     uint64_t begin_ns,
                                     uint64_t end_ns,
                                     uint64_t arg,
                                     YaapTraceWaitKind wait_kind = YaapTraceWaitKind::NONE) noexcept;

inline void
YaapTraceInstant(YaapTraceEventType event_type,
                 YaapTraceCategory category = YaapTraceCategory::EXECUTION,
                 uint32_t pipeline_id = YAAP_TRACE_INVALID_ID,
                 uint32_t task_id = YAAP_TRACE_INVALID_ID,
                 uint64_t arg = 0) noexcept
{
	if (unlikely(YaapTraceIsEnabled()))
		YaapTraceRecordInstantImpl(event_type, category, pipeline_id, task_id, arg);
}

inline void
YaapTraceDuration(YaapTraceEventType event_type,
                  YaapTraceCategory category,
                  uint32_t pipeline_id,
                  uint32_t task_id,
                  uint64_t begin_ns,
                  uint64_t end_ns,
                  uint64_t arg = 0) noexcept
{
	if (unlikely(YaapTraceIsEnabled()))
		YaapTraceRecordDurationWallImpl(event_type, category, pipeline_id, task_id,
		                                begin_ns, end_ns, arg);
}

/*
 * Explicit scope context for Begin/End tracing (BASIC + DETAIL).
 */
struct YaapTraceScope {
	YaapTraceTimePoint begin_time{};
	uint32_t           event_type = 0;
	uint32_t           category = 0;
	uint32_t           pipeline_id = YAAP_TRACE_INVALID_ID;
	uint32_t           task_id = YAAP_TRACE_INVALID_ID;
	uint64_t           arg = 0;
	bool               active = false;
};

inline YaapTraceScope
YaapTraceBegin(YaapTraceEventType event_type,
               YaapTraceCategory category = YaapTraceCategory::EXECUTION,
               uint32_t pipeline_id = YAAP_TRACE_INVALID_ID,
               uint32_t task_id = YAAP_TRACE_INVALID_ID,
               uint64_t arg = 0) noexcept
{
	YaapTraceScope scope{};
	if (unlikely(YaapTraceIsEnabled()))
	{
		scope.begin_time = YaapTraceCaptureTime();
		scope.event_type = static_cast<uint32_t>(event_type);
		scope.category = static_cast<uint32_t>(category);
		scope.pipeline_id = pipeline_id;
		scope.task_id = task_id;
		scope.arg = arg;
		scope.active = true;
	}
	return scope;
}

inline void
YaapTraceEnd(YaapTraceScope *scope) noexcept
{
	if (unlikely(scope != nullptr && scope->active))
	{
		scope->active = false;
		if (YaapTraceIsEnabled())
		{
			const YaapTraceTimePoint end_time = YaapTraceCaptureTime();
			YaapTraceRecordDurationImpl(static_cast<YaapTraceEventType>(scope->event_type),
			                            static_cast<YaapTraceCategory>(scope->category),
			                            scope->pipeline_id,
			                            scope->task_id,
			                            scope->begin_time,
			                            end_time,
			                            scope->arg);
		}
	}
}

inline void
YaapTraceEnd(YaapTraceScope *scope, uint64_t override_arg) noexcept
{
	if (scope != nullptr)
		scope->arg = override_arg;
	YaapTraceEnd(scope);
}

/* Lightweight RAII guard for nested duration scopes (BASIC + DETAIL). */
class YaapTraceScoped {
public:
	YaapTraceScoped(YaapTraceEventType event_type,
	                YaapTraceCategory category = YaapTraceCategory::EXECUTION,
	                uint32_t pipeline_id = YAAP_TRACE_INVALID_ID,
	                uint32_t task_id = YAAP_TRACE_INVALID_ID,
	                uint64_t arg = 0) noexcept
		: scope_(YaapTraceBegin(event_type, category, pipeline_id, task_id, arg))
	{
	}

	~YaapTraceScoped() noexcept
	{
		YaapTraceEnd(&scope_);
	}

	void SetArg(uint64_t arg) noexcept { scope_.arg = arg; }
	void Finish() noexcept { YaapTraceEnd(&scope_); }
	void Finish(uint64_t arg) noexcept { YaapTraceEnd(&scope_, arg); }
	void Cancel() noexcept { scope_.active = false; }

	YaapTraceScoped(const YaapTraceScoped &) = delete;
	YaapTraceScoped &operator=(const YaapTraceScoped &) = delete;

private:
	YaapTraceScope scope_;
};

/*
 * Explicit POD wait scope for DETAIL mode instrumentation.
 * Automatically inherits current_pipeline_id / current_task_id from
 * g_yaap_trace_detail_local. Safe across PG siglongjmp (no heap, no global
 * nesting stack).
 */
struct YaapTraceWaitScope {
	YaapTraceTimePoint begin_time{};
	uint32_t           category = 0;
	uint32_t           wait_kind = 0;
	uint64_t           arg = 0;
	bool               active = false;
};

inline YaapTraceWaitScope
YaapTraceWaitBegin(YaapTraceCategory category,
                   YaapTraceWaitKind wait_kind,
                   uint64_t arg = 0) noexcept
{
	YaapTraceWaitScope scope{};
	if (unlikely(YaapTraceIsDetailEnabled()))
	{
		scope.begin_time = YaapTraceCaptureTime();
		scope.category = static_cast<uint32_t>(category);
		scope.wait_kind = static_cast<uint32_t>(wait_kind);
		scope.arg = arg;
		scope.active = true;
	}
	return scope;
}

inline void
YaapTraceWaitEnd(YaapTraceWaitScope *scope) noexcept
{
	if (unlikely(scope != nullptr && scope->active))
	{
		scope->active = false;
		YaapTraceLocalState *local = g_yaap_trace_detail_local;
		if (local != nullptr)
		{
			const YaapTraceTimePoint end_time = YaapTraceCaptureTime();
			YaapTraceRecordDurationImpl(YaapTraceEventType::WAIT_EVENT,
			                            static_cast<YaapTraceCategory>(scope->category),
			                            local->current_pipeline_id,
			                            local->current_task_id,
			                            scope->begin_time,
			                            end_time,
			                            scope->arg,
			                            static_cast<YaapTraceWaitKind>(scope->wait_kind));
		}
	}
}

inline void
YaapTraceWaitEnd(YaapTraceWaitScope *scope, uint64_t override_arg) noexcept
{
	if (scope != nullptr)
		scope->arg = override_arg;
	YaapTraceWaitEnd(scope);
}

/*
 * Zero-overhead-on-uncontended LWLock acquire helper for DETAIL mode.
 *
 * - OFF / BASIC: single null-pointer check -> direct LWLockAcquire.
 * - DETAIL: tries LWLockConditionalAcquire first; uncontended acquires take
 *   zero clock reads and emit zero trace events. Only genuinely contended
 *   acquires record a SYNC / LWLOCK_CONTENDED wait interval.
 */
inline void
YaapLWLockAcquireTraced(LWLock *lock,
                        LWLockMode mode,
                        YaapTraceLockSite site)
{
	if (likely(!YaapTraceIsDetailEnabled()))
	{
		LWLockAcquire(lock, mode);
		return;
	}
	if (LWLockConditionalAcquire(lock, mode))
		return;
	YaapTraceWaitScope wait_scope = YaapTraceWaitBegin(
		YaapTraceCategory::SYNC,
		YaapTraceWaitKind::LWLOCK_CONTENDED,
		static_cast<uint64_t>(site));
	LWLockAcquire(lock, mode);
	YaapTraceWaitEnd(&wait_scope);
}

/*
 * Fast-path macros that skip argument evaluation completely when trace is off.
 */
#define YAAP_TRACE_INSTANT(type, cat, pid, tid, arg) \
	do { \
		if (unlikely(::pg_yaap::pipeline::YaapTraceIsEnabled())) \
			::pg_yaap::pipeline::YaapTraceRecordInstantImpl( \
				(type), (cat), (pid), (tid), (arg)); \
	} while (0)

}  /* namespace pipeline */
}  /* namespace pg_yaap */
