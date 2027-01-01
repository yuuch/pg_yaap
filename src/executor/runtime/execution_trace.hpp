#pragma once

/*
 * runtime/execution_trace.hpp
 *
 * Cross-platform Execution Trace & Profiling runtime API (OFF / BASIC / DETAIL).
 *
 * Low-level probe types, clocks, dual-pointer fast paths, and wait macros live
 * in common/trace_probe.hpp so lower executor layers (buffer_manager/, etc.)
 * can emit trace events without violating layer dependency rules.
 */

#include "common/exec_host_runtime.hpp"
#include "common/trace_probe.hpp"

namespace pg_yaap {
namespace pipeline {

struct PipelineSharedControl;

/* Shared header stored at PipelineSharedControl::trace_root in query shared memory. */
struct YaapTraceSharedHeader {
	uint32_t     format_version;
	uint32_t     trace_mode;           /* YaapTraceLevel */
	uint32_t     num_slots;
	uint32_t     capacity_per_slot;
	uint32_t     reported;
	int32_t      leader_pid;
	uint64_t     execution_id;
	uint64_t     origin_ns;
	uint32_t     header_stride;
	uint32_t     _pad0;
	uint64_t     events_stride;
	YaapShmemPtr headers_dp;
	YaapShmemPtr events_dp;
};

/* Internal helpers shared by execution_trace.cpp and execution_trace_export.cpp. */
YaapTraceSharedHeader *YaapTraceResolveSharedHeader(PipelineSharedControl *control,
                                                    YaapShmemArea *dsa) noexcept;
YaapTraceBufferHeader *YaapTraceResolveBufferHeader(YaapTraceSharedHeader *shared,
                                                    YaapShmemArea *dsa,
                                                    uint32_t slot) noexcept;
YaapTraceEvent        *YaapTraceResolveBufferEvents(YaapTraceSharedHeader *shared,
                                                    YaapShmemArea *dsa,
                                                    uint32_t slot) noexcept;

/* ---- Query lifecycle & offline collector/exporter API ---- */

struct YaapTraceExportSummary {
	uint64_t       total_events = 0;
	uint64_t       dropped_events = 0;
	uint64_t       query_duration_ns = 0;
	uint64_t       query_cpu_ns = 0;
	uint64_t       export_duration_ns = 0;
	uint32_t       abnormal_processes = 0;
	YaapTraceLevel trace_mode = YaapTraceLevel::OFF;
	bool           cpu_time_available = false;
	bool           complete = false;
	bool           exported = false;
};

/*
 * Leader: allocate shared trace header and per-process buffers in query DSA,
 * then attach the leader slot (slot 0). Returns true if tracing is active.
 * Allocation failures degrade gracefully (WARNING + disabled, never throws).
 */
bool YaapTraceInitQuery(PipelineSharedControl *control,
                        YaapShmemArea *dsa,
                        uint32_t num_workers);

/*
 * Explicit-config entry point used by unit tests to control mode and capacity
 * directly without PostgreSQL GUC globals.
 */
bool YaapTraceInitQueryWithConfig(PipelineSharedControl *control,
                                  YaapShmemArea *dsa,
                                  uint32_t num_workers,
                                  YaapTraceLevel mode,
                                  uint32_t capacity_per_slot,
                                  uint64_t max_total_bytes);

/*
 * Worker (or leader): attach process-local state to its exclusive DSA buffer.
 * Safe to call when switching slots in the same process (e.g. leader_participates):
 * flushes the previous slot's getrusage delta without finalizing it.
 */
bool YaapTraceAttachProcess(PipelineSharedControl *control,
                            YaapShmemArea *dsa,
                            int worker_index,
                            int pid) noexcept;

/*
 * Process teardown: accumulate final getrusage delta, publish final state
 * (FINALIZED or ABORTED) with a write barrier, and clear process-local pointers.
 * Safe to call multiple times.
 */
void YaapTraceDetachProcess(bool aborted = false) noexcept;

/*
 * Leader: collect all per-process buffers after all workers have stopped,
 * stream Chrome Trace Event JSON to a unique file under pg_yaap.trace_output_dir,
 * and emit summary NOTICE/WARNING. Must be called BEFORE DestroyRuntimeDsm().
 * Never throws; export errors are logged as WARNING.
 */
YaapTraceExportSummary YaapTraceCollectAndExport(PipelineSharedControl *control,
                                                 YaapShmemArea *dsa,
                                                 bool query_succeeded);

/*
 * Direct file export helper (used by both production collector and unit tests).
 * Writes Chrome Trace Event JSON to an already-opened fd using a bounded buffer.
 */
bool YaapTraceWriteChromeJsonToFd(PipelineSharedControl *control,
                                  YaapShmemArea *dsa,
                                  bool query_succeeded,
                                  int fd,
                                  YaapTraceExportSummary *summary_out);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
