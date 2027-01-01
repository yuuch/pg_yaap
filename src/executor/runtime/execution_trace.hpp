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
	uint32_t     headers_align_pad;
	uint64_t     events_stride;
	YaapShmemPtr headers_dp;
	YaapShmemPtr events_dp;
	YaapShmemPtr headers_raw_dp;
	YaapShmemPtr events_raw_dp;
	uint32_t     events_align_pad;
	uint32_t     _pad0;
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

bool YaapTraceInitQuery(PipelineSharedControl *control,
                        YaapShmemArea *dsa,
                        uint32_t num_workers);

bool YaapTraceInitQueryWithConfig(PipelineSharedControl *control,
                                  YaapShmemArea *dsa,
                                  uint32_t num_workers,
                                  YaapTraceLevel mode,
                                  uint32_t capacity_per_slot,
                                  uint64_t max_total_bytes);

bool YaapTraceAttachProcess(PipelineSharedControl *control,
                            YaapShmemArea *dsa,
                            int worker_index,
                            int pid) noexcept;

void YaapTraceDetachProcess(bool aborted = false) noexcept;

YaapTraceExportSummary YaapTraceCollectAndExport(PipelineSharedControl *control,
                                                 YaapShmemArea *dsa,
                                                 bool query_succeeded);

bool YaapTraceWriteChromeJsonToFd(PipelineSharedControl *control,
                                  YaapShmemArea *dsa,
                                  bool query_succeeded,
                                  int fd,
                                  YaapTraceExportSummary *summary_out);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
