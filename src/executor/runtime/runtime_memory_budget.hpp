#pragma once

/*
 * runtime/runtime_memory_budget.hpp
 *
 * Host-independent query-memory reservation, published-segment eviction, and
 * budget-charged TupleDataCollection helpers for pipeline operators and tasks.
 */

#include <cstdint>

#include "common/exec_host_runtime.hpp"
#include "common/pipeline_types.hpp"

namespace pg_yaap::pipeline {

void RuntimeAcquireExternalBytes(ExecCtx &ctx, uint64_t bytes, const char *what);
void RuntimeReleaseExternalBytes(ExecCtx &ctx, uint64_t bytes);
bool RuntimeOverSoftMemoryLimit(const ExecCtx &ctx);

YaapShmemPtr AllocateChargedTdc(ExecCtx &ctx,
                                uint32_t row_capacity,
                                uint32_t row_width,
                                YaapShmemPtr layout_dp,
                                uint32_t heap_capacity,
                                const char *what);
void FreeChargedTdc(ExecCtx &ctx, YaapShmemPtr tdc_dp);

}  // namespace pg_yaap::pipeline
