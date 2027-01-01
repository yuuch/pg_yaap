#pragma once

#include "common/exec_host_runtime.hpp"

/*
 * operators/sort_window/window_topk.hpp
 *
 * Worker-local per-partition Top-K pre-pruning buffer for ranking window
 * queries (ROW_NUMBER / RANK / DENSE_RANK <= rank_limit).
 */

#include <cstdint>

#include "operators/sort_window/exec_window.hpp"

namespace pg_yaap::pipeline::window_detail {

void ScatterChunkRowToLocalBuffer(const TupleDataLayout *layout,
                                  const PipelineChunk &in,
                                  uint16_t row_idx,
                                  WindowLocalTopKBuffer &buf);

void PruneLocalTopKBuffer(const TupleDataLayout *layout,
                          const uint16_t *part_keys,
                          uint16_t n_part_keys,
                          const SortKeyDesc *order_keys,
                          uint16_t n_order_keys,
                          WindowFuncKind kind,
                          uint64_t rank_limit,
                          WindowLocalTopKBuffer &buf);

void FlushLocalTopKBufferToWriter(ExecCtx &ctx,
                                  const WindowGlobalSinkState &global,
                                  WindowLocalSinkState &local,
                                  uint32_t part,
                                  YaapShmemPtr arena_dp,
                                  buffer::YaapBufferSharedState *budget);

}  // namespace pg_yaap::pipeline::window_detail
