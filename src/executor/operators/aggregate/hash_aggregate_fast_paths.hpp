#pragma once

#include "common/exec_host_runtime.hpp"

/*
 * operators/aggregate/hash_aggregate_fast_paths.hpp
 *
 * Specialized fast-path kernels, DISTINCT aggregate deduplication paths,
 * partition TDC growth helpers, and dense batch output gathering for
 * ExecHashAggregate.
 */

#include <cstdint>

#include "operators/aggregate/exec_hash_aggregate_internal.hpp"

namespace pg_yaap::pipeline::hash_agg_detail {

bool IsSingleStateAggregate(const TupleDataLayout *layout) noexcept;
bool CanLayoutUseSingleStateFilteredFastPath(const TupleDataLayout *layout) noexcept;
bool IsLayoutDirectShortStringEligible(const TupleDataLayout *layout) noexcept;

void MaterializeAggregateInputsIfEncoded(const TupleDataLayout *layout,
                                         PipelineChunk &in);

uint32_t RequiredHeapBytesForChunkRows(const TupleDataLayout *layout,
                                       const PipelineChunk &chunk,
                                       const uint16_t *row_indices,
                                       uint16_t count);

TupleDataCollection *EnsureGlobalPartitionTdcCapacity(ExecCtx &ctx,
                                                      YaapShmemPtr layout_dp,
                                                      const TupleDataLayout *layout,
                                                      HashAggPartition &part,
                                                      const PipelineChunk &chunk,
                                                      const uint16_t *row_indices,
                                                      uint16_t count,
                                                      const char *missing_err_context);

TupleDataCollection *EnsureLocalPartitionTdcCapacity(ExecCtx &ctx,
                                                     HashAggGlobalSinkState &global,
                                                     HashAggLocalSinkState &local,
                                                     uint32_t part_idx,
                                                     HashAggPartition &part,
                                                     const TupleDataLayout *layout,
                                                     YaapShmemPtr layout_dp,
                                                     const PipelineChunk &chunk,
                                                     const uint16_t *row_indices,
                                                     uint16_t count,
                                                     uint64_t local_flush_budget,
                                                     bool track_aht_grow,
                                                     bool clear_topn_on_flush,
                                                     const char *missing_err_context);

void InitDistinctGlobalPartitions(ExecCtx &ctx,
                                  HashAggSharedPayload *payload,
                                  const TupleDataLayout *layout);

void SinkChunkSingleState(ExecCtx &ctx,
                          HashAggLocalSinkState &local,
                          PipelineChunk &in);

SinkResultType SinkChunkDistinctCountShared(ExecCtx &ctx,
                                            HashAggLocalSinkState &local,
                                            HashAggGlobalSinkState &global,
                                            PipelineChunk &in);

SinkResultType SinkChunkDistinctLocal(ExecCtx &ctx,
                                      HashAggLocalSinkState &local,
                                      HashAggGlobalSinkState &global,
                                      PipelineChunk &in);

bool TrySinkChunkDirectShortString(ExecCtx &ctx,
                                   HashAggLocalSinkState &local,
                                   PipelineChunk &in);

bool TrySinkChunkPreAggConsecutiveInt(ExecCtx &ctx,
                                      HashAggLocalSinkState &local,
                                      HashAggGlobalSinkState &global,
                                      PipelineChunk &in,
                                      const HashAggTopNFilterSpec &topn_filter,
                                      SinkResultType &out_res);

bool CanBatchGatherDenseOutput(const TupleDataLayout *layout) noexcept;

void GatherDenseAggregateOutputBatch(const TupleDataLayout *layout,
                                     const TupleDataCollection *tdc,
                                     uint32_t start_row,
                                     uint16_t batch_count,
                                     PipelineChunk &chunk,
                                     uint16_t out_row_base);

}  // namespace pg_yaap::pipeline::hash_agg_detail
