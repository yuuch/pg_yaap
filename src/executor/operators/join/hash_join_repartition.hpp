#pragma once

#include "common/exec_host_runtime.hpp"

/*
 * operators/join/hash_join_repartition.hpp
 *
 * Recursive sub-partitioning (DFS depth <= kMaxRepartitionDepth) and bounded
 * unbreakable-skew build chunking for Hybrid Hash Join.
 */

#include "operators/join/hash_join_batch_manager.hpp"

namespace pg_yaap::pipeline::hash_join_hybrid {

void RetireSegmentChain(ExecCtx &ctx, YaapShmemPtr arena_dp, YaapShmemPtr first_dp);

void RetireSubPartitionBuild(ExecCtx &ctx,
                             HashJoinSharedPayload *build,
                             YaapShmemPtr key_first_dp,
                             YaapShmemPtr row_first_dp);

BatchPlan DescribeSubPartitionBatch(ExecCtx &ctx,
                                    ExecHashJoin &join,
                                    HashJoinSharedPayload *build,
                                    const SubPartitionItem &item);

YaapShmemPtr CreateSubPartitionBatch(ExecCtx &ctx,
                                    ExecHashJoin &join,
                                    HashJoinSharedPayload *build,
                                    ProbePayload *p,
                                    const SubPartitionItem &item);

void ReleaseActiveSkewWindow(ExecCtx &ctx,
                             HashJoinSharedPayload *build,
                             ProbePayload *p,
                             bool retire_remaining);

void StartSkewedSubPartitionChunks(ExecCtx &ctx,
                                   ExecHashJoin &join,
                                   HashJoinSharedPayload *build,
                                   ProbePayload *p,
                                   const SubPartitionItem &item,
                                   uint64_t hard_avail);

YaapShmemPtr CreateSkewChunkBatch(ExecCtx &ctx,
                                 ExecHashJoin &join,
                                 HashJoinSharedPayload *build,
                                 ProbePayload *p);

void RepartitionAndPushSubItems(ExecCtx &ctx,
                                ExecHashJoin &join,
                                HashJoinSharedPayload *build,
                                ProbePayload *p,
                                uint32_t root_part,
                                uint32_t new_depth,
                                bool from_top_level,
                                const SubPartitionItem *parent_item);

}  // namespace pg_yaap::pipeline::hash_join_hybrid
