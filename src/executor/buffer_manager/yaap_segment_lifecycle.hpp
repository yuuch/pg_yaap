#pragma once

/*
 * buffer_manager/yaap_segment_lifecycle.hpp
 *
 * Operator-agnostic segment physical lifecycle helpers:
 *   - Seal+Publish transitions for writable local segments
 *   - Dual-arena (large + standard) published-segment eviction coordination
 *   - Published segment-chain spilling under soft-limit or forced pressure
 *   - Read-lease acquisition with transparent spill reload, arena eviction
 *     fallback, generation validation, and caller-supplied wait polling
 *   - Segment-chain retirement
 */

#include <cstdint>
#include <functional>

#include "buffer_manager/yaap_shared_segment_arena.hpp"

namespace pg_yaap {
namespace buffer {

void YaapSegmentSealPublishIfWritable(YaapSharedSegmentDesc *segment);

uint64_t YaapSegmentEvictFromArenas(YaapShmemArea *dsa,
                                    YaapBufferSharedState *buffer_state,
                                    YaapShmemPtr large_arena_dp,
                                    YaapShmemPtr std_arena_dp,
                                    YaapSpillFileSet *spill_fileset,
                                    YaapMemoryContext mcxt,
                                    uint64_t bytes_needed,
                                    const YaapSegmentHandle &exclude = YaapSegmentHandle{},
                                    uint64_t owner_tag = 0);

bool YaapSegmentSpillSingleIfPublished(YaapShmemArea *dsa,
                                       YaapBufferSharedState *buffer_state,
                                       YaapShmemPtr arena_dp,
                                       YaapSharedSegmentDesc *segment,
                                       YaapSpillFileSet *spill_fileset,
                                       YaapMemoryContext mcxt,
                                       const char *file_prefix_tag = "seg",
                                       YaapSpillStore *shared_spill = nullptr);

uint32_t YaapSegmentSpillPublishedChain(YaapShmemArea *dsa,
                                        YaapBufferSharedState *buffer_state,
                                        YaapShmemPtr arena_dp,
                                        YaapShmemPtr first_desc_dp,
                                        YaapSpillFileSet *spill_fileset,
                                        YaapMemoryContext mcxt,
                                        const char *file_prefix_tag,
                                        bool force,
                                        bool stop_when_under_soft_limit = true,
                                        YaapSpillStore *shared_spill = nullptr);

void YaapSegmentAcquireReadOrReload(YaapShmemArea *dsa,
                                    YaapBufferSharedState *buffer_state,
                                    YaapShmemPtr arena_dp,
                                    YaapShmemPtr large_arena_dp,
                                    YaapShmemPtr std_arena_dp,
                                    YaapSpillFileSet *spill_fileset,
                                    YaapMemoryContext mcxt,
                                    YaapSharedSegmentDesc *segment,
                                    const YaapSegmentHandle &handle,
                                    YaapSharedSegmentReadLease *lease,
                                    const std::function<void()> &on_wait_poll,
                                    const char *err_ctx,
                                    uint32_t max_attempts = 50000,
                                    const std::function<bool()> &on_try_evict = {},
                                    YaapSpillStore *shared_spill = nullptr);

[[nodiscard]] uint32_t YaapSegmentRetireChain(YaapShmemArea *dsa,
                                              YaapBufferSharedState *buffer_state,
                                              YaapShmemPtr arena_dp,
                                              YaapShmemPtr first_desc_dp,
                                              bool discard_payload = false,
                                              const std::function<void()> &on_retry_poll = {},
                                              uint32_t max_attempts_per_segment = 50000,
                                              const char *err_ctx = "segment chain");

}  /* namespace buffer */
}  /* namespace pg_yaap */
