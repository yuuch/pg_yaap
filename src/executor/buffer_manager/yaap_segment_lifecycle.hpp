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
 *
 * Operators retain full ownership of logical eviction policies (which
 * partition, run, or batch to spill/retire) while delegating physical segment
 * state transitions and reload/pin coordination here.
 */

extern "C" {
#include "postgres.h"
#include "storage/sharedfileset.h"
#include "utils/dsa.h"
}

#include <cstdint>
#include <functional>

#include "buffer_manager/yaap_shared_segment_arena.hpp"

namespace pg_yaap {
namespace buffer {

void YaapSegmentSealPublishIfWritable(YaapSharedSegmentDesc *segment);

uint64_t YaapSegmentEvictFromArenas(dsa_area *dsa,
                                    YaapBufferSharedState *buffer_state,
                                    dsa_pointer large_arena_dp,
                                    dsa_pointer std_arena_dp,
                                    SharedFileSet *spill_fileset,
                                    MemoryContext mcxt,
                                    uint64_t bytes_needed,
                                    const YaapSegmentHandle &exclude = YaapSegmentHandle{},
                                    uint64_t owner_tag = 0);

bool YaapSegmentSpillSingleIfPublished(dsa_area *dsa,
                                       YaapBufferSharedState *buffer_state,
                                       dsa_pointer arena_dp,
                                       YaapSharedSegmentDesc *segment,
                                       SharedFileSet *spill_fileset,
                                       MemoryContext mcxt,
                                       const char *file_prefix_tag = "seg",
                                       YaapSpillStore *shared_spill = nullptr);

uint32_t YaapSegmentSpillPublishedChain(dsa_area *dsa,
                                        YaapBufferSharedState *buffer_state,
                                        dsa_pointer arena_dp,
                                        dsa_pointer first_desc_dp,
                                        SharedFileSet *spill_fileset,
                                        MemoryContext mcxt,
                                        const char *file_prefix_tag,
                                        bool force,
                                        bool stop_when_under_soft_limit = true,
                                        YaapSpillStore *shared_spill = nullptr);

void YaapSegmentAcquireReadOrReload(dsa_area *dsa,
                                    YaapBufferSharedState *buffer_state,
                                    dsa_pointer arena_dp,
                                    dsa_pointer large_arena_dp,
                                    dsa_pointer std_arena_dp,
                                    SharedFileSet *spill_fileset,
                                    MemoryContext mcxt,
                                    YaapSharedSegmentDesc *segment,
                                    const YaapSegmentHandle &handle,
                                    YaapSharedSegmentReadLease *lease,
                                    const std::function<void()> &on_wait_poll,
                                    const char *err_ctx,
                                    uint32_t max_attempts = 50000,
                                    const std::function<bool()> &on_try_evict = {},
                                    YaapSpillStore *shared_spill = nullptr);

[[nodiscard]] uint32_t YaapSegmentRetireChain(dsa_area *dsa,
                                              YaapBufferSharedState *buffer_state,
                                              dsa_pointer arena_dp,
                                              dsa_pointer first_desc_dp,
                                              bool discard_payload = false,
                                              const std::function<void()> &on_retry_poll = {},
                                              uint32_t max_attempts_per_segment = 50000,
                                              const char *err_ctx = "segment chain");

}  /* namespace buffer */
}  /* namespace pg_yaap */
