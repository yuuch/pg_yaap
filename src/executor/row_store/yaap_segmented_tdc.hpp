#pragma once

#include <functional>

#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "common/exec_host_runtime.hpp"
#include "row_store/tuple_data_collection.hpp"

namespace pg_yaap {
namespace buffer {

using namespace pipeline;

struct YaapTdcSpillImageHeader
{
	uint32_t magic;
	uint16_t version;
	uint16_t reserved;
	uint32_t row_width;
	uint32_t row_capacity;
	uint32_t heap_capacity;
	uint32_t row_count;
	uint32_t heap_used;
	uint64_t checksum;
};

bool YaapSegmentedTdcSpill(const TupleDataCollection *tdc,
                           YaapSpillStore *store, YaapSpillExtent *extent);

TupleDataCollection *YaapSegmentedTdcReload(const YaapSpillExtent &extent,
                                            YaapSpillStore *store,
                                            YaapMemoryContext context,
                                            YaapShmemPtr layout_dp);

struct YaapSegmentedRowHandle
{
	YaapSegmentHandle segment;
	uint32_t row_index = UINT32_MAX;

	bool IsValid() const { return segment.IsValid() && row_index != UINT32_MAX; }
};

/* Process-local writer state; every referenced payload is in shared memory. */
struct YaapSegmentedTdc
{
	YaapShmemPtr arena_dp = kInvalidShmemPtr;
	YaapShmemPtr layout_dp = kInvalidShmemPtr;
	uint32_t owner_worker = UINT32_MAX;
	uint64_t owner_tag = 0;
	uint32_t row_width = 0;
	uint32_t row_capacity = 0;
	uint32_t heap_capacity = 0;
	YaapSegmentHandle first;
	YaapSegmentHandle active;
	uint32_t segment_count = 0;
	uint64_t row_count = 0;
	YaapShmemPtr spill_cursor_dp = kInvalidShmemPtr;
	bool zero_payload = true;
	/* Keep rotated non-tail pages in SEALED_LOCAL when an index (such as
	 * segmented AggregateHashTable) still mutates or rehashes older pages. */
	bool publish_on_rotate = true;
};

struct YaapSegmentedTdcReader
{
	YaapShmemPtr arena_dp = kInvalidShmemPtr;
	YaapShmemPtr current_desc_dp = kInvalidShmemPtr;
	YaapSegmentHandle current_segment;
	uint32_t row_index = 0;
	YaapSharedSegmentReadLease lease;
};

struct YaapSegmentedTdcSharedDesc
{
	YaapShmemPtr arena_dp;
	YaapShmemPtr first_desc_dp;
	YaapShmemPtr layout_dp;
	uint32_t row_width;
	uint32_t row_capacity;
	uint32_t heap_capacity;
	uint64_t row_count;
};

/*
 * Computes initial (row_capacity, heap_capacity) for a segment of size
 * `segment_size` based on the first observed row's non-inline string heap size.
 * Packs fixed-width / inline-string rows densely without reserving unused heap
 * when `first_row_heap_bytes == 0`.
 */
void YaapSegmentedTdcComputeAdaptiveGeometry(uint32_t segment_size,
                                             uint32_t row_width,
                                             uint32_t first_row_heap_bytes,
                                             uint32_t *out_row_capacity,
                                             uint32_t *out_heap_capacity) noexcept;

/*
 * Computes initial (row_capacity, heap_capacity) using
 * TupleDataCollectionDefaultHeapCapacity(layout, rows) bounded by `max_rows`.
 * When `fill_slack_heap` is true, maximizes row count up to `max_rows` and
 * assigns any remaining segment slack bytes to string heap when default heap > 0.
 */
void YaapSegmentedTdcComputeDefaultGeometry(const TupleDataLayout *layout,
                                            uint32_t segment_size,
                                            uint32_t max_rows,
                                            bool fill_slack_heap,
                                            uint32_t *out_row_capacity,
                                            uint32_t *out_heap_capacity) noexcept;

void YaapSegmentedTdcInit(YaapSegmentedTdc *tdc, YaapShmemPtr arena_dp,
                          YaapShmemPtr layout_dp, uint32_t owner_worker,
                          uint32_t row_width, uint32_t row_capacity,
                          uint32_t heap_capacity, uint64_t owner_tag = 0,
                          const char *purpose = "unspecified",
                          bool zero_payload = true);

/*
 * Reconstructs a YaapSegmentedTdc writer handle attached to an existing
 * segment chain [first_desc_dp .. tail_desc_dp].
 */
void YaapSegmentedTdcReattachChain(YaapShmemArea *dsa,
                                   YaapSegmentedTdc *tdc,
                                   YaapShmemPtr arena_dp,
                                   YaapShmemPtr layout_dp,
                                   uint32_t owner_worker,
                                   YaapShmemPtr first_desc_dp,
                                   YaapShmemPtr tail_desc_dp,
                                   uint32_t fallback_row_width,
                                   uint32_t fallback_row_capacity,
                                   uint32_t fallback_heap_capacity,
                                   uint64_t row_count,
                                   uint64_t owner_tag = 0,
                                   const char *purpose = "reattached");

YaapShmemPtr YaapSegmentedTdcFirstDescDp(YaapShmemArea *dsa,
                                         const YaapSegmentedTdc &tdc) noexcept;

bool YaapSegmentedTdcHasWritableActive(YaapShmemArea *dsa,
                                       const YaapSegmentedTdc &tdc) noexcept;

bool YaapSegmentedTdcActiveHasSpace(YaapShmemArea *dsa,
                                    const YaapSegmentedTdc &tdc,
                                    uint32_t required_heap_bytes) noexcept;

bool YaapSegmentedTdcSealAndSpillActive(YaapShmemArea *dsa,
                                        YaapBufferSharedState *buffer_state,
                                        YaapSegmentedTdc *tdc,
                                        YaapSpillFileSet *spill_fileset,
                                        YaapMemoryContext mcxt,
                                        const char *file_prefix_tag,
                                        bool force_spill,
                                        YaapSpillStore *shared_spill = nullptr,
                                        bool strict_spill_error = false);

uint32_t YaapSegmentedTdcSpillChain(YaapShmemArea *dsa,
                                    YaapBufferSharedState *buffer_state,
                                    YaapSegmentedTdc *tdc,
                                    YaapSpillFileSet *spill_fileset,
                                    YaapMemoryContext mcxt,
                                    const char *file_prefix_tag,
                                    bool force,
                                    bool stop_when_under_soft_limit = true,
                                    YaapSpillStore *shared_spill = nullptr,
                                    bool seal_active = false);

enum class YaapSegmentedTdcRotatePolicy : uint8_t
{
	NONE = 0,
	SINGLE_ON_SOFT_LIMIT = 1,
	SINGLE_FORCE = 2,
	CHAIN_UNTIL_SOFT_LIMIT = 3,
};

struct YaapSegmentedTdcSpillRetryOptions
{
	YaapSpillFileSet            *spill_fileset = nullptr;
	YaapMemoryContext            mcxt = nullptr;
	const char                  *file_prefix_tag = "seg";
	YaapSpillStore              *shared_spill = nullptr;
	YaapSegmentedTdcRotatePolicy rotate_policy = YaapSegmentedTdcRotatePolicy::SINGLE_ON_SOFT_LIMIT;
	bool                         strict_rotate_spill = false;
	YaapShmemPtr                 large_arena_dp = kInvalidShmemPtr;
	YaapShmemPtr                 std_arena_dp = kInvalidShmemPtr;
	uint64_t                     arena_evict_bytes = 1024u * 1024u;
	const char                  *oom_err_msg = "segmented TDC memory budget exhausted";
	std::function<void()>        on_before_new_segment = {};
	std::function<void()>        on_oom_reclaim = {};
};

void YaapSegmentedTdcAppendWithSpillRetry(YaapShmemArea *dsa,
                                          YaapBufferSharedState *buffer_state,
                                          YaapSegmentedTdc *tdc,
                                          uint32_t required_heap_bytes,
                                          const YaapSegmentedTdcSpillRetryOptions &opts,
                                          YaapSegmentedRowHandle *out_handle,
                                          TupleDataCollection **out_store,
                                          uint8_t **out_row);

bool YaapSegmentedTdcAppend(YaapShmemArea *dsa, YaapBufferSharedState *state,
                            YaapSegmentedTdc *tdc, YaapSegmentedRowHandle *handle,
                            TupleDataCollection **row_store, uint8_t **row);

bool YaapSegmentedTdcAppendWithHeap(YaapShmemArea *dsa, YaapBufferSharedState *state,
                                    YaapSegmentedTdc *tdc, uint32_t required_heap_bytes,
                                    YaapSegmentedRowHandle *handle,
                                    TupleDataCollection **row_store, uint8_t **row);

TupleDataCollection *YaapSegmentedTdcResolveStore(YaapShmemArea *dsa,
                                                  const YaapSegmentedRowHandle &handle,
                                                  YaapShmemPtr arena_dp);

const uint8_t *YaapSegmentedTdcResolveRow(YaapShmemArea *dsa,
                                          const YaapSegmentedRowHandle &handle,
                                          YaapShmemPtr arena_dp);

void YaapSegmentedTdcSealPublish(YaapShmemArea *dsa, YaapSegmentedTdc *tdc);

void YaapSegmentedTdcDestroy(YaapShmemArea *dsa, YaapBufferSharedState *state,
                             YaapSegmentedTdc *tdc);

void YaapSegmentedTdcDestroyNoThrow(YaapShmemArea *dsa, YaapBufferSharedState *state,
                                    YaapSegmentedTdc *tdc) noexcept;

YaapShmemPtr YaapSegmentedTdcPublishDesc(YaapShmemArea *dsa,
                                         const YaapSegmentedTdc &tdc);

const YaapSegmentedTdcSharedDesc *YaapSegmentedTdcResolveDesc(
	YaapShmemArea *dsa, YaapShmemPtr desc_dp);

void YaapSegmentedTdcReaderInitShared(YaapSegmentedTdcReader *reader,
                                      YaapShmemArea *dsa,
                                      const YaapSegmentedTdcSharedDesc *desc);

bool YaapSegmentedTdcReaderNext(YaapShmemArea *dsa, YaapSegmentedTdcReader *reader,
                                YaapSegmentedRowHandle *handle,
                                TupleDataCollection **store, const uint8_t **row);

void YaapSegmentedTdcReaderClose(YaapShmemArea *dsa, YaapSegmentedTdcReader *reader);

}  /* namespace buffer */
}  /* namespace pg_yaap */
