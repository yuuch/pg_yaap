#pragma once

#include <functional>

#include "buffer_manager/yaap_shared_segment_arena.hpp"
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
									 YaapSpillStore *store, MemoryContext context,
									 dsa_pointer layout_dp);

struct YaapSegmentedRowHandle
{
	YaapSegmentHandle segment;
	uint32_t row_index = UINT32_MAX;

	bool IsValid() const { return segment.IsValid() && row_index != UINT32_MAX; }
};

/* Process-local writer state; every referenced payload is in DSA. */
struct YaapSegmentedTdc
{
	dsa_pointer arena_dp = InvalidDsaPointer;
	dsa_pointer layout_dp = InvalidDsaPointer;
	uint32_t owner_worker = UINT32_MAX;
	uint64_t owner_tag = 0;
	uint32_t row_width = 0;
	uint32_t row_capacity = 0;
	uint32_t heap_capacity = 0;
	YaapSegmentHandle first;
	YaapSegmentHandle active;
	uint32_t segment_count = 0;
	uint64_t row_count = 0;
	dsa_pointer spill_cursor_dp = InvalidDsaPointer;
	bool zero_payload = true;
	/* Keep rotated non-tail pages in SEALED_LOCAL when an index (such as
	 * segmented AggregateHashTable) still mutates or rehashes older pages. */
	bool publish_on_rotate = true;
};

struct YaapSegmentedTdcReader
{
	dsa_pointer arena_dp = InvalidDsaPointer;
	dsa_pointer current_desc_dp = InvalidDsaPointer;
	YaapSegmentHandle current_segment;
	uint32_t row_index = 0;
	YaapSharedSegmentReadLease lease;
};

struct YaapSegmentedTdcSharedDesc
{
	dsa_pointer arena_dp;
	dsa_pointer first_desc_dp;
	dsa_pointer layout_dp;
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

void YaapSegmentedTdcInit(YaapSegmentedTdc *tdc, dsa_pointer arena_dp,
							 dsa_pointer layout_dp, uint32_t owner_worker,
								 uint32_t row_width, uint32_t row_capacity,
								 uint32_t heap_capacity, uint64_t owner_tag = 0,
								 const char *purpose = "unspecified",
								 bool zero_payload = true);

/*
 * Reconstructs a YaapSegmentedTdc writer handle attached to an existing
 * segment chain [first_desc_dp .. tail_desc_dp].
 */
void YaapSegmentedTdcReattachChain(dsa_area *dsa,
								   YaapSegmentedTdc *tdc,
								   dsa_pointer arena_dp,
								   dsa_pointer layout_dp,
								   uint32_t owner_worker,
								   dsa_pointer first_desc_dp,
								   dsa_pointer tail_desc_dp,
								   uint32_t fallback_row_width,
								   uint32_t fallback_row_capacity,
								   uint32_t fallback_heap_capacity,
								   uint64_t row_count,
								   uint64_t owner_tag = 0,
								   const char *purpose = "reattached");

dsa_pointer YaapSegmentedTdcFirstDescDp(dsa_area *dsa,
										const YaapSegmentedTdc &tdc) noexcept;

bool YaapSegmentedTdcHasWritableActive(dsa_area *dsa,
									   const YaapSegmentedTdc &tdc) noexcept;

bool YaapSegmentedTdcActiveHasSpace(dsa_area *dsa,
									const YaapSegmentedTdc &tdc,
									uint32_t required_heap_bytes) noexcept;

/*
 * If `tdc` has a WRITABLE_LOCAL active segment, seals and publishes it.
 * When `buffer_state != nullptr` and (`force_spill` || YaapBufferOverSoftLimit(buffer_state)),
 * spills that just-published segment immediately.
 * Returns true if a WRITABLE_LOCAL active segment was sealed.
 */
bool YaapSegmentedTdcSealAndSpillActive(dsa_area *dsa,
										YaapBufferSharedState *buffer_state,
										YaapSegmentedTdc *tdc,
										SharedFileSet *spill_fileset,
										MemoryContext mcxt,
										const char *file_prefix_tag,
										bool force_spill,
										YaapSpillStore *shared_spill = nullptr,
										bool strict_spill_error = false);

/*
 * Optionally seals any WRITABLE_LOCAL active segment (when `seal_active` is true),
 * then spills published segments along `tdc`'s chain starting at `tdc->first`.
 */
uint32_t YaapSegmentedTdcSpillChain(dsa_area *dsa,
									YaapBufferSharedState *buffer_state,
									YaapSegmentedTdc *tdc,
									SharedFileSet *spill_fileset,
									MemoryContext mcxt,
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
	SharedFileSet               *spill_fileset = nullptr;
	MemoryContext                mcxt = nullptr;
	const char                  *file_prefix_tag = "seg";
	YaapSpillStore              *shared_spill = nullptr;
	YaapSegmentedTdcRotatePolicy rotate_policy = YaapSegmentedTdcRotatePolicy::SINGLE_ON_SOFT_LIMIT;
	bool                         strict_rotate_spill = false;
	dsa_pointer                  large_arena_dp = InvalidDsaPointer;
	dsa_pointer                  std_arena_dp = InvalidDsaPointer;
	uint64_t                     arena_evict_bytes = 1024u * 1024u;
	const char                  *oom_err_msg = "segmented TDC memory budget exhausted";
	std::function<void()>        on_before_new_segment = {};
	std::function<void()>        on_oom_reclaim = {};
};

/*
 * Unified writer append state machine:
 *   1. Rotates (seals + optionally spills) a full WRITABLE_LOCAL active segment
 *      according to `opts.rotate_policy`.
 *   2. Invokes `opts.on_before_new_segment` when a fresh segment allocation is
 *      needed.
 *   3. Appends via YaapSegmentedTdcAppendWithHeap, automatically sealing,
 *      force-spilling `tdc`'s published chain, running `opts.on_oom_reclaim`,
 *      and evicting from configured arenas before failing with `opts.oom_err_msg`.
 */
void YaapSegmentedTdcAppendWithSpillRetry(dsa_area *dsa,
										  YaapBufferSharedState *buffer_state,
										  YaapSegmentedTdc *tdc,
										  uint32_t required_heap_bytes,
										  const YaapSegmentedTdcSpillRetryOptions &opts,
										  YaapSegmentedRowHandle *out_handle,
										  TupleDataCollection **out_store,
										  uint8_t **out_row);

bool YaapSegmentedTdcAppend(dsa_area *dsa, YaapBufferSharedState *state,
								 YaapSegmentedTdc *tdc, YaapSegmentedRowHandle *handle,
								 TupleDataCollection **row_store, uint8_t **row);

/* Append with an operator-computed heap requirement.  A sealed successor is
 * allocated when either the row area or the string heap cannot fit the row. */
bool YaapSegmentedTdcAppendWithHeap(dsa_area *dsa, YaapBufferSharedState *state,
									YaapSegmentedTdc *tdc, uint32_t required_heap_bytes,
									YaapSegmentedRowHandle *handle,
									TupleDataCollection **row_store, uint8_t **row);

TupleDataCollection *YaapSegmentedTdcResolveStore(dsa_area *dsa,
											 const YaapSegmentedRowHandle &handle,
											 dsa_pointer arena_dp);

const uint8_t *YaapSegmentedTdcResolveRow(dsa_area *dsa,
										  const YaapSegmentedRowHandle &handle,
										  dsa_pointer arena_dp);

void YaapSegmentedTdcSealPublish(dsa_area *dsa, YaapSegmentedTdc *tdc);

void YaapSegmentedTdcDestroy(dsa_area *dsa, YaapBufferSharedState *state,
							 YaapSegmentedTdc *tdc);

/* No-throw destructor-safe variant: force-retires all segments without
 * sealing or throwing, suitable for C++ destructors during error unwinding. */
void YaapSegmentedTdcDestroyNoThrow(dsa_area *dsa, YaapBufferSharedState *state,
									YaapSegmentedTdc *tdc) noexcept;

dsa_pointer YaapSegmentedTdcPublishDesc(dsa_area *dsa,
									const YaapSegmentedTdc &tdc);

const YaapSegmentedTdcSharedDesc *YaapSegmentedTdcResolveDesc(
	dsa_area *dsa, dsa_pointer desc_dp);

void YaapSegmentedTdcReaderInitShared(YaapSegmentedTdcReader *reader,
									 dsa_area *dsa,
									 const YaapSegmentedTdcSharedDesc *desc);

void YaapSegmentedTdcReaderInit(YaapSegmentedTdcReader *reader,
								dsa_area *dsa, dsa_pointer arena_dp,
								const YaapSegmentedTdc &tdc);

bool YaapSegmentedTdcReaderNext(dsa_area *dsa, YaapSegmentedTdcReader *reader,
								YaapSegmentedRowHandle *handle,
								TupleDataCollection **store, const uint8_t **row);

void YaapSegmentedTdcReaderClose(dsa_area *dsa, YaapSegmentedTdcReader *reader);

}  /* namespace buffer */
}  /* namespace pg_yaap */
