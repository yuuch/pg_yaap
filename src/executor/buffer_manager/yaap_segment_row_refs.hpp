#pragma once

#include "buffer_manager/yaap_shared_segment_arena.hpp"

namespace pg_yaap {
namespace buffer {

using YaapSegmentRowRefId = uint32_t;
static constexpr YaapSegmentRowRefId YAAP_INVALID_SEGMENT_ROW_REF = UINT32_MAX;

struct YaapSegmentRowRef
{
	YaapSegmentHandle segment;
	uint32_t row_index = UINT32_MAX;
};

struct YaapSegmentRowRefTable
{
	uint32_t capacity;
	pg_atomic_uint32 count;
	dsa_pointer refs_dp; /* dsa_pointer page directory */
	uint32_t page_count;
	uint32_t _pad;
	dsa_pointer budget_dp; /* optional YaapBufferSharedState for exact page accounting */
};

struct YaapSegmentRowRefCache
{
	dsa_pointer cached_dir_dp = InvalidDsaPointer;
	dsa_pointer *cached_dir = nullptr;
	uint32_t cached_append_page = UINT32_MAX;
	YaapSegmentRowRef *cached_append_ptr = nullptr;
	uint32_t cached_read_page = UINT32_MAX;
	const YaapSegmentRowRef *cached_read_ptr = nullptr;
};

dsa_pointer YaapSegmentRowRefTableCreate(dsa_area *dsa,
										 uint32_t capacity,
										 dsa_pointer budget_dp = InvalidDsaPointer);
void YaapSegmentRowRefTableDestroy(dsa_area *dsa, dsa_pointer table_dp);

YaapSegmentRowRefId YaapSegmentRowRefAppend(dsa_area *dsa,
										YaapSegmentRowRefTable *table,
										const YaapSegmentRowRef &ref);

YaapSegmentRowRefId YaapSegmentRowRefAppendCached(dsa_area *dsa,
											  YaapSegmentRowRefTable *table,
											  const YaapSegmentRowRef &ref,
											  YaapSegmentRowRefCache &cache);

const YaapSegmentRowRef *YaapSegmentRowRefGet(dsa_area *dsa,
										  const YaapSegmentRowRefTable *table,
										  YaapSegmentRowRefId ref_id);

const YaapSegmentRowRef *YaapSegmentRowRefGetCached(dsa_area *dsa,
												const YaapSegmentRowRefTable *table,
												YaapSegmentRowRefId ref_id,
												YaapSegmentRowRefCache &cache);

}  /* namespace buffer */
}  /* namespace pg_yaap */
