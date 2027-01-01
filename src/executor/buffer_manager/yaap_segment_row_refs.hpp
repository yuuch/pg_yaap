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
	YaapAtomicU32 count;
	YaapShmemPtr refs_dp; /* YaapShmemPtr page directory */
	uint32_t page_count;
	uint32_t _pad;
	YaapShmemPtr budget_dp; /* optional YaapBufferSharedState for exact page accounting */
};

struct YaapSegmentRowRefCache
{
	YaapShmemPtr cached_dir_dp = kInvalidShmemPtr;
	YaapShmemPtr *cached_dir = nullptr;
	uint32_t cached_append_page = UINT32_MAX;
	YaapSegmentRowRef *cached_append_ptr = nullptr;
	uint32_t cached_read_page = UINT32_MAX;
	const YaapSegmentRowRef *cached_read_ptr = nullptr;
};

YaapShmemPtr YaapSegmentRowRefTableCreate(YaapShmemArea *dsa,
                                          uint32_t capacity,
                                          YaapShmemPtr budget_dp = kInvalidShmemPtr);
void YaapSegmentRowRefTableDestroy(YaapShmemArea *dsa, YaapShmemPtr table_dp);

YaapSegmentRowRefId YaapSegmentRowRefAppend(YaapShmemArea *dsa,
                                            YaapSegmentRowRefTable *table,
                                            const YaapSegmentRowRef &ref);

YaapSegmentRowRefId YaapSegmentRowRefAppendCached(YaapShmemArea *dsa,
                                                  YaapSegmentRowRefTable *table,
                                                  const YaapSegmentRowRef &ref,
                                                  YaapSegmentRowRefCache &cache);

const YaapSegmentRowRef *YaapSegmentRowRefGet(YaapShmemArea *dsa,
                                              const YaapSegmentRowRefTable *table,
                                              YaapSegmentRowRefId ref_id);

const YaapSegmentRowRef *YaapSegmentRowRefGetCached(YaapShmemArea *dsa,
                                                    const YaapSegmentRowRefTable *table,
                                                    YaapSegmentRowRefId ref_id,
                                                    YaapSegmentRowRefCache &cache);

}  /* namespace buffer */
}  /* namespace pg_yaap */
