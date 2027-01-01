#include "buffer_manager/yaap_segment_row_refs.hpp"

#include "common/exec_error.hpp"

#include <algorithm>
#include <cstring>

namespace pg_yaap {
namespace buffer {

namespace {

/* 2048 rows/page (32 KiB) keeps per-(worker x partition) overhead small under
 * tight memory_limit while matching DataChunk<2048> batch granularity. */
static constexpr uint32_t kRowsPerPageShift = 11;
static constexpr uint32_t kRowsPerPage = 1u << kRowsPerPageShift;
static constexpr uint32_t kRowsPerPageMask = kRowsPerPage - 1u;
static constexpr uint64_t kRowRefPageBytes =
	static_cast<uint64_t>(kRowsPerPage) * sizeof(YaapSegmentRowRef);

static inline YaapBufferSharedState *
ResolveRowRefBudget(YaapShmemArea *dsa, YaapShmemPtr budget_dp)
{
	if (dsa == nullptr || !ShmemPtrIsValid(budget_dp))
		return nullptr;
	return static_cast<YaapBufferSharedState *>(YaapShmemGetAddress(dsa, budget_dp));
}

static void
EvictForRowRefPage(YaapShmemArea *dsa, YaapBufferSharedState *budget, uint64_t bytes)
{
	if (budget == nullptr)
		return;
	YaapSpillFileSet *spill_fileset = YaapBufferLookupLocalSpillFileSet(budget);
	YaapMemoryContext spill_mcxt = spill_fileset != nullptr ? YaapCurrentMemoryContext() : nullptr;
	uint64_t freed = 0;
	const YaapShmemPtr arenas[2] = {budget->large_arena_dp, budget->small_arena_dp};
	for (YaapShmemPtr arena_dp : arenas)
	{
		if (freed >= bytes)
			break;
		if (!ShmemPtrIsValid(arena_dp))
			continue;
		freed += YaapSharedSegmentArenaEvictPublished(
			dsa, budget, arena_dp, spill_fileset, spill_mcxt, bytes - freed);
	}
}

static YaapSegmentRowRef *
ResolvePage(YaapShmemArea *dsa, const YaapSegmentRowRefTable *table, uint32_t page)
{
	if (page >= table->page_count || !ShmemPtrIsValid(table->refs_dp))
		return nullptr;
	auto *directory = static_cast<const YaapShmemPtr *>(YaapShmemGetAddress(dsa, table->refs_dp));
	if (directory == nullptr || !ShmemPtrIsValid(directory[page]))
		return nullptr;
	return static_cast<YaapSegmentRowRef *>(YaapShmemGetAddress(dsa, directory[page]));
}

}  /* namespace */

YaapShmemPtr
YaapSegmentRowRefTableCreate(YaapShmemArea *dsa, uint32_t capacity, YaapShmemPtr budget_dp)
{
	if (dsa == nullptr || capacity == 0)
		YaapThrowInternalError("pg_yaap: invalid segment row reference capacity");
	(void) capacity;
	YaapShmemPtr table_dp = kInvalidShmemPtr;
	YaapShmemPtr refs_dp = kInvalidShmemPtr;
	try
	{
		table_dp = YaapShmemAllocZero(dsa, sizeof(YaapSegmentRowRefTable));
		refs_dp = YaapShmemAllocZero(dsa, sizeof(YaapShmemPtr));
		auto *table = static_cast<YaapSegmentRowRefTable *>(YaapShmemGetAddress(dsa, table_dp));
		table->capacity = kRowsPerPage;
		YaapAtomicInit(&table->count, 0);
		table->refs_dp = refs_dp;
		table->page_count = 1;
		table->_pad = 0;
		table->budget_dp = budget_dp;
	}
	catch (...)
	{
		if (ShmemPtrIsValid(refs_dp))
			YaapShmemFree(dsa, refs_dp);
		if (ShmemPtrIsValid(table_dp))
			YaapShmemFree(dsa, table_dp);
		throw;
	}
	return table_dp;
}

void
YaapSegmentRowRefTableDestroy(YaapShmemArea *dsa, YaapShmemPtr table_dp)
{
	if (dsa == nullptr || !ShmemPtrIsValid(table_dp))
		return;
	auto *table = static_cast<YaapSegmentRowRefTable *>(YaapShmemGetAddress(dsa, table_dp));
	if (table == nullptr)
		return;
	YaapBufferSharedState *budget = ResolveRowRefBudget(dsa, table->budget_dp);
	uint64_t released_bytes = 0;
	if (ShmemPtrIsValid(table->refs_dp))
	{
		const YaapShmemPtr refs_dp = table->refs_dp;
		auto *directory = static_cast<YaapShmemPtr *>(YaapShmemGetAddress(dsa, refs_dp));
		for (uint32_t i = 0; i < table->page_count; ++i)
			if (ShmemPtrIsValid(directory[i]))
			{
				const YaapShmemPtr page_dp = directory[i];
				directory[i] = kInvalidShmemPtr;
				YaapShmemFree(dsa, page_dp);
				released_bytes += kRowRefPageBytes;
			}
		table->refs_dp = kInvalidShmemPtr;
		YaapShmemFree(dsa, refs_dp);
	}
	YaapShmemFree(dsa, table_dp);
	if (budget != nullptr && released_bytes > 0)
		YaapBufferReleaseExternalBytes(budget, released_bytes);
}

YaapSegmentRowRefId
YaapSegmentRowRefAppend(YaapShmemArea *dsa, YaapSegmentRowRefTable *table,
                        const YaapSegmentRowRef &ref)
{
	if (dsa == nullptr || table == nullptr || !ref.segment.IsValid() ||
	    ref.row_index == UINT32_MAX)
		return YAAP_INVALID_SEGMENT_ROW_REF;
	const uint32_t id = YaapAtomicRead(&table->count);
	if (id >= table->capacity)
	{
		if (id == UINT32_MAX)
			return YAAP_INVALID_SEGMENT_ROW_REF;
		const uint32_t needed_pages = id / kRowsPerPage + 1;
		if (needed_pages > table->page_count)
		{
			uint32_t new_page_count = std::max(
				needed_pages,
				table->page_count > UINT32_MAX / 2 ? UINT32_MAX : table->page_count * 2);
			YaapShmemPtr new_directory_dp = YaapShmemAllocZero(
				dsa, static_cast<size_t>(new_page_count) * sizeof(YaapShmemPtr));
			auto *new_directory = static_cast<YaapShmemPtr *>(
				YaapShmemGetAddress(dsa, new_directory_dp));
			auto *old_directory = static_cast<const YaapShmemPtr *>(
				YaapShmemGetAddress(dsa, table->refs_dp));
			if (new_directory == nullptr || old_directory == nullptr)
				YaapThrowInternalError("pg_yaap: segment row reference directory growth failed");
			std::memcpy(new_directory, old_directory,
			            static_cast<size_t>(table->page_count) * sizeof(YaapShmemPtr));
			const YaapShmemPtr old_dir_dp = table->refs_dp;
			table->refs_dp = new_directory_dp;
			table->page_count = new_page_count;
			table->capacity = new_page_count > UINT32_MAX / kRowsPerPage
				? UINT32_MAX : new_page_count * kRowsPerPage;
			YaapShmemFree(dsa, old_dir_dp);
		}
	}
	auto *directory = static_cast<YaapShmemPtr *>(YaapShmemGetAddress(dsa, table->refs_dp));
	const uint32_t page = id >> kRowsPerPageShift;
	if (page >= table->page_count)
		YaapThrowInternalError("pg_yaap: segment row reference page index overflow");
	if (!ShmemPtrIsValid(directory[page]))
	{
		YaapBufferSharedState *budget = ResolveRowRefBudget(dsa, table->budget_dp);
		bool charged = false;
		if (budget != nullptr)
		{
			if (!YaapBufferTryChargeExternalBytes(budget, kRowRefPageBytes))
			{
				EvictForRowRefPage(dsa, budget,
				                   std::max<uint64_t>(kRowRefPageBytes, 4u * 1024u * 1024u));
				YaapBufferChargeExternalBytes(budget, kRowRefPageBytes, "segment row-ref page");
			}
			charged = true;
		}
		try
		{
			directory[page] = YaapShmemAlloc(
				dsa, static_cast<size_t>(kRowRefPageBytes), kShmemAllocNoOom);
			if (!ShmemPtrIsValid(directory[page]))
			{
				if (budget != nullptr)
					EvictForRowRefPage(dsa, budget, 8u * 1024u * 1024u);
				directory[page] = YaapShmemAlloc(dsa, static_cast<size_t>(kRowRefPageBytes));
			}
		}
		catch (...)
		{
			if (charged && budget != nullptr)
				YaapBufferReleaseExternalBytes(budget, kRowRefPageBytes);
			throw;
		}
	}
	auto *refs = static_cast<YaapSegmentRowRef *>(YaapShmemGetAddress(dsa, directory[page]));
	if (refs == nullptr)
		YaapThrowInternalError("pg_yaap: segment row reference page is missing");
	refs[id & kRowsPerPageMask] = ref;
	YaapAtomicWriteMembarrier(&table->count, id + 1);
	return id;
}

YaapSegmentRowRefId
YaapSegmentRowRefAppendCached(YaapShmemArea *dsa,
                              YaapSegmentRowRefTable *table,
                              const YaapSegmentRowRef &ref,
                              YaapSegmentRowRefCache &cache)
{
	if (YAAP_UNLIKELY(dsa == nullptr || table == nullptr || !ref.segment.IsValid() ||
	                  ref.row_index == UINT32_MAX))
		return YAAP_INVALID_SEGMENT_ROW_REF;
	const uint32_t id = YaapAtomicRead(&table->count);
	const uint32_t page = id >> kRowsPerPageShift;
	if (YAAP_LIKELY(id < table->capacity &&
	                table->refs_dp == cache.cached_dir_dp &&
	                page == cache.cached_append_page &&
	                cache.cached_append_ptr != nullptr))
	{
		cache.cached_append_ptr[id & kRowsPerPageMask] = ref;
		YaapAtomicWriteMembarrier(&table->count, id + 1u);
		return id;
	}
	const YaapSegmentRowRefId out_id = YaapSegmentRowRefAppend(dsa, table, ref);
	if (out_id != YAAP_INVALID_SEGMENT_ROW_REF)
	{
		const uint32_t out_page = out_id >> kRowsPerPageShift;
		if (cache.cached_dir_dp != table->refs_dp)
		{
			cache.cached_dir_dp = table->refs_dp;
			cache.cached_dir = ShmemPtrIsValid(table->refs_dp)
				? static_cast<YaapShmemPtr *>(YaapShmemGetAddress(dsa, table->refs_dp))
				: nullptr;
			cache.cached_read_page = UINT32_MAX;
			cache.cached_read_ptr = nullptr;
		}
		if (cache.cached_dir != nullptr && out_page < table->page_count &&
		    ShmemPtrIsValid(cache.cached_dir[out_page]))
		{
			cache.cached_append_page = out_page;
			cache.cached_append_ptr = static_cast<YaapSegmentRowRef *>(
				YaapShmemGetAddress(dsa, cache.cached_dir[out_page]));
		}
		else
		{
			cache.cached_append_page = UINT32_MAX;
			cache.cached_append_ptr = nullptr;
		}
	}
	return out_id;
}

const YaapSegmentRowRef *
YaapSegmentRowRefGet(YaapShmemArea *dsa, const YaapSegmentRowRefTable *table,
                     YaapSegmentRowRefId ref_id)
{
	if (dsa == nullptr || table == nullptr || ref_id == YAAP_INVALID_SEGMENT_ROW_REF ||
	    ref_id >= YaapAtomicReadMembarrier(&table->count) ||
	    ref_id >= table->capacity)
		return nullptr;
	const auto *page = ResolvePage(dsa, table, ref_id >> kRowsPerPageShift);
	return page != nullptr ? &page[ref_id & kRowsPerPageMask] : nullptr;
}

const YaapSegmentRowRef *
YaapSegmentRowRefGetCached(YaapShmemArea *dsa,
                           const YaapSegmentRowRefTable *table,
                           YaapSegmentRowRefId ref_id,
                           YaapSegmentRowRefCache &cache)
{
	if (YAAP_UNLIKELY(dsa == nullptr || table == nullptr || ref_id == YAAP_INVALID_SEGMENT_ROW_REF ||
	                  ref_id >= YaapAtomicReadMembarrier(&table->count) ||
	                  ref_id >= table->capacity))
		return nullptr;
	const uint32_t page = ref_id >> kRowsPerPageShift;
	if (YAAP_LIKELY(table->refs_dp == cache.cached_dir_dp &&
	                page == cache.cached_read_page &&
	                cache.cached_read_ptr != nullptr))
		return &cache.cached_read_ptr[ref_id & kRowsPerPageMask];

	if (cache.cached_dir_dp != table->refs_dp || cache.cached_dir == nullptr)
	{
		if (!ShmemPtrIsValid(table->refs_dp))
			return nullptr;
		cache.cached_dir_dp = table->refs_dp;
		cache.cached_dir = static_cast<YaapShmemPtr *>(YaapShmemGetAddress(dsa, table->refs_dp));
		cache.cached_append_page = UINT32_MAX;
		cache.cached_append_ptr = nullptr;
	}
	if (cache.cached_dir == nullptr || page >= table->page_count ||
	    !ShmemPtrIsValid(cache.cached_dir[page]))
		return nullptr;
	const auto *page_ptr = (page == cache.cached_append_page && cache.cached_append_ptr != nullptr)
		? cache.cached_append_ptr
		: static_cast<const YaapSegmentRowRef *>(YaapShmemGetAddress(dsa, cache.cached_dir[page]));
	cache.cached_read_page = page;
	cache.cached_read_ptr = page_ptr;
	return &page_ptr[ref_id & kRowsPerPageMask];
}

}  /* namespace buffer */
}  /* namespace pg_yaap */
