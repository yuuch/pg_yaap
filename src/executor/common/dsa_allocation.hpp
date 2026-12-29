#pragma once

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
#include "utils/memutils.h"
}

#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap {

/* PostgreSQL's dsa.c::make_new_segment() odd-sized segment branch allocates
 * pagemap space for `usable_pages` entries instead of `metadata_pages + usable_pages`
 * entries. Whenever `metadata_pages * sizeof(dsa_pointer)` exceeds the 4 KiB
 * page-rounding slack of `metadata_bytes`, the tail of pagemap[] overlaps the
 * first usable data page, corrupting pagemap entries and crashing dsa_free().
 *
 * Rounding unsafe page counts up to a multiple of (FPM_PAGE_SIZE / sizeof(dsa_pointer))
 * (2 MiB on 64-bit) makes `rem = 0`, which guarantees
 * `H + 0 + metadata_pages * sizeof(dsa_pointer) <= FPM_PAGE_SIZE` for all
 * segment header + FreePageManager sizes H <= 1280 bytes up to 700 MiB
 * (350 * 2 MiB -> 351 metadata pages -> 1280 + 351 * 8 = 4088 <= 4096).
 * Above 700 MiB, even 2 MiB alignment overflows pagemap[] in PG's odd-segment
 * allocator, so YaapDsaAllocate rejects such single allocations explicitly. */
inline constexpr size_t kYaapPgFpmPageSize = 4096u;
inline constexpr size_t kYaapPgDsaHeaderReserve = 1280u;
inline constexpr size_t kYaapMaxSafeDsaSingleAllocBytes = 512ull * 1024ull * 1024ull;
inline constexpr size_t kYaapMaxSafeDsaOddSegmentBytes = 700ull * 1024ull * 1024ull;

constexpr size_t YaapDsaSafeAllocBytes(size_t bytes)
{
	if (bytes <= 8192u || bytes > kYaapMaxSafeDsaOddSegmentBytes)
		return bytes;
	const size_t ptr_size = sizeof(dsa_pointer);
	const size_t pages_per_pagemap_page = kYaapPgFpmPageSize / ptr_size;
	size_t npages = (bytes + kYaapPgFpmPageSize - 1u) / kYaapPgFpmPageSize;
	const size_t rem = (npages * ptr_size) % kYaapPgFpmPageSize;
	const size_t max_metadata_pages =
		(kYaapPgDsaHeaderReserve + npages * ptr_size + kYaapPgFpmPageSize - 1u) /
		kYaapPgFpmPageSize;
	if (kYaapPgDsaHeaderReserve + rem + max_metadata_pages * ptr_size <= kYaapPgFpmPageSize)
		return bytes;
	npages = ((npages + pages_per_pagemap_page - 1u) / pages_per_pagemap_page) *
		pages_per_pagemap_page;
	return npages * kYaapPgFpmPageSize;
}

/* PG's ordinary DSA API rejects requests above MaxAllocSize before checking
 * area capacity. Large executor arrays are valid huge allocations; enabling
 * that flag does not bypass the DSA area's total size limit or layout bounds.
 * Wrap in InvokePgKernelCall so any PG ereport(ERROR) (e.g. DSA OOM) converts
 * cleanly into a C++ exception instead of siglongjmp-ing across C++ frames. */
inline dsa_pointer YaapDsaAllocate(dsa_area *area, size_t bytes, int flags = 0)
{
	const size_t alloc_bytes = YaapDsaSafeAllocBytes(bytes);
	if (alloc_bytes > kYaapMaxSafeDsaOddSegmentBytes)
	{
		if ((flags & DSA_ALLOC_NO_OOM) != 0)
			return InvalidDsaPointer;
		YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED,
			"pg_yaap: single DSA allocation (%zu bytes) exceeds safe odd-segment pagemap limit (%zu bytes)",
			alloc_bytes,
			kYaapMaxSafeDsaOddSegmentBytes);
	}
	if (!AllocSizeIsValid(alloc_bytes))
		flags |= DSA_ALLOC_HUGE;
	return yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate_extended(area, alloc_bytes, flags);
	});
}

inline dsa_pointer YaapDsaAllocateZero(dsa_area *area, size_t bytes)
{
	return YaapDsaAllocate(area, bytes, DSA_ALLOC_ZERO);
}

} /* namespace pg_yaap */
