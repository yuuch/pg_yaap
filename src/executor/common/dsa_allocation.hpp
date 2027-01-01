#pragma once

#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"

namespace pg_yaap {

/* PostgreSQL's dsa.c::make_new_segment() odd-sized segment branch allocates
 * pagemap space for `usable_pages` entries instead of `metadata_pages + usable_pages`
 * entries. Whenever `metadata_pages * sizeof(YaapShmemPtr)` exceeds the 4 KiB
 * page-rounding slack of `metadata_bytes`, the tail of pagemap[] overlaps the
 * first usable data page, corrupting pagemap entries and crashing dsa_free().
 *
 * Rounding unsafe page counts up to a multiple of (FPM_PAGE_SIZE / sizeof(YaapShmemPtr))
 * (2 MiB on 64-bit) makes `rem = 0`, which guarantees
 * `H + 0 + metadata_pages * sizeof(YaapShmemPtr) <= FPM_PAGE_SIZE` for all
 * segment header + FreePageManager sizes H <= 1280 bytes up to 700 MiB
 * (350 * 2 MiB -> 351 metadata pages -> 1280 + 351 * 8 = 4088 <= 4096).
 * Above 700 MiB, even 2 MiB alignment overflows pagemap[] in PG's odd-segment
 * allocator, so YaapDsaAllocate rejects such single allocations explicitly. */
inline constexpr size_t kYaapPgFpmPageSize = 4096u;
inline constexpr size_t kYaapPgDsaHeaderReserve = 1280u;
inline constexpr size_t kYaapMaxSafeDsaSingleAllocBytes = 512ull * 1024ull * 1024ull;
inline constexpr size_t kYaapMaxSafeDsaOddSegmentBytes = 700ull * 1024ull * 1024ull;

constexpr size_t YaapDsaSafeAllocBytes(size_t bytes) noexcept
{
	if (bytes <= 8192u || bytes > kYaapMaxSafeDsaOddSegmentBytes)
		return bytes;
	const size_t ptr_size = sizeof(YaapShmemPtr);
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

/* Large executor arrays are valid huge allocations; enabling kShmemAllocHuge
 * does not bypass the shared-memory area's total size limit or layout bounds. */
inline YaapShmemPtr YaapDsaAllocate(YaapShmemArea *area, size_t bytes, uint32_t flags = 0)
{
	const size_t alloc_bytes = YaapDsaSafeAllocBytes(bytes);
	if (alloc_bytes > kYaapMaxSafeDsaOddSegmentBytes)
	{
		if ((flags & kShmemAllocNoOom) != 0)
			return kInvalidShmemPtr;
		YaapThrowError(
			YaapSqlState::kProgramLimitExceeded,
			"pg_yaap: single DSA allocation (%zu bytes) exceeds safe odd-segment pagemap limit (%zu bytes)",
			alloc_bytes,
			kYaapMaxSafeDsaOddSegmentBytes);
	}
	if (alloc_bytes > kYaapMaxStandardAllocBytes)
		flags |= kShmemAllocHuge;
	return GetExecHostRuntimeOps().shmem_alloc(area, alloc_bytes, flags);
}

inline YaapShmemPtr YaapDsaAllocateZero(YaapShmemArea *area, size_t bytes)
{
	return YaapDsaAllocate(area, bytes, kShmemAllocZero);
}

} /* namespace pg_yaap */
