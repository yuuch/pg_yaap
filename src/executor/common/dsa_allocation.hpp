#pragma once

#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"

namespace pg_yaap {

/* Shared-memory segment page and header/pagemap reserve geometry used so
 * budgeted operator reservations match page-aligned host segment allocations
 * and avoid page-map tail overlap on odd-sized multi-megabyte segments
 * (up to 700 MiB per single contiguous allocation on 64-bit). */
inline constexpr size_t kYaapShmemPageBytes = 4096u;
inline constexpr size_t kYaapShmemSegmentHeaderReserveBytes = 1280u;
inline constexpr size_t kYaapMaxSafeDsaSingleAllocBytes = 512ull * 1024ull * 1024ull;
inline constexpr size_t kYaapMaxSafeDsaOddSegmentBytes = 700ull * 1024ull * 1024ull;

constexpr size_t YaapDsaSafeAllocBytes(size_t bytes) noexcept
{
	if (bytes <= 8192u || bytes > kYaapMaxSafeDsaOddSegmentBytes)
		return bytes;
	const size_t ptr_size = sizeof(YaapShmemPtr);
	const size_t pages_per_pagemap_page = kYaapShmemPageBytes / ptr_size;
	size_t npages = (bytes + kYaapShmemPageBytes - 1u) / kYaapShmemPageBytes;
	const size_t rem = (npages * ptr_size) % kYaapShmemPageBytes;
	const size_t max_metadata_pages =
		(kYaapShmemSegmentHeaderReserveBytes + npages * ptr_size + kYaapShmemPageBytes - 1u) /
		kYaapShmemPageBytes;
	if (kYaapShmemSegmentHeaderReserveBytes + rem + max_metadata_pages * ptr_size <=
		kYaapShmemPageBytes)
		return bytes;
	npages = ((npages + pages_per_pagemap_page - 1u) / pages_per_pagemap_page) *
		pages_per_pagemap_page;
	return npages * kYaapShmemPageBytes;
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
			"pg_yaap: single shared-memory allocation (%zu bytes) exceeds segment limit (%zu bytes)",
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
