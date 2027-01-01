#pragma once

/*
 * executor/common/yaap_atomics.hpp
 *
 * Host-independent C++20 lock-free atomic integers, memory barriers, and TTAS
 * spinlock for shared-memory and multi-process executor data structures.
 *
 * Both `std::atomic<uint32_t>` and `std::atomic<uint64_t>` are statically
 * verified `is_always_lock_free`, making them address-free and safe inside
 * cross-process shared memory segments (DSM / DSA / mmap).
 */

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#ifndef YAAP_LIKELY
#define YAAP_LIKELY(x)   __builtin_expect(!!(x), 1)
#endif
#ifndef YAAP_UNLIKELY
#define YAAP_UNLIKELY(x) __builtin_expect(!!(x), 0)
#endif
#define YAAP_ASSERT(cond) assert(cond)

namespace pg_yaap {

inline constexpr size_t kYaapCacheLineSize = 128u;
inline constexpr size_t kYaapMaxAlign = 8u;
inline constexpr size_t kYaapMaxStandardAllocBytes = 0x3fffffffu;

struct YaapAtomicU32 {
	std::atomic<uint32_t> value;
};

struct alignas(8) YaapAtomicU64 {
	std::atomic<uint64_t> value;
};

static_assert(sizeof(YaapAtomicU32) == sizeof(uint32_t),
              "YaapAtomicU32 must remain 32-bit");
static_assert(std::atomic<uint32_t>::is_always_lock_free,
              "std::atomic<uint32_t> must be lock-free for cross-process shared memory");
static_assert(sizeof(YaapAtomicU64) == sizeof(uint64_t),
              "YaapAtomicU64 must remain 64-bit");
static_assert(std::atomic<uint64_t>::is_always_lock_free,
              "std::atomic<uint64_t> must be lock-free for cross-process shared memory");

inline void
YaapCpuRelax() noexcept
{
#if defined(__x86_64__) || defined(__i386__)
	_mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
	__asm__ __volatile__("yield" ::: "memory");
#else
	std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline void
YaapReadBarrier() noexcept
{
	std::atomic_thread_fence(std::memory_order_acquire);
}

inline void
YaapWriteBarrier() noexcept
{
	std::atomic_thread_fence(std::memory_order_release);
}

inline void
YaapMemoryBarrier() noexcept
{
	std::atomic_thread_fence(std::memory_order_seq_cst);
}

/* --- 32-bit atomic operations --- */

inline void
YaapAtomicInit(YaapAtomicU32 *a, uint32_t v) noexcept
{
	a->value.store(v, std::memory_order_relaxed);
}

inline uint32_t
YaapAtomicRead(const YaapAtomicU32 *a) noexcept
{
	return a->value.load(std::memory_order_relaxed);
}

inline uint32_t
YaapAtomicReadMembarrier(const YaapAtomicU32 *a) noexcept
{
	YaapMemoryBarrier();
	const uint32_t v = a->value.load(std::memory_order_seq_cst);
	YaapMemoryBarrier();
	return v;
}

inline void
YaapAtomicWrite(YaapAtomicU32 *a, uint32_t v) noexcept
{
	a->value.store(v, std::memory_order_relaxed);
}

inline void
YaapAtomicWriteMembarrier(YaapAtomicU32 *a, uint32_t v) noexcept
{
	YaapMemoryBarrier();
	a->value.store(v, std::memory_order_seq_cst);
	YaapMemoryBarrier();
}

inline bool
YaapAtomicCompareExchange(YaapAtomicU32 *a, uint32_t *expected, uint32_t desired) noexcept
{
	return a->value.compare_exchange_strong(
		*expected, desired, std::memory_order_seq_cst, std::memory_order_seq_cst);
}

inline uint32_t
YaapAtomicFetchAdd(YaapAtomicU32 *a, uint32_t addend) noexcept
{
	return a->value.fetch_add(addend, std::memory_order_seq_cst);
}

inline uint32_t
YaapAtomicAddFetch(YaapAtomicU32 *a, uint32_t addend) noexcept
{
	return a->value.fetch_add(addend, std::memory_order_seq_cst) + addend;
}

inline uint32_t
YaapAtomicFetchSub(YaapAtomicU32 *a, uint32_t subtrahend) noexcept
{
	return a->value.fetch_sub(subtrahend, std::memory_order_seq_cst);
}

inline uint32_t
YaapAtomicSubFetch(YaapAtomicU32 *a, uint32_t subtrahend) noexcept
{
	return a->value.fetch_sub(subtrahend, std::memory_order_seq_cst) - subtrahend;
}

inline uint32_t
YaapAtomicFetchOr(YaapAtomicU32 *a, uint32_t mask) noexcept
{
	return a->value.fetch_or(mask, std::memory_order_seq_cst);
}

inline uint32_t
YaapAtomicExchange(YaapAtomicU32 *a, uint32_t desired) noexcept
{
	return a->value.exchange(desired, std::memory_order_seq_cst);
}

/* --- 64-bit atomic operations --- */

inline void
YaapAtomicInit(YaapAtomicU64 *a, uint64_t v) noexcept
{
	a->value.store(v, std::memory_order_relaxed);
}

inline uint64_t
YaapAtomicRead(const YaapAtomicU64 *a) noexcept
{
	return a->value.load(std::memory_order_relaxed);
}

inline uint64_t
YaapAtomicReadMembarrier(const YaapAtomicU64 *a) noexcept
{
	YaapMemoryBarrier();
	const uint64_t v = a->value.load(std::memory_order_seq_cst);
	YaapMemoryBarrier();
	return v;
}

inline void
YaapAtomicWrite(YaapAtomicU64 *a, uint64_t v) noexcept
{
	a->value.store(v, std::memory_order_relaxed);
}

inline void
YaapAtomicWriteMembarrier(YaapAtomicU64 *a, uint64_t v) noexcept
{
	YaapMemoryBarrier();
	a->value.store(v, std::memory_order_seq_cst);
	YaapMemoryBarrier();
}

inline bool
YaapAtomicCompareExchange(YaapAtomicU64 *a, uint64_t *expected, uint64_t desired) noexcept
{
	return a->value.compare_exchange_strong(
		*expected, desired, std::memory_order_seq_cst, std::memory_order_seq_cst);
}

inline uint64_t
YaapAtomicFetchAdd(YaapAtomicU64 *a, uint64_t addend) noexcept
{
	return a->value.fetch_add(addend, std::memory_order_seq_cst);
}

inline uint64_t
YaapAtomicAddFetch(YaapAtomicU64 *a, uint64_t addend) noexcept
{
	return a->value.fetch_add(addend, std::memory_order_seq_cst) + addend;
}

inline uint64_t
YaapAtomicFetchSub(YaapAtomicU64 *a, uint64_t subtrahend) noexcept
{
	return a->value.fetch_sub(subtrahend, std::memory_order_seq_cst);
}

inline uint64_t
YaapAtomicSubFetch(YaapAtomicU64 *a, uint64_t subtrahend) noexcept
{
	return a->value.fetch_sub(subtrahend, std::memory_order_seq_cst) - subtrahend;
}

inline uint64_t
YaapAtomicFetchOr(YaapAtomicU64 *a, uint64_t mask) noexcept
{
	return a->value.fetch_or(mask, std::memory_order_seq_cst);
}

inline uint64_t
YaapAtomicExchange(YaapAtomicU64 *a, uint64_t desired) noexcept
{
	return a->value.exchange(desired, std::memory_order_seq_cst);
}

/* --- Cross-process TTAS SpinLock --- */

struct YaapSpinLock {
	std::atomic<uint8_t> locked;
};
static_assert(std::atomic<uint8_t>::is_always_lock_free,
              "std::atomic<uint8_t> must be lock-free for shared-memory spinlocks");

inline constexpr uint64_t kYaapDefaultSpinLockTimeoutUs = 60ull * 1000ull * 1000ull;
inline constexpr uint64_t kYaapCleanupSpinLockTimeoutUs = 1000ull * 1000ull;

void YaapSpinLockAcquireSlow(YaapSpinLock *lock);
void YaapSpinLockAcquireWithTimeout(YaapSpinLock *lock, uint64_t timeout_us);
bool YaapSpinLockTryAcquireBounded(YaapSpinLock *lock, uint64_t timeout_us) noexcept;

inline void
YaapSpinLockInit(YaapSpinLock *lock) noexcept
{
	lock->locked.store(0u, std::memory_order_relaxed);
}

inline void
YaapSpinLockAcquire(YaapSpinLock *lock)
{
	YAAP_ASSERT(lock != nullptr);
	if (YAAP_LIKELY(lock->locked.exchange(1u, std::memory_order_acquire) == 0u))
		return;
	YaapSpinLockAcquireSlow(lock);
}

inline void
YaapSpinLockRelease(YaapSpinLock *lock) noexcept
{
	lock->locked.store(0u, std::memory_order_release);
}

}  // namespace pg_yaap
