#pragma once

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
#include "utils/memutils.h"
#include "utils/palloc.h"
}

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pg_yaap
{

class PgMemoryContextObject
{
public:
	static constexpr std::size_t kDefaultNewAlign =
#ifdef __STDCPP_DEFAULT_NEW_ALIGNMENT__
		(__STDCPP_DEFAULT_NEW_ALIGNMENT__ > alignof(std::max_align_t))
			? __STDCPP_DEFAULT_NEW_ALIGNMENT__
			: alignof(std::max_align_t);
#else
		alignof(std::max_align_t);
#endif

	static void *operator new(std::size_t size)
	{
		const int flags = (size > MaxAllocSize) ? MCXT_ALLOC_HUGE : 0;
		if constexpr (kDefaultNewAlign > MAXIMUM_ALIGNOF)
			return MemoryContextAllocAligned(CurrentMemoryContext, size, kDefaultNewAlign, flags);
		if (size <= MaxAllocSize)
			return MemoryContextAlloc(CurrentMemoryContext, size);
		return MemoryContextAllocExtended(CurrentMemoryContext, size, flags);
	}

	static void *operator new(std::size_t size, std::align_val_t al)
	{
		const std::size_t align = std::max<std::size_t>(static_cast<std::size_t>(al), kDefaultNewAlign);
		const int flags = (size > MaxAllocSize) ? MCXT_ALLOC_HUGE : 0;
		return MemoryContextAllocAligned(CurrentMemoryContext, size, align, flags);
	}

	static void operator delete(void *ptr) noexcept
	{
		if (ptr != nullptr)
			pfree(ptr);
	}

	static void operator delete(void *ptr, std::size_t) noexcept
	{
		if (ptr != nullptr)
			pfree(ptr);
	}

	static void operator delete(void *ptr, std::align_val_t) noexcept
	{
		if (ptr != nullptr)
			pfree(ptr);
	}

	static void operator delete(void *ptr, std::size_t, std::align_val_t) noexcept
	{
		if (ptr != nullptr)
			pfree(ptr);
	}
};

template <typename T>
class PgMemoryContextAllocator
{
public:
	using value_type = T;
	using propagate_on_container_move_assignment = std::true_type;

	PgMemoryContextAllocator() noexcept : context_(CurrentMemoryContext) {}
	explicit PgMemoryContextAllocator(MemoryContext context) noexcept
		: context_(context != nullptr ? context : CurrentMemoryContext) {}

	template <typename U>
	PgMemoryContextAllocator(const PgMemoryContextAllocator<U> &other) noexcept
		: context_(other.context()) {}

	PgMemoryContextAllocator select_on_container_copy_construction() const noexcept
	{
		return PgMemoryContextAllocator();
	}

	T *allocate(std::size_t n)
	{
		if (n > (std::numeric_limits<std::size_t>::max() / sizeof(T)))
			elog(ERROR, "pg_yaap allocator size overflow");
		const std::size_t bytes = n * sizeof(T);
		MemoryContext mcxt = (context_ != nullptr) ? context_ : CurrentMemoryContext;
		const int flags = (bytes > MaxAllocSize) ? MCXT_ALLOC_HUGE : 0;
		if constexpr (alignof(T) > MAXIMUM_ALIGNOF)
		{
			return static_cast<T *>(
				MemoryContextAllocAligned(mcxt, bytes, alignof(T), flags));
		}
		if (bytes <= MaxAllocSize)
			return static_cast<T *>(MemoryContextAlloc(mcxt, bytes));
		return static_cast<T *>(MemoryContextAllocExtended(mcxt, bytes, flags));
	}

	void deallocate(T *ptr, std::size_t) noexcept
	{
		if (ptr != nullptr)
			pfree(ptr);
	}

	MemoryContext context() const noexcept { return context_; }

	template <typename U>
	bool operator==(const PgMemoryContextAllocator<U> &other) const noexcept
	{
		return context_ == other.context();
	}

	template <typename U>
	bool operator!=(const PgMemoryContextAllocator<U> &other) const noexcept
	{
		return !(*this == other);
	}

private:
	template <typename>
	friend class PgMemoryContextAllocator;

	MemoryContext context_;
};

/*
 * MemoryContext-aware STL aliases.
 *
 * Use these in place of bare std::vector / std::unordered_map / std::make_shared
 * anywhere the container's lifetime is bounded by a per-query MemoryContext.
 */
template <typename T>
using PgVector = std::vector<T, PgMemoryContextAllocator<T>>;

template <typename Key,
          typename Value,
          typename Hash = std::hash<Key>,
          typename Eq   = std::equal_to<Key>>
using PgUnorderedMap = std::unordered_map<
    Key, Value, Hash, Eq,
    PgMemoryContextAllocator<std::pair<const Key, Value>>>;

template <typename T, typename... Args>
inline std::shared_ptr<T> AllocatePgShared(Args &&...args)
{
	return std::allocate_shared<T>(PgMemoryContextAllocator<T>(),
	                               std::forward<Args>(args)...);
}

} // namespace pg_yaap
