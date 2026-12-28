#pragma once

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
#include "utils/memutils.h"
#include "utils/palloc.h"
}

#include "postgres/compat/pg_cpp_guard.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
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
		Assert(!yaap::postgres::InTransientScratchContext());
		return AllocInContext(CurrentMemoryContext, size, kDefaultNewAlign);
	}

	static void *operator new(std::size_t size, std::align_val_t al)
	{
		Assert(!yaap::postgres::InTransientScratchContext());
		const std::size_t align = std::max<std::size_t>(static_cast<std::size_t>(al), kDefaultNewAlign);
		return AllocInContext(CurrentMemoryContext, size, align);
	}

	static void *operator new(std::size_t size, MemoryContext mcxt)
	{
		MemoryContext target = (mcxt != nullptr) ? mcxt : CurrentMemoryContext;
		return AllocInContext(target, size, kDefaultNewAlign);
	}

	static void *operator new(std::size_t size, std::align_val_t al, MemoryContext mcxt)
	{
		const std::size_t align = std::max<std::size_t>(static_cast<std::size_t>(al), kDefaultNewAlign);
		MemoryContext target = (mcxt != nullptr) ? mcxt : CurrentMemoryContext;
		return AllocInContext(target, size, align);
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

	static void operator delete(void *ptr, MemoryContext) noexcept
	{
		if (ptr != nullptr)
			pfree(ptr);
	}

	static void operator delete(void *ptr, std::align_val_t, MemoryContext) noexcept
	{
		if (ptr != nullptr)
			pfree(ptr);
	}

private:
	static void *AllocInContext(MemoryContext mcxt, std::size_t size, std::size_t align)
	{
		const int flags = MCXT_ALLOC_NO_OOM | ((size > MaxAllocSize) ? MCXT_ALLOC_HUGE : 0);
		void *ptr = nullptr;
		if (align > MAXIMUM_ALIGNOF)
			ptr = MemoryContextAllocAligned(mcxt, size, align, flags);
		else
			ptr = MemoryContextAllocExtended(mcxt, size, flags);
		if (ptr == nullptr)
			throw std::bad_alloc();
		return ptr;
	}
};

template <typename T>
class PgMemoryContextAllocator
{
public:
	using value_type = T;
	using propagate_on_container_move_assignment = std::true_type;
	using propagate_on_container_swap = std::true_type;

	PgMemoryContextAllocator() noexcept : context_(CurrentMemoryContext)
	{
		Assert(!yaap::postgres::InTransientScratchContext());
	}
	explicit PgMemoryContextAllocator(MemoryContext context) noexcept
		: context_(context != nullptr ? context : CurrentMemoryContext)
	{
		Assert(context != nullptr || !yaap::postgres::InTransientScratchContext());
	}

	template <typename U>
	PgMemoryContextAllocator(const PgMemoryContextAllocator<U> &other) noexcept
		: context_(other.context()) {}

	PgMemoryContextAllocator select_on_container_copy_construction() const noexcept
	{
		return PgMemoryContextAllocator(context_);
	}

	T *allocate(std::size_t n)
	{
		if (n > (std::numeric_limits<std::size_t>::max() / sizeof(T)))
			throw std::bad_alloc();
		const std::size_t bytes = n * sizeof(T);
		MemoryContext mcxt = (context_ != nullptr) ? context_ : CurrentMemoryContext;
		const int flags = MCXT_ALLOC_NO_OOM | ((bytes > MaxAllocSize) ? MCXT_ALLOC_HUGE : 0);
		void *ptr = nullptr;
		if constexpr (alignof(T) > MAXIMUM_ALIGNOF)
			ptr = MemoryContextAllocAligned(mcxt, bytes, alignof(T), flags);
		else
			ptr = MemoryContextAllocExtended(mcxt, bytes, flags);
		if (ptr == nullptr)
			throw std::bad_alloc();
		return static_cast<T *>(ptr);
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
 * Use these in place of bare std::vector / std::unordered_map / std::string
 * anywhere the container's lifetime is bounded by a per-query MemoryContext.
 */
template <typename T>
using PgVector = std::vector<T, PgMemoryContextAllocator<T>>;

using PgString = std::basic_string<char, std::char_traits<char>, PgMemoryContextAllocator<char>>;

template <typename Key,
          typename Value,
          typename Hash = std::hash<Key>,
          typename Eq   = std::equal_to<Key>>
using PgUnorderedMap = std::unordered_map<
    Key, Value, Hash, Eq,
    PgMemoryContextAllocator<std::pair<const Key, Value>>>;

template <typename Key,
          typename Hash = std::hash<Key>,
          typename Eq   = std::equal_to<Key>>
using PgUnorderedSet = std::unordered_set<
    Key, Hash, Eq,
    PgMemoryContextAllocator<Key>>;

template <typename T, typename... Args>
inline std::unique_ptr<T> MakePgUnique(MemoryContext mcxt, Args &&...args)
{
	static_assert(std::is_base_of_v<PgMemoryContextObject, T>,
	              "MakePgUnique requires a PgMemoryContextObject-derived type");
	Assert(mcxt != nullptr || CurrentMemoryContext == nullptr);
	MemoryContext target = (mcxt != nullptr) ? mcxt : CurrentMemoryContext;
	return std::unique_ptr<T>(new (target) T(std::forward<Args>(args)...));
}

template <typename T, typename... Args>
inline std::shared_ptr<T> AllocatePgShared(MemoryContext mcxt, Args &&...args)
{
	Assert(mcxt != nullptr || CurrentMemoryContext == nullptr);
	return std::allocate_shared<T>(PgMemoryContextAllocator<T>(mcxt),
	                               std::forward<Args>(args)...);
}

} // namespace pg_yaap
