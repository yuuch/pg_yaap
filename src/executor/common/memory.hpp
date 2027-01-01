#pragma once

#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"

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
		const auto &ops = GetExecHostRuntimeOps();
		YAAP_ASSERT(!ops.in_transient_scratch_context());
		return AllocInContext(ops.current_memory_context(), size, kDefaultNewAlign);
	}

	static void *operator new(std::size_t size, std::align_val_t al)
	{
		const auto &ops = GetExecHostRuntimeOps();
		YAAP_ASSERT(!ops.in_transient_scratch_context());
		const std::size_t align = std::max<std::size_t>(static_cast<std::size_t>(al), kDefaultNewAlign);
		return AllocInContext(ops.current_memory_context(), size, align);
	}

	static void *operator new(std::size_t size, YaapMemoryContext mcxt)
	{
		YaapMemoryContext target = (mcxt != nullptr) ? mcxt : YaapCurrentMemoryContext();
		return AllocInContext(target, size, kDefaultNewAlign);
	}

	static void *operator new(std::size_t size, std::align_val_t al, YaapMemoryContext mcxt)
	{
		const std::size_t align = std::max<std::size_t>(static_cast<std::size_t>(al), kDefaultNewAlign);
		YaapMemoryContext target = (mcxt != nullptr) ? mcxt : YaapCurrentMemoryContext();
		return AllocInContext(target, size, align);
	}

	static void operator delete(void *ptr) noexcept
	{
		GetExecHostRuntimeOps().mcxt_free(ptr, /*aligned=*/true);
	}

	static void operator delete(void *ptr, std::size_t) noexcept
	{
		GetExecHostRuntimeOps().mcxt_free(ptr, /*aligned=*/true);
	}

	static void operator delete(void *ptr, std::align_val_t) noexcept
	{
		GetExecHostRuntimeOps().mcxt_free(ptr, /*aligned=*/true);
	}

	static void operator delete(void *ptr, std::size_t, std::align_val_t) noexcept
	{
		GetExecHostRuntimeOps().mcxt_free(ptr, /*aligned=*/true);
	}

	static void operator delete(void *ptr, YaapMemoryContext) noexcept
	{
		GetExecHostRuntimeOps().mcxt_free(ptr, /*aligned=*/true);
	}

	static void operator delete(void *ptr, std::align_val_t, YaapMemoryContext) noexcept
	{
		GetExecHostRuntimeOps().mcxt_free(ptr, /*aligned=*/true);
	}

private:
	static void *AllocInContext(YaapMemoryContext mcxt, std::size_t size, std::size_t align)
	{
		const uint32_t flags = kHostAllocNoOom | ((size > kYaapMaxStandardAllocBytes) ? kHostAllocHuge : 0u);
		void *ptr = GetExecHostRuntimeOps().mcxt_alloc(mcxt, size, align, flags);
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

	PgMemoryContextAllocator() noexcept : context_(YaapCurrentMemoryContext())
	{
		YAAP_ASSERT(!GetExecHostRuntimeOps().in_transient_scratch_context());
	}
	explicit PgMemoryContextAllocator(YaapMemoryContext context) noexcept
		: context_(context != nullptr ? context : YaapCurrentMemoryContext())
	{
		YAAP_ASSERT(context != nullptr || !GetExecHostRuntimeOps().in_transient_scratch_context());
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
		const auto &ops = GetExecHostRuntimeOps();
		YaapMemoryContext mcxt = (context_ != nullptr) ? context_ : ops.current_memory_context();
		const uint32_t flags = kHostAllocNoOom | ((bytes > kYaapMaxStandardAllocBytes) ? kHostAllocHuge : 0u);
		void *ptr = ops.mcxt_alloc(mcxt, bytes, alignof(T), flags);
		if (ptr == nullptr)
			throw std::bad_alloc();
		return static_cast<T *>(ptr);
	}

	void deallocate(T *ptr, std::size_t) noexcept
	{
		if (ptr != nullptr)
			GetExecHostRuntimeOps().mcxt_free(ptr, /*aligned=*/(alignof(T) > kYaapMaxAlign));
	}

	YaapMemoryContext context() const noexcept { return context_; }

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

	YaapMemoryContext context_;
};

/*
 * Host-memory-context-aware STL aliases.
 *
 * Use these in place of bare std::vector / std::unordered_map / std::string
 * anywhere the container's lifetime is bounded by a per-query memory context.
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
inline std::unique_ptr<T> MakePgUnique(YaapMemoryContext mcxt, Args &&...args)
{
	static_assert(std::is_base_of_v<PgMemoryContextObject, T>,
	              "MakePgUnique requires a PgMemoryContextObject-derived type");
	YAAP_ASSERT(mcxt != nullptr || YaapCurrentMemoryContext() == nullptr);
	YaapMemoryContext target = (mcxt != nullptr) ? mcxt : YaapCurrentMemoryContext();
	return std::unique_ptr<T>(new (target) T(std::forward<Args>(args)...));
}

/*
 * Host-neutral RAII owner for a child memory context.
 *
 * Declare this member BEFORE any PgVector / CoreHostVector / DataChunk members
 * allocated inside the same context so C++ reverse-order destruction tears
 * down all containers before Reset() deletes the arena.
 */
class ScopedHostMemoryContext {
public:
	ScopedHostMemoryContext() noexcept = default;
	explicit ScopedHostMemoryContext(YaapMemoryContext mcxt) noexcept : mcxt_(mcxt) {}

	ScopedHostMemoryContext(const ScopedHostMemoryContext &) = delete;
	ScopedHostMemoryContext &operator=(const ScopedHostMemoryContext &) = delete;

	ScopedHostMemoryContext(ScopedHostMemoryContext &&other) noexcept : mcxt_(other.mcxt_)
	{
		other.mcxt_ = nullptr;
	}

	ScopedHostMemoryContext &operator=(ScopedHostMemoryContext &&other) noexcept
	{
		if (this != &other)
		{
			Reset();
			mcxt_ = other.mcxt_;
			other.mcxt_ = nullptr;
		}
		return *this;
	}

	~ScopedHostMemoryContext() noexcept { Reset(); }

	static ScopedHostMemoryContext Create(YaapMemoryContext parent,
	                                      const char *name,
	                                      std::size_t min_size = kYaapDefaultCtxMinSize,
	                                      std::size_t init_size = kYaapDefaultCtxInitSize,
	                                      std::size_t max_size = kYaapDefaultCtxMaxSize)
	{
		const auto &ops = GetExecHostRuntimeOps();
		YaapMemoryContext p = (parent != nullptr) ? parent : ops.current_memory_context();
		return ScopedHostMemoryContext(
			ops.mcxt_create_child(p, name, min_size, init_size, max_size));
	}

	YaapMemoryContext get() const noexcept { return mcxt_; }
	explicit operator bool() const noexcept { return mcxt_ != nullptr; }

	YaapMemoryContext Release() noexcept
	{
		YaapMemoryContext mc = mcxt_;
		mcxt_ = nullptr;
		return mc;
	}

	void ResetArena() noexcept
	{
		if (mcxt_ != nullptr)
			GetExecHostRuntimeOps().mcxt_reset(mcxt_);
	}

	void Reset(YaapMemoryContext fallback_if_current = nullptr) noexcept
	{
		if (mcxt_ == nullptr)
			return;
		YaapMemoryContext mc = mcxt_;
		mcxt_ = nullptr;
		GetExecHostRuntimeOps().mcxt_delete(mc, fallback_if_current);
	}

private:
	YaapMemoryContext mcxt_ = nullptr;
};

/*
 * Host-neutral RAII guard for temporarily switching the active memory context.
 */
class ScopedHostMemoryContextSwitch {
public:
	explicit ScopedHostMemoryContextSwitch(YaapMemoryContext target,
	                                       bool is_transient_scratch = false) noexcept
		: prev_(YaapSwitchMemoryContext(target)),
		  transient_(is_transient_scratch)
	{
		if (transient_)
			GetExecHostRuntimeOps().adjust_transient_scratch_depth(+1);
	}

	ScopedHostMemoryContextSwitch(const ScopedHostMemoryContextSwitch &) = delete;
	ScopedHostMemoryContextSwitch &operator=(const ScopedHostMemoryContextSwitch &) = delete;

	~ScopedHostMemoryContextSwitch() noexcept { Restore(); }

	void Restore() noexcept
	{
		if (!active_)
			return;
		active_ = false;
		if (transient_)
			GetExecHostRuntimeOps().adjust_transient_scratch_depth(-1);
		YaapSwitchMemoryContext(prev_);
	}

	YaapMemoryContext prev() const noexcept { return prev_; }

private:
	YaapMemoryContext prev_;
	bool transient_ = false;
	bool active_ = true;
};

inline void *
YaapMcxtAlloc(YaapMemoryContext mcxt, std::size_t bytes, uint32_t flags = 0)
{
	if (bytes > kYaapMaxStandardAllocBytes)
		flags |= kHostAllocHuge;
	return GetExecHostRuntimeOps().mcxt_alloc(mcxt, bytes, kYaapMaxAlign, flags);
}

inline void *
YaapMcxtAllocZero(YaapMemoryContext mcxt, std::size_t bytes)
{
	return YaapMcxtAlloc(mcxt, bytes, kHostAllocZero);
}

inline void
YaapMcxtFree(void *ptr, bool aligned = false) noexcept
{
	if (ptr != nullptr)
		GetExecHostRuntimeOps().mcxt_free(ptr, aligned);
}

inline void
YaapMcxtReset(YaapMemoryContext mcxt) noexcept
{
	if (mcxt != nullptr)
		GetExecHostRuntimeOps().mcxt_reset(mcxt);
}

template <typename T = void>
class ScopedHostMcxtPtr {
public:
	ScopedHostMcxtPtr() noexcept = default;
	explicit ScopedHostMcxtPtr(T *ptr, bool aligned = false) noexcept
		: ptr_(ptr), aligned_(aligned) {}

	ScopedHostMcxtPtr(const ScopedHostMcxtPtr &) = delete;
	ScopedHostMcxtPtr &operator=(const ScopedHostMcxtPtr &) = delete;

	ScopedHostMcxtPtr(ScopedHostMcxtPtr &&other) noexcept
		: ptr_(other.ptr_), aligned_(other.aligned_)
	{
		other.ptr_ = nullptr;
	}

	ScopedHostMcxtPtr &operator=(ScopedHostMcxtPtr &&other) noexcept
	{
		if (this != &other)
		{
			Reset();
			ptr_ = other.ptr_;
			aligned_ = other.aligned_;
			other.ptr_ = nullptr;
		}
		return *this;
	}

	~ScopedHostMcxtPtr() noexcept { Reset(); }

	T *get() const noexcept { return ptr_; }
	explicit operator bool() const noexcept { return ptr_ != nullptr; }

	T *Release() noexcept
	{
		T *p = ptr_;
		ptr_ = nullptr;
		return p;
	}

	void Reset(T *next = nullptr) noexcept
	{
		if (ptr_ != nullptr)
			YaapMcxtFree(ptr_, aligned_);
		ptr_ = next;
	}

private:
	T *ptr_ = nullptr;
	bool aligned_ = false;
};

} // namespace pg_yaap
