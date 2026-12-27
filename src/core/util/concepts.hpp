#pragma once

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace yaap::core {

/*
 * RelocatablePod: types safe to store verbatim inside flat byte arenas,
 * 32-bit relative-offset slices, and cross-process DSM/DSA images.
 */
template <typename T>
concept RelocatablePod =
	std::is_trivially_copyable_v<T> &&
	std::is_trivially_destructible_v<T> &&
	std::is_standard_layout_v<T> &&
	!std::is_polymorphic_v<T>;

/*
 * ArenaPod: RelocatablePod whose alignment fits within the arena base alignment.
 */
template <typename T, std::size_t MaxAlign = 64>
concept ArenaPod = RelocatablePod<T> && (alignof(T) <= MaxAlign);

/*
 * CoreAllocatorFor: minimal interface contract for YAAP host-backed allocators
 * (e.g., CoreHostAllocator<T> and host memory-context allocators).
 * Does not require std::allocator semantics or alter arena/context lifetimes.
 */
template <typename A, typename T>
concept CoreAllocatorFor =
	requires(A alloc, std::size_t n, T *ptr) {
		typename A::value_type;
		requires std::same_as<typename A::value_type, T>;
		{ alloc.allocate(n) } -> std::same_as<T *>;
		{ alloc.deallocate(ptr, n) } noexcept;
	} &&
	requires(const A &lhs, const A &rhs) {
		{ lhs == rhs } -> std::convertible_to<bool>;
	};

}  // namespace yaap::core
