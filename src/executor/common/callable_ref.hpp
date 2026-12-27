#pragma once

/*
 * executor/common/callable_ref.hpp
 *
 * Lightweight, zero-allocation non-owning callable reference (`void*` +
 * function pointer) replacing heap-allocating `std::function` across
 * synchronous runtime / recursive iteration boundaries.
 *
 * Contains zero host backend headers.
 */

#include <memory>
#include <type_traits>
#include <utility>

namespace pg_yaap {

template <typename Sig>
class CallableRef;

template <typename Ret, typename... Args>
class CallableRef<Ret(Args...)> {
public:
	constexpr CallableRef() noexcept = default;
	constexpr CallableRef(std::nullptr_t) noexcept {}

	template <
		typename F,
		typename = std::enable_if_t<
			!std::is_same_v<std::decay_t<F>, CallableRef> &&
			std::is_invocable_r_v<Ret, F &, Args...>>>
	CallableRef(F &&fn) noexcept
		: obj_(const_cast<void *>(static_cast<const void *>(std::addressof(fn)))),
		  thunk_([](void *ptr, Args... args) -> Ret {
			  using FnType = std::remove_reference_t<F>;
			  return (*static_cast<FnType *>(ptr))(std::forward<Args>(args)...);
		  })
	{
	}

	constexpr explicit operator bool() const noexcept { return thunk_ != nullptr; }

	Ret operator()(Args... args) const
	{
		return thunk_(obj_, std::forward<Args>(args)...);
	}

private:
	void *obj_ = nullptr;
	Ret (*thunk_)(void *, Args...) = nullptr;
};

}  // namespace pg_yaap
