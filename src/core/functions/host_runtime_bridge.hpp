#pragma once

#include "functions/function_signature.hpp"
#include "functions/scalar_function.hpp"

#include <cstdint>
#include <functional>
#include <memory>

namespace yaap::core {

class HostRuntimeBridge {
public:
	virtual ~HostRuntimeBridge() = default;

	virtual std::unique_ptr<HostScalarFunction> RebindScalarFunction(
		const uint8_t *host_payload,
		uint32_t host_payload_len,
		const FunctionSignature &signature,
		const FunctionProperties &properties,
		void *bind_memory_ctx) const = 0;

	virtual int CompareTextCollation(
		const char *a,
		uint32_t alen,
		const char *b,
		uint32_t blen,
		uint32_t collation_tag) const;

	virtual bool RunSandboxedConstantEval(
		const std::function<bool(void *bind_memory_ctx, void *scratch_memory_ctx)> &fn,
		bool *out_numeric_overflow = nullptr) const;

	/* Returns true when the host function identified by host_payload may
	 * perform plan-time domain validation on non-null constant arguments even
	 * when another argument is NULL. */
	virtual bool HostFuncValidatesConstArgsOnNull(
		const uint8_t *host_payload,
		uint32_t host_payload_len) const noexcept
	{
		(void) host_payload;
		(void) host_payload_len;
		return false;
	}
};

void RegisterHostRuntimeBridge(const HostRuntimeBridge *bridge) noexcept;
const HostRuntimeBridge *GetHostRuntimeBridge() noexcept;

template <typename BoundFnT>
inline bool
BoundFuncValidatesConstArgsOnNull(const BoundFnT &bf) noexcept
{
	if (!bf.IsHost() || bf.host_payload.empty())
		return false;
	const HostRuntimeBridge *bridge = GetHostRuntimeBridge();
	return bridge != nullptr &&
		   bridge->HostFuncValidatesConstArgsOnNull(
			   bf.host_payload.data(),
			   static_cast<uint32_t>(bf.host_payload.size()));
}

}  // namespace yaap::core
