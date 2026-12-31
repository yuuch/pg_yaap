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
};

void RegisterHostRuntimeBridge(const HostRuntimeBridge *bridge) noexcept;
const HostRuntimeBridge *GetHostRuntimeBridge() noexcept;

}  // namespace yaap::core
