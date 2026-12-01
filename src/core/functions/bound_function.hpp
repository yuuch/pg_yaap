#pragma once

#include "functions/function_signature.hpp"
#include "types/logical_type.hpp"

#include <cstdint>
#include <vector>

namespace yaap::core {

using FunctionHandle = uint32_t;
inline constexpr FunctionHandle kInvalidFunctionHandle = 0;

struct BoundFunction {
	FunctionHandle handle = kInvalidFunctionHandle;
	FunctionProviderKind provider = FunctionProviderKind::NATIVE;
	NativeKernelId native_kernel_id = NativeKernelId::kNone;
	FunctionSignature signature{};
	FunctionProperties properties{};
	uint64_t op_param = 0;
	std::vector<uint8_t> host_payload;

	bool IsValid() const noexcept
	{
		return provider == FunctionProviderKind::NATIVE
			? (native_kernel_id != NativeKernelId::kNone)
			: (!host_payload.empty());
	}

	bool IsNative() const noexcept { return provider == FunctionProviderKind::NATIVE; }
	bool IsHost() const noexcept { return provider == FunctionProviderKind::HOST_ADAPTER; }
};

}  // namespace yaap::core
