#pragma once

#include "functions/function_signature.hpp"
#include "types/logical_type.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace yaap::core {

struct BoundFunction {
	FunctionProviderKind provider = FunctionProviderKind::NATIVE;
	NativeKernelId native_kernel_id = NativeKernelId::kNone;
	std::string canonical_name;
	uint64_t kernel_hash = 0;
	FunctionSignature signature{};
	FunctionProperties properties{};
	KernelBindData bind_data{};
	std::vector<uint8_t> host_payload;

	bool IsValid() const noexcept
	{
		return provider == FunctionProviderKind::NATIVE
			? (native_kernel_id != NativeKernelId::kNone && kernel_hash != 0)
			: (!host_payload.empty());
	}

	bool IsNative() const noexcept { return provider == FunctionProviderKind::NATIVE; }
	bool IsHost() const noexcept { return provider == FunctionProviderKind::HOST_ADAPTER; }

	/* True for native ordering comparisons and built-in deterministic-collation
	 * host ordering comparisons (tagged with KernelBindData::Cmp(LT/LE/GT/GE)),
	 * while remaining false for arbitrary user-defined custom operators. */
	bool IsStandardOrderComparison() const noexcept
	{
		if (IsNative())
			return true;
		if (bind_data.kind != BindDataKind::CMP)
			return false;
		const CmpKind k = bind_data.AsCmpKind();
		return k == CmpKind::LT || k == CmpKind::LE || k == CmpKind::GT || k == CmpKind::GE;
	}
};

}  // namespace yaap::core
