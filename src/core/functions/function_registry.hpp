#pragma once

#include "functions/bound_function.hpp"
#include "functions/scalar_function.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace yaap::core {

struct FunctionOverloadEntry {
	std::string name;
	std::vector<LogicalTypeId> arg_types;
	LogicalTypeId return_type = LogicalTypeId::INVALID;
	NativeKernelId kernel_id = NativeKernelId::kNone;
	KernelBindData default_bind{};
};

class FunctionRegistry {
public:
	static const FunctionRegistry &Instance();

	const NativeKernelMeta *ResolveKernel(NativeKernelId kernel_id) const noexcept;
	const NativeKernelMeta *ResolveByHash(uint64_t kernel_hash,
										  std::string_view canonical_name) const noexcept;

	BoundFunction MakeNativeBoundFunction(NativeKernelId kernel_id,
										  const std::string &name,
										  std::vector<LogicalType> arg_types,
										  LogicalType return_type,
										  KernelBindData bind_data = KernelBindData::None()) const;

	void RegisterKernel(NativeKernelId kernel_id,
						const char *canonical_name,
						KernelFn fn,
						FunctionProperties props,
						SelectFn select_fn = nullptr);

	void RegisterOverload(const char *name,
						  std::vector<LogicalTypeId> arg_types,
						  LogicalTypeId return_type,
						  NativeKernelId kernel_id,
						  KernelBindData default_bind = KernelBindData::None());

	BoundFunction ResolveOverload(const std::string &name,
								  const std::vector<LogicalType> &arg_types,
								  LogicalType return_type,
								  KernelBindData bind_data = KernelBindData::None(),
								  bool *found = nullptr) const;

	size_t OverloadCount() const noexcept { return overloads_.size(); }

private:
	FunctionRegistry();
	void RegisterBuiltinKernels();

	std::array<NativeKernelMeta, static_cast<size_t>(NativeKernelId::kCount)> kernels_{};
	std::unordered_map<uint64_t, NativeKernelId> hash_to_kernel_;
	std::vector<FunctionOverloadEntry> overloads_;
};

}  // namespace yaap::core
