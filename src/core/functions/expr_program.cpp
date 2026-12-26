#include "functions/expr_program.hpp"
#include "functions/function_registry.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

namespace yaap::core {

static inline void
EnsureExprProgramWritable(const ExprProgram &program, const char *what)
{
	assert(!program.has_external_view);
	if (program.has_external_view)
		throw std::logic_error(std::string("ExprProgram::") + what +
		                       " called on read-only external view");
}

uint16_t
ExprProgram::AddFuncBinding(const BoundFunction &fn)
{
	EnsureExprProgramWritable(*this, "AddFuncBinding");
	SerializedFunctionBinding b{};
	b.provider = fn.provider;
	b.native_kernel_id = fn.native_kernel_id;
	b.kernel_hash = fn.kernel_hash;
	b.bind_data = fn.bind_data;
	b.properties = fn.properties;
	b.sig_return_type = fn.signature.return_type;
	b.sig_n_args = static_cast<uint8_t>(
		std::min<size_t>(fn.signature.arg_types.size(), kSigMaxInlineArgs));
	for (uint8_t i = 0; i < b.sig_n_args; ++i)
		b.sig_arg_types[i] = fn.signature.arg_types[i];

	if (!fn.canonical_name.empty())
	{
		b.canonical_name_offset = AppendConstBytes(
			fn.canonical_name.data(), static_cast<uint32_t>(fn.canonical_name.size()));
		b.canonical_name_len = static_cast<uint32_t>(fn.canonical_name.size());
	}
	if (!fn.signature.name.empty())
	{
		b.sig_name_offset = AppendConstBytes(
			fn.signature.name.data(), static_cast<uint32_t>(fn.signature.name.size()));
		b.sig_name_len = static_cast<uint32_t>(fn.signature.name.size());
	}
	if (!fn.host_payload.empty())
	{
		b.host_payload_offset = static_cast<uint32_t>(host_func_blob.size());
		b.host_payload_len = static_cast<uint32_t>(fn.host_payload.size());
		host_func_blob.insert(host_func_blob.end(),
							  fn.host_payload.begin(),
							  fn.host_payload.end());
	}

	const uint16_t idx = static_cast<uint16_t>(func_bindings.size());
	func_bindings.push_back(b);
	return idx;
}

uint32_t
ExprProgram::AppendConstBytes(const void *data, uint32_t len)
{
	EnsureExprProgramWritable(*this, "AppendConstBytes");
	const uint32_t off = static_cast<uint32_t>(const_bytes.size());
	if (len > 0 && data != nullptr)
	{
		const char *bytes = static_cast<const char *>(data);
		const_bytes.insert(const_bytes.end(), bytes, bytes + len);
	}
	return off;
}

void
ExprProgram::AppendStep(SerializedExprStep step, const std::vector<StepOperand> *all_args)
{
	EnsureExprProgramWritable(*this, "AppendStep");
	if (all_args != nullptr)
	{
		step.n_args = static_cast<uint8_t>(all_args->size());
		const uint8_t n_inline = std::min<uint8_t>(step.n_args, kExprStepInlineArgs);
		for (uint8_t i = 0; i < n_inline; ++i)
			step.inline_args[i] = (*all_args)[i];
		if (step.n_args > kExprStepInlineArgs)
		{
			step.extra_args_offset = static_cast<uint16_t>(extra_args.size());
			for (size_t i = kExprStepInlineArgs; i < all_args->size(); ++i)
				extra_args.push_back((*all_args)[i]);
		}
	}
	steps.push_back(step);
}

void
ExprProgram::ClearResolvedBindings() noexcept
{
	resolved_funcs.clear();
	owned_host_funcs.clear();
}

void
ExprProgram::ResolveBindings(const HostRuntimeBridge *bridge, void *bind_mcxt)
{
	ClearResolvedBindings();
	const auto fb = FuncBindingsView();
	const auto cb = ConstBytesView();
	const auto hb = HostFuncBlobView();
	resolved_funcs.resize(fb.size(), ResolvedFuncTarget{});
	const FunctionRegistry &reg = FunctionRegistry::Instance();

	for (size_t i = 0; i < fb.size(); ++i)
	{
		const SerializedFunctionBinding &b = fb[i];
		if (b.provider == FunctionProviderKind::NATIVE)
		{
			std::string_view canonical_name;
			if (b.canonical_name_len > 0 &&
				static_cast<size_t>(b.canonical_name_offset) + b.canonical_name_len <= cb.size())
			{
				canonical_name = std::string_view(
					cb.data() + b.canonical_name_offset, b.canonical_name_len);
			}
			const NativeKernelMeta *meta = (b.kernel_hash != 0 && !canonical_name.empty())
				? reg.ResolveByHash(b.kernel_hash, canonical_name)
				: reg.ResolveKernel(b.native_kernel_id);
			if (meta == nullptr || meta->fn == nullptr ||
				(b.kernel_hash != 0 && meta->kernel_hash != b.kernel_hash))
			{
				throw CoreEvalError(
					CoreErrorCode::INTERNAL,
					"missing or mismatched native kernel id=" +
						std::to_string(static_cast<unsigned>(b.native_kernel_id)) +
						" hash=" + std::to_string(b.kernel_hash) +
						" name=" + std::string(canonical_name));
			}
			resolved_funcs[i].native_fn = meta->fn;
			resolved_funcs[i].select_fn = meta->select_fn;
		}
		else
		{
			if (bridge == nullptr)
				bridge = GetHostRuntimeBridge();
			if (bridge == nullptr)
				throw CoreEvalError(CoreErrorCode::INTERNAL,
									"host scalar function encountered without registered HostRuntimeBridge");
			FunctionSignature sig;
			if (b.sig_name_len > 0 &&
				static_cast<size_t>(b.sig_name_offset) + b.sig_name_len <= cb.size())
			{
				sig.name.assign(cb.data() + b.sig_name_offset, b.sig_name_len);
			}
			sig.return_type = b.sig_return_type;
			sig.arg_types.assign(b.sig_arg_types, b.sig_arg_types + b.sig_n_args);
			const uint8_t *payload_ptr =
				(b.host_payload_len > 0 &&
				 static_cast<size_t>(b.host_payload_offset) + b.host_payload_len <= hb.size())
					? (hb.data() + b.host_payload_offset)
					: nullptr;
			auto host_fn = bridge->RebindScalarFunction(
				payload_ptr, b.host_payload_len, sig, b.properties, bind_mcxt);
			if (!host_fn)
				throw CoreEvalError(CoreErrorCode::INTERNAL,
									"HostRuntimeBridge failed to rebind host function " + sig.name);
			resolved_funcs[i].host_fn = host_fn.get();
			owned_host_funcs.push_back(std::move(host_fn));
		}
	}
}

}  // namespace yaap::core
