#pragma once

#include "postgres/functions/function_binder.hpp"
#include "functions/host_runtime_bridge.hpp"
#include "functions/scalar_function.hpp"

extern "C" {
#include "fmgr.h"
#include "utils/memutils.h"
}

#include <cstdint>
#include <functional>
#include <vector>

namespace yaap::postgres {

void CheckHostFunctionExecuteAcls(const std::vector<uint32_t> &func_oids);

class PgScalarFunction final : public yaap::core::HostScalarFunction {
public:
	PgScalarFunction(PgFuncBindingPayload payload,
					 const yaap::core::FunctionProperties &properties,
					 MemoryContext bind_mcxt);
	~PgScalarFunction() override = default;

	void Execute(yaap::core::EvalCtx &ctx,
				 yaap::core::EvalBatch &batch,
				 const yaap::core::SerializedExprStep &step,
				 const yaap::core::ExprProgram &program) const override;

private:
	PgFuncBindingPayload payload_{};
	FmgrInfo flinfo_{};
};

class PgArrayConstructFunction final : public yaap::core::HostScalarFunction {
public:
	PgArrayConstructFunction(PgArrayConstructPayloadHeader header,
							 yaap::core::CoreHostVector<PgColumnCodecSpec> arg_codecs,
							 const yaap::core::FunctionProperties &properties);
	~PgArrayConstructFunction() override = default;

	void Execute(yaap::core::EvalCtx &ctx,
				 yaap::core::EvalBatch &batch,
				 const yaap::core::SerializedExprStep &step,
				 const yaap::core::ExprProgram &program) const override;

private:
	PgArrayConstructPayloadHeader header_{};
	yaap::core::CoreHostVector<PgColumnCodecSpec> arg_codecs_;
};

class PgScalarArrayOpFunction final : public yaap::core::HostScalarFunction {
public:
	PgScalarArrayOpFunction(PgScalarArrayOpPayload payload,
							const yaap::core::FunctionProperties &properties,
							MemoryContext bind_mcxt);
	~PgScalarArrayOpFunction() override = default;

	void Execute(yaap::core::EvalCtx &ctx,
				 yaap::core::EvalBatch &batch,
				 const yaap::core::SerializedExprStep &step,
				 const yaap::core::ExprProgram &program) const override;

private:
	PgScalarArrayOpPayload payload_{};
	FmgrInfo flinfo_{};
	int16 typlen_ = 0;
	bool typbyval_ = false;
	char typalign_ = 0;
};

class PgHostRuntimeBridge final : public yaap::core::HostRuntimeBridge {
public:
	std::unique_ptr<yaap::core::HostScalarFunction> RebindScalarFunction(
		const uint8_t *host_payload,
		uint32_t host_payload_len,
		const yaap::core::FunctionSignature &signature,
		const yaap::core::FunctionProperties &properties,
		void *bind_memory_ctx) const override;

	int CompareTextCollation(
		const char *a,
		uint32_t alen,
		const char *b,
		uint32_t blen,
		uint32_t collation_tag) const override;

	bool RunSandboxedConstantEval(
		const std::function<bool(void *bind_memory_ctx, void *scratch_memory_ctx)> &fn,
		bool *out_numeric_overflow = nullptr) const override;

	bool HostFuncValidatesConstArgsOnNull(
		const uint8_t *host_payload,
		uint32_t host_payload_len) const noexcept override;
};

}  // namespace yaap::postgres
