#pragma once

#include "expression/eval_batch.hpp"
#include "expression/host_runtime_bridge.hpp"
#include "functions/bound_function.hpp"
#include "functions/function_signature.hpp"
#include "functions/scalar_function.hpp"
#include "types/logical_type.hpp"

#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace yaap::core {

static constexpr uint8_t kExprStepInlineArgs = 3;
inline constexpr uint16_t kExprMaxChunkSlots = 192;
inline constexpr uint16_t kExprScratchSlotBase = 192;
inline constexpr uint16_t kExprScratchSlotCount = 64;

struct StepOperand {
	uint8_t slot = 0;
	uint8_t flags = 0;
	uint16_t _pad = 0;
	LogicalType type{};

	constexpr PhysicalType BankType() const noexcept { return type.StoragePhysicalType(); }
};

inline constexpr StepOperand
MakeStepOperand(uint8_t slot, LogicalType type, uint8_t flags = 0) noexcept
{
	return StepOperand{slot, flags, 0, type};
}

static_assert(sizeof(StepOperand) == 20, "StepOperand must stay compact");
static_assert(std::is_trivially_copyable_v<StepOperand>);

enum class StepKind : uint8_t {
	CONST_UINT8 = 0,
	CONST_INT16 = 1,
	CONST_INT32 = 2,
	CONST_UINT32 = 3,
	CONST_INT64 = 4,
	CONST_INT128 = 5,
	CONST_FLOAT32 = 6,
	CONST_FLOAT64 = 7,
	CONST_BYTES = 8,
	CONST_NULL = 9,
	COPY_SLOT = 10,
	CALL_SCALAR = 11,
	MASK_CASE_BEGIN = 12,
	MASK_CASE_THEN = 13,
	MASK_CASE_COMMIT_BRANCH = 14,
	MASK_CASE_END = 15,
	MASK_COALESCE_COMMIT = 16,
	MASK_BOOL_BEGIN = 17,
	MASK_BOOL_STEP = 18,
};

struct SerializedFunctionBinding {
	FunctionProviderKind provider = FunctionProviderKind::NATIVE;
	NativeKernelId native_kernel_id = NativeKernelId::kNone;
	uint8_t _pad0 = 0;
	uint64_t kernel_hash = 0;
	uint32_t canonical_name_offset = 0;
	uint32_t canonical_name_len = 0;
	uint32_t host_payload_offset = 0;
	uint32_t host_payload_len = 0;
	uint32_t sig_name_offset = 0;
	uint32_t sig_name_len = 0;
	LogicalType sig_return_type = LogicalType::Invalid();
	FunctionProperties properties{};
	uint8_t sig_n_args = 0;
	LogicalType sig_arg_types[kSigMaxInlineArgs]{};
	KernelBindData bind_data{};
};

static_assert(std::is_trivially_copyable_v<SerializedFunctionBinding>);

struct SerializedExprStep {
	StepKind kind = StepKind::CONST_NULL;
	uint8_t n_args = 0;
	uint16_t func_binding_idx = 0;
	StepOperand inline_args[kExprStepInlineArgs]{};
	uint16_t extra_args_offset = 0;
	uint16_t _pad0 = 0;
	StepOperand out{};
	uint32_t const_offset = 0;
	uint32_t const_len = 0;
	uint64_t imm_u64 = 0;
	KernelBindData bind_data{};
};

static_assert(std::is_trivially_copyable_v<SerializedExprStep>);

struct BoundExprDesc {
	uint16_t first_step_idx = 0;
	uint16_t n_steps = 0;
	uint8_t output_slot = 0;
	int8_t output_scale = 0;
	uint16_t _pad0 = 0;
};

static_assert(std::is_trivially_copyable_v<BoundExprDesc>);

struct ResolvedFuncTarget {
	KernelFn native_fn = nullptr;
	const HostScalarFunction *host_fn = nullptr;
	SelectFn select_fn = nullptr;
};

struct ExprProgram {
	std::vector<BoundExprDesc> exprs;
	std::vector<SerializedExprStep> steps;
	std::vector<StepOperand> extra_args;
	std::vector<char> const_bytes;
	std::vector<SerializedFunctionBinding> func_bindings;
	std::vector<uint8_t> host_func_blob;

	/* Process-local resolved targets (never serialized across DSM/DSA). */
	std::vector<ResolvedFuncTarget> resolved_funcs;
	std::vector<std::unique_ptr<HostScalarFunction>> owned_host_funcs;

	const StepOperand &GetArg(const SerializedExprStep &step, uint8_t idx) const noexcept
	{
		return (idx < kExprStepInlineArgs)
			? step.inline_args[idx]
			: extra_args[static_cast<size_t>(step.extra_args_offset) + (idx - kExprStepInlineArgs)];
	}

	uint16_t AddFuncBinding(const BoundFunction &fn);
	void AppendStep(SerializedExprStep step, const std::vector<StepOperand> *all_args = nullptr);
	uint32_t AppendConstBytes(const void *data, uint32_t len);
	void ResolveBindings(const HostRuntimeBridge *bridge = nullptr, void *bind_mcxt = nullptr);
	void ClearResolvedBindings() noexcept;
};

class ExprExecutor {
public:
	static void Execute(EvalCtx &ctx, EvalBatch &batch, const ExprProgram &program);
	static void ExecuteRange(EvalCtx &ctx,
							 EvalBatch &batch,
							 const ExprProgram &program,
							 uint16_t first_step,
							 uint16_t n_steps);
	static uint16_t Select(EvalCtx &ctx,
						   EvalBatch &batch,
						   const ExprProgram &program,
						   uint16_t *out_sel);
};

}  // namespace yaap::core
