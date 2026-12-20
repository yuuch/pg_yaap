#pragma once

#include "functions/bound_function.hpp"
#include "functions/function_signature.hpp"
#include "functions/host_runtime_bridge.hpp"
#include "functions/scalar_function.hpp"
#include "types/logical_type.hpp"
#include "eval/eval_batch.hpp"

#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace yaap::core {

static constexpr uint8_t kExprStepInlineArgs = 3;

struct StepOperand {
	uint16_t slot = 0;
	uint8_t flags = 0;
	uint8_t _pad = 0;
	LogicalType type{};

	constexpr PhysicalType BankType() const noexcept { return type.StoragePhysicalType(); }
};

inline constexpr StepOperand
MakeStepOperand(uint16_t slot, LogicalType type, uint8_t flags = 0) noexcept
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
	LOAD_RUNTIME_PARAM = 19,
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
	uint16_t output_slot = 0;
	int8_t output_scale = 0;
	uint8_t _pad0 = 0;
};

static_assert(std::is_trivially_copyable_v<BoundExprDesc>);

enum : uint8_t {
	kExprSliceNone                 = 0,
	kExprSliceNeedsPerRow          = 1u << 0,
	kExprSliceNeedsNativeErrReplay = 1u << 1,
	kExprSliceAny                  = kExprSliceNeedsPerRow | kExprSliceNeedsNativeErrReplay,
};

struct ResolvedFuncTarget {
	KernelFn native_fn = nullptr;
	const HostScalarFunction *host_fn = nullptr;
	SelectFn select_fn = nullptr;
};

template <typename T>
struct ExprProgramSpan {
	const T *ptr = nullptr;
	uint32_t count = 0;

	constexpr const T *data() const noexcept { return ptr; }
	constexpr size_t size() const noexcept { return count; }
	constexpr bool empty() const noexcept { return count == 0 || ptr == nullptr; }
	constexpr const T *begin() const noexcept { return ptr; }
	constexpr const T *end() const noexcept { return ptr != nullptr ? ptr + count : nullptr; }
	constexpr const T &operator[](size_t i) const noexcept { return ptr[i]; }
};

struct ExprProgramView {
	ExprProgramSpan<BoundExprDesc>             exprs;
	ExprProgramSpan<SerializedExprStep>        steps;
	ExprProgramSpan<StepOperand>               extra_args;
	ExprProgramSpan<char>                      const_bytes;
	ExprProgramSpan<SerializedFunctionBinding> func_bindings;
	ExprProgramSpan<uint8_t>                   host_func_blob;
};

struct ExprProgram {
	CoreHostVector<BoundExprDesc> exprs;
	CoreHostVector<SerializedExprStep> steps;
	CoreHostVector<StepOperand> extra_args;
	CoreHostVector<char> const_bytes;
	CoreHostVector<SerializedFunctionBinding> func_bindings;
	CoreHostVector<uint8_t> host_func_blob;

	/* Zero-copy read-only span view into an immutable CompiledPlanImage in DSA. */
	bool has_external_view = false;
	ExprProgramView external_view{};

	/* Exact scratch register watermark computed at compile/bind time so runtime
	 * ExprScratchBank pre-sizes once with zero hot-loop branches. */
	uint16_t max_scratch_slots = 0;

	/* Process-local resolved targets (never serialized across DSM/DSA). */
	CoreHostVector<ResolvedFuncTarget> resolved_funcs;
	CoreHostVector<std::unique_ptr<HostScalarFunction>> owned_host_funcs;
	/* Per-expression slice/error-replay flags precomputed once in ResolveBindings(). */
	CoreHostVector<uint8_t> resolved_expr_flags;

	uint8_t ComputeRangeSliceFlags(uint16_t first_step, uint16_t n_steps) const;
	uint8_t GetExprSliceFlags(size_t expr_idx) const
	{
		if (expr_idx < resolved_expr_flags.size())
			return resolved_expr_flags[expr_idx];
		const auto ev = ExprsView();
		if (expr_idx < ev.size())
			return ComputeRangeSliceFlags(ev[expr_idx].first_step_idx, ev[expr_idx].n_steps);
		return kExprSliceNone;
	}

	inline ExprProgramSpan<BoundExprDesc> ExprsView() const noexcept
	{
		return has_external_view
			? external_view.exprs
			: ExprProgramSpan<BoundExprDesc>{exprs.data(), static_cast<uint32_t>(exprs.size())};
	}

	inline ExprProgramSpan<SerializedExprStep> StepsView() const noexcept
	{
		return has_external_view
			? external_view.steps
			: ExprProgramSpan<SerializedExprStep>{steps.data(), static_cast<uint32_t>(steps.size())};
	}

	inline ExprProgramSpan<StepOperand> ExtraArgsView() const noexcept
	{
		return has_external_view
			? external_view.extra_args
			: ExprProgramSpan<StepOperand>{extra_args.data(), static_cast<uint32_t>(extra_args.size())};
	}

	inline ExprProgramSpan<char> ConstBytesView() const noexcept
	{
		return has_external_view
			? external_view.const_bytes
			: ExprProgramSpan<char>{const_bytes.data(), static_cast<uint32_t>(const_bytes.size())};
	}

	inline ExprProgramSpan<SerializedFunctionBinding> FuncBindingsView() const noexcept
	{
		return has_external_view
			? external_view.func_bindings
			: ExprProgramSpan<SerializedFunctionBinding>{func_bindings.data(), static_cast<uint32_t>(func_bindings.size())};
	}

	inline ExprProgramSpan<uint8_t> HostFuncBlobView() const noexcept
	{
		return has_external_view
			? external_view.host_func_blob
			: ExprProgramSpan<uint8_t>{host_func_blob.data(), static_cast<uint32_t>(host_func_blob.size())};
	}

	inline bool Empty() const noexcept { return ExprsView().empty(); }

	void BindExternalView(const ExprProgramView &view, uint16_t scratch_slots = 0) noexcept
	{
		exprs.clear();
		steps.clear();
		extra_args.clear();
		const_bytes.clear();
		func_bindings.clear();
		host_func_blob.clear();
		external_view = view;
		has_external_view = true;
		max_scratch_slots = scratch_slots > 0 ? scratch_slots : ComputeMaxScratchSlots();
	}

	void CopyOwnedFrom(const ExprProgram &other)
	{
		const auto ev = other.ExprsView();
		const auto sv = other.StepsView();
		const auto av = other.ExtraArgsView();
		const auto cv = other.ConstBytesView();
		const auto fv = other.FuncBindingsView();
		const auto hv = other.HostFuncBlobView();
		exprs.assign(ev.begin(), ev.end());
		steps.assign(sv.begin(), sv.end());
		extra_args.assign(av.begin(), av.end());
		const_bytes.assign(cv.begin(), cv.end());
		func_bindings.assign(fv.begin(), fv.end());
		host_func_blob.assign(hv.begin(), hv.end());
		external_view = ExprProgramView{};
		has_external_view = false;
		max_scratch_slots = other.max_scratch_slots > 0
			? other.max_scratch_slots
			: ComputeMaxScratchSlots();
	}

	uint16_t ComputeMaxScratchSlots() const noexcept
	{
		uint16_t max_slots = max_scratch_slots;
		auto observe = [&](uint16_t slot) noexcept {
			if (IsExprScratchSlot(slot))
			{
				const uint16_t need = static_cast<uint16_t>(ExprScratchSlotIndex(slot) + 1u);
				if (need > max_slots)
					max_slots = need;
			}
		};
		for (const BoundExprDesc &ed : ExprsView())
			observe(ed.output_slot);
		for (const SerializedExprStep &st : StepsView())
		{
			observe(st.out.slot);
			const uint8_t n_in = st.n_args < kExprStepInlineArgs ? st.n_args : kExprStepInlineArgs;
			for (uint8_t i = 0; i < n_in; ++i)
				observe(st.inline_args[i].slot);
		}
		for (const StepOperand &op : ExtraArgsView())
			observe(op.slot);
		return max_slots;
	}

	const StepOperand &GetArg(const SerializedExprStep &step, uint8_t idx) const noexcept
	{
		return (idx < kExprStepInlineArgs)
			? step.inline_args[idx]
			: ExtraArgsView()[static_cast<size_t>(step.extra_args_offset) + (idx - kExprStepInlineArgs)];
	}

	uint16_t AddFuncBinding(const BoundFunction &fn);
	void AppendStep(SerializedExprStep step, const std::vector<StepOperand> *all_args = nullptr);
	uint32_t AppendConstBytes(const void *data, uint32_t len);
	void ResolveBindings(const HostRuntimeBridge *bridge = nullptr, void *bind_mcxt = nullptr);
	void ClearResolvedBindings() noexcept;
};

}  // namespace yaap::core
