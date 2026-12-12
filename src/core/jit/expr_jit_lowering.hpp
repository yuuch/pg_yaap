#pragma once

/*
 * PG-free, LLVM-free lowering pass from yaap::core::ExprProgram (and adjacent
 * Filter + Projection pairs) to the Position-Independent YaapMicroInstABI tape.
 *
 * Strictly confined to src/core/ (zero PostgreSQL or LLVM headers).
 */

#include "expression/expr_executor.hpp"
#include "jit/yaap_jit_abi.h"
#include "types/physical_type.hpp"

#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace yaap::core::jit {

struct JitOutputSlotDesc {
	uint16_t     chunk_slot = 0;
	PhysicalType ptype = PhysicalType::INVALID;
	bool         is_decimal = false;
	uint8_t      _pad = 0;
};

struct LoweredExprJitPlan {
	bool                          eligible = false;
	bool                          compact_output = false;
	bool                          has_filter = false;
	bool                          uses_decimal = false;
	uint16_t                      num_regs = 0;
	uint64_t                      structural_hash = 0;
	std::vector<uint16_t>         in_chunk_slots;
	std::vector<JitOutputSlotDesc> out_slots;
	std::vector<YaapMicroInstABI> insts;

	YaapPicMicroProgramRequest MakeRequest(uint8_t opt_tier) const noexcept
	{
		YaapPicMicroProgramRequest req{};
		req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req.opt_tier = opt_tier;
		req.compact_output = compact_output;
		req.num_regs = num_regs;
		req.num_in_cols = static_cast<uint16_t>(in_chunk_slots.size());
		req.num_out_cols = static_cast<uint16_t>(out_slots.size());
		req.insts = insts.data();
		req.num_insts = static_cast<uint32_t>(insts.size());
		return req;
	}
};

namespace detail {

inline constexpr int64_t
Pow10Int64(int32_t exp) noexcept
{
	int64_t v = 1;
	for (int32_t i = 0; i < exp; ++i)
		v *= 10;
	return v;
}

inline uint64_t
ComputeMicroPlanHash(const LoweredExprJitPlan &plan) noexcept
{
	uint64_t h = 14695981039346656037ULL;
	auto mix = [&](uint64_t v) noexcept {
		h ^= v;
		h *= 1099511628211ULL;
	};
	mix(plan.compact_output ? 1u : 0u);
	mix(plan.num_regs);
	mix(plan.in_chunk_slots.size());
	mix(plan.out_slots.size());
	mix(plan.insts.size());
	for (const YaapMicroInstABI &inst : plan.insts)
	{
		uint64_t w0 = 0;
		uint64_t w1 = 0;
		uint64_t w2 = 0;
		std::memcpy(&w0, reinterpret_cast<const uint8_t *>(&inst), 8);
		std::memcpy(&w1, reinterpret_cast<const uint8_t *>(&inst) + 8, 8);
		std::memcpy(&w2, reinterpret_cast<const uint8_t *>(&inst) + 16, 8);
		mix(w0);
		mix(w1);
		mix(w2);
	}
	return h;
}

enum class RegKind : uint8_t {
	I32 = 0,
	I64 = 1,
	F64 = 2,
	U8  = 3,
};

inline bool
LogicalTypeToRegKind(const LogicalType &lt, RegKind &out_kind, bool &is_decimal) noexcept
{
	is_decimal = (lt.id == LogicalTypeId::DECIMAL);
	const PhysicalType pt = CanonicalBankType(lt.StoragePhysicalType());
	switch (pt)
	{
		case PhysicalType::INT8:    out_kind = RegKind::U8;  return true;
		case PhysicalType::INT32:   out_kind = RegKind::I32; return true;
		case PhysicalType::INT64:   out_kind = RegKind::I64; return true;
		case PhysicalType::FLOAT64: out_kind = RegKind::F64; return true;
		default:                    return false;
	}
}

struct LoweringBuilder {
	LoweredExprJitPlan plan;
	std::unordered_map<uint16_t, uint16_t> chunk_slot_to_in_idx;
	std::unordered_map<uint16_t, uint16_t> slot_to_reg;
	std::unordered_map<uint16_t, RegKind>  slot_to_kind;
	uint16_t next_reg = 0;

	uint16_t AllocReg() noexcept
	{
		return next_reg++;
	}

	bool ResolveInputSlot(const StepOperand &op, uint16_t &out_reg, RegKind &out_kind)
	{
		bool is_dec = false;
		if (!LogicalTypeToRegKind(op.type, out_kind, is_dec))
			return false;
		if (is_dec)
			plan.uses_decimal = true;

		auto it = slot_to_reg.find(op.slot);
		if (it != slot_to_reg.end())
		{
			out_reg = it->second;
			out_kind = slot_to_kind[op.slot];
			return true;
		}
		if (IsExprScratchSlot(op.slot))
			return false; /* Uninitialized scratch slot */

		uint16_t in_idx = 0;
		auto cit = chunk_slot_to_in_idx.find(op.slot);
		if (cit != chunk_slot_to_in_idx.end())
		{
			in_idx = cit->second;
		}
		else
		{
			in_idx = static_cast<uint16_t>(plan.in_chunk_slots.size());
			chunk_slot_to_in_idx.emplace(op.slot, in_idx);
			plan.in_chunk_slots.push_back(op.slot);
		}

		const uint16_t reg = AllocReg();
		YaapMicroInstABI inst{};
		switch (out_kind)
		{
			case RegKind::I32: inst.op = YAAP_MICRO_LOAD_COL_I32; break;
			case RegKind::I64: inst.op = YAAP_MICRO_LOAD_COL_I64; break;
			case RegKind::F64: inst.op = YAAP_MICRO_LOAD_COL_F64; break;
			case RegKind::U8:  inst.op = YAAP_MICRO_LOAD_COL_U8;  break;
		}
		inst.dst_reg = reg;
		inst.imm_u32 = in_idx;
		plan.insts.push_back(inst);

		slot_to_reg[op.slot] = reg;
		slot_to_kind[op.slot] = out_kind;
		out_reg = reg;
		return true;
	}

	bool LowerStep(const ExprProgram &program, const SerializedExprStep &step)
	{
		RegKind out_kind = RegKind::I64;
		bool out_is_dec = false;
		if (!LogicalTypeToRegKind(step.out.type, out_kind, out_is_dec))
			return false;
		if (out_is_dec)
			plan.uses_decimal = true;

		const uint16_t dst = AllocReg();
		YaapMicroInstABI mi{};
		mi.dst_reg = dst;

		switch (step.kind)
		{
			case StepKind::CONST_UINT8:
				mi.op = YAAP_MICRO_CONST_U8;
				mi.imm_i64 = static_cast<int64_t>(step.imm_u64 & 0xFFu);
				break;
			case StepKind::CONST_INT32:
				mi.op = YAAP_MICRO_CONST_I32;
				mi.imm_i64 = static_cast<int64_t>(static_cast<int32_t>(step.imm_u64));
				break;
			case StepKind::CONST_INT64:
				mi.op = YAAP_MICRO_CONST_I64;
				mi.imm_i64 = static_cast<int64_t>(step.imm_u64);
				break;
			case StepKind::CONST_FLOAT64:
				mi.op = YAAP_MICRO_CONST_F64;
				mi.imm_i64 = static_cast<int64_t>(step.imm_u64);
				break;
			case StepKind::CONST_NULL:
				mi.op = YAAP_MICRO_CONST_NULL;
				break;
			case StepKind::LOAD_RUNTIME_PARAM:
			{
				const uint32_t param_idx = static_cast<uint32_t>(step.imm_u64);
				switch (out_kind)
				{
					case RegKind::I32: mi.op = YAAP_MICRO_LOAD_PARAM_I32; break;
					case RegKind::I64: mi.op = YAAP_MICRO_LOAD_PARAM_I64; break;
					case RegKind::F64: mi.op = YAAP_MICRO_LOAD_PARAM_F64; break;
					case RegKind::U8:  mi.op = YAAP_MICRO_LOAD_PARAM_U8;  break;
				}
				mi.imm_u32 = param_idx;
				break;
			}
			case StepKind::COPY_SLOT:
			{
				if (step.n_args < 1)
					return false;
				uint16_t src_reg = 0;
				RegKind src_kind = RegKind::I64;
				if (!ResolveInputSlot(program.GetArg(step, 0), src_reg, src_kind))
					return false;
				mi.op = YAAP_MICRO_COPY_REG;
				mi.src0_reg = src_reg;
				break;
			}
			case StepKind::CALL_SCALAR:
			{
				const auto bindings = program.FuncBindingsView();
				if (step.func_binding_idx >= bindings.size())
					return false;
				const SerializedFunctionBinding &fb = bindings[step.func_binding_idx];
				if (fb.provider != FunctionProviderKind::NATIVE)
					return false;

				auto get_arg1 = [&](uint16_t &r0, RegKind &k0) -> bool {
					return step.n_args >= 1 && ResolveInputSlot(program.GetArg(step, 0), r0, k0);
				};
				auto get_arg2 = [&](uint16_t &r0, RegKind &k0, uint16_t &r1, RegKind &k1) -> bool {
					return step.n_args >= 2 &&
						   ResolveInputSlot(program.GetArg(step, 0), r0, k0) &&
						   ResolveInputSlot(program.GetArg(step, 1), r1, k1);
				};

				uint16_t r0 = 0, r1 = 0;
				RegKind k0 = RegKind::I64, k1 = RegKind::I64;

				switch (fb.native_kernel_id)
				{
					case NativeKernelId::kAddI32Checked:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_ADD_CHECKED_I32; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kSubI32Checked:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_SUB_CHECKED_I32; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kMulI32Checked:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_MUL_CHECKED_I32; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kDivI32Checked:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_DIV_CHECKED_I32; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kAddI64Checked:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_ADD_CHECKED_I64; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kSubI64Checked:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_SUB_CHECKED_I64; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kMulI64Checked:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_MUL_CHECKED_I64; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kDivI64Checked:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_DIV_CHECKED_I64; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kAddDec:
					case NativeKernelId::kSubDec:
					{
						if (!get_arg2(r0, k0, r1, k1) || k0 != RegKind::I64 || k1 != RegKind::I64 || out_kind != RegKind::I64)
							return false;
						const auto &a0 = program.GetArg(step, 0).type;
						const auto &a1 = program.GetArg(step, 1).type;
						if (a0.scale != step.out.type.scale || a1.scale != step.out.type.scale)
							return false;
						plan.uses_decimal = true;
						mi.op = (fb.native_kernel_id == NativeKernelId::kAddDec)
							? YAAP_MICRO_ADD_CHECKED_I64 : YAAP_MICRO_SUB_CHECKED_I64;
						mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					}
					case NativeKernelId::kMulDec:
					{
						if (!get_arg2(r0, k0, r1, k1) || k0 != RegKind::I64 || k1 != RegKind::I64 || out_kind != RegKind::I64)
							return false;
						const int32_t s_prod = static_cast<int32_t>(program.GetArg(step, 0).type.scale) +
											   static_cast<int32_t>(program.GetArg(step, 1).type.scale);
						const int32_t s_out = static_cast<int32_t>(step.out.type.scale);
						if (s_prod < s_out || (s_prod - s_out) > 12)
							return false;
						plan.uses_decimal = true;
						mi.op = YAAP_MICRO_DEC_MUL_RESCALE_I64;
						mi.src0_reg = r0; mi.src1_reg = r1;
						mi.imm_i64 = Pow10Int64(s_prod - s_out);
						break;
					}
					case NativeKernelId::kAddF64:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_ADD_F64; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kSubF64:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_SUB_F64; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kMulF64:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_MUL_F64; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kDivF64:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_DIV_F64; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kCmpU8:
					case NativeKernelId::kCmpI32:
					case NativeKernelId::kCmpI64:
					case NativeKernelId::kCmpDec:
					case NativeKernelId::kCmpF64:
					{
						if (!get_arg2(r0, k0, r1, k1)) return false;
						const CmpKind ck = step.bind_data.AsCmpKind();
						if (static_cast<uint8_t>(ck) > static_cast<uint8_t>(CmpKind::GE))
							return false;
						if (fb.native_kernel_id == NativeKernelId::kCmpDec)
						{
							if (k0 != RegKind::I64 || k1 != RegKind::I64)
								return false;
							if (program.GetArg(step, 0).type.scale != program.GetArg(step, 1).type.scale)
								return false;
							plan.uses_decimal = true;
							mi.op = YAAP_MICRO_CMP_I64;
						}
						else if (fb.native_kernel_id == NativeKernelId::kCmpI32)
							mi.op = YAAP_MICRO_CMP_I32;
						else if (fb.native_kernel_id == NativeKernelId::kCmpI64)
							mi.op = YAAP_MICRO_CMP_I64;
						else if (fb.native_kernel_id == NativeKernelId::kCmpF64)
							mi.op = YAAP_MICRO_CMP_F64;
						else
							mi.op = YAAP_MICRO_CMP_U8;
						mi.flags = static_cast<uint8_t>(ck);
						mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					}
					case NativeKernelId::kBoolAnd:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_BOOL_AND; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kBoolOr:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_BOOL_OR; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kBoolNot:
						if (!get_arg1(r0, k0)) return false;
						mi.op = YAAP_MICRO_BOOL_NOT; mi.src0_reg = r0;
						break;
					case NativeKernelId::kIsNull:
						if (!get_arg1(r0, k0)) return false;
						mi.op = YAAP_MICRO_IS_NULL; mi.src0_reg = r0;
						break;
					case NativeKernelId::kIsNotNull:
						if (!get_arg1(r0, k0)) return false;
						mi.op = YAAP_MICRO_IS_NOT_NULL; mi.src0_reg = r0;
						break;
					case NativeKernelId::kCastIntToInt:
						if (!get_arg1(r0, k0)) return false;
						if (k0 == RegKind::I32 && out_kind == RegKind::I64)
							mi.op = YAAP_MICRO_CAST_I32_TO_I64;
						else if (k0 == RegKind::I64 && out_kind == RegKind::I32)
							mi.op = YAAP_MICRO_CAST_I64_TO_I32;
						else if (k0 == out_kind)
							mi.op = YAAP_MICRO_COPY_REG;
						else
							return false;
						mi.src0_reg = r0;
						break;
					case NativeKernelId::kCastIntToFloat:
						if (!get_arg1(r0, k0) || out_kind != RegKind::F64) return false;
						if (k0 == RegKind::I32) mi.op = YAAP_MICRO_CAST_I32_TO_F64;
						else if (k0 == RegKind::I64) mi.op = YAAP_MICRO_CAST_I64_TO_F64;
						else return false;
						mi.src0_reg = r0;
						break;
					case NativeKernelId::kCastDecToDec:
					case NativeKernelId::kCastIntToDec:
					{
						if (!get_arg1(r0, k0) || out_kind != RegKind::I64) return false;
						if (k0 != RegKind::I32 && k0 != RegKind::I64) return false;
						const int32_t in_scale = (fb.native_kernel_id == NativeKernelId::kCastDecToDec)
							? static_cast<int32_t>(program.GetArg(step, 0).type.scale) : 0;
						const int32_t out_scale = static_cast<int32_t>(step.out.type.scale);
						const int32_t delta = out_scale - in_scale;
						if (delta < 0 || delta > 12)
							return false;
						plan.uses_decimal = true;
						mi.op = YAAP_MICRO_CAST_I64_SCALE;
						mi.src0_reg = r0;
						mi.imm_i64 = Pow10Int64(delta);
						break;
					}
					default:
						return false;
				}
				break;
			}
			default:
				return false;
		}

		plan.insts.push_back(mi);
		slot_to_reg[step.out.slot] = dst;
		slot_to_kind[step.out.slot] = out_kind;
		return true;
	}

	bool EmitFilterProgram(const ExprProgram &prog)
	{
		const auto exprs = prog.ExprsView();
		const auto steps = prog.StepsView();
		if (exprs.empty() || steps.empty())
			return false;

		for (const BoundExprDesc &ed : exprs)
		{
			if (static_cast<size_t>(ed.first_step_idx) + static_cast<size_t>(ed.n_steps) > steps.size() ||
				ed.n_steps == 0)
				return false;
			for (uint16_t s = 0; s < ed.n_steps; ++s)
			{
				if (!LowerStep(prog, steps[ed.first_step_idx + s]))
					return false;
			}
			auto it = slot_to_reg.find(ed.output_slot);
			if (it == slot_to_reg.end())
				return false;
			YaapMicroInstABI flt{};
			flt.op = YAAP_MICRO_FILTER_KEEP_IF;
			flt.src0_reg = it->second;
			plan.insts.push_back(flt);
			plan.has_filter = true;
		}
		return true;
	}

	bool EmitProjectionProgram(const ExprProgram &prog)
	{
		const auto exprs = prog.ExprsView();
		const auto steps = prog.StepsView();
		if (exprs.empty() || steps.empty())
			return false;

		for (const BoundExprDesc &ed : exprs)
		{
			if (static_cast<size_t>(ed.first_step_idx) + static_cast<size_t>(ed.n_steps) > steps.size() ||
				ed.n_steps == 0)
				return false;
			for (uint16_t s = 0; s < ed.n_steps; ++s)
			{
				if (!LowerStep(prog, steps[ed.first_step_idx + s]))
					return false;
			}
			auto it = slot_to_reg.find(ed.output_slot);
			if (it == slot_to_reg.end() || IsExprScratchSlot(ed.output_slot))
				return false;

			const SerializedExprStep &last_st = steps[ed.first_step_idx + ed.n_steps - 1];
			RegKind rk = RegKind::I64;
			bool is_dec = false;
			if (!LogicalTypeToRegKind(last_st.out.type, rk, is_dec))
				return false;

			const uint32_t out_idx = static_cast<uint32_t>(plan.out_slots.size());
			plan.out_slots.push_back(JitOutputSlotDesc{
				ed.output_slot,
				CanonicalBankType(last_st.out.type.StoragePhysicalType()),
				is_dec,
				0
			});

			YaapMicroInstABI st{};
			switch (rk)
			{
				case RegKind::I32: st.op = YAAP_MICRO_STORE_COL_I32; break;
				case RegKind::I64: st.op = YAAP_MICRO_STORE_COL_I64; break;
				case RegKind::F64: st.op = YAAP_MICRO_STORE_COL_F64; break;
				case RegKind::U8:  st.op = YAAP_MICRO_STORE_COL_U8;  break;
			}
			st.src0_reg = it->second;
			st.imm_u32 = out_idx;
			plan.insts.push_back(st);
		}
		return true;
	}

	LoweredExprJitPlan Finalize(bool compact_output)
	{
		plan.compact_output = compact_output;
		plan.num_regs = next_reg;
		plan.eligible = (plan.num_regs > 0 && !plan.insts.empty());
		if (plan.eligible)
			plan.structural_hash = ComputeMicroPlanHash(plan);
		return std::move(plan);
	}
};

}  // namespace detail

/* Lower a standalone Filter (is_select=true) or Projection (is_select=false) ExprProgram. */
inline LoweredExprJitPlan
LowerExprProgramForJit(const ExprProgram &program, bool is_select)
{
	detail::LoweringBuilder builder;
	const bool ok = is_select
		? builder.EmitFilterProgram(program)
		: builder.EmitProjectionProgram(program);
	if (!ok)
		return LoweredExprJitPlan{};
	return builder.Finalize(/*compact_output=*/false);
}

/* Lower an adjacent Filter -> Projection pair into a single fused register-resident kernel. */
inline LoweredExprJitPlan
LowerFusedFilterProjForJit(const ExprProgram &filter_program,
						   const ExprProgram &proj_program,
						   bool compact_output = false)
{
	detail::LoweringBuilder builder;
	if (!builder.EmitFilterProgram(filter_program))
		return LoweredExprJitPlan{};
	if (!builder.EmitProjectionProgram(proj_program))
		return LoweredExprJitPlan{};
	return builder.Finalize(compact_output);
}

}  // namespace yaap::core::jit
