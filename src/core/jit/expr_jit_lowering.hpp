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

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace yaap::core::jit {

struct JitOutputSlotDesc {
	uint16_t     chunk_slot = 0;
	uint16_t     src_reg = 0;
	PhysicalType ptype = PhysicalType::INVALID;
	bool         is_decimal = false;
};

struct LoweredExprJitPlan {
	bool                          eligible = false;
	bool                          compact_output = false;
	bool                          has_filter = false;
	bool                          uses_decimal = false;
	bool                          may_produce_null = false;
	uint16_t                      num_regs = 0;
	uint64_t                      structural_hash = 0;
	std::vector<uint16_t>         in_chunk_slots;
	std::vector<uint32_t>         used_param_indices;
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

inline uint32_t
TrimTrailingSpacesConstLen(const char *p, uint32_t len) noexcept
{
	while (len > 0 && p[len - 1] == ' ')
		--len;
	return len;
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
	I16 = 4,
};

inline bool
LogicalTypeToRegKind(const LogicalType &lt, RegKind &out_kind, bool &is_decimal) noexcept
{
	is_decimal = (lt.id == LogicalTypeId::DECIMAL);
	const PhysicalType pt = CanonicalBankType(lt.StoragePhysicalType());
	switch (pt)
	{
		case PhysicalType::INT8:    out_kind = RegKind::U8;  return true;
		case PhysicalType::INT16:   out_kind = RegKind::I16; return true;
		case PhysicalType::INT32:   out_kind = RegKind::I32; return true;
		case PhysicalType::INT64:   out_kind = RegKind::I64; return true;
		case PhysicalType::FLOAT64: out_kind = RegKind::F64; return true;
		default:                    return false;
	}
}

struct MaskLoweringFrame {
	bool                                   is_bool_mask = false;
	bool                                   is_or = false;
	uint16_t                               out_slot = 0;
	uint16_t                               out_reg = 0;
	RegKind                                out_kind = RegKind::I64;
	int32_t                                pending_then_jump_pc = -1;
	std::vector<uint32_t>                  end_jump_pcs;
	std::unordered_map<uint16_t, uint16_t> saved_slot_to_reg;
	std::unordered_map<uint16_t, RegKind>  saved_slot_to_kind;
	std::unordered_map<uint16_t, std::string_view> saved_const_strs;
};

struct LoweringBuilder {
	LoweredExprJitPlan plan;
	std::unordered_map<uint16_t, uint16_t> chunk_slot_to_in_idx;
	std::unordered_map<uint16_t, uint16_t> slot_to_reg;
	std::unordered_map<uint16_t, RegKind>  slot_to_kind;
	std::unordered_map<uint16_t, std::string_view> const_str_slots;
	std::vector<MaskLoweringFrame> mask_stack;
	uint16_t next_reg = 0;

	uint16_t AllocReg() noexcept
	{
		return next_reg++;
	}

	uint16_t EnsureInputChunkCol(uint16_t chunk_slot)
	{
		auto cit = chunk_slot_to_in_idx.find(chunk_slot);
		if (cit != chunk_slot_to_in_idx.end())
			return cit->second;
		const uint16_t in_idx = static_cast<uint16_t>(plan.in_chunk_slots.size());
		chunk_slot_to_in_idx.emplace(chunk_slot, in_idx);
		plan.in_chunk_slots.push_back(chunk_slot);
		return in_idx;
	}

	void NoteUsedParam(uint32_t param_idx)
	{
		if (std::find(plan.used_param_indices.begin(),
					  plan.used_param_indices.end(),
					  param_idx) == plan.used_param_indices.end())
		{
			plan.used_param_indices.push_back(param_idx);
		}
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

		const uint16_t in_idx = EnsureInputChunkCol(op.slot);
		const uint16_t reg = AllocReg();
		YaapMicroInstABI inst{};
		switch (out_kind)
		{
			case RegKind::I16: inst.op = YAAP_MICRO_LOAD_COL_I16; break;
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

	static void PackInlineStringConst12(std::string_view sv,
										YaapMicroInstABI &mi) noexcept
	{
		uint8_t buf[12]{};
		if (!sv.empty())
			std::memcpy(buf, sv.data(), sv.size());
		uint32_t pref32 = 0;
		int64_t tail64 = 0;
		std::memcpy(&pref32, buf, 4);
		std::memcpy(&tail64, buf + 4, 8);
		mi.src0_reg = static_cast<uint16_t>(pref32 & 0xFFFFu);
		mi.src1_reg = static_cast<uint16_t>((pref32 >> 16) & 0xFFFFu);
		mi.imm_i64 = tail64;
	}

	bool LowerStep(const ExprProgram &program, const SerializedExprStep &step)
	{
		/* 1. Constant byte literal slot tracking (used by inline German-String predicates) */
		if (step.kind == StepKind::CONST_BYTES)
		{
			const auto cb = program.ConstBytesView();
			if (step.const_len > 0 &&
				static_cast<size_t>(step.const_offset) + step.const_len > cb.size())
				return false;
			const char *ptr = (step.const_len > 0) ? (cb.data() + step.const_offset) : "";
			const_str_slots[step.out.slot] = std::string_view(ptr, step.const_len);
			slot_to_reg.erase(step.out.slot);
			slot_to_kind.erase(step.out.slot);
			return true;
		}

		/* 2. Structured per-row control-flow steps (CASE WHEN / COALESCE / short-circuit AND/OR) */
		switch (step.kind)
		{
			case StepKind::MASK_CASE_BEGIN:
			{
				RegKind ok = RegKind::I64;
				bool is_dec = false;
				if (!LogicalTypeToRegKind(step.out.type, ok, is_dec))
					return false;
				if (is_dec)
					plan.uses_decimal = true;
				const uint16_t out_r = AllocReg();
				YaapMicroInstABI init_null{};
				init_null.op = YAAP_MICRO_CONST_NULL;
				init_null.dst_reg = out_r;
				plan.insts.push_back(init_null);

				MaskLoweringFrame frame;
				frame.is_bool_mask = false;
				frame.out_slot = step.out.slot;
				frame.out_reg = out_r;
				frame.out_kind = ok;
				mask_stack.push_back(std::move(frame));

				slot_to_reg[step.out.slot] = out_r;
				slot_to_kind[step.out.slot] = ok;
				const_str_slots.erase(step.out.slot);
				return true;
			}
			case StepKind::MASK_CASE_THEN:
			{
				if (mask_stack.empty() || mask_stack.back().is_bool_mask ||
					mask_stack.back().pending_then_jump_pc >= 0 || step.n_args < 1)
					return false;
				uint16_t cond_r = 0;
				RegKind cond_k = RegKind::U8;
				if (!ResolveInputSlot(program.GetArg(step, 0), cond_r, cond_k))
					return false;
				auto &frame = mask_stack.back();
				frame.pending_then_jump_pc = static_cast<int32_t>(plan.insts.size());

				YaapMicroInstABI jmp{};
				jmp.op = YAAP_MICRO_JUMP_IF_NOT_TRUE;
				jmp.src0_reg = cond_r;
				jmp.imm_u32 = 0; /* Patched at MASK_CASE_COMMIT_BRANCH */
				plan.insts.push_back(jmp);

				frame.saved_slot_to_reg = slot_to_reg;
				frame.saved_slot_to_kind = slot_to_kind;
				frame.saved_const_strs = const_str_slots;
				return true;
			}
			case StepKind::MASK_CASE_COMMIT_BRANCH:
			{
				if (mask_stack.empty() || mask_stack.back().is_bool_mask ||
					mask_stack.back().pending_then_jump_pc < 0 || step.n_args < 1)
					return false;
				uint16_t val_r = 0;
				RegKind val_k = RegKind::I64;
				if (!ResolveInputSlot(program.GetArg(step, 0), val_r, val_k))
					return false;
				auto &frame = mask_stack.back();
				if (val_k != frame.out_kind)
					return false;

				YaapMicroInstABI cp{};
				cp.op = YAAP_MICRO_COPY_REG;
				cp.dst_reg = frame.out_reg;
				cp.src0_reg = val_r;
				plan.insts.push_back(cp);

				const uint32_t end_jmp_pc = static_cast<uint32_t>(plan.insts.size());
				YaapMicroInstABI jmp{};
				jmp.op = YAAP_MICRO_JUMP;
				jmp.imm_u32 = 0; /* Patched at MASK_CASE_END */
				plan.insts.push_back(jmp);
				frame.end_jump_pcs.push_back(end_jmp_pc);

				plan.insts[static_cast<size_t>(frame.pending_then_jump_pc)].imm_u32 =
					static_cast<uint32_t>(plan.insts.size());
				frame.pending_then_jump_pc = -1;

				slot_to_reg = std::move(frame.saved_slot_to_reg);
				slot_to_kind = std::move(frame.saved_slot_to_kind);
				const_str_slots = std::move(frame.saved_const_strs);
				slot_to_reg[frame.out_slot] = frame.out_reg;
				slot_to_kind[frame.out_slot] = frame.out_kind;
				return true;
			}
			case StepKind::MASK_COALESCE_COMMIT:
			{
				if (mask_stack.empty() || mask_stack.back().is_bool_mask ||
					mask_stack.back().pending_then_jump_pc >= 0 || step.n_args < 1)
					return false;
				uint16_t cand_r = 0;
				RegKind cand_k = RegKind::I64;
				if (!ResolveInputSlot(program.GetArg(step, 0), cand_r, cand_k))
					return false;
				auto &frame = mask_stack.back();
				if (cand_k != frame.out_kind)
					return false;

				YaapMicroInstABI cp{};
				cp.op = YAAP_MICRO_COPY_REG;
				cp.dst_reg = frame.out_reg;
				cp.src0_reg = cand_r;
				plan.insts.push_back(cp);

				const uint32_t end_jmp_pc = static_cast<uint32_t>(plan.insts.size());
				YaapMicroInstABI jmp{};
				jmp.op = YAAP_MICRO_JUMP_IF_VALID;
				jmp.src0_reg = frame.out_reg;
				jmp.imm_u32 = 0; /* Patched at MASK_CASE_END */
				plan.insts.push_back(jmp);
				frame.end_jump_pcs.push_back(end_jmp_pc);

				slot_to_reg[frame.out_slot] = frame.out_reg;
				slot_to_kind[frame.out_slot] = frame.out_kind;
				return true;
			}
			case StepKind::MASK_BOOL_BEGIN:
			{
				const bool is_or = (step.imm_u64 != 0);
				const uint16_t out_r = AllocReg();
				YaapMicroInstABI init_b{};
				init_b.op = YAAP_MICRO_CONST_U8;
				init_b.dst_reg = out_r;
				init_b.imm_i64 = is_or ? 0 : 1;
				plan.insts.push_back(init_b);

				MaskLoweringFrame frame;
				frame.is_bool_mask = true;
				frame.is_or = is_or;
				frame.out_slot = step.out.slot;
				frame.out_reg = out_r;
				frame.out_kind = RegKind::U8;
				mask_stack.push_back(std::move(frame));

				slot_to_reg[step.out.slot] = out_r;
				slot_to_kind[step.out.slot] = RegKind::U8;
				const_str_slots.erase(step.out.slot);
				return true;
			}
			case StepKind::MASK_BOOL_STEP:
			{
				if (mask_stack.empty() || !mask_stack.back().is_bool_mask || step.n_args < 1)
					return false;
				uint16_t cand_r = 0;
				RegKind cand_k = RegKind::U8;
				if (!ResolveInputSlot(program.GetArg(step, 0), cand_r, cand_k))
					return false;
				auto &frame = mask_stack.back();

				const uint32_t end_jmp_pc = static_cast<uint32_t>(plan.insts.size());
				YaapMicroInstABI bstep{};
				bstep.op = YAAP_MICRO_JUMP_IF_BOOL_DONE;
				bstep.flags = frame.is_or ? 1u : 0u;
				bstep.dst_reg = frame.out_reg;
				bstep.src0_reg = cand_r;
				bstep.imm_u32 = 0; /* Patched at MASK_CASE_END */
				plan.insts.push_back(bstep);
				frame.end_jump_pcs.push_back(end_jmp_pc);

				slot_to_reg[frame.out_slot] = frame.out_reg;
				slot_to_kind[frame.out_slot] = RegKind::U8;
				return true;
			}
			case StepKind::MASK_CASE_END:
			{
				if (mask_stack.empty() || mask_stack.back().pending_then_jump_pc >= 0)
					return false;
				MaskLoweringFrame frame = std::move(mask_stack.back());
				mask_stack.pop_back();
				const uint32_t target_pc = static_cast<uint32_t>(plan.insts.size());
				for (uint32_t jpc : frame.end_jump_pcs)
					plan.insts[jpc].imm_u32 = target_pc;
				slot_to_reg[frame.out_slot] = frame.out_reg;
				slot_to_kind[frame.out_slot] = frame.out_kind;
				const_str_slots.erase(frame.out_slot);
				return true;
			}
			default:
				break;
		}

		/* 3. Standard scalar & inline German-String steps */
		RegKind out_kind = RegKind::I64;
		bool out_is_dec = false;
		if (!LogicalTypeToRegKind(step.out.type, out_kind, out_is_dec))
			return false;
		if (out_is_dec)
			plan.uses_decimal = true;

		/* Inside a CASE ELSE branch, COPY_SLOT writes directly into frame.out_slot */
		const bool writes_active_case_out =
			(!mask_stack.empty() &&
			 !mask_stack.back().is_bool_mask &&
			 step.kind == StepKind::COPY_SLOT &&
			 step.out.slot == mask_stack.back().out_slot);
		if (writes_active_case_out && out_kind != mask_stack.back().out_kind)
			return false;

		const uint16_t dst = writes_active_case_out ? mask_stack.back().out_reg : AllocReg();
		YaapMicroInstABI mi{};
		mi.dst_reg = dst;

		switch (step.kind)
		{
			case StepKind::CONST_UINT8:
				mi.op = YAAP_MICRO_CONST_U8;
				mi.imm_i64 = static_cast<int64_t>(step.imm_u64 & 0xFFu);
				break;
			case StepKind::CONST_INT16:
				mi.op = YAAP_MICRO_CONST_I16;
				mi.imm_i64 = static_cast<int64_t>(static_cast<int16_t>(step.imm_u64));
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
					case RegKind::I16: mi.op = YAAP_MICRO_LOAD_PARAM_I16; break;
					case RegKind::I32: mi.op = YAAP_MICRO_LOAD_PARAM_I32; break;
					case RegKind::I64: mi.op = YAAP_MICRO_LOAD_PARAM_I64; break;
					case RegKind::F64: mi.op = YAAP_MICRO_LOAD_PARAM_F64; break;
					case RegKind::U8:  mi.op = YAAP_MICRO_LOAD_PARAM_U8;  break;
				}
				mi.imm_u32 = param_idx;
				NoteUsedParam(param_idx);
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
				if (src_kind != out_kind)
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

				/* Inline 100% PIC German-String predicates against <= 12B constants */
				if (fb.native_kernel_id == NativeKernelId::kStrPrefixLike)
				{
					if (step.n_args < 2)
						return false;
					const StepOperand &str_op = program.GetArg(step, 0);
					const StepOperand &pat_op = program.GetArg(step, 1);
					if (IsExprScratchSlot(str_op.slot) ||
						CanonicalBankType(str_op.BankType()) != PhysicalType::STRING)
						return false;
					auto pit = const_str_slots.find(pat_op.slot);
					if (pit == const_str_slots.end() || pit->second.size() > 12)
						return false;
					mi.op = YAAP_MICRO_STR_PREFIX_CONST12;
					mi.flags = static_cast<uint8_t>(pit->second.size());
					mi.imm_u32 = EnsureInputChunkCol(str_op.slot);
					PackInlineStringConst12(pit->second, mi);
					break;
				}
				if (fb.native_kernel_id == NativeKernelId::kCmpStrEqNe)
				{
					if (step.n_args < 2)
						return false;
					const CmpKind ck = step.bind_data.AsCmpKind();
					if (ck != CmpKind::EQ && ck != CmpKind::NE)
						return false;
					const StepOperand &a0 = program.GetArg(step, 0);
					const StepOperand &a1 = program.GetArg(step, 1);
					auto it0 = const_str_slots.find(a0.slot);
					auto it1 = const_str_slots.find(a1.slot);
					if ((it0 != const_str_slots.end()) == (it1 != const_str_slots.end()))
						return false;
					const bool cst_on_0 = (it0 != const_str_slots.end());
					const StepOperand &col_op = cst_on_0 ? a1 : a0;
					const StepOperand &cst_op = cst_on_0 ? a0 : a1;
					std::string_view sv = cst_on_0 ? it0->second : it1->second;
					if (IsExprScratchSlot(col_op.slot) ||
						CanonicalBankType(col_op.BankType()) != PhysicalType::STRING)
						return false;
					const bool col_trim = col_op.type.TrimsTrailingSpaces();
					const bool cst_trim = cst_op.type.TrimsTrailingSpaces();
					if (cst_trim && !sv.empty())
						sv = sv.substr(0, TrimTrailingSpacesConstLen(sv.data(), static_cast<uint32_t>(sv.size())));
					if (col_trim && !sv.empty() && sv.back() == ' ')
						return false;
					if (sv.size() > 12)
						return false;
					mi.op = col_trim ? YAAP_MICRO_STR_EQ_TRIM_CONST12 : YAAP_MICRO_STR_EQ_CONST12;
					mi.flags = static_cast<uint8_t>((ck == CmpKind::NE ? 0x80u : 0u) | static_cast<uint8_t>(sv.size()));
					mi.imm_u32 = EnsureInputChunkCol(col_op.slot);
					PackInlineStringConst12(sv, mi);
					break;
				}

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
					case NativeKernelId::kAddI16Checked:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_ADD_CHECKED_I16; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kSubI16Checked:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_SUB_CHECKED_I16; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kMulI16Checked:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_MUL_CHECKED_I16; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
					case NativeKernelId::kDivI16Checked:
						if (!get_arg2(r0, k0, r1, k1)) return false;
						mi.op = YAAP_MICRO_DIV_CHECKED_I16; mi.src0_reg = r0; mi.src1_reg = r1;
						break;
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
					case NativeKernelId::kNegI32Checked:
						if (!get_arg1(r0, k0)) return false;
						mi.op = YAAP_MICRO_NEG_CHECKED_I32; mi.src0_reg = r0;
						break;
					case NativeKernelId::kNegI64Checked:
					case NativeKernelId::kNegDec:
						if (!get_arg1(r0, k0) || k0 != RegKind::I64 || out_kind != RegKind::I64) return false;
						if (fb.native_kernel_id == NativeKernelId::kNegDec) plan.uses_decimal = true;
						mi.op = YAAP_MICRO_NEG_CHECKED_I64; mi.src0_reg = r0;
						break;
					case NativeKernelId::kNegF64:
						if (!get_arg1(r0, k0) || k0 != RegKind::F64) return false;
						mi.op = YAAP_MICRO_NEG_F64; mi.src0_reg = r0;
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
					case NativeKernelId::kCmpI16:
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
						else if (fb.native_kernel_id == NativeKernelId::kCmpI16)
							mi.op = YAAP_MICRO_CMP_I16;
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
					case NativeKernelId::kIsFalse:
						if (!get_arg1(r0, k0)) return false;
						mi.op = YAAP_MICRO_IS_FALSE; mi.src0_reg = r0;
						break;
					case NativeKernelId::kIsNotFalse:
						if (!get_arg1(r0, k0)) return false;
						mi.op = YAAP_MICRO_IS_NOT_FALSE; mi.src0_reg = r0;
						break;
					case NativeKernelId::kCastIntToInt:
						if (!get_arg1(r0, k0)) return false;
						if ((k0 == RegKind::I16 || k0 == RegKind::I32) && out_kind == RegKind::I64)
							mi.op = YAAP_MICRO_CAST_I32_TO_I64; /* already sign-extended in i64 reg */
						else if (k0 == RegKind::I16 && out_kind == RegKind::I32)
							mi.op = YAAP_MICRO_COPY_REG;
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
						if (k0 == RegKind::I16 || k0 == RegKind::I32) mi.op = YAAP_MICRO_CAST_I32_TO_F64;
						else if (k0 == RegKind::I64) mi.op = YAAP_MICRO_CAST_I64_TO_F64;
						else return false;
						mi.src0_reg = r0;
						break;
					case NativeKernelId::kCastDecToDec:
					case NativeKernelId::kCastIntToDec:
					{
						if (!get_arg1(r0, k0) || out_kind != RegKind::I64) return false;
						if (k0 != RegKind::I16 && k0 != RegKind::I32 && k0 != RegKind::I64) return false;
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
		const_str_slots.erase(step.out.slot);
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
			if (!mask_stack.empty())
				return false;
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

	bool EmitProjectionProgram(const ExprProgram &prog, bool emit_col_stores = true)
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
			if (!mask_stack.empty())
				return false;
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
				it->second,
				CanonicalBankType(last_st.out.type.StoragePhysicalType()),
				is_dec
			});

			if (emit_col_stores)
			{
				YaapMicroInstABI st{};
				switch (rk)
				{
					case RegKind::I16: st.op = YAAP_MICRO_STORE_COL_I16; break;
					case RegKind::I32: st.op = YAAP_MICRO_STORE_COL_I32; break;
					case RegKind::I64: st.op = YAAP_MICRO_STORE_COL_I64; break;
					case RegKind::F64: st.op = YAAP_MICRO_STORE_COL_F64; break;
					case RegKind::U8:  st.op = YAAP_MICRO_STORE_COL_U8;  break;
				}
				st.src0_reg = it->second;
				st.imm_u32 = out_idx;
				plan.insts.push_back(st);
			}
		}
		return true;
	}

	LoweredExprJitPlan Finalize(bool compact_output)
	{
		if (!mask_stack.empty())
			return LoweredExprJitPlan{};
		plan.compact_output = compact_output;
		plan.num_regs = next_reg;
		plan.may_produce_null = false;
		for (const YaapMicroInstABI &inst : plan.insts)
		{
			if (inst.op == YAAP_MICRO_CONST_NULL)
			{
				plan.may_produce_null = true;
				break;
			}
		}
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

/* Step 2: Lower [Filter?] -> [Projection?] prefix for cross-operator Pre-Agg fusion.
 * Records projected output_slot -> SSA src_reg mappings in plan.out_slots while
 * optionally omitting STORE_COL_* instructions when no DataChunk writeback is needed. */
inline LoweredExprJitPlan
LowerFusedPreAggPrefixForJit(const ExprProgram *filter_program,
							 const ExprProgram *proj_program,
							 bool emit_proj_col_stores)
{
	const bool has_flt = (filter_program != nullptr && !filter_program->Empty());
	const bool has_prj = (proj_program != nullptr && !proj_program->Empty());
	if (!has_flt && !has_prj)
		return LoweredExprJitPlan{};
	detail::LoweringBuilder builder;
	if (has_flt && !builder.EmitFilterProgram(*filter_program))
		return LoweredExprJitPlan{};
	if (has_prj && !builder.EmitProjectionProgram(*proj_program, emit_proj_col_stores))
		return LoweredExprJitPlan{};
	return builder.Finalize(/*compact_output=*/false);
}

}  // namespace yaap::core::jit
