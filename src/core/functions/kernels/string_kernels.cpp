#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"

#include <algorithm>
#include <cstring>
#include <string>

namespace yaap::core::kernels {

namespace {

inline unsigned char
FoldAsciiLower(unsigned char c) noexcept
{
	return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

inline uint32_t
Utf8CharLen(unsigned char lead) noexcept
{
	if (lead < 0x80u)
		return 1;
	if ((lead & 0xE0u) == 0xC0u)
		return 2;
	if ((lead & 0xF0u) == 0xE0u)
		return 3;
	if ((lead & 0xF8u) == 0xF0u)
		return 4;
	return 1;
}

inline int64_t
CountUtf8Codepoints(const char *ptr, uint32_t len) noexcept
{
	uint32_t pos = 0;
	int64_t chars = 0;
	while (pos < len)
	{
		pos = std::min<uint32_t>(len, pos + Utf8CharLen(static_cast<unsigned char>(ptr[pos])));
		++chars;
	}
	return chars;
}

bool
MatchSqlLikePattern(const char *str, uint32_t str_len,
					const char *pat, uint32_t pat_len,
					bool case_insensitive) noexcept
{
	if (str == nullptr) str = "";
	if (pat == nullptr) pat = "";
	uint32_t si = 0;
	uint32_t pi = 0;
	uint32_t star_pi = UINT32_MAX;
	uint32_t star_si = 0;

	while (si < str_len)
	{
		if (pi < pat_len && pat[pi] == '%')
		{
			while (pi < pat_len && pat[pi] == '%')
				++pi;
			star_pi = pi;
			star_si = si;
			continue;
		}
		if (pi < pat_len && pat[pi] == '_')
		{
			++pi;
			si = std::min<uint32_t>(str_len, si + Utf8CharLen(static_cast<unsigned char>(str[si])));
			continue;
		}
		if (pi < pat_len)
		{
			uint32_t next_pi = pi;
			if (pat[next_pi] == '\\' && next_pi + 1 < pat_len)
				++next_pi;
			unsigned char sc = static_cast<unsigned char>(str[si]);
			unsigned char pc = static_cast<unsigned char>(pat[next_pi]);
			if (case_insensitive)
			{
				sc = FoldAsciiLower(sc);
				pc = FoldAsciiLower(pc);
			}
			if (sc == pc)
			{
				++si;
				pi = next_pi + 1;
				continue;
			}
		}
		if (star_pi != UINT32_MAX)
		{
			pi = star_pi;
			++star_si;
			si = star_si;
			continue;
		}
		return false;
	}
	while (pi < pat_len && pat[pi] == '%')
		++pi;
	return pi == pat_len;
}

class LikeKernel final : public NativeScalarFunction {
public:
	LikeKernel(NativeKernelId id, bool negate, bool case_insensitive)
		: NativeScalarFunction(id, FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}),
		  negate_(negate), case_insensitive_(case_insensitive) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &str_op = program.GetArg(step, 0);
		const StepOperand &pat_op = program.GetArg(step, 1);
		const bool s_const = arena.IsConstant(str_op.slot);
		const bool p_const = arena.IsConstant(pat_op.slot);

		if (ctx.active_rows_override == nullptr && s_const && p_const)
		{
			if (arena.ConstantIsNull(str_op.slot) || arena.ConstantIsNull(pat_op.slot))
			{
				EmitBoolConstant(arena, step.out, false, true);
				return;
			}
			const EvalStringRef sr = arena.ConstantString(str_op.slot);
			const EvalStringRef pr = arena.ConstantString(pat_op.slot);
			const bool m = MatchSqlLikePattern(
				batch.GetStringPtr(sr), sr.len,
				batch.GetStringPtr(pr), pr.len,
				case_insensitive_);
			EmitBoolConstant(arena, step.out, negate_ ? !m : m, false);
			return;
		}
		if (ctx.active_rows_override == nullptr &&
			((s_const && arena.ConstantIsNull(str_op.slot)) ||
			 (p_const && arena.ConstantIsNull(pat_op.slot))))
		{
			EmitBoolConstant(arena, step.out, false, true);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (step.out.bank == BatchVectorBank::INT64)
			arena.ClearWide128(step.out.slot);
		if (!s_const) EnsureMaterializedFlat(arena, str_op);
		if (!p_const) EnsureMaterializedFlat(arena, pat_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *s_nulls = s_const ? nullptr : arena.EnsureNullsSlot(str_op.slot);
		const uint8_t *p_nulls = p_const ? nullptr : arena.EnsureNullsSlot(pat_op.slot);
		const EvalStringRef *s_col = s_const ? nullptr : arena.EnsureStringSlot(str_op.slot);
		const EvalStringRef *p_col = p_const ? nullptr : arena.EnsureStringSlot(pat_op.slot);

		const EvalStringRef p_cref = p_const ? arena.ConstantString(pat_op.slot) : EvalStringRef{};
		const char *p_cptr = p_const ? batch.GetStringPtr(p_cref) : nullptr;
		const EvalStringRef s_cref = s_const ? arena.ConstantString(str_op.slot) : EvalStringRef{};
		const char *s_cptr = s_const ? batch.GetStringPtr(s_cref) : nullptr;

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((!s_const && s_nulls[row] != 0) || (!p_const && p_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const EvalStringRef &sr = s_const ? s_cref : s_col[row];
			const char *sp = s_const ? s_cptr : batch.GetStringPtr(sr);
			const EvalStringRef &pr = p_const ? p_cref : p_col[row];
			const char *pp = p_const ? p_cptr : batch.GetStringPtr(pr);
			const bool m = MatchSqlLikePattern(sp ? sp : "", sr.len, pp ? pp : "", pr.len, case_insensitive_);
			WriteOutBool(arena, step.out, row, negate_ ? !m : m);
			out_nulls[row] = 0;
		});
	}

private:
	bool negate_;
	bool case_insensitive_;
};

class PrefixLikeKernel final : public NativeScalarFunction {
public:
	PrefixLikeKernel()
		: NativeScalarFunction(NativeKernelId::kStrPrefixLike,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &str_op = program.GetArg(step, 0);
		const StepOperand &pref_op = program.GetArg(step, 1);
		const bool s_const = arena.IsConstant(str_op.slot);
		const bool p_const = arena.IsConstant(pref_op.slot);

		if (ctx.active_rows_override == nullptr && s_const && p_const)
		{
			if (arena.ConstantIsNull(str_op.slot) || arena.ConstantIsNull(pref_op.slot))
			{
				EmitBoolConstant(arena, step.out, false, true);
				return;
			}
			const EvalStringRef sr = arena.ConstantString(str_op.slot);
			const EvalStringRef pr = arena.ConstantString(pref_op.slot);
			bool match = sr.len >= pr.len;
			if (match && pr.len > 0)
				match = std::memcmp(batch.GetStringPtr(sr), batch.GetStringPtr(pr), pr.len) == 0;
			EmitBoolConstant(arena, step.out, match, false);
			return;
		}
		arena.ClearConstant(step.out.slot);
		if (step.out.bank == BatchVectorBank::INT64)
			arena.ClearWide128(step.out.slot);
		if (!s_const) EnsureMaterializedFlat(arena, str_op);
		if (!p_const) EnsureMaterializedFlat(arena, pref_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *s_nulls = s_const ? nullptr : arena.EnsureNullsSlot(str_op.slot);
		const EvalStringRef *s_col = s_const ? nullptr : arena.EnsureStringSlot(str_op.slot);
		const EvalStringRef pref = p_const ? arena.ConstantString(pref_op.slot) : EvalStringRef{};
		const char *pref_ptr = p_const ? batch.GetStringPtr(pref) : nullptr;
		const bool prefix_inline = p_const && pref.len <= 8;

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((s_const && arena.ConstantIsNull(str_op.slot)) ||
				(p_const && arena.ConstantIsNull(pref_op.slot)) ||
				(!s_const && s_nulls[row] != 0) ||
				(!p_const && arena.EnsureNullsSlot(pref_op.slot)[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const EvalStringRef sr = s_const ? arena.ConstantString(str_op.slot) : s_col[row];
			const EvalStringRef pr = p_const ? pref : arena.EnsureStringSlot(pref_op.slot)[row];
			bool match = sr.len >= pr.len;
			if (match && pr.len > 0)
			{
				if (prefix_inline && p_const)
				{
					match = std::memcmp(&sr.prefix, &pr.prefix, pr.len) == 0;
				}
				else
				{
					const char *sp = batch.GetStringPtr(sr);
					const char *pp = p_const ? pref_ptr : batch.GetStringPtr(pr);
					match = (sp != nullptr && pp != nullptr && std::memcmp(sp, pp, pr.len) == 0);
				}
			}
			WriteOutBool(arena, step.out, row, match);
			out_nulls[row] = 0;
		});
	}
};

class PrefixSliceKernel final : public NativeScalarFunction {
public:
	PrefixSliceKernel()
		: NativeScalarFunction(NativeKernelId::kStrPrefixSlice,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &str_op = program.GetArg(step, 0);
		const StepOperand &len_op = program.GetArg(step, 1);
		const bool s_const = arena.IsConstant(str_op.slot);
		const bool l_const = arena.IsConstant(len_op.slot);

		if (ctx.active_rows_override == nullptr && s_const && l_const)
		{
			if (arena.ConstantIsNull(str_op.slot) || arena.ConstantIsNull(len_op.slot))
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			const EvalStringRef sr = arena.ConstantString(str_op.slot);
			const int64_t take = std::max<int64_t>(0, ReadIntFromOperandRow(arena, len_op, 0));
			const uint32_t out_len = std::min<uint32_t>(sr.len, static_cast<uint32_t>(take));
			arena.SetStringConstant(step.out.slot, batch.GetStringPtr(sr), out_len, false);
			return;
		}
		arena.ClearConstant(step.out.slot);
		if (!s_const) EnsureMaterializedFlat(arena, str_op);
		if (!l_const) EnsureMaterializedFlat(arena, len_op);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		EvalStringRef *out_col = arena.EnsureStringSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((s_const && arena.ConstantIsNull(str_op.slot)) ||
				(l_const && arena.ConstantIsNull(len_op.slot)) ||
				(!s_const && arena.EnsureNullsSlot(str_op.slot)[row] != 0) ||
				(!l_const && arena.EnsureNullsSlot(len_op.slot)[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const EvalStringRef sr = s_const ? arena.ConstantString(str_op.slot) : arena.EnsureStringSlot(str_op.slot)[row];
			const int64_t take = std::max<int64_t>(0, ReadIntFromOperandRow(arena, len_op, row));
			const uint32_t out_len = std::min<uint32_t>(sr.len, static_cast<uint32_t>(take));
			const char *sp = batch.GetStringPtr(sr);
			out_col[row] = arena.StoreStringBytes(sp, out_len);
			out_nulls[row] = 0;
		});
	}
};

class SubstringKernel final : public NativeScalarFunction {
public:
	SubstringKernel()
		: NativeScalarFunction(NativeKernelId::kStrSubstring,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &str_op = program.GetArg(step, 0);
		const StepOperand &start_op = program.GetArg(step, 1);
		const bool has_len = step.n_args >= 3;
		const StepOperand *len_op = has_len ? &program.GetArg(step, 2) : nullptr;

		auto eval_sub = [&](const EvalStringRef &sr, int64_t raw_start, int64_t raw_len) -> EvalStringRef {
			if (has_len && raw_len < 0)
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "negative substring length not allowed");
			const char *ptr = batch.GetStringPtr(sr);
			int64_t start0 = raw_start - 1;
			int64_t take = has_len ? raw_len : -1;
			if (start0 < 0)
			{
				if (has_len)
					take += start0;
				start0 = 0;
			}
			if ((has_len && take <= 0) || sr.len == 0)
				return EvalStringRef{0, 0, 0};

			uint32_t byte_pos = 0;
			int64_t char_idx = 0;
			while (byte_pos < sr.len && char_idx < start0)
			{
				byte_pos = std::min<uint32_t>(sr.len, byte_pos + Utf8CharLen(static_cast<unsigned char>(ptr[byte_pos])));
				++char_idx;
			}
			const uint32_t start_byte = byte_pos;
			uint32_t end_byte = sr.len;
			if (has_len)
			{
				int64_t taken = 0;
				while (byte_pos < sr.len && taken < take)
				{
					byte_pos = std::min<uint32_t>(sr.len, byte_pos + Utf8CharLen(static_cast<unsigned char>(ptr[byte_pos])));
					++taken;
				}
				end_byte = byte_pos;
			}
			const uint32_t sub_len = (end_byte > start_byte) ? (end_byte - start_byte) : 0;
			return sub_len == 0 ? EvalStringRef{0, 0, 0}
								: arena.StoreStringBytes(ptr + start_byte, sub_len);
		};

		const bool s_const = arena.IsConstant(str_op.slot);
		const bool st_const = arena.IsConstant(start_op.slot);
		const bool ln_const = !has_len || arena.IsConstant(len_op->slot);

		if (ctx.active_rows_override == nullptr && s_const && st_const && ln_const)
		{
			if (arena.ConstantIsNull(str_op.slot) || arena.ConstantIsNull(start_op.slot) ||
				(has_len && arena.ConstantIsNull(len_op->slot)))
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			const EvalStringRef res = eval_sub(
				arena.ConstantString(str_op.slot),
				ReadIntFromOperandRow(arena, start_op, 0),
				has_len ? ReadIntFromOperandRow(arena, *len_op, 0) : -1);
			arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!s_const) EnsureMaterializedFlat(arena, str_op);
		if (!st_const) EnsureMaterializedFlat(arena, start_op);
		if (has_len && !ln_const) EnsureMaterializedFlat(arena, *len_op);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		EvalStringRef *out_col = arena.EnsureStringSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((s_const && arena.ConstantIsNull(str_op.slot)) ||
				(st_const && arena.ConstantIsNull(start_op.slot)) ||
				(has_len && ln_const && arena.ConstantIsNull(len_op->slot)) ||
				(!s_const && arena.EnsureNullsSlot(str_op.slot)[row] != 0) ||
				(!st_const && arena.EnsureNullsSlot(start_op.slot)[row] != 0) ||
				(has_len && !ln_const && arena.EnsureNullsSlot(len_op->slot)[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const EvalStringRef sr = s_const ? arena.ConstantString(str_op.slot) : arena.EnsureStringSlot(str_op.slot)[row];
			const int64_t raw_start = ReadIntFromOperandRow(arena, start_op, row);
			const int64_t raw_len = has_len ? ReadIntFromOperandRow(arena, *len_op, row) : -1;
			out_col[row] = eval_sub(sr, raw_start, raw_len);
			out_nulls[row] = 0;
		});
	}
};

class StringLengthKernel final : public NativeScalarFunction {
public:
	explicit StringLengthKernel(bool byte_len_only)
		: NativeScalarFunction(byte_len_only ? NativeKernelId::kStrByteLen : NativeKernelId::kStrLength,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}),
		  byte_len_only_(byte_len_only) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		auto calc_len = [&](const EvalStringRef &ref) -> int64_t {
			if (ref.len == 0)
				return 0;
			const char *ptr = batch.GetStringPtr(ref);
			const uint32_t eff_len = in_op.type.TrimsTrailingSpaces()
				? TrimTrailingSpacesLen(ptr ? ptr : "", ref.len)
				: ref.len;
			if (byte_len_only_)
				return static_cast<int64_t>(eff_len);
			bool ascii = true;
			for (uint32_t i = 0; i < eff_len; ++i)
			{
				if (static_cast<unsigned char>(ptr[i]) >= 0x80u)
				{
					ascii = false;
					break;
				}
			}
			return ascii ? static_cast<int64_t>(eff_len) : CountUtf8Codepoints(ptr, eff_len);
		};

		if (ctx.active_rows_override == nullptr && arena.IsConstant(in_op.slot))
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				if (step.out.bank == BatchVectorBank::INT32)
					arena.SetInt32Constant(step.out.slot, 0, true);
				else
					arena.SetInt64Constant(step.out.slot, 0, true);
				return;
			}
			const int64_t len = calc_len(arena.ConstantString(in_op.slot));
			if (step.out.bank == BatchVectorBank::INT32)
				arena.SetInt32Constant(step.out.slot, static_cast<int32_t>(len), false);
			else
				arena.SetInt64Constant(step.out.slot, len, false);
			return;
		}
		arena.ClearConstant(step.out.slot);
		if (step.out.bank == BatchVectorBank::INT64)
			arena.ClearWide128(step.out.slot);
		EnsureMaterializedFlat(arena, in_op);
		const uint8_t *in_nulls = arena.EnsureNullsSlot(in_op.slot);
		const EvalStringRef *in_col = arena.EnsureStringSlot(in_op.slot);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in_nulls[row] != 0)
			{
				out_nulls[row] = 1;
				return;
			}
			const int64_t len = calc_len(in_col[row]);
			if (step.out.bank == BatchVectorBank::INT32)
				arena.EnsureInt32Slot(step.out.slot)[row] = static_cast<int32_t>(len);
			else
				arena.EnsureInt64Slot(step.out.slot)[row] = len;
			out_nulls[row] = 0;
		});
	}

private:
	bool byte_len_only_;
};

class TrimKernel final : public NativeScalarFunction {
public:
	TrimKernel(NativeKernelId id, uint8_t mode)
		: NativeScalarFunction(id, FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}),
		  mode_(mode) {}  /* 0 = both, 1 = left, 2 = right */

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &str_op = program.GetArg(step, 0);
		const bool has_chars = step.n_args >= 2;
		const StepOperand *chars_op = has_chars ? &program.GetArg(step, 1) : nullptr;
		const bool trim_left = (mode_ == 0 || mode_ == 1);
		const bool trim_right = (mode_ == 0 || mode_ == 2);

		auto eval_trim = [&](const EvalStringRef &sr, const char *chars_ptr, uint32_t chars_len) -> EvalStringRef {
			const char *ptr = batch.GetStringPtr(sr);
			uint32_t start = 0;
			uint32_t end = sr.len;
			if (chars_len == 1)
			{
				const char ch = chars_ptr[0];
				if (trim_left)
					while (start < end && ptr[start] == ch) ++start;
				if (trim_right)
					while (end > start && ptr[end - 1] == ch) --end;
			}
			else if (chars_len > 1)
			{
				if (trim_left)
					while (start < end && std::memchr(chars_ptr, static_cast<unsigned char>(ptr[start]), chars_len) != nullptr)
						++start;
				if (trim_right)
					while (end > start && std::memchr(chars_ptr, static_cast<unsigned char>(ptr[end - 1]), chars_len) != nullptr)
						--end;
			}
			const uint32_t new_len = end - start;
			return new_len == 0 ? EvalStringRef{0, 0, 0}
								: arena.StoreStringBytes(ptr + start, new_len);
		};

		const bool s_const = arena.IsConstant(str_op.slot);
		const bool c_const = !has_chars || arena.IsConstant(chars_op->slot);
		if (ctx.active_rows_override == nullptr && s_const && c_const)
		{
			if (arena.ConstantIsNull(str_op.slot) || (has_chars && arena.ConstantIsNull(chars_op->slot)))
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			const char *cptr = " ";
			uint32_t clen = 1;
			if (has_chars)
			{
				const EvalStringRef cr = arena.ConstantString(chars_op->slot);
				cptr = batch.GetStringPtr(cr);
				clen = cr.len;
			}
			const EvalStringRef res = eval_trim(arena.ConstantString(str_op.slot), cptr, clen);
			arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!s_const) EnsureMaterializedFlat(arena, str_op);
		if (has_chars && !c_const) EnsureMaterializedFlat(arena, *chars_op);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		EvalStringRef *out_col = arena.EnsureStringSlot(step.out.slot);

		const EvalStringRef c_cref = has_chars && c_const ? arena.ConstantString(chars_op->slot) : EvalStringRef{};
		const char *c_cptr = has_chars ? (c_const ? batch.GetStringPtr(c_cref) : nullptr) : " ";
		const uint32_t c_clen = has_chars ? (c_const ? c_cref.len : 0u) : 1u;

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((s_const && arena.ConstantIsNull(str_op.slot)) ||
				(has_chars && c_const && arena.ConstantIsNull(chars_op->slot)) ||
				(!s_const && arena.EnsureNullsSlot(str_op.slot)[row] != 0) ||
				(has_chars && !c_const && arena.EnsureNullsSlot(chars_op->slot)[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const EvalStringRef sr = s_const ? arena.ConstantString(str_op.slot) : arena.EnsureStringSlot(str_op.slot)[row];
			const char *cp = c_cptr;
			uint32_t cl = c_clen;
			if (has_chars && !c_const)
			{
				const EvalStringRef cr = arena.EnsureStringSlot(chars_op->slot)[row];
				cp = batch.GetStringPtr(cr);
				cl = cr.len;
			}
			out_col[row] = eval_trim(sr, cp ? cp : "", cl);
			out_nulls[row] = 0;
		});
	}

private:
	uint8_t mode_;
};

class ReplaceKernel final : public NativeScalarFunction {
public:
	ReplaceKernel()
		: NativeScalarFunction(NativeKernelId::kStrReplace,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &str_op = program.GetArg(step, 0);
		const StepOperand &from_op = program.GetArg(step, 1);
		const StepOperand &to_op = program.GetArg(step, 2);
		std::string buf;

		auto eval_repl = [&](const EvalStringRef &sr,
							 const char *from_ptr, uint32_t from_len,
							 const char *to_ptr, uint32_t to_len) -> EvalStringRef {
			if (from_len == 0 || sr.len < from_len)
				return sr;
			const char *ptr = batch.GetStringPtr(sr);
			buf.clear();
			uint32_t pos = 0;
			bool replaced = false;
			while (pos + from_len <= sr.len)
			{
				if (std::memcmp(ptr + pos, from_ptr, from_len) == 0)
				{
					if (to_len > 0)
						buf.append(to_ptr, to_len);
					pos += from_len;
					replaced = true;
				}
				else
				{
					buf.push_back(ptr[pos]);
					++pos;
				}
			}
			if (!replaced)
				return sr;
			if (pos < sr.len)
				buf.append(ptr + pos, sr.len - pos);
			return buf.empty() ? EvalStringRef{0, 0, 0}
							   : arena.StoreStringBytes(buf.data(), static_cast<uint32_t>(buf.size()));
		};

		const bool s_const = arena.IsConstant(str_op.slot);
		const bool f_const = arena.IsConstant(from_op.slot);
		const bool t_const = arena.IsConstant(to_op.slot);
		if (ctx.active_rows_override == nullptr && s_const && f_const && t_const)
		{
			if (arena.ConstantIsNull(str_op.slot) || arena.ConstantIsNull(from_op.slot) || arena.ConstantIsNull(to_op.slot))
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			const EvalStringRef fr = arena.ConstantString(from_op.slot);
			const EvalStringRef tr = arena.ConstantString(to_op.slot);
			const EvalStringRef res = eval_repl(
				arena.ConstantString(str_op.slot),
				batch.GetStringPtr(fr), fr.len,
				batch.GetStringPtr(tr), tr.len);
			arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!s_const) EnsureMaterializedFlat(arena, str_op);
		if (!f_const) EnsureMaterializedFlat(arena, from_op);
		if (!t_const) EnsureMaterializedFlat(arena, to_op);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		EvalStringRef *out_col = arena.EnsureStringSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((s_const && arena.ConstantIsNull(str_op.slot)) ||
				(f_const && arena.ConstantIsNull(from_op.slot)) ||
				(t_const && arena.ConstantIsNull(to_op.slot)) ||
				(!s_const && arena.EnsureNullsSlot(str_op.slot)[row] != 0) ||
				(!f_const && arena.EnsureNullsSlot(from_op.slot)[row] != 0) ||
				(!t_const && arena.EnsureNullsSlot(to_op.slot)[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const EvalStringRef sr = s_const ? arena.ConstantString(str_op.slot) : arena.EnsureStringSlot(str_op.slot)[row];
			const EvalStringRef fr = f_const ? arena.ConstantString(from_op.slot) : arena.EnsureStringSlot(from_op.slot)[row];
			const EvalStringRef tr = t_const ? arena.ConstantString(to_op.slot) : arena.EnsureStringSlot(to_op.slot)[row];
			out_col[row] = eval_repl(sr,
									 batch.GetStringPtr(fr), fr.len,
									 batch.GetStringPtr(tr), tr.len);
			out_nulls[row] = 0;
		});
	}
};

class CaseFoldAsciiKernel final : public NativeScalarFunction {
public:
	CaseFoldAsciiKernel(NativeKernelId id, bool to_lower)
		: NativeScalarFunction(id, FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}),
		  to_lower_(to_lower) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		std::string buf;

		auto fold = [&](const EvalStringRef &ref) -> EvalStringRef {
			if (ref.len == 0)
				return EvalStringRef{0, 0, 0};
			const char *ptr = batch.GetStringPtr(ref);
			buf.resize(ref.len);
			for (uint32_t i = 0; i < ref.len; ++i)
			{
				const unsigned char c = static_cast<unsigned char>(ptr[i]);
				buf[i] = static_cast<char>(to_lower_
					? ((c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c)
					: ((c >= 'a' && c <= 'z') ? (c - ('a' - 'A')) : c));
			}
			return arena.StoreStringBytes(buf.data(), static_cast<uint32_t>(buf.size()));
		};

		if (ctx.active_rows_override == nullptr && arena.IsConstant(in_op.slot))
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			const EvalStringRef res = fold(arena.ConstantString(in_op.slot));
			arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
			return;
		}
		arena.ClearConstant(step.out.slot);
		EnsureMaterializedFlat(arena, in_op);
		const uint8_t *in_nulls = arena.EnsureNullsSlot(in_op.slot);
		const EvalStringRef *in_col = arena.EnsureStringSlot(in_op.slot);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		EvalStringRef *out_col = arena.EnsureStringSlot(step.out.slot);
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in_nulls[row] != 0)
			{
				out_nulls[row] = 1;
				return;
			}
			out_col[row] = fold(in_col[row]);
			out_nulls[row] = 0;
		});
	}

private:
	bool to_lower_;
};

class ConcatKernel final : public NativeScalarFunction {
public:
	ConcatKernel()
		: NativeScalarFunction(NativeKernelId::kStrConcat,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &lhs_op = program.GetArg(step, 0);
		const StepOperand &rhs_op = program.GetArg(step, 1);
		const bool l_const = arena.IsConstant(lhs_op.slot);
		const bool r_const = arena.IsConstant(rhs_op.slot);
		const bool l_trim = lhs_op.type.TrimsTrailingSpaces();
		const bool r_trim = rhs_op.type.TrimsTrailingSpaces();
		std::string buf;

		auto eval_concat = [&](const EvalStringRef &lr, const EvalStringRef &rr) -> EvalStringRef {
			const char *lp = batch.GetStringPtr(lr);
			const char *rp = batch.GetStringPtr(rr);
			const uint32_t ll = l_trim ? TrimTrailingSpacesLen(lp ? lp : "", lr.len) : lr.len;
			const uint32_t rl = r_trim ? TrimTrailingSpacesLen(rp ? rp : "", rr.len) : rr.len;
			buf.clear();
			if (ll > 0 && lp != nullptr) buf.append(lp, ll);
			if (rl > 0 && rp != nullptr) buf.append(rp, rl);
			return buf.empty() ? EvalStringRef{0, 0, 0}
							   : arena.StoreStringBytes(buf.data(), static_cast<uint32_t>(buf.size()));
		};

		if (ctx.active_rows_override == nullptr && l_const && r_const)
		{
			if (arena.ConstantIsNull(lhs_op.slot) || arena.ConstantIsNull(rhs_op.slot))
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			const EvalStringRef res = eval_concat(arena.ConstantString(lhs_op.slot),
												  arena.ConstantString(rhs_op.slot));
			arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
			return;
		}
		if (ctx.active_rows_override == nullptr &&
			((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
			 (r_const && arena.ConstantIsNull(rhs_op.slot))))
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
		if (!r_const) EnsureMaterializedFlat(arena, rhs_op);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		EvalStringRef *out_col = arena.EnsureStringSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((!l_const && arena.EnsureNullsSlot(lhs_op.slot)[row] != 0) ||
				(!r_const && arena.EnsureNullsSlot(rhs_op.slot)[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const EvalStringRef lr = l_const ? arena.ConstantString(lhs_op.slot) : arena.EnsureStringSlot(lhs_op.slot)[row];
			const EvalStringRef rr = r_const ? arena.ConstantString(rhs_op.slot) : arena.EnsureStringSlot(rhs_op.slot)[row];
			out_col[row] = eval_concat(lr, rr);
			out_nulls[row] = 0;
		});
	}
};

class Char1ByteToStrKernel final : public NativeScalarFunction {
public:
	Char1ByteToStrKernel()
		: NativeScalarFunction(NativeKernelId::kChar1ByteToStr,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		if (ctx.active_rows_override == nullptr && arena.IsConstant(in_op.slot))
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			const char ch = static_cast<char>(static_cast<uint8_t>(ReadIntFromOperandRow(arena, in_op, 0)));
			arena.SetStringConstant(step.out.slot, &ch, 1, false);
			return;
		}
		arena.ClearConstant(step.out.slot);
		EnsureMaterializedFlat(arena, in_op);
		const uint8_t *in_nulls = arena.EnsureNullsSlot(in_op.slot);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		EvalStringRef *out_col = arena.EnsureStringSlot(step.out.slot);

		if (batch.IsDenseFlat(ctx) && in_op.bank == BatchVectorBank::INT32)
		{
			const uint16_t count = batch.physical_count;
			PropagateUnaryNulls(out_nulls, in_nulls, count);
			const int32_t *__restrict ip = arena.EnsureInt32Slot(in_op.slot);
			for (uint16_t r = 0; r < count; ++r)
			{
				if (in_nulls[r] == 0)
				{
					const char ch = static_cast<char>(static_cast<uint8_t>(ip[r]));
					out_col[r] = arena.StoreStringBytes(&ch, 1);
				}
			}
			return;
		}

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in_nulls[row] != 0)
			{
				out_nulls[row] = 1;
				return;
			}
			const char ch = static_cast<char>(static_cast<uint8_t>(ReadIntFromOperandRow(arena, in_op, row)));
			out_col[row] = arena.StoreStringBytes(&ch, 1);
			out_nulls[row] = 0;
		});
	}
};

}  // namespace

void
RegisterStringKernels(const RegisterKernelFn &reg)
{
	reg("char1_to_str", {LogicalTypeId::TINYINT}, LogicalTypeId::VARCHAR,
		std::make_shared<Char1ByteToStrKernel>(), false);
	reg("like", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN,
		std::make_shared<LikeKernel>(NativeKernelId::kStrLike, false, false), false);
	reg("ilike", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN,
		std::make_shared<LikeKernel>(NativeKernelId::kStrILike, false, true), false);
	reg("not_like", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN,
		std::make_shared<LikeKernel>(NativeKernelId::kStrNotLike, true, false), false);
	reg("not_ilike", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN,
		std::make_shared<LikeKernel>(NativeKernelId::kStrNotILike, true, true), false);
	reg("prefix_like", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN,
		std::make_shared<PrefixLikeKernel>(), false);
	reg("prefix_slice", {LogicalTypeId::VARCHAR, LogicalTypeId::INTEGER}, LogicalTypeId::VARCHAR,
		std::make_shared<PrefixSliceKernel>(), false);

	auto substr_k = std::make_shared<SubstringKernel>();
	reg("substr", {LogicalTypeId::VARCHAR, LogicalTypeId::INTEGER}, LogicalTypeId::VARCHAR, substr_k, false);
	reg("substr", {LogicalTypeId::VARCHAR, LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::VARCHAR, substr_k, false);

	auto strlen_k = std::make_shared<StringLengthKernel>(false);
	reg("length", {LogicalTypeId::VARCHAR}, LogicalTypeId::INTEGER, strlen_k, false);
	auto bytelen_k = std::make_shared<StringLengthKernel>(true);
	reg("octet_length", {LogicalTypeId::VARBINARY}, LogicalTypeId::INTEGER, bytelen_k, false);

	auto btrim_k = std::make_shared<TrimKernel>(NativeKernelId::kStrBtrim, 0);
	auto ltrim_k = std::make_shared<TrimKernel>(NativeKernelId::kStrLtrim, 1);
	auto rtrim_k = std::make_shared<TrimKernel>(NativeKernelId::kStrRtrim, 2);
	reg("btrim", {LogicalTypeId::VARCHAR}, LogicalTypeId::VARCHAR, btrim_k, false);
	reg("btrim", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::VARCHAR, btrim_k, false);
	reg("ltrim", {LogicalTypeId::VARCHAR}, LogicalTypeId::VARCHAR, ltrim_k, false);
	reg("ltrim", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::VARCHAR, ltrim_k, false);
	reg("rtrim", {LogicalTypeId::VARCHAR}, LogicalTypeId::VARCHAR, rtrim_k, false);
	reg("rtrim", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::VARCHAR, rtrim_k, false);

	reg("replace", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::VARCHAR,
		std::make_shared<ReplaceKernel>(), false);
	reg("lower_ascii", {LogicalTypeId::VARCHAR}, LogicalTypeId::VARCHAR,
		std::make_shared<CaseFoldAsciiKernel>(NativeKernelId::kStrLower, true), false);
	reg("upper_ascii", {LogicalTypeId::VARCHAR}, LogicalTypeId::VARCHAR,
		std::make_shared<CaseFoldAsciiKernel>(NativeKernelId::kStrUpper, false), false);
	reg("concat2", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::VARCHAR,
		std::make_shared<ConcatKernel>(), false);
}

}  // namespace yaap::core::kernels
