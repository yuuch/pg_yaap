#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "functions/kernels/like_match.hpp"

#include <algorithm>
#include <cstring>
#include <string>

namespace yaap::core::kernels {

namespace {

template <bool Negate, bool CaseInsensitive>
void
LikeKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &str_op = program.GetArg(step, 0);
	const StepOperand &pat_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;
	const InputView<EvalStringRef> s = ExtractInputView<EvalStringRef>(arena, str_op, count);
	const InputView<EvalStringRef> p = ExtractInputView<EvalStringRef>(arena, pat_op, count);

	if (ctx.active_rows_override == nullptr && s.is_const && p.is_const)
	{
		if (s.is_const_null || p.is_const_null)
		{
			EmitBoolConstant(arena, step.out, false, true);
			return;
		}
		const bool m = MatchSqlLikePattern(
			batch.GetStringPtr(s.const_val), s.const_val.len,
			batch.GetStringPtr(p.const_val), p.const_val.len,
			CaseInsensitive);
		EmitBoolConstant(arena, step.out, Negate ? !m : m, false);
		return;
	}
	if (ctx.active_rows_override == nullptr && (s.is_const_null || p.is_const_null))
	{
		EmitBoolConstant(arena, step.out, false, true);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (step.out.bank == BatchVectorBank::INT64)
		arena.ClearWide128(step.out.slot);
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	int32_t *op32 = (step.out.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (step.out.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;
	auto write_bool = [&](uint16_t row, bool val) {
		if (op32) op32[row] = val ? 1 : 0; else op64[row] = val ? 1 : 0;
	};

	const char *arena_base = arena.StringArenaData();
	const char *s_cptr = s.is_const && !s.is_const_null ? EvalStringDataPtr(s.const_val, arena_base) : nullptr;
	const char *p_cptr = p.is_const && !p.is_const_null ? EvalStringDataPtr(p.const_val, arena_base) : nullptr;

	if (p.is_const && !p.is_const_null)
	{
		CompiledSqlLikePattern compiled;
		compiled.Init(p_cptr, p.const_val.len, CaseInsensitive);
		const EvalStringRef *sp = s.data;
		const uint8_t *sn = s.nulls;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (s.is_const_null || (s.has_nulls && sn[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const EvalStringRef &sr = s.is_const ? s.const_val : sp[row];
			const char *str_p = s.is_const ? s_cptr : EvalStringDataPtr(sr, arena_base);
			const bool m = compiled.Match(str_p ? str_p : "", sr.len);
			write_bool(row, Negate ? !m : m);
			out_nulls[row] = 0;
		});
		return;
	}

	const EvalStringRef *sp = s.data;
	const EvalStringRef *pp = p.data;
	const uint8_t *sn = s.nulls;
	const uint8_t *pn = p.nulls;
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (s.is_const_null || p.is_const_null ||
			(s.has_nulls && sn[row] != 0) ||
			(p.has_nulls && pn[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const EvalStringRef &sr = s.is_const ? s.const_val : sp[row];
		const char *str_p = s.is_const ? s_cptr : EvalStringDataPtr(sr, arena_base);
		const EvalStringRef &pr = pp[row];
		const char *pat_p = EvalStringDataPtr(pr, arena_base);
		const bool m = MatchSqlLikePattern(str_p ? str_p : "", sr.len, pat_p ? pat_p : "", pr.len, CaseInsensitive);
		write_bool(row, Negate ? !m : m);
		out_nulls[row] = 0;
	});
}

void
PrefixLikeKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &str_op = program.GetArg(step, 0);
	const StepOperand &pref_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;
	const InputView<EvalStringRef> s = ExtractInputView<EvalStringRef>(arena, str_op, count);
	const InputView<EvalStringRef> p = ExtractInputView<EvalStringRef>(arena, pref_op, count);

	if (ctx.active_rows_override == nullptr && s.is_const && p.is_const)
	{
		if (s.is_const_null || p.is_const_null)
		{
			EmitBoolConstant(arena, step.out, false, true);
			return;
		}
		bool match = s.const_val.len >= p.const_val.len;
		if (match && p.const_val.len > 0)
			match = std::memcmp(batch.GetStringPtr(s.const_val), batch.GetStringPtr(p.const_val), p.const_val.len) == 0;
		EmitBoolConstant(arena, step.out, match, false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (step.out.bank == BatchVectorBank::INT64)
		arena.ClearWide128(step.out.slot);
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	int32_t *op32 = (step.out.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (step.out.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;
	const char *arena_base = arena.StringArenaData();
	const char *pref_ptr = (p.is_const && !p.is_const_null) ? EvalStringDataPtr(p.const_val, arena_base) : nullptr;
	const bool prefix_inline = p.is_const && !p.is_const_null && p.const_val.len <= 8;
	const EvalStringRef *sp = s.data;
	const EvalStringRef *pp = p.data;
	const uint8_t *sn = s.nulls;
	const uint8_t *pn = p.nulls;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (s.is_const_null || p.is_const_null ||
			(s.has_nulls && sn[row] != 0) ||
			(p.has_nulls && pn[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const EvalStringRef sr = s.is_const ? s.const_val : sp[row];
		const EvalStringRef pr = p.is_const ? p.const_val : pp[row];
		bool match = sr.len >= pr.len;
		if (match && pr.len > 0)
		{
			if (prefix_inline && p.is_const)
			{
				match = std::memcmp(&sr.prefix, &pr.prefix, pr.len) == 0;
			}
			else
			{
				const char *str_p = EvalStringDataPtr(sr, arena_base);
				const char *pat_p = p.is_const ? pref_ptr : EvalStringDataPtr(pr, arena_base);
				match = (str_p != nullptr && pat_p != nullptr && std::memcmp(str_p, pat_p, pr.len) == 0);
			}
		}
		if (op32) op32[row] = match ? 1 : 0; else op64[row] = match ? 1 : 0;
		out_nulls[row] = 0;
	});
}

void
PrefixSliceKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &str_op = program.GetArg(step, 0);
	const StepOperand &len_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;
	const InputView<EvalStringRef> s = ExtractInputView<EvalStringRef>(arena, str_op, count);
	const bool l_const = arena.IsConstant(len_op.slot);
	const bool lc_null = l_const && arena.ConstantIsNull(len_op.slot);
	const int64_t lc_val = (l_const && !lc_null) ? ReadIntFromOperandRow(arena, len_op, 0) : 0;

	if (ctx.active_rows_override == nullptr && s.is_const && l_const)
	{
		if (s.is_const_null || lc_null)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const int64_t take = std::max<int64_t>(0, lc_val);
		const uint32_t out_len = std::min<uint32_t>(s.const_val.len, static_cast<uint32_t>(take));
		arena.SetStringConstant(step.out.slot, batch.GetStringPtr(s.const_val), out_len, false);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	if (!l_const)
		EnsureMaterializedFlat(arena, len_op);
	const uint8_t *l_nulls = l_const ? nullptr : arena.TryNullsSlot(len_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_nulls, count);
	const int32_t *lp32 = (!l_const && len_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(len_op.slot) : nullptr;
	const int64_t *lp64 = (!l_const && len_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(len_op.slot) : nullptr;
	const EvalStringRef *sp = s.data;
	const uint8_t *sn = s.nulls;
	EvalStringRef *out_col = out.data;
	uint8_t *out_nulls = out.nulls;
	const char *arena_base = arena.StringArenaData();

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (s.is_const_null || lc_null ||
			(s.has_nulls && sn[row] != 0) ||
			(l_has && l_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const EvalStringRef sr = s.is_const ? s.const_val : sp[row];
		const int64_t raw_len = l_const ? lc_val : (lp32 ? static_cast<int64_t>(lp32[row]) : lp64[row]);
		const int64_t take = std::max<int64_t>(0, raw_len);
		const uint32_t out_len = std::min<uint32_t>(sr.len, static_cast<uint32_t>(take));
		const char *ptr = EvalStringDataPtr(sr, arena_base);
		out_col[row] = arena.StoreStringBytes(ptr, out_len);
		arena_base = arena.StringArenaData();
		out_nulls[row] = 0;
	});
}

void
SubstringKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &str_op = program.GetArg(step, 0);
	const StepOperand &start_op = program.GetArg(step, 1);
	const bool has_len = step.n_args >= 3;
	const StepOperand *len_op = has_len ? &program.GetArg(step, 2) : nullptr;
	const uint16_t count = batch.physical_count;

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

	const InputView<EvalStringRef> s = ExtractInputView<EvalStringRef>(arena, str_op, count);
	const bool st_const = arena.IsConstant(start_op.slot);
	const bool ln_const = !has_len || arena.IsConstant(len_op->slot);
	const bool st_cnull = st_const && arena.ConstantIsNull(start_op.slot);
	const bool ln_cnull = has_len && ln_const && arena.ConstantIsNull(len_op->slot);

	if (ctx.active_rows_override == nullptr && s.is_const && st_const && ln_const)
	{
		if (s.is_const_null || st_cnull || ln_cnull)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const EvalStringRef res = eval_sub(
			s.const_val,
			ReadIntFromOperandRow(arena, start_op, 0),
			has_len ? ReadIntFromOperandRow(arena, *len_op, 0) : -1);
		arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	if (!st_const) EnsureMaterializedFlat(arena, start_op);
	if (has_len && !ln_const) EnsureMaterializedFlat(arena, *len_op);

	const uint8_t *st_nulls = st_const ? nullptr : arena.TryNullsSlot(start_op.slot);
	const uint8_t *ln_nulls = (!has_len || ln_const) ? nullptr : arena.TryNullsSlot(len_op->slot);
	const bool st_has = !st_const && ColumnHasNulls(st_nulls, count);
	const bool ln_has = has_len && !ln_const && ColumnHasNulls(ln_nulls, count);
	const int32_t *st32 = (!st_const && start_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(start_op.slot) : nullptr;
	const int64_t *st64 = (!st_const && start_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(start_op.slot) : nullptr;
	const int32_t *ln32 = (has_len && !ln_const && len_op->bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(len_op->slot) : nullptr;
	const int64_t *ln64 = (has_len && !ln_const && len_op->bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(len_op->slot) : nullptr;
	const int64_t st_cval = (st_const && !st_cnull) ? ReadIntFromOperandRow(arena, start_op, 0) : 0;
	const int64_t ln_cval = (has_len && ln_const && !ln_cnull) ? ReadIntFromOperandRow(arena, *len_op, 0) : -1;

	const EvalStringRef *sp = s.data;
	const uint8_t *sn = s.nulls;
	EvalStringRef *out_col = out.data;
	uint8_t *out_nulls = out.nulls;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (s.is_const_null || st_cnull || ln_cnull ||
			(s.has_nulls && sn[row] != 0) ||
			(st_has && st_nulls[row] != 0) ||
			(ln_has && ln_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const EvalStringRef sr = s.is_const ? s.const_val : sp[row];
		const int64_t raw_start = st_const ? st_cval : (st32 ? static_cast<int64_t>(st32[row]) : st64[row]);
		const int64_t raw_len = !has_len ? -1 : (ln_const ? ln_cval : (ln32 ? static_cast<int64_t>(ln32[row]) : ln64[row]));
		out_col[row] = eval_sub(sr, raw_start, raw_len);
		out_nulls[row] = 0;
	});
}

template <bool ByteLenOnly>
void
StringLengthKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool trim = in_op.type.TrimsTrailingSpaces();
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);
	const char *arena_base = arena.StringArenaData();

	auto calc_len = [&](const EvalStringRef &ref) -> int64_t {
		if (ref.len == 0)
			return 0;
		const char *ptr = EvalStringDataPtr(ref, arena_base);
		const uint32_t eff_len = trim ? TrimTrailingSpacesLen(ptr ? ptr : "", ref.len) : ref.len;
		if constexpr (ByteLenOnly)
		{
			return static_cast<int64_t>(eff_len);
		}
		else
		{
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
		}
	};

	if (ctx.active_rows_override == nullptr && in.is_const)
	{
		if (in.is_const_null)
		{
			if (step.out.bank == BatchVectorBank::INT32)
				arena.SetInt32Constant(step.out.slot, 0, true);
			else
				arena.SetInt64Constant(step.out.slot, 0, true);
			return;
		}
		const int64_t len = calc_len(in.const_val);
		if (step.out.bank == BatchVectorBank::INT32)
			arena.SetInt32Constant(step.out.slot, static_cast<int32_t>(len), false);
		else
			arena.SetInt64Constant(step.out.slot, len, false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (step.out.bank == BatchVectorBank::INT64)
		arena.ClearWide128(step.out.slot);
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	int32_t *op32 = (step.out.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (step.out.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;
	const EvalStringRef *ip = in.data;
	const uint8_t *in_n = in.nulls;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_n[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const int64_t len = calc_len(in.is_const ? in.const_val : ip[row]);
		if (op32) op32[row] = static_cast<int32_t>(len); else op64[row] = len;
		out_nulls[row] = 0;
	});
}

template <uint8_t Mode>
void
TrimKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &str_op = program.GetArg(step, 0);
	const bool has_chars = step.n_args >= 2;
	const StepOperand *chars_op = has_chars ? &program.GetArg(step, 1) : nullptr;
	constexpr bool trim_left = (Mode == 0 || Mode == 1);
	constexpr bool trim_right = (Mode == 0 || Mode == 2);
	const uint16_t count = batch.physical_count;

	auto eval_trim = [&](const EvalStringRef &sr, const char *chars_ptr, uint32_t chars_len) -> EvalStringRef {
		const char *ptr = batch.GetStringPtr(sr);
		uint32_t start = 0;
		uint32_t end = sr.len;
		if (chars_len == 1)
		{
			const char ch = chars_ptr[0];
			if constexpr (trim_left)
				while (start < end && ptr[start] == ch) ++start;
			if constexpr (trim_right)
				while (end > start && ptr[end - 1] == ch) --end;
		}
		else if (chars_len > 1)
		{
			if constexpr (trim_left)
				while (start < end && std::memchr(chars_ptr, static_cast<unsigned char>(ptr[start]), chars_len) != nullptr)
					++start;
			if constexpr (trim_right)
				while (end > start && std::memchr(chars_ptr, static_cast<unsigned char>(ptr[end - 1]), chars_len) != nullptr)
					--end;
		}
		const uint32_t new_len = end - start;
		return new_len == 0 ? EvalStringRef{0, 0, 0}
							: arena.StoreStringBytes(ptr + start, new_len);
	};

	const InputView<EvalStringRef> s = ExtractInputView<EvalStringRef>(arena, str_op, count);
	const InputView<EvalStringRef> c = has_chars
		? ExtractInputView<EvalStringRef>(arena, *chars_op, count)
		: InputView<EvalStringRef>{};
	const bool c_is_const = !has_chars || c.is_const;
	const bool c_is_cnull = has_chars && c.is_const_null;

	if (ctx.active_rows_override == nullptr && s.is_const && c_is_const)
	{
		if (s.is_const_null || c_is_cnull)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const char *cptr = " ";
		uint32_t clen = 1;
		if (has_chars)
		{
			cptr = batch.GetStringPtr(c.const_val);
			clen = c.const_val.len;
		}
		const EvalStringRef res = eval_trim(s.const_val, cptr, clen);
		arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	const char *c_cptr = has_chars ? (c.is_const ? batch.GetStringPtr(c.const_val) : nullptr) : " ";
	const uint32_t c_clen = has_chars ? (c.is_const ? c.const_val.len : 0u) : 1u;
	const EvalStringRef *sp = s.data;
	const EvalStringRef *cp_arr = c.data;
	const uint8_t *sn = s.nulls;
	const uint8_t *cn = c.nulls;
	EvalStringRef *out_col = out.data;
	uint8_t *out_nulls = out.nulls;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (s.is_const_null || c_is_cnull ||
			(s.has_nulls && sn[row] != 0) ||
			(has_chars && c.has_nulls && cn[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const EvalStringRef sr = s.is_const ? s.const_val : sp[row];
		const char *cp = c_cptr;
		uint32_t cl = c_clen;
		if (has_chars && !c.is_const)
		{
			const EvalStringRef cr = cp_arr[row];
			cp = batch.GetStringPtr(cr);
			cl = cr.len;
		}
		out_col[row] = eval_trim(sr, cp ? cp : "", cl);
		out_nulls[row] = 0;
	});
}

void
ReplaceKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &str_op = program.GetArg(step, 0);
	const StepOperand &from_op = program.GetArg(step, 1);
	const StepOperand &to_op = program.GetArg(step, 2);
	const uint16_t count = batch.physical_count;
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

	const InputView<EvalStringRef> s = ExtractInputView<EvalStringRef>(arena, str_op, count);
	const InputView<EvalStringRef> f = ExtractInputView<EvalStringRef>(arena, from_op, count);
	const InputView<EvalStringRef> t = ExtractInputView<EvalStringRef>(arena, to_op, count);

	if (ctx.active_rows_override == nullptr && s.is_const && f.is_const && t.is_const)
	{
		if (s.is_const_null || f.is_const_null || t.is_const_null)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const EvalStringRef res = eval_repl(
			s.const_val,
			batch.GetStringPtr(f.const_val), f.const_val.len,
			batch.GetStringPtr(t.const_val), t.const_val.len);
		arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	const EvalStringRef *sp = s.data;
	const EvalStringRef *fp = f.data;
	const EvalStringRef *tp = t.data;
	const uint8_t *sn = s.nulls;
	const uint8_t *fn = f.nulls;
	const uint8_t *tn = t.nulls;
	EvalStringRef *out_col = out.data;
	uint8_t *out_nulls = out.nulls;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (s.is_const_null || f.is_const_null || t.is_const_null ||
			(s.has_nulls && sn[row] != 0) ||
			(f.has_nulls && fn[row] != 0) ||
			(t.has_nulls && tn[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const EvalStringRef sr = s.is_const ? s.const_val : sp[row];
		const EvalStringRef fr = f.is_const ? f.const_val : fp[row];
		const EvalStringRef tr = t.is_const ? t.const_val : tp[row];
		out_col[row] = eval_repl(sr,
								 batch.GetStringPtr(fr), fr.len,
								 batch.GetStringPtr(tr), tr.len);
		out_nulls[row] = 0;
	});
}

template <bool ToLower>
void
CaseFoldAsciiKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);
	std::string buf;

	auto fold = [&](const EvalStringRef &ref) -> EvalStringRef {
		if (ref.len == 0)
			return EvalStringRef{0, 0, 0};
		const char *ptr = batch.GetStringPtr(ref);
		buf.resize(ref.len);
		for (uint32_t i = 0; i < ref.len; ++i)
		{
			const unsigned char c = static_cast<unsigned char>(ptr[i]);
			if constexpr (ToLower)
				buf[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c);
			else
				buf[i] = static_cast<char>((c >= 'a' && c <= 'z') ? (c - ('a' - 'A')) : c);
		}
		return arena.StoreStringBytes(buf.data(), static_cast<uint32_t>(buf.size()));
	};

	if (ctx.active_rows_override == nullptr && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const EvalStringRef res = fold(in.const_val);
		arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	const EvalStringRef *ip = in.data;
	const uint8_t *in_n = in.nulls;
	EvalStringRef *out_col = out.data;
	uint8_t *out_nulls = out.nulls;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_n[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		out_col[row] = fold(in.is_const ? in.const_val : ip[row]);
		out_nulls[row] = 0;
	});
}

void
ConcatKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;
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

	const InputView<EvalStringRef> l = ExtractInputView<EvalStringRef>(arena, lhs_op, count);
	const InputView<EvalStringRef> r = ExtractInputView<EvalStringRef>(arena, rhs_op, count);

	if (ctx.active_rows_override == nullptr && l.is_const && r.is_const)
	{
		if (l.is_const_null || r.is_const_null)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const EvalStringRef res = eval_concat(l.const_val, r.const_val);
		arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
		return;
	}
	if (ctx.active_rows_override == nullptr && (l.is_const_null || r.is_const_null))
	{
		arena.SetStringConstant(step.out.slot, "", 0, true);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	const EvalStringRef *lp = l.data;
	const EvalStringRef *rp = r.data;
	const uint8_t *ln = l.nulls;
	const uint8_t *rn = r.nulls;
	EvalStringRef *out_col = out.data;
	uint8_t *out_nulls = out.nulls;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (l.is_const_null || r.is_const_null ||
			(l.has_nulls && ln[row] != 0) ||
			(r.has_nulls && rn[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const EvalStringRef lr = l.is_const ? l.const_val : lp[row];
		const EvalStringRef rr = r.is_const ? r.const_val : rp[row];
		out_col[row] = eval_concat(lr, rr);
		out_nulls[row] = 0;
	});
}

void
Char1ByteToStrKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);
	if (ctx.active_rows_override == nullptr && in_const)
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
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);
	const uint16_t count = batch.physical_count;
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	EvalStringRef *out_col = arena.EnsureStringSlot(step.out.slot);
	const int32_t *ip32 = (!in_const && in_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && in_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(in_op.slot) : nullptr;
	const int64_t ic = (in_const && !ic_null) ? ReadIntFromOperandRow(arena, in_op, 0) : 0;

	if (!in_const && batch.IsDenseFlat(ctx) && ip32 != nullptr)
	{
		PropagateUnaryNullsKnown(out_nulls, in_nulls, in_has, count);
		if (!in_has)
		{
			for (uint16_t r = 0; r < count; ++r)
			{
				const char ch = static_cast<char>(static_cast<uint8_t>(ip32[r]));
				out_col[r] = arena.StoreStringBytes(&ch, 1);
			}
		}
		else
		{
			for (uint16_t r = 0; r < count; ++r)
			{
				if (in_nulls[r] == 0)
				{
					const char ch = static_cast<char>(static_cast<uint8_t>(ip32[r]));
					out_col[r] = arena.StoreStringBytes(&ch, 1);
				}
			}
		}
		return;
	}

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const int64_t raw = in_const ? ic : (ip32 ? static_cast<int64_t>(ip32[row]) : ip64[row]);
		const char ch = static_cast<char>(static_cast<uint8_t>(raw));
		out_col[row] = arena.StoreStringBytes(&ch, 1);
		out_nulls[row] = 0;
	});
}

}  // namespace

void
RegisterStringKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kStrNoThrow{true, true, false, ExecutionPlacement::ANY_WORKER};
	static constexpr FunctionProperties kStrThrow{true, true, true, ExecutionPlacement::ANY_WORKER};

	reg.RegisterKernel(NativeKernelId::kChar1ByteToStr, Char1ByteToStrKernelFn, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrLike, LikeKernelFn<false, false>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrILike, LikeKernelFn<false, true>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrNotLike, LikeKernelFn<true, false>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrNotILike, LikeKernelFn<true, true>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrPrefixLike, PrefixLikeKernelFn, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrPrefixSlice, PrefixSliceKernelFn, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrSubstring, SubstringKernelFn, kStrThrow);
	reg.RegisterKernel(NativeKernelId::kStrLength, StringLengthKernelFn<false>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrByteLen, StringLengthKernelFn<true>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrBtrim, TrimKernelFn<0>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrLtrim, TrimKernelFn<1>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrRtrim, TrimKernelFn<2>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrReplace, ReplaceKernelFn, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrLower, CaseFoldAsciiKernelFn<true>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrUpper, CaseFoldAsciiKernelFn<false>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrConcat, ConcatKernelFn, kStrNoThrow);
}

}  // namespace yaap::core::kernels
