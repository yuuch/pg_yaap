#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "functions/kernels/like_match.hpp"

#include <algorithm>
#include <cstring>
#include <optional>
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

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && s.is_const && p.is_const)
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
	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && (s.is_const_null || p.is_const_null))
	{
		EmitBoolConstant(arena, step.out, false, true);
		return;
	}

	arena.ClearConstant(step.out.slot);
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const PhysicalType out_bank = step.out.BankType();
	uint8_t *op8 = (out_bank == PhysicalType::INT8 || (out_bank != PhysicalType::INT32 && out_bank != PhysicalType::INT64))
		? arena.EnsureUInt8Slot(step.out.slot) : nullptr;
	int32_t *op32 = (out_bank == PhysicalType::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (out_bank == PhysicalType::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;
	auto write_bool = [&](uint16_t row, bool val) {
		const uint8_t b = val ? 1u : 0u;
		if (op8) op8[row] = b;
		else if (op32) op32[row] = static_cast<int32_t>(b);
		else op64[row] = static_cast<int64_t>(b);
	};

	const char *arena_base = arena.StringArenaData();
	const char *s_cptr = s.is_const && !s.is_const_null ? EvalStringDataPtr(s.const_val, arena_base) : nullptr;
	const char *p_cptr = p.is_const && !p.is_const_null ? EvalStringDataPtr(p.const_val, arena_base) : nullptr;

	if (p.is_const && !p.is_const_null)
	{
		CompiledSqlLikePattern compiled;
		compiled.Init(p_cptr, p.const_val.len, CaseInsensitive);
		const EvalStringRef *sp = s.data;
		const EvalValidityMask *sv = s.validity;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (s.is_const_null || (s.has_nulls && sv->row_is_null(row)))
			{
				out_v->set_null(row);
				return;
			}
			const EvalStringRef &sr = s.is_const ? s.const_val : sp[row];
			const char *str_p = s.is_const ? s_cptr : EvalStringDataPtr(sr, arena_base);
			const bool m = compiled.Match(str_p ? str_p : "", sr.len);
			write_bool(row, Negate ? !m : m);
			out_v->set_valid(row);
		});
		return;
	}

	const EvalStringRef *sp = s.data;
	const EvalStringRef *pp = p.data;
	const EvalValidityMask *sv = s.validity;
	const EvalValidityMask *pv = p.validity;
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (s.is_const_null || p.is_const_null ||
			(s.has_nulls && sv->row_is_null(row)) ||
			(p.has_nulls && pv->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const EvalStringRef &sr = s.is_const ? s.const_val : sp[row];
		const char *str_p = s.is_const ? s_cptr : EvalStringDataPtr(sr, arena_base);
		const EvalStringRef &pr = pp[row];
		const char *pat_p = EvalStringDataPtr(pr, arena_base);
		const bool m = MatchSqlLikePattern(str_p ? str_p : "", sr.len, pat_p ? pat_p : "", pr.len, CaseInsensitive);
		write_bool(row, Negate ? !m : m);
		out_v->set_valid(row);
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

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && s.is_const && p.is_const)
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
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const PhysicalType out_bank = step.out.BankType();
	uint8_t *op8 = (out_bank == PhysicalType::INT8 || (out_bank != PhysicalType::INT32 && out_bank != PhysicalType::INT64))
		? arena.EnsureUInt8Slot(step.out.slot) : nullptr;
	int32_t *op32 = (out_bank == PhysicalType::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (out_bank == PhysicalType::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;
	const char *arena_base = arena.StringArenaData();
	const char *pref_ptr = (p.is_const && !p.is_const_null) ? EvalStringDataPtr(p.const_val, arena_base) : nullptr;
	const bool prefix_inline = p.is_const && !p.is_const_null && p.const_val.len <= EvalStringRef::kPrefixLength;
	const EvalStringRef *sp = s.data;
	const EvalStringRef *pp = p.data;
	const EvalValidityMask *sv = s.validity;
	const EvalValidityMask *pv = p.validity;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (s.is_const_null || p.is_const_null ||
			(s.has_nulls && sv->row_is_null(row)) ||
			(p.has_nulls && pv->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const EvalStringRef sr = s.is_const ? s.const_val : sp[row];
		const EvalStringRef pr = p.is_const ? p.const_val : pp[row];
		bool match = sr.len >= pr.len;
		if (match && pr.len > 0)
		{
			if (prefix_inline && p.is_const)
			{
				match = std::memcmp(sr.prefix_bytes(), pr.prefix_bytes(), pr.len) == 0;
			}
			else
			{
				const char *str_p = EvalStringDataPtr(sr, arena_base);
				const char *pat_p = p.is_const ? pref_ptr : EvalStringDataPtr(pr, arena_base);
				match = (str_p != nullptr && pat_p != nullptr && std::memcmp(str_p, pat_p, pr.len) == 0);
			}
		}
		const uint8_t b = match ? 1u : 0u;
		if (op8) op8[row] = b;
		else if (op32) op32[row] = static_cast<int32_t>(b);
		else op64[row] = static_cast<int64_t>(b);
		out_v->set_valid(row);
	});
}

static inline uint32_t
ComputeUtf8PrefixByteLen(const char *ptr, uint32_t byte_len, int64_t take_chars)
{
	if (take_chars <= 0 || byte_len == 0)
		return 0;
	const uint32_t ascii_check_len = static_cast<uint32_t>(
		std::min<uint64_t>(byte_len, static_cast<uint64_t>(take_chars)));
	uint32_t i = 0;
	while (i < ascii_check_len && static_cast<unsigned char>(ptr[i]) < 0x80u)
		++i;
	if (i == ascii_check_len)
		return ascii_check_len;

	const auto *uptr = reinterpret_cast<const unsigned char *>(ptr);
	uint32_t byte_pos = i;
	int64_t char_idx = static_cast<int64_t>(i);
	while (byte_pos < byte_len && char_idx < take_chars)
	{
		const uint32_t step = Utf8ValidatedCharLen(uptr + byte_pos, byte_len - byte_pos);
		if (step == 0)
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								"invalid byte sequence for encoding \"UTF8\"");
		byte_pos += step;
		++char_idx;
	}
	return byte_pos;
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

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && s.is_const && l_const)
	{
		if (s.is_const_null || lc_null)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const char *ptr = batch.GetStringPtr(s.const_val);
		const uint32_t out_len = ComputeUtf8PrefixByteLen(ptr, s.const_val.len, lc_val);
		arena.SetStringConstant(step.out.slot, ptr, out_len, false);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	if (!l_const)
		EnsureMaterializedFlat(arena, len_op);
	const EvalValidityMask *l_v = l_const ? nullptr : arena.TryValiditySlot(len_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_v, count);
	const EvalStringRef *sp = s.data;
	const EvalValidityMask *sv = s.validity;
	EvalStringRef *out_col = out.data;
	EvalValidityMask *out_v = out.validity;
	FlatStringWriter writer(arena, step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (s.is_const_null || lc_null ||
			(s.has_nulls && sv->row_is_null(row)) ||
			(l_has && l_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const EvalStringRef sr = s.is_const ? s.const_val : sp[row];
		const int64_t raw_len = l_const ? lc_val : ReadIntFromOperandRow(arena, len_op, row);
		const char *ptr = EvalStringDataPtr(sr, writer.ArenaBase());
		const uint32_t out_len = ComputeUtf8PrefixByteLen(ptr, sr.len, raw_len);
		out_col[row] = writer.Store(ptr, out_len);
		out_v->set_valid(row);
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

	auto eval_sub = [&](FlatStringWriter *writer,
						const EvalStringRef &sr,
						int64_t raw_start,
						int64_t raw_len) -> EvalStringRef {
		if (has_len && raw_len < 0)
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "negative substring length not allowed");
		const char *ptr = EvalStringDataPtr(sr, writer != nullptr ? writer->ArenaBase() : arena.StringArenaData());
		int64_t start0 = raw_start - 1;
		int64_t take = has_len ? raw_len : -1;
		if (start0 < 0)
		{
			if (has_len)
				take += start0;
			start0 = 0;
		}
		if ((has_len && take <= 0) || sr.len == 0)
			return EvalStringRef::MakeEmpty();

		const auto *uptr = reinterpret_cast<const unsigned char *>(ptr);
		uint32_t byte_pos = 0;
		int64_t char_idx = 0;
		while (byte_pos < sr.len && char_idx < start0)
		{
			const uint32_t step_len = Utf8ValidatedCharLen(uptr + byte_pos, sr.len - byte_pos);
			if (step_len == 0)
				throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
									"invalid byte sequence for encoding \"UTF8\"");
			byte_pos += step_len;
			++char_idx;
		}
		const uint32_t start_byte = byte_pos;
		uint32_t end_byte = sr.len;
		if (has_len)
		{
			int64_t taken = 0;
			while (byte_pos < sr.len && taken < take)
			{
				const uint32_t step_len = Utf8ValidatedCharLen(uptr + byte_pos, sr.len - byte_pos);
				if (step_len == 0)
					throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
										"invalid byte sequence for encoding \"UTF8\"");
				byte_pos += step_len;
				++taken;
			}
			end_byte = byte_pos;
		}
		else
		{
			while (byte_pos < sr.len)
			{
				const uint32_t step_len = Utf8ValidatedCharLen(uptr + byte_pos, sr.len - byte_pos);
				if (step_len == 0)
					throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
										"invalid byte sequence for encoding \"UTF8\"");
				byte_pos += step_len;
			}
		}
		const uint32_t sub_len = (end_byte > start_byte) ? (end_byte - start_byte) : 0;
		if (sub_len == 0)
			return EvalStringRef::MakeEmpty();
		return writer != nullptr
			? writer->Store(ptr + start_byte, sub_len)
			: arena.StoreStringBytes(ptr + start_byte, sub_len);
	};

	const InputView<EvalStringRef> s = ExtractInputView<EvalStringRef>(arena, str_op, count);
	const bool st_const = arena.IsConstant(start_op.slot);
	const bool ln_const = !has_len || arena.IsConstant(len_op->slot);
	const bool st_cnull = st_const && arena.ConstantIsNull(start_op.slot);
	const bool ln_cnull = has_len && ln_const && arena.ConstantIsNull(len_op->slot);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && s.is_const && st_const && ln_const)
	{
		if (s.is_const_null || st_cnull || ln_cnull)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const EvalStringRef res = eval_sub(
			nullptr,
			s.const_val,
			ReadIntFromOperandRow(arena, start_op, 0),
			has_len ? ReadIntFromOperandRow(arena, *len_op, 0) : -1);
		arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	if (!st_const) EnsureMaterializedFlat(arena, start_op);
	if (has_len && !ln_const) EnsureMaterializedFlat(arena, *len_op);

	const EvalValidityMask *st_v = st_const ? nullptr : arena.TryValiditySlot(start_op.slot);
	const EvalValidityMask *ln_v = (!has_len || ln_const) ? nullptr : arena.TryValiditySlot(len_op->slot);
	const bool st_has = !st_const && ColumnHasNulls(st_v, count);
	const bool ln_has = has_len && !ln_const && ColumnHasNulls(ln_v, count);
	const int64_t st_cval = (st_const && !st_cnull) ? ReadIntFromOperandRow(arena, start_op, 0) : 0;
	const int64_t ln_cval = (has_len && ln_const && !ln_cnull) ? ReadIntFromOperandRow(arena, *len_op, 0) : -1;

	const EvalStringRef *sp = s.data;
	const EvalValidityMask *sv = s.validity;
	EvalStringRef *out_col = out.data;
	EvalValidityMask *out_v = out.validity;
	FlatStringWriter writer(arena, step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (s.is_const_null || st_cnull || ln_cnull ||
			(s.has_nulls && sv->row_is_null(row)) ||
			(st_has && st_v->row_is_null(row)) ||
			(ln_has && ln_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const EvalStringRef sr = s.is_const ? s.const_val : sp[row];
		const int64_t raw_start = st_const ? st_cval : ReadIntFromOperandRow(arena, start_op, row);
		const int64_t raw_len = !has_len ? -1 : (ln_const ? ln_cval : ReadIntFromOperandRow(arena, *len_op, row));
		out_col[row] = eval_sub(&writer, sr, raw_start, raw_len);
		out_v->set_valid(row);
	});
}

template <bool ByteLenOnly>
void
StringLengthKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool trim = in_op.type.TrimsTrailingSpaces();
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
			if (ascii)
				return static_cast<int64_t>(eff_len);
			bool utf8_ok = true;
			const int64_t cp = CountUtf8Codepoints(ptr, eff_len, &utf8_ok);
			if (!utf8_ok)
				throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
									"invalid byte sequence for encoding \"UTF8\"");
			return cp;
		}
	};

	if (step.out.BankType() == PhysicalType::INT32)
	{
		if (TryEvalUnaryOnDictionaryDomain<EvalStringRef, int32_t>(
				ctx, batch, in_op, step.out,
				[&](const EvalStringRef &ref) -> int32_t { return static_cast<int32_t>(calc_len(ref)); }))
			return;
	}
	else if (step.out.BankType() == PhysicalType::INT64)
	{
		if (TryEvalUnaryOnDictionaryDomain<EvalStringRef, int64_t>(
				ctx, batch, in_op, step.out,
				[&](const EvalStringRef &ref) -> int64_t { return calc_len(ref); }))
			return;
	}

	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
	{
		if (in.is_const_null)
		{
			if (step.out.BankType() == PhysicalType::INT32)
				arena.SetInt32Constant(step.out.slot, 0, true);
			else
				arena.SetInt64Constant(step.out.slot, 0, true);
			return;
		}
		const int64_t len = calc_len(in.const_val);
		if (step.out.BankType() == PhysicalType::INT32)
			arena.SetInt32Constant(step.out.slot, static_cast<int32_t>(len), false);
		else
			arena.SetInt64Constant(step.out.slot, len, false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	int32_t *op32 = (step.out.BankType() == PhysicalType::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (step.out.BankType() == PhysicalType::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;
	const EvalStringRef *ip = in.data;
	const EvalValidityMask *in_v = in.validity;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const int64_t len = calc_len(in.is_const ? in.const_val : ip[row]);
		if (op32) op32[row] = static_cast<int32_t>(len); else op64[row] = len;
		out_v->set_valid(row);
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

	auto eval_trim = [&](FlatStringWriter *writer,
						 const EvalStringRef &sr,
						 const char *chars_ptr,
						 uint32_t chars_len) -> EvalStringRef {
		const char *ptr = EvalStringDataPtr(sr, writer != nullptr ? writer->ArenaBase() : arena.StringArenaData());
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
			/* The trim set is a set of characters, not of bytes.  For an all-ASCII
			 * set byte membership equals character membership in UTF-8 and memchr
			 * is the cheapest test.  A set holding multibyte characters has to be
			 * matched character by character: testing its individual bytes tears
			 * unrelated characters apart (btrim('Ǆab', 'ǅ') must leave the string
			 * alone, and used to return invalid UTF-8). */
			bool chars_ascii = true;
			for (uint32_t i = 0; i < chars_len; ++i)
			{
				if (static_cast<unsigned char>(chars_ptr[i]) >= 0x80u)
				{
					chars_ascii = false;
					break;
				}
			}
			if (chars_ascii)
			{
				if constexpr (trim_left)
					while (start < end && std::memchr(chars_ptr, static_cast<unsigned char>(ptr[start]), chars_len) != nullptr)
						++start;
				if constexpr (trim_right)
					while (end > start && std::memchr(chars_ptr, static_cast<unsigned char>(ptr[end - 1]), chars_len) != nullptr)
						--end;
			}
			else
			{
				auto char_len_at = [&](uint32_t pos) {
					return std::min<uint32_t>(sr.len - pos, Utf8CharLen(static_cast<unsigned char>(ptr[pos])));
				};
				/* Whether the character starting at pos is one of the set's characters. */
				auto in_set = [&](uint32_t pos, uint32_t clen) {
					for (uint32_t co = 0; co < chars_len;)
					{
						const uint32_t sl = std::min<uint32_t>(chars_len - co,
							Utf8CharLen(static_cast<unsigned char>(chars_ptr[co])));
						if (clen == sl && std::memcmp(ptr + pos, chars_ptr + co, sl) == 0)
							return true;
						co += sl;
					}
					return false;
				};
				if constexpr (trim_left)
					while (start < end && in_set(start, char_len_at(start)))
						start += char_len_at(start);
				if constexpr (trim_right)
					while (end > start)
					{
						/* Step back over continuation bytes to the last character's lead byte. */
						uint32_t lead = end - 1;
						while (lead > start && (static_cast<unsigned char>(ptr[lead]) & 0xC0u) == 0x80u)
							--lead;
						if (!in_set(lead, end - lead))
							break;
						end = lead;
					}
			}
		}
		const uint32_t new_len = end - start;
		if (new_len == 0)
			return EvalStringRef::MakeEmpty();
		return writer != nullptr
			? writer->Store(ptr + start, new_len)
			: arena.StoreStringBytes(ptr + start, new_len);
	};

	if (!has_chars || (arena.IsConstant(chars_op->slot) && !arena.ConstantIsNull(chars_op->slot)))
	{
		const EvalStringRef const_chars_ref = has_chars
			? ReadConstantValue<EvalStringRef>(arena, *chars_op)
			: EvalStringRef{};
		const char *const_cptr = has_chars ? batch.GetStringPtr(const_chars_ref) : " ";
		const uint32_t const_clen = has_chars ? const_chars_ref.len : 1u;
		std::optional<FlatStringWriter> dict_writer;
		if (TryEvalUnaryOnDictionaryDomain<EvalStringRef, EvalStringRef>(
				ctx, batch, str_op, step.out,
				[&](const EvalStringRef &sr) -> EvalStringRef {
					if (!dict_writer)
						dict_writer.emplace(arena, step.out.slot);
					return eval_trim(&(*dict_writer), sr, const_cptr ? const_cptr : "", const_clen);
				}))
		{
			if (dict_writer)
				dict_writer->Flush();
			return;
		}
	}

	const InputView<EvalStringRef> s = ExtractInputView<EvalStringRef>(arena, str_op, count);
	const InputView<EvalStringRef> c = has_chars
		? ExtractInputView<EvalStringRef>(arena, *chars_op, count)
		: InputView<EvalStringRef>{};
	const bool c_is_const = !has_chars || c.is_const;
	const bool c_is_cnull = has_chars && c.is_const_null;

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && s.is_const && c_is_const)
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
		const EvalStringRef res = eval_trim(nullptr, s.const_val, cptr, clen);
		arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	const EvalStringRef *sp = s.data;
	const EvalStringRef *cp_arr = c.data;
	const EvalValidityMask *sv = s.validity;
	const EvalValidityMask *cv = c.validity;
	EvalStringRef *out_col = out.data;
	EvalValidityMask *out_v = out.validity;
	FlatStringWriter writer(arena, step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (s.is_const_null || c_is_cnull ||
			(s.has_nulls && sv->row_is_null(row)) ||
			(has_chars && c.has_nulls && cv->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const EvalStringRef sr = s.is_const ? s.const_val : sp[row];
		const char *cp = " ";
		uint32_t cl = 1u;
		EvalStringRef cr{};
		if (has_chars)
		{
			cr = c.is_const ? c.const_val : cp_arr[row];
			cp = EvalStringDataPtr(cr, writer.ArenaBase());
			cl = cr.len;
		}
		out_col[row] = eval_trim(&writer, sr, cp ? cp : "", cl);
		out_v->set_valid(row);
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

	auto eval_repl = [&](FlatStringWriter *writer,
						 const EvalStringRef &sr,
						 const char *from_ptr, uint32_t from_len,
						 const char *to_ptr, uint32_t to_len) -> EvalStringRef {
		if (from_len == 0 || sr.len < from_len)
			return sr;
		const char *ptr = EvalStringDataPtr(sr, writer != nullptr ? writer->ArenaBase() : arena.StringArenaData());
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
		if (buf.empty())
			return EvalStringRef::MakeEmpty();
		return writer != nullptr
			? writer->Store(buf.data(), static_cast<uint32_t>(buf.size()))
			: arena.StoreStringBytes(buf.data(), static_cast<uint32_t>(buf.size()));
	};

	const InputView<EvalStringRef> s = ExtractInputView<EvalStringRef>(arena, str_op, count);
	const InputView<EvalStringRef> f = ExtractInputView<EvalStringRef>(arena, from_op, count);
	const InputView<EvalStringRef> t = ExtractInputView<EvalStringRef>(arena, to_op, count);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && s.is_const && f.is_const && t.is_const)
	{
		if (s.is_const_null || f.is_const_null || t.is_const_null)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const EvalStringRef res = eval_repl(
			nullptr,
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
	const EvalValidityMask *sv = s.validity;
	const EvalValidityMask *fv = f.validity;
	const EvalValidityMask *tv = t.validity;
	EvalStringRef *out_col = out.data;
	EvalValidityMask *out_v = out.validity;
	FlatStringWriter writer(arena, step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (s.is_const_null || f.is_const_null || t.is_const_null ||
			(s.has_nulls && sv->row_is_null(row)) ||
			(f.has_nulls && fv->row_is_null(row)) ||
			(t.has_nulls && tv->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const EvalStringRef sr = s.is_const ? s.const_val : sp[row];
		const EvalStringRef fr = f.is_const ? f.const_val : fp[row];
		const EvalStringRef tr = t.is_const ? t.const_val : tp[row];
		const char *base = writer.ArenaBase();
		out_col[row] = eval_repl(&writer, sr,
								 EvalStringDataPtr(fr, base), fr.len,
								 EvalStringDataPtr(tr, base), tr.len);
		out_v->set_valid(row);
	});
}

template <bool ToLower>
void
CaseFoldAsciiKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	std::string buf;

	auto fold = [&](FlatStringWriter *writer, const EvalStringRef &ref) -> EvalStringRef {
		if (ref.len == 0)
			return EvalStringRef::MakeEmpty();
		const char *ptr = EvalStringDataPtr(ref, writer != nullptr ? writer->ArenaBase() : arena.StringArenaData());
		uint32_t eff_len = ref.len;
		if (const void *nul = std::memchr(ptr, '\0', eff_len))
			eff_len = static_cast<uint32_t>(static_cast<const char *>(nul) - ptr);
		if (eff_len == 0)
			return EvalStringRef::MakeEmpty();
		buf.resize(eff_len);
		for (uint32_t i = 0; i < eff_len; ++i)
		{
			const unsigned char c = static_cast<unsigned char>(ptr[i]);
			if constexpr (ToLower)
				buf[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c);
			else
				buf[i] = static_cast<char>((c >= 'a' && c <= 'z') ? (c - ('a' - 'A')) : c);
		}
		return writer != nullptr
			? writer->Store(buf.data(), static_cast<uint32_t>(buf.size()))
			: arena.StoreStringBytes(buf.data(), static_cast<uint32_t>(buf.size()));
	};

	std::optional<FlatStringWriter> dict_writer;
	if (TryEvalUnaryOnDictionaryDomain<EvalStringRef, EvalStringRef>(
			ctx, batch, in_op, step.out,
			[&](const EvalStringRef &ref) -> EvalStringRef {
				if (!dict_writer)
					dict_writer.emplace(arena, step.out.slot);
				return fold(&(*dict_writer), ref);
			}))
	{
		if (dict_writer)
			dict_writer->Flush();
		return;
	}

	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const EvalStringRef res = fold(nullptr, in.const_val);
		arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	const EvalStringRef *ip = in.data;
	const EvalValidityMask *in_v = in.validity;
	EvalStringRef *out_col = out.data;
	EvalValidityMask *out_v = out.validity;
	FlatStringWriter writer(arena, step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		out_col[row] = fold(&writer, in.is_const ? in.const_val : ip[row]);
		out_v->set_valid(row);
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

	auto eval_concat = [&](FlatStringWriter *writer,
						   const EvalStringRef &lr,
						   const EvalStringRef &rr) -> EvalStringRef {
		const char *base = writer != nullptr ? writer->ArenaBase() : arena.StringArenaData();
		const char *lp = EvalStringDataPtr(lr, base);
		const char *rp = EvalStringDataPtr(rr, base);
		const uint32_t ll = l_trim ? TrimTrailingSpacesLen(lp ? lp : "", lr.len) : lr.len;
		const uint32_t rl = r_trim ? TrimTrailingSpacesLen(rp ? rp : "", rr.len) : rr.len;
		buf.clear();
		if (ll > 0 && lp != nullptr) buf.append(lp, ll);
		if (rl > 0 && rp != nullptr) buf.append(rp, rl);
		if (buf.empty())
			return EvalStringRef::MakeEmpty();
		return writer != nullptr
			? writer->Store(buf.data(), static_cast<uint32_t>(buf.size()))
			: arena.StoreStringBytes(buf.data(), static_cast<uint32_t>(buf.size()));
	};

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection &&
	    ((arena.IsConstant(lhs_op.slot) && arena.ConstantIsNull(lhs_op.slot)) ||
	     (arena.IsConstant(rhs_op.slot) && arena.ConstantIsNull(rhs_op.slot))))
	{
		arena.SetStringConstant(step.out.slot, "", 0, true);
		return;
	}

	std::optional<FlatStringWriter> dict_writer;
	if (TryEvalBinaryOnDictionaryDomain<EvalStringRef, EvalStringRef, EvalStringRef>(
			ctx, batch, lhs_op, rhs_op, step.out,
			[&](const EvalStringRef &lr, const EvalStringRef &rr) -> EvalStringRef {
				if (!dict_writer)
					dict_writer.emplace(arena, step.out.slot);
				return eval_concat(&(*dict_writer), lr, rr);
			}))
	{
		if (dict_writer)
			dict_writer->Flush();
		return;
	}

	const InputView<EvalStringRef> l = ExtractInputView<EvalStringRef>(arena, lhs_op, count);
	const InputView<EvalStringRef> r = ExtractInputView<EvalStringRef>(arena, rhs_op, count);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && l.is_const && r.is_const)
	{
		if (l.is_const_null || r.is_const_null)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const EvalStringRef res = eval_concat(nullptr, l.const_val, r.const_val);
		arena.SetStringConstant(step.out.slot, batch.GetStringPtr(res), res.len, false);
		return;
	}
	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && (l.is_const_null || r.is_const_null))
	{
		arena.SetStringConstant(step.out.slot, "", 0, true);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	const EvalStringRef *lp = l.data;
	const EvalStringRef *rp = r.data;
	const EvalValidityMask *lv = l.validity;
	const EvalValidityMask *rv = r.validity;
	EvalStringRef *out_col = out.data;
	EvalValidityMask *out_v = out.validity;
	FlatStringWriter writer(arena, step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (l.is_const_null || r.is_const_null ||
			(l.has_nulls && lv->row_is_null(row)) ||
			(r.has_nulls && rv->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const EvalStringRef lr = l.is_const ? l.const_val : lp[row];
		const EvalStringRef rr = r.is_const ? r.const_val : rp[row];
		out_col[row] = eval_concat(&writer, lr, rr);
		out_v->set_valid(row);
	});
}

void
Char1ByteToStrKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);
	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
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
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	EvalStringRef *out_col = arena.EnsureStringSlot(step.out.slot);
	const uint8_t *ip8 = (!in_const && in_op.BankType() == PhysicalType::INT8) ? arena.EnsureUInt8Slot(in_op.slot) : nullptr;
	const int32_t *ip32 = (!in_const && in_op.BankType() == PhysicalType::INT32) ? arena.EnsureInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && in_op.BankType() == PhysicalType::INT64) ? arena.EnsureInt64Slot(in_op.slot) : nullptr;
	const int64_t ic = (in_const && !ic_null) ? ReadIntFromOperandRow(arena, in_op, 0) : 0;

	if (!in_const && batch.IsDenseFlat(ctx) && ip8 != nullptr)
	{
		PropagateUnaryNullsKnown(out_v, in_v, in_has, count);
		if (!in_has)
		{
			for (uint16_t r = 0; r < count; ++r)
			{
				const char ch = static_cast<char>(ip8[r]);
				out_col[r] = MakeInlineStringRef(&ch, 1);
			}
		}
		else
		{
			for (uint16_t r = 0; r < count; ++r)
			{
				if (out_v->row_is_valid(r))
				{
					const char ch = static_cast<char>(ip8[r]);
					out_col[r] = MakeInlineStringRef(&ch, 1);
				}
			}
		}
		return;
	}

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const int64_t raw = in_const ? ic : (ip8 != nullptr ? static_cast<int64_t>(ip8[row]) : (ip32 ? static_cast<int64_t>(ip32[row]) : ip64[row]));
		const char ch = static_cast<char>(static_cast<uint8_t>(raw));
		out_col[row] = MakeInlineStringRef(&ch, 1);
		out_v->set_valid(row);
	});
}

template <bool Negate, bool CaseInsensitive>
uint16_t
LikeSelectFn(EvalCtx &ctx,
			 EvalBatch &batch,
			 const SerializedExprStep &step,
			 const ExprProgram &program,
			 uint16_t *out_sel)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &str_op = program.GetArg(step, 0);
	const StepOperand &pat_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;
	const InputView<EvalStringRef> s = ExtractInputView<EvalStringRef>(arena, str_op, count);
	const InputView<EvalStringRef> p = ExtractInputView<EvalStringRef>(arena, pat_op, count);

	if (s.is_const_null || p.is_const_null)
		return 0;
	if (s.is_const && p.is_const)
	{
		const bool m = MatchSqlLikePattern(
			batch.GetStringPtr(s.const_val), s.const_val.len,
			batch.GetStringPtr(p.const_val), p.const_val.len,
			CaseInsensitive);
		return (Negate ? !m : m) ? CopyActiveRowsForSelect(ctx, batch, out_sel) : 0;
	}

	const char *arena_base = arena.StringArenaData();
	const char *s_cptr = s.is_const ? EvalStringDataPtr(s.const_val, arena_base) : nullptr;
	const char *p_cptr = p.is_const ? EvalStringDataPtr(p.const_val, arena_base) : nullptr;
	uint16_t out_n = 0;

	if (p.is_const)
	{
		CompiledSqlLikePattern compiled;
		compiled.Init(p_cptr, p.const_val.len, CaseInsensitive);
		const EvalStringRef *sp = s.data;
		const EvalValidityMask *sv = s.validity;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (s.has_nulls && sv->row_is_null(row))
				return;
			const EvalStringRef &sr = s.is_const ? s.const_val : sp[row];
			const char *str_p = s.is_const ? s_cptr : EvalStringDataPtr(sr, arena_base);
			const bool m = compiled.Match(str_p ? str_p : "", sr.len);
			if (Negate ? !m : m)
				out_sel[out_n++] = row;
		});
		return out_n;
	}

	const EvalStringRef *sp = s.data;
	const EvalStringRef *pp = p.data;
	const EvalValidityMask *sv = s.validity;
	const EvalValidityMask *pv = p.validity;
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if ((s.has_nulls && sv->row_is_null(row)) ||
			(p.has_nulls && pv->row_is_null(row)))
			return;
		const EvalStringRef &sr = s.is_const ? s.const_val : sp[row];
		const char *str_p = s.is_const ? s_cptr : EvalStringDataPtr(sr, arena_base);
		const EvalStringRef &pr = pp[row];
		const char *pat_p = EvalStringDataPtr(pr, arena_base);
		const bool m = MatchSqlLikePattern(str_p ? str_p : "", sr.len, pat_p ? pat_p : "", pr.len, CaseInsensitive);
		if (Negate ? !m : m)
			out_sel[out_n++] = row;
	});
	return out_n;
}

uint16_t
PrefixLikeSelectFn(EvalCtx &ctx,
				   EvalBatch &batch,
				   const SerializedExprStep &step,
				   const ExprProgram &program,
				   uint16_t *out_sel)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &str_op = program.GetArg(step, 0);
	const StepOperand &pref_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;
	const InputView<EvalStringRef> s = ExtractInputView<EvalStringRef>(arena, str_op, count);
	const InputView<EvalStringRef> p = ExtractInputView<EvalStringRef>(arena, pref_op, count);

	if (s.is_const_null || p.is_const_null)
		return 0;
	if (s.is_const && p.is_const)
	{
		bool match = s.const_val.len >= p.const_val.len;
		if (match && p.const_val.len > 0)
			match = std::memcmp(batch.GetStringPtr(s.const_val), batch.GetStringPtr(p.const_val), p.const_val.len) == 0;
		return match ? CopyActiveRowsForSelect(ctx, batch, out_sel) : 0;
	}

	const char *arena_base = arena.StringArenaData();
	const char *pref_ptr = p.is_const ? EvalStringDataPtr(p.const_val, arena_base) : nullptr;
	const bool prefix_inline = p.is_const && p.const_val.len <= EvalStringRef::kPrefixLength;
	const EvalStringRef *sp = s.data;
	const EvalStringRef *pp = p.data;
	const EvalValidityMask *sv = s.validity;
	const EvalValidityMask *pv = p.validity;
	uint16_t out_n = 0;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if ((s.has_nulls && sv->row_is_null(row)) ||
			(p.has_nulls && pv->row_is_null(row)))
			return;
		const EvalStringRef sr = s.is_const ? s.const_val : sp[row];
		const EvalStringRef pr = p.is_const ? p.const_val : pp[row];
		bool match = sr.len >= pr.len;
		if (match && pr.len > 0)
		{
			if (prefix_inline && p.is_const)
			{
				match = std::memcmp(sr.prefix_bytes(), pr.prefix_bytes(), pr.len) == 0;
			}
			else
			{
				const char *str_p = EvalStringDataPtr(sr, arena_base);
				const char *pat_p = p.is_const ? pref_ptr : EvalStringDataPtr(pr, arena_base);
				match = (str_p != nullptr && pat_p != nullptr && std::memcmp(str_p, pat_p, pr.len) == 0);
			}
		}
		if (match)
			out_sel[out_n++] = row;
	});
	return out_n;
}

}  // namespace

void
RegisterStringKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kStrNoThrow{
		true, true, false, true, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};
	static constexpr FunctionProperties kStrThrow{
		true, true, true, false, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};

	reg.RegisterKernel(NativeKernelId::kChar1ByteToStr, "str.char1_to_str", Char1ByteToStrKernelFn, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrLike, "str.like", LikeKernelFn<false, false>, kStrThrow,
					   LikeSelectFn<false, false>);
	reg.RegisterKernel(NativeKernelId::kStrILike, "str.ilike", LikeKernelFn<false, true>, kStrThrow,
					   LikeSelectFn<false, true>);
	reg.RegisterKernel(NativeKernelId::kStrNotLike, "str.not_like", LikeKernelFn<true, false>, kStrThrow,
					   LikeSelectFn<true, false>);
	reg.RegisterKernel(NativeKernelId::kStrNotILike, "str.not_ilike", LikeKernelFn<true, true>, kStrThrow,
					   LikeSelectFn<true, true>);
	reg.RegisterKernel(NativeKernelId::kStrPrefixLike, "str.prefix_like", PrefixLikeKernelFn, kStrNoThrow,
					   PrefixLikeSelectFn);
	reg.RegisterKernel(NativeKernelId::kStrPrefixSlice, "str.prefix_slice", PrefixSliceKernelFn, kStrThrow);
	reg.RegisterKernel(NativeKernelId::kStrSubstring, "str.substring", SubstringKernelFn, kStrThrow);
	reg.RegisterKernel(NativeKernelId::kStrLength, "str.length", StringLengthKernelFn<false>, kStrThrow);
	reg.RegisterKernel(NativeKernelId::kStrByteLen, "str.byte_len", StringLengthKernelFn<true>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrBtrim, "str.btrim", TrimKernelFn<0>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrLtrim, "str.ltrim", TrimKernelFn<1>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrRtrim, "str.rtrim", TrimKernelFn<2>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrReplace, "str.replace", ReplaceKernelFn, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrLower, "str.lower_ascii", CaseFoldAsciiKernelFn<true>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrUpper, "str.upper_ascii", CaseFoldAsciiKernelFn<false>, kStrNoThrow);
	reg.RegisterKernel(NativeKernelId::kStrConcat, "str.concat", ConcatKernelFn, kStrNoThrow);

	reg.RegisterOverload("like", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN,
						 NativeKernelId::kStrLike);
	reg.RegisterOverload("ilike", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN,
						 NativeKernelId::kStrILike);
	reg.RegisterOverload("not_like", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN,
						 NativeKernelId::kStrNotLike);
	reg.RegisterOverload("not_ilike", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN,
						 NativeKernelId::kStrNotILike);
	reg.RegisterOverload("length", {LogicalTypeId::VARCHAR}, LogicalTypeId::INTEGER, NativeKernelId::kStrLength);
	reg.RegisterOverload("octet_length", {LogicalTypeId::VARCHAR}, LogicalTypeId::INTEGER, NativeKernelId::kStrByteLen);
	reg.RegisterOverload("lower", {LogicalTypeId::VARCHAR}, LogicalTypeId::VARCHAR, NativeKernelId::kStrLower);
	reg.RegisterOverload("upper", {LogicalTypeId::VARCHAR}, LogicalTypeId::VARCHAR, NativeKernelId::kStrUpper);
	reg.RegisterOverload("concat", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::VARCHAR,
						 NativeKernelId::kStrConcat);
}

}  // namespace yaap::core::kernels
