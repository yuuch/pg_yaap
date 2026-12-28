#include "functions/kernels/comparison_common.hpp"
#include "types/temporal_compare.hpp"
#include "types/varnumeric_compare.hpp"

#include <algorithm>
#include <cstring>

namespace yaap::core::kernels {

using namespace detail;

namespace {

inline bool
CheckSafeScaledInt64(const int64_t *__restrict vals,
					 const EvalValidityMask *__restrict validity,
					 uint16_t count,
					 int scale_diff,
					 int64_t &mult_out) noexcept
{
	if (scale_diff == 0)
	{
		mult_out = 1;
		return true;
	}
	if (scale_diff < 0 || scale_diff > 12)
		return false;
	if (!Pow10Int64(scale_diff, mult_out))
		return false;
	uint64_t fold = 0;
	if (!ColumnHasNulls(validity, count))
	{
		fold = MaxSignMagnitudeFold(vals, count);
	}
	else
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			if (validity->row_is_valid(i))
				fold |= FoldInt64SignMagnitude(vals[i]);
		}
	}
	const uint64_t mfold = FoldInt64SignMagnitude(mult_out);
	return SignMagnitudeBitsFromFold(fold) + SignMagnitudeBitsFromFold(mfold) <= 61;
}

void
DecimalCmpKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const int l_scale = lhs_op.type.scale;
	const int r_scale = rhs_op.type.scale;
	const int common_scale = std::max(l_scale, r_scale);
	const bool null_aware = (kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);
	const PhysicalType l_bank = lhs_op.BankType();
	const PhysicalType r_bank = rhs_op.BankType();

	if (!null_aware && batch.IsDenseForArithmetic(ctx) &&
		l_bank == PhysicalType::INT64 &&
		r_bank == PhysicalType::INT64 &&
		(lhs_op.type.id == LogicalTypeId::DECIMAL) == (rhs_op.type.id == LogicalTypeId::DECIMAL) &&
		step.out.BankType() == PhysicalType::INT8 &&
		!arena.HasDictionary(lhs_op.slot) &&
		!arena.HasDictionary(rhs_op.slot))
	{
		const uint16_t count = batch.physical_count;
		if (l_const != r_const)
		{
			const StepOperand &col_op = l_const ? rhs_op : lhs_op;
			const StepOperand &cst_op = l_const ? lhs_op : rhs_op;
			const int col_scale = l_const ? r_scale : l_scale;
			const int cst_scale = l_const ? l_scale : r_scale;
			const CmpKind eff_kind = l_const ? FlipCmpKind(kind) : kind;

			if (arena.ConstantIsNull(cst_op.slot))
			{
				EmitBoolConstant(arena, step.out, false, true);
				return;
			}
			const EvalValidityMask *col_v = arena.TryValiditySlot(col_op.slot);
			const bool has_nulls = ColumnHasNulls(col_v, count);
			const int64_t *__restrict cp = arena.EnsureInt64Slot(col_op.slot);
			const int64_t c_orig = arena.ConstantInt64(cst_op.slot);
			int64_t c_scaled = c_orig;
			int64_t col_mult = 1;
			bool fast_ok = false;

			/* -Infinity / Infinity / NaN order the same at every scale: a special
			 * constant is compared as it is (its code must not be rescaled).  The
			 * column is only rescaled when every one of its values survives that,
			 * so a special code in it never is. */
			const bool cst_special = (cst_op.type.id == LogicalTypeId::DECIMAL &&
									  IsDecimalSpecial(c_orig));
			if (col_scale == cst_scale || cst_special)
			{
				fast_ok = true;
			}
			else if (cst_scale < col_scale && col_scale - cst_scale <= 12)
			{
				int64_t m = 1;
				fast_ok = Pow10Int64(col_scale - cst_scale, m) &&
						  !__builtin_mul_overflow(c_orig, m, &c_scaled);
			}
			else if (col_scale < cst_scale &&
					 CheckSafeScaledInt64(cp, col_v, count, cst_scale - col_scale, col_mult))
			{
				fast_ok = true;
			}

			if (fast_ok)
			{
				arena.ClearConstant(step.out.slot);
				EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
				PropagateUnaryNullsKnown(out_v, col_v, has_nulls, count);
				uint8_t *__restrict out_p = arena.EnsureUInt8Slot(step.out.slot);
				if (col_mult == 1)
				{
					FillBoolCmp(count, out_p, eff_kind, [&](uint16_t i) {
						return std::pair<int64_t, int64_t>{cp[i], c_scaled};
					});
				}
				else if (!has_nulls)
				{
					FillBoolCmp(count, out_p, eff_kind, [&](uint16_t i) {
						return std::pair<int64_t, int64_t>{cp[i] * col_mult, c_scaled};
					});
				}
				else
				{
					FillBoolCmp(count, out_p, eff_kind, [&](uint16_t i) {
						const int64_t v = out_v->row_is_valid(i) ? (cp[i] * col_mult) : 0;
						return std::pair<int64_t, int64_t>{v, c_scaled};
					});
				}
				return;
			}
		}
		else if (!l_const && !r_const)
		{
			const EvalValidityMask *l_v = arena.TryValiditySlot(lhs_op.slot);
			const EvalValidityMask *r_v = arena.TryValiditySlot(rhs_op.slot);
			const bool l_has = ColumnHasNulls(l_v, count);
			const bool r_has = ColumnHasNulls(r_v, count);
			const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
			const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
			int64_t l_mult = 1;
			int64_t r_mult = 1;
			const bool fast_ok =
				(l_scale == r_scale) ||
				(l_scale < r_scale && CheckSafeScaledInt64(lp, l_v, count, r_scale - l_scale, l_mult)) ||
				(r_scale < l_scale && CheckSafeScaledInt64(rp, r_v, count, l_scale - r_scale, r_mult));
			if (fast_ok)
			{
				arena.ClearConstant(step.out.slot);
				EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
				const bool any_null = l_has || r_has;
				PropagateBinaryNullsKnown(out_v, l_v, l_has, r_v, r_has, count);
				uint8_t *__restrict out_p = arena.EnsureUInt8Slot(step.out.slot);
				if (l_mult == 1 && r_mult == 1)
				{
					FillBoolCmp(count, out_p, kind, [&](uint16_t i) {
						return std::pair<int64_t, int64_t>{lp[i], rp[i]};
					});
				}
				else if (!any_null)
				{
					FillBoolCmp(count, out_p, kind, [&](uint16_t i) {
						return std::pair<int64_t, int64_t>{lp[i] * l_mult, rp[i] * r_mult};
					});
				}
				else
				{
					FillBoolCmp(count, out_p, kind, [&](uint16_t i) {
						if (out_v->row_is_null(i))
							return std::pair<int64_t, int64_t>{0, 0};
						return std::pair<int64_t, int64_t>{lp[i] * l_mult, rp[i] * r_mult};
					});
				}
				return;
			}
		}
	}

	if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

	struct DecSideReader {
		bool is_const = false;
		int rescale = 0;
		NumericWideInt scale_factor = WideIntFromInt64(1);
		NumericWideInt cval = WideIntFromInt64(0);
		const NumericWideInt *wide = nullptr;
		const int64_t *i64 = nullptr;
		const int32_t *i32 = nullptr;
		const int16_t *i16 = nullptr;
		const uint8_t *u8 = nullptr;
		const uint32_t *u32 = nullptr;
		/* A DECIMAL of the 64-bit bank: -Infinity / Infinity / NaN are coded
		 * there too and become the 128-bit-bank codes when read. */
		bool dec64 = false;

		inline NumericWideInt ReadRaw(uint16_t row) const noexcept
		{
			if (is_const)             return cval;
			if (wide != nullptr)      return wide[row];
			if (i64 != nullptr)       return dec64 ? DecimalWiden(i64[row]) : WideIntFromInt64(i64[row]);
			if (i32 != nullptr)       return WideIntFromInt64(i32[row]);
			if (i16 != nullptr)       return WideIntFromInt64(i16[row]);
			if (u8 != nullptr)        return WideIntFromInt64(u8[row]);
			if (u32 != nullptr)       return WideIntFromInt64(u32[row]);
			return WideIntFromInt64(0);
		}
	};
	auto make_side = [&](const StepOperand &op, bool is_c) -> DecSideReader {
		DecSideReader s;
		s.is_const = is_c;
		s.rescale = (op.type.scale < common_scale) ? (common_scale - op.type.scale) : 0;
		if (s.rescale > 0 && s.rescale <= 38)
			s.scale_factor = Pow10WideUnchecked(s.rescale);
		if (is_c)
		{
			if (!arena.ConstantIsNull(op.slot))
			{
				s.cval = ReadDecimalOperandConst(arena, op);
			}
			return s;
		}
		switch (op.BankType())
		{
			case PhysicalType::INT128: s.wide = arena.TryInt128Slot(op.slot); break;
			case PhysicalType::INT64:  s.i64 = arena.TryInt64Slot(op.slot); break;
			case PhysicalType::INT32:  s.i32 = arena.TryInt32Slot(op.slot); break;
			case PhysicalType::INT16:  s.i16 = arena.TryInt16Slot(op.slot); break;
			case PhysicalType::INT8:   s.u8 = arena.TryUInt8Slot(op.slot); break;
			case PhysicalType::UINT32: s.u32 = arena.TryUInt32Slot(op.slot); break;
			default: break;
		}
		s.dec64 = (op.type.id == LogicalTypeId::DECIMAL && op.BankType() == PhysicalType::INT64);
		return s;
	};
	const DecSideReader lhs_side = make_side(lhs_op, l_const);
	const DecSideReader rhs_side = make_side(rhs_op, r_const);

	ExecuteScalarCmpPair<NumericWideInt>(
		ctx, batch, step, program, kind,
		[&](uint16_t row) -> NumericWideInt { return lhs_side.ReadRaw(row); },
		[&](uint16_t row) -> NumericWideInt { return rhs_side.ReadRaw(row); },
		[&](NumericWideInt l, NumericWideInt r) -> int {
			return CompareScaledDecimalWidePrecomputed(
				l, lhs_side.rescale, lhs_side.scale_factor,
				r, rhs_side.rescale, rhs_side.scale_factor);
		});
}

void
StringBytesCmpKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const bool l_trim = lhs_op.type.TrimsTrailingSpaces();
	const bool r_trim = rhs_op.type.TrimsTrailingSpaces();
	const bool eq_ne_only =
		(kind == CmpKind::EQ || kind == CmpKind::NE ||
		 kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);
	const uint16_t count = batch.physical_count;

	const InputView<EvalStringRef> l = ExtractInputView<EvalStringRef>(arena, lhs_op, count);
	const InputView<EvalStringRef> r = ExtractInputView<EvalStringRef>(arena, rhs_op, count);

	/* Prefix-accelerated EQ/NE fast path for column-vs-constant strings/bpchar. */
	if ((kind == CmpKind::EQ || kind == CmpKind::NE) &&
		l.is_const != r.is_const &&
		step.out.BankType() == PhysicalType::INT8)
	{
		const InputView<EvalStringRef> &col = l.is_const ? r : l;
		const InputView<EvalStringRef> &cst = l.is_const ? l : r;
		if (cst.is_const_null)
		{
			if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
			{
				EmitBoolConstant(arena, step.out, false, true);
				return;
			}
			arena.ClearConstant(step.out.slot);
			EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
			batch.ForEachActiveRow(ctx, [&](uint16_t row) { out_v->set_null(row); });
			return;
		}
		const EvalStringRef rr = cst.const_val;
		const char *rp = batch.GetStringPtr(rr);
		const bool col_trim = l.is_const ? r_trim : l_trim;
		const bool cst_trim = l.is_const ? l_trim : r_trim;
		const uint32_t rlen = cst_trim ? TrimTrailingSpacesLen(rp ? rp : "", rr.len) : rr.len;
		const bool cst_ends_space = (rlen > 0 && rp != nullptr && rp[rlen - 1] == ' ');
		arena.ClearConstant(step.out.slot);
		EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
		const EvalStringRef *__restrict refs = col.data;
		uint8_t *__restrict out_p = arena.EnsureUInt8Slot(step.out.slot);
		const uint8_t t_val = (kind == CmpKind::EQ) ? 1u : 0u;
		const uint8_t f_val = static_cast<uint8_t>(1u - t_val);

		uint32_t prefix_mask = 0;
		if (rlen > 0)
			std::memset(&prefix_mask, 0xff, std::min<uint32_t>(rlen, EvalStringRef::kPrefixLength));
		const uint32_t r_masked_prefix = rr.prefix_u32_le() & prefix_mask;
		const EvalStringRef inline_target = (!col_trim && rlen <= EvalStringRef::kInlineLength)
			? EvalStringRef::MakeInline(rp, rlen)
			: EvalStringRef{};
		const uint64_t target_w0 = inline_target.word0();
		const uint64_t target_w1 = inline_target.word1();

		auto check_eq = [&](const EvalStringRef &lr) noexcept -> bool {
			if (!col_trim)
			{
				if (rlen <= EvalStringRef::kInlineLength)
					return lr.word0() == target_w0 && lr.word1() == target_w1;
				if (lr.len != rlen || lr.prefix_u32_le() != r_masked_prefix)
					return false;
				const char *lp = lr.external_ptr();
				return lp != nullptr && std::memcmp(lp + EvalStringRef::kPrefixLength,
													 rp + EvalStringRef::kPrefixLength,
													 rlen - EvalStringRef::kPrefixLength) == 0;
			}
			if (cst_ends_space)
				return false;
			if (lr.len < rlen)
				return false;
			if (rlen == 0)
			{
				if (lr.len == 0)
					return true;
				const char *lp = batch.GetStringPtr(lr);
				return TrimTrailingSpacesLen(lp ? lp : "", lr.len) == 0;
			}
			if (((lr.prefix_u32_le() ^ r_masked_prefix) & prefix_mask) != 0)
				return false;
			if (lr.len == rlen)
			{
				if (rlen <= EvalStringRef::kPrefixLength)
					return true;
				const char *lp = batch.GetStringPtr(lr);
				return lp != nullptr && std::memcmp(lp + EvalStringRef::kPrefixLength,
													 rp + EvalStringRef::kPrefixLength,
													 rlen - EvalStringRef::kPrefixLength) == 0;
			}
			const char *lp = batch.GetStringPtr(lr);
			if (lp == nullptr)
				return false;
			if (rlen > EvalStringRef::kPrefixLength &&
				std::memcmp(lp + EvalStringRef::kPrefixLength,
							rp + EvalStringRef::kPrefixLength,
							rlen - EvalStringRef::kPrefixLength) != 0)
				return false;
			return TrimTrailingSpacesLen(lp + rlen, lr.len - rlen) == 0;
		};

		if (batch.IsDenseFlat(ctx))
		{
			PropagateUnaryNullsKnown(out_v, col.validity, col.has_nulls, count);
			if (!col.has_nulls)
			{
				for (uint16_t i = 0; i < count; ++i)
					out_p[i] = check_eq(refs[i]) ? t_val : f_val;
			}
			else
			{
				for (uint16_t i = 0; i < count; ++i)
				{
					if (out_v->row_is_null(i))
						continue;
					out_p[i] = check_eq(refs[i]) ? t_val : f_val;
				}
			}
			return;
		}
		if (ctx.active_rows_override != nullptr || ctx.partial_selection)
		{
			if (!col.has_nulls)
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t i) {
					out_v->set_valid(i);
					out_p[i] = check_eq(refs[i]) ? t_val : f_val;
				});
			}
			else
			{
				const EvalValidityMask *cv = col.validity;
				batch.ForEachActiveRow(ctx, [&](uint16_t i) {
					const bool is_n = cv->row_is_null(i);
					out_v->set_row_null(i, is_n);
					if (!is_n)
						out_p[i] = check_eq(refs[i]) ? t_val : f_val;
				});
			}
			return;
		}
		if (batch.has_selection)
		{
			const uint16_t *__restrict rows = batch.sel_rows;
			const uint16_t n = batch.sel_count;
			if (!col.has_nulls)
			{
				out_v->set_all_valid();
				for (uint16_t k = 0; k < n; ++k)
				{
					const uint16_t i = rows[k];
					out_p[i] = check_eq(refs[i]) ? t_val : f_val;
				}
			}
			else
			{
				const EvalValidityMask *cv = col.validity;
				for (uint16_t k = 0; k < n; ++k)
				{
					const uint16_t i = rows[k];
					const bool is_n = cv->row_is_null(i);
					out_v->set_row_null(i, is_n);
					if (!is_n)
						out_p[i] = check_eq(refs[i]) ? t_val : f_val;
				}
			}
			return;
		}
	}

	auto cmp_refs = [&](const EvalStringRef &lr, const EvalStringRef &rr) -> int {
		const char *lp = batch.GetStringPtr(lr);
		const char *rp = batch.GetStringPtr(rr);
		const uint32_t llen = l_trim ? TrimTrailingSpacesLen(lp ? lp : "", lr.len) : lr.len;
		const uint32_t rlen = r_trim ? TrimTrailingSpacesLen(rp ? rp : "", rr.len) : rr.len;
		if (eq_ne_only)
		{
			if (llen != rlen)
				return 1;
			if (llen == 0)
				return 0;
			if (((!l_trim && !r_trim) || llen >= EvalStringRef::kPrefixLength) && lr.prefix_u32_le() != rr.prefix_u32_le())
				return 1;
			return std::memcmp(lp, rp, llen) == 0 ? 0 : 1;
		}
		const uint32_t min_len = std::min(llen, rlen);
		if (min_len > 0)
		{
			const int c = std::memcmp(lp, rp, min_len);
			if (c != 0)
				return c;
		}
		return (llen > rlen) - (llen < rlen);
	};

	ExecuteCmpScalarFromViews<EvalStringRef>(ctx, batch, l, r, step.out, kind, cmp_refs);
}

uint16_t
DecimalCmpSelectFn(EvalCtx &ctx,
				   EvalBatch &batch,
				   const SerializedExprStep &step,
				   const ExprProgram &program,
				   uint16_t *out_sel)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const int l_scale = lhs_op.type.scale;
	const int r_scale = rhs_op.type.scale;
	const int common_scale = std::max(l_scale, r_scale);
	const bool null_aware = (kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);
	const PhysicalType l_bank = lhs_op.BankType();
	const PhysicalType r_bank = rhs_op.BankType();

	if (!null_aware &&
		l_bank == PhysicalType::INT64 &&
		r_bank == PhysicalType::INT64 &&
		(lhs_op.type.id == LogicalTypeId::DECIMAL) == (rhs_op.type.id == LogicalTypeId::DECIMAL) &&
		!arena.HasDictionary(lhs_op.slot) &&
		!arena.HasDictionary(rhs_op.slot))
	{
		const uint16_t count = batch.physical_count;
		const bool dense_flat = batch.IsDenseFlat(ctx);
		if (l_const != r_const)
		{
			const StepOperand &col_op = l_const ? rhs_op : lhs_op;
			const StepOperand &cst_op = l_const ? lhs_op : rhs_op;
			const int col_scale = l_const ? r_scale : l_scale;
			const int cst_scale = l_const ? l_scale : r_scale;
			const CmpKind eff_kind = l_const ? FlipCmpKind(kind) : kind;

			if (arena.ConstantIsNull(cst_op.slot))
				return 0;
			const EvalValidityMask *col_v = arena.TryValiditySlot(col_op.slot);
			const bool has_nulls = ColumnHasNulls(col_v, count);
			const int64_t *__restrict cp = arena.EnsureInt64Slot(col_op.slot);
			const int64_t c_orig = arena.ConstantInt64(cst_op.slot);
			int64_t c_scaled = c_orig;
			int64_t col_mult = 1;
			bool fast_ok = false;

			/* -Infinity / Infinity / NaN order the same at every scale: a special
			 * constant is compared as it is (its code must not be rescaled).  The
			 * column is only rescaled when every one of its values survives that,
			 * so a special code in it never is. */
			const bool cst_special = (cst_op.type.id == LogicalTypeId::DECIMAL &&
									  IsDecimalSpecial(c_orig));
			if (col_scale == cst_scale || cst_special)
			{
				fast_ok = true;
			}
			else if (cst_scale < col_scale && col_scale - cst_scale <= 12)
			{
				int64_t m = 1;
				fast_ok = Pow10Int64(col_scale - cst_scale, m) &&
						  !__builtin_mul_overflow(c_orig, m, &c_scaled);
			}
			else if (col_scale < cst_scale &&
					 CheckSafeScaledInt64(cp, col_v, count, cst_scale - col_scale, col_mult))
			{
				fast_ok = true;
			}

			if (fast_ok)
			{
				if (dense_flat)
				{
					if (!has_nulls)
					{
						if (col_mult == 1)
						{
							return SelectDenseBoolCmp(count, out_sel, eff_kind, [&](uint16_t i) {
								return std::pair<int64_t, int64_t>{cp[i], c_scaled};
							});
						}
						return SelectDenseBoolCmp(count, out_sel, eff_kind, [&](uint16_t i) {
							return std::pair<int64_t, int64_t>{cp[i] * col_mult, c_scaled};
						});
					}
					uint16_t out_n = 0;
					for (uint16_t i = 0; i < count; ++i)
					{
						if (col_v->row_is_null(i))
							continue;
						const int64_t lv = cp[i] * col_mult;
						const int cmp = (lv > c_scaled) - (lv < c_scaled);
						if (EvalCmpResult(cmp, eff_kind))
							out_sel[out_n++] = i;
					}
					return out_n;
				}
				if (col_mult == 1)
				{
					return SelectActiveRowsBoolCmp(ctx, batch, col_v, has_nulls, nullptr, false,
						eff_kind, [&](uint16_t i) { return std::pair<int64_t, int64_t>{cp[i], c_scaled}; }, out_sel);
				}
				return SelectActiveRowsBoolCmp(ctx, batch, col_v, has_nulls, nullptr, false,
					eff_kind, [&](uint16_t i) { return std::pair<int64_t, int64_t>{cp[i] * col_mult, c_scaled}; }, out_sel);
			}
		}
		else if (!l_const && !r_const)
		{
			const EvalValidityMask *l_v = arena.TryValiditySlot(lhs_op.slot);
			const EvalValidityMask *r_v = arena.TryValiditySlot(rhs_op.slot);
			const bool l_has = ColumnHasNulls(l_v, count);
			const bool r_has = ColumnHasNulls(r_v, count);
			const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
			const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
			int64_t l_mult = 1;
			int64_t r_mult = 1;
			const bool fast_ok =
				(l_scale == r_scale) ||
				(l_scale < r_scale && CheckSafeScaledInt64(lp, l_v, count, r_scale - l_scale, l_mult)) ||
				(r_scale < l_scale && CheckSafeScaledInt64(rp, r_v, count, l_scale - r_scale, r_mult));
			if (fast_ok)
			{
				if (dense_flat)
				{
					if (!l_has && !r_has)
					{
						if (l_mult == 1 && r_mult == 1)
						{
							return SelectDenseBoolCmp(count, out_sel, kind, [&](uint16_t i) {
								return std::pair<int64_t, int64_t>{lp[i], rp[i]};
							});
						}
						return SelectDenseBoolCmp(count, out_sel, kind, [&](uint16_t i) {
							return std::pair<int64_t, int64_t>{lp[i] * l_mult, rp[i] * r_mult};
						});
					}
					uint16_t out_n = 0;
					for (uint16_t i = 0; i < count; ++i)
					{
						if ((l_has && l_v->row_is_null(i)) || (r_has && r_v->row_is_null(i)))
							continue;
						const int64_t lv = lp[i] * l_mult;
						const int64_t rv = rp[i] * r_mult;
						const int cmp = (lv > rv) - (lv < rv);
						if (EvalCmpResult(cmp, kind))
							out_sel[out_n++] = i;
					}
					return out_n;
				}
				if (l_mult == 1 && r_mult == 1)
				{
					return SelectActiveRowsBoolCmp(ctx, batch, l_v, l_has, r_v, r_has,
						kind, [&](uint16_t i) { return std::pair<int64_t, int64_t>{lp[i], rp[i]}; }, out_sel);
				}
				return SelectActiveRowsBoolCmp(ctx, batch, l_v, l_has, r_v, r_has,
					kind, [&](uint16_t i) { return std::pair<int64_t, int64_t>{lp[i] * l_mult, rp[i] * r_mult}; }, out_sel);
			}
		}
	}

	if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

	struct DecSideReader {
		bool is_const = false;
		int rescale = 0;
		NumericWideInt scale_factor = WideIntFromInt64(1);
		NumericWideInt cval = WideIntFromInt64(0);
		const NumericWideInt *wide = nullptr;
		const int64_t *i64 = nullptr;
		const int32_t *i32 = nullptr;
		const int16_t *i16 = nullptr;
		const uint8_t *u8 = nullptr;
		const uint32_t *u32 = nullptr;
		/* A DECIMAL of the 64-bit bank: -Infinity / Infinity / NaN are coded
		 * there too and become the 128-bit-bank codes when read. */
		bool dec64 = false;

		inline NumericWideInt ReadRaw(uint16_t row) const noexcept
		{
			if (is_const)             return cval;
			if (wide != nullptr)      return wide[row];
			if (i64 != nullptr)       return dec64 ? DecimalWiden(i64[row]) : WideIntFromInt64(i64[row]);
			if (i32 != nullptr)       return WideIntFromInt64(i32[row]);
			if (i16 != nullptr)       return WideIntFromInt64(i16[row]);
			if (u8 != nullptr)        return WideIntFromInt64(u8[row]);
			if (u32 != nullptr)       return WideIntFromInt64(u32[row]);
			return WideIntFromInt64(0);
		}
	};
	auto make_side = [&](const StepOperand &op, bool is_c) -> DecSideReader {
		DecSideReader s;
		s.is_const = is_c;
		s.rescale = (op.type.scale < common_scale) ? (common_scale - op.type.scale) : 0;
		if (s.rescale > 0 && s.rescale <= 38)
			s.scale_factor = Pow10WideUnchecked(s.rescale);
		if (is_c)
		{
			if (!arena.ConstantIsNull(op.slot))
			{
				s.cval = ReadDecimalOperandConst(arena, op);
			}
			return s;
		}
		switch (op.BankType())
		{
			case PhysicalType::INT128: s.wide = arena.TryInt128Slot(op.slot); break;
			case PhysicalType::INT64:  s.i64 = arena.TryInt64Slot(op.slot); break;
			case PhysicalType::INT32:  s.i32 = arena.TryInt32Slot(op.slot); break;
			case PhysicalType::INT16:  s.i16 = arena.TryInt16Slot(op.slot); break;
			case PhysicalType::INT8:   s.u8 = arena.TryUInt8Slot(op.slot); break;
			case PhysicalType::UINT32: s.u32 = arena.TryUInt32Slot(op.slot); break;
			default: break;
		}
		s.dec64 = (op.type.id == LogicalTypeId::DECIMAL && op.BankType() == PhysicalType::INT64);
		return s;
	};
	const DecSideReader lhs_side = make_side(lhs_op, l_const);
	const DecSideReader rhs_side = make_side(rhs_op, r_const);

	return SelectScalarCmpPair<NumericWideInt>(
		ctx, batch, step, program, kind,
		[&](uint16_t row) -> NumericWideInt { return lhs_side.ReadRaw(row); },
		[&](uint16_t row) -> NumericWideInt { return rhs_side.ReadRaw(row); },
		[&](NumericWideInt l, NumericWideInt r) -> int {
			return CompareScaledDecimalWidePrecomputed(
				l, lhs_side.rescale, lhs_side.scale_factor,
				r, rhs_side.rescale, rhs_side.scale_factor);
		},
		out_sel);
}

uint16_t
StringBytesCmpSelectFn(EvalCtx &ctx,
					   EvalBatch &batch,
					   const SerializedExprStep &step,
					   const ExprProgram &program,
					   uint16_t *out_sel)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const bool l_trim = lhs_op.type.TrimsTrailingSpaces();
	const bool r_trim = rhs_op.type.TrimsTrailingSpaces();
	const bool eq_ne_only =
		(kind == CmpKind::EQ || kind == CmpKind::NE ||
		 kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);
	const uint16_t count = batch.physical_count;

	const InputView<EvalStringRef> l = ExtractInputView<EvalStringRef>(arena, lhs_op, count);
	const InputView<EvalStringRef> r = ExtractInputView<EvalStringRef>(arena, rhs_op, count);

	if ((kind == CmpKind::EQ || kind == CmpKind::NE) &&
		l.is_const != r.is_const)
	{
		const InputView<EvalStringRef> &col = l.is_const ? r : l;
		const InputView<EvalStringRef> &cst = l.is_const ? l : r;
		if (cst.is_const_null)
			return 0;

		const EvalStringRef rr = cst.const_val;
		const char *rp = batch.GetStringPtr(rr);
		const bool col_trim = l.is_const ? r_trim : l_trim;
		const bool cst_trim = l.is_const ? l_trim : r_trim;
		const uint32_t rlen = cst_trim ? TrimTrailingSpacesLen(rp ? rp : "", rr.len) : rr.len;
		const bool cst_ends_space = (rlen > 0 && rp != nullptr && rp[rlen - 1] == ' ');
		const EvalStringRef *__restrict refs = col.data;
		const bool want_eq = (kind == CmpKind::EQ);

		uint32_t prefix_mask = 0;
		if (rlen > 0)
			std::memset(&prefix_mask, 0xff, std::min<uint32_t>(rlen, EvalStringRef::kPrefixLength));
		const uint32_t r_masked_prefix = rr.prefix_u32_le() & prefix_mask;
		const EvalStringRef inline_target = (!col_trim && rlen <= EvalStringRef::kInlineLength)
			? EvalStringRef::MakeInline(rp, rlen)
			: EvalStringRef{};
		const uint64_t target_w0 = inline_target.word0();
		const uint64_t target_w1 = inline_target.word1();

		auto check_eq = [&](const EvalStringRef &lr) noexcept -> bool {
			if (!col_trim)
			{
				if (rlen <= EvalStringRef::kInlineLength)
					return lr.word0() == target_w0 && lr.word1() == target_w1;
				if (lr.len != rlen || lr.prefix_u32_le() != r_masked_prefix)
					return false;
				const char *lp = lr.external_ptr();
				return lp != nullptr && std::memcmp(lp + EvalStringRef::kPrefixLength,
													 rp + EvalStringRef::kPrefixLength,
													 rlen - EvalStringRef::kPrefixLength) == 0;
			}
			if (cst_ends_space)
				return false;
			if (lr.len < rlen)
				return false;
			if (rlen == 0)
			{
				if (lr.len == 0)
					return true;
				const char *lp = batch.GetStringPtr(lr);
				return TrimTrailingSpacesLen(lp ? lp : "", lr.len) == 0;
			}
			if (((lr.prefix_u32_le() ^ r_masked_prefix) & prefix_mask) != 0)
				return false;
			if (lr.len == rlen)
			{
				if (rlen <= EvalStringRef::kPrefixLength)
					return true;
				const char *lp = batch.GetStringPtr(lr);
				return lp != nullptr && std::memcmp(lp + EvalStringRef::kPrefixLength,
													 rp + EvalStringRef::kPrefixLength,
													 rlen - EvalStringRef::kPrefixLength) == 0;
			}
			const char *lp = batch.GetStringPtr(lr);
			if (lp == nullptr)
				return false;
			if (rlen > EvalStringRef::kPrefixLength &&
				std::memcmp(lp + EvalStringRef::kPrefixLength,
							rp + EvalStringRef::kPrefixLength,
							rlen - EvalStringRef::kPrefixLength) != 0)
				return false;
			return TrimTrailingSpacesLen(lp + rlen, lr.len - rlen) == 0;
		};

		uint16_t out_n = 0;
		const EvalValidityMask *cv = col.validity;
		if (batch.IsDenseFlat(ctx))
		{
			if (!col.has_nulls)
			{
				for (uint16_t i = 0; i < count; ++i)
				{
					if (check_eq(refs[i]) == want_eq)
						out_sel[out_n++] = i;
				}
			}
			else
			{
				for (uint16_t i = 0; i < count; ++i)
				{
					if (cv->row_is_valid(i) && (check_eq(refs[i]) == want_eq))
						out_sel[out_n++] = i;
				}
			}
			return out_n;
		}
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (col.has_nulls && cv->row_is_null(row))
				return;
			if (check_eq(refs[row]) == want_eq)
				out_sel[out_n++] = row;
		});
		return out_n;
	}

	auto cmp_refs = [&](const EvalStringRef &lr, const EvalStringRef &rr) -> int {
		const char *lp = batch.GetStringPtr(lr);
		const char *rp = batch.GetStringPtr(rr);
		const uint32_t llen = l_trim ? TrimTrailingSpacesLen(lp ? lp : "", lr.len) : lr.len;
		const uint32_t rlen = r_trim ? TrimTrailingSpacesLen(rp ? rp : "", rr.len) : rr.len;
		if (eq_ne_only)
		{
			if (llen != rlen)
				return 1;
			if (llen == 0)
				return 0;
			if (((!l_trim && !r_trim) || llen >= EvalStringRef::kPrefixLength) && lr.prefix_u32_le() != rr.prefix_u32_le())
				return 1;
			return std::memcmp(lp, rp, llen) == 0 ? 0 : 1;
		}
		const uint32_t min_len = std::min(llen, rlen);
		if (min_len > 0)
		{
			const int c = std::memcmp(lp, rp, min_len);
			if (c != 0)
				return c;
		}
		return (llen > rlen) - (llen < rlen);
	};

	return SelectCmpScalarFromViews<EvalStringRef>(ctx, batch, l, r, kind, cmp_refs, out_sel);
}

template <int (*CmpFn)(const char *, uint32_t, const char *, uint32_t) noexcept>
void
TemporalBytesCmpKernelFn(EvalCtx &ctx,
						 EvalBatch &batch,
						 const SerializedExprStep &step,
						 const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;
	const InputView<EvalStringRef> l = ExtractInputView<EvalStringRef>(arena, lhs_op, count);
	const InputView<EvalStringRef> r = ExtractInputView<EvalStringRef>(arena, rhs_op, count);
	auto cmp_refs = [&](const EvalStringRef &lr, const EvalStringRef &rr) -> int {
		const char *lp = batch.GetStringPtr(lr);
		const char *rp = batch.GetStringPtr(rr);
		return CmpFn(lp, lr.len, rp, rr.len);
	};
	ExecuteCmpScalarFromViews<EvalStringRef>(ctx, batch, l, r, step.out, kind, cmp_refs);
}

template <int (*CmpFn)(const char *, uint32_t, const char *, uint32_t) noexcept>
uint16_t
TemporalBytesCmpSelectFn(EvalCtx &ctx,
						 EvalBatch &batch,
						 const SerializedExprStep &step,
						 const ExprProgram &program,
						 uint16_t *out_sel)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;
	const InputView<EvalStringRef> l = ExtractInputView<EvalStringRef>(arena, lhs_op, count);
	const InputView<EvalStringRef> r = ExtractInputView<EvalStringRef>(arena, rhs_op, count);
	auto cmp_refs = [&](const EvalStringRef &lr, const EvalStringRef &rr) -> int {
		const char *lp = batch.GetStringPtr(lr);
		const char *rp = batch.GetStringPtr(rr);
		return CmpFn(lp, lr.len, rp, rr.len);
	};
	return SelectCmpScalarFromViews<EvalStringRef>(ctx, batch, l, r, kind, cmp_refs, out_sel);
}

}  // namespace

namespace detail {

void CmpDecimalKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program) {
	DecimalCmpKernelFn(ctx, batch, step, program);
}
uint16_t CmpDecimalSelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel) {
	return DecimalCmpSelectFn(ctx, batch, step, program, out_sel);
}
void CmpStringBytesKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program) {
	StringBytesCmpKernelFn(ctx, batch, step, program);
}
uint16_t CmpStringBytesSelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel) {
	return StringBytesCmpSelectFn(ctx, batch, step, program, out_sel);
}
void CmpIntervalKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program) {
	TemporalBytesCmpKernelFn<CompareIntervalBytes>(ctx, batch, step, program);
}
uint16_t CmpIntervalSelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel) {
	return TemporalBytesCmpSelectFn<CompareIntervalBytes>(ctx, batch, step, program, out_sel);
}
void CmpTimetzKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program) {
	TemporalBytesCmpKernelFn<CompareTimetzBytes>(ctx, batch, step, program);
}
uint16_t CmpTimetzSelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel) {
	return TemporalBytesCmpSelectFn<CompareTimetzBytes>(ctx, batch, step, program, out_sel);
}
void CmpVarNumericKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program) {
	TemporalBytesCmpKernelFn<CompareVarNumericBytes>(ctx, batch, step, program);
}
uint16_t CmpVarNumericSelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel) {
	return TemporalBytesCmpSelectFn<CompareVarNumericBytes>(ctx, batch, step, program, out_sel);
}

}  // namespace detail

}  // namespace yaap::core::kernels
