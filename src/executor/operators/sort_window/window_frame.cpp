#include "common/yaap_atomics.hpp"
#include "operators/sort_window/window_frame.hpp"

#include "common/exec_host_ops.hpp"

namespace pg_yaap::pipeline::window_detail {

namespace {

inline bool
InRangeInt64(int64_t val,
             const yaap::core::WindowRangeOffset &off,
             int64_t base,
             bool sub,
             bool less) noexcept
{
	const NumericWideInt v = WideIntFromInt64(val);
	const NumericWideInt b = WideIntFromInt64(base);
	const NumericWideInt o = WideIntFromInt64(off.i64_val);
	const NumericWideInt bound = sub ? (b - o) : (b + o);
	return less ? (v <= bound) : (v >= bound);
}

inline bool
InRangeFloat64(double val,
               const yaap::core::WindowRangeOffset &off,
               double base,
               bool sub,
               bool less) noexcept
{
	if (std::isnan(val))
		return std::isnan(base) ? true : !less;
	if (std::isnan(base))
		return less;
	const double offset = (off.kind == yaap::core::WindowRangeOffsetKind::FLOAT64)
		? off.f64_val
		: static_cast<double>(off.i64_val);
	if (std::isinf(offset) && std::isinf(base) && (sub ? base > 0.0 : base < 0.0))
		return true;
	const double bound = sub ? (base - offset) : (base + offset);
	return less ? (val <= bound) : (val >= bound);
}

inline bool
InRangeDecimal(NumericWideInt val,
               int8_t val_scale,
               const yaap::core::WindowRangeOffset &off,
               NumericWideInt base,
               bool sub,
               bool less) noexcept
{
	const auto v_cls = yaap::core::DecimalClassify(val);
	const auto b_cls = yaap::core::DecimalClassify(base);
	if (v_cls == yaap::core::DecimalSpecial::kNaN)
		return (b_cls == yaap::core::DecimalSpecial::kNaN) ? true : !less;
	if (b_cls == yaap::core::DecimalSpecial::kNaN)
		return less;

	if (off.inf_sign > 0)
	{
		if (sub ? (b_cls == yaap::core::DecimalSpecial::kPosInf)
		        : (b_cls == yaap::core::DecimalSpecial::kNegInf))
			return true;
		if (sub)
			return less ? (v_cls == yaap::core::DecimalSpecial::kNegInf) : true;
		return less ? true : (v_cls == yaap::core::DecimalSpecial::kPosInf);
	}

	if (v_cls != yaap::core::DecimalSpecial::kNone ||
	    b_cls != yaap::core::DecimalSpecial::kNone)
	{
		return less ? (val <= base) : (val >= base);
	}

	const bool le_cmp = (val <= base);
	const bool ge_cmp = (val >= base);
	if (sub)
	{
		if (!less && ge_cmp)
			return true;
		if (less && !le_cmp)
			return false;
	}
	else
	{
		if (less && le_cmp)
			return true;
		if (!less && !ge_cmp)
			return false;
	}

	const NumericWideInt off_wide = (off.kind == yaap::core::WindowRangeOffsetKind::DECIMAL_WIDE)
		? off.wide_val
		: WideIntFromInt64(off.i64_val);
	const int off_scale = (off.kind == yaap::core::WindowRangeOffsetKind::DECIMAL_WIDE)
		? static_cast<int>(off.decimal_scale)
		: 0;
	const bool want_diff_le = (sub != less);

	const __uint128_t diff = le_cmp
		? (static_cast<__uint128_t>(base) - static_cast<__uint128_t>(val))
		: (static_cast<__uint128_t>(val) - static_cast<__uint128_t>(base));
	__uint128_t u_off = static_cast<__uint128_t>(off_wide);
	const int vs = static_cast<int>(val_scale);
	if (off_scale == vs)
		return want_diff_le ? (diff <= u_off) : (diff >= u_off);
	if (off_scale < vs)
	{
		const int steps = vs - off_scale;
		const __uint128_t max_u128 = ~static_cast<__uint128_t>(0);
		for (int s = 0; s < steps; ++s)
		{
			if (u_off > max_u128 / 10u)
				return want_diff_le;
			u_off *= 10u;
		}
		return want_diff_le ? (diff <= u_off) : (diff >= u_off);
	}
	const int steps = off_scale - vs;
	__uint128_t pow10 = 1;
	for (int s = 0; s < steps; ++s)
	{
		if (pow10 > (~static_cast<__uint128_t>(0)) / 10u)
			return want_diff_le ? (diff == 0) : false;
		pow10 *= 10u;
	}
	const __uint128_t q = u_off / pow10;
	const __uint128_t r = u_off % pow10;
	if (r == 0)
		return want_diff_le ? (diff <= q) : (diff >= q);
	return want_diff_le ? (diff <= q) : (diff > q);
}

}  // namespace

bool
WindowRowInRange(const TupleDataLayout *layout,
                 const WindowFuncDesc &wf,
                 uint16_t ord_col_idx,
                 const WindowRowPtr &val_row,
                 const WindowRowPtr &base_row,
                 const yaap::core::WindowRangeOffset &off,
                 bool sub,
                 bool less)
{
	bool val_null = false;
	bool base_null = false;
	switch (off.kind)
	{
		case yaap::core::WindowRangeOffsetKind::INT64:
		{
			if (wf.order_key_is_decimal != 0)
			{
				const NumericWideInt v = ReadRowAsWideInt(layout, ord_col_idx, val_row, val_null);
				const NumericWideInt b = ReadRowAsWideInt(layout, ord_col_idx, base_row, base_null);
				return InRangeDecimal(v, wf.order_key_scale, off, b, sub, less);
			}
			const int64_t v = ReadRowAsInt64(layout, ord_col_idx, val_row, val_null);
			const int64_t b = ReadRowAsInt64(layout, ord_col_idx, base_row, base_null);
			return InRangeInt64(v, off, b, sub, less);
		}
		case yaap::core::WindowRangeOffsetKind::DECIMAL_WIDE:
		{
			const NumericWideInt v = ReadRowAsWideInt(layout, ord_col_idx, val_row, val_null);
			const NumericWideInt b = ReadRowAsWideInt(layout, ord_col_idx, base_row, base_null);
			return InRangeDecimal(v, wf.order_key_scale, off, b, sub, less);
		}
		case yaap::core::WindowRangeOffsetKind::FLOAT64:
		{
			const double v = ReadRowAsDouble(layout, ord_col_idx, val_row, val_null);
			const double b = ReadRowAsDouble(layout, ord_col_idx, base_row, base_null);
			return InRangeFloat64(v, off, b, sub, less);
		}
		case yaap::core::WindowRangeOffsetKind::INTERVAL:
		{
			const int64_t v = ReadRowAsInt64(layout, ord_col_idx, val_row, val_null);
			const int64_t b = ReadRowAsInt64(layout, ord_col_idx, base_row, base_null);
			return pg_yaap::host_ops::WindowKeyInRangeInterval(
				static_cast<uint32_t>(wf.order_key_type_oid), v, b, off.interval_bytes, sub, less);
		}
		default:
			return false;
	}
}

uint8_t
BuildFrameSlices(size_t f_lo,
                 size_t f_hi,
                 size_t cur_row,
                 WindowFrameExcludeDesc excl,
                 const WindowRunPeerInfo *peer_info,
                 size_t run_start,
                 FrameSlice slices[3]) noexcept
{
	if (f_lo >= f_hi)
		return 0;
	if (excl == WindowFrameExcludeDesc::NO_OTHERS)
	{
		slices[0] = FrameSlice{f_lo, f_hi};
		return 1;
	}
	uint8_t n = 0;
	auto push = [&](size_t a, size_t b) {
		if (a < b)
			slices[n++] = FrameSlice{a, b};
	};
	if (excl == WindowFrameExcludeDesc::CURRENT_ROW)
	{
		if (cur_row < f_lo || cur_row >= f_hi)
		{
			push(f_lo, f_hi);
			return n;
		}
		push(f_lo, cur_row);
		push(cur_row + 1, f_hi);
		return n;
	}
	YAAP_ASSERT(peer_info != nullptr);
	const WindowPeerGroup &pg = peer_info->groups[peer_info->row_to_group[cur_row - run_start]];
	if (excl == WindowFrameExcludeDesc::GROUP)
	{
		push(f_lo, std::min(f_hi, pg.start));
		push(std::max(f_lo, pg.end), f_hi);
		return n;
	}
	/* EXCLUDE TIES: exclude [pg.start, cur_row) and (cur_row, pg.end), keeping cur_row if in frame. */
	push(f_lo, std::min(f_hi, pg.start));
	if (f_lo <= cur_row && cur_row < f_hi)
		push(cur_row, cur_row + 1);
	push(std::max(f_lo, pg.end), f_hi);
	return n;
}

}  // namespace pg_yaap::pipeline::window_detail
