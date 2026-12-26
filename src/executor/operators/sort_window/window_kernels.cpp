#include "operators/sort_window/window_kernels.hpp"

#include <limits>
#include "postgres/compat/pg_cpp_guard.hpp"
#include "common/exec_host_ops.hpp"

namespace pg_yaap::pipeline::window_detail {

void
EvaluateWindowFuncOnRun(const TupleDataLayout *layout,
                        const SortKeyDesc *order_keys,
                        uint16_t n_order_keys,
                        const WindowFuncDesc &wf,
                        const PgVector<WindowRowPtr> &rows,
                        size_t run_start,
                        size_t run_end,
                        const WindowRunPeerInfo *peer_info,
                        WindowAccelScratch &accel,
                        WindowFuncOutputCol &out)
{
	const size_t run_len = run_end - run_start;
	if (run_len == 0)
		return;

	switch (wf.kind)
	{
		case WindowFuncKind::ROW_NUMBER:
		{
			for (size_t i = run_start; i < run_end; ++i)
			{
				out.int64_vals[i] = static_cast<int64_t>(i - run_start + 1);
				out.nulls[i] = 0;
			}
			return;
		}
		case WindowFuncKind::RANK:
		{
			size_t peer_start = run_start;
			for (size_t i = run_start; i < run_end; ++i)
			{
				if (i > run_start &&
					!SameOrderKeys(layout, order_keys, n_order_keys, rows[i - 1], rows[i]))
					peer_start = i;
				out.int64_vals[i] = static_cast<int64_t>(peer_start - run_start + 1);
				out.nulls[i] = 0;
			}
			return;
		}
		case WindowFuncKind::DENSE_RANK:
		{
			int64_t dr = 1;
			for (size_t i = run_start; i < run_end; ++i)
			{
				if (i > run_start &&
					!SameOrderKeys(layout, order_keys, n_order_keys, rows[i - 1], rows[i]))
					++dr;
				out.int64_vals[i] = dr;
				out.nulls[i] = 0;
			}
			return;
		}
		case WindowFuncKind::LAG:
		case WindowFuncKind::LEAD:
		{
			const int64_t step = (wf.kind == WindowFuncKind::LAG) ? -wf.lag_offset : wf.lag_offset;
			for (size_t i = run_start; i < run_end; ++i)
			{
				const int64_t target = static_cast<int64_t>(i) + step;
				if (target >= static_cast<int64_t>(run_start) && target < static_cast<int64_t>(run_end))
				{
					CopyRowValueToOutput(layout, wf.arg_col_idx, rows[static_cast<size_t>(target)],
						wf.out_storage_phys, wf.out_is_decimal != 0, out, i);
				}
				else if (wf.default_col_idx != UINT16_MAX)
				{
					CopyRowValueToOutput(layout, wf.default_col_idx, rows[i],
						wf.out_storage_phys, wf.out_is_decimal != 0, out, i);
				}
				else
				{
					out.nulls[i] = 1;
				}
			}
			return;
		}
		case WindowFuncKind::NTILE:
		{
			int64_t ntile = 0;
			int64_t rows_per_bucket = 0;
			int64_t boundary = 0;
			int64_t remainder = 0;
			const int64_t total = static_cast<int64_t>(run_len);
			for (size_t i = run_start; i < run_end; ++i)
			{
				if (ntile == 0)
				{
					bool is_null = false;
					const int64_t nbuckets = ReadRowAsInt64(layout, wf.arg_col_idx, rows[i], is_null);
					if (is_null)
					{
						out.nulls[i] = 1;
						continue;
					}
					if (nbuckets <= 0)
						YAAP_ERROR_CODE(ERRCODE_INVALID_ARGUMENT_FOR_NTILE,
						                "argument of ntile must be greater than zero");
					ntile = 1;
					rows_per_bucket = 0;
					boundary = total / nbuckets;
					if (boundary <= 0)
					{
						boundary = 1;
					}
					else
					{
						remainder = total % nbuckets;
						if (remainder != 0)
							boundary++;
					}
				}
				rows_per_bucket++;
				if (boundary < rows_per_bucket)
				{
					if (remainder != 0 && ntile == remainder)
					{
						remainder = 0;
						boundary -= 1;
					}
					ntile += 1;
					rows_per_bucket = 1;
				}
				out.int64_vals[i] = ntile;
				out.nulls[i] = 0;
			}
			return;
		}
		case WindowFuncKind::PERCENT_RANK:
		{
			if (run_len <= 1)
			{
				for (size_t i = run_start; i < run_end; ++i)
				{
					out.double_vals[i] = 0.0;
					out.nulls[i] = 0;
				}
				return;
			}
			Assert(peer_info != nullptr);
			const double denom = static_cast<double>(run_len - 1);
			for (const WindowPeerGroup &pg : peer_info->groups)
			{
				const double val = static_cast<double>(pg.start - run_start) / denom;
				for (size_t i = pg.start; i < pg.end; ++i)
				{
					out.double_vals[i] = val;
					out.nulls[i] = 0;
				}
			}
			return;
		}
		case WindowFuncKind::CUME_DIST:
		{
			Assert(peer_info != nullptr);
			const double denom = static_cast<double>(run_len);
			for (const WindowPeerGroup &pg : peer_info->groups)
			{
				const double val = static_cast<double>(pg.end - run_start) / denom;
				for (size_t i = pg.start; i < pg.end; ++i)
				{
					out.double_vals[i] = val;
					out.nulls[i] = 0;
				}
			}
			return;
		}
		default:
			break;
	}

	/* Frame-based window functions: SUM, COUNT, AVG, MIN, MAX, FIRST_VALUE, LAST_VALUE, NTH_VALUE */
	const bool is_value_func =
		(wf.kind == WindowFuncKind::FIRST_VALUE ||
		 wf.kind == WindowFuncKind::LAST_VALUE ||
		 wf.kind == WindowFuncKind::NTH_VALUE);
	const bool can_copy_peer =
		(wf.frame_exclude == WindowFrameExcludeDesc::NO_OTHERS &&
		 wf.kind != WindowFuncKind::NTH_VALUE);

	const auto out_bank = yaap::core::CanonicalBankType(wf.out_storage_phys);
	const bool is_double_out =
		(out_bank == yaap::core::PhysicalType::FLOAT32 || out_bank == yaap::core::PhysicalType::FLOAT64);
	const bool is_string_out = (out_bank == yaap::core::PhysicalType::STRING);
	const bool is_numeric_out =
		(out_bank == yaap::core::PhysicalType::INT128 ||
		 (out_bank == yaap::core::PhysicalType::INT64 && wf.out_is_decimal != 0));
	const bool is_decimal_sum = is_numeric_out &&
								(wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG);

	auto row_passes_filter = [&](const uint8_t *row) noexcept -> bool {
		if (wf.filter_col_idx == UINT16_MAX)
			return true;
		if (TupleDataLayoutColumnIsNull(layout, row, wf.filter_col_idx))
			return false;
		const TdcColumnDesc &fc = layout->columns[wf.filter_col_idx];
		uint8_t b = 0;
		std::memcpy(&b, row + fc.offset, sizeof(b));
		return b != 0;
	};

	auto compare_minmax_rows = [&](size_t a, size_t b) -> int {
		if (is_string_out)
			return CompareTdcColumn(layout, wf.arg_col_idx, rows[a], rows[b], true, false, wf.arg_collation_oid);
		if (is_double_out)
		{
			bool na = false;
			bool nb = false;
			const double va = ReadRowAsDouble(layout, wf.arg_col_idx, rows[a], na);
			const double vb = ReadRowAsDouble(layout, wf.arg_col_idx, rows[b], nb);
			return ::yaap::core::kernels::CompareDoublePg(va, vb);
		}
		bool na = false;
		bool nb = false;
		const NumericWideInt va = ReadRowAsWideInt(layout, wf.arg_col_idx, rows[a], na);
		const NumericWideInt vb = ReadRowAsWideInt(layout, wf.arg_col_idx, rows[b], nb);
		return (va < vb) ? -1 : (va > vb ? 1 : 0);
	};
	/* PostgreSQL MIN/MAX transition tie-breaking when cmp == 0:
	 *  - bpchar_smaller / bpchar_larger: (cmp <= 0) ? arg1 : arg2 -> retains first/oldest row.
	 *  - float4/8, text, interval, timetz smaller/larger: (cmp < 0) ? arg1 : arg2 -> overwrites with newer row. */
	const bool minmax_ties_prefer_newer =
		(wf.arg_col_idx < layout->column_count) &&
		((layout->columns[wf.arg_col_idx].flags & kTdcColFlagTrimsTrailingSpaces) == 0);
	auto minmax_should_replace = [&](int cmp) noexcept -> bool {
		if (wf.kind == WindowFuncKind::MIN)
			return minmax_ties_prefer_newer ? (cmp <= 0) : (cmp < 0);
		return minmax_ties_prefer_newer ? (cmp >= 0) : (cmp > 0);
	};
	auto deque_pop_back = [&](size_t cand, size_t cur) -> bool {
		return minmax_should_replace(compare_minmax_rows(cand, cur));
	};
	auto segtree_prefers_idx = [&](size_t cand, size_t cur) -> bool {
		const int cmp = compare_minmax_rows(cand, cur);
		if (cmp != 0)
			return (wf.kind == WindowFuncKind::MIN) ? (cmp < 0) : (cmp > 0);
		return minmax_ties_prefer_newer ? (cand > cur) : (cand < cur);
	};

	/* Lazily built after Fast Path 1 & 2 return; reuse caller-owned PgVector buffers across runs. */
	accel.ResetForFuncRun();
	auto &prefix_cnt_accel   = accel.prefix_cnt;
	auto &prefix_int_accel   = accel.prefix_int;
	auto &dec_seg_accel      = accel.dec_seg;
	auto &minmax_seg_accel   = accel.minmax_seg;
	auto &minmax_deque_accel = accel.minmax_deque;

	auto eval_range = [&](size_t f_lo, size_t f_hi, size_t dst_idx) {
		if (wf.kind == WindowFuncKind::NTH_VALUE)
		{
			bool n_is_null = false;
			const int64_t nth = ReadRowAsInt64(layout, wf.arg2_col_idx, rows[dst_idx], n_is_null);
			if (n_is_null)
			{
				out.nulls[dst_idx] = 1;
				return;
			}
			if (nth <= 0)
				YAAP_ERROR_CODE(ERRCODE_INVALID_ARGUMENT_FOR_NTH_VALUE,
				                "argument of nth_value must be greater than zero");
			FrameSlice slices[3];
			const uint8_t ns = BuildFrameSlices(f_lo, f_hi, dst_idx, wf.frame_exclude, peer_info, run_start, slices);
			size_t rem = static_cast<size_t>(nth - 1);
			for (uint8_t s = 0; s < ns; ++s)
			{
				const size_t slen = slices[s].hi - slices[s].lo;
				if (rem < slen)
				{
					CopyRowValueToOutput(layout, wf.arg_col_idx, rows[slices[s].lo + rem],
						wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
					return;
				}
				rem -= slen;
			}
			out.nulls[dst_idx] = 1;
			return;
		}
		FrameSlice slices[3];
		const uint8_t ns = BuildFrameSlices(f_lo, f_hi, dst_idx, wf.frame_exclude, peer_info, run_start, slices);
		if (wf.kind == WindowFuncKind::FIRST_VALUE)
		{
			if (ns == 0)
				out.nulls[dst_idx] = 1;
			else
				CopyRowValueToOutput(layout, wf.arg_col_idx, rows[slices[0].lo],
					wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
			return;
		}
		if (wf.kind == WindowFuncKind::LAST_VALUE)
		{
			if (ns == 0)
				out.nulls[dst_idx] = 1;
			else
				CopyRowValueToOutput(layout, wf.arg_col_idx, rows[slices[ns - 1].hi - 1],
					wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
			return;
		}
		if (ns == 0)
		{
			if (wf.kind == WindowFuncKind::COUNT)
			{
				out.int64_vals[dst_idx] = 0;
				out.nulls[dst_idx] = 0;
			}
			else
			{
				out.nulls[dst_idx] = 1;
			}
			return;
		}
		if (wf.kind == WindowFuncKind::COUNT)
		{
			int64_t cnt = 0;
			if (wf.arg_col_idx == UINT16_MAX && wf.filter_col_idx == UINT16_MAX)
			{
				for (uint8_t s = 0; s < ns; ++s)
					cnt += static_cast<int64_t>(slices[s].hi - slices[s].lo);
			}
			else if (prefix_cnt_accel.Ready())
			{
				for (uint8_t s = 0; s < ns; ++s)
					cnt += prefix_cnt_accel.Query(slices[s].lo, slices[s].hi);
			}
			else
			{
				for (uint8_t s = 0; s < ns; ++s)
				{
					for (size_t k = slices[s].lo; k < slices[s].hi; ++k)
					{
						if (!row_passes_filter(rows[k].row))
							continue;
						if (wf.arg_col_idx == UINT16_MAX ||
							!TupleDataLayoutColumnIsNull(layout, rows[k].row, wf.arg_col_idx))
							++cnt;
					}
				}
			}
			out.int64_vals[dst_idx] = cnt;
			out.nulls[dst_idx] = 0;
			return;
		}
		if (wf.kind == WindowFuncKind::MIN || wf.kind == WindowFuncKind::MAX)
		{
			if (minmax_deque_accel.enabled)
			{
				const size_t best_idx = minmax_deque_accel.Query(
					f_lo, f_hi, layout, wf, rows, row_passes_filter, deque_pop_back);
				if (best_idx == WindowMonotonicDeque::kEmpty)
					out.nulls[dst_idx] = 1;
				else
					CopyRowValueToOutput(layout, wf.arg_col_idx, rows[best_idx],
						wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
				return;
			}
			if (minmax_seg_accel.Ready())
			{
				size_t best_idx = WindowMinMaxSegTree::kEmpty;
				for (uint8_t s = 0; s < ns; ++s)
				{
					const size_t cand = minmax_seg_accel.QuerySlice(slices[s].lo, slices[s].hi, segtree_prefers_idx);
					if (cand != WindowMinMaxSegTree::kEmpty &&
					    (best_idx == WindowMinMaxSegTree::kEmpty || segtree_prefers_idx(cand, best_idx)))
						best_idx = cand;
				}
				if (best_idx == WindowMinMaxSegTree::kEmpty)
					out.nulls[dst_idx] = 1;
				else
					CopyRowValueToOutput(layout, wf.arg_col_idx, rows[best_idx],
						wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
				return;
			}
		}
		if (is_string_out && (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG))
		{
			const TdcColumnDesc &col = layout->columns[wf.arg_col_idx];
			yaap::core::PhysicalType arg_phys = yaap::core::PhysicalType::VAR_BYTES;
			switch (col.kind)
			{
				case TdcColumnKind::INT16:      arg_phys = yaap::core::PhysicalType::INT16; break;
				case TdcColumnKind::INT32:      arg_phys = yaap::core::PhysicalType::INT32; break;
				case TdcColumnKind::UINT32:     arg_phys = yaap::core::PhysicalType::UINT32; break;
				case TdcColumnKind::INT64:      arg_phys = yaap::core::PhysicalType::INT64; break;
				case TdcColumnKind::INT128:     arg_phys = yaap::core::PhysicalType::INT128; break;
				case TdcColumnKind::STRING_REF: arg_phys = yaap::core::PhysicalType::VAR_BYTES; break;
				default: break;
			}
			PgVector<const void *> ptrs;
			PgVector<uint32_t> lens;
			for (uint8_t s = 0; s < ns; ++s)
			{
				for (size_t k = slices[s].lo; k < slices[s].hi; ++k)
				{
					if (!row_passes_filter(rows[k].row) ||
					    TupleDataLayoutColumnIsNull(layout, rows[k].row, wf.arg_col_idx))
						continue;
					if (col.kind == TdcColumnKind::STRING_REF)
					{
						TdcStringRef ref{};
						std::memcpy(&ref, rows[k].row + col.offset, sizeof(ref));
						const char *heap = reinterpret_cast<const char *>(TupleDataCollectionHeapConst(rows[k].tdc));
						ptrs.push_back(TdcStringRefDataPtr(ref, heap));
						lens.push_back(ref.len);
					}
					else
					{
						ptrs.push_back(rows[k].row + col.offset);
						lens.push_back(col.width);
					}
				}
			}
			if (ptrs.empty())
			{
				out.nulls[dst_idx] = 1;
				return;
			}
			yaap::core::CoreHostVector<char> body;
			const auto op = (wf.kind == WindowFuncKind::AVG)
				? yaap::core::VarNumericAggOp::kAvg
				: yaap::core::VarNumericAggOp::kSum;
			if (!pg_yaap::host_ops::EvalVarNumericStatAgg(
			        op, arg_phys, col.numeric_scale, col.flags,
			        ptrs.data(), lens.data(), ptrs.size(), body))
			{
				out.nulls[dst_idx] = 1;
				return;
			}
			out.str_vals[dst_idx] = out.StoreOwnedBytes(body.data(), static_cast<uint32_t>(body.size()));
			out.nulls[dst_idx] = 0;
			return;
		}
		if (is_string_out && (wf.kind == WindowFuncKind::MIN || wf.kind == WindowFuncKind::MAX))
		{
			bool found = false;
			size_t best_idx = 0;
			for (uint8_t s = 0; s < ns; ++s)
			{
				for (size_t k = slices[s].lo; k < slices[s].hi; ++k)
				{
					if (!row_passes_filter(rows[k].row))
						continue;
					if (TupleDataLayoutColumnIsNull(layout, rows[k].row, wf.arg_col_idx))
						continue;
					if (!found)
					{
						best_idx = k;
						found = true;
					}
					else
					{
						const int cmp = CompareTdcColumn(layout, wf.arg_col_idx, rows[k], rows[best_idx], true, false,
							wf.arg_collation_oid);
						if (minmax_should_replace(cmp))
							best_idx = k;
					}
				}
			}
			if (!found)
			{
				out.nulls[dst_idx] = 1;
			}
			else
			{
				CopyRowValueToOutput(layout, wf.arg_col_idx, rows[best_idx],
					wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
			}
			return;
		}
		if (is_double_out)
		{
			auto throw_float_ovf = []() {
				YAAP_ERROR_CODE(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE,
				                "value out of range: overflow");
			};
			const bool is_f32_sum =
				(wf.kind == WindowFuncKind::SUM &&
				 out_bank == yaap::core::PhysicalType::FLOAT32);
			float acc_f32 = 0.0f;
			double acc = 0.0;
			double avg_n = 0.0;
			double avg_sxx = 0.0;
			int64_t cnt = 0;
			for (uint8_t s = 0; s < ns; ++s)
			{
				for (size_t k = slices[s].lo; k < slices[s].hi; ++k)
				{
					if (!row_passes_filter(rows[k].row))
						continue;
					bool is_null = false;
					const double v = ReadRowAsDouble(layout, wf.arg_col_idx, rows[k], is_null);
					if (is_null)
						continue;
					if (is_f32_sum)
					{
						const float fv = static_cast<float>(v);
						if (cnt == 0)
						{
							acc_f32 = fv;
						}
						else
						{
							const float next = acc_f32 + fv;
							if (YAAP_UNLIKELY(std::isinf(next) && !std::isinf(acc_f32) && !std::isinf(fv)))
								throw_float_ovf();
							acc_f32 = next;
						}
					}
					else if (wf.kind == WindowFuncKind::SUM)
					{
						if (cnt == 0)
						{
							acc = v;
						}
						else
						{
							const double next = acc + v;
							if (YAAP_UNLIKELY(std::isinf(next) && !std::isinf(acc) && !std::isinf(v)))
								throw_float_ovf();
							acc = next;
						}
					}
					else if (wf.kind == WindowFuncKind::AVG)
					{
						if (cnt == 0)
						{
							avg_n = 1.0;
							acc = (v == 0.0) ? 0.0 : v;
							avg_sxx = (std::isnan(v) || std::isinf(v)) ? static_cast<double>(NAN) : 0.0;
						}
						else
						{
							const double prev_n = avg_n;
							const double prev_sx = acc;
							avg_n = prev_n + 1.0;
							acc = prev_sx + v;
							const double tmp = v * avg_n - acc;
							avg_sxx += (tmp * tmp) / (avg_n * prev_n);
							if (YAAP_UNLIKELY(std::isinf(acc) || std::isinf(avg_sxx)))
							{
								if (!std::isinf(prev_sx) && !std::isinf(v))
									throw_float_ovf();
								avg_sxx = static_cast<double>(NAN);
							}
						}
					}
					else if (cnt == 0)
					{
						acc = v;
					}
					else if (wf.kind == WindowFuncKind::MIN || wf.kind == WindowFuncKind::MAX)
					{
						if (minmax_should_replace(::yaap::core::kernels::CompareDoublePg(v, acc)))
							acc = v;
					}
					++cnt;
				}
			}
			if (cnt == 0)
				out.nulls[dst_idx] = 1;
			else
			{
				if (is_f32_sum)
					out.double_vals[dst_idx] = static_cast<double>(acc_f32);
				else if (wf.kind == WindowFuncKind::AVG)
					out.double_vals[dst_idx] = acc / avg_n;
				else
					out.double_vals[dst_idx] = acc;
				out.nulls[dst_idx] = 0;
			}
			return;
		}
		if (is_decimal_sum)
		{
			DecimalFrameSum special;
			if (dec_seg_accel.Ready())
			{
				for (uint8_t s = 0; s < ns; ++s)
					dec_seg_accel.QuerySlice(slices[s].lo, slices[s].hi, special);
			}
			else
			{
				for (uint8_t s = 0; s < ns; ++s)
				{
					for (size_t k = slices[s].lo; k < slices[s].hi; ++k)
					{
						if (!row_passes_filter(rows[k].row))
							continue;
						bool is_null = false;
						const NumericWideInt v = ReadRowAsWideInt(layout, wf.arg_col_idx, rows[k], is_null);
						if (is_null)
							continue;
						if (WindowFoldDecimalSum(special, v))
							special.AddFinite(v);
					}
				}
			}
			if (special.Empty())
			{
				out.nulls[dst_idx] = 1;
			}
			else if (special.HasSpecial())
			{
				out.wide_vals[dst_idx] = special.SumResult();
				out.nulls[dst_idx] = 0;
			}
			else
			{
				out.wide_vals[dst_idx] =
					DecimalFrameAverage(wf, special.sum, special.finite, wf.kind == WindowFuncKind::AVG);
				out.nulls[dst_idx] = 0;
			}
			return;
		}
		/* int64 / int32 / scaled numeric */
		if (prefix_int_accel.Ready())
		{
			NumericWideInt acc = WideIntFromInt64(0);
			int64_t cnt = 0;
			for (uint8_t s = 0; s < ns; ++s)
				prefix_int_accel.QuerySlice(slices[s].lo, slices[s].hi, acc, cnt);
			if (cnt == 0)
				out.nulls[dst_idx] = 1;
			else
			{
				const NumericWideInt res = (wf.kind == WindowFuncKind::AVG)
					? DecimalFrameAverage(wf, acc, cnt, true)
					: acc;
				if (is_numeric_out)
					out.wide_vals[dst_idx] = res;
				else
					out.int64_vals[dst_idx] = static_cast<int64_t>(res);
				out.nulls[dst_idx] = 0;
			}
			return;
		}
		NumericWideInt acc = 0;
		int64_t cnt = 0;
		for (uint8_t s = 0; s < ns; ++s)
		{
			for (size_t k = slices[s].lo; k < slices[s].hi; ++k)
			{
				if (!row_passes_filter(rows[k].row))
					continue;
				bool is_null = false;
				const NumericWideInt v = ReadRowAsWideInt(layout, wf.arg_col_idx, rows[k], is_null);
				if (is_null)
					continue;
				if (cnt == 0)
					acc = v;
				else if (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG)
					acc += v;
				else if (wf.kind == WindowFuncKind::MIN)
					acc = (v < acc) ? v : acc;
				else if (wf.kind == WindowFuncKind::MAX)
					acc = (v > acc) ? v : acc;
				++cnt;
			}
		}
		if (cnt == 0)
			out.nulls[dst_idx] = 1;
		else
		{
			const NumericWideInt res = (wf.kind == WindowFuncKind::AVG)
				? DecimalFrameAverage(wf, acc, cnt, true)
				: acc;
			if (is_numeric_out)
				out.wide_vals[dst_idx] = res;
			else
				out.int64_vals[dst_idx] = static_cast<int64_t>(res);
			out.nulls[dst_idx] = 0;
		}
	};

	auto copy_output_value = [&](size_t src_idx, size_t dst_idx) noexcept {
		out.nulls[dst_idx] = out.nulls[src_idx];
		if (is_string_out)
			out.str_vals[dst_idx] = out.str_vals[src_idx];
		else if (is_double_out)
			out.double_vals[dst_idx] = out.double_vals[src_idx];
		else if (is_numeric_out)
			out.wide_vals[dst_idx] = out.wide_vals[src_idx];
		else
			out.int64_vals[dst_idx] = out.int64_vals[src_idx];
	};

	/* Fast path 1: Full partition frame (UNBOUNDED PRECEDING .. UNBOUNDED FOLLOWING, no EXCLUDE) */
	if (wf.frame_exclude == WindowFrameExcludeDesc::NO_OTHERS &&
		wf.kind != WindowFuncKind::NTH_VALUE &&
		wf.frame_start == WindowFrameBoundDesc::UNBOUNDED_PRECEDING &&
		wf.frame_end == WindowFrameBoundDesc::UNBOUNDED_FOLLOWING)
	{
		eval_range(run_start, run_end, run_start);
		for (size_t i = run_start + 1; i < run_end; ++i)
			copy_output_value(run_start, i);
		return;
	}

	/* Fast path 2: Running prefix (UNBOUNDED PRECEDING .. CURRENT ROW, aggregates without EXCLUDE) */
	if (!is_value_func &&
		wf.frame_exclude == WindowFrameExcludeDesc::NO_OTHERS &&
		wf.frame_start == WindowFrameBoundDesc::UNBOUNDED_PRECEDING &&
		wf.frame_end == WindowFrameBoundDesc::CURRENT_ROW)
	{
		auto throw_float_ovf = []() {
			YAAP_ERROR_CODE(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE,
			                "value out of range: overflow");
		};
		const bool is_f32_sum =
			(wf.kind == WindowFuncKind::SUM &&
			 out_bank == yaap::core::PhysicalType::FLOAT32);
		NumericWideInt acc_i = 0;
		float acc_f32 = 0.0f;
		double acc_d = 0.0;
		double avg_n = 0.0;
		double avg_sxx = 0.0;
		int64_t cnt = 0;
		DecimalFrameSum special_i;
		size_t best_str_idx = run_start;
		bool has_best_str = false;
		yaap::core::CoreHostVector<char> varnum_acc;
		yaap::core::CoreHostVector<char> varnum_tmp;
		yaap::core::CoreHostVector<char> varnum_next;

		auto fold_one = [&](size_t k) {
			if (!row_passes_filter(rows[k].row))
				return;
			if (wf.kind == WindowFuncKind::COUNT)
			{
				if (wf.arg_col_idx == UINT16_MAX ||
					!TupleDataLayoutColumnIsNull(layout, rows[k].row, wf.arg_col_idx))
					++cnt;
				return;
			}
			if (is_string_out)
			{
				if (TupleDataLayoutColumnIsNull(layout, rows[k].row, wf.arg_col_idx))
					return;
				if (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG)
				{
					const TdcColumnDesc &col = layout->columns[wf.arg_col_idx];
					const char *one_ptr = nullptr;
					uint32_t one_len = 0;
					if (col.kind == TdcColumnKind::STRING_REF)
					{
						TdcStringRef ref{};
						std::memcpy(&ref, rows[k].row + col.offset, sizeof(ref));
						const char *heap = reinterpret_cast<const char *>(TupleDataCollectionHeapConst(rows[k].tdc));
						one_ptr = TdcStringRefDataPtr(ref, heap);
						one_len = ref.len;
					}
					else
					{
						yaap::core::PhysicalType arg_phys = yaap::core::PhysicalType::INT64;
						switch (col.kind)
						{
							case TdcColumnKind::INT16:  arg_phys = yaap::core::PhysicalType::INT16; break;
							case TdcColumnKind::INT32:  arg_phys = yaap::core::PhysicalType::INT32; break;
							case TdcColumnKind::UINT32: arg_phys = yaap::core::PhysicalType::UINT32; break;
							case TdcColumnKind::INT64:  arg_phys = yaap::core::PhysicalType::INT64; break;
							case TdcColumnKind::INT128: arg_phys = yaap::core::PhysicalType::INT128; break;
							default: break;
						}
						const void *raw_p = rows[k].row + col.offset;
						const uint32_t raw_l = col.width;
						pg_yaap::host_ops::EvalVarNumericStatAgg(
							yaap::core::VarNumericAggOp::kSum,
							arg_phys, col.numeric_scale, col.flags,
							&raw_p, &raw_l, 1, varnum_tmp);
						one_ptr = varnum_tmp.data();
						one_len = static_cast<uint32_t>(varnum_tmp.size());
					}
					if (cnt == 0)
					{
						varnum_acc.assign(one_ptr, one_ptr + one_len);
					}
					else
					{
						pg_yaap::host_ops::AddVarNumericPayloads(
							varnum_acc.data(), static_cast<uint32_t>(varnum_acc.size()),
							one_ptr, one_len, varnum_next);
						varnum_acc.swap(varnum_next);
					}
					++cnt;
					return;
				}
				if (!has_best_str)
				{
					best_str_idx = k;
					has_best_str = true;
				}
				else
				{
					const int cmp = CompareTdcColumn(layout, wf.arg_col_idx, rows[k], rows[best_str_idx], true, false,
						wf.arg_collation_oid);
					if (minmax_should_replace(cmp))
						best_str_idx = k;
				}
				++cnt;
				return;
			}
			if (is_double_out)
			{
				bool is_null = false;
				const double v = ReadRowAsDouble(layout, wf.arg_col_idx, rows[k], is_null);
				if (is_null) return;
				if (is_f32_sum)
				{
					const float fv = static_cast<float>(v);
					if (cnt == 0)
					{
						acc_f32 = fv;
					}
					else
					{
						const float next = acc_f32 + fv;
						if (YAAP_UNLIKELY(std::isinf(next) && !std::isinf(acc_f32) && !std::isinf(fv)))
							throw_float_ovf();
						acc_f32 = next;
					}
				}
				else if (wf.kind == WindowFuncKind::SUM)
				{
					if (cnt == 0)
					{
						acc_d = v;
					}
					else
					{
						const double next = acc_d + v;
						if (YAAP_UNLIKELY(std::isinf(next) && !std::isinf(acc_d) && !std::isinf(v)))
							throw_float_ovf();
						acc_d = next;
					}
				}
				else if (wf.kind == WindowFuncKind::AVG)
				{
					if (cnt == 0)
					{
						avg_n = 1.0;
						acc_d = (v == 0.0) ? 0.0 : v;
						avg_sxx = (std::isnan(v) || std::isinf(v)) ? static_cast<double>(NAN) : 0.0;
					}
					else
					{
						const double prev_n = avg_n;
						const double prev_sx = acc_d;
						avg_n = prev_n + 1.0;
						acc_d = prev_sx + v;
						const double tmp = v * avg_n - acc_d;
						avg_sxx += (tmp * tmp) / (avg_n * prev_n);
						if (YAAP_UNLIKELY(std::isinf(acc_d) || std::isinf(avg_sxx)))
						{
							if (!std::isinf(prev_sx) && !std::isinf(v))
								throw_float_ovf();
							avg_sxx = static_cast<double>(NAN);
						}
					}
				}
				else if (cnt == 0)
				{
					acc_d = v;
				}
				else if (wf.kind == WindowFuncKind::MIN || wf.kind == WindowFuncKind::MAX)
				{
					if (minmax_should_replace(::yaap::core::kernels::CompareDoublePg(v, acc_d)))
						acc_d = v;
				}
				++cnt;
				return;
			}
			bool is_null = false;
			const NumericWideInt v = ReadRowAsWideInt(layout, wf.arg_col_idx, rows[k], is_null);
			if (is_null) return;
			if (is_decimal_sum)
			{
				if (WindowFoldDecimalSum(special_i, v))
					special_i.AddFinite(v);
				++cnt;
				return;
			}
			if (cnt == 0) acc_i = v;
			else if (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG) acc_i += v;
			else if (wf.kind == WindowFuncKind::MIN) acc_i = (v < acc_i) ? v : acc_i;
			else if (wf.kind == WindowFuncKind::MAX) acc_i = (v > acc_i) ? v : acc_i;
			++cnt;
		};

		auto emit_acc = [&](size_t dst_idx) {
			if (wf.kind == WindowFuncKind::COUNT)
			{
				out.int64_vals[dst_idx] = cnt;
				out.nulls[dst_idx] = 0;
			}
			else if (cnt == 0 && !(is_decimal_sum && !special_i.Empty()))
			{
				out.nulls[dst_idx] = 1;
			}
			else if (is_string_out)
			{
				if (wf.kind == WindowFuncKind::SUM)
				{
					out.str_vals[dst_idx] = out.StoreOwnedBytes(
						varnum_acc.data(), static_cast<uint32_t>(varnum_acc.size()));
					out.nulls[dst_idx] = 0;
				}
				else if (wf.kind == WindowFuncKind::AVG)
				{
					pg_yaap::host_ops::DivVarNumericPayloadByCount(
						varnum_acc.data(), static_cast<uint32_t>(varnum_acc.size()),
						cnt, varnum_tmp);
					out.str_vals[dst_idx] = out.StoreOwnedBytes(
						varnum_tmp.data(), static_cast<uint32_t>(varnum_tmp.size()));
					out.nulls[dst_idx] = 0;
				}
				else
				{
					CopyRowValueToOutput(layout, wf.arg_col_idx, rows[best_str_idx],
						wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
				}
			}
			else if (is_double_out)
			{
				if (is_f32_sum)
					out.double_vals[dst_idx] = static_cast<double>(acc_f32);
				else if (wf.kind == WindowFuncKind::AVG)
					out.double_vals[dst_idx] = acc_d / avg_n;
				else
					out.double_vals[dst_idx] = acc_d;
				out.nulls[dst_idx] = 0;
			}
			else if (is_decimal_sum)
			{
				/* A special value seen by this prefix decides, as in PostgreSQL. */
				if (special_i.HasSpecial())
					out.wide_vals[dst_idx] = special_i.SumResult();
				else
					out.wide_vals[dst_idx] =
						DecimalFrameAverage(wf, special_i.sum, special_i.finite, wf.kind == WindowFuncKind::AVG);
				out.nulls[dst_idx] = 0;
			}
			else
			{
				const NumericWideInt res = (wf.kind == WindowFuncKind::AVG)
					? DecimalFrameAverage(wf, acc_i, cnt, true)
					: acc_i;
				if (is_numeric_out)
					out.wide_vals[dst_idx] = res;
				else
					out.int64_vals[dst_idx] = static_cast<int64_t>(res);
				out.nulls[dst_idx] = 0;
			}
		};

		if (wf.frame_mode == WindowFrameModeDesc::ROWS || n_order_keys == 0)
		{
			if (wf.frame_mode == WindowFrameModeDesc::RANGE && n_order_keys == 0)
			{
				for (size_t i = run_start; i < run_end; ++i) fold_one(i);
				for (size_t i = run_start; i < run_end; ++i) emit_acc(i);
			}
			else
			{
				for (size_t i = run_start; i < run_end; ++i)
				{
					fold_one(i);
					emit_acc(i);
				}
			}
		}
		else
		{
			/* RANGE mode: fold entire ORDER BY peer group together */
			size_t pg = run_start;
			while (pg < run_end)
			{
				size_t pg_end = pg + 1;
				while (pg_end < run_end &&
					   SameOrderKeys(layout, order_keys, n_order_keys, rows[pg], rows[pg_end]))
					++pg_end;
				for (size_t k = pg; k < pg_end; ++k)
					fold_one(k);
				for (size_t k = pg; k < pg_end; ++k)
					emit_acc(k);
				pg = pg_end;
			}
		}
		return;
	}

	/* Build O(N) prefix / monotonic-deque or O(N log N) segment-tree acceleration for general frames */
	if (!is_value_func)
	{
		if (wf.kind == WindowFuncKind::COUNT)
		{
			if (run_len >= 16 && (wf.arg_col_idx != UINT16_MAX || wf.filter_col_idx != UINT16_MAX))
				prefix_cnt_accel.Build(layout, wf, rows, run_start, run_end, row_passes_filter);
		}
		else if (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG)
		{
			if (is_decimal_sum)
			{
				if (run_len >= 32)
					dec_seg_accel.Build(layout, wf, rows, run_start, run_end, row_passes_filter);
			}
			else if (!is_double_out && !is_string_out)
			{
				if (run_len >= 16)
					prefix_int_accel.Build(layout, wf, rows, run_start, run_end, row_passes_filter);
			}
		}
		else if (wf.kind == WindowFuncKind::MIN || wf.kind == WindowFuncKind::MAX)
		{
			if (wf.frame_exclude == WindowFrameExcludeDesc::NO_OTHERS)
			{
				if (run_len >= 16)
					minmax_deque_accel.Init(run_start);
			}
			else if (run_len >= 32)
			{
				minmax_seg_accel.Build(layout, wf, rows, run_start, run_end, row_passes_filter, segtree_prefers_idx);
			}
		}
	}

	/* General RANGE frame (forward bounds, value/interval offsets, EXCLUDE, value funcs) */
	if (wf.frame_mode == WindowFrameModeDesc::RANGE)
	{
		const bool has_start_off =
			wf.frame_start == WindowFrameBoundDesc::OFFSET_PRECEDING ||
			wf.frame_start == WindowFrameBoundDesc::OFFSET_FOLLOWING;
		const bool has_end_off =
			wf.frame_end == WindowFrameBoundDesc::OFFSET_PRECEDING ||
			wf.frame_end == WindowFrameBoundDesc::OFFSET_FOLLOWING;

		if (n_order_keys == 0)
		{
			if (can_copy_peer)
			{
				eval_range(run_start, run_end, run_start);
				for (size_t i = run_start + 1; i < run_end; ++i)
					copy_output_value(run_start, i);
			}
			else
			{
				for (size_t i = run_start; i < run_end; ++i)
					eval_range(run_start, run_end, i);
			}
			return;
		}

		if (!has_start_off && !has_end_off)
		{
			size_t pg = run_start;
			while (pg < run_end)
			{
				size_t pg_end = pg + 1;
				while (pg_end < run_end &&
				       SameOrderKeys(layout, order_keys, n_order_keys, rows[pg], rows[pg_end]))
					++pg_end;
				size_t s = run_start;
				switch (wf.frame_start)
				{
					case WindowFrameBoundDesc::UNBOUNDED_PRECEDING: s = run_start; break;
					case WindowFrameBoundDesc::CURRENT_ROW:         s = pg; break;
					case WindowFrameBoundDesc::UNBOUNDED_FOLLOWING: s = run_end - 1; break;
					default:                                        s = run_start; break;
				}
				size_t e_excl = run_end;
				switch (wf.frame_end)
				{
					case WindowFrameBoundDesc::UNBOUNDED_PRECEDING: e_excl = run_start + 1; break;
					case WindowFrameBoundDesc::CURRENT_ROW:         e_excl = pg_end; break;
					case WindowFrameBoundDesc::UNBOUNDED_FOLLOWING: e_excl = run_end; break;
					default:                                        e_excl = run_end; break;
				}
				const size_t f_lo = (s < e_excl) ? s : run_start;
				const size_t f_hi = (s < e_excl) ? e_excl : run_start;
				if (can_copy_peer)
				{
					eval_range(f_lo, f_hi, pg);
					for (size_t k = pg + 1; k < pg_end; ++k)
						copy_output_value(pg, k);
				}
				else
				{
					for (size_t k = pg; k < pg_end; ++k)
						eval_range(f_lo, f_hi, k);
				}
				pg = pg_end;
			}
			return;
		}

		/* Single ORDER BY key with value/interval OFFSET_PRECEDING/OFFSET_FOLLOWING. */
		const uint16_t ord_col_idx = order_keys[0].col_idx;
		const bool asc = order_keys[0].asc;
		const bool start_sub = (wf.frame_start == WindowFrameBoundDesc::OFFSET_PRECEDING) ? asc : !asc;
		const bool start_less = !asc;
		const bool end_sub = (wf.frame_end == WindowFrameBoundDesc::OFFSET_PRECEDING) ? asc : !asc;
		const bool end_less = asc;

		size_t nn_start = run_start;
		while (nn_start < run_end && TupleDataLayoutColumnIsNull(layout, rows[nn_start].row, ord_col_idx))
			++nn_start;
		size_t nn_end = nn_start;
		while (nn_end < run_end && !TupleDataLayoutColumnIsNull(layout, rows[nn_end].row, ord_col_idx))
			++nn_end;

		if (nn_start > run_start)
		{
			const size_t e_excl = (wf.frame_end == WindowFrameBoundDesc::UNBOUNDED_FOLLOWING)
				? run_end
				: nn_start;
			if (can_copy_peer)
			{
				eval_range(run_start, e_excl, run_start);
				for (size_t i = run_start + 1; i < nn_start; ++i)
					copy_output_value(run_start, i);
			}
			else
			{
				for (size_t i = run_start; i < nn_start; ++i)
					eval_range(run_start, e_excl, i);
			}
		}

		size_t lo = nn_start;
		size_t hi = nn_start;
		size_t last_f_lo = run_start;
		size_t last_f_hi = run_start;
		for (size_t i = nn_start; i < nn_end; ++i)
		{
			if (i > nn_start && SameOrderKeys(layout, order_keys, 1, rows[i - 1], rows[i]))
			{
				if (can_copy_peer)
					copy_output_value(i - 1, i);
				else
					eval_range(last_f_lo, last_f_hi, i);
				continue;
			}
			size_t s = run_start;
			if (wf.frame_start == WindowFrameBoundDesc::UNBOUNDED_PRECEDING)
			{
				s = run_start;
			}
			else if (wf.frame_start == WindowFrameBoundDesc::CURRENT_ROW)
			{
				s = i;
			}
			else
			{
				while (lo < nn_end &&
				       !WindowRowInRange(layout, wf, ord_col_idx, rows[lo], rows[i],
				                         wf.start_range_offset, start_sub, start_less))
					++lo;
				s = lo;
			}

			size_t e_excl = run_end;
			if (wf.frame_end == WindowFrameBoundDesc::UNBOUNDED_FOLLOWING)
			{
				e_excl = run_end;
			}
			else if (wf.frame_end == WindowFrameBoundDesc::CURRENT_ROW)
			{
				if (hi <= i)
					hi = i + 1;
				while (hi < nn_end && SameOrderKeys(layout, order_keys, 1, rows[hi], rows[i]))
					++hi;
				e_excl = hi;
			}
			else
			{
				while (hi < nn_end &&
				       WindowRowInRange(layout, wf, ord_col_idx, rows[hi], rows[i],
				                        wf.end_range_offset, end_sub, end_less))
					++hi;
				e_excl = hi;
			}

			last_f_lo = (s < e_excl) ? s : run_start;
			last_f_hi = (s < e_excl) ? e_excl : run_start;
			eval_range(last_f_lo, last_f_hi, i);
		}

		if (nn_end < run_end)
		{
			const size_t s = (wf.frame_start == WindowFrameBoundDesc::UNBOUNDED_PRECEDING)
				? run_start
				: nn_end;
			if (can_copy_peer)
			{
				eval_range(s, run_end, nn_end);
				for (size_t i = nn_end + 1; i < run_end; ++i)
					copy_output_value(nn_end, i);
			}
			else
			{
				for (size_t i = nn_end; i < run_end; ++i)
					eval_range(s, run_end, i);
			}
		}
		return;
	}

	/* GROUPS frame mode */
	if (wf.frame_mode == WindowFrameModeDesc::GROUPS)
	{
		Assert(peer_info != nullptr);
		const size_t m = peer_info->groups.size();
		for (size_t g = 0; g < m; ++g)
		{
			size_t g_lo = 0;
			bool empty = false;
			switch (wf.frame_start)
			{
				case WindowFrameBoundDesc::UNBOUNDED_PRECEDING:
					g_lo = 0;
					break;
				case WindowFrameBoundDesc::OFFSET_PRECEDING:
					g_lo = (wf.start_offset > static_cast<int64_t>(g))
						? 0
						: (g - static_cast<size_t>(wf.start_offset));
					break;
				case WindowFrameBoundDesc::CURRENT_ROW:
					g_lo = g;
					break;
				case WindowFrameBoundDesc::OFFSET_FOLLOWING:
					if (wf.start_offset >= static_cast<int64_t>(m - g))
						empty = true;
					else
						g_lo = g + static_cast<size_t>(wf.start_offset);
					break;
				case WindowFrameBoundDesc::UNBOUNDED_FOLLOWING:
					g_lo = m - 1;
					break;
			}

			size_t g_hi = m - 1;
			switch (wf.frame_end)
			{
				case WindowFrameBoundDesc::UNBOUNDED_PRECEDING:
					g_hi = 0;
					break;
				case WindowFrameBoundDesc::OFFSET_PRECEDING:
					if (wf.end_offset > static_cast<int64_t>(g))
						empty = true;
					else
						g_hi = g - static_cast<size_t>(wf.end_offset);
					break;
				case WindowFrameBoundDesc::CURRENT_ROW:
					g_hi = g;
					break;
				case WindowFrameBoundDesc::OFFSET_FOLLOWING:
					g_hi = (wf.end_offset >= static_cast<int64_t>(m - 1 - g))
						? (m - 1)
						: (g + static_cast<size_t>(wf.end_offset));
					break;
				case WindowFrameBoundDesc::UNBOUNDED_FOLLOWING:
					g_hi = m - 1;
					break;
			}

			const size_t f_lo = (!empty && g_lo <= g_hi) ? peer_info->groups[g_lo].start : run_start;
			const size_t f_hi = (!empty && g_lo <= g_hi) ? peer_info->groups[g_hi].end : run_start;
			const WindowPeerGroup &cur_pg = peer_info->groups[g];
			if (can_copy_peer)
			{
				eval_range(f_lo, f_hi, cur_pg.start);
				for (size_t k = cur_pg.start + 1; k < cur_pg.end; ++k)
					copy_output_value(cur_pg.start, k);
			}
			else
			{
				for (size_t k = cur_pg.start; k < cur_pg.end; ++k)
					eval_range(f_lo, f_hi, k);
			}
		}
		return;
	}

	/* General sliding ROWS frame */
	for (size_t i = run_start; i < run_end; ++i)
	{
		const size_t rel_before = i - run_start;
		const size_t rel_after = (run_end - 1) - i;
		bool empty = false;
		size_t s = run_start;
		switch (wf.frame_start)
		{
			case WindowFrameBoundDesc::UNBOUNDED_PRECEDING:
				s = run_start;
				break;
			case WindowFrameBoundDesc::OFFSET_PRECEDING:
				s = (wf.start_offset > static_cast<int64_t>(rel_before))
					? run_start
					: (i - static_cast<size_t>(wf.start_offset));
				break;
			case WindowFrameBoundDesc::CURRENT_ROW:
				s = i;
				break;
			case WindowFrameBoundDesc::OFFSET_FOLLOWING:
				if (wf.start_offset > static_cast<int64_t>(rel_after))
					empty = true;
				else
					s = i + static_cast<size_t>(wf.start_offset);
				break;
			case WindowFrameBoundDesc::UNBOUNDED_FOLLOWING:
				s = run_end - 1;
				break;
		}
		size_t e_incl = run_end - 1;
		switch (wf.frame_end)
		{
			case WindowFrameBoundDesc::UNBOUNDED_PRECEDING:
				e_incl = run_start;
				break;
			case WindowFrameBoundDesc::OFFSET_PRECEDING:
				if (wf.end_offset > static_cast<int64_t>(rel_before))
					empty = true;
				else
					e_incl = i - static_cast<size_t>(wf.end_offset);
				break;
			case WindowFrameBoundDesc::CURRENT_ROW:
				e_incl = i;
				break;
			case WindowFrameBoundDesc::OFFSET_FOLLOWING:
				e_incl = (wf.end_offset > static_cast<int64_t>(rel_after))
					? (run_end - 1)
					: (i + static_cast<size_t>(wf.end_offset));
				break;
			case WindowFrameBoundDesc::UNBOUNDED_FOLLOWING:
				e_incl = run_end - 1;
				break;
		}
		/* PostgreSQL's WinGetFuncArgInFrame / update_frametailpos compute ROWS
		 * offsets in two's-complement int64: when currentpos + end_offset + 1
		 * wraps negative (e.g. INT64_MAX FOLLOWING), LAST_VALUE sees
		 * frametailpos <= 0 (NULL), and when currentpos + end_offset wraps
		 * negative (currentpos >= 1 with INT64_MAX FOLLOWING), FIRST_VALUE and
		 * NTH_VALUE reject abs_pos > currentpos + end_offset (NULL). */
		if (YAAP_UNLIKELY(is_value_func &&
		                  wf.frame_end == WindowFrameBoundDesc::OFFSET_FOLLOWING &&
		                  static_cast<uint64_t>(rel_before) >=
		                      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) -
		                          static_cast<uint64_t>(wf.end_offset)))
		{
			const int64_t wrapped_end = static_cast<int64_t>(
				static_cast<uint64_t>(rel_before) + static_cast<uint64_t>(wf.end_offset));
			if (wf.kind == WindowFuncKind::LAST_VALUE || wrapped_end < 0)
				empty = true;
		}
		if (YAAP_UNLIKELY(is_value_func &&
		                  wf.frame_start == WindowFrameBoundDesc::OFFSET_FOLLOWING &&
		                  static_cast<uint64_t>(rel_before) >
		                      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) -
		                          static_cast<uint64_t>(wf.start_offset)))
		{
			s = run_start;
			empty = false;
		}
		if (empty || s > e_incl)
			eval_range(run_start, run_start, i);
		else
			eval_range(s, e_incl + 1, i);
	}
}

}  // namespace pg_yaap::pipeline::window_detail
