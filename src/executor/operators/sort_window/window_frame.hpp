#pragma once

#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"

/*
 * operators/sort_window/window_frame.hpp
 *
 * Window frame range predicates, frame exclusion slice computation, exact
 * 192-bit DECIMAL frame accumulators, and sliding-window O(1) / O(log N)
 * acceleration structures (prefix sum, segment tree, monotonic deque).
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "functions/kernels/agg_state_kernels.hpp"
#include "operators/sort_window/window_partition.hpp"
#include "operators/sort_window/window_peer_index.hpp"
namespace pg_yaap::pipeline::window_detail {

struct DecimalFrameSum {
	yaap::core::agg_kernels::DecimalAccum192 sum{};
	int64_t finite = 0;
	int64_t nans = 0;
	int64_t pos_infs = 0;
	int64_t neg_infs = 0;

	bool Empty() const noexcept
	{
		return (finite | nans | pos_infs | neg_infs) == 0;
	}

	bool HasSpecial() const noexcept
	{
		return (nans | pos_infs | neg_infs) != 0;
	}

	void AddFinite(NumericWideInt v) noexcept
	{
		sum.AddWide(v);
	}

	void Combine(const DecimalFrameSum &other) noexcept
	{
		sum.Add(other.sum);
		finite += other.finite;
		nans += other.nans;
		pos_infs += other.pos_infs;
		neg_infs += other.neg_infs;
	}

	NumericWideInt SumResult() const noexcept
	{
		using yaap::core::agg_kernels::DecimalSumStateOps;
		if ((nans | pos_infs | neg_infs) != 0)
			return DecimalSumStateOps::SpecialResult(
				finite | (nans != 0 ? DecimalSumStateOps::kFlagNaN : 0) |
				(pos_infs != 0 ? DecimalSumStateOps::kFlagPosInf : 0) |
				(neg_infs != 0 ? DecimalSumStateOps::kFlagNegInf : 0));
		NumericWideInt out = WideIntFromInt64(0);
		(void) sum.TryToBank128(out);
		return out;
	}
};

inline bool
WindowFoldDecimalSum(DecimalFrameSum &special, NumericWideInt v) noexcept
{
	switch (yaap::core::DecimalClassify(v))
	{
		case yaap::core::DecimalSpecial::kNone:   ++special.finite; return true;
		case yaap::core::DecimalSpecial::kNaN:    ++special.nans; return false;
		case yaap::core::DecimalSpecial::kPosInf: ++special.pos_infs; return false;
		default:                                  ++special.neg_infs; return false;
	}
}

inline NumericWideInt
DecimalFrameAverage(const WindowFuncDesc &wf,
                    const yaap::core::agg_kernels::DecimalAccum192 &acc,
                    int64_t cnt,
                    bool is_avg)
{
	NumericWideInt res = WideIntFromInt64(0);
	bool ok = false;
	if (!is_avg)
	{
		ok = acc.TryToBank128(res);
	}
	else
	{
		int64_t factor = 1;
		for (uint8_t s = 0; s < wf.avg_extra_scale; ++s)
			factor *= 10;
		ok = yaap::core::agg_kernels::DecimalSumStateOps::TryAverage192(
			acc, cnt, factor, true, res);
	}
	if (YAAP_UNLIKELY(!ok))
		YaapThrowError(YaapSqlState::kNumericValueOutOfRange,
		                "numeric value out of range for 128-bit decimal");
	return res;
}

inline NumericWideInt
DecimalFrameAverage(const WindowFuncDesc &wf, NumericWideInt acc, int64_t cnt, bool is_avg)
{
	return DecimalFrameAverage(
		wf, yaap::core::agg_kernels::DecimalAccum192::FromWide(acc), cnt, is_avg);
}

inline int64_t
WindowDecimalTo64(NumericWideInt v)
{
	if (yaap::core::IsDecimalSpecial(v))
	{
		switch (yaap::core::DecimalClassify(v))
		{
			case yaap::core::DecimalSpecial::kNegInf: return yaap::core::kDecimal64NegInfinity;
			case yaap::core::DecimalSpecial::kPosInf: return yaap::core::kDecimal64Infinity;
			default:                                  return yaap::core::kDecimal64NaN;
		}
	}
	if (YAAP_UNLIKELY(!yaap::core::DecimalFitsBank64(v)))
		YaapThrowError(YaapSqlState::kNumericValueOutOfRange,
		                "numeric value out of range for 64-bit decimal");
	return static_cast<int64_t>(v);
}

inline NumericWideInt
WindowDecimal128(NumericWideInt v)
{
	if (YAAP_UNLIKELY(!yaap::core::IsDecimalSpecial(v) && !yaap::core::DecimalFitsBank128(v)))
		YaapThrowError(YaapSqlState::kNumericValueOutOfRange,
		                "numeric value out of range for 128-bit decimal");
	return v;
}

bool WindowRowInRange(const TupleDataLayout *layout,
                      const WindowFuncDesc &wf,
                      uint16_t ord_col_idx,
                      const WindowRowPtr &val_row,
                      const WindowRowPtr &base_row,
                      const yaap::core::WindowRangeOffset &off,
                      bool sub,
                      bool less);

struct FrameSlice {
	size_t lo;
	size_t hi;
};

uint8_t BuildFrameSlices(size_t f_lo,
                         size_t f_hi,
                         size_t cur_row,
                         WindowFrameExcludeDesc excl,
                         const WindowRunPeerInfo *peer_info,
                         size_t run_start,
                         FrameSlice slices[3]) noexcept;

struct WindowPrefixCount {
	explicit WindowPrefixCount(YaapMemoryContext mcxt)
		: prefix(PgMemoryContextAllocator<int64_t>(mcxt))
	{
	}

	size_t run_start = 0;
	PgVector<int64_t> prefix;

	void Reset() noexcept { prefix.clear(); }
	bool Ready() const noexcept { return !prefix.empty(); }

	template <typename FilterFn>
	void Build(const TupleDataLayout *layout,
	           const WindowFuncDesc &wf,
	           const PgVector<WindowRowPtr> &rows,
	           size_t start,
	           size_t end,
	           FilterFn &&row_passes_filter)
	{
		run_start = start;
		const size_t n = end - start;
		prefix.assign(n + 1, 0);
		int64_t acc = 0;
		for (size_t i = 0; i < n; ++i)
		{
			const uint8_t *row = rows[start + i].row;
			if (row_passes_filter(row) &&
			    (wf.arg_col_idx == UINT16_MAX ||
			     !TupleDataLayoutColumnIsNull(layout, row, wf.arg_col_idx)))
				++acc;
			prefix[i + 1] = acc;
		}
	}

	int64_t Query(size_t lo, size_t hi) const noexcept
	{
		if (lo >= hi)
			return 0;
		return prefix[hi - run_start] - prefix[lo - run_start];
	}
};

struct WindowPrefixIntSum {
	explicit WindowPrefixIntSum(YaapMemoryContext mcxt)
		: prefix_sum(PgMemoryContextAllocator<NumericWideInt>(mcxt)),
		  prefix_cnt(PgMemoryContextAllocator<int64_t>(mcxt))
	{
	}

	size_t run_start = 0;
	PgVector<NumericWideInt> prefix_sum;
	PgVector<int64_t> prefix_cnt;

	void Reset() noexcept
	{
		prefix_sum.clear();
		prefix_cnt.clear();
	}
	bool Ready() const noexcept { return !prefix_cnt.empty(); }

	template <typename FilterFn>
	void Build(const TupleDataLayout *layout,
	           const WindowFuncDesc &wf,
	           const PgVector<WindowRowPtr> &rows,
	           size_t start,
	           size_t end,
	           FilterFn &&row_passes_filter)
	{
		run_start = start;
		const size_t n = end - start;
		prefix_sum.assign(n + 1, WideIntFromInt64(0));
		prefix_cnt.assign(n + 1, 0);
		NumericWideInt sum = WideIntFromInt64(0);
		int64_t cnt = 0;
		for (size_t i = 0; i < n; ++i)
		{
			const WindowRowPtr &r = rows[start + i];
			if (row_passes_filter(r.row))
			{
				bool is_null = false;
				const NumericWideInt v = ReadRowAsWideInt(layout, wf.arg_col_idx, r, is_null);
				if (!is_null)
				{
					sum += v;
					++cnt;
				}
			}
			prefix_sum[i + 1] = sum;
			prefix_cnt[i + 1] = cnt;
		}
	}

	void QuerySlice(size_t lo, size_t hi, NumericWideInt &sum, int64_t &cnt) const noexcept
	{
		if (lo >= hi)
			return;
		const size_t l = lo - run_start;
		const size_t r = hi - run_start;
		sum += prefix_sum[r] - prefix_sum[l];
		cnt += prefix_cnt[r] - prefix_cnt[l];
	}
};

struct WindowDecimalSumSegTree {
	explicit WindowDecimalSumSegTree(YaapMemoryContext mcxt)
		: tree(PgMemoryContextAllocator<DecimalFrameSum>(mcxt))
	{
	}

	size_t run_start = 0;
	size_t n = 0;
	PgVector<DecimalFrameSum> tree;

	void Reset() noexcept { n = 0; }
	bool Ready() const noexcept { return n > 0; }

	template <typename FilterFn>
	void Build(const TupleDataLayout *layout,
	           const WindowFuncDesc &wf,
	           const PgVector<WindowRowPtr> &rows,
	           size_t start,
	           size_t end,
	           FilterFn &&row_passes_filter)
	{
		run_start = start;
		n = end - start;
		tree.assign(2 * n, DecimalFrameSum{});
		for (size_t i = 0; i < n; ++i)
		{
			const WindowRowPtr &r = rows[start + i];
			if (!row_passes_filter(r.row))
				continue;
			bool is_null = false;
			const NumericWideInt v = ReadRowAsWideInt(layout, wf.arg_col_idx, r, is_null);
			if (is_null)
				continue;
			DecimalFrameSum &leaf = tree[n + i];
			if (WindowFoldDecimalSum(leaf, v))
				leaf.AddFinite(v);
		}
		for (size_t i = n; --i > 0;)
		{
			tree[i] = tree[i << 1];
			tree[i].Combine(tree[(i << 1) | 1]);
		}
	}

	void QuerySlice(size_t lo, size_t hi, DecimalFrameSum &acc) const noexcept
	{
		if (lo >= hi)
			return;
		size_t a = (lo - run_start) + n;
		size_t b = (hi - run_start) + n;
		while (a < b)
		{
			if (a & 1)
				acc.Combine(tree[a++]);
			if (b & 1)
				acc.Combine(tree[--b]);
			a >>= 1;
			b >>= 1;
		}
	}
};

struct WindowMinMaxSegTree {
	static constexpr size_t kEmpty = SIZE_MAX;

	explicit WindowMinMaxSegTree(YaapMemoryContext mcxt)
		: tree(PgMemoryContextAllocator<size_t>(mcxt))
	{
	}

	size_t run_start = 0;
	size_t n = 0;
	PgVector<size_t> tree;

	void Reset() noexcept { n = 0; }
	bool Ready() const noexcept { return n > 0; }

	template <typename FilterFn, typename BetterFn>
	void Build(const TupleDataLayout *layout,
	           const WindowFuncDesc &wf,
	           const PgVector<WindowRowPtr> &rows,
	           size_t start,
	           size_t end,
	           FilterFn &&row_passes_filter,
	           BetterFn &&is_strictly_better)
	{
		run_start = start;
		n = end - start;
		tree.assign(2 * n, kEmpty);
		for (size_t i = 0; i < n; ++i)
		{
			const size_t k = start + i;
			if (!row_passes_filter(rows[k].row))
				continue;
			if (TupleDataLayoutColumnIsNull(layout, rows[k].row, wf.arg_col_idx))
				continue;
			tree[n + i] = k;
		}
		for (size_t i = n; --i > 0;)
		{
			const size_t l = tree[i << 1];
			const size_t r = tree[(i << 1) | 1];
			if (l == kEmpty)
				tree[i] = r;
			else if (r == kEmpty)
				tree[i] = l;
			else
				tree[i] = is_strictly_better(r, l) ? r : l;
		}
	}

	template <typename BetterFn>
	size_t QuerySlice(size_t lo, size_t hi, BetterFn &&is_strictly_better) const
	{
		if (lo >= hi)
			return kEmpty;
		size_t best = kEmpty;
		auto merge = [&](size_t cand) {
			if (cand == kEmpty)
				return;
			if (best == kEmpty || is_strictly_better(cand, best))
				best = cand;
		};
		size_t a = (lo - run_start) + n;
		size_t b = (hi - run_start) + n;
		while (a < b)
		{
			if (a & 1)
				merge(tree[a++]);
			if (b & 1)
				merge(tree[--b]);
			a >>= 1;
			b >>= 1;
		}
		return best;
	}
};

struct WindowMonotonicDeque {
	static constexpr size_t kEmpty = SIZE_MAX;

	explicit WindowMonotonicDeque(YaapMemoryContext mcxt)
		: dq(PgMemoryContextAllocator<size_t>(mcxt))
	{
	}

	bool enabled = false;
	size_t head = 0;
	size_t pushed_up_to = 0;
	size_t last_f_lo = 0;
	size_t last_f_hi = 0;
	PgVector<size_t> dq;

	void Reset() noexcept
	{
		enabled = false;
		head = 0;
		dq.clear();
	}

	void Init(size_t run_start) noexcept
	{
		enabled = true;
		head = 0;
		pushed_up_to = run_start;
		last_f_lo = run_start;
		last_f_hi = run_start;
		dq.clear();
	}

	template <typename FilterFn, typename BetterOrEqualFn>
	size_t Query(size_t f_lo,
	             size_t f_hi,
	             const TupleDataLayout *layout,
	             const WindowFuncDesc &wf,
	             const PgVector<WindowRowPtr> &rows,
	             FilterFn &&row_passes_filter,
	             BetterOrEqualFn &&is_better_or_equal)
	{
		if (f_lo >= f_hi)
			return kEmpty;
		if (f_lo < last_f_lo || f_hi < last_f_hi)
		{
			dq.clear();
			head = 0;
			pushed_up_to = f_lo;
		}
		last_f_lo = f_lo;
		last_f_hi = f_hi;

		if (pushed_up_to < f_lo)
		{
			dq.clear();
			head = 0;
			pushed_up_to = f_lo;
		}
		while (pushed_up_to < f_hi)
		{
			const size_t k = pushed_up_to++;
			if (!row_passes_filter(rows[k].row))
				continue;
			if (TupleDataLayoutColumnIsNull(layout, rows[k].row, wf.arg_col_idx))
				continue;
			while (dq.size() > head && is_better_or_equal(k, dq.back()))
				dq.pop_back();
			dq.push_back(k);
		}
		while (head < dq.size() && dq[head] < f_lo)
			++head;
		if (head >= 4096 && head * 2 >= dq.size())
		{
			const size_t rem = dq.size() - head;
			if (rem > 0)
				std::memmove(dq.data(), dq.data() + head, rem * sizeof(size_t));
			dq.resize(rem);
			head = 0;
		}
		return (head < dq.size()) ? dq[head] : kEmpty;
	}
};

struct WindowAccelScratch {
	explicit WindowAccelScratch(YaapMemoryContext mcxt)
		: prefix_cnt(mcxt),
		  prefix_int(mcxt),
		  dec_seg(mcxt),
		  minmax_seg(mcxt),
		  minmax_deque(mcxt)
	{
	}

	WindowPrefixCount       prefix_cnt;
	WindowPrefixIntSum      prefix_int;
	WindowDecimalSumSegTree dec_seg;
	WindowMinMaxSegTree     minmax_seg;
	WindowMonotonicDeque    minmax_deque;

	void ResetForFuncRun() noexcept
	{
		prefix_cnt.Reset();
		prefix_int.Reset();
		dec_seg.Reset();
		minmax_seg.Reset();
		minmax_deque.Reset();
	}
};

struct StreamingSavedVal {
	explicit StreamingSavedVal(YaapMemoryContext mcxt)
		: str_bytes(PgMemoryContextAllocator<char>(mcxt))
	{
	}

	bool           is_null = true;
	int64_t        i64 = 0;
	NumericWideInt wide = 0;
	double         f64 = 0.0;
	float          f32 = 0.0f;
	PgVector<char> str_bytes;
};

struct StreamingWinFuncState {
	explicit StreamingWinFuncState(YaapMemoryContext mcxt)
		: best_str(PgMemoryContextAllocator<char>(mcxt)),
		  first_val(mcxt),
		  lag_ring(PgMemoryContextAllocator<StreamingSavedVal>(mcxt))
	{
	}

	int64_t                     cnt = 0;
	NumericWideInt              acc_i = 0;
	double                      acc_d = 0.0;
	double                      avg_sxx = 0.0;
	float                       acc_f32 = 0.0f;
	DecimalFrameSum             decimal_sum{};
	bool                        has_str = false;
	PgVector<char>              best_str;
	bool                        first_captured = false;
	StreamingSavedVal           first_val;
	uint32_t                    lag_cap = 0;
	uint32_t                    lag_pos = 0;
	PgVector<StreamingSavedVal> lag_ring;
};

/* Shared streaming aggregate accumulator/finalizer used by both
 * ExecStreamingWindow and ExecWindow's O(1) unordered 2-pass fallback. */
void AccumulateStreamingAggRow(const TupleDataLayout *layout,
                               const WindowFuncDesc &wf,
                               const PipelineChunk &chunk,
                               uint16_t r,
                               StreamingWinFuncState &fs);

void FinalizeStreamingAggToOutputCol(const WindowFuncDesc &wf,
                                     const StreamingWinFuncState &fs,
                                     WindowFuncOutputCol &fo);

}  // namespace pg_yaap::pipeline::window_detail
