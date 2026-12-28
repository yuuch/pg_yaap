#include "operators/sort_window/exec_streaming_window.hpp"
#include "operators/sort_window/window_frame.hpp"
#include "operators/sort_window/window_partition.hpp"

#include <cmath>
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap::pipeline {

using namespace window_detail;

namespace {

struct StreamingSavedVal {
	explicit StreamingSavedVal(MemoryContext mcxt)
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
	explicit StreamingWinFuncState(MemoryContext mcxt)
		: best_str(PgMemoryContextAllocator<char>(mcxt)),
		  first_val(mcxt),
		  lag_ring(PgMemoryContextAllocator<StreamingSavedVal>(mcxt))
	{
	}

	int64_t                    cnt = 0;
	NumericWideInt             acc_i = 0;
	double                     acc_d = 0.0;
	double                     avg_sxx = 0.0;
	float                      acc_f32 = 0.0f;
	DecimalFrameSum            decimal_sum{};
	bool                       has_str = false;
	PgVector<char>             best_str;
	bool                       first_captured = false;
	StreamingSavedVal          first_val;
	uint32_t                   lag_cap = 0;
	uint32_t                   lag_pos = 0;
	PgVector<StreamingSavedVal> lag_ring;
};

class StreamingWindowOperatorState final : public OperatorState {
public:
	explicit StreamingWindowOperatorState(MemoryContext mcxt)
		: prev_partition_keys(PgMemoryContextAllocator<StreamingSavedVal>(mcxt)),
		  prev_order_keys(PgMemoryContextAllocator<StreamingSavedVal>(mcxt)),
		  func_states(PgMemoryContextAllocator<StreamingWinFuncState>(mcxt))
	{
	}

	uint64_t                        row_num = 0;
	uint64_t                        peer_start_row = 0;
	int64_t                         dense_rank = 0;
	bool                            has_prev_partition_key = false;
	PgVector<StreamingSavedVal>     prev_partition_keys;
	bool                            need_order_key_cmp = false;
	bool                            has_prev_order_key = false;
	PgVector<StreamingSavedVal>     prev_order_keys;
	PgVector<StreamingWinFuncState> func_states;
};

static inline double
ReadChunkAsDouble(const TupleDataLayout *layout,
                  uint16_t col_idx,
                  const PipelineChunk &chunk,
                  uint16_t row,
                  bool &is_null)
{
	const TdcColumnDesc &col = layout->columns[col_idx];
	const uint16_t slot = col.src_col_idx;
	if (chunk.is_null(slot, row))
	{
		is_null = true;
		return 0.0;
	}
	is_null = false;
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:   return static_cast<double>(chunk.get_uint8(slot, row));
		case TdcColumnKind::INT16:   return static_cast<double>(chunk.get_int16(slot, row));
		case TdcColumnKind::INT32:   return static_cast<double>(chunk.get_int32(slot, row));
		case TdcColumnKind::UINT32:  return static_cast<double>(chunk.get_uint32(slot, row));
		case TdcColumnKind::INT64:
		{
			const int64_t v = chunk.get_int64(slot, row);
			if ((col.flags & kTdcColFlagIsDecimal) != 0 && col.numeric_scale > 0)
				return static_cast<double>(v) / std::pow(10.0, static_cast<double>(col.numeric_scale));
			return static_cast<double>(v);
		}
		case TdcColumnKind::INT128:
		{
			const NumericWideInt v = chunk.get_int128(slot, row);
			if ((col.flags & kTdcColFlagIsDecimal) != 0 && col.numeric_scale > 0)
				return static_cast<double>(v) / std::pow(10.0, static_cast<double>(col.numeric_scale));
			return static_cast<double>(v);
		}
		case TdcColumnKind::FLOAT32: return static_cast<double>(chunk.get_float32(slot, row));
		case TdcColumnKind::FLOAT64: return chunk.get_double(slot, row);
		default:
			is_null = true;
			return 0.0;
	}
}

static inline NumericWideInt
ReadChunkAsWideInt(const TupleDataLayout *layout,
                   uint16_t col_idx,
                   const PipelineChunk &chunk,
                   uint16_t row,
                   bool &is_null)
{
	const TdcColumnDesc &col = layout->columns[col_idx];
	const uint16_t slot = col.src_col_idx;
	if (chunk.is_null(slot, row))
	{
		is_null = true;
		return WideIntFromInt64(0);
	}
	is_null = false;
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:   return WideIntFromInt64(static_cast<int64_t>(chunk.get_uint8(slot, row)));
		case TdcColumnKind::INT16:   return WideIntFromInt64(static_cast<int64_t>(chunk.get_int16(slot, row)));
		case TdcColumnKind::INT32:   return WideIntFromInt64(static_cast<int64_t>(chunk.get_int32(slot, row)));
		case TdcColumnKind::UINT32:  return WideIntFromInt64(static_cast<int64_t>(chunk.get_uint32(slot, row)));
		case TdcColumnKind::INT64:
		{
			const int64_t v = chunk.get_int64(slot, row);
			if ((col.flags & kTdcColFlagIsDecimal) != 0)
				return yaap::core::DecimalWiden(v);
			return WideIntFromInt64(v);
		}
		case TdcColumnKind::INT128:  return chunk.get_int128(slot, row);
		case TdcColumnKind::FLOAT32: return static_cast<NumericWideInt>(chunk.get_float32(slot, row));
		case TdcColumnKind::FLOAT64: return static_cast<NumericWideInt>(chunk.get_double(slot, row));
		default:
			is_null = true;
			return WideIntFromInt64(0);
	}
}

static inline int64_t
ReadChunkAsInt64(const TupleDataLayout *layout,
                 uint16_t col_idx,
                 const PipelineChunk &chunk,
                 uint16_t row,
                 bool &is_null)
{
	const TdcColumnDesc &col = layout->columns[col_idx];
	const uint16_t slot = col.src_col_idx;
	if (chunk.is_null(slot, row))
	{
		is_null = true;
		return 0;
	}
	is_null = false;
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:   return static_cast<int64_t>(chunk.get_uint8(slot, row));
		case TdcColumnKind::INT16:   return static_cast<int64_t>(chunk.get_int16(slot, row));
		case TdcColumnKind::INT32:   return static_cast<int64_t>(chunk.get_int32(slot, row));
		case TdcColumnKind::UINT32:  return static_cast<int64_t>(chunk.get_uint32(slot, row));
		case TdcColumnKind::INT64:   return chunk.get_int64(slot, row);
		case TdcColumnKind::INT128:  return static_cast<int64_t>(chunk.get_int128(slot, row));
		case TdcColumnKind::FLOAT32: return static_cast<int64_t>(chunk.get_float32(slot, row));
		case TdcColumnKind::FLOAT64: return static_cast<int64_t>(chunk.get_double(slot, row));
		default:
			is_null = true;
			return 0;
	}
}

static inline void
ReadChunkAsString(const TupleDataLayout *layout,
                  uint16_t col_idx,
                  const PipelineChunk &chunk,
                  uint16_t row,
                  const char *&out_ptr,
                  uint32_t &out_len,
                  bool &is_null)
{
	const TdcColumnDesc &col = layout->columns[col_idx];
	const uint16_t slot = col.src_col_idx;
	if (chunk.is_null(slot, row))
	{
		is_null = true;
		out_ptr = nullptr;
		out_len = 0;
		return;
	}
	is_null = false;
	const VecStringRef ref = chunk.get_string_ref(slot, row);
	out_ptr = chunk.get_string_ptr(slot, row);
	out_len = ref.len;
}

static inline void
SaveChunkColumnForOrderKey(const TupleDataLayout *layout,
                           uint16_t col_idx,
                           const PipelineChunk &chunk,
                           uint16_t row,
                           StreamingSavedVal &dst)
{
	const TdcColumnDesc &col = layout->columns[col_idx];
	const uint16_t slot = col.src_col_idx;
	if (chunk.is_null(slot, row))
	{
		dst.is_null = true;
		return;
	}
	dst.is_null = false;
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:   dst.i64 = static_cast<int64_t>(chunk.get_uint8(slot, row)); break;
		case TdcColumnKind::INT16:   dst.i64 = static_cast<int64_t>(chunk.get_int16(slot, row)); break;
		case TdcColumnKind::INT32:   dst.i64 = static_cast<int64_t>(chunk.get_int32(slot, row)); break;
		case TdcColumnKind::UINT32:  dst.i64 = static_cast<int64_t>(chunk.get_uint32(slot, row)); break;
		case TdcColumnKind::INT64:   dst.i64 = chunk.get_int64(slot, row); break;
		case TdcColumnKind::INT128:  dst.wide = chunk.get_int128(slot, row); break;
		case TdcColumnKind::FLOAT32: dst.f32 = chunk.get_float32(slot, row); break;
		case TdcColumnKind::FLOAT64: dst.f64 = chunk.get_double(slot, row); break;
		case TdcColumnKind::STRING_REF:
		{
			const VecStringRef ref = chunk.get_string_ref(slot, row);
			const char *ptr = chunk.get_string_ptr(slot, row);
			dst.str_bytes.assign(ptr, ptr + ref.len);
			break;
		}
	}
}

static inline bool
SameOrderKeyAsSaved(const TupleDataLayout *layout,
                    const SortKeyDesc *order_keys,
                    uint16_t n_order_keys,
                    const PipelineChunk &chunk,
                    uint16_t row,
                    const PgVector<StreamingSavedVal> &prev)
{
	for (uint16_t k = 0; k < n_order_keys; ++k)
	{
		const SortKeyDesc &sk = order_keys[k];
		const TdcColumnDesc &col = layout->columns[sk.col_idx];
		const uint16_t slot = col.src_col_idx;
		const bool cur_null = chunk.is_null(slot, row);
		const bool prev_null = prev[k].is_null;
		if (cur_null || prev_null)
		{
			if (cur_null != prev_null)
				return false;
			continue;
		}
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
				if (static_cast<int64_t>(chunk.get_uint8(slot, row)) != prev[k].i64)
					return false;
				break;
			case TdcColumnKind::INT16:
				if (static_cast<int64_t>(chunk.get_int16(slot, row)) != prev[k].i64)
					return false;
				break;
			case TdcColumnKind::INT32:
				if (static_cast<int64_t>(chunk.get_int32(slot, row)) != prev[k].i64)
					return false;
				break;
			case TdcColumnKind::UINT32:
				if (static_cast<int64_t>(chunk.get_uint32(slot, row)) != prev[k].i64)
					return false;
				break;
			case TdcColumnKind::INT64:
				if (chunk.get_int64(slot, row) != prev[k].i64)
					return false;
				break;
			case TdcColumnKind::INT128:
				if (chunk.get_int128(slot, row) != prev[k].wide)
					return false;
				break;
			case TdcColumnKind::FLOAT32:
				if (::yaap::core::kernels::CompareFloatPg(chunk.get_float32(slot, row), prev[k].f32) != 0)
					return false;
				break;
			case TdcColumnKind::FLOAT64:
				if (::yaap::core::kernels::CompareDoublePg(chunk.get_double(slot, row), prev[k].f64) != 0)
					return false;
				break;
			case TdcColumnKind::STRING_REF:
			{
				const VecStringRef ref = chunk.get_string_ref(slot, row);
				const char *ptr = chunk.get_string_ptr(slot, row);
				if (CompareSortStrings(ptr, ref.len,
				                       prev[k].str_bytes.data(),
				                       static_cast<uint32_t>(prev[k].str_bytes.size()),
				                       col.flags, sk.collation_oid) != 0)
					return false;
				break;
			}
		}
	}
	return true;
}

static inline void
SaveChunkValueForFunc(const TupleDataLayout *layout,
                      uint16_t col_idx,
                      const WindowFuncDesc &wf,
                      const PipelineChunk &chunk,
                      uint16_t row,
                      StreamingSavedVal &dst)
{
	using yaap::core::PhysicalType;
	const PhysicalType out_bank = yaap::core::CanonicalBankType(wf.out_storage_phys);
	bool is_null = false;
	if (out_bank == PhysicalType::STRING)
	{
		const char *p = nullptr;
		uint32_t len = 0;
		ReadChunkAsString(layout, col_idx, chunk, row, p, len, is_null);
		dst.is_null = is_null;
		if (!is_null)
			dst.str_bytes.assign(p, p + len);
	}
	else if (out_bank == PhysicalType::FLOAT32 || out_bank == PhysicalType::FLOAT64)
	{
		dst.f64 = ReadChunkAsDouble(layout, col_idx, chunk, row, is_null);
		dst.is_null = is_null;
	}
	else if (out_bank == PhysicalType::INT128 ||
	         (out_bank == PhysicalType::INT64 && wf.out_is_decimal != 0))
	{
		dst.wide = ReadChunkAsWideInt(layout, col_idx, chunk, row, is_null);
		dst.is_null = is_null;
	}
	else
	{
		dst.i64 = ReadChunkAsInt64(layout, col_idx, chunk, row, is_null);
		dst.is_null = is_null;
	}
}

static inline void
WriteStreamingWindowOutput(PipelineChunk &chunk,
                           const WindowFuncDesc &wf,
                           uint16_t dst_row,
                           bool is_null,
                           int64_t i64_val,
                           NumericWideInt wide_val,
                           double f64_val,
                           const char *str_ptr,
                           uint32_t str_len)
{
	const uint16_t slot = wf.out_chunk_slot;
	chunk.set_row_null(slot, dst_row, is_null);
	const auto out_bank = yaap::core::CanonicalBankType(wf.out_storage_phys);
	if (is_null)
	{
		if (out_bank == yaap::core::PhysicalType::INT128)
			chunk.int128_col(slot)[dst_row] = WideIntFromInt64(0);
		else if (out_bank == yaap::core::PhysicalType::STRING)
			chunk.string_col(slot)[dst_row] = VecStringRef::MakeEmpty();
		return;
	}
	if (wf.out_is_decimal != 0 &&
	    (out_bank == yaap::core::PhysicalType::INT128 ||
	     out_bank == yaap::core::PhysicalType::INT64) &&
	    yaap::core::IsDecimalSpecial(wide_val))
		chunk.set_dec_may_have_special(slot);

	switch (out_bank)
	{
		case yaap::core::PhysicalType::INT8:
			chunk.uint8_col(slot)[dst_row] = static_cast<uint8_t>(i64_val);
			break;
		case yaap::core::PhysicalType::INT16:
			chunk.int16_col(slot)[dst_row] = static_cast<int16_t>(i64_val);
			break;
		case yaap::core::PhysicalType::INT32:
			chunk.int32_col(slot)[dst_row] = static_cast<int32_t>(i64_val);
			break;
		case yaap::core::PhysicalType::UINT32:
			chunk.uint32_col(slot)[dst_row] = static_cast<uint32_t>(i64_val);
			break;
		case yaap::core::PhysicalType::INT64:
			chunk.int64_col(slot)[dst_row] = (wf.out_is_decimal != 0)
				? WindowDecimalTo64(wide_val)
				: i64_val;
			break;
		case yaap::core::PhysicalType::INT128:
			chunk.int128_col(slot)[dst_row] = (wf.out_is_decimal != 0)
				? WindowDecimal128(wide_val)
				: wide_val;
			break;
		case yaap::core::PhysicalType::FLOAT32:
			chunk.float32_col(slot)[dst_row] = static_cast<float>(f64_val);
			break;
		case yaap::core::PhysicalType::FLOAT64:
			chunk.double_col(slot)[dst_row] = f64_val;
			break;
		case yaap::core::PhysicalType::STRING:
			chunk.string_col(slot)[dst_row] = chunk.store_column_string_bytes(slot, str_ptr, str_len);
			break;
		default:
			chunk.int64_col(slot)[dst_row] = i64_val;
			break;
	}
}

}  /* namespace */

std::unique_ptr<OperatorState>
ExecStreamingWindow::GetOperatorState(ExecCtx &ctx)
{
	auto state = MakePgUnique<StreamingWindowOperatorState>(ctx.mcxt, ctx.mcxt);
	state->func_states.reserve(n_window_funcs_);
	for (uint16_t w = 0; w < n_window_funcs_; ++w)
	{
		state->func_states.emplace_back(ctx.mcxt);
		const WindowFuncDesc &wf = window_funcs_[w];
		if (wf.kind == WindowFuncKind::RANK || wf.kind == WindowFuncKind::DENSE_RANK)
			state->need_order_key_cmp = true;
		if (wf.kind == WindowFuncKind::LAG && wf.lag_offset > 0)
		{
			auto &fs = state->func_states[w];
			fs.lag_cap = static_cast<uint32_t>(wf.lag_offset);
			fs.lag_ring.reserve(fs.lag_cap);
			for (uint32_t i = 0; i < fs.lag_cap; ++i)
				fs.lag_ring.emplace_back(ctx.mcxt);
		}
	}
	const uint16_t eff_n_order_keys = (n_order_keys_ > n_partition_keys_)
		? static_cast<uint16_t>(n_order_keys_ - n_partition_keys_)
		: 0u;
	if (n_partition_keys_ > 0)
	{
		state->prev_partition_keys.reserve(n_partition_keys_);
		for (uint16_t i = 0; i < n_partition_keys_; ++i)
			state->prev_partition_keys.emplace_back(ctx.mcxt);
	}
	if (state->need_order_key_cmp && eff_n_order_keys > 0)
	{
		state->prev_order_keys.reserve(eff_n_order_keys);
		for (uint16_t i = 0; i < eff_n_order_keys; ++i)
			state->prev_order_keys.emplace_back(ctx.mcxt);
	}
	return state;
}

OperatorResultType
ExecStreamingWindow::ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &op_state)
{
	if (chunk.count == 0)
		return OperatorResultType::NEED_MORE_INPUT;
	if (layout_ == nullptr)
		YAAP_ERROR("pg_yaap: streaming window layout missing");

	auto &st = static_cast<StreamingWindowOperatorState &>(op_state);
	const uint16_t eff_n_order_keys = (n_order_keys_ > n_partition_keys_)
		? static_cast<uint16_t>(n_order_keys_ - n_partition_keys_)
		: 0u;
	const SortKeyDesc *eff_order_keys = order_keys_ + n_partition_keys_;
	for (uint16_t w = 0; w < n_window_funcs_; ++w)
	{
		const WindowFuncDesc &wf = window_funcs_[w];
		chunk.ensure_column(wf.out_chunk_slot, wf.out_storage_phys);
		if (wf.out_is_decimal != 0)
			chunk.clear_dec_special_bit(wf.out_chunk_slot);
	}

	for (uint16_t r = 0; r < chunk.count; ++r)
	{
		if (n_partition_keys_ > 0 &&
		    (!st.has_prev_partition_key ||
		     !SameOrderKeyAsSaved(layout_, order_keys_, n_partition_keys_, chunk, r, st.prev_partition_keys)))
		{
			st.row_num = 0;
			st.peer_start_row = 1;
			st.dense_rank = (eff_n_order_keys == 0 ? 1 : 0);
			st.has_prev_order_key = false;
			for (uint16_t w = 0; w < n_window_funcs_; ++w)
			{
				auto &fs = st.func_states[w];
				fs.cnt = 0;
				fs.acc_i = 0;
				fs.acc_d = 0.0;
				fs.avg_sxx = 0.0;
				fs.acc_f32 = 0.0f;
				fs.decimal_sum = DecimalFrameSum{};
				fs.has_str = false;
				fs.best_str.clear();
				fs.first_captured = false;
				fs.lag_pos = 0;
			}
			for (uint16_t k = 0; k < n_partition_keys_; ++k)
				SaveChunkColumnForOrderKey(layout_, order_keys_[k].col_idx, chunk, r, st.prev_partition_keys[k]);
			st.has_prev_partition_key = true;
		}
		++st.row_num;
		if (st.need_order_key_cmp && eff_n_order_keys > 0)
		{
			if (!st.has_prev_order_key ||
			    !SameOrderKeyAsSaved(layout_, eff_order_keys, eff_n_order_keys, chunk, r, st.prev_order_keys))
			{
				st.peer_start_row = st.row_num;
				++st.dense_rank;
				for (uint16_t k = 0; k < eff_n_order_keys; ++k)
					SaveChunkColumnForOrderKey(layout_, eff_order_keys[k].col_idx, chunk, r, st.prev_order_keys[k]);
				st.has_prev_order_key = true;
			}
		}

		for (uint16_t w = 0; w < n_window_funcs_; ++w)
		{
			const WindowFuncDesc &wf = window_funcs_[w];
			StreamingWinFuncState &fs = st.func_states[w];

			switch (wf.kind)
			{
				case WindowFuncKind::ROW_NUMBER:
					WriteStreamingWindowOutput(chunk, wf, r, false,
					                           static_cast<int64_t>(st.row_num), 0, 0.0, nullptr, 0);
					break;

				case WindowFuncKind::RANK:
					WriteStreamingWindowOutput(chunk, wf, r, false,
					                           static_cast<int64_t>(st.peer_start_row), 0, 0.0, nullptr, 0);
					break;

				case WindowFuncKind::DENSE_RANK:
					WriteStreamingWindowOutput(chunk, wf, r, false,
					                           st.dense_rank, 0, 0.0, nullptr, 0);
					break;

				case WindowFuncKind::FIRST_VALUE:
				{
					if (!fs.first_captured)
					{
						SaveChunkValueForFunc(layout_, wf.arg_col_idx, wf, chunk, r, fs.first_val);
						fs.first_captured = true;
					}
					WriteStreamingWindowOutput(
						chunk, wf, r, fs.first_val.is_null,
						fs.first_val.i64, fs.first_val.wide, fs.first_val.f64,
						fs.first_val.str_bytes.data(),
						static_cast<uint32_t>(fs.first_val.str_bytes.size()));
					break;
				}

				case WindowFuncKind::LAG:
				{
					if (wf.lag_offset == 0)
					{
						StreamingSavedVal cur{ctx.mcxt};
						SaveChunkValueForFunc(layout_, wf.arg_col_idx, wf, chunk, r, cur);
						WriteStreamingWindowOutput(
							chunk, wf, r, cur.is_null,
							cur.i64, cur.wide, cur.f64,
							cur.str_bytes.data(),
							static_cast<uint32_t>(cur.str_bytes.size()));
						break;
					}
					if (st.row_num <= static_cast<uint64_t>(wf.lag_offset))
					{
						if (wf.default_col_idx != UINT16_MAX)
						{
							StreamingSavedVal def{ctx.mcxt};
							SaveChunkValueForFunc(layout_, wf.default_col_idx, wf, chunk, r, def);
							WriteStreamingWindowOutput(
								chunk, wf, r, def.is_null,
								def.i64, def.wide, def.f64,
								def.str_bytes.data(),
								static_cast<uint32_t>(def.str_bytes.size()));
						}
						else
						{
							WriteStreamingWindowOutput(chunk, wf, r, true, 0, 0, 0.0, nullptr, 0);
						}
					}
					else
					{
						const StreamingSavedVal &lagged = fs.lag_ring[fs.lag_pos];
						WriteStreamingWindowOutput(
							chunk, wf, r, lagged.is_null,
							lagged.i64, lagged.wide, lagged.f64,
							lagged.str_bytes.data(),
							static_cast<uint32_t>(lagged.str_bytes.size()));
					}
					SaveChunkValueForFunc(layout_, wf.arg_col_idx, wf, chunk, r, fs.lag_ring[fs.lag_pos]);
					fs.lag_pos = (fs.lag_pos + 1u) % fs.lag_cap;
					break;
				}

				case WindowFuncKind::COUNT:
				case WindowFuncKind::SUM:
				case WindowFuncKind::AVG:
				case WindowFuncKind::MIN:
				case WindowFuncKind::MAX:
				{
					bool passes_filter = true;
					if (wf.filter_col_idx != UINT16_MAX)
					{
						const uint16_t fslot = layout_->columns[wf.filter_col_idx].src_col_idx;
						passes_filter = !chunk.is_null(fslot, r) && (chunk.get_uint8(fslot, r) != 0);
					}
					const auto out_bank = yaap::core::CanonicalBankType(wf.out_storage_phys);
					const bool is_double_out =
						(out_bank == yaap::core::PhysicalType::FLOAT32 ||
						 out_bank == yaap::core::PhysicalType::FLOAT64);
					const bool is_f32_sum =
						(wf.kind == WindowFuncKind::SUM &&
						 out_bank == yaap::core::PhysicalType::FLOAT32);
					const bool is_string_out = (out_bank == yaap::core::PhysicalType::STRING);
					const bool is_numeric_out =
						(out_bank == yaap::core::PhysicalType::INT128 ||
						 (out_bank == yaap::core::PhysicalType::INT64 && wf.out_is_decimal != 0));
					const bool is_decimal_sum =
						is_numeric_out && (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG);
					const bool ties_prefer_newer =
						(wf.arg_col_idx < layout_->column_count) &&
						((layout_->columns[wf.arg_col_idx].flags & kTdcColFlagTrimsTrailingSpaces) == 0);

					if (passes_filter)
					{
						if (wf.kind == WindowFuncKind::COUNT)
						{
							if (wf.arg_col_idx == UINT16_MAX ||
							    !chunk.is_null(layout_->columns[wf.arg_col_idx].src_col_idx, r))
								++fs.cnt;
						}
						else if (is_string_out)
						{
							const char *p = nullptr;
							uint32_t len = 0;
							bool is_null = false;
							ReadChunkAsString(layout_, wf.arg_col_idx, chunk, r, p, len, is_null);
							if (!is_null)
							{
								if (!fs.has_str)
								{
									fs.best_str.assign(p, p + len);
									fs.has_str = true;
								}
								else
								{
									const uint8_t cflags = layout_->columns[wf.arg_col_idx].flags;
									const int cmp = CompareSortStrings(
										p, len,
										fs.best_str.data(),
										static_cast<uint32_t>(fs.best_str.size()),
										cflags, wf.arg_collation_oid);
									const bool replace = (wf.kind == WindowFuncKind::MIN)
										? (ties_prefer_newer ? (cmp <= 0) : (cmp < 0))
										: (ties_prefer_newer ? (cmp >= 0) : (cmp > 0));
									if (replace)
										fs.best_str.assign(p, p + len);
								}
								++fs.cnt;
							}
						}
						else if (is_double_out)
						{
							bool is_null = false;
							const double v = ReadChunkAsDouble(layout_, wf.arg_col_idx, chunk, r, is_null);
							if (!is_null)
							{
								auto throw_float_ovf = []() {
									YAAP_ERROR_CODE(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE,
									                "value out of range: overflow");
								};
								if (is_f32_sum)
								{
									const float fv = static_cast<float>(v);
									if (fs.cnt == 0)
									{
										fs.acc_f32 = fv;
									}
									else
									{
										const float next = fs.acc_f32 + fv;
										if (YAAP_UNLIKELY(std::isinf(next) && !std::isinf(fs.acc_f32) && !std::isinf(fv)))
											throw_float_ovf();
										fs.acc_f32 = next;
									}
								}
								else if (wf.kind == WindowFuncKind::SUM)
								{
									if (fs.cnt == 0)
									{
										fs.acc_d = v;
									}
									else
									{
										const double next = fs.acc_d + v;
										if (YAAP_UNLIKELY(std::isinf(next) && !std::isinf(fs.acc_d) && !std::isinf(v)))
											throw_float_ovf();
										fs.acc_d = next;
									}
								}
								else if (wf.kind == WindowFuncKind::AVG)
								{
									if (fs.cnt == 0)
									{
										fs.acc_d = (v == 0.0) ? 0.0 : v;
										fs.avg_sxx = (std::isnan(v) || std::isinf(v)) ? static_cast<double>(NAN) : 0.0;
									}
									else
									{
										const double prev_n = static_cast<double>(fs.cnt);
										const double avg_n = prev_n + 1.0;
										const double prev_sx = fs.acc_d;
										fs.acc_d = prev_sx + v;
										const double tmp = v * avg_n - fs.acc_d;
										fs.avg_sxx += (tmp * tmp) / (avg_n * prev_n);
										if (YAAP_UNLIKELY(std::isinf(fs.acc_d) || std::isinf(fs.avg_sxx)))
										{
											if (!std::isinf(prev_sx) && !std::isinf(v))
												throw_float_ovf();
											fs.avg_sxx = static_cast<double>(NAN);
										}
									}
								}
								else if (fs.cnt == 0)
								{
									fs.acc_d = v;
								}
								else if (wf.kind == WindowFuncKind::MIN || wf.kind == WindowFuncKind::MAX)
								{
									const int cmp = ::yaap::core::kernels::CompareDoublePg(v, fs.acc_d);
									const bool replace = (wf.kind == WindowFuncKind::MIN)
										? (ties_prefer_newer ? (cmp <= 0) : (cmp < 0))
										: (ties_prefer_newer ? (cmp >= 0) : (cmp > 0));
									if (replace)
										fs.acc_d = v;
								}
								++fs.cnt;
							}
						}
						else
						{
							bool is_null = false;
							const NumericWideInt v = ReadChunkAsWideInt(layout_, wf.arg_col_idx, chunk, r, is_null);
							if (!is_null)
							{
								if (is_decimal_sum)
								{
									if (WindowFoldDecimalSum(fs.decimal_sum, v))
										fs.decimal_sum.AddFinite(v);
								}
								else
								{
									if (fs.cnt == 0)
										fs.acc_i = v;
									else if (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG)
										fs.acc_i += v;
									else if (wf.kind == WindowFuncKind::MIN)
										fs.acc_i = (v < fs.acc_i) ? v : fs.acc_i;
									else if (wf.kind == WindowFuncKind::MAX)
										fs.acc_i = (v > fs.acc_i) ? v : fs.acc_i;
								}
								++fs.cnt;
							}
						}
					}

					if (wf.kind == WindowFuncKind::COUNT)
					{
						WriteStreamingWindowOutput(chunk, wf, r, false, fs.cnt, 0, 0.0, nullptr, 0);
					}
					else if (fs.cnt == 0 && !(is_decimal_sum && !fs.decimal_sum.Empty()))
					{
						WriteStreamingWindowOutput(chunk, wf, r, true, 0, 0, 0.0, nullptr, 0);
					}
					else if (is_string_out)
					{
						WriteStreamingWindowOutput(chunk, wf, r, false, 0, 0, 0.0,
						                           fs.best_str.data(),
						                           static_cast<uint32_t>(fs.best_str.size()));
					}
					else if (is_double_out)
					{
						const double res = is_f32_sum
							? static_cast<double>(fs.acc_f32)
							: ((wf.kind == WindowFuncKind::AVG)
								? (fs.acc_d / static_cast<double>(fs.cnt))
								: fs.acc_d);
						WriteStreamingWindowOutput(chunk, wf, r, false, 0, 0, res, nullptr, 0);
					}
					else if (is_decimal_sum)
					{
						const NumericWideInt res = fs.decimal_sum.HasSpecial()
							? fs.decimal_sum.SumResult()
							: DecimalFrameAverage(wf, fs.decimal_sum.sum, fs.decimal_sum.finite,
							                      wf.kind == WindowFuncKind::AVG);
						WriteStreamingWindowOutput(chunk, wf, r, false, 0, res, 0.0, nullptr, 0);
					}
					else
					{
						const NumericWideInt res = (wf.kind == WindowFuncKind::AVG)
							? DecimalFrameAverage(wf, fs.acc_i, fs.cnt, true)
							: fs.acc_i;
						WriteStreamingWindowOutput(chunk, wf, r, false,
						                           static_cast<int64_t>(res), res, 0.0, nullptr, 0);
					}
					break;
				}

				default:
					YAAP_ERROR("pg_yaap: unsupported window function kind %u in ExecStreamingWindow",
					           static_cast<unsigned>(wf.kind));
			}
		}
	}

	return OperatorResultType::HAVE_MORE_OUTPUT;
}

}  // namespace pg_yaap::pipeline
