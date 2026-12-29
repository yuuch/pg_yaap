#include "operators/sort_window/exec_streaming_window.hpp"
#include "operators/sort_window/window_frame.hpp"
#include "operators/sort_window/window_partition.hpp"

#include "buffer_manager/yaap_spill_store.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "row_store/yaap_segmented_tdc.hpp"
#include "runtime/cancel.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap::pipeline {

using namespace window_detail;

namespace {

class StreamingWindowOperatorState final : public OperatorState {
public:
	explicit StreamingWindowOperatorState(MemoryContext mcxt)
		: mcxt(mcxt),
		  prev_partition_keys(PgMemoryContextAllocator<StreamingSavedVal>(mcxt)),
		  prev_order_keys(PgMemoryContextAllocator<StreamingSavedVal>(mcxt)),
		  func_states(PgMemoryContextAllocator<StreamingWinFuncState>(mcxt)),
		  peer_extents(PgMemoryContextAllocator<buffer::YaapSpillExtent>(mcxt)),
		  drain_snaps(PgMemoryContextAllocator<StreamingSavedVal>(mcxt))
	{
	}

	~StreamingWindowOperatorState() override
	{
		if (peer_spill)
		{
			peer_spill->Close();
			peer_spill.reset();
		}
		drain_reloaded = nullptr;
		drain_mcxt.reset();
		peer_spill_mcxt.reset();
	}

	MemoryContext                   mcxt = nullptr;
	uint64_t                        row_num = 0;
	uint64_t                        peer_start_row = 0;
	int64_t                         dense_rank = 0;
	bool                            has_prev_partition_key = false;
	PgVector<StreamingSavedVal>     prev_partition_keys;
	bool                            need_order_key_cmp = false;
	bool                            has_prev_order_key = false;
	PgVector<StreamingSavedVal>     prev_order_keys;
	PgVector<StreamingWinFuncState> func_states;

	/* Peer-group buffering state (used only when needs_peer_buffer_ is true). */
	uint16_t                                       in_cursor = 0;
	bool                                           peer_open = false;
	bool                                           draining_peer = false;
	TupleDataCollection                           *peer_stage = nullptr;
	std::optional<yaap::postgres::ScopedMemoryContext> peer_spill_mcxt;
	std::optional<yaap::postgres::ScopedMemoryContext> drain_mcxt;
	std::optional<buffer::YaapSpillStore>          peer_spill;
	PgVector<buffer::YaapSpillExtent>              peer_extents;
	size_t                                         drain_extent_idx = 0;
	TupleDataCollection                           *drain_reloaded = nullptr;
	uint32_t                                       drain_row_idx = 0;
	uint64_t                                       drain_start_row_num = 0;
	uint64_t                                       drain_emitted = 0;
	PgVector<StreamingSavedVal>                    drain_snaps;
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

static void
EmitStreamingAggOutput(PipelineChunk &chunk,
                       const WindowFuncDesc &wf,
                       uint16_t dst_row,
                       const StreamingWinFuncState &fs)
{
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

	if (wf.kind == WindowFuncKind::COUNT)
	{
		WriteStreamingWindowOutput(chunk, wf, dst_row, false, fs.cnt, 0, 0.0, nullptr, 0);
	}
	else if (fs.cnt == 0 && !(is_decimal_sum && !fs.decimal_sum.Empty()))
	{
		WriteStreamingWindowOutput(chunk, wf, dst_row, true, 0, 0, 0.0, nullptr, 0);
	}
	else if (is_string_out)
	{
		WriteStreamingWindowOutput(chunk, wf, dst_row, false, 0, 0, 0.0,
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
		WriteStreamingWindowOutput(chunk, wf, dst_row, false, 0, 0, res, nullptr, 0);
	}
	else if (is_decimal_sum)
	{
		const NumericWideInt res = fs.decimal_sum.HasSpecial()
			? fs.decimal_sum.SumResult()
			: DecimalFrameAverage(wf, fs.decimal_sum.sum, fs.decimal_sum.finite,
			                      wf.kind == WindowFuncKind::AVG);
		WriteStreamingWindowOutput(chunk, wf, dst_row, false, 0, res, 0.0, nullptr, 0);
	}
	else
	{
		const NumericWideInt res = (wf.kind == WindowFuncKind::AVG)
			? DecimalFrameAverage(wf, fs.acc_i, fs.cnt, true)
			: fs.acc_i;
		WriteStreamingWindowOutput(chunk, wf, dst_row, false,
		                           static_cast<int64_t>(res), res, 0.0, nullptr, 0);
	}
}

static void
SnapshotStreamingPeerOutputs(const WindowFuncDesc *window_funcs,
                             uint16_t n_window_funcs,
                             const StreamingWindowOperatorState &st,
                             PgVector<StreamingSavedVal> &snaps)
{
	for (uint16_t w = 0; w < n_window_funcs; ++w)
	{
		const WindowFuncDesc &wf = window_funcs[w];
		const StreamingWinFuncState &fs = st.func_states[w];
		StreamingSavedVal &dst = snaps[w];
		dst.is_null = true;
		dst.i64 = 0;
		dst.wide = 0;
		dst.f64 = 0.0;
		dst.str_bytes.clear();

		switch (wf.kind)
		{
			case WindowFuncKind::ROW_NUMBER:
				dst.is_null = false;
				break;
			case WindowFuncKind::RANK:
				dst.is_null = false;
				dst.i64 = static_cast<int64_t>(st.peer_start_row);
				break;
			case WindowFuncKind::DENSE_RANK:
				dst.is_null = false;
				dst.i64 = st.dense_rank;
				break;
			case WindowFuncKind::FIRST_VALUE:
				dst.is_null = fs.first_val.is_null;
				dst.i64 = fs.first_val.i64;
				dst.wide = fs.first_val.wide;
				dst.f64 = fs.first_val.f64;
				if (!dst.is_null)
					dst.str_bytes.assign(fs.first_val.str_bytes.begin(), fs.first_val.str_bytes.end());
				break;
			case WindowFuncKind::COUNT:
				dst.is_null = false;
				dst.i64 = fs.cnt;
				break;
			case WindowFuncKind::SUM:
			case WindowFuncKind::AVG:
			case WindowFuncKind::MIN:
			case WindowFuncKind::MAX:
			{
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

				if (fs.cnt == 0 && !(is_decimal_sum && !fs.decimal_sum.Empty()))
				{
					dst.is_null = true;
				}
				else if (is_string_out)
				{
					dst.is_null = false;
					dst.str_bytes.assign(fs.best_str.begin(), fs.best_str.end());
				}
				else if (is_double_out)
				{
					dst.is_null = false;
					dst.f64 = is_f32_sum
						? static_cast<double>(fs.acc_f32)
						: ((wf.kind == WindowFuncKind::AVG)
							? (fs.acc_d / static_cast<double>(fs.cnt))
							: fs.acc_d);
				}
				else if (is_decimal_sum)
				{
					dst.is_null = false;
					dst.wide = fs.decimal_sum.HasSpecial()
						? fs.decimal_sum.SumResult()
						: DecimalFrameAverage(wf, fs.decimal_sum.sum, fs.decimal_sum.finite,
						                      wf.kind == WindowFuncKind::AVG);
				}
				else
				{
					dst.is_null = false;
					const NumericWideInt res = (wf.kind == WindowFuncKind::AVG)
						? DecimalFrameAverage(wf, fs.acc_i, fs.cnt, true)
						: fs.acc_i;
					dst.i64 = static_cast<int64_t>(res);
					dst.wide = res;
				}
				break;
			}
			default:
				YAAP_ERROR("pg_yaap: unsupported window function kind %u in peer-buffered ExecStreamingWindow",
				           static_cast<unsigned>(wf.kind));
		}
	}
}

static void
EnsurePeerStageAllocated(const TupleDataLayout *layout, StreamingWindowOperatorState &st)
{
	if (st.peer_stage != nullptr)
		return;
	const uint32_t cap_rows = PIPELINE_DEFAULT_CHUNK_SIZE;
	const uint32_t heap_cap = TdcLayoutHasAnyString(layout)
		? std::min<uint32_t>(256u * 1024u,
			std::max<uint32_t>(32u * 1024u, TupleDataCollectionDefaultHeapCapacity(layout, cap_rows)))
		: 0u;
	const size_t alloc_size = TupleDataCollectionAllocSize(cap_rows, layout->row_width, heap_cap);
	st.peer_stage = yaap::postgres::InvokePgKernelCall([&]() {
		const int flags = MCXT_ALLOC_ZERO | ((alloc_size > MaxAllocSize) ? MCXT_ALLOC_HUGE : 0);
		return static_cast<TupleDataCollection *>(
			MemoryContextAllocExtended(st.mcxt, alloc_size, flags));
	});
	TupleDataCollectionInit(st.peer_stage, cap_rows, layout->row_width, InvalidDsaPointer, heap_cap);
}

static void
SpillPeerStage(StreamingWindowOperatorState &st)
{
	if (st.peer_stage == nullptr || pg_atomic_read_u32(&st.peer_stage->row_count) == 0)
		return;
	if (!st.peer_spill_mcxt)
		st.peer_spill_mcxt.emplace(yaap::postgres::ScopedMemoryContext::Create(
			st.mcxt, "StreamingWinPeerSpill", ALLOCSET_DEFAULT_SIZES));
	if (!st.peer_spill)
		st.peer_spill.emplace(st.peer_spill_mcxt->get());
	yaap::postgres::ScopedMemoryContextSwitch sw(st.peer_spill_mcxt->get());
	buffer::YaapSpillExtent extent{};
	if (!buffer::YaapSegmentedTdcSpill(st.peer_stage, &*st.peer_spill, &extent))
		YAAP_ERROR("pg_yaap: streaming window peer-group spill failed");
	st.peer_extents.push_back(extent);
	pg_atomic_write_u32(&st.peer_stage->row_count, 0);
	pg_atomic_write_u32(&st.peer_stage->heap_used, 0);
}

static void
AppendRowToPeerBuffer(const TupleDataLayout *layout,
                      const PipelineChunk &in,
                      uint16_t r,
                      StreamingWindowOperatorState &st)
{
	EnsurePeerStageAllocated(layout, st);
	const bool has_strings = TdcLayoutHasAnyString(layout);
	const uint32_t req_heap = has_strings
		? TupleDataCollectionRequiredHeapBytesForChunkRow(layout, in, r)
		: 0u;
	if (req_heap > st.peer_stage->heap_capacity)
	{
		SpillPeerStage(st);
		if (!st.peer_spill_mcxt)
			st.peer_spill_mcxt.emplace(yaap::postgres::ScopedMemoryContext::Create(
				st.mcxt, "StreamingWinPeerSpill", ALLOCSET_DEFAULT_SIZES));
		if (!st.peer_spill)
			st.peer_spill.emplace(st.peer_spill_mcxt->get());
		yaap::postgres::ScopedMemoryContext row_mcxt =
			yaap::postgres::ScopedMemoryContext::Create(
				st.peer_spill_mcxt->get(), "StreamingWinOversizedPeerRow", ALLOCSET_DEFAULT_SIZES);
		const size_t sz = TupleDataCollectionAllocSize(1u, layout->row_width, req_heap);
		auto *single = yaap::postgres::InvokePgKernelCall([&]() {
			const int flags = MCXT_ALLOC_ZERO | ((sz > MaxAllocSize) ? MCXT_ALLOC_HUGE : 0);
			return static_cast<TupleDataCollection *>(
				MemoryContextAllocExtended(row_mcxt.get(), sz, flags));
		});
		TupleDataCollectionInit(single, 1u, layout->row_width, InvalidDsaPointer, req_heap);
		uint8_t *dst = nullptr;
		if (TupleDataCollectionAppendRow(single, &dst) == TDC_INVALID_ROW_INDEX)
			YAAP_ERROR("pg_yaap: streaming window oversized peer row append failed");
		Scatter(layout, single, dst, in, r);
		yaap::postgres::ScopedMemoryContextSwitch sw(st.peer_spill_mcxt->get());
		buffer::YaapSpillExtent extent{};
		if (!buffer::YaapSegmentedTdcSpill(single, &*st.peer_spill, &extent))
			YAAP_ERROR("pg_yaap: streaming window oversized peer row spill failed");
		st.peer_extents.push_back(extent);
		return;
	}
	if (pg_atomic_read_u32(&st.peer_stage->row_count) >= st.peer_stage->row_capacity ||
	    (has_strings && !TupleDataCollectionHasSpaceForAppend(st.peer_stage, req_heap)))
		SpillPeerStage(st);
	uint8_t *dst = nullptr;
	if (TupleDataCollectionAppendRow(st.peer_stage, &dst) == TDC_INVALID_ROW_INDEX)
		YAAP_ERROR("pg_yaap: streaming window peer stage overflow");
	Scatter(layout, st.peer_stage, dst, in, r);
}

static void
FinishPeerDrain(StreamingWindowOperatorState &st)
{
	st.draining_peer = false;
	st.drain_extent_idx = 0;
	st.drain_reloaded = nullptr;
	st.drain_row_idx = 0;
	st.drain_emitted = 0;
	st.drain_mcxt.reset();
	if (st.peer_stage != nullptr)
	{
		pg_atomic_write_u32(&st.peer_stage->row_count, 0);
		pg_atomic_write_u32(&st.peer_stage->heap_used, 0);
	}
	if (st.peer_spill)
	{
		st.peer_spill->Close();
		st.peer_spill.reset();
	}
	st.peer_extents.clear();
	if (st.peer_spill_mcxt)
		yaap::postgres::InvokePgKernelCall([&]() { MemoryContextReset(st.peer_spill_mcxt->get()); });
}

static void
DrainPeerIntoChunk(ExecCtx &ctx,
                   const TupleDataLayout *layout,
                   const WindowFuncDesc *window_funcs,
                   uint16_t n_window_funcs,
                   StreamingWindowOperatorState &st,
                   PipelineChunk &out)
{
	while (st.draining_peer && out.count < PIPELINE_DEFAULT_CHUNK_SIZE &&
	       (out.count == 0 || !out.string_budget_reached()))
	{
		if (PipelineCancelRequestedEvery(ctx, out.count))
		{
			FinishPeerDrain(st);
			return;
		}
		const TupleDataCollection *cur_tdc = nullptr;
		if (st.drain_extent_idx < st.peer_extents.size())
		{
			if (st.drain_reloaded == nullptr)
			{
				st.drain_mcxt.reset();
				st.drain_mcxt.emplace(yaap::postgres::ScopedMemoryContext::Create(
					st.mcxt, "StreamingWinPeerReload", ALLOCSET_DEFAULT_SIZES));
				st.drain_reloaded = buffer::YaapSegmentedTdcReload(
					st.peer_extents[st.drain_extent_idx], &*st.peer_spill,
					st.drain_mcxt->get(), InvalidDsaPointer);
				st.drain_row_idx = 0;
			}
			cur_tdc = st.drain_reloaded;
		}
		else
		{
			cur_tdc = st.peer_stage;
		}

		const uint32_t cur_rows = cur_tdc != nullptr
			? pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&cur_tdc->row_count))
			: 0u;
		if (st.drain_row_idx >= cur_rows)
		{
			if (st.drain_extent_idx < st.peer_extents.size())
			{
				++st.drain_extent_idx;
				st.drain_reloaded = nullptr;
				st.drain_mcxt.reset();
				st.drain_row_idx = 0;
				continue;
			}
			FinishPeerDrain(st);
			return;
		}

		while (st.drain_row_idx < cur_rows &&
		       out.count < PIPELINE_DEFAULT_CHUNK_SIZE &&
		       (out.count == 0 || !out.string_budget_reached()))
		{
			const uint16_t dst_row = out.count++;
			const uint8_t *row_ptr = TupleDataCollectionGetRowConst(cur_tdc, st.drain_row_idx++);
			Gather(layout, cur_tdc, row_ptr, out, dst_row);
			if (dst_row == 0)
			{
				for (uint16_t w = 0; w < n_window_funcs; ++w)
				{
					out.ensure_column(window_funcs[w].out_chunk_slot, window_funcs[w].out_storage_phys);
					if (window_funcs[w].out_is_decimal != 0)
						out.clear_dec_special_bit(window_funcs[w].out_chunk_slot);
				}
			}
			const uint64_t rn = st.drain_start_row_num + st.drain_emitted++;
			for (uint16_t w = 0; w < n_window_funcs; ++w)
			{
				const WindowFuncDesc &wf = window_funcs[w];
				if (wf.kind == WindowFuncKind::ROW_NUMBER)
				{
					WriteStreamingWindowOutput(out, wf, dst_row, false,
					                           static_cast<int64_t>(rn), 0, 0.0, nullptr, 0);
				}
				else
				{
					const StreamingSavedVal &sv = st.drain_snaps[w];
					WriteStreamingWindowOutput(
						out, wf, dst_row, sv.is_null, sv.i64, sv.wide, sv.f64,
						sv.str_bytes.data(), static_cast<uint32_t>(sv.str_bytes.size()));
				}
			}
		}
	}
}

}  /* namespace */

namespace window_detail {

void
AccumulateStreamingAggRow(const TupleDataLayout *layout,
                          const WindowFuncDesc &wf,
                          const PipelineChunk &chunk,
                          uint16_t r,
                          StreamingWinFuncState &fs)
{
	bool passes_filter = true;
	if (wf.filter_col_idx != UINT16_MAX)
	{
		const uint16_t fslot = layout->columns[wf.filter_col_idx].src_col_idx;
		passes_filter = !chunk.is_null(fslot, r) && (chunk.get_uint8(fslot, r) != 0);
	}
	if (!passes_filter)
		return;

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
		(wf.arg_col_idx < layout->column_count) &&
		((layout->columns[wf.arg_col_idx].flags & kTdcColFlagTrimsTrailingSpaces) == 0);

	if (wf.kind == WindowFuncKind::COUNT)
	{
		if (wf.arg_col_idx == UINT16_MAX ||
		    !chunk.is_null(layout->columns[wf.arg_col_idx].src_col_idx, r))
			++fs.cnt;
		return;
	}
	if (is_string_out)
	{
		const char *p = nullptr;
		uint32_t len = 0;
		bool is_null = false;
		ReadChunkAsString(layout, wf.arg_col_idx, chunk, r, p, len, is_null);
		if (!is_null)
		{
			if (!fs.has_str)
			{
				fs.best_str.assign(p, p + len);
				fs.has_str = true;
			}
			else
			{
				const uint8_t cflags = layout->columns[wf.arg_col_idx].flags;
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
		return;
	}
	if (is_double_out)
	{
		bool is_null = false;
		const double v = ReadChunkAsDouble(layout, wf.arg_col_idx, chunk, r, is_null);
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
		return;
	}

	bool is_null = false;
	const NumericWideInt v = ReadChunkAsWideInt(layout, wf.arg_col_idx, chunk, r, is_null);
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

void
FinalizeStreamingAggToOutputCol(const WindowFuncDesc &wf,
                                const StreamingWinFuncState &fs,
                                WindowFuncOutputCol &fo)
{
	const auto out_bank = yaap::core::CanonicalBankType(wf.out_storage_phys);
	const bool is_double_out =
		(out_bank == yaap::core::PhysicalType::FLOAT32 ||
		 out_bank == yaap::core::PhysicalType::FLOAT64);
	const bool is_string_out = (out_bank == yaap::core::PhysicalType::STRING);
	const bool is_numeric_out =
		(out_bank == yaap::core::PhysicalType::INT128 ||
		 (out_bank == yaap::core::PhysicalType::INT64 && wf.out_is_decimal != 0));
	const bool is_decimal_sum =
		is_numeric_out && (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG);

	fo.nulls.assign(1u, 0u);
	if (wf.kind == WindowFuncKind::COUNT)
	{
		fo.int64_vals.assign(1u, fs.cnt);
		return;
	}
	if (is_string_out)
	{
		fo.owned_arena.clear();
		fo.str_vals.resize(1u);
		if (!fs.has_str)
			fo.nulls[0] = 1;
		else
			fo.str_vals[0] = fo.StoreOwnedBytes(
				fs.best_str.data(), static_cast<uint32_t>(fs.best_str.size()));
		return;
	}
	if (is_double_out)
	{
		fo.double_vals.resize(1u, 0.0);
		if (fs.cnt == 0)
			fo.nulls[0] = 1;
		else if (wf.kind == WindowFuncKind::SUM && out_bank == yaap::core::PhysicalType::FLOAT32)
			fo.double_vals[0] = static_cast<double>(fs.acc_f32);
		else if (wf.kind == WindowFuncKind::AVG)
			fo.double_vals[0] = fs.acc_d / static_cast<double>(fs.cnt);
		else
			fo.double_vals[0] = fs.acc_d;
		return;
	}
	if (is_decimal_sum)
	{
		fo.wide_vals.resize(1u, WideIntFromInt64(0));
		if (fs.decimal_sum.Empty())
			fo.nulls[0] = 1;
		else if (fs.decimal_sum.HasSpecial())
			fo.wide_vals[0] = fs.decimal_sum.SumResult();
		else
			fo.wide_vals[0] = DecimalFrameAverage(
				wf, fs.decimal_sum.sum, fs.decimal_sum.finite, wf.kind == WindowFuncKind::AVG);
		return;
	}
	if (is_numeric_out)
		fo.wide_vals.resize(1u, WideIntFromInt64(0));
	else
		fo.int64_vals.resize(1u, 0);
	if (fs.cnt == 0)
	{
		fo.nulls[0] = 1;
		return;
	}
	const NumericWideInt res = (wf.kind == WindowFuncKind::AVG)
		? DecimalFrameAverage(wf, fs.acc_i, fs.cnt, true)
		: fs.acc_i;
	if (is_numeric_out)
		fo.wide_vals[0] = res;
	else
		fo.int64_vals[0] = static_cast<int64_t>(res);
}

}  /* namespace window_detail */

/* Keep in sync with SelectWindowExecMode() in
 * src/optimizer/physical/physical_operator_selection.cpp (has_range_peer_agg /
 * has_row_specific_func): any RANGE running agg that cannot run in-place
 * without knowing the peer-group boundary enables spillable peer buffering. */
bool
ExecStreamingWindow::ComputeNeedsPeerBuffer(uint16_t n_partition_keys,
                                            std::span<const SortKeyDesc> order_keys,
                                            std::span<const WindowFuncDesc> window_funcs) noexcept
{
	if (order_keys.size() <= n_partition_keys)
		return false;
	const SortKeyDesc *eff_order_keys = order_keys.data() + n_partition_keys;
	const uint16_t eff_n_order_keys = static_cast<uint16_t>(order_keys.size() - n_partition_keys);
	for (const WindowFuncDesc &wf : window_funcs)
	{
		if (wf.frame_mode != WindowFrameModeDesc::RANGE)
			continue;
		if (wf.kind != WindowFuncKind::MIN && wf.kind != WindowFuncKind::MAX &&
		    wf.kind != WindowFuncKind::SUM && wf.kind != WindowFuncKind::AVG &&
		    wf.kind != WindowFuncKind::COUNT)
			continue;
		const auto out_bank = yaap::core::CanonicalBankType(wf.out_storage_phys);
		const bool is_float = (out_bank == yaap::core::PhysicalType::FLOAT32 ||
		                       out_bank == yaap::core::PhysicalType::FLOAT64);
		bool matches_order = false;
		if ((wf.kind == WindowFuncKind::MIN || wf.kind == WindowFuncKind::MAX) &&
		    !is_float && wf.filter_col_idx == UINT16_MAX && wf.arg_col_idx != UINT16_MAX)
		{
			for (uint16_t k = 0; k < eff_n_order_keys; ++k)
			{
				if (eff_order_keys[k].col_idx == wf.arg_col_idx &&
				    (out_bank != yaap::core::PhysicalType::STRING ||
				     eff_order_keys[k].collation_oid == wf.arg_collation_oid))
				{
					matches_order = true;
					break;
				}
			}
		}
		if (!matches_order)
			return true;
	}
	return false;
}

std::unique_ptr<OperatorState>
ExecStreamingWindow::GetOperatorState(ExecCtx &ctx)
{
	auto state = MakePgUnique<StreamingWindowOperatorState>(ctx.mcxt, ctx.mcxt);
	state->func_states.reserve(n_window_funcs_);
	if (needs_peer_buffer_)
	{
		state->need_order_key_cmp = true;
		state->drain_snaps.reserve(n_window_funcs_);
		for (uint16_t w = 0; w < n_window_funcs_; ++w)
			state->drain_snaps.emplace_back(ctx.mcxt);
	}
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
					AccumulateStreamingAggRow(layout_, wf, chunk, r, fs);
					EmitStreamingAggOutput(chunk, wf, r, fs);
					break;

				default:
					YAAP_ERROR("pg_yaap: unsupported window function kind %u in ExecStreamingWindow",
					           static_cast<unsigned>(wf.kind));
			}
		}
	}

	return OperatorResultType::HAVE_MORE_OUTPUT;
}

OperatorResultType
ExecStreamingWindow::Execute(ExecCtx &ctx,
                             PipelineChunk &in,
                             PipelineChunk &out,
                             OperatorState &op_state)
{
	if (layout_ == nullptr)
		YAAP_ERROR("pg_yaap: streaming window layout missing");

	auto &st = static_cast<StreamingWindowOperatorState &>(op_state);
	const uint16_t eff_n_order_keys = (n_order_keys_ > n_partition_keys_)
		? static_cast<uint16_t>(n_order_keys_ - n_partition_keys_)
		: 0u;
	const SortKeyDesc *eff_order_keys = order_keys_ + n_partition_keys_;

	if (st.draining_peer)
	{
		DrainPeerIntoChunk(ctx, layout_, window_funcs_, n_window_funcs_, st, out);
		if (out.count > 0)
			return OperatorResultType::HAVE_MORE_OUTPUT;
	}

	while (st.in_cursor < in.count)
	{
		if (PipelineCancelRequestedEvery(ctx, st.in_cursor))
			return OperatorResultType::FINISHED;
		const uint16_t r = st.in_cursor;
		const bool part_changed = (n_partition_keys_ > 0 && st.has_prev_partition_key &&
		    !SameOrderKeyAsSaved(layout_, order_keys_, n_partition_keys_, in, r, st.prev_partition_keys));
		const bool order_changed = !part_changed && eff_n_order_keys > 0 && st.has_prev_order_key &&
		    !SameOrderKeyAsSaved(layout_, eff_order_keys, eff_n_order_keys, in, r, st.prev_order_keys);

		if (st.peer_open && (part_changed || order_changed))
		{
			SnapshotStreamingPeerOutputs(window_funcs_, n_window_funcs_, st, st.drain_snaps);
			st.drain_start_row_num = st.peer_start_row;
			st.drain_extent_idx = 0;
			st.drain_reloaded = nullptr;
			st.drain_row_idx = 0;
			st.drain_emitted = 0;
			st.peer_open = false;
			st.draining_peer = true;
			DrainPeerIntoChunk(ctx, layout_, window_funcs_, n_window_funcs_, st, out);
			if (out.count > 0)
				return OperatorResultType::HAVE_MORE_OUTPUT;
		}

		if (n_partition_keys_ > 0 && (!st.has_prev_partition_key || part_changed))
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
				SaveChunkColumnForOrderKey(layout_, order_keys_[k].col_idx, in, r, st.prev_partition_keys[k]);
			st.has_prev_partition_key = true;
		}
		++st.row_num;
		if (eff_n_order_keys > 0 && (!st.has_prev_order_key || order_changed))
		{
			st.peer_start_row = st.row_num;
			++st.dense_rank;
			for (uint16_t k = 0; k < eff_n_order_keys; ++k)
				SaveChunkColumnForOrderKey(layout_, eff_order_keys[k].col_idx, in, r, st.prev_order_keys[k]);
			st.has_prev_order_key = true;
		}
		else if (!st.peer_open)
		{
			st.peer_start_row = st.row_num;
		}

		for (uint16_t w = 0; w < n_window_funcs_; ++w)
		{
			const WindowFuncDesc &wf = window_funcs_[w];
			StreamingWinFuncState &fs = st.func_states[w];
			switch (wf.kind)
			{
				case WindowFuncKind::ROW_NUMBER:
				case WindowFuncKind::RANK:
				case WindowFuncKind::DENSE_RANK:
					break;
				case WindowFuncKind::FIRST_VALUE:
					if (!fs.first_captured)
					{
						SaveChunkValueForFunc(layout_, wf.arg_col_idx, wf, in, r, fs.first_val);
						fs.first_captured = true;
					}
					break;
				case WindowFuncKind::COUNT:
				case WindowFuncKind::SUM:
				case WindowFuncKind::AVG:
				case WindowFuncKind::MIN:
				case WindowFuncKind::MAX:
					AccumulateStreamingAggRow(layout_, wf, in, r, fs);
					break;
				default:
					YAAP_ERROR("pg_yaap: unsupported window function kind %u in peer-buffered ExecStreamingWindow",
					           static_cast<unsigned>(wf.kind));
			}
		}
		AppendRowToPeerBuffer(layout_, in, r, st);
		st.peer_open = true;
		++st.in_cursor;
	}

	st.in_cursor = 0;
	return OperatorResultType::NEED_MORE_INPUT;
}

OperatorResultType
ExecStreamingWindow::FinalExecute(ExecCtx &ctx, PipelineChunk &out, OperatorState &op_state)
{
	if (layout_ == nullptr)
		YAAP_ERROR("pg_yaap: streaming window layout missing");

	auto &st = static_cast<StreamingWindowOperatorState &>(op_state);
	if (st.peer_open)
	{
		SnapshotStreamingPeerOutputs(window_funcs_, n_window_funcs_, st, st.drain_snaps);
		st.drain_start_row_num = st.peer_start_row;
		st.drain_extent_idx = 0;
		st.drain_reloaded = nullptr;
		st.drain_row_idx = 0;
		st.drain_emitted = 0;
		st.peer_open = false;
		st.draining_peer = true;
	}
	if (st.draining_peer)
	{
		DrainPeerIntoChunk(ctx, layout_, window_funcs_, n_window_funcs_, st, out);
		if (out.count > 0)
			return OperatorResultType::HAVE_MORE_OUTPUT;
	}
	return OperatorResultType::NEED_MORE_INPUT;
}

}  // namespace pg_yaap::pipeline
