/*
 * pipeline/tuple_data_ops.cpp
 *
 * Stateless row<->chunk codec + hash/match/agg-update primitives. Spec:
 * .sisyphus/plans/3g2-tuple-data-collection-design.md §3.2, §4, §10 step 2.
 *
 * Layout invariant note: TupleDataLayout advances row offsets by each
 * column's aligned physical width. Scatter writes the exact physical value at
 * `col.offset` (including 16-byte VecStringRef values). HashGroup / MatchGroup
 * use typed comparison for STRING_REF and width-bound byte comparison for
 * fixed-width values.
 * This is critical for Q1 group-by (returnflag,linestatus) being two int32
 * cols: hashing the slot would still be deterministic, but matching
 * against a freshly-zeroed dst row would falsely accept any 4-byte int32
 * value — so we keep both consistently width-bound.
 */


#include "row_store/tuple_data_ops_internal.hpp"

namespace pg_yaap {
namespace pipeline {

using namespace tuple_ops_detail;

namespace {

static inline void
WriteChunkFromSignedInt64(PipelineChunk &chunk,
                           uint16_t slot,
                           uint16_t row_idx,
                           yaap::core::PhysicalType phys,
                           int64_t val)
{
	const uint8_t s = static_cast<uint8_t>(slot);
	switch (yaap::core::CanonicalBankType(phys))
	{
		case yaap::core::PhysicalType::INT8:
			chunk.uint8_columns[s][row_idx] = static_cast<uint8_t>(val);
			break;
		case yaap::core::PhysicalType::INT16:
			chunk.int16_columns[s][row_idx] = static_cast<int16_t>(val);
			break;
		case yaap::core::PhysicalType::INT32:
			chunk.int32_columns[s][row_idx] = static_cast<int32_t>(val);
			break;
		case yaap::core::PhysicalType::UINT32:
			chunk.uint32_columns[s][row_idx] = static_cast<uint32_t>(val);
			break;
		case yaap::core::PhysicalType::INT64:
		default:
			chunk.int64_columns[s][row_idx] = val;
			break;
	}
}


}  /* namespace */

void
GatherGenericCallbackAgg(const TdcAggregateDesc &agg,
                         const uint8_t *row_ptr,
                         PipelineChunk &chunk,
                         uint16_t out_col,
                         uint16_t row_idx)
{
	const auto *fn = ResolveGenericCallbackAggOrError(agg);
	alignas(16) uint8_t out_buf[16]{};
	const bool is_valid = fn->finalize(row_ptr + agg.offset, out_buf);
	const yaap::core::PhysicalType bank = yaap::core::CanonicalBankType(agg.output_phys);
	if (!is_valid)
	{
		chunk.set_null(out_col, row_idx);
		switch (bank)
		{
			case yaap::core::PhysicalType::INT8:    chunk.uint8_columns[out_col][row_idx] = 0; break;
			case yaap::core::PhysicalType::INT16:   chunk.int16_columns[out_col][row_idx] = 0; break;
			case yaap::core::PhysicalType::INT32:   chunk.int32_columns[out_col][row_idx] = 0; break;
			case yaap::core::PhysicalType::UINT32:  chunk.uint32_columns[out_col][row_idx] = 0; break;
			case yaap::core::PhysicalType::INT64:   chunk.int64_columns[out_col][row_idx] = 0; break;
			case yaap::core::PhysicalType::INT128:  chunk.int128_columns[out_col][row_idx] = WideIntFromInt64(0); break;
			case yaap::core::PhysicalType::FLOAT32: chunk.float32_columns[out_col][row_idx] = 0.0f; break;
			case yaap::core::PhysicalType::FLOAT64: chunk.double_columns[out_col][row_idx] = 0.0; break;
			default: break;
		}
		return;
	}
	chunk.set_valid(out_col, row_idx);
	switch (bank)
	{
		case yaap::core::PhysicalType::INT8:
			std::memcpy(&chunk.uint8_columns[out_col][row_idx], out_buf, sizeof(uint8_t));
			break;
		case yaap::core::PhysicalType::INT16:
			std::memcpy(&chunk.int16_columns[out_col][row_idx], out_buf, sizeof(int16_t));
			break;
		case yaap::core::PhysicalType::INT32:
			std::memcpy(&chunk.int32_columns[out_col][row_idx], out_buf, sizeof(int32_t));
			break;
		case yaap::core::PhysicalType::UINT32:
			std::memcpy(&chunk.uint32_columns[out_col][row_idx], out_buf, sizeof(uint32_t));
			break;
		case yaap::core::PhysicalType::INT64:
			std::memcpy(&chunk.int64_columns[out_col][row_idx], out_buf, sizeof(int64_t));
			break;
		case yaap::core::PhysicalType::INT128:
			std::memcpy(&chunk.int128_columns[out_col][row_idx], out_buf, sizeof(NumericWideInt));
			break;
		case yaap::core::PhysicalType::FLOAT32:
			std::memcpy(&chunk.float32_columns[out_col][row_idx], out_buf, sizeof(float));
			break;
		case yaap::core::PhysicalType::FLOAT64:
			std::memcpy(&chunk.double_columns[out_col][row_idx], out_buf, sizeof(double));
			break;
		default:
			elog(ERROR, "pg_yaap: unsupported generic aggregate output bank %u",
				 static_cast<unsigned>(bank));
	}
}

static inline void
ScatterGroupColumns(const TupleDataLayout *layout,
                    TupleDataCollection *tdc,
                    uint8_t *row_ptr,
                    const PipelineChunk &chunk,
                    uint16_t row_idx)
{
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		Assert(col.src_col_idx < kDataChunkMaxSlots);
		if (layout->validity_width > 0 && chunk.is_null(static_cast<uint8_t>(col.src_col_idx), row_idx))
		{
			std::memset(row_ptr + col.offset, 0, col.width);
			continue;
		}

		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t v = chunk.get_uint8(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t v = chunk.get_int16(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t v = chunk.get_int32(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t v = chunk.get_uint32(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t v = chunk.get_int64(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt v = chunk.get_int128(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float v = chunk.get_float32(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double v = chunk.get_double(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				const VecStringRef src = chunk.get_string_ref(col.src_col_idx, row_idx);
				const char *ptr = chunk.get_string_ptr(col.src_col_idx, row_idx);
				VecStringRef dst;
				if ((ptr == nullptr && src.len != 0) || tdc == nullptr ||
					!TupleDataCollectionStoreStringBytes(tdc, ptr, src.len, &dst))
					elog(ERROR,
						"pg_yaap: STRING_REF row-store scatter failed (slot=%u row=%u len=%u offset=%u inline=%d arena=%zu heap_used=%u heap_capacity=%u)",
						static_cast<unsigned>(col.src_col_idx),
						static_cast<unsigned>(row_idx),
						src.len,
						src.offset,
						VecStringRefIsInline(src) ? 1 : 0,
						chunk.string_arena.size(),
						tdc != nullptr ? pg_atomic_read_u32(&tdc->heap_used) : 0,
						tdc != nullptr ? tdc->heap_capacity : 0);
				std::memcpy(row_ptr + col.offset, &dst, sizeof(dst));
				break;
			}
		}
	}
	if (layout->validity_width > 0)
	{
		auto *bitmap = row_ptr + TupleDataLayoutValidityOffset(layout);
		std::memset(bitmap, 0, layout->validity_width);
		for (uint16_t i = 0; i < layout->column_count; ++i)
			if (chunk.is_null(static_cast<uint8_t>(layout->columns[i].src_col_idx), row_idx))
				bitmap[i >> 3] |= static_cast<uint8_t>(1u << (i & 7u));
	}
}

void
ScatterGroupOnly(const TupleDataLayout *layout,
                 TupleDataCollection *tdc,
                 uint8_t *row_ptr,
                 const PipelineChunk &chunk,
                 uint16_t row_idx)
{
	Assert(layout != nullptr && row_ptr != nullptr);
	Assert(row_idx < chunk.count);
	ScatterGroupColumns(layout, tdc, row_ptr, chunk, row_idx);
	InitAggregateRowStates(layout, row_ptr);
}

void
Scatter(const TupleDataLayout *layout,
        TupleDataCollection *tdc,
        uint8_t *row_ptr,
        const PipelineChunk &chunk,
        uint16_t row_idx)
{
	Assert(layout != nullptr && row_ptr != nullptr);
	Assert(row_idx < chunk.count);

	ScatterGroupColumns(layout, tdc, row_ptr, chunk, row_idx);

	const uint16_t agg_chunk_base = layout->column_count;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		const bool is_null = chunk.is_null(static_cast<uint8_t>(agg_chunk_base + a), row_idx);
		if (agg.kind == TdcAggKind::SUM_INT64)
		{
			const int64_t v = is_null ? 0 : chunk.get_int64(agg_chunk_base + a, row_idx);
			const int64_t cnt = is_null ? 0 : 1;
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
			std::memcpy(row_ptr + agg.offset + 8, &cnt, sizeof(cnt));
		}
		else if (agg.kind == TdcAggKind::SUM_NUMERIC || agg.kind == TdcAggKind::AVG_NUMERIC)
		{
			/* A special value is the state's flag, as if it had been summed. */
			NumericWideInt v = WideIntFromInt64(0);
			int64_t word = 0;
			if (!is_null)
			{
				v = chunk.get_int128(agg_chunk_base + a, row_idx);
				const int64_t flag = DecimalSumFlagOf(v);
				if (flag != 0)
					v = WideIntFromInt64(0);
				word = 1 | flag;
			}
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
			std::memcpy(row_ptr + agg.offset + 16, &word, sizeof(word));
		}
		else if (agg.kind == TdcAggKind::STDDEV_SAMP)
		{
			const int64_t cnt = is_null ? 0 : 1;
			NumericWideInt raw = WideIntFromInt64(0);
			if (!is_null)
				raw = chunk.get_int128(agg_chunk_base + a, row_idx);
			const double mean = (is_null || !yaap::core::IsDecimalSpecial(raw))
				? static_cast<double>(raw)
				: std::numeric_limits<double>::quiet_NaN();
			const double m2 = 0.0;
			std::memcpy(row_ptr + agg.offset, &cnt, sizeof(cnt));
			std::memcpy(row_ptr + agg.offset + 8, &mean, sizeof(mean));
			std::memcpy(row_ptr + agg.offset + 16, &m2, sizeof(m2));
		}
		else if (agg.kind == TdcAggKind::MIN_INT128 || agg.kind == TdcAggKind::MAX_INT128)
		{
			const NumericWideInt v = is_null ? WideIntFromInt64(0) : chunk.get_int128(agg_chunk_base + a, row_idx);
			const int64_t has_val = is_null ? 0 : 1;
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
			std::memcpy(row_ptr + agg.offset + 16, &has_val, sizeof(has_val));
		}
		else if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MAX_INT64)
		{
			const int64_t v = is_null
				? 0
				: ReadChunkSignedInt64(chunk, agg_chunk_base + a, row_idx, agg.output_phys);
			const int64_t has_val = is_null ? 0 : 1;
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
			std::memcpy(row_ptr + agg.offset + 8, &has_val, sizeof(has_val));
		}
		else if (agg.kind == TdcAggKind::MIN_NUMERIC || agg.kind == TdcAggKind::MAX_NUMERIC)
		{
			const int64_t v = is_null
				? (agg.kind == TdcAggKind::MIN_NUMERIC ? INT64_MAX : INT64_MIN)
				: chunk.get_int64(agg_chunk_base + a, row_idx);
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
		}
		else if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
		{
			const VecStringRef src = chunk.get_string_ref(agg_chunk_base + a, row_idx);
			const char *ptr = chunk.get_string_ptr(agg_chunk_base + a, row_idx);
			VecStringRef dst{};
			if ((ptr == nullptr && src.len != 0) || tdc == nullptr ||
				!TupleDataCollectionStoreStringBytes(tdc, ptr, src.len, &dst))
				elog(ERROR, "pg_yaap: MIN/MAX STRING_REF scatter failed");
			std::memcpy(row_ptr + agg.offset, &dst, sizeof(dst));
		}
		else if (agg.kind == TdcAggKind::GENERIC_CALLBACK)
		{
			const auto *fn = ResolveGenericCallbackAggOrError(agg);
			fn->init_state(row_ptr + agg.offset);
			UpdateGenericCallbackFromChunkSlot(
				fn, row_ptr + agg.offset, chunk, agg_chunk_base + a, row_idx, agg.output_phys);
		}
		else
		{
			int64_t v = chunk.get_int64(agg_chunk_base + a, row_idx);
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
		}
	}
}

template <bool DenseGroupSlots>
static inline void
GatherImpl(const TupleDataLayout *layout,
           const TupleDataCollection *tdc,
           const uint8_t *row_ptr,
           PipelineChunk &chunk,
           uint16_t row_idx)
{
	Assert(layout != nullptr && row_ptr != nullptr);
	Assert(layout->aggregate_count == 0 || layout->column_count + layout->aggregate_count <= kDataChunkMaxSlots);

	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		const uint16_t dst_col = DenseGroupSlots ? i : col.src_col_idx;
		Assert(dst_col < kDataChunkMaxSlots);
		if (layout->validity_width > 0 && TupleDataLayoutColumnIsNull(layout, row_ptr, i))
		{
			chunk.set_null(dst_col, row_idx);
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:      chunk.uint8_columns[dst_col][row_idx] = 0; break;
				case TdcColumnKind::INT16:      chunk.int16_columns[dst_col][row_idx] = 0; break;
				case TdcColumnKind::INT32:      chunk.int32_columns[dst_col][row_idx] = 0; break;
				case TdcColumnKind::UINT32:     chunk.uint32_columns[dst_col][row_idx] = 0; break;
				case TdcColumnKind::INT64:      chunk.int64_columns[dst_col][row_idx] = 0; break;
				case TdcColumnKind::INT128:     chunk.int128_columns[dst_col][row_idx] = WideIntFromInt64(0); break;
				case TdcColumnKind::FLOAT32:    chunk.float32_columns[dst_col][row_idx] = 0.0f; break;
				case TdcColumnKind::FLOAT64:    chunk.double_columns[dst_col][row_idx] = 0.0; break;
				case TdcColumnKind::STRING_REF: chunk.string_columns[dst_col][row_idx] = VecStringRef{0, 0, 0}; break;
			}
			continue;
		}
		chunk.set_valid(dst_col, row_idx);

		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.uint8_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int16_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int32_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.uint32_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int64_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int128_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.float32_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.double_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				VecStringRef v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				const char *ptr = VecStringRefDataPtr(v,
					tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
				if (ptr == nullptr && v.len != 0)
					elog(ERROR, "pg_yaap: STRING_REF gather missing backing storage");
				chunk.string_columns[dst_col][row_idx] =
					chunk.store_string_bytes(ptr, v.len);
				break;
			}
		}
	}

	/* Aggregate state columns: chunk col N+a = aggregate a. */
	const uint16_t agg_chunk_base = layout->column_count;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		const uint16_t out_col = static_cast<uint16_t>(agg_chunk_base + a);
		if (agg.kind == TdcAggKind::SUM_INT64)
		{
			const int64_t sum = ReadInt64At(row_ptr, agg.offset);
			const int64_t count = ReadInt64At(row_ptr, agg.offset + 8);
			if (count != 0)
			{
				chunk.int64_columns[out_col][row_idx] = sum;
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int64_columns[out_col][row_idx] = 0;
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::SUM_NUMERIC)
		{
			NumericWideInt sum = ReadWide128At(row_ptr, agg.offset);
			const int64_t count = ReadInt64At(row_ptr, agg.offset + 16);
			if (count != 0)
			{
				if (DecimalSumHasSpecial(count))
				{
					sum = DecimalSumSpecialResult(count);
					chunk.set_dec_may_have_special(out_col);
				}
				else
				{
					sum = DecimalSumFiniteResult(sum);
				}
				chunk.int128_columns[out_col][row_idx] = sum;
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int128_columns[out_col][row_idx] = WideIntFromInt64(0);
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::AVG_NUMERIC)
		{
			const NumericWideInt sum = ReadWide128At(row_ptr, agg.offset);
			const int64_t count = ReadInt64At(row_ptr, agg.offset + 16);
			if (count != 0)
			{
				NumericWideInt widened = WideIntFromInt64(0);
				if (DecimalSumHasSpecial(count))
				{
					widened = DecimalSumSpecialResult(count);
					chunk.set_dec_may_have_special(out_col);
				}
				else
				{
					widened = DecimalSumAverage(sum, DecimalSumCount(count), kAvgNumericScaleFactor);
				}
				chunk.int128_columns[out_col][row_idx] = widened;
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int128_columns[out_col][row_idx] = WideIntFromInt64(0);
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::STDDEV_SAMP)
		{
			int64_t count = 0;
			double m2 = 0.0;
			std::memcpy(&count, row_ptr + agg.offset, sizeof(count));
			std::memcpy(&m2, row_ptr + agg.offset + 16, sizeof(m2));
			if (count >= 2)
			{
				NumericWideInt widened = WideIntFromInt64(0);
				if (std::isnan(m2))
				{
					/* A special input: PostgreSQL's stddev is NaN. */
					widened = yaap::core::kDecimalNaN;
					chunk.set_dec_may_have_special(out_col);
				}
				else
				{
					const double var = (m2 > 0.0 ? m2 : 0.0) / static_cast<double>(count - 1);
					const double stddev = std::sqrt(var);
					const double scaled_val = stddev * static_cast<double>(kAvgNumericScaleFactor);
					widened = static_cast<NumericWideInt>(scaled_val + 0.5);
				}
				chunk.int128_columns[out_col][row_idx] = widened;
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int128_columns[out_col][row_idx] = WideIntFromInt64(0);
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_INT128 || agg.kind == TdcAggKind::MAX_INT128)
		{
			const int64_t has_val = ReadInt64At(row_ptr, agg.offset + 16);
			if (has_val != 0)
			{
				const NumericWideInt v = ReadWide128At(row_ptr, agg.offset);
				chunk.int128_columns[out_col][row_idx] = v;
				if (yaap::core::IsDecimalSpecial(v))
					chunk.set_dec_may_have_special(out_col);
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int128_columns[out_col][row_idx] = WideIntFromInt64(0);
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MAX_INT64)
		{
			const int64_t has_val = ReadInt64At(row_ptr, agg.offset + 8);
			if (has_val == 0)
			{
				WriteChunkFromSignedInt64(chunk, out_col, row_idx, agg.output_phys, 0);
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				const int64_t v = ReadInt64At(row_ptr, agg.offset);
				WriteChunkFromSignedInt64(chunk, out_col, row_idx, agg.output_phys, v);
				chunk.set_valid(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_NUMERIC)
		{
			const int64_t v = ReadInt64At(row_ptr, agg.offset);
			if (v == INT64_MAX)
			{
				chunk.int64_columns[out_col][row_idx] = 0;
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				chunk.int64_columns[out_col][row_idx] = v;
				if (yaap::core::IsDecimalSpecial(v))
					chunk.set_dec_may_have_special(out_col);
				chunk.set_valid(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MAX_NUMERIC)
		{
			const int64_t v = ReadInt64At(row_ptr, agg.offset);
			if (v == INT64_MIN)
			{
				chunk.int64_columns[out_col][row_idx] = 0;
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				chunk.int64_columns[out_col][row_idx] = v;
				if (yaap::core::IsDecimalSpecial(v))
					chunk.set_dec_may_have_special(out_col);
				chunk.set_valid(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
		{
			VecStringRef ref{};
			std::memcpy(&ref, row_ptr + agg.offset, sizeof(ref));
			if (IsUninitializedStringAgg(ref))
			{
				chunk.string_columns[out_col][row_idx] = VecStringRef{0, 0, 0};
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				const char *ptr = VecStringRefDataPtr(ref,
					tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
				if (ptr == nullptr && ref.len != 0)
					elog(ERROR, "pg_yaap: MIN/MAX STRING_REF gather missing backing storage");
				chunk.string_columns[out_col][row_idx] =
					chunk.store_string_bytes(ptr, ref.len);
				chunk.set_valid(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::GENERIC_CALLBACK)
		{
			GatherGenericCallbackAgg(agg, row_ptr, chunk, out_col, row_idx);
			continue;
		}

		int64_t v;
		std::memcpy(&v, row_ptr + agg.offset, sizeof(v));
		chunk.int64_columns[out_col][row_idx] = v;
		chunk.set_valid(out_col, row_idx);
	}
}

void
Gather(const TupleDataLayout *layout,
       const TupleDataCollection *tdc,
       const uint8_t *row_ptr,
       PipelineChunk &chunk,
       uint16_t row_idx)
{
	GatherImpl<false>(layout, tdc, row_ptr, chunk, row_idx);
}

void
GatherDense(const TupleDataLayout *layout,
            const TupleDataCollection *tdc,
            const uint8_t *row_ptr,
            PipelineChunk &chunk,
            uint16_t row_idx)
{
	GatherImpl<true>(layout, tdc, row_ptr, chunk, row_idx);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
