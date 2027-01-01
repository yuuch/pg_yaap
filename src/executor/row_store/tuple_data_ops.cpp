/*
 * row_store/tuple_data_ops.cpp
 *
 * Stateless row<->chunk scatter/gather primitives. HashGroup / MatchGroup
 * use typed comparison for STRING_REF/floats and width-bound byte comparison
 * for fixed-width columns so uninitialized padding bytes never interfere.
 */


#include "functions/kernels/agg_state_kernels.hpp"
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
	switch (yaap::core::CanonicalBankType(phys))
	{
		case yaap::core::PhysicalType::INT8:
			chunk.uint8_col(slot)[row_idx] = static_cast<uint8_t>(val);
			break;
		case yaap::core::PhysicalType::INT16:
			chunk.int16_col(slot)[row_idx] = static_cast<int16_t>(val);
			break;
		case yaap::core::PhysicalType::INT32:
			chunk.int32_col(slot)[row_idx] = static_cast<int32_t>(val);
			break;
		case yaap::core::PhysicalType::UINT32:
			chunk.uint32_col(slot)[row_idx] = static_cast<uint32_t>(val);
			break;
		case yaap::core::PhysicalType::INT64:
		default:
			chunk.int64_col(slot)[row_idx] = val;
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
	CheckGenericCallbackAggOverflow(fn, row_ptr + agg.offset);
	alignas(16) uint8_t out_buf[16]{};
	const bool is_valid = fn->finalize(row_ptr + agg.offset, out_buf);
	const yaap::core::PhysicalType bank = yaap::core::CanonicalBankType(agg.output_phys);
	if (!is_valid)
	{
		chunk.set_null(out_col, row_idx);
		switch (bank)
		{
			case yaap::core::PhysicalType::INT8:    chunk.uint8_col(out_col)[row_idx] = 0; break;
			case yaap::core::PhysicalType::INT16:   chunk.int16_col(out_col)[row_idx] = 0; break;
			case yaap::core::PhysicalType::INT32:   chunk.int32_col(out_col)[row_idx] = 0; break;
			case yaap::core::PhysicalType::UINT32:  chunk.uint32_col(out_col)[row_idx] = 0; break;
			case yaap::core::PhysicalType::INT64:   chunk.int64_col(out_col)[row_idx] = 0; break;
			case yaap::core::PhysicalType::INT128:  chunk.int128_col(out_col)[row_idx] = WideIntFromInt64(0); break;
			case yaap::core::PhysicalType::FLOAT32: chunk.float32_col(out_col)[row_idx] = 0.0f; break;
			case yaap::core::PhysicalType::FLOAT64: chunk.double_col(out_col)[row_idx] = 0.0; break;
			default: break;
		}
		return;
	}
	chunk.set_valid(out_col, row_idx);
	switch (bank)
	{
		case yaap::core::PhysicalType::INT8:
			std::memcpy(&chunk.uint8_col(out_col)[row_idx], out_buf, sizeof(uint8_t));
			break;
		case yaap::core::PhysicalType::INT16:
			std::memcpy(&chunk.int16_col(out_col)[row_idx], out_buf, sizeof(int16_t));
			break;
		case yaap::core::PhysicalType::INT32:
			std::memcpy(&chunk.int32_col(out_col)[row_idx], out_buf, sizeof(int32_t));
			break;
		case yaap::core::PhysicalType::UINT32:
			std::memcpy(&chunk.uint32_col(out_col)[row_idx], out_buf, sizeof(uint32_t));
			break;
		case yaap::core::PhysicalType::INT64:
			std::memcpy(&chunk.int64_col(out_col)[row_idx], out_buf, sizeof(int64_t));
			break;
		case yaap::core::PhysicalType::INT128:
			std::memcpy(&chunk.int128_col(out_col)[row_idx], out_buf, sizeof(NumericWideInt));
			break;
		case yaap::core::PhysicalType::FLOAT32:
			std::memcpy(&chunk.float32_col(out_col)[row_idx], out_buf, sizeof(float));
			break;
		case yaap::core::PhysicalType::FLOAT64:
			std::memcpy(&chunk.double_col(out_col)[row_idx], out_buf, sizeof(double));
			break;
		default:
			YaapThrowInternalError("pg_yaap: unsupported generic aggregate output bank %u",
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
		YAAP_ASSERT(col.src_col_idx < kDataChunkMaxSlots);
		if (layout->validity_width > 0 && chunk.is_null(col.src_col_idx, row_idx))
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
				TdcStringRef dst{};
				if ((ptr == nullptr && src.len != 0) || tdc == nullptr ||
					!TupleDataCollectionStoreStringBytes(tdc, ptr, src.len, &dst))
					YaapThrowInternalError("pg_yaap: STRING_REF row-store scatter failed (slot=%u row=%u len=%u inline=%d heap_used=%u heap_capacity=%u)",
						static_cast<unsigned>(col.src_col_idx),
						static_cast<unsigned>(row_idx),
						src.len,
						VecStringRefIsInline(src) ? 1 : 0,
						tdc != nullptr ? YaapAtomicRead(&tdc->heap_used) : 0,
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
			if (chunk.is_null(layout->columns[i].src_col_idx, row_idx))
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
	YAAP_ASSERT(layout != nullptr && row_ptr != nullptr);
	YAAP_ASSERT(row_idx < chunk.count);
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
	YAAP_ASSERT(layout != nullptr && row_ptr != nullptr);
	YAAP_ASSERT(row_idx < chunk.count);

	ScatterGroupColumns(layout, tdc, row_ptr, chunk, row_idx);

	const uint16_t agg_chunk_base = layout->column_count;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		const bool is_null = chunk.is_null(static_cast<uint16_t>(agg_chunk_base + a), row_idx);
		if (agg.kind == TdcAggKind::SUM_INT64)
		{
			const int64_t v = is_null ? 0 : chunk.get_int64(agg_chunk_base + a, row_idx);
			yaap::core::agg_kernels::Int64SumStateOps::WriteSingle(
				row_ptr + agg.offset, v, is_null);
		}
		else if (agg.kind == TdcAggKind::SUM_NUMERIC || agg.kind == TdcAggKind::AVG_NUMERIC)
		{
			/* A special value is the state's flag, as if it had been summed. */
			const NumericWideInt v = is_null
				? WideIntFromInt64(0)
				: chunk.get_int128(agg_chunk_base + a, row_idx);
			yaap::core::agg_kernels::DecimalSumStateOps::WriteSingle(
				row_ptr + agg.offset, v, is_null);
		}
		else if (agg.kind == TdcAggKind::STDDEV_SAMP ||
				 agg.kind == TdcAggKind::STDDEV_POP ||
				 agg.kind == TdcAggKind::VAR_SAMP ||
				 agg.kind == TdcAggKind::VAR_POP)
		{
			const NumericWideInt raw = is_null
				? WideIntFromInt64(0)
				: chunk.get_int128(agg_chunk_base + a, row_idx);
			yaap::core::agg_kernels::WelfordStddevStateOps::WriteSingle(
				row_ptr + agg.offset, raw, is_null);
		}
		else if (agg.kind == TdcAggKind::MIN_INT128 || agg.kind == TdcAggKind::MAX_INT128)
		{
			const NumericWideInt v = is_null ? WideIntFromInt64(0) : chunk.get_int128(agg_chunk_base + a, row_idx);
			yaap::core::agg_kernels::Wide128MinMaxOps::WriteSingle(
				row_ptr + agg.offset, v, is_null);
		}
		else if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MAX_INT64)
		{
			const int64_t v = is_null
				? 0
				: ReadChunkSignedInt64(chunk, agg_chunk_base + a, row_idx, agg.output_phys);
			yaap::core::agg_kernels::Int64MinMaxOps::WriteSingleWithFlag(
				row_ptr + agg.offset, v, is_null);
		}
		else if (agg.kind == TdcAggKind::MIN_NUMERIC || agg.kind == TdcAggKind::MAX_NUMERIC)
		{
			const int64_t v = is_null
				? yaap::core::agg_kernels::Int64MinMaxOps::SentinelInitValue(agg.kind == TdcAggKind::MAX_NUMERIC)
				: chunk.get_int64(agg_chunk_base + a, row_idx);
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
		}
		else if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
		{
			TdcStringRef dst{};
			if (is_null)
			{
				dst = TdcStringRef::MakeUninitializedAgg();
			}
			else
			{
				const VecStringRef src = chunk.get_string_ref(agg_chunk_base + a, row_idx);
				const char *ptr = chunk.get_string_ptr(agg_chunk_base + a, row_idx);
				if ((ptr == nullptr && src.len != 0) || tdc == nullptr ||
					!TupleDataCollectionStoreStringBytes(tdc, ptr, src.len, &dst))
					YaapThrowInternalError("pg_yaap: MIN/MAX STRING_REF scatter failed");
			}
			std::memcpy(row_ptr + agg.offset, &dst, sizeof(dst));
		}
		else if (agg.kind == TdcAggKind::GENERIC_CALLBACK)
		{
			const auto *fn = ResolveGenericCallbackAggOrError(agg);
			fn->init_state(row_ptr + agg.offset);
			if (fn->num_args == 2 && agg.src_col2_idx != UINT16_MAX)
			{
				alignas(16) uint8_t buf1[16]{};
				alignas(16) uint8_t buf2[16]{};
				const bool n1 = ReadGenericCallbackSlotBytes(chunk, agg.src_col_idx, row_idx, agg.input_phys, buf1);
				const bool n2 = ReadGenericCallbackSlotBytes(chunk, agg.src_col2_idx, row_idx, agg.input2_phys, buf2);
				fn->update2(row_ptr + agg.offset, n1 ? nullptr : buf1, n1, n2 ? nullptr : buf2, n2);
			}
			else
			{
				UpdateGenericCallbackFromChunkSlot(
					fn, row_ptr + agg.offset, chunk, agg_chunk_base + a, row_idx, agg.output_phys);
			}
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
           uint16_t row_idx,
           YaapShmemArea *dsa,
           const yaap::core::RuntimeParamTableView *runtime_params)
{
	YAAP_ASSERT(layout != nullptr && row_ptr != nullptr);
	YAAP_ASSERT(layout->aggregate_count == 0 || layout->column_count + layout->aggregate_count <= kDataChunkMaxSlots);

	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		const uint16_t dst_col = DenseGroupSlots ? i : col.src_col_idx;
		YAAP_ASSERT(dst_col < kDataChunkMaxSlots);
		if (layout->validity_width > 0 && TupleDataLayoutColumnIsNull(layout, row_ptr, i))
		{
			chunk.set_null(dst_col, row_idx);
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:      chunk.uint8_col(dst_col)[row_idx] = 0; break;
				case TdcColumnKind::INT16:      chunk.int16_col(dst_col)[row_idx] = 0; break;
				case TdcColumnKind::INT32:      chunk.int32_col(dst_col)[row_idx] = 0; break;
				case TdcColumnKind::UINT32:     chunk.uint32_col(dst_col)[row_idx] = 0; break;
				case TdcColumnKind::INT64:      chunk.int64_col(dst_col)[row_idx] = 0; break;
				case TdcColumnKind::INT128:     chunk.int128_col(dst_col)[row_idx] = WideIntFromInt64(0); break;
				case TdcColumnKind::FLOAT32:    chunk.float32_col(dst_col)[row_idx] = 0.0f; break;
				case TdcColumnKind::FLOAT64:    chunk.double_col(dst_col)[row_idx] = 0.0; break;
				case TdcColumnKind::STRING_REF: chunk.string_col(dst_col)[row_idx] = VecStringRef::MakeEmpty(); break;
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
				chunk.uint8_col(dst_col)[row_idx] = v;
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int16_col(dst_col)[row_idx] = v;
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int32_col(dst_col)[row_idx] = v;
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.uint32_col(dst_col)[row_idx] = v;
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int64_col(dst_col)[row_idx] = v;
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int128_col(dst_col)[row_idx] = v;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.float32_col(dst_col)[row_idx] = v;
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.double_col(dst_col)[row_idx] = v;
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				TdcStringRef v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				const char *ptr = TdcStringRefDataPtr(v,
					tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
				if (ptr == nullptr && v.len != 0)
					YaapThrowInternalError("pg_yaap: STRING_REF gather missing backing storage");
				chunk.string_col(dst_col)[row_idx] =
					chunk.store_column_string_bytes(dst_col, ptr, v.len);
				break;
			}
		}
	}

	/* Aggregate state columns: chunk col N+a = aggregate a. */
	const uint16_t agg_chunk_base = layout->column_count;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		const uint16_t out_col = static_cast<uint16_t>(agg_chunk_base + a);
		if (agg.kind == TdcAggKind::SUM_INT64)
		{
			int64_t sum = 0;
			if (yaap::core::agg_kernels::Int64SumStateOps::Finalize(row_ptr + agg.offset, sum))
			{
				chunk.int64_col(out_col)[row_idx] = sum;
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int64_col(out_col)[row_idx] = 0;
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::SUM_NUMERIC)
		{
			bool has_val = false;
			bool is_special = false;
			NumericWideInt sum = WideIntFromInt64(0);
			if (!yaap::core::agg_kernels::DecimalSumStateOps::TryFinalizeSum(
					row_ptr + agg.offset, has_val, is_special, sum))
				YaapThrowError(YaapSqlState::kNumericValueOutOfRange, "numeric value out of range for 128-bit decimal");
			if (has_val)
			{
				if (is_special)
					chunk.set_dec_may_have_special(out_col);
				chunk.int128_col(out_col)[row_idx] = sum;
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int128_col(out_col)[row_idx] = WideIntFromInt64(0);
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::AVG_NUMERIC)
		{
			bool has_val = false;
			bool is_special = false;
			NumericWideInt widened = WideIntFromInt64(0);
			const int extra_digits = std::max<int>(
				0, static_cast<int>(agg.numeric_scale) - static_cast<int>(agg.input_numeric_scale));
			int64_t scale_factor = 1;
			for (int i = 0; i < extra_digits && i <= 18; ++i)
				scale_factor *= 10;
			if (!yaap::core::agg_kernels::DecimalSumStateOps::TryFinalizeAvg(
					row_ptr + agg.offset, scale_factor, has_val, is_special, widened))
				YaapThrowError(YaapSqlState::kNumericValueOutOfRange, "numeric value out of range for 128-bit decimal");
			if (has_val)
			{
				if (is_special)
					chunk.set_dec_may_have_special(out_col);
				chunk.int128_col(out_col)[row_idx] = widened;
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int128_col(out_col)[row_idx] = WideIntFromInt64(0);
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::STDDEV_SAMP ||
			agg.kind == TdcAggKind::STDDEV_POP ||
			agg.kind == TdcAggKind::VAR_SAMP ||
			agg.kind == TdcAggKind::VAR_POP)
		{
			const bool is_variance = (agg.kind == TdcAggKind::VAR_SAMP ||
									  agg.kind == TdcAggKind::VAR_POP);
			const bool is_sample = (agg.kind == TdcAggKind::STDDEV_SAMP ||
									agg.kind == TdcAggKind::VAR_SAMP);
			if (agg.output_phys == yaap::core::PhysicalType::STRING ||
				agg.output_phys == yaap::core::PhysicalType::VAR_BYTES)
			{
				bool has_val = false;
				uint8_t wire_buf[64];
				uint32_t wire_len = 0;
				if (!yaap::core::agg_kernels::WelfordStddevStateOps::FinalizeVarNumeric(
						row_ptr + agg.offset,
						agg.input_numeric_scale,
						is_variance,
						is_sample,
						has_val,
						wire_buf,
						wire_len))
					YaapThrowError(YaapSqlState::kNumericValueOutOfRange, "numeric value out of range for variance/stddev aggregate");
				if (has_val)
				{
					chunk.string_col(out_col)[row_idx] = chunk.store_column_string_bytes(
						out_col, reinterpret_cast<const char *>(wire_buf), wire_len);
					chunk.set_valid(out_col, row_idx);
				}
				else
				{
					chunk.string_col(out_col)[row_idx] = {};
					chunk.set_null(out_col, row_idx);
				}
				continue;
			}
			bool has_val = false;
			bool is_special = false;
			NumericWideInt widened = WideIntFromInt64(0);
			if (!yaap::core::agg_kernels::WelfordStddevStateOps::FinalizeDecimal(
					row_ptr + agg.offset,
					agg.input_numeric_scale,
					agg.numeric_scale,
					is_variance,
					is_sample,
					has_val,
					is_special,
					widened))
				YaapThrowError(YaapSqlState::kNumericValueOutOfRange, "numeric value out of range for 128-bit decimal");
			if (has_val)
			{
				if (is_special)
					chunk.set_dec_may_have_special(out_col);
				chunk.int128_col(out_col)[row_idx] = widened;
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int128_col(out_col)[row_idx] = WideIntFromInt64(0);
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_INT128 || agg.kind == TdcAggKind::MAX_INT128)
		{
			NumericWideInt v = WideIntFromInt64(0);
			if (yaap::core::agg_kernels::Wide128MinMaxOps::Finalize(row_ptr + agg.offset, v))
			{
				chunk.int128_col(out_col)[row_idx] = v;
				if (yaap::core::IsDecimalSpecial(v))
					chunk.set_dec_may_have_special(out_col);
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int128_col(out_col)[row_idx] = WideIntFromInt64(0);
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MAX_INT64)
		{
			int64_t v = 0;
			if (!yaap::core::agg_kernels::Int64MinMaxOps::FinalizeWithFlag(row_ptr + agg.offset, v))
			{
				WriteChunkFromSignedInt64(chunk, out_col, row_idx, agg.output_phys, 0);
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				WriteChunkFromSignedInt64(chunk, out_col, row_idx, agg.output_phys, v);
				chunk.set_valid(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_NUMERIC || agg.kind == TdcAggKind::MAX_NUMERIC)
		{
			int64_t v = 0;
			if (!yaap::core::agg_kernels::Int64MinMaxOps::FinalizeSentinel(
					row_ptr + agg.offset, agg.kind == TdcAggKind::MAX_NUMERIC, v))
			{
				WriteChunkFromSignedInt64(chunk, out_col, row_idx, agg.output_phys, 0);
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				WriteChunkFromSignedInt64(chunk, out_col, row_idx, agg.output_phys, v);
				if (yaap::core::IsDecimalSpecial(v))
					chunk.set_dec_may_have_special(out_col);
				chunk.set_valid(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
		{
			TdcStringRef ref{};
			std::memcpy(&ref, row_ptr + agg.offset, sizeof(ref));
			if (IsUninitializedTdcStringAgg(ref))
			{
				chunk.string_col(out_col)[row_idx] = VecStringRef::MakeEmpty();
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				const char *ptr = TdcStringRefDataPtr(ref,
					tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
				if (ptr == nullptr && ref.len != 0)
					YaapThrowInternalError("pg_yaap: MIN/MAX STRING_REF gather missing backing storage");
				chunk.string_col(out_col)[row_idx] =
					chunk.store_column_string_bytes(out_col, ptr, ref.len);
				chunk.set_valid(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::GENERIC_CALLBACK)
		{
			GatherGenericCallbackAgg(agg, row_ptr, chunk, out_col, row_idx);
			continue;
		}
		if (agg.kind == TdcAggKind::LIST_AGG)
		{
			GatherAggListState(layout, agg, row_ptr, chunk, out_col, row_idx, dsa, runtime_params);
			continue;
		}

		int64_t v;
		std::memcpy(&v, row_ptr + agg.offset, sizeof(v));
		chunk.int64_col(out_col)[row_idx] = v;
		chunk.set_valid(out_col, row_idx);
	}
}

void
Gather(const TupleDataLayout *layout,
       const TupleDataCollection *tdc,
       const uint8_t *row_ptr,
       PipelineChunk &chunk,
       uint16_t row_idx,
       YaapShmemArea *dsa,
       const yaap::core::RuntimeParamTableView *runtime_params)
{
	GatherImpl<false>(layout, tdc, row_ptr, chunk, row_idx, dsa, runtime_params);
}

void
GatherDense(const TupleDataLayout *layout,
            const TupleDataCollection *tdc,
            const uint8_t *row_ptr,
            PipelineChunk &chunk,
            uint16_t row_idx,
            YaapShmemArea *dsa,
            const yaap::core::RuntimeParamTableView *runtime_params)
{
	GatherImpl<true>(layout, tdc, row_ptr, chunk, row_idx, dsa, runtime_params);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
