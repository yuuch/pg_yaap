#include "parallel/pipeline/physical_hash_join_fast_probe.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include <cstring>

#include "core/data_chunk.hpp"
#include "parallel/pipeline/cancel.hpp"
#include "parallel/pipeline/tuple_data_ops.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

static inline uint16_t
HashJoinSalt(uint64_t hash)
{
	return static_cast<uint16_t>(hash >> 48);
}

static inline bool
ColumnDecodeKindToTdcKind(ColumnDecodeKind decode_kind, TdcColumnKind &out_kind)
{
	switch (decode_kind)
	{
		case ColumnDecodeKind::INT32_CHAR:
		case ColumnDecodeKind::INT32_DATE:
		case ColumnDecodeKind::INT32_INT4:
			out_kind = TdcColumnKind::INT32;
			return true;
		case ColumnDecodeKind::INT64_INT8:
		case ColumnDecodeKind::INT64_NUMERIC_SCALED:
			out_kind = TdcColumnKind::INT64;
			return true;
		case ColumnDecodeKind::DOUBLE_FLOAT8:
			out_kind = TdcColumnKind::DOUBLE;
			return true;
		case ColumnDecodeKind::STRING_REF:
			out_kind = TdcColumnKind::STRING_REF;
			return true;
		case ColumnDecodeKind::NONE:
			return false;
	}
	return false;
}

static inline const TdcColumnDesc *
FindRightColumnBySlotAndKind(const TupleDataLayout *right_layout,
			     uint8_t input_chunk_slot,
			     ColumnDecodeKind decode_kind,
			     uint16_t *out_col_idx = nullptr)
{
	TdcColumnKind expected_kind;
	if (!ColumnDecodeKindToTdcKind(decode_kind, expected_kind))
		elog(ERROR, "pg_yaap: invalid hash join right payload decode kind %u",
		     static_cast<unsigned>(decode_kind));
	for (uint16_t col_idx = 0; col_idx < right_layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = right_layout->columns[col_idx];
		if (col.src_col_idx == input_chunk_slot &&
			(col.kind == expected_kind ||
			 (decode_kind == ColumnDecodeKind::INT64_NUMERIC_SCALED &&
			  col.kind == TdcColumnKind::INT128)))
		{
			if (out_col_idx != nullptr)
				*out_col_idx = col_idx;
			return &col;
		}
	}
	return nullptr;
}

static inline void
CopyResolvedJoinRow(const PipelineChunk *left_chunk,
		    uint16_t left_row_idx,
		    const TupleDataCollection *right_tdc,
		    const uint8_t *right_row,
		    const HashJoinResolvedOutputColumn *resolved_columns,
		    uint16_t output_column_count,
		    PipelineChunk &out,
		    uint16_t out_row_idx)
{
	for (uint16_t i = 0; i < output_column_count; ++i)
	{
		const HashJoinResolvedOutputColumn &desc = resolved_columns[i];
		switch (desc.decode_kind)
		{
			case ColumnDecodeKind::INT32_CHAR:
			case ColumnDecodeKind::INT32_DATE:
			case ColumnDecodeKind::INT32_INT4:
				if (desc.side == HashJoinOutputSide::MARK)
				{
					out.int32_columns[desc.output_chunk_slot][out_row_idx] = 0;
					out.nulls[desc.output_chunk_slot][out_row_idx] = 1;
				}
				else if (desc.side == HashJoinOutputSide::LEFT)
				{
					if (left_chunk != nullptr)
					{
						out.int32_columns[desc.output_chunk_slot][out_row_idx] =
							left_chunk->get_int32(desc.input_chunk_slot, left_row_idx);
						out.nulls[desc.output_chunk_slot][out_row_idx] =
							left_chunk->is_null(desc.input_chunk_slot, left_row_idx) ? 1 : 0;
					}
					else
					{
						out.int32_columns[desc.output_chunk_slot][out_row_idx] = 0;
						out.nulls[desc.output_chunk_slot][out_row_idx] = 1;
					}
				}
				else if (right_row == nullptr ||
					(desc.right_layout != nullptr && desc.right_col_idx != UINT16_MAX &&
					 TupleDataLayoutColumnIsNull(desc.right_layout, right_row, desc.right_col_idx)))
				{
					out.int32_columns[desc.output_chunk_slot][out_row_idx] = 0;
					out.nulls[desc.output_chunk_slot][out_row_idx] = 1;
				}
				else
				{
					int32_t value;
					std::memcpy(&value, right_row + desc.right_col->offset, sizeof(value));
					out.int32_columns[desc.output_chunk_slot][out_row_idx] = value;
					out.nulls[desc.output_chunk_slot][out_row_idx] = 0;
				}
				break;
			case ColumnDecodeKind::INT64_INT8:
			case ColumnDecodeKind::INT64_NUMERIC_SCALED:
				if (desc.side == HashJoinOutputSide::LEFT)
				{
					if (left_chunk != nullptr)
					{
						if (left_chunk->has_wide128(desc.input_chunk_slot))
							out.set_wide128(desc.output_chunk_slot, out_row_idx,
								left_chunk->get_wide128(desc.input_chunk_slot, left_row_idx));
						else
							out.int64_columns[desc.output_chunk_slot][out_row_idx] =
								left_chunk->get_int64(desc.input_chunk_slot, left_row_idx);
						out.nulls[desc.output_chunk_slot][out_row_idx] =
							left_chunk->is_null(desc.input_chunk_slot, left_row_idx) ? 1 : 0;
					}
					else
					{
						out.int64_columns[desc.output_chunk_slot][out_row_idx] = 0;
						out.nulls[desc.output_chunk_slot][out_row_idx] = 1;
					}
				}
				else if (right_row == nullptr ||
					(desc.right_layout != nullptr && desc.right_col_idx != UINT16_MAX &&
					 TupleDataLayoutColumnIsNull(desc.right_layout, right_row, desc.right_col_idx)))
				{
					out.int64_columns[desc.output_chunk_slot][out_row_idx] = 0;
					if (out.has_wide128(desc.output_chunk_slot))
						out.set_wide128(desc.output_chunk_slot, out_row_idx, WideIntFromInt64(0));
					out.nulls[desc.output_chunk_slot][out_row_idx] = 1;
				}
				else if (desc.right_col->kind == TdcColumnKind::INT128)
				{
					NumericWideInt value;
					std::memcpy(&value, right_row + desc.right_col->offset, sizeof(value));
					out.set_wide128(desc.output_chunk_slot, out_row_idx, value);
					out.nulls[desc.output_chunk_slot][out_row_idx] = 0;
				}
				else
				{
					int64_t value;
					std::memcpy(&value, right_row + desc.right_col->offset, sizeof(value));
					out.int64_columns[desc.output_chunk_slot][out_row_idx] = value;
					out.nulls[desc.output_chunk_slot][out_row_idx] = 0;
				}
				break;
			case ColumnDecodeKind::DOUBLE_FLOAT8:
				if (desc.side == HashJoinOutputSide::LEFT)
				{
					if (left_chunk != nullptr)
					{
						out.double_columns[desc.output_chunk_slot][out_row_idx] =
							left_chunk->get_double(desc.input_chunk_slot, left_row_idx);
						out.nulls[desc.output_chunk_slot][out_row_idx] =
							left_chunk->is_null(desc.input_chunk_slot, left_row_idx) ? 1 : 0;
					}
					else
					{
						out.double_columns[desc.output_chunk_slot][out_row_idx] = 0;
						out.nulls[desc.output_chunk_slot][out_row_idx] = 1;
					}
				}
				else if (right_row == nullptr ||
					(desc.right_layout != nullptr && desc.right_col_idx != UINT16_MAX &&
					 TupleDataLayoutColumnIsNull(desc.right_layout, right_row, desc.right_col_idx)))
				{
					out.double_columns[desc.output_chunk_slot][out_row_idx] = 0;
					out.nulls[desc.output_chunk_slot][out_row_idx] = 1;
				}
				else
				{
					double value;
					std::memcpy(&value, right_row + desc.right_col->offset, sizeof(value));
					out.double_columns[desc.output_chunk_slot][out_row_idx] = value;
					out.nulls[desc.output_chunk_slot][out_row_idx] = 0;
				}
				break;
			case ColumnDecodeKind::STRING_REF:
				if (desc.side == HashJoinOutputSide::LEFT)
				{
					if (left_chunk != nullptr)
					{
						const uint8_t is_null = left_chunk->is_null(desc.input_chunk_slot, left_row_idx) ? 1 : 0;
						out.nulls[desc.output_chunk_slot][out_row_idx] = is_null;
						if (is_null != 0)
						{
							out.string_columns[desc.output_chunk_slot][out_row_idx] = VecStringRef{0, 0, 0};
						}
						else
						{
							const VecStringRef src = left_chunk->get_string_ref(desc.input_chunk_slot, left_row_idx);
							const char *ptr = left_chunk->get_string_ptr(desc.input_chunk_slot, left_row_idx);
							out.string_columns[desc.output_chunk_slot][out_row_idx] =
								out.store_string_bytes(ptr, src.len);
						}
					}
					else
					{
						out.string_columns[desc.output_chunk_slot][out_row_idx] = VecStringRef{0, 0, 0};
						out.nulls[desc.output_chunk_slot][out_row_idx] = 1;
					}
				}
				else if (right_row == nullptr ||
					(desc.right_layout != nullptr && desc.right_col_idx != UINT16_MAX &&
					 TupleDataLayoutColumnIsNull(desc.right_layout, right_row, desc.right_col_idx)))
				{
					out.nulls[desc.output_chunk_slot][out_row_idx] = 1;
					out.string_columns[desc.output_chunk_slot][out_row_idx] = VecStringRef{0, 0, 0};
				}
				else
				{
					VecStringRef ref;
					std::memcpy(&ref, right_row + desc.right_col->offset, sizeof(ref));
					const char *ptr = VecStringRefDataPtr(ref,
						right_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(right_tdc)) : nullptr);
					if (ptr == nullptr && ref.len != 0)
						elog(ERROR, "pg_yaap: hash join output string missing backing storage");
					out.string_columns[desc.output_chunk_slot][out_row_idx] =
						out.store_string_bytes(ptr, ref.len);
					out.nulls[desc.output_chunk_slot][out_row_idx] = 0;
				}
				break;
			case ColumnDecodeKind::NONE:
				out.nulls[desc.output_chunk_slot][out_row_idx] = 1;
				break;
		}
	}
}

static inline bool
SimpleBatchFilterPasses(const HashJoinSimpleBatchFilter *simple_filter,
			const PipelineChunk &in,
			uint16_t probe_phys,
			const uint8_t *build_row)
{
	if (simple_filter == nullptr || !simple_filter->active)
		return true;
	if (build_row == nullptr || in.is_null(simple_filter->probe_slot, probe_phys))
		return false;
	if (simple_filter->build_layout != nullptr &&
	    simple_filter->build_layout->validity_width > 0 &&
	    simple_filter->build_col_idx != UINT16_MAX &&
	    TupleDataLayoutColumnIsNull(simple_filter->build_layout, build_row, simple_filter->build_col_idx))
		return false;
	int64_t l = 0;
	int64_t r = 0;
	if (simple_filter->is_int64)
	{
		l = in.get_int64(simple_filter->probe_slot, probe_phys);
		int64_t v = 0;
		std::memcpy(&v, build_row + simple_filter->build_col_offset, sizeof(v));
		r = v;
	}
	else
	{
		l = in.get_int32(simple_filter->probe_slot, probe_phys);
		int32_t v = 0;
		std::memcpy(&v, build_row + simple_filter->build_col_offset, sizeof(v));
		r = v;
	}
	switch (simple_filter->cmp_op)
	{
		case QualOp::LE: return l <= r;
		case QualOp::LT: return l <  r;
		case QualOp::EQ: return l == r;
		case QualOp::GE: return l >= r;
		case QualOp::GT: return l >  r;
		case QualOp::NE: return l != r;
	}
	return false;
}

}  // namespace

void
InitializeHashJoinFastProbeState(HashJoinFastProbeState &state,
				 const HashJoinOutputColumnDesc *output_columns,
				 uint16_t output_column_count,
				 const TupleDataLayout *build_row_layout,
				 const TupleDataLayout *probe_layout,
				 const TupleDataLayout *build_key_layout,
				 HashJoinMatchMode join_mode,
				 uint16_t n_filter_inputs,
				 uint16_t n_filter_exprs,
				 uint16_t n_filter_steps,
				 bool allow_simple_filter)
{
	if (state.initialized)
		return;
	state.initialized = true;
	state.output_column_count = output_column_count;
	state.resolved_output_columns.clear();
	state.resolved_output_columns.resize(output_column_count);
	bool has_none_output = false;
	bool has_right_output = false;
	for (uint16_t i = 0; i < output_column_count; ++i)
	{
		state.resolved_output_columns[i].side = output_columns[i].side;
		state.resolved_output_columns[i].input_chunk_slot = output_columns[i].input_chunk_slot;
		state.resolved_output_columns[i].decode_kind = output_columns[i].decode_kind;
		state.resolved_output_columns[i].output_chunk_slot = output_columns[i].output_chunk_slot;
		if (output_columns[i].side == HashJoinOutputSide::MARK)
			continue;
		if (output_columns[i].decode_kind == ColumnDecodeKind::NONE)
		{
			has_none_output = true;
			continue;
		}
		if (output_columns[i].side == HashJoinOutputSide::RIGHT)
		{
			has_right_output = true;
			uint16_t right_col_idx = UINT16_MAX;
			state.resolved_output_columns[i].right_col =
				FindRightColumnBySlotAndKind(build_row_layout,
					output_columns[i].input_chunk_slot,
					output_columns[i].decode_kind,
					&right_col_idx);
			state.resolved_output_columns[i].right_col_idx = right_col_idx;
			state.resolved_output_columns[i].right_layout = build_row_layout;
			if (state.resolved_output_columns[i].right_col == nullptr)
				elog(ERROR, "pg_yaap: hash join output column mapping missing right payload column");
		}
	}

	const bool has_filters = (n_filter_inputs != 0 || n_filter_exprs != 0 || n_filter_steps != 0);
	state.join_mode = join_mode;
	state.needs_build_row = has_right_output || has_filters;

	if (has_none_output ||
	    (has_filters && !allow_simple_filter) ||
	    probe_layout == nullptr || build_key_layout == nullptr ||
	    probe_layout->column_count != build_key_layout->column_count)
		return;

	const bool batch_mode_ok =
		join_mode == HashJoinMatchMode::INNER ||
		join_mode == HashJoinMatchMode::SEMI ||
		join_mode == HashJoinMatchMode::LEFT ||
		join_mode == HashJoinMatchMode::RIGHT ||
		join_mode == HashJoinMatchMode::BUILD_SEMI ||
		join_mode == HashJoinMatchMode::BUILD_ANTI;

	if (probe_layout->column_count == 1)
	{
		const TdcColumnDesc &probe_col = probe_layout->columns[0];
		const TdcColumnDesc &build_col = build_key_layout->columns[0];
		if (probe_col.kind != build_col.kind || probe_col.width != build_col.width)
			return;
		if (probe_col.src_col_idx >= kDataChunkMaxSlots)
			return;
		if (probe_col.kind != TdcColumnKind::INT32 && probe_col.kind != TdcColumnKind::INT64)
			return;

		state.fast_key_kind = (probe_col.kind == TdcColumnKind::INT32) ? 1 : 2;
		state.probe_key_is_int32 = (probe_col.kind == TdcColumnKind::INT32);
		state.probe_chunk_slot = static_cast<uint8_t>(probe_col.src_col_idx);
		state.build_key_offset = build_col.offset;
		state.build_key_layout = build_key_layout;
		state.fast_inner_enabled = !has_filters && (join_mode == HashJoinMatchMode::INNER);
		state.fast_batch_enabled = batch_mode_ok;
	}
	else if (probe_layout->column_count == 2 && batch_mode_ok)
	{
		const TdcColumnDesc &p0 = probe_layout->columns[0];
		const TdcColumnDesc &p1 = probe_layout->columns[1];
		const TdcColumnDesc &b0 = build_key_layout->columns[0];
		const TdcColumnDesc &b1 = build_key_layout->columns[1];
		if (p0.kind == TdcColumnKind::INT32 && p1.kind == TdcColumnKind::INT32 &&
		    b0.kind == TdcColumnKind::INT32 && b1.kind == TdcColumnKind::INT32 &&
		    p0.width == 4 && p1.width == 4 && b0.width == 4 && b1.width == 4 &&
		    p0.src_col_idx < kDataChunkMaxSlots && p1.src_col_idx < kDataChunkMaxSlots)
		{
			state.fast_key_kind = 3;
			state.probe_chunk_slot = static_cast<uint8_t>(p0.src_col_idx);
			state.probe_chunk_slot2 = static_cast<uint8_t>(p1.src_col_idx);
			state.build_key_offset = b0.offset;
			state.build_key_offset2 = b1.offset;
			state.build_key_layout = build_key_layout;
			state.fast_batch_enabled = true;
		}
	}
}

static void
CopyRowsByResolvedMappingBatchImpl(const PipelineChunk *left_chunk,
				    const uint16_t *left_row_indices,
				    const TupleDataCollection *const *right_tdcs,
				    const uint8_t *const *right_rows,
				    const HashJoinResolvedOutputColumn *resolved_columns,
				    uint16_t output_column_count,
				    PipelineChunk &out,
				    uint16_t out_row_base,
				    uint16_t batch_count)
{
	if (batch_count == 0)
		return;
	const bool check_out_encoded = (out_row_base > 0) && (out.has_any_dictionary() || out.has_any_constant());
	for (uint16_t col = 0; col < output_column_count; ++col)
	{
		const HashJoinResolvedOutputColumn &desc = resolved_columns[col];
		if (unlikely(check_out_encoded))
		{
			if (out.has_any_dictionary_on_slot(desc.output_chunk_slot))
				out.materialize_dictionary_slot(desc.output_chunk_slot, out_row_base);
			if (out.is_constant(desc.output_chunk_slot))
				out.materialize_constant_slot(desc.output_chunk_slot, out_row_base);
		}
		uint8_t *const dst_nulls = out.nulls[desc.output_chunk_slot] + out_row_base;
		switch (desc.decode_kind)
		{
			case ColumnDecodeKind::INT32_CHAR:
			case ColumnDecodeKind::INT32_DATE:
			case ColumnDecodeKind::INT32_INT4:
			{
				if (desc.side == HashJoinOutputSide::MARK)
				{
					int32_t *const dst = out.int32_columns[desc.output_chunk_slot] + out_row_base;
					std::memset(dst, 0, batch_count * sizeof(int32_t));
					std::memset(dst_nulls, 1, batch_count);
				}
				else if (desc.side == HashJoinOutputSide::LEFT)
				{
					if (left_chunk == nullptr)
					{
						int32_t *const dst = out.int32_columns[desc.output_chunk_slot] + out_row_base;
						std::memset(dst, 0, batch_count * sizeof(int32_t));
						std::memset(dst_nulls, 1, batch_count);
						break;
					}
					const uint8_t in_slot = desc.input_chunk_slot;
					const uint8_t out_slot = desc.output_chunk_slot;
					if (out_row_base == 0 && batch_count >= 4 && left_chunk->is_constant(in_slot))
					{
						out.set_int32_constant(out_slot, left_chunk->get_int32(in_slot, 0),
							left_chunk->is_null(in_slot, 0));
						break;
					}
					if (out_row_base == 0 && batch_count >= 128 && left_chunk->has_int32_dictionary(in_slot))
					{
						const VecDictionaryDesc &ddesc = left_chunk->int32_dict[in_slot];
						const uint16_t dsize = ddesc.dict_size;
						if (dsize > 0 && dsize <= 32 && dsize * 4u <= batch_count &&
							!(ddesc.source_slot != in_slot && left_chunk->is_constant(ddesc.source_slot)))
						{
							const int32_t *src_vals = left_chunk->int32_columns.try_get(ddesc.source_slot);
							const uint16_t *src_idx = left_chunk->int32_dict_indices.try_get(in_slot);
							if (src_vals != nullptr && src_idx != nullptr)
							{
								std::memcpy(out.int32_columns[out_slot], src_vals, dsize * sizeof(int32_t));
								if (const uint8_t *snb = left_chunk->nulls.try_get(ddesc.source_slot))
									std::memcpy(out.nulls[out_slot], snb, dsize);
								else
									std::memset(out.nulls[out_slot], 0, dsize);
								uint16_t *const dst_idx = out.int32_dict_indices[out_slot];
								for (uint16_t b = 0; b < batch_count; ++b)
									dst_idx[b] = src_idx[left_row_indices[b]];
								out.set_int32_dictionary(out_slot, out_slot, nullptr, batch_count, dsize);
								break;
							}
						}
					}
					int32_t *const dst = out.int32_columns[out_slot] + out_row_base;
					const bool has_left_nulls = left_chunk->column_has_nulls(in_slot, left_chunk->count);
					if (!left_chunk->has_int32_dictionary(in_slot) && !left_chunk->is_constant(in_slot))
					{
						const int32_t *const src = left_chunk->int32_columns[in_slot];
						if (!has_left_nulls)
						{
							std::memset(dst_nulls, 0, batch_count);
							for (uint16_t b = 0; b < batch_count; ++b)
								dst[b] = src[left_row_indices[b]];
						}
						else
						{
							const uint8_t *const src_nulls = left_chunk->nulls[in_slot];
							for (uint16_t b = 0; b < batch_count; ++b)
							{
								const uint16_t r = left_row_indices[b];
								dst[b] = src[r];
								dst_nulls[b] = src_nulls[r];
							}
						}
					}
					else
					{
						for (uint16_t b = 0; b < batch_count; ++b)
						{
							const uint16_t r = left_row_indices[b];
							dst[b] = left_chunk->get_int32(in_slot, r);
							dst_nulls[b] = has_left_nulls && left_chunk->is_null(in_slot, r) ? 1 : 0;
						}
					}
				}
				else
				{
					int32_t *const dst = out.int32_columns[desc.output_chunk_slot] + out_row_base;
					const TupleDataLayout *const rlay = desc.right_layout;
					const uint16_t rcidx = desc.right_col_idx;
					const uint16_t roff = desc.right_col->offset;
					const bool has_nulls = (rlay != nullptr && rlay->validity_width > 0 && rcidx != UINT16_MAX);
					for (uint16_t b = 0; b < batch_count; ++b)
					{
						const uint8_t *const rrow = right_rows[b];
						if (rrow == nullptr || (has_nulls && TupleDataLayoutColumnIsNull(rlay, rrow, rcidx)))
						{
							dst[b] = 0;
							dst_nulls[b] = 1;
						}
						else
						{
							std::memcpy(&dst[b], rrow + roff, sizeof(int32_t));
							dst_nulls[b] = 0;
						}
					}
				}
				break;
			}
			case ColumnDecodeKind::INT64_INT8:
			case ColumnDecodeKind::INT64_NUMERIC_SCALED:
			{
				if (desc.side == HashJoinOutputSide::LEFT)
				{
					if (left_chunk == nullptr)
					{
						std::memset(out.int64_columns[desc.output_chunk_slot] + out_row_base, 0,
							batch_count * sizeof(int64_t));
						if (out.has_wide128(desc.output_chunk_slot))
						{
							for (uint16_t b = 0; b < batch_count; ++b)
								out.set_wide128(desc.output_chunk_slot,
									static_cast<uint16_t>(out_row_base + b), WideIntFromInt64(0));
						}
						std::memset(dst_nulls, 1, batch_count);
						break;
					}
					const uint8_t in_slot = desc.input_chunk_slot;
					const uint8_t out_slot = desc.output_chunk_slot;
					if (out_row_base == 0 && batch_count >= 4 && left_chunk->is_constant(in_slot))
					{
						if (left_chunk->is_null(in_slot, 0))
							out.set_int64_constant(out_slot, 0, true);
						else if (left_chunk->has_wide128(in_slot))
							out.set_wide128_constant(out_slot, left_chunk->get_wide128(in_slot, 0), false);
						else
							out.set_int64_constant(out_slot, left_chunk->get_int64(in_slot, 0), false);
						break;
					}
					const bool slot_flat = !left_chunk->has_int64_dictionary(in_slot) && !left_chunk->is_constant(in_slot);
					const bool has_left_nulls = left_chunk->column_has_nulls(in_slot, left_chunk->count);
					if (left_chunk->has_wide128(in_slot))
					{
						const uint8_t *const src_nulls = slot_flat ? left_chunk->nulls[in_slot] : nullptr;
						for (uint16_t b = 0; b < batch_count; ++b)
						{
							const uint16_t r = left_row_indices[b];
							out.set_wide128(out_slot,
								static_cast<uint16_t>(out_row_base + b),
								left_chunk->get_wide128(in_slot, r));
							dst_nulls[b] = src_nulls != nullptr
								? src_nulls[r]
								: (has_left_nulls && left_chunk->is_null(in_slot, r) ? 1 : 0);
						}
					}
					else if (slot_flat)
					{
						int64_t *const dst = out.int64_columns[out_slot] + out_row_base;
						const int64_t *const src = left_chunk->int64_columns[in_slot];
						if (!has_left_nulls)
						{
							std::memset(dst_nulls, 0, batch_count);
							for (uint16_t b = 0; b < batch_count; ++b)
								dst[b] = src[left_row_indices[b]];
						}
						else
						{
							const uint8_t *const src_nulls = left_chunk->nulls[in_slot];
							for (uint16_t b = 0; b < batch_count; ++b)
							{
								const uint16_t r = left_row_indices[b];
								dst[b] = src[r];
								dst_nulls[b] = src_nulls[r];
							}
						}
					}
					else
					{
						int64_t *const dst = out.int64_columns[out_slot] + out_row_base;
						for (uint16_t b = 0; b < batch_count; ++b)
						{
							const uint16_t r = left_row_indices[b];
							dst[b] = left_chunk->get_int64(in_slot, r);
							dst_nulls[b] = has_left_nulls && left_chunk->is_null(in_slot, r) ? 1 : 0;
						}
					}
				}
				else
				{
					const TupleDataLayout *const rlay = desc.right_layout;
					const uint16_t rcidx = desc.right_col_idx;
					const uint16_t roff = desc.right_col->offset;
					const bool has_nulls = (rlay != nullptr && rlay->validity_width > 0 && rcidx != UINT16_MAX);
					if (desc.right_col->kind == TdcColumnKind::INT128)
					{
						for (uint16_t b = 0; b < batch_count; ++b)
						{
							const uint8_t *const rrow = right_rows[b];
							const uint16_t out_r = static_cast<uint16_t>(out_row_base + b);
							if (rrow == nullptr || (has_nulls && TupleDataLayoutColumnIsNull(rlay, rrow, rcidx)))
							{
								out.int64_columns[desc.output_chunk_slot][out_r] = 0;
								if (out.has_wide128(desc.output_chunk_slot))
									out.set_wide128(desc.output_chunk_slot, out_r, WideIntFromInt64(0));
								dst_nulls[b] = 1;
							}
							else
							{
								NumericWideInt value;
								std::memcpy(&value, rrow + roff, sizeof(value));
								out.set_wide128(desc.output_chunk_slot, out_r, value);
								dst_nulls[b] = 0;
							}
						}
					}
					else
					{
						int64_t *const dst = out.int64_columns[desc.output_chunk_slot] + out_row_base;
						const bool wide_active = out.has_wide128(desc.output_chunk_slot);
						for (uint16_t b = 0; b < batch_count; ++b)
						{
							const uint8_t *const rrow = right_rows[b];
							if (rrow == nullptr || (has_nulls && TupleDataLayoutColumnIsNull(rlay, rrow, rcidx)))
							{
								dst[b] = 0;
								if (wide_active)
									out.set_wide128(desc.output_chunk_slot,
										static_cast<uint16_t>(out_row_base + b), WideIntFromInt64(0));
								dst_nulls[b] = 1;
							}
							else
							{
								std::memcpy(&dst[b], rrow + roff, sizeof(int64_t));
								dst_nulls[b] = 0;
							}
						}
					}
				}
				break;
			}
			case ColumnDecodeKind::DOUBLE_FLOAT8:
			{
				if (desc.side == HashJoinOutputSide::LEFT)
				{
					if (left_chunk == nullptr)
					{
						double *const dst = out.double_columns[desc.output_chunk_slot] + out_row_base;
						std::memset(dst, 0, batch_count * sizeof(double));
						std::memset(dst_nulls, 1, batch_count);
						break;
					}
					const uint8_t in_slot = desc.input_chunk_slot;
					const uint8_t out_slot = desc.output_chunk_slot;
					if (out_row_base == 0 && batch_count >= 4 && left_chunk->is_constant(in_slot))
					{
						out.set_double_constant(out_slot, left_chunk->get_double(in_slot, 0),
							left_chunk->is_null(in_slot, 0));
						break;
					}
					double *const dst = out.double_columns[out_slot] + out_row_base;
					const bool slot_flat = !left_chunk->has_double_dictionary(in_slot) && !left_chunk->is_constant(in_slot);
					if (slot_flat)
					{
						const uint8_t *const src_nulls = left_chunk->nulls[in_slot];
						const double *const src = left_chunk->double_columns[in_slot];
						for (uint16_t b = 0; b < batch_count; ++b)
						{
							const uint16_t r = left_row_indices[b];
							dst[b] = src[r];
							dst_nulls[b] = src_nulls[r];
						}
					}
					else
					{
						for (uint16_t b = 0; b < batch_count; ++b)
						{
							const uint16_t r = left_row_indices[b];
							dst[b] = left_chunk->get_double(in_slot, r);
							dst_nulls[b] = left_chunk->is_null(in_slot, r) ? 1 : 0;
						}
					}
				}
				else
				{
					double *const dst = out.double_columns[desc.output_chunk_slot] + out_row_base;
					const TupleDataLayout *const rlay = desc.right_layout;
					const uint16_t rcidx = desc.right_col_idx;
					const uint16_t roff = desc.right_col->offset;
					const bool has_nulls = (rlay != nullptr && rlay->validity_width > 0 && rcidx != UINT16_MAX);
					for (uint16_t b = 0; b < batch_count; ++b)
					{
						const uint8_t *const rrow = right_rows[b];
						if (rrow == nullptr || (has_nulls && TupleDataLayoutColumnIsNull(rlay, rrow, rcidx)))
						{
							dst[b] = 0;
							dst_nulls[b] = 1;
						}
						else
						{
							std::memcpy(&dst[b], rrow + roff, sizeof(double));
							dst_nulls[b] = 0;
						}
					}
				}
				break;
			}
			case ColumnDecodeKind::STRING_REF:
			{
				if (desc.side == HashJoinOutputSide::LEFT)
				{
					if (left_chunk == nullptr)
					{
						VecStringRef *const dst = out.string_columns[desc.output_chunk_slot] + out_row_base;
						std::memset(dst, 0, batch_count * sizeof(VecStringRef));
						std::memset(dst_nulls, 1, batch_count);
						break;
					}
					const uint8_t in_slot = desc.input_chunk_slot;
					const uint8_t out_slot = desc.output_chunk_slot;
					if (out_row_base == 0 && batch_count >= 4 && left_chunk->is_constant(in_slot))
					{
						if (left_chunk->is_null(in_slot, 0))
							out.set_string_constant(out_slot, nullptr, 0, true);
						else
						{
							const VecStringRef ref = left_chunk->get_string_ref(in_slot, 0);
							out.set_string_constant(out_slot, left_chunk->get_string_ptr(in_slot, 0), ref.len, false);
						}
						break;
					}
					if (out_row_base == 0 && batch_count >= 64 && left_chunk->has_string_dictionary(in_slot))
					{
						const VecDictionaryDesc &ddesc = left_chunk->string_dict[in_slot];
						const uint16_t dsize = ddesc.dict_size;
						if (dsize > 0 && dsize <= 256 && dsize * 4u <= batch_count &&
							!(ddesc.source_slot != in_slot && left_chunk->is_constant(ddesc.source_slot)))
						{
							const VecStringRef *src_vals = left_chunk->string_columns.try_get(ddesc.source_slot);
							const uint16_t *src_idx = left_chunk->string_dict_indices.try_get(in_slot);
							if (src_vals != nullptr && src_idx != nullptr)
							{
								const uint8_t *snb = left_chunk->nulls.try_get(ddesc.source_slot);
								VecStringRef *const dst_vals = out.string_columns[out_slot];
								uint8_t *const dnull = out.nulls[out_slot];
								for (uint16_t d = 0; d < dsize; ++d)
								{
									const uint8_t is_n = (snb != nullptr && snb[d] != 0) ? 1 : 0;
									dnull[d] = is_n;
									if (is_n != 0)
									{
										dst_vals[d] = VecStringRef{0, 0, 0};
										continue;
									}
									const VecStringRef &ref = src_vals[d];
									if (ref.len == 0)
										dst_vals[d] = VecStringRef{0, 0, 0};
									else if (ref.len <= 8u)
										dst_vals[d] = ref;
									else
									{
										const char *ptr = left_chunk->get_string_ptr(ref);
										if (ptr == nullptr)
											elog(ERROR, "pg_yaap: hash join dict string missing backing storage");
										dst_vals[d] = out.store_string_bytes(ptr, ref.len);
									}
								}
								uint16_t *const dst_idx = out.string_dict_indices[out_slot];
								for (uint16_t b = 0; b < batch_count; ++b)
									dst_idx[b] = src_idx[left_row_indices[b]];
								out.set_string_dictionary(out_slot, out_slot, nullptr, batch_count, dsize);
								break;
							}
						}
					}
					VecStringRef *const dst = out.string_columns[out_slot] + out_row_base;
					const bool slot_flat = !left_chunk->has_string_dictionary(in_slot) && !left_chunk->is_constant(in_slot);
					const bool has_left_nulls = left_chunk->column_has_nulls(in_slot, left_chunk->count);
					const char *const src_arena = left_chunk->string_arena.data();
					if (slot_flat)
					{
						const VecStringRef *const src_col = left_chunk->string_columns[in_slot];
						if (!has_left_nulls)
						{
							std::memset(dst_nulls, 0, batch_count);
							for (uint16_t b = 0; b < batch_count; ++b)
							{
								const VecStringRef &src = src_col[left_row_indices[b]];
								dst[b] = (src.len <= 8u)
									? src
									: out.store_string_bytes(VecStringRefDataPtr(src, src_arena), src.len);
							}
						}
						else
						{
							const uint8_t *const src_nulls = left_chunk->nulls[in_slot];
							for (uint16_t b = 0; b < batch_count; ++b)
							{
								const uint16_t r = left_row_indices[b];
								const uint8_t is_null = src_nulls[r];
								dst_nulls[b] = is_null;
								if (is_null != 0)
								{
									dst[b] = VecStringRef{0, 0, 0};
									continue;
								}
								const VecStringRef &src = src_col[r];
								dst[b] = (src.len <= 8u)
									? src
									: out.store_string_bytes(VecStringRefDataPtr(src, src_arena), src.len);
							}
						}
					}
					else if (left_chunk->has_string_dictionary(in_slot) &&
						!(left_chunk->string_dict[in_slot].source_slot != in_slot &&
						  left_chunk->is_constant(left_chunk->string_dict[in_slot].source_slot)))
					{
						const VecDictionaryDesc &ddesc = left_chunk->string_dict[in_slot];
						const VecStringRef *const src_vals = left_chunk->string_columns[ddesc.source_slot];
						const uint16_t *const src_idx = left_chunk->string_dict_indices[in_slot];
						const uint8_t *const snb = has_left_nulls ? left_chunk->nulls.try_get(ddesc.source_slot) : nullptr;
						if (!has_left_nulls || snb == nullptr)
						{
							std::memset(dst_nulls, 0, batch_count);
							for (uint16_t b = 0; b < batch_count; ++b)
							{
								const VecStringRef &src = src_vals[src_idx[left_row_indices[b]]];
								dst[b] = (src.len <= 8u)
									? src
									: out.store_string_bytes(VecStringRefDataPtr(src, src_arena), src.len);
							}
						}
						else
						{
							for (uint16_t b = 0; b < batch_count; ++b)
							{
								const uint16_t c = src_idx[left_row_indices[b]];
								const uint8_t is_null = snb[c];
								dst_nulls[b] = is_null;
								if (is_null != 0)
								{
									dst[b] = VecStringRef{0, 0, 0};
									continue;
								}
								const VecStringRef &src = src_vals[c];
								dst[b] = (src.len <= 8u)
									? src
									: out.store_string_bytes(VecStringRefDataPtr(src, src_arena), src.len);
							}
						}
					}
					else
					{
						if (!has_left_nulls)
							std::memset(dst_nulls, 0, batch_count);
						for (uint16_t b = 0; b < batch_count; ++b)
						{
							const uint16_t r = left_row_indices[b];
							if (has_left_nulls)
							{
								const uint8_t is_null = left_chunk->is_null(in_slot, r) ? 1 : 0;
								dst_nulls[b] = is_null;
								if (is_null != 0)
								{
									dst[b] = VecStringRef{0, 0, 0};
									continue;
								}
							}
							const VecStringRef src = left_chunk->get_string_ref(in_slot, r);
							if (src.len <= 8u)
								dst[b] = src;
							else
								dst[b] = out.store_string_bytes(
									left_chunk->get_string_ptr(in_slot, r), src.len);
						}
					}
				}
				else
				{
					VecStringRef *const dst = out.string_columns[desc.output_chunk_slot] + out_row_base;
					const TupleDataLayout *const rlay = desc.right_layout;
					const uint16_t rcidx = desc.right_col_idx;
					const uint16_t roff = desc.right_col->offset;
					const bool has_nulls = (rlay != nullptr && rlay->validity_width > 0 && rcidx != UINT16_MAX);
					for (uint16_t b = 0; b < batch_count; ++b)
					{
						const uint8_t *const rrow = right_rows[b];
						if (rrow == nullptr || (has_nulls && TupleDataLayoutColumnIsNull(rlay, rrow, rcidx)))
						{
							dst_nulls[b] = 1;
							dst[b] = VecStringRef{0, 0, 0};
						}
						else
						{
							VecStringRef ref;
							std::memcpy(&ref, rrow + roff, sizeof(ref));
							const TupleDataCollection *const rtdc =
								right_tdcs != nullptr ? right_tdcs[b] : nullptr;
							const char *ptr = VecStringRefDataPtr(ref,
								rtdc != nullptr
									? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(rtdc))
									: nullptr);
							if (ptr == nullptr && ref.len != 0)
								elog(ERROR, "pg_yaap: hash join output string missing backing storage");
							dst[b] = out.store_string_bytes(ptr, ref.len);
							dst_nulls[b] = 0;
						}
					}
				}
				break;
			}
			case ColumnDecodeKind::NONE:
				std::memset(dst_nulls, 1, batch_count);
				break;
		}
	}
}

void
CopyRowsByResolvedMappingBatch(const PipelineChunk &left_chunk,
			       const uint16_t *left_row_indices,
			       const TupleDataCollection *const *right_tdcs,
			       const uint8_t *const *right_rows,
			       const HashJoinResolvedOutputColumn *resolved_columns,
			       uint16_t output_column_count,
			       PipelineChunk &out,
			       uint16_t out_row_base,
			       uint16_t batch_count)
{
	CopyRowsByResolvedMappingBatchImpl(&left_chunk, left_row_indices, right_tdcs, right_rows,
		resolved_columns, output_column_count, out, out_row_base, batch_count);
}

void
CopyUnmatchedBuildRowsBatch(const TupleDataCollection *const *right_tdcs,
			    const uint8_t *const *right_rows,
			    const HashJoinResolvedOutputColumn *resolved_columns,
			    uint16_t output_column_count,
			    PipelineChunk &out,
			    uint16_t out_row_base,
			    uint16_t batch_count)
{
	CopyRowsByResolvedMappingBatchImpl(nullptr, nullptr, right_tdcs, right_rows,
		resolved_columns, output_column_count, out, out_row_base, batch_count);
}

void
CopyUnmatchedBuildRow(const TupleDataCollection *right_tdc,
		      const uint8_t *right_row,
		      const HashJoinResolvedOutputColumn *resolved_columns,
		      uint16_t output_column_count,
		      PipelineChunk &out,
		      uint16_t out_row_idx)
{
	CopyResolvedJoinRow(nullptr, 0, right_tdc, right_row, resolved_columns,
			     output_column_count, out, out_row_idx);
}

bool
TryFastInnerJoinProbe(ExecCtx &ctx,
		      const HashJoinFastProbeState &state,
		      uint32_t hash_table_capacity,
		      const uint32_t *bucket_heads,
		      const uint32_t *links,
		      const uint16_t *salts,
		      const TupleDataCollection *build_keys,
		      const TupleDataCollection *build_rows,
		      const PipelineChunk &in,
		      PipelineChunk &out,
		      HashJoinProbeCursorState &cursor,
		      uint32_t &matched_rows)
{
	if (!state.fast_inner_enabled)
		return false;

	if (!cursor.active_probe)
	{
		cursor.active_probe = true;
		cursor.probe_row_idx = 0;
		cursor.build_row_idx = UINT32_MAX;
		cursor.have_build_cursor = false;
		cursor.probe_salt = 0;
		cursor.probe_matched = false;
	}

	const uint16_t in_logical = in.logical_count();
	auto abort_probe = [&]() -> bool {
		out.count = 0;
		cursor.active_probe = false;
		cursor.current_input_drained = false;
		cursor.have_build_cursor = false;
		cursor.build_row_idx = UINT32_MAX;
		return true;
	};
	if (PipelineCancelRequested(ctx))
		return abort_probe();
	uint32_t probe_checks = 0;
	while (cursor.probe_row_idx < in_logical)
	{
		if (PipelineCancelRequestedEvery(ctx, ++probe_checks, 63u))
			return abort_probe();
		if (out.count >= PIPELINE_DEFAULT_CHUNK_SIZE)
			break;

		const uint16_t phys_row = in.physical_row(cursor.probe_row_idx);
		if (!cursor.have_build_cursor)
		{
			if (in.nulls[state.probe_chunk_slot][phys_row] != 0)
			{
				++cursor.probe_row_idx;
				continue;
			}
			const uint64_t hash = state.probe_key_is_int32
				? HashSingleGroupInt32Value(in.get_int32(state.probe_chunk_slot, phys_row))
				: HashSingleGroupInt64Value(in.get_int64(state.probe_chunk_slot, phys_row));
			cursor.probe_salt = HashJoinSalt(hash);
			cursor.build_row_idx = bucket_heads[static_cast<uint32_t>(hash) & (hash_table_capacity - 1u)];
			cursor.have_build_cursor = true;
			while (cursor.build_row_idx != UINT32_MAX &&
			       salts[cursor.build_row_idx] != cursor.probe_salt)
				cursor.build_row_idx = links[cursor.build_row_idx];
		}

		while (cursor.build_row_idx != UINT32_MAX)
		{
			if (PipelineCancelRequestedEvery(ctx, ++probe_checks, 1023u))
				return abort_probe();
			const uint32_t build_row_idx = cursor.build_row_idx;
			cursor.build_row_idx = links[build_row_idx];
			while (cursor.build_row_idx != UINT32_MAX &&
			       salts[cursor.build_row_idx] != cursor.probe_salt)
				cursor.build_row_idx = links[cursor.build_row_idx];

			const uint8_t *build_key_row = TupleDataCollectionGetRowConst(build_keys, build_row_idx);
			if (state.build_key_layout != nullptr &&
				TupleDataLayoutColumnIsNull(state.build_key_layout, build_key_row, 0))
				continue;
			const bool match = state.probe_key_is_int32
				? ([&]() {
					int32_t build_v;
					std::memcpy(&build_v, build_key_row + state.build_key_offset, sizeof(build_v));
					return build_v == in.get_int32(state.probe_chunk_slot, phys_row);
				})()
				: ([&]() {
					int64_t build_v;
					std::memcpy(&build_v, build_key_row + state.build_key_offset, sizeof(build_v));
					return build_v == in.get_int64(state.probe_chunk_slot, phys_row);
				})();
			if (!match)
				continue;

			const uint8_t *build_row = TupleDataCollectionGetRowConst(build_rows, build_row_idx);
			CopyResolvedJoinRow(&in,
				phys_row,
				build_rows,
				build_row,
				state.resolved_output_columns.data(),
				state.output_column_count,
				out,
				out.count);
			++out.count;
			++matched_rows;
			if (out.count >= PIPELINE_DEFAULT_CHUNK_SIZE)
				break;
		}

		if (cursor.build_row_idx == UINT32_MAX)
		{
			cursor.have_build_cursor = false;
			++cursor.probe_row_idx;
			continue;
		}
		if (out.count >= PIPELINE_DEFAULT_CHUNK_SIZE)
			break;
	}

	if (cursor.probe_row_idx >= in_logical)
	{
		cursor.active_probe = false;
		cursor.current_input_drained = out.count > 0;
		cursor.build_row_idx = UINT32_MAX;
		cursor.have_build_cursor = false;
		cursor.probe_salt = 0;
		cursor.probe_matched = false;
	}
	return true;
}

static inline const uint8_t *
ResolveBatchRowCached(TupleDataCollection *const *segment_tdcs,
                      const uint32_t *segment_caps,
                      uint32_t segment_count,
                      uint32_t batch_row_count,
                      const HashJoinBatchRowRef *refs,
                      uint32_t row,
                      TupleDataCollection **store)
{
	if (unlikely(row >= batch_row_count || refs[row].segment_index >= segment_count))
		elog(ERROR, "pg_yaap: batch hash join row reference out of bounds");
	const HashJoinBatchRowRef ref = refs[row];
	TupleDataCollection *const tdc = segment_tdcs[ref.segment_index];
	const uint32_t cap = segment_caps[ref.segment_index];
	if (unlikely(tdc == nullptr || ref.row_offset < offsetof(TupleDataCollection, rows) ||
	             ref.row_offset > cap || tdc->row_width > cap - ref.row_offset))
		elog(ERROR, "pg_yaap: batch hash join row offset out of bounds");
	*store = tdc;
	return reinterpret_cast<const uint8_t *>(tdc) + ref.row_offset;
}

bool
TryFastBatchHashJoinProbe(ExecCtx &ctx,
                          const HashJoinFastProbeState &state,
                          uint32_t batch_row_count,
                          uint64_t partition_mask,
                          const uint32_t *bucket_offsets,
                          const uint32_t *bucket_masks,
                          uint8_t build_partition_shift,
                          uint32_t build_partition_mask,
                          const pg_atomic_uint32 *batch_heads,
                          const uint32_t *links,
                          const uint16_t *salts,
                          const HashJoinBatchRowRef *key_refs,
                          const HashJoinBatchRowRef *row_refs,
                          pg_atomic_uint32 *matched_bitmap,
                          pg_atomic_uint32 *matched_build_rows_counter,
                          TupleDataCollection *const *segment_tdcs,
                          const uint32_t *segment_caps,
                          uint32_t segment_count,
                          const PipelineChunk &in,
                          PipelineChunk &out,
                          HashJoinProbeCursorState &cursor,
                          uint32_t &matched_rows,
                          const HashJoinSimpleBatchFilter *simple_filter)
{
	if (!state.fast_batch_enabled)
		return false;

	const bool use_simple_filter = (simple_filter != nullptr && simple_filter->active);
	const bool need_row_ptr = state.needs_build_row || use_simple_filter;
	const HashJoinMatchMode join_mode = state.join_mode;
	const bool build_semi_or_anti =
		(join_mode == HashJoinMatchMode::BUILD_SEMI || join_mode == HashJoinMatchMode::BUILD_ANTI);
	const bool track_build_matches =
		(join_mode == HashJoinMatchMode::RIGHT || build_semi_or_anti);

	if (build_semi_or_anti && batch_row_count > 0 && matched_build_rows_counter != nullptr &&
	    pg_atomic_read_u32(matched_build_rows_counter) >= batch_row_count)
	{
		cursor.active_probe = false;
		cursor.current_input_drained = false;
		cursor.probe_row_idx = 0;
		cursor.build_row_idx = UINT32_MAX;
		cursor.have_build_cursor = false;
		return true;
	}

	if (!cursor.active_probe)
	{
		cursor.active_probe = true;
		cursor.probe_row_idx = 0;
		cursor.build_row_idx = UINT32_MAX;
		cursor.have_build_cursor = false;
		cursor.probe_salt = 0;
		cursor.probe_matched = false;
	}

	const uint16_t in_logical = in.logical_count();
	if (in_logical == 0)
	{
		cursor.active_probe = false;
		cursor.current_input_drained = false;
		return true;
	}

	uint16_t staged_probe[PIPELINE_DEFAULT_CHUNK_SIZE];
	const uint8_t *staged_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
	const TupleDataCollection *staged_tdcs[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint16_t staged = 0;

	auto abort_probe = [&]() -> bool {
		staged = 0;
		out.count = 0;
		cursor.active_probe = false;
		cursor.current_input_drained = false;
		cursor.have_build_cursor = false;
		cursor.build_row_idx = UINT32_MAX;
		return true;
	};
	if (PipelineCancelRequested(ctx))
		return abort_probe();

	auto flush_staged = [&]() {
		if (staged == 0)
			return;
		CopyRowsByResolvedMappingBatch(in,
			staged_probe,
			staged_tdcs,
			staged_rows,
			state.resolved_output_columns.data(),
			state.output_column_count,
			out,
			out.count,
			staged);
		out.count = static_cast<uint16_t>(out.count + staged);
		staged = 0;
	};

	auto is_build_matched = [&](uint32_t row_idx) -> bool {
		return matched_bitmap != nullptr &&
			(pg_atomic_read_u32(&matched_bitmap[row_idx >> 5]) & (UINT32_C(1) << (row_idx & 31u))) != 0;
	};

	auto mark_build_matched = [&](uint32_t row_idx) {
		if (!track_build_matches || matched_bitmap == nullptr)
			return;
		const uint32_t bit = UINT32_C(1) << (row_idx & 31u);
		if ((pg_atomic_read_u32(&matched_bitmap[row_idx >> 5]) & bit) == 0)
		{
			const uint32_t old = pg_atomic_fetch_or_u32(&matched_bitmap[row_idx >> 5], bit);
			if ((old & bit) == 0 && matched_build_rows_counter != nullptr)
				pg_atomic_fetch_add_u32(matched_build_rows_counter, 1);
		}
	};

	const bool build_has_validity =
		(state.build_key_layout != nullptr && state.build_key_layout->validity_width > 0);
	const bool keys_same_as_rows = (row_refs == key_refs);
	const bool flat_chunk =
		!in.has_any_dictionary_on_slot(state.probe_chunk_slot) &&
		!in.is_constant(state.probe_chunk_slot) &&
		(state.fast_key_kind != 3 ||
		 (!in.has_any_dictionary_on_slot(state.probe_chunk_slot2) &&
		  !in.is_constant(state.probe_chunk_slot2)));
	const bool no_sel = !in.has_selection;
	const uint8_t *const probe_nulls0 = in.nulls[state.probe_chunk_slot];
	const uint8_t *const probe_nulls1 =
		(state.fast_key_kind == 3) ? in.nulls[state.probe_chunk_slot2] : nullptr;
	const int32_t *const probe_i32_0 =
		(flat_chunk && (state.fast_key_kind == 1 || state.fast_key_kind == 3))
			? in.int32_columns[state.probe_chunk_slot] : nullptr;
	const int32_t *const probe_i32_1 =
		(flat_chunk && state.fast_key_kind == 3)
			? in.int32_columns[state.probe_chunk_slot2] : nullptr;
	const int64_t *const probe_i64_0 =
		(flat_chunk && state.fast_key_kind == 2)
			? in.int64_columns[state.probe_chunk_slot] : nullptr;

	auto key_matches = [&](const uint8_t *kptr, int64_t pk0, int32_t pk1) -> bool {
		if (build_has_validity)
		{
			if (TupleDataLayoutColumnIsNull(state.build_key_layout, kptr, 0))
				return false;
			if (state.fast_key_kind == 3 &&
			    TupleDataLayoutColumnIsNull(state.build_key_layout, kptr, 1))
				return false;
		}
		if (state.fast_key_kind == 1)
		{
			int32_t bk;
			std::memcpy(&bk, kptr + state.build_key_offset, sizeof(bk));
			return bk == static_cast<int32_t>(pk0);
		}
		if (state.fast_key_kind == 2)
		{
			int64_t bk;
			std::memcpy(&bk, kptr + state.build_key_offset, sizeof(bk));
			return bk == pk0;
		}
		int32_t bk0, bk1;
		std::memcpy(&bk0, kptr + state.build_key_offset, sizeof(bk0));
		std::memcpy(&bk1, kptr + state.build_key_offset2, sizeof(bk1));
		return bk0 == static_cast<int32_t>(pk0) && bk1 == pk1;
	};

	if (cursor.have_build_cursor && cursor.probe_row_idx < in_logical)
	{
		const uint16_t phys = in.physical_row(cursor.probe_row_idx);
		int64_t pk0 = 0;
		int32_t pk1 = 0;
		if (state.fast_key_kind == 1)
			pk0 = probe_i32_0 != nullptr ? probe_i32_0[phys] : in.get_int32(state.probe_chunk_slot, phys);
		else if (state.fast_key_kind == 2)
			pk0 = probe_i64_0 != nullptr ? probe_i64_0[phys] : in.get_int64(state.probe_chunk_slot, phys);
		else
		{
			pk0 = probe_i32_0 != nullptr ? probe_i32_0[phys] : in.get_int32(state.probe_chunk_slot, phys);
			pk1 = probe_i32_1 != nullptr ? probe_i32_1[phys] : in.get_int32(state.probe_chunk_slot2, phys);
		}
		uint32_t cur = cursor.build_row_idx;
		const uint16_t salt = cursor.probe_salt;
		bool matched_this_row = cursor.probe_matched;
		uint32_t chain_checks = 0;
		while (cur != UINT32_MAX)
		{
			if (PipelineCancelRequestedEvery(ctx, ++chain_checks, 1023u))
				return abort_probe();
			if (build_semi_or_anti && is_build_matched(cur))
			{
				cur = links[cur];
				continue;
			}
			uint32_t next_cur = links[cur];
			if (salts[cur] == salt)
			{
				TupleDataCollection *ktdc = nullptr;
				const uint8_t *kptr = ResolveBatchRowCached(segment_tdcs, segment_caps,
					segment_count, batch_row_count, key_refs, cur, &ktdc);
				if (key_matches(kptr, pk0, pk1))
				{
					const TupleDataCollection *rtdc = nullptr;
					const uint8_t *rptr = nullptr;
					if (need_row_ptr)
					{
						if (keys_same_as_rows)
						{
							rtdc = ktdc;
							rptr = kptr;
						}
						else
						{
							TupleDataCollection *rt = nullptr;
							rptr = ResolveBatchRowCached(segment_tdcs, segment_caps,
								segment_count, batch_row_count, row_refs, cur, &rt);
							rtdc = rt;
						}
					}
					if (!SimpleBatchFilterPasses(simple_filter, in, phys, rptr))
					{
						cur = next_cur;
						continue;
					}
					matched_this_row = true;
					++matched_rows;
					mark_build_matched(cur);
					if (!build_semi_or_anti)
					{
						if (join_mode == HashJoinMatchMode::SEMI)
							next_cur = UINT32_MAX;
						staged_probe[staged] = phys;
						staged_rows[staged] = rptr;
						staged_tdcs[staged] = rtdc;
						++staged;
						if (out.count + staged >= PIPELINE_DEFAULT_CHUNK_SIZE)
						{
							flush_staged();
							if (next_cur == UINT32_MAX)
							{
								cursor.have_build_cursor = false;
								cursor.probe_matched = false;
								cursor.build_row_idx = UINT32_MAX;
								++cursor.probe_row_idx;
							}
							else
							{
								cursor.build_row_idx = next_cur;
								cursor.have_build_cursor = true;
								cursor.probe_matched = true;
							}
							return true;
						}
					}
					if (join_mode == HashJoinMatchMode::SEMI)
						break;
				}
			}
			cur = next_cur;
		}
		if (join_mode == HashJoinMatchMode::LEFT && !matched_this_row)
		{
			staged_probe[staged] = phys;
			staged_rows[staged] = nullptr;
			staged_tdcs[staged] = nullptr;
			++staged;
		}
		cursor.have_build_cursor = false;
		cursor.probe_matched = false;
		cursor.build_row_idx = UINT32_MAX;
		++cursor.probe_row_idx;
		if (out.count + staged >= PIPELINE_DEFAULT_CHUNK_SIZE)
		{
			flush_staged();
			return true;
		}
	}

	static constexpr uint16_t kBatch = 64;
	uint16_t phys_arr[kBatch];
	bool valid_arr[kBatch];
	int64_t pk0_arr[kBatch];
	int32_t pk1_arr[kBatch];
	uint32_t bucket_arr[kBatch];
	uint16_t salt_arr[kBatch];
	uint32_t head_arr[kBatch];

	uint32_t chain_checks = 0;
	while (cursor.probe_row_idx < in_logical)
	{
		if (PipelineCancelRequested(ctx))
			return abort_probe();
		const uint16_t base_idx = cursor.probe_row_idx;
		const uint16_t n = std::min<uint16_t>(kBatch, static_cast<uint16_t>(in_logical - base_idx));

		for (uint16_t i = 0; i < n; ++i)
		{
			const uint16_t phys = no_sel ? static_cast<uint16_t>(base_idx + i)
			                             : in.sel.row_ids[base_idx + i];
			phys_arr[i] = phys;
			const bool is_null = (probe_nulls0[phys] != 0) ||
				(state.fast_key_kind == 3 && probe_nulls1[phys] != 0);
			valid_arr[i] = !is_null;
			if (is_null)
				continue;
			uint64_t hash = 0;
			if (state.fast_key_kind == 1)
			{
				const int32_t v0 = probe_i32_0 != nullptr ? probe_i32_0[phys]
				                                          : in.get_int32(state.probe_chunk_slot, phys);
				pk0_arr[i] = v0;
				hash = HashSingleGroupInt32Value(v0);
			}
			else if (state.fast_key_kind == 2)
			{
				const int64_t v0 = probe_i64_0 != nullptr ? probe_i64_0[phys]
				                                          : in.get_int64(state.probe_chunk_slot, phys);
				pk0_arr[i] = v0;
				hash = HashSingleGroupInt64Value(v0);
			}
			else
			{
				const int32_t v0 = probe_i32_0 != nullptr ? probe_i32_0[phys]
				                                          : in.get_int32(state.probe_chunk_slot, phys);
				const int32_t v1 = probe_i32_1 != nullptr ? probe_i32_1[phys]
				                                          : in.get_int32(state.probe_chunk_slot2, phys);
				pk0_arr[i] = v0;
				pk1_arr[i] = v1;
				hash = HashPairGroupInt32Values(v0, v1);
			}
			const uint32_t part = static_cast<uint32_t>(hash >> build_partition_shift) & build_partition_mask;
			if (unlikely(((partition_mask >> part) & 1u) == 0))
				elog(ERROR, "pg_yaap: probe row belongs to a partition outside the resident hash batch");
			const uint32_t bkt = bucket_offsets[part] + (static_cast<uint32_t>(hash) & bucket_masks[part]);
			bucket_arr[i] = bkt;
			salt_arr[i] = HashJoinSalt(hash);
			__builtin_prefetch(&batch_heads[bkt], 0, 1);
		}

		for (uint16_t i = 0; i < n; ++i)
		{
			if (!valid_arr[i])
			{
				head_arr[i] = UINT32_MAX;
				continue;
			}
			uint32_t cur;
			if (build_semi_or_anti)
			{
				pg_atomic_uint32 *const slot =
					const_cast<pg_atomic_uint32 *>(&batch_heads[bucket_arr[i]]);
				uint32_t old_head = pg_atomic_read_u32(slot);
				cur = old_head;
				while (cur != UINT32_MAX && is_build_matched(cur))
					cur = links[cur];
				if (cur != old_head)
					pg_atomic_compare_exchange_u32(slot, &old_head, cur);
			}
			else
			{
				cur = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&batch_heads[bucket_arr[i]]));
			}
			head_arr[i] = cur;
			if (cur != UINT32_MAX)
			{
				__builtin_prefetch(&salts[cur], 0, 1);
				__builtin_prefetch(&links[cur], 0, 1);
				__builtin_prefetch(&key_refs[cur], 0, 1);
			}
		}

		for (uint16_t i = 0; i < n; ++i)
		{
			if (!valid_arr[i])
			{
				if (join_mode == HashJoinMatchMode::LEFT)
				{
					staged_probe[staged] = phys_arr[i];
					staged_rows[staged] = nullptr;
					staged_tdcs[staged] = nullptr;
					++staged;
					if (out.count + staged >= PIPELINE_DEFAULT_CHUNK_SIZE)
					{
						flush_staged();
						cursor.probe_row_idx = static_cast<uint16_t>(base_idx + i + 1u);
						cursor.have_build_cursor = false;
						cursor.probe_matched = false;
						cursor.build_row_idx = UINT32_MAX;
						return true;
					}
				}
				continue;
			}

			const int64_t pk0 = pk0_arr[i];
			const int32_t pk1 = pk1_arr[i];
			const uint16_t salt = salt_arr[i];
			uint32_t cur = head_arr[i];
			bool matched_this_row = false;
			while (cur != UINT32_MAX)
			{
				if (PipelineCancelRequestedEvery(ctx, ++chain_checks, 1023u))
					return abort_probe();
				if (build_semi_or_anti && is_build_matched(cur))
				{
					cur = links[cur];
					continue;
				}
				uint32_t next_cur = links[cur];
				if (next_cur != UINT32_MAX)
				{
					__builtin_prefetch(&salts[next_cur], 0, 1);
					__builtin_prefetch(&links[next_cur], 0, 1);
				}
				if (salts[cur] == salt)
				{
					TupleDataCollection *ktdc = nullptr;
					const uint8_t *kptr = ResolveBatchRowCached(segment_tdcs, segment_caps,
						segment_count, batch_row_count, key_refs, cur, &ktdc);
					if (key_matches(kptr, pk0, pk1))
					{
						const TupleDataCollection *rtdc = nullptr;
						const uint8_t *rptr = nullptr;
						if (need_row_ptr)
						{
							if (keys_same_as_rows)
							{
								rtdc = ktdc;
								rptr = kptr;
							}
							else
							{
								TupleDataCollection *rt = nullptr;
								rptr = ResolveBatchRowCached(segment_tdcs, segment_caps,
									segment_count, batch_row_count, row_refs, cur, &rt);
								rtdc = rt;
							}
						}
						if (!SimpleBatchFilterPasses(simple_filter, in, phys_arr[i], rptr))
						{
							cur = next_cur;
							continue;
						}
						matched_this_row = true;
						++matched_rows;
						mark_build_matched(cur);
						if (!build_semi_or_anti)
						{
							if (join_mode == HashJoinMatchMode::SEMI)
								next_cur = UINT32_MAX;
							staged_probe[staged] = phys_arr[i];
							staged_rows[staged] = rptr;
							staged_tdcs[staged] = rtdc;
							++staged;
							if (out.count + staged >= PIPELINE_DEFAULT_CHUNK_SIZE)
							{
								flush_staged();
								if (next_cur == UINT32_MAX)
								{
									cursor.probe_row_idx = static_cast<uint16_t>(base_idx + i + 1u);
									cursor.have_build_cursor = false;
									cursor.probe_matched = false;
									cursor.build_row_idx = UINT32_MAX;
								}
								else
								{
									cursor.probe_row_idx = static_cast<uint16_t>(base_idx + i);
									cursor.build_row_idx = next_cur;
									cursor.have_build_cursor = true;
									cursor.probe_salt = salt;
									cursor.probe_matched = true;
								}
								return true;
							}
						}
						if (join_mode == HashJoinMatchMode::SEMI)
							break;
					}
				}
				cur = next_cur;
			}
			if (join_mode == HashJoinMatchMode::LEFT && !matched_this_row)
			{
				staged_probe[staged] = phys_arr[i];
				staged_rows[staged] = nullptr;
				staged_tdcs[staged] = nullptr;
				++staged;
				if (out.count + staged >= PIPELINE_DEFAULT_CHUNK_SIZE)
				{
					flush_staged();
					cursor.probe_row_idx = static_cast<uint16_t>(base_idx + i + 1u);
					cursor.have_build_cursor = false;
					cursor.probe_matched = false;
					cursor.build_row_idx = UINT32_MAX;
					return true;
				}
			}
		}

		cursor.probe_row_idx = static_cast<uint16_t>(base_idx + n);
	}

	flush_staged();
	if (cursor.probe_row_idx >= in_logical)
	{
		cursor.active_probe = false;
		cursor.current_input_drained = out.count > 0;
		cursor.build_row_idx = UINT32_MAX;
		cursor.have_build_cursor = false;
		cursor.probe_salt = 0;
		cursor.probe_matched = false;
	}
	return true;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
