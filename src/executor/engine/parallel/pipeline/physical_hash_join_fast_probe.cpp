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

static inline const TdcColumnDesc *
FindRightColumnBySlotAndKind(const TupleDataLayout *right_layout,
			     uint8_t input_chunk_slot,
			     yaap::core::PhysicalType phys,
			     uint16_t *out_col_idx = nullptr)
{
	const TdcColumnKind expected_kind = PhysicalTypeToTdcKind(phys);
	for (uint16_t col_idx = 0; col_idx < right_layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = right_layout->columns[col_idx];
		if (col.src_col_idx == input_chunk_slot && col.kind == expected_kind)
		{
			if (out_col_idx != nullptr)
				*out_col_idx = col_idx;
			return &col;
		}
	}
	return nullptr;
}

template <typename T>
static inline T *
OutBankColumn(PipelineChunk &out, uint8_t slot)
{
	if constexpr (std::is_same_v<T, uint8_t>)
		return out.uint8_columns[slot];
	else if constexpr (std::is_same_v<T, int16_t>)
		return out.int16_columns[slot];
	else if constexpr (std::is_same_v<T, int32_t>)
		return out.int32_columns[slot];
	else if constexpr (std::is_same_v<T, uint32_t>)
		return out.uint32_columns[slot];
	else if constexpr (std::is_same_v<T, int64_t>)
		return out.int64_columns[slot];
	else if constexpr (std::is_same_v<T, NumericWideInt>)
		return out.int128_columns[slot];
	else if constexpr (std::is_same_v<T, float>)
		return out.float32_columns[slot];
	else if constexpr (std::is_same_v<T, double>)
		return out.double_columns[slot];
}

template <typename T>
static inline const T *
InBankColumn(const PipelineChunk &in, uint8_t slot)
{
	if constexpr (std::is_same_v<T, uint8_t>)
		return in.uint8_columns[slot];
	else if constexpr (std::is_same_v<T, int16_t>)
		return in.int16_columns[slot];
	else if constexpr (std::is_same_v<T, int32_t>)
		return in.int32_columns[slot];
	else if constexpr (std::is_same_v<T, uint32_t>)
		return in.uint32_columns[slot];
	else if constexpr (std::is_same_v<T, int64_t>)
		return in.int64_columns[slot];
	else if constexpr (std::is_same_v<T, NumericWideInt>)
		return in.int128_columns[slot];
	else if constexpr (std::is_same_v<T, float>)
		return in.float32_columns[slot];
	else if constexpr (std::is_same_v<T, double>)
		return in.double_columns[slot];
}

template <typename T>
static inline T
InBankValue(const PipelineChunk &in, uint8_t slot, uint16_t row)
{
	if constexpr (std::is_same_v<T, uint8_t>)
		return in.get_uint8(slot, row);
	else if constexpr (std::is_same_v<T, int16_t>)
		return in.get_int16(slot, row);
	else if constexpr (std::is_same_v<T, int32_t>)
		return in.get_int32(slot, row);
	else if constexpr (std::is_same_v<T, uint32_t>)
		return in.get_uint32(slot, row);
	else if constexpr (std::is_same_v<T, int64_t>)
		return in.get_int64(slot, row);
	else if constexpr (std::is_same_v<T, NumericWideInt>)
		return in.get_int128(slot, row);
	else if constexpr (std::is_same_v<T, float>)
		return in.get_float32(slot, row);
	else if constexpr (std::is_same_v<T, double>)
		return in.get_double(slot, row);
}

template <typename T>
static inline void
CopyResolvedScalarCol(const PipelineChunk *left_chunk,
                      uint16_t left_row_idx,
                      const uint8_t *right_row,
                      const HashJoinResolvedOutputColumn &desc,
                      PipelineChunk &out,
                      uint16_t out_row_idx)
{
	T *const dst = OutBankColumn<T>(out, desc.output_chunk_slot);
	if (desc.side == HashJoinOutputSide::LEFT)
	{
		if (left_chunk != nullptr)
		{
			dst[out_row_idx] = InBankValue<T>(*left_chunk, desc.input_chunk_slot, left_row_idx);
			out.set_row_null(desc.output_chunk_slot, out_row_idx,
				left_chunk->is_null(desc.input_chunk_slot, left_row_idx));
		}
		else
		{
			dst[out_row_idx] = T{};
			out.set_null(desc.output_chunk_slot, out_row_idx);
		}
	}
	else if (right_row == nullptr ||
		(desc.right_layout != nullptr && desc.right_col_idx != UINT16_MAX &&
		 TupleDataLayoutColumnIsNull(desc.right_layout, right_row, desc.right_col_idx)))
	{
		dst[out_row_idx] = T{};
		out.set_null(desc.output_chunk_slot, out_row_idx);
	}
	else
	{
		T value{};
		std::memcpy(&value, right_row + desc.right_col->offset, sizeof(value));
		dst[out_row_idx] = value;
		out.set_valid(desc.output_chunk_slot, out_row_idx);
	}
}

template <typename T>
static inline void
CopyBatchScalarCol(const PipelineChunk &left_chunk,
                   bool left_no_dict,
                   const uint16_t *left_row_indices,
                   const uint8_t *const *right_rows,
                   const HashJoinResolvedOutputColumn &desc,
                   PipelineChunk &out,
                   uint16_t out_row_base,
                   uint16_t batch_count)
{
	T *const dst = OutBankColumn<T>(out, desc.output_chunk_slot) + out_row_base;
	if (desc.side == HashJoinOutputSide::LEFT)
	{
		const bool has_left_nulls = left_chunk.column_has_nulls(desc.input_chunk_slot, left_chunk.count);
		if (left_no_dict && !left_chunk.is_constant(desc.input_chunk_slot))
		{
			const T *const src = InBankColumn<T>(left_chunk, desc.input_chunk_slot);
			if (!has_left_nulls)
			{
				if (auto *dst_vm = out.validity_masks.try_get(desc.output_chunk_slot))
					dst_vm->set_range_valid(out_row_base, batch_count);
				for (uint16_t b = 0; b < batch_count; ++b)
					dst[b] = src[left_row_indices[b]];
			}
			else
			{
				const auto *src_vm = left_chunk.validity_masks.try_get(desc.input_chunk_slot);
				auto &dst_vm = out.validity(desc.output_chunk_slot);
				for (uint16_t b = 0; b < batch_count; ++b)
				{
					const uint16_t r = left_row_indices[b];
					dst[b] = src[r];
					dst_vm.set_row_null(static_cast<uint16_t>(out_row_base + b),
						src_vm != nullptr && src_vm->row_is_null(r));
				}
			}
		}
		else if (!has_left_nulls)
		{
			if (auto *dst_vm = out.validity_masks.try_get(desc.output_chunk_slot))
				dst_vm->set_range_valid(out_row_base, batch_count);
			for (uint16_t b = 0; b < batch_count; ++b)
				dst[b] = InBankValue<T>(left_chunk, desc.input_chunk_slot, left_row_indices[b]);
		}
		else
		{
			auto &dst_vm = out.validity(desc.output_chunk_slot);
			for (uint16_t b = 0; b < batch_count; ++b)
			{
				const uint16_t r = left_row_indices[b];
				dst[b] = InBankValue<T>(left_chunk, desc.input_chunk_slot, r);
				dst_vm.set_row_null(static_cast<uint16_t>(out_row_base + b),
					left_chunk.is_null(desc.input_chunk_slot, r));
			}
		}
	}
	else
	{
		const TupleDataLayout *const rlay = desc.right_layout;
		const uint16_t rcidx = desc.right_col_idx;
		const uint16_t roff = desc.right_col->offset;
		const bool has_nulls = (rlay != nullptr && rlay->validity_width > 0 && rcidx != UINT16_MAX);
		auto *dst_vm = out.validity_masks.try_get(desc.output_chunk_slot);
		for (uint16_t b = 0; b < batch_count; ++b)
		{
			const uint8_t *const rrow = right_rows[b];
			const uint16_t out_r = static_cast<uint16_t>(out_row_base + b);
			if (rrow == nullptr || (has_nulls && TupleDataLayoutColumnIsNull(rlay, rrow, rcidx)))
			{
				dst[b] = T{};
				if (unlikely(dst_vm == nullptr))
					dst_vm = &out.validity(desc.output_chunk_slot);
				dst_vm->set_null(out_r);
			}
			else
			{
				std::memcpy(&dst[b], rrow + roff, sizeof(T));
				if (unlikely(dst_vm != nullptr))
					dst_vm->set_valid(out_r);
			}
		}
	}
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
	using yaap::core::PhysicalType;
	for (uint16_t i = 0; i < output_column_count; ++i)
	{
		const HashJoinResolvedOutputColumn &desc = resolved_columns[i];
		if (!desc.is_valid())
		{
			out.set_null(desc.output_chunk_slot, out_row_idx);
			continue;
		}
		if (desc.side == HashJoinOutputSide::MARK)
		{
			out.uint8_columns[desc.output_chunk_slot][out_row_idx] = 0;
			out.set_null(desc.output_chunk_slot, out_row_idx);
			continue;
		}
		switch (yaap::core::CanonicalBankType(desc.storage_phys))
		{
			case PhysicalType::INT8:
				CopyResolvedScalarCol<uint8_t>(left_chunk, left_row_idx, right_row, desc, out, out_row_idx);
				break;
			case PhysicalType::INT16:
				CopyResolvedScalarCol<int16_t>(left_chunk, left_row_idx, right_row, desc, out, out_row_idx);
				break;
			case PhysicalType::INT32:
				CopyResolvedScalarCol<int32_t>(left_chunk, left_row_idx, right_row, desc, out, out_row_idx);
				break;
			case PhysicalType::UINT32:
				CopyResolvedScalarCol<uint32_t>(left_chunk, left_row_idx, right_row, desc, out, out_row_idx);
				break;
			case PhysicalType::INT64:
				CopyResolvedScalarCol<int64_t>(left_chunk, left_row_idx, right_row, desc, out, out_row_idx);
				break;
			case PhysicalType::INT128:
				CopyResolvedScalarCol<NumericWideInt>(left_chunk, left_row_idx, right_row, desc, out, out_row_idx);
				break;
			case PhysicalType::FLOAT32:
				CopyResolvedScalarCol<float>(left_chunk, left_row_idx, right_row, desc, out, out_row_idx);
				break;
			case PhysicalType::FLOAT64:
				CopyResolvedScalarCol<double>(left_chunk, left_row_idx, right_row, desc, out, out_row_idx);
				break;
			case PhysicalType::STRING:
				if (desc.side == HashJoinOutputSide::LEFT)
				{
					if (left_chunk != nullptr)
					{
						const bool is_null = left_chunk->is_null(desc.input_chunk_slot, left_row_idx);
						out.set_row_null(desc.output_chunk_slot, out_row_idx, is_null);
						if (is_null)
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
						out.set_null(desc.output_chunk_slot, out_row_idx);
					}
				}
				else if (right_row == nullptr ||
					(desc.right_layout != nullptr && desc.right_col_idx != UINT16_MAX &&
					 TupleDataLayoutColumnIsNull(desc.right_layout, right_row, desc.right_col_idx)))
				{
					out.set_null(desc.output_chunk_slot, out_row_idx);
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
					out.set_valid(desc.output_chunk_slot, out_row_idx);
				}
				break;
			default:
				elog(ERROR, "pg_yaap: unsupported storage_phys=%u in CopyResolvedJoinRow",
				     static_cast<unsigned>(desc.storage_phys));
		}
	}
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
				 uint16_t n_filter_steps)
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
		state.resolved_output_columns[i].storage_phys = output_columns[i].storage_phys;
		state.resolved_output_columns[i].output_chunk_slot = output_columns[i].output_chunk_slot;
		state.resolved_output_columns[i].flags = output_columns[i].flags;
		if (output_columns[i].side == HashJoinOutputSide::MARK)
			continue;
		if (!output_columns[i].is_valid())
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
					output_columns[i].storage_phys,
					&right_col_idx);
			state.resolved_output_columns[i].right_col_idx = right_col_idx;
			state.resolved_output_columns[i].right_layout = build_row_layout;
			if (state.resolved_output_columns[i].right_col == nullptr)
				elog(ERROR, "pg_yaap: hash join output column mapping missing right payload column");
		}
	}

	state.join_mode = join_mode;
	state.needs_build_row =
		has_right_output || n_filter_inputs > 0 || n_filter_exprs > 0 || n_filter_steps > 0;

	if (has_none_output ||
	    n_filter_inputs != 0 || n_filter_exprs != 0 || n_filter_steps != 0 ||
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
		state.fast_inner_enabled = (join_mode == HashJoinMatchMode::INNER);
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
	if (batch_count == 0)
		return;
	const bool left_no_dict = !left_chunk.has_any_dictionary();
	using yaap::core::PhysicalType;
	for (uint16_t col = 0; col < output_column_count; ++col)
	{
		const HashJoinResolvedOutputColumn &desc = resolved_columns[col];
		if (!desc.is_valid())
		{
			out.validity(desc.output_chunk_slot).set_range_null(out_row_base, batch_count);
			continue;
		}
		if (desc.side == HashJoinOutputSide::MARK)
		{
			std::memset(out.uint8_columns[desc.output_chunk_slot] + out_row_base, 0, batch_count);
			out.validity(desc.output_chunk_slot).set_range_null(out_row_base, batch_count);
			continue;
		}
		switch (yaap::core::CanonicalBankType(desc.storage_phys))
		{
			case PhysicalType::INT8:
				CopyBatchScalarCol<uint8_t>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, out, out_row_base, batch_count);
				break;
			case PhysicalType::INT16:
				CopyBatchScalarCol<int16_t>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, out, out_row_base, batch_count);
				break;
			case PhysicalType::INT32:
				CopyBatchScalarCol<int32_t>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, out, out_row_base, batch_count);
				break;
			case PhysicalType::UINT32:
				CopyBatchScalarCol<uint32_t>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, out, out_row_base, batch_count);
				break;
			case PhysicalType::INT64:
				CopyBatchScalarCol<int64_t>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, out, out_row_base, batch_count);
				break;
			case PhysicalType::INT128:
				CopyBatchScalarCol<NumericWideInt>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, out, out_row_base, batch_count);
				break;
			case PhysicalType::FLOAT32:
				CopyBatchScalarCol<float>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, out, out_row_base, batch_count);
				break;
			case PhysicalType::FLOAT64:
				CopyBatchScalarCol<double>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, out, out_row_base, batch_count);
				break;
			case PhysicalType::STRING:
			{
				VecStringRef *const dst = out.string_columns[desc.output_chunk_slot] + out_row_base;
				if (desc.side == HashJoinOutputSide::LEFT)
				{
					const bool has_left_nulls = left_chunk.column_has_nulls(desc.input_chunk_slot, left_chunk.count);
					const bool left_flat = left_no_dict && !left_chunk.is_constant(desc.input_chunk_slot);
					if (!has_left_nulls)
					{
						if (auto *dst_vm = out.validity_masks.try_get(desc.output_chunk_slot))
							dst_vm->set_range_valid(out_row_base, batch_count);
					}
					const auto *src_vm = (has_left_nulls && left_flat)
						? left_chunk.validity_masks.try_get(desc.input_chunk_slot)
						: nullptr;
					auto *dst_vm = has_left_nulls ? &out.validity(desc.output_chunk_slot) : nullptr;
					for (uint16_t b = 0; b < batch_count; ++b)
					{
						const uint16_t r = left_row_indices[b];
						if (has_left_nulls)
						{
							const bool is_null = left_flat
								? (src_vm != nullptr && src_vm->row_is_null(r))
								: left_chunk.is_null(desc.input_chunk_slot, r);
							dst_vm->set_row_null(static_cast<uint16_t>(out_row_base + b), is_null);
							if (is_null)
							{
								dst[b] = VecStringRef{0, 0, 0};
								continue;
							}
						}
						const VecStringRef src = left_chunk.get_string_ref(desc.input_chunk_slot, r);
						if (src.len <= 8u)
							dst[b] = src;
						else
							dst[b] = out.store_string_bytes(
								left_chunk.get_string_ptr(desc.input_chunk_slot, r), src.len);
					}
				}
				else
				{
					const TupleDataLayout *const rlay = desc.right_layout;
					const uint16_t rcidx = desc.right_col_idx;
					const uint16_t roff = desc.right_col->offset;
					const bool has_nulls = (rlay != nullptr && rlay->validity_width > 0 && rcidx != UINT16_MAX);
					auto *dst_vm = out.validity_masks.try_get(desc.output_chunk_slot);
					for (uint16_t b = 0; b < batch_count; ++b)
					{
						const uint8_t *const rrow = right_rows[b];
						const uint16_t out_r = static_cast<uint16_t>(out_row_base + b);
						if (rrow == nullptr || (has_nulls && TupleDataLayoutColumnIsNull(rlay, rrow, rcidx)))
						{
							if (unlikely(dst_vm == nullptr))
								dst_vm = &out.validity(desc.output_chunk_slot);
							dst_vm->set_null(out_r);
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
							if (unlikely(dst_vm != nullptr))
								dst_vm->set_valid(out_r);
						}
					}
				}
				break;
			}
			default:
				elog(ERROR, "pg_yaap: unsupported storage_phys=%u in CopyRowsByResolvedMappingBatch",
				     static_cast<unsigned>(desc.storage_phys));
		}
	}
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
	while (cursor.probe_row_idx < in_logical)
	{
		if (PipelineCancelRequestedEvery(ctx, cursor.probe_row_idx))
			break;
		if (out.count >= PIPELINE_DEFAULT_CHUNK_SIZE)
			break;

		const uint16_t phys_row = in.physical_row(cursor.probe_row_idx);
		if (!cursor.have_build_cursor)
		{
			if (in.is_null(state.probe_chunk_slot, phys_row))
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
                          uint32_t &matched_rows)
{
	if (!state.fast_batch_enabled)
		return false;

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
	const bool flat_chunk = !in.has_any_dictionary() && !in.any_const_active;
	const bool no_sel = !in.has_selection;
	const auto *const probe_vm0 = flat_chunk
		? in.validity_masks.try_get(state.probe_chunk_slot) : nullptr;
	const auto *const probe_vm1 = (flat_chunk && state.fast_key_kind == 3)
		? in.validity_masks.try_get(state.probe_chunk_slot2) : nullptr;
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
		while (cur != UINT32_MAX)
		{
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
					matched_this_row = true;
					++matched_rows;
					mark_build_matched(cur);
					if (!build_semi_or_anti)
					{
						const TupleDataCollection *rtdc = nullptr;
						const uint8_t *rptr = nullptr;
						if (state.needs_build_row)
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

	while (cursor.probe_row_idx < in_logical)
	{
		if (PipelineCancelRequestedEvery(ctx, cursor.probe_row_idx))
			break;
		const uint16_t base_idx = cursor.probe_row_idx;
		const uint16_t n = std::min<uint16_t>(kBatch, static_cast<uint16_t>(in_logical - base_idx));

		for (uint16_t i = 0; i < n; ++i)
		{
			const uint16_t phys = no_sel ? static_cast<uint16_t>(base_idx + i)
			                             : in.sel.row_ids[base_idx + i];
			phys_arr[i] = phys;
			const bool key0_null = flat_chunk
				? (probe_vm0 != nullptr && probe_vm0->row_is_null(phys))
				: in.is_null(state.probe_chunk_slot, phys);
			const bool key1_null = (state.fast_key_kind == 3) && (flat_chunk
				? (probe_vm1 != nullptr && probe_vm1->row_is_null(phys))
				: in.is_null(state.probe_chunk_slot2, phys));
			const bool is_null = key0_null || key1_null;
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
						matched_this_row = true;
						++matched_rows;
						mark_build_matched(cur);
						if (!build_semi_or_anti)
						{
							const TupleDataCollection *rtdc = nullptr;
							const uint8_t *rptr = nullptr;
							if (state.needs_build_row)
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
