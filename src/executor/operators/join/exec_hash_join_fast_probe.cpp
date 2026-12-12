#include "operators/join/exec_hash_join_fast_probe.hpp"
#include "jit/yaap_jit_abi_bridge.hpp"
#include "vector/yaap_jit_kernel_host.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include <cstring>

#include "vector/pg_data_chunk.hpp"
#include "runtime/cancel.hpp"
#include "row_store/tuple_data_ops.hpp"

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
			     uint16_t input_chunk_slot,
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
OutBankColumn(PipelineChunk &out, uint16_t slot)
{
	if constexpr (std::is_same_v<T, uint8_t>)
		return out.uint8_col(slot);
	else if constexpr (std::is_same_v<T, int16_t>)
		return out.int16_col(slot);
	else if constexpr (std::is_same_v<T, int32_t>)
		return out.int32_col(slot);
	else if constexpr (std::is_same_v<T, uint32_t>)
		return out.uint32_col(slot);
	else if constexpr (std::is_same_v<T, int64_t>)
		return out.int64_col(slot);
	else if constexpr (std::is_same_v<T, NumericWideInt>)
		return out.int128_col(slot);
	else if constexpr (std::is_same_v<T, float>)
		return out.float32_col(slot);
	else if constexpr (std::is_same_v<T, double>)
		return out.double_col(slot);
}

template <typename T>
static inline const T *
InBankColumn(const PipelineChunk &in, uint16_t slot)
{
	if constexpr (std::is_same_v<T, uint8_t>)
		return in.try_uint8_col(slot);
	else if constexpr (std::is_same_v<T, int16_t>)
		return in.try_int16_col(slot);
	else if constexpr (std::is_same_v<T, int32_t>)
		return in.try_int32_col(slot);
	else if constexpr (std::is_same_v<T, uint32_t>)
		return in.try_uint32_col(slot);
	else if constexpr (std::is_same_v<T, int64_t>)
		return in.try_int64_col(slot);
	else if constexpr (std::is_same_v<T, NumericWideInt>)
		return in.try_int128_col(slot);
	else if constexpr (std::is_same_v<T, float>)
		return in.try_float32_col(slot);
	else if constexpr (std::is_same_v<T, double>)
		return in.try_double_col(slot);
}

template <typename T>
static inline T
InBankValue(const PipelineChunk &in, uint16_t slot, uint16_t row)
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
static inline const T *
InBankColumnTryGet(const PipelineChunk &in, uint16_t slot)
{
	return InBankColumn<T>(in, slot);
}

template <typename T>
static inline void
CopyBatchScalarCol(const PipelineChunk *left_chunk,
                   bool left_no_dict,
                   const uint16_t *left_row_indices,
                   const uint8_t *const *right_rows,
                   const HashJoinResolvedOutputColumn &desc,
                   ::yaap::core::PhysicalType bank_phys,
                   PipelineChunk &out,
                   uint16_t out_row_base,
                   uint16_t batch_count)
{
	const uint16_t out_slot = desc.output_chunk_slot;
	if (desc.side == HashJoinOutputSide::LEFT)
	{
		if (left_chunk == nullptr)
		{
			T *const dst = OutBankColumn<T>(out, out_slot) + out_row_base;
			std::memset(dst, 0, batch_count * sizeof(T));
			out.validity(out_slot).set_range_null(out_row_base, batch_count);
			return;
		}
		const uint16_t in_slot = desc.input_chunk_slot;
		if (out_row_base == 0 && batch_count >= 4 && left_chunk->is_constant(in_slot))
		{
			const bool is_n = left_chunk->is_null(in_slot, 0);
			if constexpr (std::is_same_v<T, uint8_t>)
				out.set_uint8_constant(out_slot, left_chunk->get_uint8(in_slot, 0), is_n);
			else if constexpr (std::is_same_v<T, int16_t>)
				out.set_int16_constant(out_slot, left_chunk->get_int16(in_slot, 0), is_n);
			else if constexpr (std::is_same_v<T, int32_t>)
				out.set_int32_constant(out_slot, left_chunk->get_int32(in_slot, 0), is_n);
			else if constexpr (std::is_same_v<T, uint32_t>)
				out.set_uint32_constant(out_slot, left_chunk->get_uint32(in_slot, 0), is_n);
			else if constexpr (std::is_same_v<T, int64_t>)
				out.set_int64_constant(out_slot, left_chunk->get_int64(in_slot, 0), is_n);
			else if constexpr (std::is_same_v<T, NumericWideInt>)
				out.set_int128_constant(out_slot, left_chunk->get_int128(in_slot, 0), is_n);
			else if constexpr (std::is_same_v<T, float>)
				out.set_float32_constant(out_slot, left_chunk->get_float32(in_slot, 0), is_n);
			else if constexpr (std::is_same_v<T, double>)
				out.set_double_constant(out_slot, left_chunk->get_double(in_slot, 0), is_n);
			return;
		}
		if (out_row_base == 0 && batch_count >= 128 &&
			!left_no_dict && left_chunk->has_dictionary(in_slot))
		{
			const auto *src_cv = left_chunk->try_col(in_slot);
			const uint16_t dsize = (src_cv != nullptr && src_cv->ptype() == bank_phys) ? src_cv->dict_size() : 0;
			if (dsize > 0 && dsize <= 32 && dsize * 4u <= batch_count)
			{
				const T *src_vals = src_cv->template TryPayloadData<T>();
				const uint16_t *src_idx = src_cv->dict_indices();
				if (src_vals != nullptr && src_idx != nullptr)
				{
					std::memcpy(OutBankColumn<T>(out, out_slot), src_vals, dsize * sizeof(T));
					const auto *src_vm = src_cv->try_validity();
					if (src_vm != nullptr && !src_vm->all_valid)
						out.validity(out_slot).copy_from(*src_vm, dsize);
					else
						out.col(out_slot).ResetValidityAllValid();
					uint16_t dst_idx[PIPELINE_DEFAULT_CHUNK_SIZE];
					for (uint16_t b = 0; b < batch_count; ++b)
						dst_idx[b] = src_idx[left_row_indices[b]];
					out.set_dictionary(out_slot, bank_phys, out_slot, dst_idx, batch_count, dsize);
					return;
				}
			}
		}
		T *const dst = OutBankColumn<T>(out, out_slot) + out_row_base;
		const bool has_left_nulls = left_chunk->column_has_nulls(in_slot, left_chunk->count);
		if ((left_no_dict || !left_chunk->has_any_dictionary_on_slot(in_slot)) && !left_chunk->is_constant(in_slot))
		{
			const T *const src = InBankColumn<T>(*left_chunk, in_slot);
			if (!has_left_nulls)
			{
				if (auto *dst_vm = out.try_validity(out_slot))
					dst_vm->set_range_valid(out_row_base, batch_count);
				for (uint16_t b = 0; b < batch_count; ++b)
					dst[b] = src[left_row_indices[b]];
			}
			else
			{
				const auto *src_vm = left_chunk->try_validity(in_slot);
				auto &dst_vm = out.validity(out_slot);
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
			if (auto *dst_vm = out.try_validity(out_slot))
				dst_vm->set_range_valid(out_row_base, batch_count);
			for (uint16_t b = 0; b < batch_count; ++b)
				dst[b] = InBankValue<T>(*left_chunk, in_slot, left_row_indices[b]);
		}
		else
		{
			auto &dst_vm = out.validity(out_slot);
			for (uint16_t b = 0; b < batch_count; ++b)
			{
				const uint16_t r = left_row_indices[b];
				dst[b] = InBankValue<T>(*left_chunk, in_slot, r);
				dst_vm.set_row_null(static_cast<uint16_t>(out_row_base + b),
					left_chunk->is_null(in_slot, r));
			}
		}
	}
	else
	{
		T *const dst = OutBankColumn<T>(out, out_slot) + out_row_base;
		const TupleDataLayout *const rlay = desc.right_layout;
		const uint16_t rcidx = desc.right_col_idx;
		const uint16_t roff = desc.right_col->offset;
		const bool has_nulls = (rlay != nullptr && rlay->validity_width > 0 && rcidx != UINT16_MAX);
		auto *dst_vm = out.try_validity(out_slot);
		for (uint16_t b = 0; b < batch_count; ++b)
		{
			if (b + 16u < batch_count)
				__builtin_prefetch(right_rows[b + 16u], 0, 3);
			const uint8_t *const rrow = right_rows[b];
			const uint16_t out_r = static_cast<uint16_t>(out_row_base + b);
			if (rrow == nullptr || (has_nulls && TupleDataLayoutColumnIsNull(rlay, rrow, rcidx)))
			{
				dst[b] = T{};
				if (unlikely(dst_vm == nullptr))
					dst_vm = &out.validity(out_slot);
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
			out.uint8_col(desc.output_chunk_slot)[out_row_idx] = 0;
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
							out.string_col(desc.output_chunk_slot)[out_row_idx] = VecStringRef::MakeEmpty();
						}
						else
						{
							const VecStringRef src = left_chunk->get_string_ref(desc.input_chunk_slot, left_row_idx);
							const char *ptr = left_chunk->get_string_ptr(desc.input_chunk_slot, left_row_idx);
							out.string_col(desc.output_chunk_slot)[out_row_idx] =
								out.store_column_string_bytes(desc.output_chunk_slot, ptr, src.len);
						}
					}
					else
					{
						out.string_col(desc.output_chunk_slot)[out_row_idx] = VecStringRef::MakeEmpty();
						out.set_null(desc.output_chunk_slot, out_row_idx);
					}
				}
				else if (right_row == nullptr ||
					(desc.right_layout != nullptr && desc.right_col_idx != UINT16_MAX &&
					 TupleDataLayoutColumnIsNull(desc.right_layout, right_row, desc.right_col_idx)))
				{
					out.set_null(desc.output_chunk_slot, out_row_idx);
					out.string_col(desc.output_chunk_slot)[out_row_idx] = VecStringRef::MakeEmpty();
				}
				else
				{
					TdcStringRef ref;
					std::memcpy(&ref, right_row + desc.right_col->offset, sizeof(ref));
					const char *ptr = TdcStringRefDataPtr(ref,
						right_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(right_tdc)) : nullptr);
					if (ptr == nullptr && ref.len != 0)
						elog(ERROR, "pg_yaap: hash join output string missing backing storage");
					out.string_col(desc.output_chunk_slot)[out_row_idx] =
						out.store_column_string_bytes(desc.output_chunk_slot, ptr, ref.len);
					out.set_valid(desc.output_chunk_slot, out_row_idx);
				}
				break;
			default:
				elog(ERROR, "pg_yaap: unsupported storage_phys=%u in CopyResolvedJoinRow",
				     static_cast<unsigned>(desc.storage_phys));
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
		case yaap::core::CmpKind::LE: return l <= r;
		case yaap::core::CmpKind::LT: return l <  r;
		case yaap::core::CmpKind::EQ: return l == r;
		case yaap::core::CmpKind::GE: return l >= r;
		case yaap::core::CmpKind::GT: return l >  r;
		case yaap::core::CmpKind::NE: return l != r;
		default:                      return false;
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
				 bool has_residual_filter,
				 bool allow_simple_filter,
				 const yaap::core::ExprProgram *residual_filter_prog,
				 const HashJoinFilterInputDesc *filter_inputs,
				 uint16_t n_filter_inputs)
{
	if (state.initialized)
		return;
	state.initialized = true;
	state.output_column_count = output_column_count;
	state.build_row_layout = build_row_layout;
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

	const bool has_filters = has_residual_filter;
	state.join_mode = join_mode;
	state.needs_build_row = has_right_output || has_filters;

	if (has_none_output ||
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

	/* Try lowering residual filters (including 1-predicate simple filters) into JIT residual predicates */
	std::vector<YaapJoinResidualFilterABI> jit_residual_filters;
	std::vector<uint16_t> jit_filter_probe_slots;
	bool jit_filter_uses_dec = false;
	bool can_jit_residual_filter = false;
	if (has_filters && batch_mode_ok &&
		residual_filter_prog != nullptr && filter_inputs != nullptr &&
		n_filter_inputs > 0 && build_row_layout != nullptr)
	{
		const auto exprs = residual_filter_prog->ExprsView();
		const auto steps = residual_filter_prog->StepsView();
		const auto fbs = residual_filter_prog->FuncBindingsView();
		if (!exprs.empty() && exprs.size() <= 8)
		{
			bool ok_all = true;
			for (const auto &ed : exprs)
			{
				if (ed.n_steps != 1 || static_cast<size_t>(ed.first_step_idx) >= steps.size())
				{
					ok_all = false;
					break;
				}
				const auto &st = steps[ed.first_step_idx];
				if (st.kind != yaap::core::StepKind::CALL_SCALAR ||
					st.n_args != 2 || st.out.slot != ed.output_slot ||
					st.func_binding_idx >= fbs.size())
				{
					ok_all = false;
					break;
				}
				const auto &fb = fbs[st.func_binding_idx];
				if (fb.provider != yaap::core::FunctionProviderKind::NATIVE)
				{
					ok_all = false;
					break;
				}
				YaapJoinColKind jck = YAAP_JOIN_COL_INT64;
				bool is_dec_cmp = false;
				switch (fb.native_kernel_id)
				{
					case yaap::core::NativeKernelId::kCmpU8:  jck = YAAP_JOIN_COL_UINT8;   break;
					case yaap::core::NativeKernelId::kCmpI16: jck = YAAP_JOIN_COL_INT16;   break;
					case yaap::core::NativeKernelId::kCmpI32: jck = YAAP_JOIN_COL_INT32;   break;
					case yaap::core::NativeKernelId::kCmpU32: jck = YAAP_JOIN_COL_UINT32;  break;
					case yaap::core::NativeKernelId::kCmpI64: jck = YAAP_JOIN_COL_INT64;   break;
					case yaap::core::NativeKernelId::kCmpDec: jck = YAAP_JOIN_COL_INT64; is_dec_cmp = true; break;
					case yaap::core::NativeKernelId::kCmpF64: jck = YAAP_JOIN_COL_FLOAT64; break;
					default: ok_all = false; break;
				}
				if (!ok_all)
					break;
				const auto &bd = (st.bind_data.kind == yaap::core::BindDataKind::CMP) ? st.bind_data : fb.bind_data;
				if (bd.kind != yaap::core::BindDataKind::CMP)
				{
					ok_all = false;
					break;
				}
				yaap::core::CmpKind cmp = static_cast<yaap::core::CmpKind>(bd.sub_op);
				if (static_cast<uint8_t>(cmp) > static_cast<uint8_t>(yaap::core::CmpKind::GE))
				{
					ok_all = false;
					break;
				}
				const uint16_t s0 = st.inline_args[0].slot;
				const uint16_t s1 = st.inline_args[1].slot;
				if (s0 >= n_filter_inputs || s1 >= n_filter_inputs ||
					filter_inputs[s0].side == filter_inputs[s1].side)
				{
					ok_all = false;
					break;
				}
				const HashJoinFilterInputDesc &in0 = filter_inputs[s0];
				const HashJoinFilterInputDesc &in1 = filter_inputs[s1];
				if (in0.source_phys != in0.storage_phys || in1.source_phys != in1.storage_phys ||
					yaap::core::CanonicalBankType(in0.storage_phys) != yaap::core::CanonicalBankType(in1.storage_phys))
				{
					ok_all = false;
					break;
				}
				const auto bank = yaap::core::CanonicalBankType(in0.storage_phys);
				if (is_dec_cmp)
				{
					if (bank != yaap::core::PhysicalType::INT64 ||
						in0.numeric_scale != in1.numeric_scale)
					{
						ok_all = false;
						break;
					}
					jit_filter_uses_dec = true;
				}
				else if (in0.is_decimal() || in1.is_decimal() || in0.source_is_decimal() || in1.source_is_decimal())
				{
					ok_all = false;
					break;
				}

				const bool probe_on_0 = (in0.side == HashJoinOutputSide::LEFT);
				const HashJoinFilterInputDesc &p_in = probe_on_0 ? in0 : in1;
				const HashJoinFilterInputDesc &b_in = probe_on_0 ? in1 : in0;
				if (!probe_on_0)
				{
					switch (cmp)
					{
						case yaap::core::CmpKind::LT: cmp = yaap::core::CmpKind::GT; break;
						case yaap::core::CmpKind::LE: cmp = yaap::core::CmpKind::GE; break;
						case yaap::core::CmpKind::GT: cmp = yaap::core::CmpKind::LT; break;
						case yaap::core::CmpKind::GE: cmp = yaap::core::CmpKind::LE; break;
						default: break;
					}
				}
				if (p_in.input_chunk_slot >= kDataChunkMaxSlots)
				{
					ok_all = false;
					break;
				}
				uint16_t b_col_idx = UINT16_MAX;
				const TdcColumnDesc *b_col = FindRightColumnBySlotAndKind(
					build_row_layout, b_in.input_chunk_slot, b_in.source_phys, &b_col_idx);
				if (b_col == nullptr)
				{
					ok_all = false;
					break;
				}
				jit_filter_probe_slots.push_back(p_in.input_chunk_slot);
				YaapJoinResidualFilterABI rf{};
				rf.cmp_op = static_cast<uint8_t>(cmp);
				rf.col_kind = static_cast<uint8_t>(jck);
				rf.probe_col_idx = 0; /* Remapped below once key probe_slots are finalized */
				rf.build_col_idx = b_col_idx;
				rf.build_col_offset = b_col->offset;
				jit_residual_filters.push_back(rf);
			}
			can_jit_residual_filter = ok_all && !jit_residual_filters.empty();
		}
	}

	if (has_filters && !allow_simple_filter && !can_jit_residual_filter)
		return;

	const bool cpp_filter_ok = (!has_filters || allow_simple_filter);
	if (cpp_filter_ok && probe_layout->column_count == 1)
	{
		const TdcColumnDesc &probe_col = probe_layout->columns[0];
		const TdcColumnDesc &build_col = build_key_layout->columns[0];
		if (probe_col.kind != build_col.kind || probe_col.width != build_col.width)
			return;
		if (probe_col.src_col_idx >= kDataChunkMaxSlots)
			return;
		if (probe_col.kind == TdcColumnKind::INT32 || probe_col.kind == TdcColumnKind::INT64)
		{
			state.fast_key_kind = (probe_col.kind == TdcColumnKind::INT32) ? 1 : 2;
			state.probe_key_is_int32 = (probe_col.kind == TdcColumnKind::INT32);
			state.probe_chunk_slot = probe_col.src_col_idx;
			state.build_key_offset = build_col.offset;
			state.build_key_layout = build_key_layout;
			state.fast_inner_enabled = !has_filters && (join_mode == HashJoinMatchMode::INNER);
			state.fast_batch_enabled = batch_mode_ok;
		}
	}
	else if (cpp_filter_ok && probe_layout->column_count == 2 && batch_mode_ok)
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
			state.probe_chunk_slot = p0.src_col_idx;
			state.probe_chunk_slot2 = p1.src_col_idx;
			state.build_key_offset = b0.offset;
			state.build_key_offset2 = b1.offset;
			state.build_key_layout = build_key_layout;
			state.fast_batch_enabled = true;
		}
	}

	/* Always populate PIC JIT descriptors for all eligible 1..16-col fixed-width
	 * joins so non-perfect-hash tables upgrade seamlessly to 4x-ILP 3-stage PIC JIT
	 * after warmup (while preserving C++ fast_key_kind 1/2/3 for warmup & perfect_hash). */
	if (batch_mode_ok && (!has_filters || can_jit_residual_filter) &&
	    probe_layout->column_count >= 1u &&
	    probe_layout->column_count <= 16)
	{
		bool all_supported = true;
		std::vector<YaapJoinKeyColABI> keys;
		std::vector<uint16_t> probe_slots;
		keys.reserve(probe_layout->column_count);
		auto map_probe_slot = [&](uint16_t chunk_slot) -> uint16_t {
			for (uint16_t s = 0; s < probe_slots.size(); ++s)
			{
				if (probe_slots[s] == chunk_slot)
					return s;
			}
			const uint16_t idx = static_cast<uint16_t>(probe_slots.size());
			probe_slots.push_back(chunk_slot);
			return idx;
		};
		for (uint16_t k = 0; k < probe_layout->column_count; ++k)
		{
			const TdcColumnDesc &pc = probe_layout->columns[k];
			const TdcColumnDesc &bc = build_key_layout->columns[k];
			if (pc.kind != bc.kind || pc.width != bc.width || pc.src_col_idx >= kDataChunkMaxSlots)
			{
				all_supported = false;
				break;
			}
			if (pc.kind != TdcColumnKind::UINT8 &&
			    pc.kind != TdcColumnKind::INT16 &&
			    pc.kind != TdcColumnKind::INT32 &&
			    pc.kind != TdcColumnKind::UINT32 &&
			    pc.kind != TdcColumnKind::INT64 &&
			    pc.kind != TdcColumnKind::FLOAT64)
			{
				all_supported = false;
				break;
			}
			YaapJoinKeyColABI jk{};
			jk.col_kind = static_cast<uint8_t>(pc.kind);
			jk.probe_col_idx = map_probe_slot(pc.src_col_idx);
			jk.build_key_col_idx = k;
			jk.build_key_offset = bc.offset;
			keys.push_back(jk);
		}
		if (all_supported && can_jit_residual_filter)
		{
			for (size_t f = 0; f < jit_residual_filters.size(); ++f)
				jit_residual_filters[f].probe_col_idx = map_probe_slot(jit_filter_probe_slots[f]);
			if (probe_slots.size() > 16)
				all_supported = false;
		}
		if (all_supported && !keys.empty())
		{
			if (state.fast_key_kind == 0)
				state.fast_key_kind = 4;
			state.build_key_layout = build_key_layout;
			state.jit_filter_uses_decimal = can_jit_residual_filter && jit_filter_uses_dec;
			state.jit_keys = std::move(keys);
			if (can_jit_residual_filter)
				state.jit_filters = std::move(jit_residual_filters);
			state.jit_probe_slots = std::move(probe_slots);
			state.fast_batch_enabled = true;
		}
	}
}

static constexpr uint16_t kMaxJoinRightGatherJitCols = 32;

struct LocalJoinRightGatherJitSlot {
	uint64_t                            epoch = 0;
	const HashJoinResolvedOutputColumn *resolved_ptr = nullptr;
	uint16_t                            output_col_count = 0;
	uint16_t                            num_right_cols = 0;
	uint16_t                            num_str_cols = 0;
	uint64_t                            sig_hash = 0;
	uint64_t                            observed_rows = 0;
	bool                                eligible = false;
	bool                                compile_failed = false;
	YaapCompiledJoinRightGatherFn       gather_fn = nullptr;
	uint16_t                            out_slots[kMaxJoinRightGatherJitCols]{};
	yaap::core::PhysicalType            out_phys[kMaxJoinRightGatherJitCols]{};
	uint16_t                            str_out_slots[kMaxJoinRightGatherJitCols]{};
	uint32_t                            str_right_offsets[kMaxJoinRightGatherJitCols]{};
	uint8_t                             str_has_null_bit[kMaxJoinRightGatherJitCols]{};
	uint8_t                             str_null_bit_mask[kMaxJoinRightGatherJitCols]{};
	uint32_t                            str_null_byte_off[kMaxJoinRightGatherJitCols]{};
	YaapJoinRightGatherColABI           cols[kMaxJoinRightGatherJitCols]{};
};

static uint64_t
ComputeJoinRightGatherFastSig(const HashJoinResolvedOutputColumn *resolved_columns,
                              uint16_t output_column_count) noexcept
{
	uint64_t h = 14695981039346656037ULL;
	h ^= output_column_count;
	h *= 1099511628211ULL;
	for (uint16_t i = 0; i < output_column_count; ++i)
	{
		const HashJoinResolvedOutputColumn &d = resolved_columns[i];
		if (!d.is_valid() || d.side != HashJoinOutputSide::RIGHT)
			continue;
		const uint32_t roff = (d.right_col != nullptr) ? d.right_col->offset : UINT32_MAX;
		const uint32_t vw = (d.right_layout != nullptr) ? d.right_layout->validity_width : 0u;
		const uint32_t voff = (vw > 0) ? TupleDataLayoutValidityOffset(d.right_layout) : 0u;
		const uint64_t packed =
			static_cast<uint64_t>(d.output_chunk_slot) |
			(static_cast<uint64_t>(d.storage_phys) << 16) |
			(static_cast<uint64_t>(d.right_col_idx) << 24) |
			(static_cast<uint64_t>(roff) << 40);
		h ^= packed ^ (static_cast<uint64_t>(voff) << 8);
		h *= 1099511628211ULL;
	}
	return h;
}

static bool
BuildJoinRightGatherJitPlan(const HashJoinResolvedOutputColumn *resolved_columns,
                            uint16_t output_column_count,
                            LocalJoinRightGatherJitSlot &slot) noexcept
{
	slot.num_right_cols = 0;
	slot.num_str_cols = 0;
	for (uint16_t i = 0; i < output_column_count; ++i)
	{
		const HashJoinResolvedOutputColumn &d = resolved_columns[i];
		if (!d.is_valid() || d.side != HashJoinOutputSide::RIGHT)
			continue;
		if (d.right_col == nullptr || slot.num_right_cols >= kMaxJoinRightGatherJitCols)
			return false;

		const yaap::core::PhysicalType bank = yaap::core::CanonicalBankType(d.storage_phys);
		YaapTdcColKind ck = YAAP_TDC_COL_INT64;
		switch (bank)
		{
			case yaap::core::PhysicalType::INT8:    ck = YAAP_TDC_COL_UINT8;      break;
			case yaap::core::PhysicalType::INT16:   ck = YAAP_TDC_COL_INT16;      break;
			case yaap::core::PhysicalType::INT32:   ck = YAAP_TDC_COL_INT32;      break;
			case yaap::core::PhysicalType::UINT32:  ck = YAAP_TDC_COL_UINT32;     break;
			case yaap::core::PhysicalType::INT64:   ck = YAAP_TDC_COL_INT64;      break;
			case yaap::core::PhysicalType::INT128:  ck = YAAP_TDC_COL_INT128;     break;
			case yaap::core::PhysicalType::FLOAT32: ck = YAAP_TDC_COL_FLOAT32;    break;
			case yaap::core::PhysicalType::FLOAT64: ck = YAAP_TDC_COL_FLOAT64;    break;
			case yaap::core::PhysicalType::STRING:  ck = YAAP_TDC_COL_STRING_REF; break;
			default: return false;
		}
		if (d.right_col->kind != static_cast<TdcColumnKind>(ck))
			return false;

		const uint16_t r_idx = slot.num_right_cols++;
		const bool has_null = (d.right_layout != nullptr &&
							   d.right_layout->validity_width > 0 &&
							   d.right_col_idx != UINT16_MAX);
		const uint32_t null_byte_off = has_null
			? (TupleDataLayoutValidityOffset(d.right_layout) + (d.right_col_idx >> 3))
			: 0u;
		const uint8_t null_bit_mask = has_null
			? static_cast<uint8_t>(1u << (d.right_col_idx & 7u))
			: 0u;

		slot.out_slots[r_idx] = d.output_chunk_slot;
		slot.out_phys[r_idx] = bank;
		YaapJoinRightGatherColABI &gc = slot.cols[r_idx];
		gc.col_kind = static_cast<uint8_t>(ck);
		gc.has_null_bit = has_null ? 1u : 0u;
		gc.null_bit_mask = null_bit_mask;
		gc._pad = 0;
		gc.out_col_idx = r_idx;
		gc._pad2 = 0;
		gc.right_offset = d.right_col->offset;
		gc.null_byte_off = null_byte_off;

		if (ck == YAAP_TDC_COL_STRING_REF)
		{
			const uint16_t s_idx = slot.num_str_cols++;
			slot.str_out_slots[s_idx] = d.output_chunk_slot;
			slot.str_right_offsets[s_idx] = d.right_col->offset;
			slot.str_has_null_bit[s_idx] = has_null ? 1u : 0u;
			slot.str_null_bit_mask[s_idx] = null_bit_mask;
			slot.str_null_byte_off[s_idx] = null_byte_off;
		}
	}
	return slot.num_right_cols > 0;
}

static LocalJoinRightGatherJitSlot *
ResolveJoinRightGatherJitSlot(const HashJoinResolvedOutputColumn *resolved_columns,
                              uint16_t output_column_count,
                              uint16_t batch_rows) noexcept
{
	if (resolved_columns == nullptr || output_column_count == 0)
		return nullptr;

	static constexpr uint32_t kCacheSlots = 32;
	static LocalJoinRightGatherJitSlot cache[kCacheSlots]{};

	const uint64_t cur_epoch = pg_yaap_jit_kernel_cache_epoch();
	const uintptr_t raw = reinterpret_cast<uintptr_t>(resolved_columns);
	const uint32_t idx0 = static_cast<uint32_t>((raw >> 5) ^ (raw >> 13)) & (kCacheSlots - 1u);
	const uint32_t idx1 = (idx0 + 1u) & (kCacheSlots - 1u);
	const uint64_t sig = ComputeJoinRightGatherFastSig(resolved_columns, output_column_count);

	auto matches = [&](const LocalJoinRightGatherJitSlot &s) noexcept {
		return s.epoch == cur_epoch &&
			   s.resolved_ptr == resolved_columns &&
			   s.output_col_count == output_column_count &&
			   s.sig_hash == sig;
	};

	LocalJoinRightGatherJitSlot *slot = nullptr;
	if (matches(cache[idx0]))
		slot = &cache[idx0];
	else if (matches(cache[idx1]))
		slot = &cache[idx1];
	else
	{
		slot = (cache[idx0].epoch != cur_epoch || cache[idx0].observed_rows <= cache[idx1].observed_rows)
			? &cache[idx0] : &cache[idx1];
		*slot = LocalJoinRightGatherJitSlot{};
		slot->epoch = cur_epoch;
		slot->resolved_ptr = resolved_columns;
		slot->output_col_count = output_column_count;
		slot->sig_hash = sig;
		slot->eligible = BuildJoinRightGatherJitPlan(resolved_columns, output_column_count, *slot);
	}

	if (!slot->eligible || slot->compile_failed)
		return nullptr;

	slot->observed_rows += batch_rows;
	if (slot->gather_fn == nullptr)
	{
		const uint32_t equiv_chunks = static_cast<uint32_t>(
			(slot->observed_rows + PIPELINE_DEFAULT_CHUNK_SIZE - 1u) / PIPELINE_DEFAULT_CHUNK_SIZE);
		const bool should_compile = pg_yaap_jit_should_compile_adaptive(equiv_chunks);

		YaapJoinRightGatherJitRequest req{};
		req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		req.num_cols = slot->num_right_cols;
		req.cols = slot->cols;

		if (!pg_yaap_get_or_compile_join_right_gather_kernel(
				&req, !should_compile, &slot->gather_fn) ||
			slot->gather_fn == nullptr)
		{
			if (should_compile)
				slot->compile_failed = true;
			return nullptr;
		}
	}
	return slot;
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
	const bool left_no_dict = (left_chunk == nullptr) || !left_chunk->has_any_dictionary();
	const bool check_out_encoded = (out_row_base > 0) && (out.has_any_dictionary() || out.has_any_constant());

	LocalJoinRightGatherJitSlot *jit_right_slot =
		(right_rows != nullptr && pg_yaap_jit_is_enabled())
			? ResolveJoinRightGatherJitSlot(resolved_columns, output_column_count, batch_count)
			: nullptr;
	const bool use_jit_right_gather =
		(jit_right_slot != nullptr && jit_right_slot->gather_fn != nullptr);

	using yaap::core::PhysicalType;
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
		if (!desc.is_valid())
		{
			out.validity(desc.output_chunk_slot).set_range_null(out_row_base, batch_count);
			continue;
		}
		if (use_jit_right_gather && desc.side == HashJoinOutputSide::RIGHT)
			continue;
		if (desc.side == HashJoinOutputSide::MARK)
		{
			std::memset(out.uint8_col(desc.output_chunk_slot) + out_row_base, 0, batch_count);
			out.validity(desc.output_chunk_slot).set_range_null(out_row_base, batch_count);
			continue;
		}
		const PhysicalType bank_phys = yaap::core::CanonicalBankType(desc.storage_phys);
		switch (bank_phys)
		{
			case PhysicalType::INT8:
				CopyBatchScalarCol<uint8_t>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, bank_phys, out, out_row_base, batch_count);
				break;
			case PhysicalType::INT16:
				CopyBatchScalarCol<int16_t>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, bank_phys, out, out_row_base, batch_count);
				break;
			case PhysicalType::INT32:
				CopyBatchScalarCol<int32_t>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, bank_phys, out, out_row_base, batch_count);
				break;
			case PhysicalType::UINT32:
				CopyBatchScalarCol<uint32_t>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, bank_phys, out, out_row_base, batch_count);
				break;
			case PhysicalType::INT64:
				CopyBatchScalarCol<int64_t>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, bank_phys, out, out_row_base, batch_count);
				break;
			case PhysicalType::INT128:
				CopyBatchScalarCol<NumericWideInt>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, bank_phys, out, out_row_base, batch_count);
				break;
			case PhysicalType::FLOAT32:
				CopyBatchScalarCol<float>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, bank_phys, out, out_row_base, batch_count);
				break;
			case PhysicalType::FLOAT64:
				CopyBatchScalarCol<double>(left_chunk, left_no_dict, left_row_indices,
					right_rows, desc, bank_phys, out, out_row_base, batch_count);
				break;
			case PhysicalType::STRING:
			{
				const uint16_t out_slot = desc.output_chunk_slot;
				if (desc.side == HashJoinOutputSide::LEFT)
				{
					if (left_chunk == nullptr)
					{
						VecStringRef *const dst = out.string_col(out_slot) + out_row_base;
						std::memset(dst, 0, batch_count * sizeof(VecStringRef));
						out.validity(out_slot).set_range_null(out_row_base, batch_count);
						break;
					}
					const uint16_t in_slot = desc.input_chunk_slot;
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
						const auto *src_cv = left_chunk->try_col(in_slot);
						const uint16_t dsize = src_cv != nullptr ? src_cv->dict_size() : 0;
						if (dsize > 0 && dsize <= 256 && dsize * 4u <= batch_count)
						{
							const VecStringRef *src_vals = src_cv->TryPayloadData<VecStringRef>();
							const uint16_t *src_idx = src_cv->dict_indices();
							if (src_vals != nullptr && src_idx != nullptr)
							{
								const auto *src_vm = src_cv->try_validity();
								if (src_vm != nullptr && !src_vm->all_valid)
									out.validity(out_slot).copy_from(*src_vm, dsize);
								else
									out.col(out_slot).ResetValidityAllValid();
								VecStringRef *const dst_vals = out.string_col(out_slot);
								for (uint16_t d = 0; d < dsize; ++d)
								{
									const bool is_n = (src_vm != nullptr && src_vm->row_is_null(d));
									if (is_n)
									{
										dst_vals[d] = VecStringRef::MakeEmpty();
										continue;
									}
									const VecStringRef &ref = src_vals[d];
									if (ref.len == 0)
										dst_vals[d] = VecStringRef::MakeEmpty();
									else if (ref.is_inline())
										dst_vals[d] = ref;
									else
									{
										const char *ptr = ref.data();
										if (ptr == nullptr)
											elog(ERROR, "pg_yaap: hash join dict string missing backing storage");
										dst_vals[d] = out.store_column_string_bytes(out_slot, ptr, ref.len);
									}
								}
								uint16_t dst_idx[PIPELINE_DEFAULT_CHUNK_SIZE];
								for (uint16_t b = 0; b < batch_count; ++b)
									dst_idx[b] = src_idx[left_row_indices[b]];
								out.set_string_dictionary(out_slot, out_slot, dst_idx, batch_count, dsize);
								break;
							}
						}
					}
					VecStringRef *const dst = out.string_col(out_slot) + out_row_base;
					const bool has_left_nulls = left_chunk->column_has_nulls(in_slot, left_chunk->count);
					const bool left_flat = (left_no_dict || !left_chunk->has_any_dictionary_on_slot(in_slot)) &&
						!left_chunk->is_constant(in_slot);
					if (!has_left_nulls)
					{
						if (auto *dst_vm = out.try_validity(out_slot))
							dst_vm->set_range_valid(out_row_base, batch_count);
					}
					const auto *src_vm = (has_left_nulls && left_flat)
						? left_chunk->try_validity(in_slot)
						: nullptr;
					auto *dst_vm = has_left_nulls ? &out.validity(out_slot) : nullptr;
					const VecStringRef *const src_col = left_flat ? left_chunk->try_string_col(in_slot) : nullptr;
					for (uint16_t b = 0; b < batch_count; ++b)
					{
						const uint16_t r = left_row_indices[b];
						if (has_left_nulls)
						{
							const bool is_n = left_flat
								? (src_vm != nullptr && src_vm->row_is_null(r))
								: left_chunk->is_null(in_slot, r);
							dst_vm->set_row_null(static_cast<uint16_t>(out_row_base + b), is_n);
							if (is_n)
							{
								dst[b] = VecStringRef::MakeEmpty();
								continue;
							}
						}
						const VecStringRef src = left_flat ? src_col[r] : left_chunk->get_string_ref(in_slot, r);
						dst[b] = src.is_inline()
							? src
							: out.store_column_string_bytes(out_slot, src.data(), src.len);
					}
				}
				else
				{
					VecStringRef *const dst = out.string_col(out_slot) + out_row_base;
					const TupleDataLayout *const rlay = desc.right_layout;
					const uint16_t rcidx = desc.right_col_idx;
					const uint16_t roff = desc.right_col->offset;
					const bool has_nulls = (rlay != nullptr && rlay->validity_width > 0 && rcidx != UINT16_MAX);
					auto *dst_vm = out.try_validity(out_slot);
					for (uint16_t b = 0; b < batch_count; ++b)
					{
						if (b + 16u < batch_count)
							__builtin_prefetch(right_rows[b + 16u], 0, 3);
						const uint8_t *const rrow = right_rows[b];
						const uint16_t out_r = static_cast<uint16_t>(out_row_base + b);
						if (rrow == nullptr || (has_nulls && TupleDataLayoutColumnIsNull(rlay, rrow, rcidx)))
						{
							if (unlikely(dst_vm == nullptr))
								dst_vm = &out.validity(out_slot);
							dst_vm->set_null(out_r);
							dst[b] = VecStringRef::MakeEmpty();
						}
						else
						{
							TdcStringRef ref;
							std::memcpy(&ref, rrow + roff, sizeof(ref));
							if (ref.is_inline())
							{
								std::memcpy(&dst[b], &ref, sizeof(VecStringRef));
							}
							else
							{
								const TupleDataCollection *const rtdc =
									right_tdcs != nullptr ? right_tdcs[b] : nullptr;
								const char *ptr = TdcStringRefDataPtr(ref,
									rtdc != nullptr
										? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(rtdc))
										: nullptr);
								if (ptr == nullptr && ref.len != 0)
									elog(ERROR, "pg_yaap: hash join output string missing backing storage");
								dst[b] = out.store_column_string_bytes(out_slot, ptr, ref.len);
							}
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

	if (use_jit_right_gather)
	{
		YaapColumnSliceABI out_slices[kMaxJoinRightGatherJitCols]{};
		for (uint16_t c = 0; c < jit_right_slot->num_right_cols; ++c)
		{
			const uint16_t out_slot = jit_right_slot->out_slots[c];
			const yaap::core::PhysicalType bank = jit_right_slot->out_phys[c];
			auto &col_vec = out.ensure_column(out_slot, bank, 0);
			out_slices[c].data = static_cast<uint8_t *>(
				col_vec.EnsureWritableFlatBytes(bank, 0, false));
			auto &vm = col_vec.EnsureWritableValidity(0);
			if (out_row_base == 0)
				vm.set_all_valid();
			else
				vm.set_range_valid(out_row_base, batch_count);
			out_slices[c].validity_words = vm.words;
			out_slices[c].flags = YAAP_COL_SLICE_FLAG_FLAT;
			out_slices[c].phys_type = static_cast<uint16_t>(bank);
		}

		uint16_t ext_str_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
		const uint32_t ext_cnt = jit_right_slot->gather_fn(
			right_rows, out_slices, out_row_base, batch_count, ext_str_rows);

		if (ext_cnt > 0 && jit_right_slot->num_str_cols > 0)
		{
			for (uint32_t k = 0; k < ext_cnt; ++k)
			{
				const uint16_t b = ext_str_rows[k];
				const uint8_t *const rrow = right_rows[b];
				if (unlikely(rrow == nullptr))
					continue;
				const TupleDataCollection *const rtdc =
					right_tdcs != nullptr ? right_tdcs[b] : nullptr;
				const char *const heap_base = rtdc != nullptr
					? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(rtdc))
					: nullptr;
				const uint16_t out_r = static_cast<uint16_t>(out_row_base + b);

				for (uint16_t sc = 0; sc < jit_right_slot->num_str_cols; ++sc)
				{
					if (jit_right_slot->str_has_null_bit[sc] != 0 &&
						(rrow[jit_right_slot->str_null_byte_off[sc]] &
						 jit_right_slot->str_null_bit_mask[sc]) != 0)
						continue;
					TdcStringRef ref;
					std::memcpy(&ref, rrow + jit_right_slot->str_right_offsets[sc], sizeof(ref));
					if (ref.is_inline())
						continue;
					const char *ptr = TdcStringRefDataPtr(ref, heap_base);
					if (ptr == nullptr)
						elog(ERROR, "pg_yaap: hash join output string missing backing storage");
					const uint16_t out_slot = jit_right_slot->str_out_slots[sc];
					out.string_col(out_slot)[out_r] =
						out.store_column_string_bytes(out_slot, ptr, ref.len);
				}
			}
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
                          const HashJoinSimpleBatchFilter *simple_filter,
                          bool perfect_hash,
                          int64_t perfect_min_key,
                          uint32_t perfect_range,
                          bool perfect_has_duplicates,
                          HashJoinRawMatchSink *raw_sink)
{
	if (!state.fast_batch_enabled)
		return false;

	const HashJoinMatchMode join_mode = state.join_mode;
	const bool build_semi_or_anti =
		(join_mode == HashJoinMatchMode::BUILD_SEMI || join_mode == HashJoinMatchMode::BUILD_ANTI);
	const bool track_build_matches =
		(join_mode == HashJoinMatchMode::RIGHT || build_semi_or_anti);

	const bool build_has_validity_early =
		(state.build_key_layout != nullptr && state.build_key_layout->validity_width > 0);
	const bool build_row_has_validity_early =
		(!state.jit_filters.empty() && state.build_row_layout != nullptr &&
		 state.build_row_layout->validity_width > 0);
	YaapColumnSliceABI jit_probe_slices[16];
	bool jit_slices_ready = false;
	const bool want_jit_probe =
		(!perfect_hash || (state.fast_key_kind != 1 && state.fast_key_kind != 2)) &&
		!state.jit_keys.empty();
	if (want_jit_probe)
	{
		const uint64_t cur_epoch = pg_yaap_jit_kernel_cache_epoch();
		if (state.jit_epoch != cur_epoch)
		{
			state.jit_epoch = cur_epoch;
			state.jit_hash_batch_fn = nullptr;
			state.jit_match_key_fn = nullptr;
			state.jit_probe_batch_fn = nullptr;
			state.jit_compile_failed = false;
		}
		bool can_try_jit = pg_yaap_jit_is_enabled() &&
			!state.jit_compile_failed &&
			state.jit_probe_slots.size() <= 16 &&
			!(state.jit_filter_uses_decimal && yaap::core::decimal_special::Seen());
		if (can_try_jit)
		{
			++state.jit_observed_chunks;
			if (state.jit_hash_batch_fn == nullptr || state.jit_match_key_fn == nullptr)
			{
				uint8_t pmode = YAAP_JOIN_PROBE_MODE_INNER;
				if (join_mode == HashJoinMatchMode::SEMI)
					pmode = YAAP_JOIN_PROBE_MODE_SEMI;
				else if (join_mode == HashJoinMatchMode::LEFT)
					pmode = YAAP_JOIN_PROBE_MODE_LEFT;
				else if (build_semi_or_anti)
					pmode = YAAP_JOIN_PROBE_MODE_BUILD_SEMI;

				const bool should_compile = pg_yaap_jit_should_compile_adaptive(state.jit_observed_chunks);
				YaapJoinProbeJitRequest jreq{};
				jreq.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
				jreq.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
				jreq.build_key_has_validity = build_has_validity_early ? 1u : 0u;
				jreq.build_row_has_validity = build_row_has_validity_early ? 1u : 0u;
				jreq.probe_mode = pmode;
				jreq.build_key_validity_offset = build_has_validity_early
					? TupleDataLayoutValidityOffset(state.build_key_layout) : 0u;
				jreq.build_row_validity_offset = build_row_has_validity_early
					? TupleDataLayoutValidityOffset(state.build_row_layout) : 0u;
				jreq.num_keys = static_cast<uint16_t>(state.jit_keys.size());
				jreq.num_filters = static_cast<uint16_t>(state.jit_filters.size());
				jreq.num_probe_cols = static_cast<uint16_t>(state.jit_probe_slots.size());
				jreq.keys = state.jit_keys.data();
				jreq.filters = state.jit_filters.empty() ? nullptr : state.jit_filters.data();
				if (!pg_yaap_get_or_compile_join_probe_kernel(
						&jreq, !should_compile, &state.jit_hash_batch_fn, &state.jit_match_key_fn,
						nullptr, &state.jit_probe_batch_fn))
				{
					if (should_compile)
						state.jit_compile_failed = true;
					can_try_jit = false;
				}
			}
			if (can_try_jit && state.jit_hash_batch_fn != nullptr && state.jit_match_key_fn != nullptr)
			{
				bool dec_special_col = false;
				for (size_t s = 0; s < state.jit_probe_slots.size(); ++s)
				{
					jit_probe_slices[s] = yaap::core::jit::BindReadColumnSlice(in, state.jit_probe_slots[s]);
					if (state.jit_filter_uses_decimal &&
						(jit_probe_slices[s].flags & YAAP_COL_SLICE_FLAG_DEC_MAY_SPECIAL) != 0)
					{
						dec_special_col = true;
						break;
					}
				}
				jit_slices_ready = !dec_special_col;
			}
		}
		if (!jit_slices_ready && state.fast_key_kind == 4)
			return false;
	}
	else if (state.fast_key_kind == 4)
	{
		return false;
	}

	const bool use_simple_filter = (simple_filter != nullptr && simple_filter->active);
	const bool need_row_ptr = state.needs_build_row || use_simple_filter || (raw_sink != nullptr);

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

	const uint16_t out_cap = (raw_sink != nullptr)
		? raw_sink->capacity
		: static_cast<uint16_t>(PIPELINE_DEFAULT_CHUNK_SIZE);
	auto cur_out_count = [&]() noexcept -> uint16_t {
		return (raw_sink != nullptr) ? raw_sink->count : out.count;
	};

	uint16_t staged_probe[PIPELINE_DEFAULT_CHUNK_SIZE];
	const uint8_t *staged_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
	const TupleDataCollection *staged_tdcs[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint16_t staged = 0;

	auto abort_probe = [&]() -> bool {
		staged = 0;
		if (raw_sink != nullptr)
			raw_sink->count = 0;
		else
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
		if (raw_sink != nullptr)
		{
			const uint16_t base = raw_sink->count;
			std::memcpy(raw_sink->probe_phys + base, staged_probe, staged * sizeof(uint16_t));
			if (raw_sink->right_rows != nullptr)
				std::memcpy(raw_sink->right_rows + base, staged_rows, staged * sizeof(const uint8_t *));
			if (raw_sink->right_tdcs != nullptr)
				std::memcpy(raw_sink->right_tdcs + base, staged_tdcs, staged * sizeof(const TupleDataCollection *));
			raw_sink->count = static_cast<uint16_t>(base + staged);
			staged = 0;
			return;
		}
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


	const bool flat_chunk = (state.fast_key_kind != 4) &&
		!in.has_any_dictionary_on_slot(state.probe_chunk_slot) &&
		!in.is_constant(state.probe_chunk_slot) &&
		(state.fast_key_kind != 3 ||
		 (!in.has_any_dictionary_on_slot(state.probe_chunk_slot2) &&
		  !in.is_constant(state.probe_chunk_slot2)));
	const bool no_sel = !in.has_selection;
	const auto *const probe_vm0 = flat_chunk
		? in.try_validity(state.probe_chunk_slot) : nullptr;
	const auto *const probe_vm1 = (flat_chunk && state.fast_key_kind == 3)
		? in.try_validity(state.probe_chunk_slot2) : nullptr;
	const int32_t *const probe_i32_0 =
		(flat_chunk && (state.fast_key_kind == 1 || state.fast_key_kind == 3))
			? in.try_int32_col(state.probe_chunk_slot) : nullptr;
	const int32_t *const probe_i32_1 =
		(flat_chunk && state.fast_key_kind == 3)
			? in.try_int32_col(state.probe_chunk_slot2) : nullptr;
	const int64_t *const probe_i64_0 =
		(flat_chunk && state.fast_key_kind == 2)
			? in.try_int64_col(state.probe_chunk_slot) : nullptr;

	if (perfect_hash && (state.fast_key_kind == 1 || state.fast_key_kind == 2))
	{
		if (cursor.have_build_cursor && cursor.probe_row_idx < in_logical)
		{
			const uint16_t phys = in.physical_row(cursor.probe_row_idx);
			uint32_t cur = cursor.build_row_idx;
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
				const TupleDataCollection *rtdc = nullptr;
				const uint8_t *rptr = nullptr;
				if (need_row_ptr)
				{
					TupleDataCollection *rt = nullptr;
					rptr = ResolveBatchRowCached(segment_tdcs, segment_caps,
						segment_count, batch_row_count, row_refs, cur, &rt);
					rtdc = rt;
				}
				if (use_simple_filter && !SimpleBatchFilterPasses(simple_filter, in, phys, rptr))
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
					if (cur_out_count() + staged >= out_cap)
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
			if (cur_out_count() + staged >= out_cap)
			{
				flush_staged();
				return true;
			}
		}

		static constexpr uint16_t kBatch = 64;
		uint16_t phys_arr[kBatch];
		bool in_range_arr[kBatch];
		uint32_t off_arr[kBatch];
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
				                             : in.sel_rows()[base_idx + i];
				phys_arr[i] = phys;
				const bool is_null = flat_chunk
					? (probe_vm0 != nullptr && probe_vm0->row_is_null(phys))
					: in.is_null(state.probe_chunk_slot, phys);
				if (is_null)
				{
					in_range_arr[i] = false;
					continue;
				}
				const int64_t pk0 = (state.fast_key_kind == 1)
					? static_cast<int64_t>(probe_i32_0 != nullptr ? probe_i32_0[phys]
					                                              : in.get_int32(state.probe_chunk_slot, phys))
					: (probe_i64_0 != nullptr ? probe_i64_0[phys]
					                          : in.get_int64(state.probe_chunk_slot, phys));
				const uint64_t off = static_cast<uint64_t>(pk0) - static_cast<uint64_t>(perfect_min_key);
				if (off < perfect_range)
				{
					in_range_arr[i] = true;
					off_arr[i] = static_cast<uint32_t>(off);
					__builtin_prefetch(&batch_heads[off], 0, 1);
				}
				else
				{
					in_range_arr[i] = false;
				}
			}

			for (uint16_t i = 0; i < n; ++i)
			{
				if (!in_range_arr[i])
				{
					head_arr[i] = UINT32_MAX;
					continue;
				}
				uint32_t cur;
				if (build_semi_or_anti)
				{
					pg_atomic_uint32 *const slot =
						const_cast<pg_atomic_uint32 *>(&batch_heads[off_arr[i]]);
					uint32_t old_head = pg_atomic_read_u32(slot);
					cur = old_head;
					while (cur != UINT32_MAX && is_build_matched(cur))
						cur = links[cur];
					if (cur != old_head)
						pg_atomic_compare_exchange_u32(slot, &old_head, cur);
				}
				else
				{
					cur = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&batch_heads[off_arr[i]]));
				}
				head_arr[i] = cur;
				if (cur != UINT32_MAX)
				{
					if (perfect_has_duplicates)
						__builtin_prefetch(&links[cur], 0, 1);
					if (need_row_ptr)
						__builtin_prefetch(&row_refs[cur], 0, 1);
				}
			}

			if (!perfect_has_duplicates)
			{
				for (uint16_t i = 0; i < n; ++i)
				{
					const uint32_t cur = head_arr[i];
					if (cur == UINT32_MAX || (build_semi_or_anti && is_build_matched(cur)))
					{
						if (join_mode == HashJoinMatchMode::LEFT)
						{
							staged_probe[staged] = phys_arr[i];
							staged_rows[staged] = nullptr;
							staged_tdcs[staged] = nullptr;
							++staged;
							if (cur_out_count() + staged >= out_cap)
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
					const TupleDataCollection *rtdc = nullptr;
					const uint8_t *rptr = nullptr;
					if (need_row_ptr)
					{
						TupleDataCollection *rt = nullptr;
						rptr = ResolveBatchRowCached(segment_tdcs, segment_caps,
							segment_count, batch_row_count, row_refs, cur, &rt);
						rtdc = rt;
					}
					if (use_simple_filter && !SimpleBatchFilterPasses(simple_filter, in, phys_arr[i], rptr))
					{
						if (join_mode == HashJoinMatchMode::LEFT)
						{
							staged_probe[staged] = phys_arr[i];
							staged_rows[staged] = nullptr;
							staged_tdcs[staged] = nullptr;
							++staged;
							if (cur_out_count() + staged >= out_cap)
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
					++matched_rows;
					mark_build_matched(cur);
					if (!build_semi_or_anti)
					{
						staged_probe[staged] = phys_arr[i];
						staged_rows[staged] = rptr;
						staged_tdcs[staged] = rtdc;
						++staged;
						if (cur_out_count() + staged >= out_cap)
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
			}
			else
			{
				for (uint16_t i = 0; i < n; ++i)
				{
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
							__builtin_prefetch(&links[next_cur], 0, 1);
						const TupleDataCollection *rtdc = nullptr;
						const uint8_t *rptr = nullptr;
						if (need_row_ptr)
						{
							TupleDataCollection *rt = nullptr;
							rptr = ResolveBatchRowCached(segment_tdcs, segment_caps,
								segment_count, batch_row_count, row_refs, cur, &rt);
							rtdc = rt;
						}
						if (use_simple_filter && !SimpleBatchFilterPasses(simple_filter, in, phys_arr[i], rptr))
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
							if (cur_out_count() + staged >= out_cap)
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
									cursor.probe_matched = true;
								}
								return true;
							}
						}
						if (join_mode == HashJoinMatchMode::SEMI)
							break;
						cur = next_cur;
					}
					if (join_mode == HashJoinMatchMode::LEFT && !matched_this_row)
					{
						staged_probe[staged] = phys_arr[i];
						staged_rows[staged] = nullptr;
						staged_tdcs[staged] = nullptr;
						++staged;
						if (cur_out_count() + staged >= out_cap)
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
			}
			cursor.probe_row_idx = static_cast<uint16_t>(base_idx + n);
		}
		flush_staged();
		if (cursor.probe_row_idx >= in_logical)
		{
			cursor.active_probe = false;
			cursor.current_input_drained = (cur_out_count() > 0);
			cursor.build_row_idx = UINT32_MAX;
			cursor.have_build_cursor = false;
			cursor.probe_salt = 0;
			cursor.probe_matched = false;
		}
		return true;
	}

	const bool jit_has_residual_filters = (state.fast_key_kind == 4 && !state.jit_filters.empty());
	auto key_matches = [&](const uint8_t *kptr, const uint8_t *rptr_for_jit, uint16_t probe_phys, int64_t pk0, int32_t pk1) -> bool {
		if (state.fast_key_kind == 4)
			return state.jit_match_key_fn(jit_probe_slices, probe_phys, kptr, rptr_for_jit) != 0;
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
		else if (state.fast_key_kind == 3)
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
				const TupleDataCollection *rtdc = nullptr;
				const uint8_t *rptr = nullptr;
				if (jit_has_residual_filters)
				{
					if (keys_same_as_rows) { rtdc = ktdc; rptr = kptr; }
					else
					{
						TupleDataCollection *rt = nullptr;
						rptr = ResolveBatchRowCached(segment_tdcs, segment_caps,
							segment_count, batch_row_count, row_refs, cur, &rt);
						rtdc = rt;
					}
				}
				if (key_matches(kptr, rptr, phys, pk0, pk1))
				{
					if (need_row_ptr && !jit_has_residual_filters)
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
						if (cur_out_count() + staged >= out_cap)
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
		if (cur_out_count() + staged >= out_cap)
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
	const bool can_use_fused_jit_probe =
		jit_slices_ready &&
		state.jit_probe_batch_fn != nullptr &&
		(!use_simple_filter || !state.jit_filters.empty());
	YaapJoinHashTableABI fused_ht{};
	if (can_use_fused_jit_probe)
	{
		static_assert(sizeof(pg_atomic_uint32) == sizeof(uint32_t), "pg_atomic_uint32 layout");
		static_assert(sizeof(HashJoinBatchRowRef) == sizeof(uint64_t), "HashJoinBatchRowRef layout");
		static_assert(offsetof(YaapJoinHashTableABI, row_refs_u64) == 80, "row_refs_u64 offset");
		static_assert(offsetof(YaapJoinHashTableABI, skip_matched_bitmap) == 88, "skip_matched_bitmap offset");
		fused_ht.bucket_offsets = bucket_offsets;
		fused_ht.bucket_masks = bucket_masks;
		fused_ht.batch_heads = reinterpret_cast<const uint32_t *>(batch_heads);
		fused_ht.salts = salts;
		fused_ht.links = links;
		fused_ht.key_refs_u64 = reinterpret_cast<const uint64_t *>(key_refs);
		fused_ht.segment_bases = reinterpret_cast<const uint8_t *const *>(segment_tdcs);
		fused_ht.partition_mask = partition_mask;
		fused_ht.partition_shift = static_cast<uint32_t>(build_partition_shift);
		fused_ht.partition_mask32 = build_partition_mask;
		fused_ht.batch_row_count = batch_row_count;
		fused_ht.segment_count = segment_count;
		fused_ht.row_refs_u64 = reinterpret_cast<const uint64_t *>(keys_same_as_rows ? key_refs : row_refs);
		fused_ht.skip_matched_bitmap = build_semi_or_anti
			? reinterpret_cast<const uint32_t *>(matched_bitmap) : nullptr;
	}
	bool fused_jit_active = can_use_fused_jit_probe;

	while (cursor.probe_row_idx < in_logical)
	{
		if (PipelineCancelRequested(ctx))
			return abort_probe();
		const uint16_t base_idx = cursor.probe_row_idx;
		const uint16_t n = std::min<uint16_t>(kBatch, static_cast<uint16_t>(in_logical - base_idx));

		if (fused_jit_active)
		{
			for (uint16_t i = 0; i < n; ++i)
				phys_arr[i] = no_sel ? static_cast<uint16_t>(base_idx + i) : in.sel_rows()[base_idx + i];
			const uint16_t room = build_semi_or_anti
				? static_cast<uint16_t>(PIPELINE_DEFAULT_CHUNK_SIZE)
				: static_cast<uint16_t>(out_cap - (cur_out_count() + staged));
			uint16_t match_probe[PIPELINE_DEFAULT_CHUNK_SIZE];
			uint32_t match_build[PIPELINE_DEFAULT_CHUNK_SIZE];
			uint16_t rows_consumed = 0;
			uint32_t resume_build_idx = UINT32_MAX;
			uint16_t resume_salt = 0;
			const int32_t nmatch = state.jit_probe_batch_fn(
				jit_probe_slices, phys_arr, n, &fused_ht, room,
				match_probe, match_build, &rows_consumed, &resume_build_idx, &resume_salt);
			if (nmatch >= 0)
			{
				if (build_semi_or_anti)
				{
					for (int32_t m = 0; m < nmatch; ++m)
					{
						++matched_rows;
						mark_build_matched(match_build[m]);
					}
					cursor.probe_row_idx = static_cast<uint16_t>(base_idx + rows_consumed);
					if (unlikely(resume_build_idx != UINT32_MAX && cursor.probe_row_idx < in_logical))
					{
						const uint16_t r_phys = in.physical_row(cursor.probe_row_idx);
						uint32_t cur = resume_build_idx;
						while (cur != UINT32_MAX)
						{
							if (PipelineCancelRequestedEvery(ctx, ++chain_checks, 1023u))
								return abort_probe();
							if (is_build_matched(cur))
							{
								cur = links[cur];
								continue;
							}
							const uint32_t next_cur = links[cur];
							if (salts[cur] == resume_salt)
							{
								TupleDataCollection *ktdc = nullptr;
								const uint8_t *kptr = ResolveBatchRowCached(segment_tdcs, segment_caps,
									segment_count, batch_row_count, key_refs, cur, &ktdc);
								const uint8_t *rptr = nullptr;
								if (!state.jit_filters.empty())
								{
									if (keys_same_as_rows) rptr = kptr;
									else
									{
										TupleDataCollection *rt = nullptr;
										rptr = ResolveBatchRowCached(segment_tdcs, segment_caps,
											segment_count, batch_row_count, row_refs, cur, &rt);
									}
								}
								if (state.jit_match_key_fn(jit_probe_slices, r_phys, kptr, rptr) != 0)
								{
									++matched_rows;
									mark_build_matched(cur);
								}
							}
							cur = next_cur;
						}
						++cursor.probe_row_idx;
					}
					if (batch_row_count > 0 && matched_build_rows_counter != nullptr &&
						pg_atomic_read_u32(matched_build_rows_counter) >= batch_row_count)
					{
						cursor.probe_row_idx = in_logical;
						break;
					}
					continue;
				}

				for (int32_t m = 0; m < nmatch; ++m)
				{
					const uint32_t bidx = match_build[m];
					if (bidx == UINT32_MAX)
					{
						staged_probe[staged] = match_probe[m];
						staged_rows[staged] = nullptr;
						staged_tdcs[staged] = nullptr;
						++staged;
						continue;
					}
					++matched_rows;
					mark_build_matched(bidx);
					const TupleDataCollection *rtdc = nullptr;
					const uint8_t *rptr = nullptr;
					if (need_row_ptr)
					{
						TupleDataCollection *rt = nullptr;
						const HashJoinBatchRowRef *ref_arr = keys_same_as_rows ? key_refs : row_refs;
						rptr = ResolveBatchRowCached(segment_tdcs, segment_caps,
							segment_count, batch_row_count, ref_arr, bidx, &rt);
						rtdc = rt;
					}
					staged_probe[staged] = match_probe[m];
					staged_rows[staged] = rptr;
					staged_tdcs[staged] = rtdc;
					++staged;
				}
				if (cur_out_count() + staged >= out_cap)
				{
					flush_staged();
					cursor.probe_row_idx = static_cast<uint16_t>(base_idx + rows_consumed);
					if (resume_build_idx == UINT32_MAX)
					{
						cursor.have_build_cursor = false;
						cursor.probe_matched = false;
						cursor.build_row_idx = UINT32_MAX;
					}
					else
					{
						cursor.have_build_cursor = true;
						cursor.probe_matched = true;
						cursor.build_row_idx = resume_build_idx;
						cursor.probe_salt = resume_salt;
					}
					return true;
				}
				cursor.probe_row_idx = static_cast<uint16_t>(base_idx + rows_consumed);
				continue;
			}
			if (nmatch == YAAP_JOIN_PROBE_ERR_PARTITION)
				elog(ERROR, "pg_yaap: probe row belongs to a partition outside the resident hash batch");
			if (nmatch == YAAP_JOIN_PROBE_ERR_BOUNDS)
				elog(ERROR, "pg_yaap: batch hash join row reference out of bounds");
			/* YAAP_JOIN_PROBE_FALLBACK (non-dense / nullable chunk): fall through cleanly */
			fused_jit_active = false;
		}

		if (state.fast_key_kind == 4)
		{
			uint64_t hash_arr[kBatch];
			uint8_t valid_u8[kBatch];
			for (uint16_t i = 0; i < n; ++i)
				phys_arr[i] = no_sel ? static_cast<uint16_t>(base_idx + i) : in.sel_rows()[base_idx + i];
			state.jit_hash_batch_fn(jit_probe_slices, phys_arr, n, hash_arr, valid_u8);
			for (uint16_t i = 0; i < n; ++i)
			{
				valid_arr[i] = (valid_u8[i] != 0);
				if (!valid_arr[i])
					continue;
				const uint64_t hash = hash_arr[i];
				const uint32_t part = static_cast<uint32_t>(hash >> build_partition_shift) & build_partition_mask;
				if (unlikely(((partition_mask >> part) & 1u) == 0))
					elog(ERROR, "pg_yaap: probe row belongs to a partition outside the resident hash batch");
				const uint32_t bkt = bucket_offsets[part] + (static_cast<uint32_t>(hash) & bucket_masks[part]);
				bucket_arr[i] = bkt;
				salt_arr[i] = HashJoinSalt(hash);
				__builtin_prefetch(&batch_heads[bkt], 0, 1);
			}
		}
		else
		for (uint16_t i = 0; i < n; ++i)
		{
			const uint16_t phys = no_sel ? static_cast<uint16_t>(base_idx + i)
			                             : in.sel_rows()[base_idx + i];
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
					if (cur_out_count() + staged >= out_cap)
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
					const TupleDataCollection *rtdc = nullptr;
					const uint8_t *rptr = nullptr;
					if (jit_has_residual_filters)
					{
						if (keys_same_as_rows) { rtdc = ktdc; rptr = kptr; }
						else
						{
							TupleDataCollection *rt = nullptr;
							rptr = ResolveBatchRowCached(segment_tdcs, segment_caps,
								segment_count, batch_row_count, row_refs, cur, &rt);
							rtdc = rt;
						}
					}
					if (key_matches(kptr, rptr, phys_arr[i], pk0, pk1))
					{
						if (need_row_ptr && !jit_has_residual_filters)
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
							if (cur_out_count() + staged >= out_cap)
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
				if (cur_out_count() + staged >= out_cap)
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
		cursor.current_input_drained = (cur_out_count() > 0);
		cursor.build_row_idx = UINT32_MAX;
		cursor.have_build_cursor = false;
		cursor.probe_salt = 0;
		cursor.probe_matched = false;
	}
	return true;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
