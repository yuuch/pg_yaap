#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"
#include "common/exec_host_ops.hpp"
#include "operators/join/exec_range_join.hpp"
#include "common/trace_probe.hpp"

#include "common/exec_runtime_config.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <memory>

#include "common/dsa_allocation.hpp"
#include "common/memory.hpp"
#include "expression/expr_executor.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "operators/join/exec_hash_join_fast_probe.hpp"
#include "row_store/prefix_sort.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "runtime/cancel.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/pipeline_expr_eval.hpp"
#include "runtime/runtime_dsm.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

static constexpr uint32_t kInitialRangeJoinRows = 4096;

static uint32_t
EffectiveWorkerCount(const ExecCtx &ctx)
{
	if (ctx.control != nullptr && ctx.control->num_workers > 0)
		return ExecutionWorkerCount(ctx);
	return static_cast<uint32_t>(std::max(1, pg_yaap::GetExecRuntimeConfig().parallel_max_workers));
}

static RangeJoinSharedPayload *
ResolvePayload(YaapShmemArea *dsa, YaapShmemPtr payload_dp)
{
	if (!ShmemPtrIsValid(payload_dp))
		return nullptr;
	return static_cast<RangeJoinSharedPayload *>(YaapShmemGetAddress(dsa, payload_dp));
}

static TupleDataCollection *
ResolveTdc(YaapShmemArea *dsa, YaapShmemPtr tdc_dp)
{
	if (!ShmemPtrIsValid(tdc_dp))
		return nullptr;
	return static_cast<TupleDataCollection *>(YaapShmemGetAddress(dsa, tdc_dp));
}

static RangeJoinLocalBuildRegistryEntry *
ResolveLocalBuildRegistry(YaapShmemArea *dsa, RangeJoinSharedPayload *payload)
{
	if (payload == nullptr || !ShmemPtrIsValid(payload->local_build_registry_dp))
		return nullptr;
	return static_cast<RangeJoinLocalBuildRegistryEntry *>(
		YaapShmemGetAddress(dsa, payload->local_build_registry_dp));
}

static void
FreeDsaPointerIfValid(YaapShmemArea *dsa, YaapShmemPtr *dp)
{
	if (dp != nullptr && ShmemPtrIsValid(*dp))
	{
		([&]() {
			YaapShmemFree(dsa, *dp);
		})();
		*dp = kInvalidShmemPtr;
	}
}

static inline bool
RangeJoinPredIsAsc(RangeJoinCmpOp op) noexcept
{
	return op == RangeJoinCmpOp::GT || op == RangeJoinCmpOp::GE;
}

static inline bool
RangeJoinPredIsStrict(RangeJoinCmpOp op) noexcept
{
	return op == RangeJoinCmpOp::GT || op == RangeJoinCmpOp::LT;
}

static inline SortKeyDesc
MakeSortKeyForPred(const RangeJoinPredDesc &pred) noexcept
{
	SortKeyDesc sk{};
	sk.collation_oid = pred.collation_oid;
	sk.col_idx = pred.build_col_idx;
	sk.asc = RangeJoinPredIsAsc(pred.cmp_op);
	sk.nulls_first = false;
	return sk;
}

static inline void
CopyBuildRow(const TupleDataLayout *layout,
             const TupleDataCollection *src_tdc,
             const uint8_t *src_row,
             TupleDataCollection *dst_tdc,
             uint8_t *dst_row)
{
	CopyRowWithHeap(layout, src_tdc, src_row, dst_tdc, dst_row, "range join build-row copy");
}

static YaapShmemPtr
AllocateChargedRangeJoinTdc(ExecCtx &ctx,
                            uint32_t row_capacity,
                            uint32_t row_width,
                            uint32_t heap_capacity,
                            const char *what,
                            uint64_t &out_charged_bytes)
{
	const size_t alloc_bytes = TupleDataCollectionCheckedAllocSize(
		row_capacity, row_width, heap_capacity);
	if (alloc_bytes > kYaapMaxSafeDsaSingleAllocBytes)
		YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: %s exceeds maximum single DSA allocation (%zu > %zu)",
		                what, alloc_bytes, kYaapMaxSafeDsaSingleAllocBytes);
	RuntimeAcquireExternalBytes(ctx, alloc_bytes, what);
	YaapShmemPtr dp = kInvalidShmemPtr;
	RunWithErrorCleanup(
		[&]() {
		dp = YaapDsaAllocateZero(ctx.dsa, alloc_bytes);
			},
		[&]() {
		RuntimeReleaseExternalBytes(ctx, alloc_bytes);
			});
	out_charged_bytes = alloc_bytes;
	return dp;
}

static YaapShmemPtr
AllocateChargedRangeJoinIndexArray(ExecCtx &ctx,
                                   RangeJoinSharedPayload *payload,
                                   size_t bytes,
                                   const char *what)
{
	if (bytes > kYaapMaxSafeDsaSingleAllocBytes)
		YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: %s exceeds maximum single DSA allocation (%zu > %zu)",
		                what, bytes, kYaapMaxSafeDsaSingleAllocBytes);
	RuntimeAcquireExternalBytes(ctx, bytes, what);
	YaapShmemPtr dp = kInvalidShmemPtr;
	RunWithErrorCleanup(
		[&]() {
		dp = YaapDsaAllocate(ctx.dsa, bytes);
			},
		[&]() {
		RuntimeReleaseExternalBytes(ctx, bytes);
			});
	payload->finalize_charged_bytes += bytes;
	return dp;
}

static uint32_t
NextRangeJoinTdcRowCapacity(const TupleDataCollection *old_tdc,
                            uint32_t row_width,
                            uint32_t required_heap_bytes,
                            uint32_t incoming_rows)
{
	const uint32_t old_count = YaapAtomicRead(&old_tdc->row_count);
	const uint64_t needed = static_cast<uint64_t>(old_count) +
		std::max<uint64_t>(1u, incoming_rows);
	uint64_t new_capacity = old_tdc->row_capacity;
	/* Only double row_capacity when incoming rows exceed remaining slots;
	 * heap-only overflows must grow string heap without bloating row arrays. */
	while (new_capacity < needed && new_capacity <= UINT32_MAX / 2u)
		new_capacity <<= 1;
	if (new_capacity < needed)
		new_capacity = needed > UINT32_MAX ? UINT32_MAX : needed;
	return TupleDataCollectionClampRowCapacity(
		static_cast<uint32_t>(std::min<uint64_t>(new_capacity, UINT32_MAX)),
		row_width,
		required_heap_bytes,
		old_count + 1u);
}

static TupleDataCollection *
GrowTdcCopyRows(ExecCtx &ctx,
                const TupleDataLayout *layout,
                YaapShmemPtr layout_dp,
                TupleDataCollection *old_tdc,
                uint32_t required_heap_bytes,
                uint32_t incoming_rows,
                YaapShmemPtr *root_dp,
                uint64_t *charged_bytes_slot,
                const char *what)
{
	if (layout == nullptr || old_tdc == nullptr || root_dp == nullptr || charged_bytes_slot == nullptr)
		YaapThrowInternalError("pg_yaap: range join grow TDC missing layout/state");
	const uint32_t new_capacity = NextRangeJoinTdcRowCapacity(
		old_tdc, layout->row_width, required_heap_bytes, incoming_rows);
	const uint32_t heap_capacity = TdcLayoutHasAnyString(layout)
		? TupleDataCollectionGrowHeapCapacity(layout, old_tdc, new_capacity, required_heap_bytes)
		: 0;
	if (new_capacity == old_tdc->row_capacity && heap_capacity == old_tdc->heap_capacity)
		YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: %s cannot grow further", what);

	uint64_t new_charged_bytes = 0;
	YaapShmemPtr new_tdc_dp = AllocateChargedRangeJoinTdc(
		ctx, new_capacity, layout->row_width, heap_capacity, what, new_charged_bytes);
	auto *new_tdc = ResolveTdc(ctx.dsa, new_tdc_dp);
	TupleDataCollectionInit(new_tdc, new_capacity, layout->row_width, layout_dp, heap_capacity);
	const uint32_t row_count = YaapAtomicRead(&old_tdc->row_count);
	RunWithErrorCleanup(
		[&]() {
			for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
			{
				const uint8_t *src = TupleDataCollectionGetRowConst(old_tdc, row_idx);
				uint8_t *dst = nullptr;
				if (TupleDataCollectionAppendRow(new_tdc, &dst) == TDC_INVALID_ROW_INDEX)
					YaapThrowInternalError("pg_yaap: range join grow TDC capacity copy failed");
				CopyBuildRow(layout, old_tdc, src, new_tdc, dst);
			}
		
			},
		[&]() {
		YaapShmemFree(ctx.dsa, new_tdc_dp);
		RuntimeReleaseExternalBytes(ctx, new_charged_bytes);
			});

	const YaapShmemPtr old_dp = *root_dp;
	const uint64_t old_charged = *charged_bytes_slot;
	*root_dp = new_tdc_dp;
	*charged_bytes_slot = new_charged_bytes;
	if (ShmemPtrIsValid(old_dp))
		YaapShmemFree(ctx.dsa, old_dp);
	if (old_charged > 0)
		RuntimeReleaseExternalBytes(ctx, old_charged);
	return new_tdc;
}

static const TdcColumnDesc *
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

static bool
ReadPromotedFilterInt64FromProbe(const HashJoinFilterInputDesc &input,
                                 const PipelineChunk &probe_chunk,
                                 uint16_t probe_row_idx,
                                 int64_t &out_value)
{
	using yaap::core::PhysicalType;
	switch (yaap::core::CanonicalBankType(input.source_phys))
	{
		case PhysicalType::INT8:
			out_value = static_cast<int64_t>(probe_chunk.get_uint8(input.input_chunk_slot, probe_row_idx));
			return true;
		case PhysicalType::INT16:
			out_value = static_cast<int64_t>(probe_chunk.get_int16(input.input_chunk_slot, probe_row_idx));
			return true;
		case PhysicalType::INT32:
			out_value = static_cast<int64_t>(probe_chunk.get_int32(input.input_chunk_slot, probe_row_idx));
			return true;
		case PhysicalType::UINT32:
			out_value = static_cast<int64_t>(probe_chunk.get_uint32(input.input_chunk_slot, probe_row_idx));
			return true;
		case PhysicalType::INT64:
			out_value = probe_chunk.get_int64(input.input_chunk_slot, probe_row_idx);
			return true;
		default:
			return false;
	}
}

static bool
ReadPromotedFilterInt64FromBuild(const HashJoinFilterInputDesc &input,
                                 const TdcColumnDesc *right_col,
                                 const uint8_t *build_row,
                                 int64_t &out_value)
{
	using yaap::core::PhysicalType;
	switch (yaap::core::CanonicalBankType(input.source_phys))
	{
		case PhysicalType::INT8:
		{
			uint8_t value = 0;
			std::memcpy(&value, build_row + right_col->offset, sizeof(value));
			out_value = static_cast<int64_t>(value);
			return true;
		}
		case PhysicalType::INT16:
		{
			int16_t value = 0;
			std::memcpy(&value, build_row + right_col->offset, sizeof(value));
			out_value = static_cast<int64_t>(value);
			return true;
		}
		case PhysicalType::INT32:
		{
			int32_t value = 0;
			std::memcpy(&value, build_row + right_col->offset, sizeof(value));
			out_value = static_cast<int64_t>(value);
			return true;
		}
		case PhysicalType::UINT32:
		{
			uint32_t value = 0;
			std::memcpy(&value, build_row + right_col->offset, sizeof(value));
			out_value = static_cast<int64_t>(value);
			return true;
		}
		case PhysicalType::INT64:
			std::memcpy(&out_value, build_row + right_col->offset, sizeof(out_value));
			return true;
		default:
			return false;
	}
}

static inline void
PopulateRangeJoinFilterChunk(const HashJoinFilterInputDesc *inputs,
                             uint16_t n_inputs,
                             const PipelineChunk &probe_chunk,
                             uint16_t probe_row_idx,
                             const TupleDataLayout *build_layout,
                             const TupleDataCollection *build_rows,
                             const uint8_t *build_row,
                             DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE> &filter_chunk)
{
	filter_chunk.reset_lightweight();
	filter_chunk.count = 1;
	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		const HashJoinFilterInputDesc &input = inputs[i];
		if (input.side == HashJoinOutputSide::LEFT)
		{
			if (probe_chunk.is_null(input.input_chunk_slot, probe_row_idx))
			{
				filter_chunk.set_null(i, 0);
				continue;
			}
			filter_chunk.set_valid(i, 0);
			using yaap::core::PhysicalType;
			switch (yaap::core::CanonicalBankType(input.storage_phys))
			{
				case PhysicalType::INT8:
					filter_chunk.uint8_col(i)[0] = probe_chunk.get_uint8(input.input_chunk_slot, probe_row_idx);
					break;
				case PhysicalType::INT16:
					filter_chunk.int16_col(i)[0] = probe_chunk.get_int16(input.input_chunk_slot, probe_row_idx);
					break;
				case PhysicalType::INT32:
					filter_chunk.int32_col(i)[0] = probe_chunk.get_int32(input.input_chunk_slot, probe_row_idx);
					break;
				case PhysicalType::UINT32:
					filter_chunk.uint32_col(i)[0] = probe_chunk.get_uint32(input.input_chunk_slot, probe_row_idx);
					break;
				case PhysicalType::INT64:
					if (!ReadPromotedFilterInt64FromProbe(input, probe_chunk, probe_row_idx, filter_chunk.int64_col(i)[0]))
						YaapThrowInternalError("pg_yaap: unsupported LEFT promoted range join filter storage phys %u->%u",
						     static_cast<unsigned>(input.source_phys),
						     static_cast<unsigned>(input.storage_phys));
					break;
				case PhysicalType::INT128:
					if (yaap::core::CanonicalBankType(input.source_phys) == PhysicalType::INT128)
						filter_chunk.int128_col(i)[0] = probe_chunk.get_int128(input.input_chunk_slot, probe_row_idx);
					else
					{
						int64_t tmp = 0;
						if (!ReadPromotedFilterInt64FromProbe(input, probe_chunk, probe_row_idx, tmp))
							YaapThrowInternalError("pg_yaap: unsupported LEFT promoted range join filter storage phys %u->%u",
							     static_cast<unsigned>(input.source_phys),
							     static_cast<unsigned>(input.storage_phys));
						filter_chunk.int128_col(i)[0] = input.source_is_decimal()
							? yaap::core::DecimalWiden(tmp)
							: WideIntFromInt64(tmp);
					}
					break;
				case PhysicalType::FLOAT32:
					filter_chunk.float32_col(i)[0] = probe_chunk.get_float32(input.input_chunk_slot, probe_row_idx);
					break;
				case PhysicalType::FLOAT64:
					filter_chunk.double_col(i)[0] =
						(yaap::core::CanonicalBankType(input.source_phys) == PhysicalType::FLOAT32)
							? static_cast<double>(probe_chunk.get_float32(input.input_chunk_slot, probe_row_idx))
							: probe_chunk.get_double(input.input_chunk_slot, probe_row_idx);
					break;
				case PhysicalType::STRING:
				{
					const VecStringRef src = probe_chunk.get_string_ref(input.input_chunk_slot, probe_row_idx);
					const char *ptr = probe_chunk.get_string_ptr(input.input_chunk_slot, probe_row_idx);
					filter_chunk.string_col(i)[0] = filter_chunk.store_column_string_bytes(i, ptr, src.len);
					break;
				}
				default:
					YaapThrowInternalError("pg_yaap: unsupported LEFT range join filter storage_phys %u",
					     static_cast<unsigned>(input.storage_phys));
			}
			continue;
		}

		uint16_t right_col_idx = UINT16_MAX;
		const TdcColumnDesc *right_col = FindRightColumnBySlotAndKind(
			build_layout, input.input_chunk_slot, input.source_phys, &right_col_idx);
		if (right_col == nullptr)
			YaapThrowInternalError("pg_yaap: range join filter mapping missing right payload column");
		if (build_row == nullptr ||
		    (right_col_idx != UINT16_MAX && TupleDataLayoutColumnIsNull(build_layout, build_row, right_col_idx)))
		{
			filter_chunk.set_null(i, 0);
			continue;
		}
		filter_chunk.set_valid(i, 0);
		using yaap::core::PhysicalType;
		switch (yaap::core::CanonicalBankType(input.storage_phys))
		{
			case PhysicalType::INT8:
				std::memcpy(&filter_chunk.uint8_col(i)[0], build_row + right_col->offset, sizeof(uint8_t));
				break;
			case PhysicalType::INT16:
				std::memcpy(&filter_chunk.int16_col(i)[0], build_row + right_col->offset, sizeof(int16_t));
				break;
			case PhysicalType::INT32:
				std::memcpy(&filter_chunk.int32_col(i)[0], build_row + right_col->offset, sizeof(int32_t));
				break;
			case PhysicalType::UINT32:
				std::memcpy(&filter_chunk.uint32_col(i)[0], build_row + right_col->offset, sizeof(uint32_t));
				break;
			case PhysicalType::INT64:
				if (!ReadPromotedFilterInt64FromBuild(input, right_col, build_row, filter_chunk.int64_col(i)[0]))
					YaapThrowInternalError("pg_yaap: unsupported RIGHT promoted range join filter storage phys %u->%u",
					     static_cast<unsigned>(input.source_phys),
					     static_cast<unsigned>(input.storage_phys));
				break;
			case PhysicalType::INT128:
				if (right_col->kind == TdcColumnKind::INT128)
					std::memcpy(&filter_chunk.int128_col(i)[0], build_row + right_col->offset, sizeof(NumericWideInt));
				else
				{
					int64_t tmp = 0;
					if (!ReadPromotedFilterInt64FromBuild(input, right_col, build_row, tmp))
						YaapThrowInternalError("pg_yaap: unsupported RIGHT promoted range join filter storage phys %u->%u",
						     static_cast<unsigned>(input.source_phys),
						     static_cast<unsigned>(input.storage_phys));
					filter_chunk.int128_col(i)[0] = input.source_is_decimal()
						? yaap::core::DecimalWiden(tmp)
						: WideIntFromInt64(tmp);
				}
				break;
			case PhysicalType::FLOAT32:
				std::memcpy(&filter_chunk.float32_col(i)[0], build_row + right_col->offset, sizeof(float));
				break;
			case PhysicalType::FLOAT64:
				if (yaap::core::CanonicalBankType(input.source_phys) == PhysicalType::FLOAT32)
				{
					float f32 = 0.0f;
					std::memcpy(&f32, build_row + right_col->offset, sizeof(float));
					filter_chunk.double_col(i)[0] = static_cast<double>(f32);
				}
				else
					std::memcpy(&filter_chunk.double_col(i)[0], build_row + right_col->offset, sizeof(double));
				break;
			case PhysicalType::STRING:
			{
				TdcStringRef ref;
				std::memcpy(&ref, build_row + right_col->offset, sizeof(ref));
				const char *ptr = TdcStringRefDataPtr(
					ref,
					build_rows != nullptr
						? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(build_rows))
						: nullptr);
				filter_chunk.string_col(i)[0] = filter_chunk.store_column_string_bytes(i, ptr, ref.len);
				break;
			}
			default:
				YaapThrowInternalError("pg_yaap: unsupported RIGHT range join filter storage_phys %u",
				     static_cast<unsigned>(input.storage_phys));
		}
	}
}

static inline bool
EvaluateRangeJoinFilter(ExecCtx &ctx,
                        const HashJoinFilterInputDesc *inputs,
                        uint16_t n_inputs,
                        ExprEvalScratchState &filter_eval,
                        const PipelineChunk &probe_chunk,
                        uint16_t probe_row_idx,
                        const TupleDataLayout *build_layout,
                        const TupleDataCollection *build_rows,
                        const uint8_t *build_row,
                        DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE> &filter_chunk)
{
	if (filter_eval.local_program.Empty())
		return true;
	if (n_inputs > 0)
	{
		PopulateRangeJoinFilterChunk(inputs, n_inputs, probe_chunk, probe_row_idx,
		                             build_layout, build_rows, build_row, filter_chunk);
	}
	else
	{
		filter_chunk.reset_lightweight();
		filter_chunk.count = 1;
	}
	uint16_t selected[1];
	return EvalExprProgramSelect(ctx, filter_chunk, filter_eval, selected) > 0;
}

/* Exact comparison of two non-null probe rows in `chunk` on predicate `sk` (slot `probe_slot`). */
static inline int
CompareProbeChunkRowsExact(const TdcColumnDesc &col,
                           const SortKeyDesc &sk,
                           const PipelineChunk &chunk,
                           uint16_t probe_slot,
                           uint16_t lhs_row,
                           uint16_t rhs_row)
{
	int cmp = 0;
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:
		{
			const uint8_t l = chunk.get_uint8(probe_slot, lhs_row);
			const uint8_t r = chunk.get_uint8(probe_slot, rhs_row);
			cmp = (l < r) ? -1 : (l > r ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT16:
		{
			const int16_t l = chunk.get_int16(probe_slot, lhs_row);
			const int16_t r = chunk.get_int16(probe_slot, rhs_row);
			cmp = (l < r) ? -1 : (l > r ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT32:
		{
			const int32_t l = chunk.get_int32(probe_slot, lhs_row);
			const int32_t r = chunk.get_int32(probe_slot, rhs_row);
			cmp = (l < r) ? -1 : (l > r ? 1 : 0);
			break;
		}
		case TdcColumnKind::UINT32:
		{
			const uint32_t l = chunk.get_uint32(probe_slot, lhs_row);
			const uint32_t r = chunk.get_uint32(probe_slot, rhs_row);
			cmp = (l < r) ? -1 : (l > r ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT64:
		{
			const int64_t l = chunk.get_int64(probe_slot, lhs_row);
			const int64_t r = chunk.get_int64(probe_slot, rhs_row);
			cmp = (l < r) ? -1 : (l > r ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT128:
		{
			const NumericWideInt l = chunk.get_int128(probe_slot, lhs_row);
			const NumericWideInt r = chunk.get_int128(probe_slot, rhs_row);
			cmp = (l < r) ? -1 : (l > r ? 1 : 0);
			break;
		}
		case TdcColumnKind::FLOAT32:
		{
			const float l = chunk.get_float32(probe_slot, lhs_row);
			const float r = chunk.get_float32(probe_slot, rhs_row);
			cmp = ::yaap::core::kernels::CompareFloatPg(l, r);
			break;
		}
		case TdcColumnKind::FLOAT64:
		{
			const double l = chunk.get_double(probe_slot, lhs_row);
			const double r = chunk.get_double(probe_slot, rhs_row);
			cmp = ::yaap::core::kernels::CompareDoublePg(l, r);
			break;
		}
		case TdcColumnKind::STRING_REF:
		{
			const VecStringRef lref = chunk.get_string_ref(probe_slot, lhs_row);
			const VecStringRef rref = chunk.get_string_ref(probe_slot, rhs_row);
			cmp = CompareSortStringsPg(chunk.get_string_ptr(probe_slot, lhs_row), lref.len,
			                           chunk.get_string_ptr(probe_slot, rhs_row), rref.len,
			                           col.flags, sk.collation_oid);
			break;
		}
	}
	return sk.asc ? cmp : -cmp;
}

static inline bool
ProbeSatisfiesSortedBuild(const TupleDataLayout *build_layout,
                          const TupleDataCollection *build_rows,
                          const SortKeyDesc &sk,
                          const PrefixSortPlan &plan,
                          bool strict,
                          const uint32_t *sorted_arr,
                          const uint64_t *prefix_arr,
                          const uint16_t *chunk_slots,
                          const PipelineChunk &in,
                          uint16_t probe_row,
                          uint64_t probe_prefix,
                          uint32_t sorted_pos)
{
	const uint64_t build_prefix = prefix_arr[sorted_pos];
	int c = 0;
	if (probe_prefix > build_prefix)
		c = 1;
	else if (probe_prefix < build_prefix)
		c = -1;
	else if (plan.is_fully_normalized)
		c = 0;
	else
		c = CompareChunkRowToTdcRowExact(
			build_layout, &sk, 1, 0, in, probe_row, build_rows,
			TupleDataCollectionGetRowConst(build_rows, sorted_arr[sorted_pos]),
			chunk_slots);
	return strict ? (c > 0) : (c >= 0);
}

static inline uint32_t
BinarySearchSatisfiedPrefix(const TupleDataLayout *build_layout,
                            const TupleDataCollection *build_rows,
                            const SortKeyDesc &sk,
                            const PrefixSortPlan &plan,
                            bool strict,
                            const uint32_t *sorted_arr,
                            const uint64_t *prefix_arr,
                            uint32_t build_count,
                            const uint16_t *chunk_slots,
                            const PipelineChunk &in,
                            uint16_t probe_row,
                            uint64_t probe_prefix)
{
	uint32_t lo = 0;
	uint32_t hi = build_count;
	while (lo < hi)
	{
		const uint32_t mid = lo + ((hi - lo) >> 1);
		if (ProbeSatisfiesSortedBuild(build_layout, build_rows, sk, plan, strict,
		                              sorted_arr, prefix_arr, chunk_slots,
		                              in, probe_row, probe_prefix, mid))
			lo = mid + 1;
		else
			hi = mid;
	}
	return lo;
}

struct IeJoinProbeEntry {
	uint64_t prefix1;
	uint16_t phys_row;
};

class RangeJoinOperatorState final : public OperatorState {
public:
	explicit RangeJoinOperatorState(YaapMemoryContext mcxt)
		: output_state(mcxt),
		  chunk_slots{PgVector<uint16_t>(PgMemoryContextAllocator<uint16_t>(mcxt)),
		              PgVector<uint16_t>(PgMemoryContextAllocator<uint16_t>(mcxt))},
		  bitset_words(PgMemoryContextAllocator<uint64_t>(mcxt)),
		  summary_words(PgMemoryContextAllocator<uint64_t>(mcxt))
	{
	}
	bool initialized = false;
	bool current_input_drained = false;
	bool active_chunk = false;

	HashJoinFastProbeState output_state;
	ExprEvalScratchState filter_eval{};
	std::unique_ptr<DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>> filter_chunk;

	SortKeyDesc sk[2]{};
	PrefixSortPlan plan[2]{};
	bool strict[2]{false, false};
	PgVector<uint16_t> chunk_slots[2];

	/* PMJ (n_preds == 1) cursor state */
	uint16_t pmj_probe_logical_idx = 0;
	bool     pmj_have_range = false;
	uint32_t pmj_pos1 = 0;
	uint32_t pmj_build_idx = 0;

	/* IEJoin (n_preds == 2) state */
	std::array<IeJoinProbeEntry, PIPELINE_DEFAULT_CHUNK_SIZE> sorted_probes{};
	uint16_t sorted_probe_count = 0;
	uint16_t ie_probe_idx = 0;
	bool     ie_have_probe_pos = false;
	uint32_t ie_l1_cursor = 0;
	uint32_t ie_cur_pos2 = 0;
	uint32_t ie_scan_word = 0;
	uint64_t ie_scan_mask = 0;
	PgVector<uint64_t> bitset_words;
	PgVector<uint64_t> summary_words;
};

}  // namespace

SinkTaskPlan
ExecRangeJoin::GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const
{
	(void) ctx;
	(void) run_tasks;
	return {0, 0, false};
}

int
ExecRangeJoin::MaxThreads(ExecCtx &ctx) const
{
	YaapShmemPtr payload_dp = shared_payload_dp();
	RangeJoinSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr)
		return 1;
	return std::max(1, static_cast<int>(payload->local_state_slot_count));
}

YaapShmemPtr
ExecRangeJoin::shared_payload_dp() const
{
	return shared_channel() != nullptr ? LoadSharedPayloadFromDescriptor(this) : shared_payload_dp_;
}

void
ExecRangeJoin::InitializeSharedSinkState(ExecCtx &ctx)
{
	const TupleDataLayout *right_layout = right_payload_layout_;
	if (right_layout == nullptr)
		YaapThrowInternalError("pg_yaap: range join missing build-side payload layout");

	YaapShmemPtr payload_dp = shared_payload_dp();
	if (!ShmemPtrIsValid(payload_dp))
		payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (ShmemPtrIsValid(payload_dp))
		return;

	payload_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(RangeJoinSharedPayload));
	RangeJoinSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	payload->global_tdc_charged_bytes = 0;
	payload->finalize_charged_bytes = 0;
	payload->local_state_slot_count = EffectiveWorkerCount(ctx);
	payload->finalized = false;
	payload->mode = n_preds_;
	YaapAtomicInit(&payload->release_state, 0);
	payload->combined_row_count = 0;
	YaapRwLockInit(&payload->mutex);
	payload->local_build_registry_dp = YaapDsaAllocateZero(
		ctx.dsa,
		static_cast<size_t>(payload->local_state_slot_count) * sizeof(RangeJoinLocalBuildRegistryEntry));

	const uint32_t global_row_capacity =
		TupleDataCollectionInitialRowCapacity(max_rows_, 1u, kInitialRangeJoinRows);
	const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(right_layout, global_row_capacity);
	RunWithErrorCleanup(
		[&]() {
			payload->build_rows_dp = AllocateChargedRangeJoinTdc(
				ctx,
				global_row_capacity,
				right_layout->row_width,
				heap_capacity,
				"range join global build TDC",
				payload->global_tdc_charged_bytes);
		
			},
		[&]() {
		FreeDsaPointerIfValid(ctx.dsa, &payload->local_build_registry_dp);
		YaapShmemFree(ctx.dsa, payload_dp);
			});
	TupleDataCollectionInit(ResolveTdc(ctx.dsa, payload->build_rows_dp),
	                        global_row_capacity,
	                        right_layout->row_width,
	                        right_payload_layout_dp_,
	                        heap_capacity);
	payload->sorted_l1_dp = kInvalidShmemPtr;
	payload->sorted_l2_dp = kInvalidShmemPtr;
	payload->perm_p_dp = kInvalidShmemPtr;
	payload->prefix_l1_dp = kInvalidShmemPtr;
	payload->prefix_l2_dp = kInvalidShmemPtr;
	StoreSharedPayloadOnDescriptor(this, payload_dp);
}

std::unique_ptr<GlobalSinkState>
ExecRangeJoin::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = MakePgUnique<RangeJoinGlobalSinkState>(ctx.mcxt);
	state->dsa = ctx.dsa;
	state->right_layout_dp = right_payload_layout_dp_;
	state->shared_payload_dp = shared_payload_dp();
	if (!ShmemPtrIsValid(state->shared_payload_dp))
		state->shared_payload_dp = LoadSharedPayloadFromDescriptor(this);
	state->right_layout = right_payload_layout_;
	if (state->right_layout == nullptr)
		YaapThrowInternalError("pg_yaap: range join missing build-side payload layout");

	state->payload = ResolvePayload(ctx.dsa, state->shared_payload_dp);
	if (state->payload == nullptr)
		YaapThrowInternalError("pg_yaap: range join shared payload missing");
	state->build_rows = ResolveTdc(ctx.dsa, state->payload->build_rows_dp);
	if (state->build_rows == nullptr)
		YaapThrowInternalError("pg_yaap: range join global build rows missing");
	return state;
}

std::unique_ptr<LocalSinkState>
ExecRangeJoin::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<RangeJoinGlobalSinkState &>(gstate);
	if (global.payload == nullptr || global.right_layout == nullptr)
		YaapThrowInternalError("pg_yaap: range join local sink state missing global payload");

	auto *registry = ResolveLocalBuildRegistry(ctx.dsa, global.payload);
	const uint32_t slot = ExecutionPartialSlot(ctx);
	if (registry == nullptr || slot >= global.payload->local_state_slot_count)
		YaapThrowInternalError("pg_yaap: range join local build registry missing");

	auto state = MakePgUnique<RangeJoinLocalSinkState>(ctx.mcxt);
	state->build_layout_dp = global.right_layout_dp;
	state->build_layout = global.right_layout;
	state->registry_slot = slot;
	if (ShmemPtrIsValid(registry[slot].build_rows_dp))
	{
		state->build_rows_dp = registry[slot].build_rows_dp;
		state->build_rows = ResolveTdc(ctx.dsa, state->build_rows_dp);
		if (state->build_rows == nullptr)
			YaapThrowInternalError("pg_yaap: range join registered local build rows missing");
		return state;
	}

	const uint32_t local_slot_count = std::max<uint32_t>(1, global.payload->local_state_slot_count);
	const uint32_t local_row_capacity =
		TupleDataCollectionInitialRowCapacity(max_rows_, local_slot_count, kInitialRangeJoinRows);
	const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(
		state->build_layout, local_row_capacity);
	uint64_t charged_bytes = 0;
	state->build_rows_dp = AllocateChargedRangeJoinTdc(
		ctx,
		local_row_capacity,
		state->build_layout->row_width,
		heap_capacity,
		"range join local build TDC",
		charged_bytes);
	state->build_rows = ResolveTdc(ctx.dsa, state->build_rows_dp);
	TupleDataCollectionInit(state->build_rows,
	                        local_row_capacity,
	                        state->build_layout->row_width,
	                        state->build_layout_dp,
	                        heap_capacity);
	if (state->build_rows == nullptr)
		YaapThrowInternalError("pg_yaap: range join local build rows allocation failed");

	registry[slot].build_rows_dp = state->build_rows_dp;
	registry[slot].charged_bytes = charged_bytes;
	return state;
}

SinkResultType
ExecRangeJoin::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &local = static_cast<RangeJoinLocalSinkState &>(input.local_state);
	if (local.build_rows == nullptr || local.build_layout == nullptr)
		YaapThrowInternalError("pg_yaap: range join sink missing build rows/layout");

	const uint16_t in_logical = in.logical_count();
	if (in_logical == 0)
		return SinkResultType::NEED_MORE_INPUT;

	if (in.has_any_dictionary() || in.has_any_constant())
	{
		for (uint16_t c = 0; c < local.build_layout->column_count; ++c)
		{
			const uint16_t src_slot = local.build_layout->columns[c].src_col_idx;
			if (src_slot < kDataChunkMaxSlots)
			{
				if (in.has_any_dictionary_on_slot(src_slot))
					in.materialize_dictionary_slot(src_slot, in.count);
				if (in.is_constant(src_slot))
					in.materialize_constant_slot(src_slot, in.count);
			}
		}
	}

	uint16_t pred_build_slots[2]{UINT16_MAX, UINT16_MAX};
	for (uint8_t k = 0; k < n_preds_; ++k)
	{
		if (preds_[k].build_col_idx < local.build_layout->column_count)
			pred_build_slots[k] = local.build_layout->columns[preds_[k].build_col_idx].src_col_idx;
	}

	auto &global = static_cast<RangeJoinGlobalSinkState &>(input.global_state);
	for (uint16_t s = 0; s < in_logical; ++s)
	{
		const uint16_t row_idx = in.physical_row(s);
		bool key_is_null = false;
		for (uint8_t k = 0; k < n_preds_; ++k)
		{
			if (pred_build_slots[k] < kDataChunkMaxSlots && in.is_null(pred_build_slots[k], row_idx))
			{
				key_is_null = true;
				break;
			}
		}
		if (key_is_null)
			continue;

		const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForChunkRow(
			local.build_layout, in, row_idx);
		while (!TupleDataCollectionHasSpaceForAppend(local.build_rows, req_heap))
		{
			auto *registry = ResolveLocalBuildRegistry(ctx.dsa, global.payload);
			const uint32_t slot = local.registry_slot != UINT32_MAX
				? local.registry_slot
				: ExecutionPartialSlot(ctx);
			if (registry == nullptr || slot >= global.payload->local_state_slot_count)
				YaapThrowInternalError("pg_yaap: range join local registry missing during growth");
			local.build_rows = GrowTdcCopyRows(
				ctx,
				local.build_layout,
				local.build_layout_dp,
				local.build_rows,
				req_heap,
				1u,
				&registry[slot].build_rows_dp,
				&registry[slot].charged_bytes,
				"range join local build TDC");
			local.build_rows_dp = registry[slot].build_rows_dp;
		}
		uint8_t *row_ptr = nullptr;
		if (TupleDataCollectionAppendRow(local.build_rows, &row_ptr) == TDC_INVALID_ROW_INDEX)
			YaapThrowInternalError("pg_yaap: range join local build row capacity exceeded");
		ScatterGroupOnly(local.build_layout, local.build_rows, row_ptr, in, row_idx);
		++local.build_input_rows;
	}

	return SinkResultType::NEED_MORE_INPUT;
}

SinkCombineResultType
ExecRangeJoin::Combine(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	auto &global = static_cast<RangeJoinGlobalSinkState &>(input.global_state);
	if (input.local_state == nullptr)
		YaapThrowInternalError("pg_yaap: range join combine local state missing");
	auto &local = static_cast<RangeJoinLocalSinkState &>(*input.local_state);
	if (global.payload == nullptr)
		YaapThrowInternalError("pg_yaap: range join combine global payload missing");
	if (local.build_rows == nullptr || !ShmemPtrIsValid(local.build_rows_dp))
		return SinkCombineResultType::FINISHED;

	const uint32_t local_row_count = YaapAtomicRead(&local.build_rows->row_count);
	uint32_t row_idx = 0;
	while (row_idx < local_row_count)
	{
		if (PipelineCancelRequested(ctx))
			return SinkCombineResultType::FINISHED;
		const uint32_t batch_end = std::min(row_idx + 64u, local_row_count);
		YaapRwLockAcquireTraced(&global.payload->mutex, YaapRwLockMode::EXCLUSIVE, YaapTraceLockSite::RANGE_JOIN);
		RunWithErrorCleanup(
			[&]() {
				global.build_rows = ResolveTdc(ctx.dsa, global.payload->build_rows_dp);
				for (; row_idx < batch_end; ++row_idx)
				{
					const uint8_t *src_row = TupleDataCollectionGetRowConst(local.build_rows, row_idx);
					const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForRow(
						global.right_layout, local.build_rows, src_row);
					while (!TupleDataCollectionHasSpaceForAppend(global.build_rows, req_heap))
					{
						global.build_rows = GrowTdcCopyRows(
							ctx,
							global.right_layout,
							global.right_layout_dp,
							global.build_rows,
							req_heap,
							batch_end - row_idx,
							&global.payload->build_rows_dp,
							&global.payload->global_tdc_charged_bytes,
							"range join global build TDC");
					}
					uint8_t *dst_row = nullptr;
					if (TupleDataCollectionAppendRow(global.build_rows, &dst_row) == TDC_INVALID_ROW_INDEX)
						YaapThrowInternalError("pg_yaap: range join global build row capacity exceeded during combine");
					CopyBuildRow(global.right_layout, local.build_rows, src_row, global.build_rows, dst_row);
				}
			
					},
			[&]() {
			YaapRwLockRelease(&global.payload->mutex);
					});
		YaapRwLockRelease(&global.payload->mutex);
	}

	/* Release worker-local build TDC immediately so duplicate build memory is
	 * reclaimed before Finalize allocates L1/L2/P index arrays. */
	auto *registry = ResolveLocalBuildRegistry(ctx.dsa, global.payload);
	const uint32_t slot = local.registry_slot != UINT32_MAX
		? local.registry_slot
		: ExecutionPartialSlot(ctx);
	if (registry != nullptr && slot < global.payload->local_state_slot_count)
	{
		const uint64_t released_bytes = registry[slot].charged_bytes;
		registry[slot].charged_bytes = 0;
		FreeDsaPointerIfValid(ctx.dsa, &registry[slot].build_rows_dp);
		if (released_bytes > 0)
			RuntimeReleaseExternalBytes(ctx, released_bytes);
	}
	else
	{
		FreeDsaPointerIfValid(ctx.dsa, &local.build_rows_dp);
	}
	local.build_rows_dp = kInvalidShmemPtr;
	local.build_rows = nullptr;
	return SinkCombineResultType::FINISHED;
}

SinkCombineResultType
ExecRangeJoin::FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	return Combine(ctx, input);
}

SinkFinalizeType
ExecRangeJoin::Finalize(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<RangeJoinGlobalSinkState &>(gstate);
	if (global.payload == nullptr || global.right_layout == nullptr)
		YaapThrowInternalError("pg_yaap: range join finalize missing global state");

	/* Refresh authoritative build_rows pointer in case another worker grew it. */
	global.build_rows = ResolveTdc(ctx.dsa, global.payload->build_rows_dp);
	if (global.build_rows == nullptr)
		YaapThrowInternalError("pg_yaap: range join finalize missing build_rows TDC");

	const uint32_t M = YaapAtomicRead(&global.build_rows->row_count);
	global.payload->combined_row_count = M;
	global.payload->mode = n_preds_;

	if (M == 0 || n_preds_ == 0)
	{
		TupleDataCollectionResetScan(global.build_rows);
		global.build_rows->finalized = true;
		YaapWriteBarrier();
		global.payload->finalized = true;
		if (M == 0 && shared_channel() != nullptr)
			YaapAtomicWrite(&shared_channel()->short_circuited_empty, 1);
		return SinkFinalizeType::READY;
	}

	const TupleDataLayout *layout = global.right_layout;
	const TupleDataCollection *build_rows = global.build_rows;
	const char *heap_base = reinterpret_cast<const char *>(TupleDataCollectionHeapConst(build_rows));
	const bool kNoNull = false;

	/* 1. Sort L1 by pred[0] and precompute 8-byte prefix words. */
	const SortKeyDesc sk1 = MakeSortKeyForPred(preds_[0]);
	global.payload->sorted_l1_dp = AllocateChargedRangeJoinIndexArray(
		ctx, global.payload, static_cast<size_t>(M) * sizeof(uint32_t), "range join L1 index");
	auto *l1 = static_cast<uint32_t *>(YaapShmemGetAddress(ctx.dsa, global.payload->sorted_l1_dp));
	for (uint32_t i = 0; i < M; ++i)
		l1[i] = i;
	PrefixSortTdcIndices(layout, &sk1, 1, build_rows, l1, M);

	const PrefixSortPlan plan1 = PrefixSortPlan::Build(layout, &sk1, 1, &kNoNull, nullptr, nullptr, 1);
	global.payload->prefix_l1_dp = AllocateChargedRangeJoinIndexArray(
		ctx, global.payload, static_cast<size_t>(M) * sizeof(uint64_t), "range join L1 prefixes");
	auto *prefix_l1 = static_cast<uint64_t *>(YaapShmemGetAddress(ctx.dsa, global.payload->prefix_l1_dp));
	for (uint32_t i = 0; i < M; ++i)
		plan1.EncodeTdcRow<1>(layout, heap_base, TupleDataCollectionGetRowConst(build_rows, l1[i]), &prefix_l1[i]);

	/* 2. If IEJoin (2 inequality predicates): sort L2, precompute prefix_l2, and build P_arr. */
	if (n_preds_ == 2)
	{
		const SortKeyDesc sk2 = MakeSortKeyForPred(preds_[1]);
		global.payload->sorted_l2_dp = AllocateChargedRangeJoinIndexArray(
			ctx, global.payload, static_cast<size_t>(M) * sizeof(uint32_t), "range join L2 index");
		auto *l2 = static_cast<uint32_t *>(YaapShmemGetAddress(ctx.dsa, global.payload->sorted_l2_dp));
		for (uint32_t i = 0; i < M; ++i)
			l2[i] = i;
		PrefixSortTdcIndices(layout, &sk2, 1, build_rows, l2, M);

		const PrefixSortPlan plan2 = PrefixSortPlan::Build(layout, &sk2, 1, &kNoNull, nullptr, nullptr, 1);
		global.payload->prefix_l2_dp = AllocateChargedRangeJoinIndexArray(
			ctx, global.payload, static_cast<size_t>(M) * sizeof(uint64_t), "range join L2 prefixes");
		auto *prefix_l2 = static_cast<uint64_t *>(YaapShmemGetAddress(ctx.dsa, global.payload->prefix_l2_dp));
		for (uint32_t i = 0; i < M; ++i)
			plan2.EncodeTdcRow<1>(layout, heap_base, TupleDataCollectionGetRowConst(build_rows, l2[i]), &prefix_l2[i]);

		YaapMemoryContext mcxt = ctx.mcxt != nullptr ? ctx.mcxt : YaapCurrentMemoryContext();
		PgVector<uint32_t> inv_l2(M, 0, PgMemoryContextAllocator<uint32_t>(mcxt));
		for (uint32_t j = 0; j < M; ++j)
			inv_l2[l2[j]] = j;

		global.payload->perm_p_dp = AllocateChargedRangeJoinIndexArray(
			ctx, global.payload, static_cast<size_t>(M) * sizeof(uint32_t), "range join permutation P");
		auto *perm_p = static_cast<uint32_t *>(YaapShmemGetAddress(ctx.dsa, global.payload->perm_p_dp));
		for (uint32_t i = 0; i < M; ++i)
			perm_p[i] = inv_l2[l1[i]];
	}

	TupleDataCollectionResetScan(global.build_rows);
	global.build_rows->finalized = true;
	YaapWriteBarrier();
	global.payload->finalized = true;

	if (pg_yaap::GetExecRuntimeConfig().trace_execution_path)
		pg_yaap::host_ops::TraceLogf("pg_yaap rangejoin finalize mode=%u build_rows=%u payload_width=%u",
		                static_cast<unsigned>(n_preds_),
		                M,
		                layout->row_width);
	return SinkFinalizeType::READY;
}

bool
ExecRangeJoin::IsZeroOutputShortCircuited(ExecCtx &ctx) const
{
	if (shared_channel() != nullptr &&
	    YaapAtomicRead(&shared_channel()->short_circuited_empty) != 0)
		return true;
	const RangeJoinSharedPayload *p = ResolvePayload(ctx.dsa, shared_payload_dp());
	if (p == nullptr || !p->finalized)
		return false;
	YaapReadBarrier();
	return p->combined_row_count == 0;
}

std::unique_ptr<OperatorState>
ExecRangeJoin::GetOperatorState(ExecCtx &ctx)
{
	return MakePgUnique<RangeJoinOperatorState>(ctx.mcxt, ctx.mcxt);
}

void
ExecRangeJoin::ReleaseBuildPayloadImpl(ExecCtx &ctx, bool force_at_query_end)
{
	YaapShmemPtr payload_dp = shared_payload_dp();
	RangeJoinSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr)
		return;
	if (!force_at_query_end && shared_channel() != nullptr)
	{
		uint32_t cur = YaapAtomicRead(&shared_channel()->remaining_consumers);
		while (cur > 0)
		{
			if (YaapAtomicCompareExchange(&shared_channel()->remaining_consumers, &cur, cur - 1))
			{
				if (cur > 1)
					return;
				break;
			}
		}
	}

	uint32_t expected = 0;
	if (!YaapAtomicCompareExchange(&payload->release_state, &expected, 1))
		return;

	uint64_t total_released = 0;
	auto *registry = ResolveLocalBuildRegistry(ctx.dsa, payload);
	if (registry != nullptr)
	{
		for (uint32_t i = 0; i < payload->local_state_slot_count; ++i)
		{
			FreeDsaPointerIfValid(ctx.dsa, &registry[i].build_rows_dp);
			total_released += registry[i].charged_bytes;
			registry[i].charged_bytes = 0;
		}
	}
	FreeDsaPointerIfValid(ctx.dsa, &payload->local_build_registry_dp);
	FreeDsaPointerIfValid(ctx.dsa, &payload->build_rows_dp);
	FreeDsaPointerIfValid(ctx.dsa, &payload->sorted_l1_dp);
	FreeDsaPointerIfValid(ctx.dsa, &payload->sorted_l2_dp);
	FreeDsaPointerIfValid(ctx.dsa, &payload->perm_p_dp);
	FreeDsaPointerIfValid(ctx.dsa, &payload->prefix_l1_dp);
	FreeDsaPointerIfValid(ctx.dsa, &payload->prefix_l2_dp);
	total_released += payload->global_tdc_charged_bytes + payload->finalize_charged_bytes;
	payload->global_tdc_charged_bytes = 0;
	payload->finalize_charged_bytes = 0;
	if (total_released > 0)
		RuntimeReleaseExternalBytes(ctx, total_released);

	ClearSharedPayloadOnDescriptor(this);
	shared_payload_dp_ = kInvalidShmemPtr;
	YaapAtomicWrite(&payload->release_state, 2);
	YaapShmemFree(ctx.dsa, payload_dp);
}

OperatorResultType
ExecRangeJoin::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
{
	auto &op_state = static_cast<RangeJoinOperatorState &>(state);
	if (op_state.current_input_drained)
	{
		op_state.current_input_drained = false;
		out.reset();
		return OperatorResultType::NEED_MORE_INPUT;
	}

	const uint16_t in_logical = in.logical_count();
	if (in_logical == 0)
	{
		out.reset();
		return OperatorResultType::NEED_MORE_INPUT;
	}

	YaapShmemPtr payload_dp = shared_payload_dp();
	RangeJoinSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr || !payload->finalized)
		YaapThrowInternalError("pg_yaap: range join probe ran before build/finalize completed");
	if (YaapAtomicRead(&payload->release_state) != 0)
		YaapThrowInternalError("pg_yaap: range join payload used after release");

	const uint32_t M = payload->combined_row_count;
	if (M == 0 || n_preds_ == 0)
	{
		out.reset();
		return OperatorResultType::NEED_MORE_INPUT;
	}

	const TupleDataCollection *build_rows = ResolveTdc(ctx.dsa, payload->build_rows_dp);
	const TupleDataLayout *build_layout = right_payload_layout_;
	if (build_rows == nullptr || build_layout == nullptr)
		YaapThrowInternalError("pg_yaap: range join probe missing build rows/layout");
	if (output_columns_ == nullptr || output_column_count_ == 0)
		YaapThrowInternalError("pg_yaap: range join probe missing output column mapping");

	const bool has_join_filter = !filter_program_.Empty();
	if (!op_state.initialized)
	{
		YaapMemoryContext parent = ctx.mcxt != nullptr ? ctx.mcxt : YaapCurrentMemoryContext();
		InitializeHashJoinFastProbeState(op_state.output_state,
		                                 output_columns_,
		                                 output_column_count_,
		                                 build_layout,
		                                 nullptr,
		                                 nullptr,
		                                 HashJoinMatchMode::INNER,
		                                 has_join_filter,
		                                 false);
		if (has_join_filter)
		{
			op_state.filter_eval.Init(parent, filter_program_);
			op_state.filter_chunk = MakePgDataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>(parent);
		}
		const bool kNoNull = false;
		for (uint8_t k = 0; k < n_preds_; ++k)
		{
			op_state.sk[k] = MakeSortKeyForPred(preds_[k]);
			op_state.plan[k] = PrefixSortPlan::Build(build_layout, &op_state.sk[k], 1,
			                                         &kNoNull, nullptr, nullptr, 1);
			op_state.strict[k] = RangeJoinPredIsStrict(preds_[k].cmp_op);
			op_state.chunk_slots[k].assign(build_layout->column_count, UINT16_MAX);
			if (preds_[k].build_col_idx < build_layout->column_count)
				op_state.chunk_slots[k][preds_[k].build_col_idx] = preds_[k].probe_chunk_slot;
		}
		if (n_preds_ == 2)
		{
			const uint32_t n_words = (M + 63u) >> 6;
			const uint32_t n_summary = (n_words + 63u) >> 6;
			op_state.bitset_words.assign(n_words, 0);
			op_state.summary_words.assign(n_summary, 0);
		}
		op_state.initialized = true;
	}

	/* Materialize any dictionary/constant slots referenced on the probe side. */
	if (!op_state.active_chunk && (in.has_any_dictionary() || in.has_any_constant()))
	{
		auto mat_slot = [&](uint16_t slot) {
			if (slot < kDataChunkMaxSlots)
			{
				if (in.has_any_dictionary_on_slot(slot))
					in.materialize_dictionary_slot(slot, in.count);
				if (in.is_constant(slot))
					in.materialize_constant_slot(slot, in.count);
			}
		};
		for (uint8_t k = 0; k < n_preds_; ++k)
			mat_slot(preds_[k].probe_chunk_slot);
		for (uint16_t c = 0; c < output_column_count_; ++c)
		{
			if (output_columns_[c].side == HashJoinOutputSide::LEFT)
				mat_slot(output_columns_[c].input_chunk_slot);
		}
		if (has_join_filter && filter_inputs_ != nullptr)
		{
			for (uint16_t fi = 0; fi < n_filter_inputs_; ++fi)
			{
				if (filter_inputs_[fi].side == HashJoinOutputSide::LEFT)
					mat_slot(filter_inputs_[fi].input_chunk_slot);
			}
		}
	}

	const auto *sorted_l1 = static_cast<const uint32_t *>(YaapShmemGetAddress(ctx.dsa, payload->sorted_l1_dp));
	const auto *prefix_l1 = static_cast<const uint64_t *>(YaapShmemGetAddress(ctx.dsa, payload->prefix_l1_dp));

	out.reset();
	uint16_t matched_probe_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
	const uint8_t *matched_build_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
	const TupleDataCollection *matched_build_tdcs[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint16_t batch_count = 0;

	auto flush_batch = [&]() {
		if (batch_count == 0)
			return;
		CopyRowsByResolvedMappingBatch(in,
		                               matched_probe_rows,
		                               matched_build_tdcs,
		                               matched_build_rows,
		                               op_state.output_state.resolved_output_columns.data(),
		                               op_state.output_state.output_column_count,
		                               out,
		                               out.count,
		                               batch_count);
		out.count = static_cast<uint16_t>(out.count + batch_count);
		batch_count = 0;
	};

	if (n_preds_ == 1)
	{
		/* ---- Piecewise Merge Join (PMJ) ---- */
		if (!op_state.active_chunk)
		{
			op_state.active_chunk = true;
			op_state.pmj_probe_logical_idx = 0;
			op_state.pmj_have_range = false;
			op_state.pmj_pos1 = 0;
			op_state.pmj_build_idx = 0;
		}

		const uint16_t probe_slot0 = preds_[0].probe_chunk_slot;
		while (op_state.pmj_probe_logical_idx < in_logical &&
		       out.count + batch_count < PIPELINE_DEFAULT_CHUNK_SIZE &&
		       (out.count == 0 || !out.string_budget_reached()))
		{
			if (PipelineCancelRequestedEvery(ctx, op_state.pmj_probe_logical_idx))
				break;
			const uint16_t p = in.physical_row(op_state.pmj_probe_logical_idx);
			if (!op_state.pmj_have_range)
			{
				if (in.is_null(probe_slot0, p))
				{
					++op_state.pmj_probe_logical_idx;
					continue;
				}
				const uint64_t w_probe = op_state.plan[0].EncodeChunkRowPrefix8(
					build_layout, in, p, op_state.chunk_slots[0].data());
				op_state.pmj_pos1 = BinarySearchSatisfiedPrefix(
					build_layout, build_rows, op_state.sk[0], op_state.plan[0],
					op_state.strict[0], sorted_l1, prefix_l1, M,
					op_state.chunk_slots[0].data(), in, p, w_probe);
				op_state.pmj_build_idx = 0;
				op_state.pmj_have_range = true;
			}

			while (op_state.pmj_build_idx < op_state.pmj_pos1 &&
			       out.count + batch_count < PIPELINE_DEFAULT_CHUNK_SIZE)
			{
				const uint32_t b = sorted_l1[op_state.pmj_build_idx++];
				const uint8_t *build_row = TupleDataCollectionGetRowConst(build_rows, b);
				if (has_join_filter &&
				    !EvaluateRangeJoinFilter(ctx, filter_inputs_, n_filter_inputs_,
				                             op_state.filter_eval, in, p,
				                             build_layout, build_rows, build_row,
				                             *op_state.filter_chunk))
					continue;
				matched_probe_rows[batch_count] = p;
				matched_build_rows[batch_count] = build_row;
				matched_build_tdcs[batch_count] = build_rows;
				++batch_count;
			}

			if (op_state.pmj_build_idx >= op_state.pmj_pos1)
			{
				op_state.pmj_have_range = false;
				++op_state.pmj_probe_logical_idx;
			}
		}

		flush_batch();

		if (op_state.pmj_probe_logical_idx >= in_logical)
		{
			op_state.active_chunk = false;
			op_state.pmj_probe_logical_idx = 0;
			op_state.pmj_have_range = false;
			op_state.current_input_drained = (out.count > 0);
		}
		return out.count > 0 ? OperatorResultType::HAVE_MORE_OUTPUT : OperatorResultType::NEED_MORE_INPUT;
	}

	/* ---- IEJoin (n_preds_ == 2) ---- */
	const auto *sorted_l2 = static_cast<const uint32_t *>(YaapShmemGetAddress(ctx.dsa, payload->sorted_l2_dp));
	const auto *prefix_l2 = static_cast<const uint64_t *>(YaapShmemGetAddress(ctx.dsa, payload->prefix_l2_dp));
	const auto *perm_p = static_cast<const uint32_t *>(YaapShmemGetAddress(ctx.dsa, payload->perm_p_dp));

	if (!op_state.active_chunk)
	{
		const uint16_t slot0 = preds_[0].probe_chunk_slot;
		const uint16_t slot1 = preds_[1].probe_chunk_slot;
		uint16_t valid_count = 0;
		for (uint16_t s = 0; s < in_logical; ++s)
		{
			const uint16_t p = in.physical_row(s);
			if (in.is_null(slot0, p) || in.is_null(slot1, p))
				continue;
			const uint64_t w1 = op_state.plan[0].EncodeChunkRowPrefix8(
				build_layout, in, p, op_state.chunk_slots[0].data());
			op_state.sorted_probes[valid_count++] = IeJoinProbeEntry{w1, p};
		}
		if (valid_count == 0)
			return OperatorResultType::NEED_MORE_INPUT;

		if (valid_count > 1)
		{
			const TdcColumnDesc &col0 = build_layout->columns[preds_[0].build_col_idx];
			const bool norm0 = op_state.plan[0].is_fully_normalized;
			std::sort(op_state.sorted_probes.begin(),
			          op_state.sorted_probes.begin() + valid_count,
			          [&](const IeJoinProbeEntry &a, const IeJoinProbeEntry &b) {
				          if (a.prefix1 != b.prefix1)
					          return a.prefix1 < b.prefix1;
				          if (norm0)
					          return false;
				          return CompareProbeChunkRowsExact(
					          col0, op_state.sk[0], in, slot0, a.phys_row, b.phys_row) < 0;
			          });
		}

		std::memset(op_state.bitset_words.data(), 0, op_state.bitset_words.size() * sizeof(uint64_t));
		std::memset(op_state.summary_words.data(), 0, op_state.summary_words.size() * sizeof(uint64_t));
		op_state.sorted_probe_count = valid_count;
		op_state.ie_probe_idx = 0;
		op_state.ie_have_probe_pos = false;
		op_state.ie_l1_cursor = 0;
		op_state.ie_cur_pos2 = 0;
		op_state.ie_scan_word = 0;
		op_state.ie_scan_mask = 0;
		op_state.active_chunk = true;
	}

	uint64_t *const bitset = op_state.bitset_words.data();
	uint64_t *const summary = op_state.summary_words.data();
	const uint32_t n_summary = static_cast<uint32_t>(op_state.summary_words.size());

	while (op_state.ie_probe_idx < op_state.sorted_probe_count &&
	       out.count + batch_count < PIPELINE_DEFAULT_CHUNK_SIZE &&
	       (out.count == 0 || !out.string_budget_reached()))
	{
		if (PipelineCancelRequestedEvery(ctx, op_state.ie_probe_idx))
			break;

		const IeJoinProbeEntry &pe = op_state.sorted_probes[op_state.ie_probe_idx];
		const uint16_t p = pe.phys_row;

		if (!op_state.ie_have_probe_pos)
		{
			/* Advance monotone L1 cursor and set corresponding L2 positions in bitset. */
			while (op_state.ie_l1_cursor < M &&
			       ProbeSatisfiesSortedBuild(build_layout, build_rows, op_state.sk[0],
			                                 op_state.plan[0], op_state.strict[0],
			                                 sorted_l1, prefix_l1,
			                                 op_state.chunk_slots[0].data(),
			                                 in, p, pe.prefix1, op_state.ie_l1_cursor))
			{
				const uint32_t r = perm_p[op_state.ie_l1_cursor++];
				bitset[r >> 6] |= (UINT64_C(1) << (r & 63u));
				summary[r >> 12] |= (UINT64_C(1) << ((r >> 6) & 63u));
			}

			if (op_state.ie_l1_cursor == 0)
			{
				++op_state.ie_probe_idx;
				continue;
			}

			const uint64_t w2 = op_state.plan[1].EncodeChunkRowPrefix8(
				build_layout, in, p, op_state.chunk_slots[1].data());
			op_state.ie_cur_pos2 = BinarySearchSatisfiedPrefix(
				build_layout, build_rows, op_state.sk[1], op_state.plan[1],
				op_state.strict[1], sorted_l2, prefix_l2, M,
				op_state.chunk_slots[1].data(), in, p, w2);
			op_state.ie_scan_word = 0;
			op_state.ie_scan_mask = 0;
			op_state.ie_have_probe_pos = true;
		}

		const uint32_t pos2 = op_state.ie_cur_pos2;
		const uint32_t end_word = (pos2 + 63u) >> 6;
		const uint32_t last_partial_word = pos2 >> 6;
		const uint32_t rem_bits = pos2 & 63u;
		const uint64_t last_word_mask = rem_bits != 0 ? ((UINT64_C(1) << rem_bits) - 1u) : ~UINT64_C(0);

		while (out.count + batch_count < PIPELINE_DEFAULT_CHUNK_SIZE)
		{
			if (op_state.ie_scan_mask == 0)
			{
				uint32_t w = op_state.ie_scan_word;
				if (w >= end_word)
					break;
				uint32_t sw = w >> 6;
				uint32_t sb = w & 63u;
				uint64_t smask = (sw < n_summary) ? (summary[sw] & (~UINT64_C(0) << sb)) : 0;
				while (smask == 0)
				{
					++sw;
					if (sw >= n_summary || (sw << 6) >= end_word)
						break;
					smask = summary[sw];
				}
				if (smask == 0)
				{
					op_state.ie_scan_word = end_word;
					break;
				}
				const uint32_t found_w = (sw << 6) + static_cast<uint32_t>(std::countr_zero(smask));
				if (found_w >= end_word)
				{
					op_state.ie_scan_word = end_word;
					break;
				}
				uint64_t word = bitset[found_w];
				if (found_w == last_partial_word && rem_bits != 0)
					word &= last_word_mask;
				op_state.ie_scan_word = found_w + 1u;
				if (word == 0)
					continue;
				op_state.ie_scan_mask = word;
			}

			const uint32_t cur_w = op_state.ie_scan_word - 1u;
			while (op_state.ie_scan_mask != 0 &&
			       out.count + batch_count < PIPELINE_DEFAULT_CHUNK_SIZE)
			{
				const uint32_t bit = static_cast<uint32_t>(std::countr_zero(op_state.ie_scan_mask));
				op_state.ie_scan_mask &= (op_state.ie_scan_mask - 1u);
				const uint32_t j = (cur_w << 6) + bit;
				const uint32_t b = sorted_l2[j];
				const uint8_t *build_row = TupleDataCollectionGetRowConst(build_rows, b);
				if (has_join_filter &&
				    !EvaluateRangeJoinFilter(ctx, filter_inputs_, n_filter_inputs_,
				                             op_state.filter_eval, in, p,
				                             build_layout, build_rows, build_row,
				                             *op_state.filter_chunk))
					continue;
				matched_probe_rows[batch_count] = p;
				matched_build_rows[batch_count] = build_row;
				matched_build_tdcs[batch_count] = build_rows;
				++batch_count;
			}
		}

		if (op_state.ie_scan_mask == 0 && op_state.ie_scan_word >= end_word)
		{
			op_state.ie_have_probe_pos = false;
			++op_state.ie_probe_idx;
		}
	}

	flush_batch();

	if (op_state.ie_probe_idx >= op_state.sorted_probe_count)
	{
		op_state.active_chunk = false;
		op_state.ie_probe_idx = 0;
		op_state.ie_have_probe_pos = false;
		op_state.current_input_drained = (out.count > 0);
	}
	return out.count > 0 ? OperatorResultType::HAVE_MORE_OUTPUT : OperatorResultType::NEED_MORE_INPUT;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
