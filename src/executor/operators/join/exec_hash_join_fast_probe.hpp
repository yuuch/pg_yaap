#pragma once

#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"

#include <cstdint>
#include <vector>

#include "operators/join/hash_join_shared_state.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "common/pipeline_types.hpp"

namespace pg_yaap {
namespace pipeline {

struct HashJoinResolvedOutputColumn {
	HashJoinOutputSide side = HashJoinOutputSide::LEFT;
	uint16_t input_chunk_slot = 0;
	yaap::core::PhysicalType storage_phys = yaap::core::PhysicalType::INT32;
	uint16_t output_chunk_slot = 0;
	uint8_t flags = kHashJoinOutFlagNone;
	uint16_t right_col_idx = UINT16_MAX;
	const TdcColumnDesc *right_col = nullptr;
	const TupleDataLayout *right_layout = nullptr;

	constexpr bool is_valid() const noexcept
	{
		return (flags & kHashJoinOutFlagValid) != 0;
	}
	constexpr bool is_decimal() const noexcept
	{
		return (storage_phys == yaap::core::PhysicalType::INT64 ||
				storage_phys == yaap::core::PhysicalType::INT128) &&
			(flags & kHashJoinOutFlagDecimal) != 0;
	}
};

enum class HashJoinFastProbeMode : uint8_t {
	UNINITIALIZED   = 0,
	DISABLED        = 1,
	BATCH           = 2,
	INNER_AND_BATCH = 3,
};

enum class HashJoinFastKeyKind : uint8_t {
	NONE    = 0,
	INT32_1 = 1,
	INT64_1 = 2,
	INT32_2 = 3,
};

struct HashJoinFastProbeState {
	explicit HashJoinFastProbeState(YaapMemoryContext mcxt)
		: resolved_output_columns(PgMemoryContextAllocator<HashJoinResolvedOutputColumn>(mcxt))
	{
	}

	HashJoinFastProbeMode probe_mode = HashJoinFastProbeMode::UNINITIALIZED;
	HashJoinFastKeyKind key_kind = HashJoinFastKeyKind::NONE;
	uint16_t probe_chunk_slot = 0;
	uint16_t probe_chunk_slot2 = 0;
	uint16_t build_key_offset = 0;
	uint16_t build_key_offset2 = 0;
	uint16_t output_column_count = 0;
	HashJoinMatchMode join_mode = HashJoinMatchMode::INNER;
	bool needs_build_row = true;
	const TupleDataLayout *build_key_layout = nullptr;
	PgVector<HashJoinResolvedOutputColumn> resolved_output_columns;

	bool IsInitialized() const noexcept
	{
		return probe_mode != HashJoinFastProbeMode::UNINITIALIZED;
	}
	bool FastInnerEnabled() const noexcept
	{
		return probe_mode == HashJoinFastProbeMode::INNER_AND_BATCH;
	}
	bool FastBatchEnabled() const noexcept
	{
		return probe_mode == HashJoinFastProbeMode::BATCH ||
		       probe_mode == HashJoinFastProbeMode::INNER_AND_BATCH;
	}
};

struct HashJoinProbeCursorState {
	bool active_probe = false;
	bool current_input_drained = false;
	uint16_t probe_row_idx = 0;
	uint32_t build_row_idx = UINT32_MAX;
	bool have_build_cursor = false;
	uint16_t probe_salt = 0;
	bool probe_matched = false;
	bool probe_key_null = false;
	uint32_t partition_id = UINT32_MAX;
};

struct HashJoinSimpleBatchFilter {
	bool active = false;
	bool is_int64 = false;
	yaap::core::CmpKind cmp_op = yaap::core::CmpKind::EQ;
	uint16_t probe_slot = 0;
	uint16_t build_col_offset = 0;
	uint16_t build_col_idx = UINT16_MAX;
	const TupleDataLayout *build_layout = nullptr;
};

void InitializeHashJoinFastProbeState(HashJoinFastProbeState &state,
				      const HashJoinOutputColumnDesc *output_columns,
				      uint16_t output_column_count,
				      const TupleDataLayout *build_row_layout,
				      const TupleDataLayout *probe_layout,
				      const TupleDataLayout *build_key_layout,
				      HashJoinMatchMode join_mode,
				      bool has_residual_filter,
				      bool allow_simple_filter = false);

void CopyRowsByResolvedMappingBatch(const PipelineChunk &left_chunk,
				    const uint16_t *left_row_indices,
				    const TupleDataCollection *const *right_tdcs,
				    const uint8_t *const *right_rows,
				    const HashJoinResolvedOutputColumn *resolved_columns,
				    uint16_t output_column_count,
				    PipelineChunk &out,
				    uint16_t out_row_base,
				    uint16_t batch_count,
				    bool uniform_right_row = false);

void CopyUnmatchedBuildRow(const TupleDataCollection *right_tdc,
				   const uint8_t *right_row,
				   const HashJoinResolvedOutputColumn *resolved_columns,
				   uint16_t output_column_count,
				   PipelineChunk &out,
				   uint16_t out_row_idx);

void CopyUnmatchedBuildRowsBatch(const TupleDataCollection *const *right_tdcs,
				 const uint8_t *const *right_rows,
				 const HashJoinResolvedOutputColumn *resolved_columns,
				 uint16_t output_column_count,
				 PipelineChunk &out,
				 uint16_t out_row_base,
				 uint16_t batch_count);

bool TryFastInnerJoinProbe(ExecCtx &ctx,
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
			   uint32_t &matched_rows);

bool TryFastBatchHashJoinProbe(ExecCtx &ctx,
			       const HashJoinFastProbeState &state,
			       uint32_t batch_row_count,
			       uint64_t partition_mask,
			       const uint32_t *bucket_offsets,
			       const uint32_t *bucket_masks,
			       uint8_t build_partition_shift,
			       uint32_t build_partition_mask,
			       const YaapAtomicU32 *batch_heads,
			       const uint32_t *links,
			       const uint16_t *salts,
			       const HashJoinBatchRowRef *key_refs,
			       const HashJoinBatchRowRef *row_refs,
			       YaapAtomicU32 *matched_bitmap,
			       YaapAtomicU32 *matched_build_rows_counter,
			       TupleDataCollection *const *segment_tdcs,
			       const uint32_t *segment_caps,
			       uint32_t segment_count,
			       const PipelineChunk &in,
			       PipelineChunk &out,
			       HashJoinProbeCursorState &cursor,
			       uint32_t &matched_rows,
			       const HashJoinSimpleBatchFilter *simple_filter = nullptr,
			       bool perfect_hash = false,
			       int64_t perfect_min_key = 0,
			       uint32_t perfect_range = 0,
			       bool perfect_has_duplicates = true);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
