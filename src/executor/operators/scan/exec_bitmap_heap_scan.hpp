#pragma once

/*
 * operators/scan/exec_bitmap_heap_scan.hpp
 *
 * Phase 1: Parallel Vectorized Bitmap Heap Scan (ExecBitmapHeapScan).
 *
 * Executes as a two-wave Source operator via HasMultiWaveSource():
 *   - Wave 0 (EventAction::OPERATOR_WORK): builds the DSA-backed TIDBitmap
 *     recursively over BITMAP_AND / BITMAP_OR / INDEX_LEAF trees (parallelized
 *     across partitions for partitioned tables) and prepares shared iteration
 *     via tbm_prepare_shared_iterate().
 *   - Wave 1 (EventAction::PIPELINE_RUN): attaches parallel workers to the
 *     shared TBMIterator + PostgreSQL 18 ReadStream, handles both Exact
 *     (HOT-chain aware via heap_hot_search_buffer) and Lossy/Recheck pages
 *     (full page visibility + SSI PredicateLockTID + recheck_filter_program),
 *     applies HashJoin Runtime Filters, and deforms surviving tuples directly
 *     into columnar DataChunks (with LLVM JIT deformer support).
 */

extern "C" {
#include "postgres.h"
#include "access/relscan.h"
#include "nodes/tidbitmap.h"
#include "port/atomics.h"
#include "postgres/compat/pg_scan_compat.h"
#include "storage/block.h"
#include "utils/dsa.h"
#include "utils/rel.h"
struct HeapScanDescData;
}

#include <memory>
#include <span>
#include <vector>

#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/pipeline_expr_eval.hpp"
#include "vector/data_chunk_deform.hpp"
#include "vector/llvmjit_deform_datachunk.h"
#include "vector/pg_data_chunk.hpp"

namespace pg_yaap::pipeline {

struct BitmapScanPartitionRuntimeState {
	dsa_pointer shared_tbm_dp;
	BlockNumber nblocks;
	uint8_t     tbm_empty;
	uint8_t     _pad[3];
};

struct BitmapScanSharedPayload {
	dsa_pointer      shared_tbm_dp;
	pg_atomic_uint64 exact_pages;
	pg_atomic_uint64 lossy_pages;
	pg_atomic_uint32 next_partition;
	BlockNumber      total_blocks;
	uint32_t         n_partitions;
	uint32_t         estimated_heap_pages;
	uint8_t          wave_phase;
	uint8_t          tbm_empty;
	uint8_t          claim_partitions_atomically;
	uint8_t          _pad;
};

inline size_t
BitmapScanPartitionStatesOffset() noexcept
{
	const size_t align = alignof(BitmapScanPartitionRuntimeState);
	return (sizeof(BitmapScanSharedPayload) + align - 1) & ~(align - 1);
}

inline BitmapScanPartitionRuntimeState *
BitmapScanPartitionStates(BitmapScanSharedPayload *payload) noexcept
{
	if (payload == nullptr || payload->n_partitions == 0)
		return nullptr;
	return reinterpret_cast<BitmapScanPartitionRuntimeState *>(
		reinterpret_cast<char *>(payload) + BitmapScanPartitionStatesOffset());
}

class BitmapHeapScanGlobalState final : public GlobalSourceState {
public:
	dsa_area                *dsa = nullptr;
	BitmapScanSharedPayload *shared = nullptr;
	dsa_pointer              shared_payload_dp = InvalidDsaPointer;
	uint32                   max_threads = 1;
};

namespace scan_detail {
#ifndef PG_YAAP_ACTIVE_SCAN_RUNTIME_FILTER_DEFINED
#define PG_YAAP_ACTIVE_SCAN_RUNTIME_FILTER_DEFINED
struct ActiveScanRuntimeFilter {
	const pg_atomic_uint64  *words = nullptr;
	uint32_t                 word_mask = 0;
	int64_t                  min_val = 0;
	int64_t                  max_val = 0;
	uint16_t                 attno = 0;
	int32_t                  attcacheoff = -1;
	yaap::core::PhysicalType storage_phys = yaap::core::PhysicalType::INT32;
	bool                     bloom_usable = false;
	bool                     has_minmax = false;
};
#endif
}  // namespace scan_detail

class BitmapHeapScanLocalState final : public LocalSourceState {
public:
	explicit BitmapHeapScanLocalState(MemoryContext mcxt)
		: proj_deform_program(mcxt),
		  residual_deform_program(mcxt),
		  recheck_deform_program(mcxt),
		  proj_cols_data(PgMemoryContextAllocator<void *>(mcxt)),
		  proj_cols_validity(PgMemoryContextAllocator<ValidityMask<DEFAULT_CHUNK_SIZE> *>(mcxt)),
		  residual_cols_data(PgMemoryContextAllocator<void *>(mcxt)),
		  residual_cols_validity(PgMemoryContextAllocator<ValidityMask<DEFAULT_CHUNK_SIZE> *>(mcxt)),
		  recheck_cols_data(PgMemoryContextAllocator<void *>(mcxt)),
		  recheck_cols_validity(PgMemoryContextAllocator<ValidityMask<DEFAULT_CHUNK_SIZE> *>(mcxt))
	{
	}

	Relation          rel = nullptr;
	HeapScanDescData *scan_desc = nullptr;
	PgYaapBitmapIter  bitmap_iter{};
	TupleDesc         scan_tupdesc = nullptr;
	uint32            page_visible_index = 0;
	bool              page_requires_recheck = false;
	bool              check_serializable = false;
	bool              exhausted = false;
	bool              runtime_filters_ready = false;
	uint32_t          next_partition_idx = 0;
	const int16_t    *attno_map = nullptr;
	uint16_t          attno_map_len = 0;

	scan_detail::ActiveScanRuntimeFilter active_runtime_filters[MAX_SEQ_SCAN_RUNTIME_FILTERS]{};
	uint8_t                              n_active_runtime_filters = 0;
	bool                                 runtime_filter_empty_shortcircuit = false;

	DeformProgram                        proj_deform_program;
	DeformProgram                        residual_deform_program;
	DeformProgram                        recheck_deform_program;
	bool                                 deform_programs_built = false;

	std::unique_ptr<DataChunkDeformer>   proj_deformer;
	std::unique_ptr<DataChunkDeformer>   residual_deformer;
	std::unique_ptr<DataChunkDeformer>   recheck_deformer;

	std::unique_ptr<DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>> filter_chunk;
	ExprEvalScratchState                 residual_eval{};
	ExprEvalScratchState                 recheck_eval{};

	void                                *proj_jit_context = nullptr;
	JitDeformFunc                        proj_jit_func = nullptr;
	JitDeformBatchFunc                   proj_jit_batch_func = nullptr;
	void                                *residual_jit_context = nullptr;
	JitDeformFunc                        residual_jit_func = nullptr;
	JitDeformBatchFunc                   residual_jit_batch_func = nullptr;

	PgVector<void *>                     proj_cols_data;
	PgVector<ValidityMask<DEFAULT_CHUNK_SIZE> *> proj_cols_validity;
	PgVector<void *>                     residual_cols_data;
	PgVector<ValidityMask<DEFAULT_CHUNK_SIZE> *> residual_cols_validity;
	PgVector<void *>                     recheck_cols_data;
	PgVector<ValidityMask<DEFAULT_CHUNK_SIZE> *> recheck_cols_validity;

	void ResetPartitionState() noexcept;

	~BitmapHeapScanLocalState() noexcept override
	{
		ResetPartitionState();
	}
};

class ExecBitmapHeapScan final : public ExecOperator {
public:
	ExecBitmapHeapScan(Oid relid,
	                   const void *plan_image_base,
	                   uint32_t plan_image_bytes,
	                   const SchemaDescriptor *output_schema,
	                   std::span<const FilterInputDesc> residual_filter_inputs,
	                   yaap::core::ExprProgram residual_filter_program,
	                   std::span<const FilterInputDesc> recheck_filter_inputs,
	                   yaap::core::ExprProgram recheck_filter_program,
	                   std::span<const BitmapNodeSpec> bitmap_nodes,
	                   uint32_t bitmap_root,
	                   uint32_t estimated_heap_pages,
	                   dsa_pointer shared_payload_dp,
	                   bool is_partitioned = false,
	                   std::span<const SeqScanPartitionDesc> partitions = {})
		: ExecOperator(ExecOperatorType::BITMAP_HEAP_SCAN)
		, relid_(relid)
		, plan_image_base_(plan_image_base)
		, plan_image_bytes_(plan_image_bytes)
		, output_schema_(output_schema)
		, residual_filter_inputs_(residual_filter_inputs.data())
		, n_residual_filter_inputs_(static_cast<uint16_t>(residual_filter_inputs.size()))
		, residual_filter_program_(std::move(residual_filter_program))
		, recheck_filter_inputs_(recheck_filter_inputs.data())
		, n_recheck_filter_inputs_(static_cast<uint16_t>(recheck_filter_inputs.size()))
		, recheck_filter_program_(std::move(recheck_filter_program))
		, bitmap_nodes_(bitmap_nodes.data())
		, n_bitmap_nodes_(static_cast<uint32_t>(bitmap_nodes.size()))
		, bitmap_root_(bitmap_root)
		, estimated_heap_pages_(estimated_heap_pages)
		, shared_payload_dp_(shared_payload_dp)
		, is_partitioned_(is_partitioned)
		, partitions_(partitions.data())
		, n_partitions_(static_cast<uint32_t>(partitions.size()))
	{}

	bool IsSource() const override { return true; }
	bool IsSink() const override { return false; }
	bool ParallelSource() const override { return true; }
	bool HasMultiWaveSource() const override { return true; }

	void                               InitializeSharedSourceState(ExecCtx &ctx) override;
	SourceWavePlan                     PlanNextSourceWave(ExecCtx &ctx,
	                                                      uint32_t max_prep_workers,
	                                                      uint32_t max_emit_workers,
	                                                      bool sink_saturated) override;
	void                               ExecuteOperatorWorkTask(ExecCtx &ctx,
	                                                           uint8_t op_work_kind,
	                                                           uint16_t generation,
	                                                           uint32_t task_index,
	                                                           uint32_t partition_id) override;
	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType                   GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;
	void                               ReleaseAtQueryEnd(ExecCtx &ctx) override;
	int                                MaxThreads(ExecCtx &ctx) const override;

	bool AttachRuntimeFilter(const SeqScanRuntimeFilterDesc &rf)
	{
		if (n_runtime_filters_ >= MAX_SEQ_SCAN_RUNTIME_FILTERS)
			return false;
		runtime_filters_[n_runtime_filters_++] = rf;
		return true;
	}

private:
	TIDBitmap *BuildBitmapSubtree(uint32_t node_idx,
	                              uint32_t partition_idx,
	                              dsa_area *target_dsa,
	                              TIDBitmap *or_target,
	                              MemoryContext build_mcxt,
	                              ExecCtx &ctx) const;

	bool OpenNextPartition(BitmapHeapScanLocalState &local,
	                       BitmapHeapScanGlobalState &global,
	                       ExecCtx &ctx) const;
	static void CloseCurrentPartition(BitmapHeapScanLocalState &local);

	Oid                         relid_ = InvalidOid;
	const void                 *plan_image_base_ = nullptr;
	uint32_t                    plan_image_bytes_ = 0;
	const SchemaDescriptor     *output_schema_ = nullptr;
	const FilterInputDesc      *residual_filter_inputs_ = nullptr;
	uint16_t                    n_residual_filter_inputs_ = 0;
	yaap::core::ExprProgram     residual_filter_program_;
	const FilterInputDesc      *recheck_filter_inputs_ = nullptr;
	uint16_t                    n_recheck_filter_inputs_ = 0;
	yaap::core::ExprProgram     recheck_filter_program_;
	const BitmapNodeSpec       *bitmap_nodes_ = nullptr;
	uint32_t                    n_bitmap_nodes_ = 0;
	uint32_t                    bitmap_root_ = 0;
	uint32_t                    estimated_heap_pages_ = 0;
	dsa_pointer                 shared_payload_dp_ = InvalidDsaPointer;
	bool                        is_partitioned_ = false;
	const SeqScanPartitionDesc *partitions_ = nullptr;
	uint32_t                    n_partitions_ = 0;
	SeqScanRuntimeFilterDesc    runtime_filters_[MAX_SEQ_SCAN_RUNTIME_FILTERS]{};
	uint8_t                     n_runtime_filters_ = 0;
};

}  // namespace pg_yaap::pipeline
