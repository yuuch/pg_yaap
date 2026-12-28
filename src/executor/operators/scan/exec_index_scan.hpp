#pragma once

/*
 * operators/scan/exec_index_scan.hpp
 *
 * Phase 2 & Phase 3: Vectorized Parallel Index Scan, Index-Only Scan, and
 * Order-Preserving Index Scan (ExecIndexScan).
 *
 * Modes supported in one unified operator:
 *   1. Parallel Index Scan (is_index_only_ == false, preserves_order_ == false):
 *      Coordinates multi-worker B-tree scans via ParallelIndexScanDescData in DSA,
 *      reuses pinned heap buffers across consecutive same-block TIDs, resolves
 *      HOT chains + SSI conflict checks via heap_hot_search_buffer(), and batches
 *      deforming into columnar DataChunks (with LLVM JIT support).
 *   2. Parallel Index-Only Scan (is_index_only_ == true, preserves_order_ == false):
 *      Checks VM_ALL_VISIBLE with cached visibility-map buffer pin, acquires
 *      page-level SSI predicate locks when skipping heap fetches, falls back to
 *      heap_hot_search_buffer() on non-all-visible pages, and deforms directly
 *      from IndexTuple into DataChunks.
 *   3. Order-Preserving Index / Index-Only Scan (preserves_order_ == true):
 *      Reports ParallelSource() == false so TaskScheduler runs a single ordered
 *      task (forward or backward B-tree scan), streaming tuples in exact sort
 *      order straight into downstream ExecLimit (early sink_saturated stop) or
 *      OutputSink without an intermediate ExecOrder / ExecTopN breaker.
 */

extern "C" {
#include "postgres.h"
#include "access/genam.h"
#include "access/itup.h"
#include "access/relscan.h"
#include "access/sdir.h"
#include "access/visibilitymap.h"
#include "storage/block.h"
#include "storage/buf.h"
#include "utils/dsa.h"
#include "utils/rel.h"
}

#include <cstdint>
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

struct IndexScanPartitionRuntimeState {
	dsa_pointer pscan_dp;
	BlockNumber nblocks;
	uint32_t    _pad;
};

struct IndexScanSharedPayload {
	dsa_pointer      pscan_dp;
	pg_atomic_uint64 heap_fetches;
	pg_atomic_uint32 next_partition;
	BlockNumber      total_blocks;
	uint32_t         n_partitions;
	uint32_t         max_workers;
	uint8_t          claim_partitions_atomically;
	uint8_t          _pad[3];
};

inline size_t
IndexScanPartitionStatesOffset() noexcept
{
	const size_t align = alignof(IndexScanPartitionRuntimeState);
	return (sizeof(IndexScanSharedPayload) + align - 1) & ~(align - 1);
}

inline IndexScanPartitionRuntimeState *
IndexScanPartitionStates(IndexScanSharedPayload *payload) noexcept
{
	if (payload == nullptr || payload->n_partitions == 0)
		return nullptr;
	return reinterpret_cast<IndexScanPartitionRuntimeState *>(
		reinterpret_cast<char *>(payload) + IndexScanPartitionStatesOffset());
}

class IndexScanGlobalState final : public GlobalSourceState {
public:
	dsa_area               *dsa = nullptr;
	IndexScanSharedPayload *shared = nullptr;
	dsa_pointer             shared_payload_dp = InvalidDsaPointer;
	uint32                  max_threads = 1;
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

class IndexScanLocalState final : public LocalSourceState {
public:
	explicit IndexScanLocalState(MemoryContext mcxt)
		: scan_keys(PgMemoryContextAllocator<ScanKeyData>(mcxt)),
		  heap_proj_program(mcxt),
		  heap_residual_program(mcxt),
		  heap_recheck_program(mcxt),
		  idx_proj_program(mcxt),
		  idx_residual_program(mcxt),
		  idx_recheck_program(mcxt),
		  proj_cols_data(PgMemoryContextAllocator<void *>(mcxt)),
		  proj_cols_validity(PgMemoryContextAllocator<ValidityMask<DEFAULT_CHUNK_SIZE> *>(mcxt)),
		  residual_cols_data(PgMemoryContextAllocator<void *>(mcxt)),
		  residual_cols_validity(PgMemoryContextAllocator<ValidityMask<DEFAULT_CHUNK_SIZE> *>(mcxt)),
		  recheck_cols_data(PgMemoryContextAllocator<void *>(mcxt)),
		  recheck_cols_validity(PgMemoryContextAllocator<ValidityMask<DEFAULT_CHUNK_SIZE> *>(mcxt)),
		  itup_staging_buf(PgMemoryContextAllocator<uint8_t>(mcxt))
	{
	}

	yaap::postgres::ScopedMemoryContext key_mcxt;
	Relation                heap_rel = nullptr;
	Relation                index_rel = nullptr;
	IndexScanDesc           iscan = nullptr;
	TupleDesc               heap_tupdesc = nullptr;
	TupleDesc               index_tupdesc = nullptr;
	PgVector<ScanKeyData>   scan_keys;

	Buffer                  cached_heap_buf = InvalidBuffer;
	BlockNumber             cached_heap_blk = InvalidBlockNumber;
	Buffer                  vmbuf = InvalidBuffer;

	bool                    check_serializable = false;
	bool                    exhausted = false;
	bool                    runtime_filters_ready = false;
	uint32_t                next_partition_idx = 0;
	const int16_t          *attno_map = nullptr;
	uint16_t                attno_map_len = 0;

	scan_detail::ActiveScanRuntimeFilter active_runtime_filters[MAX_SEQ_SCAN_RUNTIME_FILTERS]{};
	uint8_t                              n_active_runtime_filters = 0;
	bool                                 runtime_filter_empty_shortcircuit = false;

	/* Heap-tuple deformers (used by INDEX_SCAN and xs_hitup fallback). */
	DeformProgram                        heap_proj_program;
	DeformProgram                        heap_residual_program;
	DeformProgram                        heap_recheck_program;
	std::unique_ptr<DataChunkDeformer>   heap_proj_deformer;
	std::unique_ptr<DataChunkDeformer>   heap_residual_deformer;
	std::unique_ptr<DataChunkDeformer>   heap_recheck_deformer;

	/* IndexTuple deformers (used by INDEX_ONLY_SCAN). */
	DeformProgram                        idx_proj_program;
	DeformProgram                        idx_residual_program;
	DeformProgram                        idx_recheck_program;
	std::unique_ptr<DataChunkDeformer>   idx_proj_deformer;
	std::unique_ptr<DataChunkDeformer>   idx_residual_deformer;
	std::unique_ptr<DataChunkDeformer>   idx_recheck_deformer;

	bool                                 deform_programs_built = false;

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

	/* Scratch arena for staging compact IndexTuple copies across leaf pages so
	 * residual filters evaluate in vectorized SIMD batches. */
	PgVector<uint8_t>                    itup_staging_buf;

	void ReleaseCachedHeapBuffer() noexcept;
	void ResetPartitionState() noexcept;

	~IndexScanLocalState() noexcept override
	{
		ResetPartitionState();
	}
};

class ExecIndexScan final : public ExecOperator {
public:
	ExecIndexScan(Oid relid,
	              Oid index_oid,
	              const void *plan_image_base,
	              uint32_t plan_image_bytes,
	              const SchemaDescriptor *output_schema,
	              std::span<const FilterInputDesc> residual_filter_inputs,
	              yaap::core::ExprProgram residual_filter_program,
	              std::span<const FilterInputDesc> recheck_filter_inputs,
	              yaap::core::ExprProgram recheck_filter_program,
	              std::span<const IndexScanKeySpec> index_keys,
	              std::span<const IndexOnlyColMapSpec> index_only_cols,
	              uint32_t estimated_heap_pages,
	              uint64_t estimated_index_rows,
	              bool is_index_only,
	              bool is_backward,
	              bool preserves_order,
	              dsa_pointer shared_payload_dp,
	              bool is_partitioned = false,
	              std::span<const IndexScanPartitionDesc> partitions = {})
		: ExecOperator(is_index_only ? ExecOperatorType::INDEX_ONLY_SCAN
		                             : ExecOperatorType::INDEX_SCAN)
		, relid_(relid)
		, index_oid_(index_oid)
		, plan_image_base_(plan_image_base)
		, plan_image_bytes_(plan_image_bytes)
		, output_schema_(output_schema)
		, residual_filter_inputs_(residual_filter_inputs.data())
		, n_residual_filter_inputs_(static_cast<uint16_t>(residual_filter_inputs.size()))
		, residual_filter_program_(std::move(residual_filter_program))
		, recheck_filter_inputs_(recheck_filter_inputs.data())
		, n_recheck_filter_inputs_(static_cast<uint16_t>(recheck_filter_inputs.size()))
		, recheck_filter_program_(std::move(recheck_filter_program))
		, index_keys_(index_keys.data())
		, n_index_keys_(static_cast<uint32_t>(index_keys.size()))
		, index_only_cols_(index_only_cols.data())
		, n_index_only_cols_(static_cast<uint32_t>(index_only_cols.size()))
		, estimated_heap_pages_(estimated_heap_pages)
		, estimated_index_rows_(estimated_index_rows)
		, is_index_only_(is_index_only)
		, is_backward_(is_backward)
		, preserves_order_(preserves_order)
		, shared_payload_dp_(shared_payload_dp)
		, is_partitioned_(is_partitioned)
		, partitions_(partitions.data())
		, n_partitions_(static_cast<uint32_t>(partitions.size()))
	{}

	bool IsSource() const override { return true; }
	bool IsSink() const override { return false; }
	/* Phase 3: order-preserving scans run on a single task to preserve total
	 * B-tree sort order without multi-worker chunk interleaving. */
	bool ParallelSource() const override { return !preserves_order_; }

	void                               InitializeSharedSourceState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType                   GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;
	void                               ReleaseAtQueryEnd(ExecCtx &ctx) override;
	int                                MaxThreads(ExecCtx &ctx) const override;

	bool AttachRuntimeFilter(const SeqScanRuntimeFilterDesc &rf)
	{
		if (is_index_only_ || n_runtime_filters_ >= MAX_SEQ_SCAN_RUNTIME_FILTERS)
			return false;
		runtime_filters_[n_runtime_filters_++] = rf;
		return true;
	}

private:
	uint32_t ComputeDesiredWorkers(const ExecCtx &ctx, BlockNumber total_blocks) const noexcept;
	void OpenScanRelationPair(IndexScanLocalState &local,
	                          IndexScanGlobalState &global,
	                          ExecCtx &ctx,
	                          Oid heap_oid,
	                          Oid idx_oid,
	                          dsa_pointer pscan_dp,
	                          const int16_t *attno_map,
	                          uint16_t attno_map_len) const;
	bool OpenNextPartition(IndexScanLocalState &local,
	                       IndexScanGlobalState &global,
	                       ExecCtx &ctx) const;

	SourceResultType GetDataHeapIndexScan(ExecCtx &ctx,
	                                      PipelineChunk &out,
	                                      IndexScanGlobalState &global,
	                                      IndexScanLocalState &local) const;
	SourceResultType GetDataIndexOnlyScan(ExecCtx &ctx,
	                                      PipelineChunk &out,
	                                      IndexScanGlobalState &global,
	                                      IndexScanLocalState &local) const;

	Oid                           relid_ = InvalidOid;
	Oid                           index_oid_ = InvalidOid;
	const void                   *plan_image_base_ = nullptr;
	uint32_t                      plan_image_bytes_ = 0;
	const SchemaDescriptor       *output_schema_ = nullptr;
	const FilterInputDesc        *residual_filter_inputs_ = nullptr;
	uint16_t                      n_residual_filter_inputs_ = 0;
	yaap::core::ExprProgram       residual_filter_program_;
	const FilterInputDesc        *recheck_filter_inputs_ = nullptr;
	uint16_t                      n_recheck_filter_inputs_ = 0;
	yaap::core::ExprProgram       recheck_filter_program_;
	const IndexScanKeySpec       *index_keys_ = nullptr;
	uint32_t                      n_index_keys_ = 0;
	const IndexOnlyColMapSpec    *index_only_cols_ = nullptr;
	uint32_t                      n_index_only_cols_ = 0;
	uint32_t                      estimated_heap_pages_ = 0;
	uint64_t                      estimated_index_rows_ = 0;
	bool                          is_index_only_ = false;
	bool                          is_backward_ = false;
	bool                          preserves_order_ = false;
	dsa_pointer                   shared_payload_dp_ = InvalidDsaPointer;
	bool                          is_partitioned_ = false;
	const IndexScanPartitionDesc *partitions_ = nullptr;
	uint32_t                      n_partitions_ = 0;
	SeqScanRuntimeFilterDesc      runtime_filters_[MAX_SEQ_SCAN_RUNTIME_FILTERS]{};
	uint8_t                       n_runtime_filters_ = 0;
};

}  // namespace pg_yaap::pipeline
