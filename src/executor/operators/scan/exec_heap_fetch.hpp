#pragma once

extern "C" {
#include "postgres.h"
#include "storage/block.h"
#include "utils/rel.h"
}

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "vector/data_chunk_deform.hpp"
#include "vector/pg_data_chunk.hpp"

namespace pg_yaap {
namespace pipeline {

class HeapFetchOperatorState final : public OperatorState {
public:
	struct PartFetchCache {
		explicit PartFetchCache(MemoryContext mcxt)
			: deform_program(mcxt)
		{
		}

		Relation                            rel = nullptr;
		TupleDesc                           tupdesc = nullptr;
		DeformProgram                       deform_program;
		std::unique_ptr<DataChunkDeformer>  deformer;
		void                               *jit_context = nullptr;
		uint64_t                            fetched_rows = 0;
		bool                                jit_checked = false;
		bool                                initialized = false;
	};

	explicit HeapFetchOperatorState(MemoryContext mcxt)
		: single_cache(mcxt),
		  part_caches(PgMemoryContextAllocator<PartFetchCache>(mcxt)),
		  cols_data(PgMemoryContextAllocator<void *>(mcxt)),
		  cols_validity(PgMemoryContextAllocator<ValidityMask<DEFAULT_CHUNK_SIZE> *>(mcxt))
	{
	}

	bool                                        current_input_drained = false;
	PartFetchCache                              single_cache;
	PgVector<PartFetchCache>                    part_caches;
	PgVector<void *>                            cols_data;
	PgVector<ValidityMask<DEFAULT_CHUNK_SIZE> *> cols_validity;

	~HeapFetchOperatorState() override;
};

/*
 * Post-TopN Late Materialization operator (`SeqScan -> [Filter] -> TopN -> ExecHeapFetch`).
 *
 * Consumes narrow Top-N chunks containing a packed 64-bit query-local `HeapRowRef`
 * `(part_idx, blkno, offnum)`, sorts requests by `(part_idx, blkno, offnum)` so each
 * distinct Heap buffer is pinned once, validates tuple visibility under the active
 * MVCC snapshot while holding `BUFFER_LOCK_SHARE`, releases the content lock while
 * retaining the buffer pin (allowing external TOAST fetches via `pg_detoast_datum_packed`),
 * and deforms the deferred attributes directly into their original output row positions
 * to preserve exact Top-N sort order.
 */
class ExecHeapFetch final : public ExecOperator {
public:
	ExecHeapFetch(Oid relid,
	              const SchemaDescriptor *fetch_schema,
	              uint16_t rowref_chunk_slot,
	              bool is_partitioned = false,
	              std::span<const SeqScanPartitionDesc> partitions = {})
		: ExecOperator(ExecOperatorType::HEAP_FETCH)
		, relid_(relid)
		, fetch_schema_(fetch_schema)
		, rowref_chunk_slot_(rowref_chunk_slot)
		, is_partitioned_(is_partitioned)
		, partitions_(partitions.data())
		, n_partitions_(static_cast<uint32_t>(partitions.size()))
	{}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return false; }
	bool SupportsInPlace() const override { return true; }
	bool AcceptsEncodedVectors() const override { return false; }

	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType Execute(ExecCtx &ctx,
	                           PipelineChunk &in,
	                           PipelineChunk &out,
	                           OperatorState &state) override;
	OperatorResultType ExecuteInPlace(ExecCtx &ctx,
	                                  PipelineChunk &chunk,
	                                  OperatorState &state) override;

private:
	HeapFetchOperatorState::PartFetchCache &GetOrOpenPartitionCache(
		HeapFetchOperatorState &op_state,
		uint16_t part_idx,
		MemoryContext mcxt) const;

	Oid                         relid_ = InvalidOid;
	const SchemaDescriptor     *fetch_schema_ = nullptr;
	uint16_t                    rowref_chunk_slot_ = 0;
	bool                        is_partitioned_ = false;
	const SeqScanPartitionDesc *partitions_ = nullptr;
	uint32_t                    n_partitions_ = 0;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
