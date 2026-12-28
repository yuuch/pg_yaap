#pragma once

extern "C" {
#include "postgres.h"
#include "access/heapam.h"
#include "access/relscan.h"
#include "executor/execdesc.h"
#include "storage/block.h"
#include "storage/read_stream.h"
#include "utils/dsa.h"
#include "utils/rel.h"
}

#include <memory>
#include <span>

#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/pipeline_expr_eval.hpp"
#include "operators/scan/exec_seq_scan_read_stream.hpp"
#include "vector/pg_data_chunk.hpp"
#include "vector/data_chunk_deform.hpp"
#include "vector/llvmjit_deform_datachunk.h"

namespace pg_yaap {

namespace pipeline {

struct OpDescriptor;
struct SchemaDescriptor;

struct SeqScanPartitionRuntimeState {
	ParallelBlockTableScanDescData pbscan;
	BlockNumber                    nblocks;
	uint32_t                       _pad;
};

struct SeqScanSharedPayload {
	ParallelBlockTableScanDescData pbscan;
	BlockNumber                    total_blocks;
	uint32_t                       n_partitions;
	uint32_t                       sample_seed;
	uint32_t                       _sample_pad;
};

inline size_t
SeqScanPartitionStatesOffset() noexcept
{
	const size_t align = alignof(SeqScanPartitionRuntimeState);
	return (sizeof(SeqScanSharedPayload) + align - 1) & ~(align - 1);
}

inline SeqScanPartitionRuntimeState *
SeqScanPartitionStates(SeqScanSharedPayload *payload) noexcept
{
	if (payload == nullptr || payload->n_partitions == 0)
		return nullptr;
	return reinterpret_cast<SeqScanPartitionRuntimeState *>(
		reinterpret_cast<char *>(payload) + SeqScanPartitionStatesOffset());
}

class SeqScanGlobalState final : public GlobalSourceState {
public:
	dsa_area             *dsa = nullptr;
	SeqScanSharedPayload *shared = nullptr;
	dsa_pointer           shared_payload_dp = InvalidDsaPointer;
	uint32                max_threads = 1;
};

class SeqScanLocalState final : public LocalSourceState {
public:
	explicit SeqScanLocalState(MemoryContext mcxt)
		: proj_deform_program(mcxt),
		  filter_deform_program(mcxt),
		  proj_cols_data(PgMemoryContextAllocator<void *>(mcxt)),
		  proj_cols_validity(PgMemoryContextAllocator<ValidityMask<DEFAULT_CHUNK_SIZE> *>(mcxt)),
		  filter_cols_data(PgMemoryContextAllocator<void *>(mcxt)),
		  filter_cols_validity(PgMemoryContextAllocator<ValidityMask<DEFAULT_CHUNK_SIZE> *>(mcxt)),
		  prewhere_deform_program(mcxt),
		  late_filter_deform_program(mcxt),
		  prewhere_inputs(PgMemoryContextAllocator<FilterInputDesc>(mcxt)),
		  late_filter_inputs(PgMemoryContextAllocator<FilterInputDesc>(mcxt)),
		  single_pass_deform_program(mcxt),
		  single_pass_extra_bindings(PgMemoryContextAllocator<SinglePassExtraBinding>(mcxt)),
		  single_pass_cols_data(PgMemoryContextAllocator<void *>(mcxt)),
		  single_pass_cols_validity(PgMemoryContextAllocator<ValidityMask<DEFAULT_CHUNK_SIZE> *>(mcxt))
	{
	}

	Relation        rel = nullptr;
	HeapScanDesc    scan_desc = nullptr;
	ReadStream     *read_stream = nullptr;
	TupleDesc       scan_tupdesc = nullptr;
	uint32          page_visible_index = 0;
	bool            check_serializable = false;
	bool            exhausted = false;
	bool            diag_first_call_logged = false;
	bool            runtime_filters_ready = false;
	SeqScanReadStreamState read_stream_state{};
	uint32_t        next_partition_idx = 0;
	uint32_t        current_partition_idx = 0;
	const int16_t  *attno_map = nullptr;
	uint16_t        attno_map_len = 0;
	bool            bernoulli_sample_active = false;
	uint64_t        sample_cutoff = 0;
	uint32_t        sample_seed = 0;

	enum class RuntimeFilterState : uint8_t {
		UNDECIDED = 0,
		ACTIVE    = 1,
		DISABLED  = 2,
	};

	struct ActiveRuntimeFilter {
		const pg_atomic_uint64 *words = nullptr;
		uint32_t word_mask = 0;
		int64_t  min_val = 0;
		int64_t  max_val = 0;
		uint32_t eval_rows = 0;
		uint32_t pass_rows = 0;
		uint32_t skip_rows = 0;
		uint16_t attno = 0;
		int32_t  attcacheoff = -1;
		yaap::core::PhysicalType storage_phys = yaap::core::PhysicalType::INT32;
		bool     bloom_usable = false;
		bool     has_minmax = false;
		RuntimeFilterState state = RuntimeFilterState::UNDECIDED;
	};
	ActiveRuntimeFilter active_runtime_filters[MAX_SEQ_SCAN_RUNTIME_FILTERS]{};
	uint8_t          n_active_runtime_filters = 0;
	bool             all_runtime_filters_disabled = false;
	bool             runtime_filter_empty_shortcircuit = false;
	uint32_t         runtime_filter_reprobe_rows = 0;
	uint32_t         rf_word_idxs[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint64_t         rf_word_masks[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint16_t         rf_cand_pos[PIPELINE_DEFAULT_CHUNK_SIZE];

	enum class TopNFilterState : uint8_t {
		OFF      = 0,
		ACTIVE   = 1,
		SLEEPING = 2,
	};

	struct ActiveTopNFilter {
		const pg_atomic_uint64  *global_worst_w0 = nullptr;
		uint32_t                 eval_rows = 0;
		uint32_t                 pass_rows = 0;
		uint32_t                 skip_rows = 0;
		uint16_t                 attno = 0;
		int32_t                  attcacheoff = -1;
		yaap::core::PhysicalType storage_phys = yaap::core::PhysicalType::INT32;
		bool                     asc = true;
		bool                     nulls_first = false;
		bool                     has_null = true;
		TopNFilterState          state = TopNFilterState::OFF;
	};
	ActiveTopNFilter active_topn_filter{};

	/* M-Q1-PERF B.1: split deform into qual-side (1-row scratch chunk, written
	 * at row 0 every tuple, evaluated inline) + projection-side (written at
	 * out.count and only advanced on qual survival). Kills nocachegetattr
	 * (15.4% of worker time) on rejected rows by short-circuiting projection
	 * deform after the qual fails. Both deformers JIT-compile via the same
	 * factory; gated by pg_yaap.jit. */
	DeformProgram                          proj_deform_program;
	DeformProgram                          filter_deform_program;
	bool                                   deform_programs_built = false;
	std::unique_ptr<DataChunkDeformer>     proj_deformer;
	std::unique_ptr<DataChunkDeformer>     filter_deformer;
	/* qual_chunk: heap-allocated 1024-row scratch (uses DataChunk's
	 * MemoryContext-backed operator new, ~600KB). Always written at row 0;
	 * size matches PIPELINE_DEFAULT_CHUNK_SIZE so it shares the existing
	 * deformer/JIT instantiation (no new template). The widened descriptor keeps
	 * clauses in a tiny fixed array, so we cache the per-clause dst columns once
	 * during build and then reuse them for every tuple. */
	std::unique_ptr<DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>> filter_chunk;
	ExprEvalScratchState                   filter_eval{};
	void                                  *proj_jit_context = nullptr;
	JitDeformFunc                          proj_jit_func = nullptr;
	JitDeformBatchFunc                     proj_jit_batch_func = nullptr;
	void                                  *filter_jit_context = nullptr;
	JitDeformFunc                          filter_jit_func = nullptr;
	JitDeformBatchFunc                     filter_jit_batch_func = nullptr;

	PgVector<void *>                       proj_cols_data;
	PgVector<ValidityMask<DEFAULT_CHUNK_SIZE> *> proj_cols_validity;
	PgVector<void *>                       filter_cols_data;
	PgVector<ValidityMask<DEFAULT_CHUNK_SIZE> *> filter_cols_validity;

	/* Two-stage PREWHERE deform split: when leading filter conjuncts touch only
	 * fixed-offset scalar columns while trailing conjuncts require varlena strings,
	 * NUMERIC decoding, or post-varlena offset walking, deform and evaluate the
	 * cheap prefix first and defer expensive filter deformation strictly to
	 * surviving tuple headers. */
	bool                                   use_prewhere_split = false;
	uint32_t                               prewhere_stage1_pass_rows = 0;
	DeformProgram                          prewhere_deform_program;
	DeformProgram                          late_filter_deform_program;
	std::unique_ptr<DataChunkDeformer>     prewhere_deformer;
	std::unique_ptr<DataChunkDeformer>     late_filter_deformer;
	ExprEvalScratchState                   prewhere_eval{};
	ExprEvalScratchState                   late_filter_eval{};
	PgVector<FilterInputDesc>              prewhere_inputs;
	PgVector<FilterInputDesc>              late_filter_inputs;
	void                                  *prewhere_jit_context = nullptr;
	JitDeformFunc                          prewhere_jit_func = nullptr;
	JitDeformBatchFunc                     prewhere_jit_batch_func = nullptr;
	void                                  *late_filter_jit_context = nullptr;
	JitDeformFunc                          late_filter_jit_func = nullptr;
	JitDeformBatchFunc                     late_filter_jit_batch_func = nullptr;

	/* Adaptive single-pass deform: when filter survival rate >= 60% after
	 * 512 evaluated rows, fuse projection + non-overlapping filter columns into
	 * one JIT deformer pass into `out`, run EvalExprProgramSelect once per
	 * chunk, and emit a lazy SelectionVector (`out.sel`) instead of two-pass
	 * deform. */
	struct SinglePassExtraBinding {
		uint16_t                 chunk_slot = 0;
		yaap::core::PhysicalType storage_phys = yaap::core::PhysicalType::INT32;
	};
	uint32_t                               adaptive_eval_rows = 0;
	uint32_t                               adaptive_pass_rows = 0;
	bool                                   adaptive_decision_made = false;
	bool                                   use_single_pass_deform = false;
	DeformProgram                          single_pass_deform_program;
	std::unique_ptr<DataChunkDeformer>     single_pass_deformer;
	ExprEvalScratchState                   single_pass_filter_eval{};
	PgVector<SinglePassExtraBinding>       single_pass_extra_bindings;
	PgVector<void *>                       single_pass_cols_data;
	PgVector<ValidityMask<DEFAULT_CHUNK_SIZE> *> single_pass_cols_validity;
	void                                  *single_pass_jit_context = nullptr;
	JitDeformFunc                          single_pass_jit_func = nullptr;
	JitDeformBatchFunc                     single_pass_jit_batch_func = nullptr;

	void ResetPartitionState() noexcept;

	~SeqScanLocalState() noexcept override
	{
		ResetPartitionState();
	}
};

class ExecSeqScan final : public ExecOperator {
public:
	ExecSeqScan(Oid relid,
	                const SchemaDescriptor *output_schema,
	                std::span<const FilterInputDesc> filter_inputs,
	                yaap::core::ExprProgram filter_program,
	                dsa_pointer shared_payload_dp,
	                bool is_partitioned = false,
	                std::span<const SeqScanPartitionDesc> partitions = {})
		: ExecOperator(ExecOperatorType::SEQ_SCAN)
		, relid_(relid)
		, output_schema_(output_schema)
		, filter_inputs_(filter_inputs.data())
		, n_filter_inputs_(static_cast<uint16_t>(filter_inputs.size()))
		, filter_program_(std::move(filter_program))
		, shared_payload_dp_(shared_payload_dp)
		, is_partitioned_(is_partitioned)
		, partitions_(partitions.data())
		, n_partitions_(static_cast<uint32_t>(partitions.size()))
	{}

	bool IsSource() const override { return true; }
	bool IsSink() const override { return false; }
	bool ParallelSource() const override { return true; }

	void                               InitializeSharedSourceState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType                   GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;
	int                                MaxThreads(ExecCtx &ctx) const override;

	Oid                         relid() const { return relid_; }
	const SchemaDescriptor     *output_schema() const { return output_schema_; }
	const FilterInputDesc      *filter_inputs() const { return filter_inputs_; }
	uint16_t                    n_filter_inputs() const { return n_filter_inputs_; }
	const yaap::core::ExprProgram &filter_program() const { return filter_program_; }
	dsa_pointer                 shared_payload_dp() const { return shared_payload_dp_; }
	bool                        is_partitioned() const { return is_partitioned_; }
	const SeqScanPartitionDesc *partitions() const { return partitions_; }
	uint32_t                    n_partitions() const { return n_partitions_; }
	uint8_t                     n_runtime_filters() const { return n_runtime_filters_; }
	SeqScanRuntimeFilterDesc runtime_filter(uint8_t idx) const {
		return idx < MAX_SEQ_SCAN_RUNTIME_FILTERS ? runtime_filters_[idx] : SeqScanRuntimeFilterDesc{};
	}
	bool AttachRuntimeFilter(const SeqScanRuntimeFilterDesc &rf) {
		if (n_runtime_filters_ >= MAX_SEQ_SCAN_RUNTIME_FILTERS)
			return false;
		runtime_filters_[n_runtime_filters_++] = rf;
		return true;
	}
	struct TopNFilterBinding {
		const SharedChannelState *channel = nullptr;
		uint16_t                  attno = 0;
		yaap::core::PhysicalType  storage_phys = yaap::core::PhysicalType::INT32;
		bool                      asc = true;
		bool                      nulls_first = false;
		bool                      has_null = true;
		bool                      enabled = false;
		bool                      is_hash_agg_channel = false;
	};
	void AttachTopNFilter(const TopNFilterBinding &tf) {
		topn_filter_ = tf;
	}
	void SetRowRefOutput(bool enabled, uint16_t chunk_slot) {
		emit_rowref_ = enabled;
		rowref_chunk_slot_ = chunk_slot;
	}
	bool emit_rowref() const { return emit_rowref_; }
	uint16_t rowref_chunk_slot() const { return rowref_chunk_slot_; }
	void SetTableSample(TableSampleModeDesc mode, uint64_t cutoff, bool has_seed, uint32_t seed) {
		sample_mode_ = mode;
		sample_cutoff_ = cutoff;
		sample_has_seed_ = has_seed;
		sample_seed_ = seed;
	}
	TableSampleModeDesc sample_mode() const { return sample_mode_; }
	uint64_t sample_cutoff() const { return sample_cutoff_; }
	bool sample_has_seed() const { return sample_has_seed_; }
	uint32_t sample_seed() const { return sample_seed_; }

private:
	bool OpenNextPartition(SeqScanLocalState &local, SeqScanGlobalState &global, ExecCtx &ctx) const;
	static void CloseCurrentPartition(SeqScanLocalState &local);

	Oid                         relid_;
	const SchemaDescriptor     *output_schema_ = nullptr;
	const FilterInputDesc      *filter_inputs_ = nullptr;
	uint16_t                    n_filter_inputs_;
	yaap::core::ExprProgram     filter_program_;
	dsa_pointer                 shared_payload_dp_;
	bool                        is_partitioned_ = false;
	const SeqScanPartitionDesc *partitions_ = nullptr;
	uint32_t                    n_partitions_ = 0;
	SeqScanRuntimeFilterDesc    runtime_filters_[MAX_SEQ_SCAN_RUNTIME_FILTERS]{};
	uint8_t                     n_runtime_filters_ = 0;
	TopNFilterBinding           topn_filter_{};
	bool                        emit_rowref_ = false;
	uint16_t                    rowref_chunk_slot_ = 0;
	TableSampleModeDesc         sample_mode_ = TableSampleModeDesc::NONE;
	bool                        sample_has_seed_ = false;
	uint32_t                    sample_seed_ = 0;
	uint64_t                    sample_cutoff_ = 0;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
