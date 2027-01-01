#pragma once

/*
 * runtime/recursive/recursive_iteration.hpp
 *
 * Compiler-independent recursive CTE fixpoint iteration engine:
 *   - RecursiveSpoolOps: stateless function-pointer table for shared-memory
 *     spool creation, row count query, chain copy-append, chunk streaming,
 *     lazy chunk writing, and retirement (keeps runtime/ decoupled from
 *     operators/).
 *   - RecursiveSpoolTracker: RAII tracker for retained spools and per-iteration
 *     shared-memory allocations across multi-epoch execution.
 *   - ExecuteRecursiveFixpoint: executes Round 0 anchor + iterative UNION ALL
 *     or UNION (RecursiveSeenSet dedup) fixpoint rounds with optional outer
 *     constant LIMIT+OFFSET row cap.
 */

#include <cstdint>
#include <memory>

#include "common/callable_ref.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/memory.hpp"
#include "common/pipeline_types.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/epoch_runner.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap::pipeline::recursive {

using pg_yaap::pipeline::kEpochOutputSpoolExternalKey;

class AbstractSpoolWriter : public PgMemoryContextObject {
public:
	virtual ~AbstractSpoolWriter() = default;
	virtual void WriteChunk(PipelineChunk &chunk) = 0;
	virtual void Finish() = 0;
};

struct RecursiveSpoolOps {
	YaapShmemPtr (*create_retained_spool)(YaapShmemArea *dsa) = nullptr;
	uint64_t (*get_total_rows)(YaapShmemArea *dsa, YaapShmemPtr spool_dp) = nullptr;
	void (*append_chains_copy)(YaapShmemArea *dsa, YaapShmemPtr dst_dp, YaapShmemPtr src_dp) = nullptr;
	void (*retire_spool_segments)(ExecCtx &ctx, YaapShmemPtr spool_dp) = nullptr;
	void (*free_chain_nodes_only)(YaapShmemArea *dsa, YaapShmemPtr spool_dp) = nullptr;
	std::unique_ptr<AbstractSpoolWriter> (*create_lazy_writer)(
	    ExecCtx &ctx,
	    const TupleDataLayout &layout,
	    YaapShmemPtr layout_dp,
	    YaapShmemPtr spool_dp) = nullptr;
	void (*stream_spool_chunks)(
	    ExecCtx &ctx,
	    YaapShmemArea *dsa,
	    const TupleDataLayout *layout,
	    YaapShmemPtr layout_dp,
	    YaapShmemPtr spool_dp,
	    CallableRef<void(PipelineChunk &)> on_chunk) = nullptr;
};

struct TrackedSpool {
	YaapShmemPtr payload_dp = kInvalidShmemPtr;
	bool owns_segments = true;
};

class RecursiveSpoolTracker {
public:
	RecursiveSpoolTracker(PipelineEpochRunner &runner, const RecursiveSpoolOps &ops)
		: runner_(runner),
		  ops_(ops),
		  tracked_spools_(PgMemoryContextAllocator<TrackedSpool>(runner.leader_mcxt())),
		  tracked_dsa_allocs_(PgMemoryContextAllocator<YaapShmemPtr>(runner.leader_mcxt())) {}

	~RecursiveSpoolTracker() noexcept { RetireAllTracked(); }

	RecursiveSpoolTracker(const RecursiveSpoolTracker &) = delete;
	RecursiveSpoolTracker &operator=(const RecursiveSpoolTracker &) = delete;

	void TrackDsaAlloc(YaapShmemPtr dp);
	YaapShmemPtr AllocRetainedSpool(bool owns_segments = true);
	void MarkSpoolBorrowedSegments(YaapShmemPtr dp);
	void RetireSpoolNow(YaapShmemPtr dp);
	void RetireAllTracked() noexcept;

	PipelineEpochRunner &runner() noexcept { return runner_; }
	const RecursiveSpoolOps &ops() const noexcept { return ops_; }

private:
	PipelineEpochRunner &runner_;
	const RecursiveSpoolOps &ops_;
	PgVector<TrackedSpool> tracked_spools_;
	PgVector<YaapShmemPtr> tracked_dsa_allocs_;
};

struct RecursiveFixpointCallbacks {
	CallableRef<bool(YaapShmemPtr round0_spool_dp)> run_anchor_epoch;
	CallableRef<void(YaapShmemPtr working_spool_dp)> bind_working_spool;
	CallableRef<void()> unbind_working_spool;
	CallableRef<yaap::core::FrozenCompiledPlan()> compile_recursive_step;
	CallableRef<bool(const yaap::core::FrozenCompiledPlan &step_plan,
	                 YaapShmemPtr out_spool_dp)> run_recursive_epoch;
};

struct RecursiveFixpointSpec {
	const TupleDataLayout *scan_layout = nullptr;
	YaapShmemPtr scan_layout_dp = kInvalidShmemPtr;
	bool union_all = false;
	bool has_outer_row_cap = false;
	uint64_t outer_row_cap = 0;
};

bool ExecuteRecursiveFixpoint(const RecursiveFixpointSpec &spec,
                              RecursiveSpoolTracker &tracker,
                              const RecursiveFixpointCallbacks &callbacks,
                              YaapShmemPtr &out_accum_spool_dp);

}  // namespace pg_yaap::pipeline::recursive
