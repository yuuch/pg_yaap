#include "runtime/recursive/recursive_iteration.hpp"

extern "C" {
#include "miscadmin.h"
}

#include "postgres/compat/pg_cpp_guard.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "runtime/recursive/recursive_seen_set.hpp"
#include "vector/chunk_pool.hpp"

namespace pg_yaap::pipeline::recursive {

void
RecursiveSpoolTracker::TrackDsaAlloc(dsa_pointer dp)
{
	if (DsaPointerIsValid(dp))
		tracked_dsa_allocs_.push_back(dp);
}

dsa_pointer
RecursiveSpoolTracker::AllocRetainedSpool(bool owns_segments)
{
	dsa_area *dsa = runner_.dsa();
	const dsa_pointer dp = ops_.create_retained_spool(dsa);
	if (!DsaPointerIsValid(dp))
		return InvalidDsaPointer;
	tracked_spools_.push_back(TrackedSpool{dp, owns_segments});
	return dp;
}

void
RecursiveSpoolTracker::MarkSpoolBorrowedSegments(dsa_pointer dp)
{
	for (auto &ts : tracked_spools_)
	{
		if (ts.payload_dp == dp)
		{
			ts.owns_segments = false;
			return;
		}
	}
}

void
RecursiveSpoolTracker::RetireSpoolNow(dsa_pointer dp)
{
	if (!DsaPointerIsValid(dp))
		return;
	dsa_area *dsa = runner_.dsa();
	bool owns_segments = true;
	for (size_t i = 0; i < tracked_spools_.size(); ++i)
	{
		if (tracked_spools_[i].payload_dp == dp)
		{
			owns_segments = tracked_spools_[i].owns_segments;
			tracked_spools_.erase(tracked_spools_.begin() + static_cast<ptrdiff_t>(i));
			break;
		}
	}
	if (owns_segments)
		ops_.retire_spool_segments(runner_.leader_ctx(), dp);
	else
		ops_.free_chain_nodes_only(dsa, dp);
	yaap::postgres::InvokePgKernelCall([&]() { dsa_free(dsa, dp); });
}

void
RecursiveSpoolTracker::RetireAllTracked() noexcept
{
	dsa_area *dsa = runner_.dsa();
	for (size_t i = tracked_spools_.size(); i-- > 0;)
	{
		const auto &ts = tracked_spools_[i];
		if (!DsaPointerIsValid(ts.payload_dp))
			continue;
		try
		{
			yaap::postgres::InvokePgCleanupNoThrow([&]() {
				if (ts.owns_segments)
					ops_.retire_spool_segments(runner_.leader_ctx(), ts.payload_dp);
				else
					ops_.free_chain_nodes_only(dsa, ts.payload_dp);
				dsa_free(dsa, ts.payload_dp);
			});
		}
		catch (...)
		{
		}
	}
	tracked_spools_.clear();
	for (size_t i = tracked_dsa_allocs_.size(); i-- > 0;)
	{
		const dsa_pointer dp = tracked_dsa_allocs_[i];
		if (DsaPointerIsValid(dp))
			yaap::postgres::InvokePgCleanupNoThrow([dsa, dp]() { dsa_free(dsa, dp); });
	}
	tracked_dsa_allocs_.clear();
}

bool
ExecuteRecursiveFixpoint(const RecursiveFixpointSpec &spec,
                         RecursiveSpoolTracker &tracker,
                         const RecursiveFixpointCallbacks &callbacks,
                         dsa_pointer &out_accum_spool_dp)
{
	out_accum_spool_dp = InvalidDsaPointer;
	if (spec.scan_layout == nullptr || !DsaPointerIsValid(spec.scan_layout_dp))
		return false;

	PipelineEpochRunner &runner = tracker.runner();
	const RecursiveSpoolOps &ops = tracker.ops();
	dsa_area *dsa = runner.dsa();
	ExecCtx &leader_ctx = runner.leader_ctx();

	const dsa_pointer accum_dp = tracker.AllocRetainedSpool(/*owns_segments=*/true);
	if (!DsaPointerIsValid(accum_dp))
		return false;

	/* Round 0: materialize non-recursive anchor term. */
	const dsa_pointer round0_dp = tracker.AllocRetainedSpool(/*owns_segments=*/true);
	if (!DsaPointerIsValid(round0_dp))
		return false;
	if (!callbacks.run_anchor_epoch(round0_dp))
		return false;

	struct UnbindWorkingGuard {
		const RecursiveFixpointCallbacks &cb;
		bool active = true;
		~UnbindWorkingGuard() noexcept
		{
			if (active)
				cb.unbind_working_spool();
		}
		void Release() noexcept
		{
			if (active)
			{
				active = false;
				cb.unbind_working_spool();
			}
		}
	};

	auto accum_writer = ops.create_lazy_writer(
		leader_ctx, *spec.scan_layout, spec.scan_layout_dp, accum_dp);
	LocalChunkPool chunk_pool{leader_ctx.mcxt};
	uint64_t accum_rows_emitted = 0;

	if (spec.union_all)
	{
		dsa_pointer working_dp = round0_dp;
		yaap::core::FrozenCompiledPlan recursive_plan;
		for (;;)
		{
			yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
			const uint64_t r_rows = ops.get_total_rows(dsa, working_dp);
			if (r_rows == 0 || (spec.has_outer_row_cap && accum_rows_emitted >= spec.outer_row_cap))
			{
				tracker.RetireSpoolNow(working_dp);
				break;
			}

			if (r_rows < PIPELINE_DEFAULT_CHUNK_SIZE)
			{
				ops.stream_spool_chunks(
					leader_ctx, dsa, spec.scan_layout, spec.scan_layout_dp, working_dp,
					[&](PipelineChunk &chunk) { accum_writer->WriteChunk(chunk); });
			}
			else
			{
				ops.append_chains_copy(dsa, accum_dp, working_dp);
				tracker.MarkSpoolBorrowedSegments(working_dp);
			}
			accum_rows_emitted += r_rows;
			if (spec.has_outer_row_cap && accum_rows_emitted >= spec.outer_row_cap)
			{
				tracker.RetireSpoolNow(working_dp);
				break;
			}

			callbacks.bind_working_spool(working_dp);
			UnbindWorkingGuard unbind_guard{callbacks};

			if (recursive_plan.empty())
			{
				recursive_plan = callbacks.compile_recursive_step();
				if (recursive_plan.empty())
				{
					unbind_guard.Release();
					tracker.RetireSpoolNow(working_dp);
					return false;
				}
			}

			const dsa_pointer next_raw_dp = tracker.AllocRetainedSpool(/*owns_segments=*/true);
			if (!DsaPointerIsValid(next_raw_dp))
				return false;

			const bool ok = callbacks.run_recursive_epoch(recursive_plan, next_raw_dp);
			unbind_guard.Release();
			tracker.RetireSpoolNow(working_dp);

			if (!ok)
				return false;
			working_dp = next_raw_dp;
		}
	}
	else
	{
		MemoryContext dedup_mcxt = yaap::postgres::InvokePgKernelCall([&]() {
			return AllocSetContextCreate(
				runner.leader_mcxt(),
				"pg_yaap recursive union dedup",
				ALLOCSET_DEFAULT_SIZES);
		});
		struct DedupMcxtGuard {
			MemoryContext ctx = nullptr;
			~DedupMcxtGuard() noexcept
			{
				if (ctx != nullptr)
					yaap::postgres::InvokePgCleanupNoThrow([mc = ctx]() { MemoryContextDelete(mc); });
			}
		} dedup_guard{dedup_mcxt};

		bool loop_ok = true;
		{
			RecursiveSeenSet seen(dedup_mcxt, spec.scan_layout, spec.scan_layout_dp, &leader_ctx);
			dsa_pointer raw_round_dp = round0_dp;
			ChunkLease novel_lease = chunk_pool.Acquire();
			yaap::core::FrozenCompiledPlan recursive_plan;

			for (;;)
			{
				yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
				const uint64_t r_rows = ops.get_total_rows(dsa, raw_round_dp);
				if (r_rows == 0)
				{
					tracker.RetireSpoolNow(raw_round_dp);
					break;
				}

				const dsa_pointer next_working_dp = tracker.AllocRetainedSpool(/*owns_segments=*/true);
				if (!DsaPointerIsValid(next_working_dp))
				{
					loop_ok = false;
					break;
				}
				auto working_writer = ops.create_lazy_writer(
					leader_ctx, *spec.scan_layout, spec.scan_layout_dp, next_working_dp);
				uint64_t novel_count = 0;

				auto flush_novel = [&]() {
					if (novel_lease.chunk->count == 0)
						return;
					working_writer->WriteChunk(*novel_lease.chunk);
					accum_writer->WriteChunk(*novel_lease.chunk);
					novel_lease.chunk->reset();
				};

				ops.stream_spool_chunks(
					leader_ctx, dsa, spec.scan_layout, spec.scan_layout_dp, raw_round_dp,
					[&](PipelineChunk &in_chunk) {
						if (in_chunk.is_encoded())
							in_chunk.flatten();
						for (uint16_t r = 0; r < in_chunk.count; ++r)
						{
							if ((r & 63u) == 0)
								yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
							TupleDataCollection *blk = nullptr;
							const uint8_t *row_ptr = nullptr;
							if (seen.InsertIfNovel(in_chunk, r, &blk, &row_ptr))
							{
								++novel_count;
								Gather(spec.scan_layout, blk, row_ptr,
								       *novel_lease.chunk, novel_lease.chunk->count, dsa);
								++novel_lease.chunk->count;
								if (novel_lease.chunk->count == PIPELINE_DEFAULT_CHUNK_SIZE)
									flush_novel();
							}
						}
					});

				flush_novel();
				working_writer->Finish();
				tracker.RetireSpoolNow(raw_round_dp);
				accum_rows_emitted += novel_count;

				if (novel_count == 0 ||
				    (spec.has_outer_row_cap && accum_rows_emitted >= spec.outer_row_cap))
				{
					tracker.RetireSpoolNow(next_working_dp);
					break;
				}

				callbacks.bind_working_spool(next_working_dp);
				UnbindWorkingGuard unbind_guard{callbacks};

				if (recursive_plan.empty())
				{
					recursive_plan = callbacks.compile_recursive_step();
					if (recursive_plan.empty())
					{
						unbind_guard.Release();
						tracker.RetireSpoolNow(next_working_dp);
						loop_ok = false;
						break;
					}
				}

				const dsa_pointer next_raw_dp = tracker.AllocRetainedSpool(/*owns_segments=*/true);
				if (!DsaPointerIsValid(next_raw_dp))
				{
					loop_ok = false;
					break;
				}

				const bool ok = callbacks.run_recursive_epoch(recursive_plan, next_raw_dp);
				unbind_guard.Release();
				tracker.RetireSpoolNow(next_working_dp);

				if (!ok)
				{
					loop_ok = false;
					break;
				}
				raw_round_dp = next_raw_dp;
			}
			chunk_pool.Release(&novel_lease);
		}
		if (!loop_ok)
			return false;
	}

	accum_writer->Finish();
	out_accum_spool_dp = accum_dp;
	return true;
}

}  // namespace pg_yaap::pipeline::recursive
