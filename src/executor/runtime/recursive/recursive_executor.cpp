#include "runtime/recursive/recursive_executor.hpp"

#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/plan_publication.hpp"

namespace pg_yaap::pipeline::recursive {

bool
RunRecursiveExecutionSession(QueryDesc *queryDesc,
                             PgYaapQueryState *state,
                             const RecursiveSpoolOps &spool_ops,
                             const RecursiveSessionCallback &session_cb,
                             const char **failure_reason)
{
	if (failure_reason != nullptr)
		*failure_reason = nullptr;
	if (queryDesc == nullptr || state == nullptr || !session_cb)
	{
		if (failure_reason != nullptr)
			*failure_reason = "pg_yaap: recursive execution session missing inputs";
		return false;
	}

	auto driver = [&](PipelineEpochRunner &runner) -> bool {
		RecursiveSpoolTracker tracker(runner, spool_ops);
		return session_cb(runner, tracker);
	};

	return PgYaapPipelineRunWithDriver(queryDesc, state, driver, failure_reason);
}

bool
PrepareAndRunEpochPlan(PipelineEpochRunner &runner,
                       yaap::core::FrozenCompiledPlan &&epoch_plan,
                       bool is_final_output_epoch,
                       const std::pair<uint64_t, uint64_t> *external_spools,
                       size_t n_external_spools)
{
	if (epoch_plan.empty())
		return false;
	AcquireCompiledPlanPartitionLocks(epoch_plan);
	ExternalSpoolMap spools;
	for (size_t i = 0; i < n_external_spools; ++i)
		spools[external_spools[i].first] = static_cast<dsa_pointer>(external_spools[i].second);
	return runner.RunEpoch(std::move(epoch_plan), is_final_output_epoch, &spools);
}

bool
SerializeLayoutAndRunFixpoint(
    PipelineEpochRunner &runner,
    RecursiveSpoolTracker &tracker,
    const TupleDataLayoutSpec &scan_layout,
    bool union_all,
    bool has_outer_row_cap,
    uint64_t outer_row_cap,
    const std::function<bool(uint64_t round0_handle)> &run_anchor,
    const std::function<void(uint64_t working_handle)> &bind_working,
    const std::function<void()> &unbind_working,
    const std::function<yaap::core::FrozenCompiledPlan()> &compile_step,
    const std::function<bool(const yaap::core::FrozenCompiledPlan &, uint64_t out_handle)> &run_step,
    uint64_t &out_accum_handle)
{
	dsa_area *dsa = runner.dsa();
	const dsa_pointer scan_layout_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return SerializeTupleDataLayout(scan_layout, dsa);
	});
	if (!DsaPointerIsValid(scan_layout_dp))
		return false;
	tracker.TrackDsaAlloc(scan_layout_dp);
	const auto *dsa_scan_layout =
		static_cast<const TupleDataLayout *>(dsa_get_address(dsa, scan_layout_dp));

	RecursiveFixpointSpec fp_spec{};
	fp_spec.scan_layout = dsa_scan_layout;
	fp_spec.scan_layout_dp = scan_layout_dp;
	fp_spec.union_all = union_all;
	fp_spec.has_outer_row_cap = has_outer_row_cap;
	fp_spec.outer_row_cap = outer_row_cap;

	RecursiveFixpointCallbacks fp_cbs{};
	fp_cbs.run_anchor_epoch = [&](dsa_pointer round0_dp) -> bool {
		return run_anchor(static_cast<uint64_t>(round0_dp));
	};
	fp_cbs.bind_working_spool = [&](dsa_pointer working_dp) {
		bind_working(static_cast<uint64_t>(working_dp));
	};
	fp_cbs.unbind_working_spool = unbind_working;
	fp_cbs.compile_recursive_step = compile_step;
	fp_cbs.run_recursive_epoch = [&](const yaap::core::FrozenCompiledPlan &step_plan,
	                                 dsa_pointer out_spool_dp) -> bool {
		return run_step(step_plan, static_cast<uint64_t>(out_spool_dp));
	};

	dsa_pointer accum_dp = InvalidDsaPointer;
	if (!ExecuteRecursiveFixpoint(fp_spec, tracker, fp_cbs, accum_dp))
		return false;
	out_accum_handle = static_cast<uint64_t>(accum_dp);
	return true;
}

}  // namespace pg_yaap::pipeline::recursive
