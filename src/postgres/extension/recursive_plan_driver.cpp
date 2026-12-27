#include "recursive_plan_driver.hpp"

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
#include "utils/memutils.h"
}

#include <string>

#include "compiler/lower_recursive_cte.hpp"
#include "plan_partition_locks.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/operator_factory.hpp"
#include "runtime/recursive/recursive_executor.hpp"
#include "runtime_param_publisher.hpp"

namespace pg_yaap {

bool
ExecuteRecursiveOptimizerPlan(QueryDesc *queryDesc,
                              PgYaapQueryState *state,
                              const OptimizerPlanBundle &bundle,
                              const char **failure_reason)
{
	if (failure_reason != nullptr)
		*failure_reason = nullptr;
	if (queryDesc == nullptr || state == nullptr || bundle.physical_plan.Empty())
	{
		if (failure_reason != nullptr)
			*failure_reason = "pg_yaap: recursive optimizer execution missing inputs";
		return false;
	}

	const auto spool_ops = pipeline::CreateRecursiveMaterializeSpoolOps();
	return pipeline::recursive::RunRecursiveExecutionSession(
		queryDesc,
		state,
		spool_ops,
		[&](pipeline::PipelineEpochRunner &runner,
		    pipeline::recursive::RecursiveSpoolTracker &tracker) -> bool {
			yaap::core::RuntimeValueResolver runtime_resolver =
				[&](const yaap::Expression &expr, yaap::core::Value &out_val) -> bool {
					return EvalOptimizerRuntimeExpr(
						queryDesc, bundle.physical_plan.type_registry, expr, out_val);
				};

			RecursivePlanExecutionHost host{};
			host.publish_runtime_params =
				[&](const std::vector<yaap::core::RuntimeParamSpec> &specs) -> bool {
					return BindAndPublishRuntimeParams(
						queryDesc, state, bundle.physical_plan.type_registry, specs);
				};
			host.alloc_retained_spool =
				[&](bool owns_segments, uint64_t &out_spool_handle) -> bool {
					const dsa_pointer dp = tracker.AllocRetainedSpool(owns_segments);
					if (!DsaPointerIsValid(dp))
						return false;
					out_spool_handle = static_cast<uint64_t>(dp);
					return true;
				};
			host.run_epoch =
				[&](yaap::core::FrozenCompiledPlan &&epoch_plan,
				    bool is_final_output_epoch,
				    const ExternalSpoolHandleList &external_spools) -> bool {
					if (epoch_plan.empty())
						return false;
					AcquireCompiledPlanPartitionLocks(epoch_plan);
					return pipeline::recursive::PrepareAndRunEpochPlan(
						runner, std::move(epoch_plan), is_final_output_epoch,
						external_spools.data(), external_spools.size());
				};
			host.run_fixpoint =
				[&](const pipeline::TupleDataLayoutSpec &scan_layout,
				    bool union_all,
				    bool has_outer_row_cap,
				    uint64_t outer_row_cap,
				    const std::function<bool(uint64_t round0_handle)> &run_anchor,
				    const std::function<void(uint64_t working_handle)> &bind_working,
				    const std::function<void()> &unbind_working,
				    const std::function<yaap::core::FrozenCompiledPlan()> &compile_step,
				    const std::function<bool(const yaap::core::FrozenCompiledPlan &, uint64_t out_handle)> &run_step,
				    uint64_t &out_accum_handle) -> bool {
					return pipeline::recursive::SerializeLayoutAndRunFixpoint(
						runner,
						tracker,
						scan_layout,
						union_all,
						has_outer_row_cap,
						outer_row_cap,
						run_anchor,
						bind_working,
						unbind_working,
						compile_step,
						run_step,
						out_accum_handle);
				};

			std::string driver_err;
			if (!DriveRecursiveOptimizerPlan(
					bundle, state->requires_leader_only, &runtime_resolver, host, &driver_err))
			{
				if (failure_reason != nullptr && *failure_reason == nullptr && !driver_err.empty())
				{
					*failure_reason = yaap::postgres::InvokePgKernelCall([&]() {
						return MemoryContextStrdup(state->context, driver_err.c_str());
					});
				}
				return false;
			}
			return true;
		},
		failure_reason);
}

}  // namespace pg_yaap
