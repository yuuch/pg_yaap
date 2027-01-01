#include "recursive_plan_driver.hpp"

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
#include "utils/memutils.h"
}

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "compiler/lower_recursive_cte.hpp"
#include "pipeline_leader.hpp"
#include "plan_partition_locks.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/operator_factory.hpp"
#include "runtime/plan/compiled_plan_header.hpp"
#include "runtime/recursive/recursive_executor.hpp"
#include "runtime_param_publisher.hpp"

namespace pg_yaap {

namespace {

using ExternalSpoolHandleList = std::vector<std::pair<uint64_t, uint64_t>>;

ExternalSpoolHandleList
BuildExternalSpoolHandles(const std::map<size_t, ExternalCteSpool> &external_ctes,
                          uint64_t epoch_sink_handle = 0u)
{
	ExternalSpoolHandleList out;
	out.reserve(external_ctes.size() + (epoch_sink_handle != 0u ? 1u : 0u));
	for (const auto &kv : external_ctes)
		out.emplace_back(kv.second.external_key, kv.second.payload_dp);
	if (epoch_sink_handle != 0u)
		out.emplace_back(pipeline::kEpochOutputSpoolExternalKey, epoch_sink_handle);
	return out;
}

bool
RuntimeParamSpecsEqual(const std::vector<yaap::core::RuntimeParamSpec> &a,
                       const std::vector<yaap::core::RuntimeParamSpec> &b) noexcept
{
	if (a.size() != b.size())
		return false;
	for (size_t i = 0; i < a.size(); ++i)
	{
		if (a[i].kind != b[i].kind ||
		    a[i].slot_idx != b[i].slot_idx ||
		    a[i].param_id_or_op != b[i].param_id_or_op ||
		    a[i].host_type_tag != b[i].host_type_tag ||
		    a[i].typmod != b[i].typmod ||
		    a[i].collation_tag != b[i].collation_tag ||
		    !a[i].target_type.ExactEquals(b[i].target_type))
			return false;
	}
	return true;
}

struct RecursivePlanDriveSession {
	QueryDesc *query_desc = nullptr;
	PgYaapQueryState *state = nullptr;
	const OptimizerPlanBundle &bundle;
	pipeline::PipelineEpochRunner &runner;
	pipeline::recursive::RecursiveSpoolTracker &tracker;
	const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr;
	const PrunedScanPartitionMap *pruned_scan_partitions = nullptr;
	std::map<size_t, ExternalCteSpool> external_ctes{};
	std::vector<yaap::core::RuntimeParamSpec> param_specs{};
	std::optional<std::vector<yaap::core::RuntimeParamSpec>> published_param_specs{};
	std::string compile_error{};

	bool SyncPublishedParams()
	{
		if (published_param_specs.has_value() &&
		    RuntimeParamSpecsEqual(*published_param_specs, param_specs))
			return true;
		if (!BindAndPublishRuntimeParams(
				query_desc, state, bundle.physical_plan.type_registry, param_specs))
			return false;
		published_param_specs = param_specs;
		return true;
	}

	bool RunEpoch(yaap::core::FrozenCompiledPlan &&epoch_plan,
	              bool is_final_output_epoch,
	              const ExternalSpoolHandleList &external_spools)
	{
		if (epoch_plan.empty())
			return false;
		AcquireCompiledPlanPartitionLocks(epoch_plan);
		return pipeline::recursive::PrepareAndRunEpochPlan(
			runner,
			std::move(epoch_plan),
			is_final_output_epoch,
			external_spools.data(),
			external_spools.size());
	}
};

bool MaterializeRecursiveSubtree(const yaap::PhysicalOperator *op,
                                 RecursivePlanDriveSession &sess);

yaap::core::FrozenCompiledPlan
CompileAndPrepareBranchPlan(const yaap::PhysicalOperator &branch_op,
                            const std::vector<yaap::ColumnBinding> &expected_bindings,
                            const std::vector<pipeline::ColumnSchema> &target_schema,
                            const pipeline::TupleDataLayoutSpec &scan_layout,
                            RecursivePlanDriveSession &sess)
{
	auto ep_plan = CompileRecursiveBranchEpochPlan(
		branch_op,
		expected_bindings,
		target_schema,
		scan_layout,
		sess.bundle,
		sess.external_ctes,
		sess.runtime_resolver,
		sess.param_specs,
		&sess.compile_error,
		sess.pruned_scan_partitions);
	if (ep_plan.empty() || !sess.SyncPublishedParams())
		return yaap::core::FrozenCompiledPlan{};
	return ep_plan;
}

bool
MaterializeExternalMaterializedCte(const yaap::PhysicalMaterializedCTE &cte,
                                   RecursivePlanDriveSession &sess)
{
	pipeline::TupleDataLayoutSpec layout{};
	std::vector<pipeline::ColumnSchema> cte_output_schema;
	uint32_t estimated_groups = 0;
	auto ep_plan = CompileExternalMaterializedCteEpochPlan(
		cte,
		sess.bundle,
		sess.external_ctes,
		sess.runtime_resolver,
		sess.param_specs,
		layout,
		cte_output_schema,
		estimated_groups,
		&sess.compile_error,
		sess.pruned_scan_partitions);
	if (ep_plan.empty() || !sess.SyncPublishedParams())
		return false;

	const dsa_pointer dp = sess.tracker.AllocRetainedSpool(/*owns_segments=*/true);
	if (!DsaPointerIsValid(dp))
		return false;
	const uint64_t payload_handle = static_cast<uint64_t>(dp);

	const auto spools = BuildExternalSpoolHandles(sess.external_ctes, payload_handle);
	if (!sess.RunEpoch(std::move(ep_plan), /*is_final_output_epoch=*/false, spools))
		return false;

	sess.external_ctes[cte.table_index.index] = ExternalCteSpool{
		layout,
		payload_handle,
		static_cast<uint64_t>(cte.table_index.index),
		std::move(cte_output_schema),
		estimated_groups};
	return true;
}

bool
LowerAndExecuteRecursiveNode(const yaap::PhysicalRecursiveCTE &rec,
                             RecursivePlanDriveSession &sess)
{
	if (rec.children.size() != 3 ||
	    rec.children[0] == nullptr ||
	    rec.children[1] == nullptr ||
	    rec.children[2] == nullptr)
		return false;

	if (!MaterializeRecursiveSubtree(rec.children[0].get(), sess) ||
	    !MaterializeRecursiveSubtree(rec.children[1].get(), sess))
		return false;

	std::vector<pipeline::ColumnSchema> scan_schema;
	pipeline::TupleDataLayoutSpec scan_layout{};
	if (!BuildRecursiveCteScanSchemaAndLayout(
			rec, sess.bundle.physical_plan.type_registry, scan_schema, scan_layout))
		return false;

	const uint32_t est_groups =
		static_cast<uint32_t>(std::max<size_t>(1, rec.estimated_cardinality));
	uint64_t outer_row_cap = 0;
	const bool has_outer_row_cap =
		TryExtractDirectOuterCteRowCap(rec.children[2].get(), rec.table_index, outer_row_cap);

	auto run_anchor = [&](uint64_t round0_handle) -> bool {
		auto ep_plan = CompileAndPrepareBranchPlan(
			*rec.children[0], rec.output_bindings, scan_schema, scan_layout, sess);
		if (ep_plan.empty())
			return false;
		const auto spools = BuildExternalSpoolHandles(sess.external_ctes, round0_handle);
		return sess.RunEpoch(std::move(ep_plan), /*is_final_output_epoch=*/false, spools);
	};
	auto bind_working = [&](uint64_t working_handle) {
		sess.external_ctes[rec.working_table_index.index] = ExternalCteSpool{
			scan_layout,
			working_handle,
			static_cast<uint64_t>(rec.working_table_index.index),
			scan_schema,
			est_groups};
	};
	auto unbind_working = [&]() {
		sess.external_ctes.erase(rec.working_table_index.index);
	};
	auto compile_step = [&]() -> yaap::core::FrozenCompiledPlan {
		return CompileAndPrepareBranchPlan(
			*rec.children[1], rec.recursive_output_bindings, scan_schema, scan_layout, sess);
	};
	auto run_step = [&](const yaap::core::FrozenCompiledPlan &step_plan, uint64_t out_handle) -> bool {
		const auto spools = BuildExternalSpoolHandles(sess.external_ctes, out_handle);
		return sess.RunEpoch(step_plan.Clone(), /*is_final_output_epoch=*/false, spools);
	};

	uint64_t accum_handle = 0u;
	const bool ok = pipeline::recursive::SerializeLayoutAndRunFixpoint(
		sess.runner,
		sess.tracker,
		scan_layout,
		rec.union_all,
		has_outer_row_cap,
		outer_row_cap,
		run_anchor,
		bind_working,
		unbind_working,
		compile_step,
		run_step,
		accum_handle);
	if (!ok)
		return false;

	sess.external_ctes[rec.table_index.index] = ExternalCteSpool{
		scan_layout,
		accum_handle,
		static_cast<uint64_t>(rec.table_index.index),
		std::move(scan_schema),
		est_groups};

	return MaterializeRecursiveSubtree(rec.children[2].get(), sess);
}

bool
MaterializeRecursiveSubtree(const yaap::PhysicalOperator *op,
                            RecursivePlanDriveSession &sess)
{
	if (op == nullptr)
		return true;

	if (op->type == yaap::PhysicalOperatorType::RECURSIVE_CTE)
		return LowerAndExecuteRecursiveNode(static_cast<const yaap::PhysicalRecursiveCTE &>(*op), sess);

	if (op->type == yaap::PhysicalOperatorType::MATERIALIZED_CTE)
	{
		const auto &cte = static_cast<const yaap::PhysicalMaterializedCTE &>(*op);
		if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.children[1] == nullptr)
			return false;
		if (!MaterializeRecursiveSubtree(cte.children[0].get(), sess))
			return false;
		if (NodeContainsRecursiveCte(cte.children[1].get()) &&
		    sess.external_ctes.count(cte.table_index.index) == 0)
		{
			if (!MaterializeExternalMaterializedCte(cte, sess))
				return false;
		}
		return MaterializeRecursiveSubtree(cte.children[1].get(), sess);
	}

	for (const auto &ch : op->children)
	{
		if (!MaterializeRecursiveSubtree(ch.get(), sess))
			return false;
	}
	return true;
}

bool
DriveRecursiveSession(QueryDesc *queryDesc,
                      PgYaapQueryState *state,
                      const OptimizerPlanBundle &bundle,
                      pipeline::PipelineEpochRunner &runner,
                      pipeline::recursive::RecursiveSpoolTracker &tracker,
                      std::string &out_failure_reason)
{
	yaap::core::RuntimeValueResolver runtime_resolver =
		[&](const yaap::Expression &expr, yaap::core::Value &out_val) -> bool {
			return EvalOptimizerRuntimeExpr(
				queryDesc, bundle.physical_plan.type_registry, expr, out_val);
		};

	PrunedScanPartitionMap runtime_pruned_parts;
	const PrunedScanPartitionMap *pruned_parts_ptr = nullptr;
	if (PlanHasPartitionedTableScan(bundle.physical_plan.root.get()))
	{
		runtime_pruned_parts = BuildPrunedScanPartitionMap(
			bundle.physical_plan.root.get(),
			bundle.physical_plan.type_registry,
			&runtime_resolver);
		pruned_parts_ptr = &runtime_pruned_parts;
	}

	std::vector<yaap::core::RuntimeParamSpec> init_specs = GetPrecompiledParamSpecs(bundle);
	const bool has_precompiled_specs = (bundle.precompiled_cache != nullptr);

	RecursivePlanDriveSession sess{
		queryDesc,
		state,
		bundle,
		runner,
		tracker,
		&runtime_resolver,
		pruned_parts_ptr,
		{},
		std::move(init_specs),
		std::nullopt,
		{}};

	if (has_precompiled_specs && !sess.SyncPublishedParams())
	{
		out_failure_reason = "pg_yaap: failed to bind runtime parameters for recursive CTE";
		return false;
	}

	if (!MaterializeRecursiveSubtree(bundle.physical_plan.root.get(), sess))
	{
		out_failure_reason = sess.compile_error.empty()
			? std::string("pg_yaap: failed to execute recursive CTE fixpoint")
			: ("pg_yaap: failed to execute recursive CTE fixpoint: " + sess.compile_error);
		return false;
	}

	std::vector<yaap::core::RuntimeParamSpec> final_specs = sess.param_specs;
	auto final_plan = CompileOptimizerPlanWithExternalCtes(
		bundle,
		&runtime_resolver,
		&sess.external_ctes,
		final_specs,
		&sess.compile_error,
		pruned_parts_ptr);
	if (final_plan.empty())
	{
		out_failure_reason = sess.compile_error.empty()
			? std::string("pg_yaap: failed to compile recursive CTE final consumer pipeline")
			: ("pg_yaap: failed to compile recursive CTE final consumer pipeline: " + sess.compile_error);
		return false;
	}
	sess.param_specs = std::move(final_specs);
	if (!sess.SyncPublishedParams())
	{
		out_failure_reason = "pg_yaap: failed to publish runtime parameters for recursive CTE consumer";
		return false;
	}

	const auto spools = BuildExternalSpoolHandles(sess.external_ctes);
	return sess.RunEpoch(std::move(final_plan), /*is_final_output_epoch=*/true, spools);
}

}  // namespace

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
	auto run_session = [&](pipeline::PipelineEpochRunner &runner,
	                       pipeline::recursive::RecursiveSpoolTracker &tracker) -> bool {
		std::string driver_err;
		if (!DriveRecursiveSession(queryDesc, state, bundle, runner, tracker, driver_err))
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
	};
	auto driver = [&](pipeline::PipelineEpochRunner &runner) -> bool {
		return pipeline::recursive::RunRecursiveExecutionSession(runner, spool_ops, run_session);
	};
	return pipeline::PgYaapPipelineRunWithDriver(queryDesc, state, driver, failure_reason);
}

}  // namespace pg_yaap
