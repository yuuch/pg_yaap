#include "recursive_plan_driver.hpp"

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
#include "utils/memutils.h"
}

#include <algorithm>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "compiler/compiled_expr_cache.hpp"
#include "compiler/lower_recursive_cte.hpp"
#include "compiler/pipeline_compiler.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/operator_factory.hpp"
#include "runtime/plan_publication.hpp"
#include "runtime/recursive/recursive_executor.hpp"
#include "runtime_param_publisher.hpp"

namespace pg_yaap {

namespace {

pipeline::ExternalSpoolMap
BuildExternalSpoolMap(const std::map<size_t, ExternalCteSpool> &external_ctes,
                      dsa_pointer epoch_sink_dp = InvalidDsaPointer)
{
	pipeline::ExternalSpoolMap out;
	for (const auto &kv : external_ctes)
		out[kv.second.external_key] = static_cast<dsa_pointer>(kv.second.payload_dp);
	if (DsaPointerIsValid(epoch_sink_dp))
		out[pipeline::kEpochOutputSpoolExternalKey] = epoch_sink_dp;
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

struct RecursiveDriverSession {
	QueryDesc *query_desc = nullptr;
	PgYaapQueryState *state = nullptr;
	const OptimizerPlanBundle &bundle;
	pipeline::PipelineEpochRunner &runner;
	pipeline::recursive::RecursiveSpoolTracker &tracker;
	const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr;
	std::map<size_t, ExternalCteSpool> external_ctes;
	std::vector<yaap::core::RuntimeParamSpec> param_specs;
	std::optional<std::vector<yaap::core::RuntimeParamSpec>> published_param_specs;
	std::string compile_error{};

	bool SyncPublishedParams()
	{
		if (published_param_specs.has_value() &&
		    RuntimeParamSpecsEqual(*published_param_specs, param_specs))
			return true;
		if (!BindAndPublishRuntimeParams(
				query_desc, state, bundle.type_registry, param_specs))
			return false;
		published_param_specs = param_specs;
		return true;
	}
};

bool MaterializeRecursiveSubtree(const yaap::PhysicalOperator *op,
                                 RecursiveDriverSession &sess);

yaap::core::FrozenCompiledPlan
CompileAndPrepareBranchPlan(const yaap::PhysicalOperator &branch_op,
                            const std::vector<yaap::ColumnBinding> &expected_bindings,
                            const std::vector<pipeline::ColumnSchema> &target_schema,
                            const pipeline::TupleDataLayoutSpec &scan_layout,
                            RecursiveDriverSession &sess)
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
		&sess.compile_error);
	if (ep_plan.empty() || !sess.SyncPublishedParams())
		return yaap::core::FrozenCompiledPlan{};
	pipeline::AcquireCompiledPlanPartitionLocks(ep_plan);
	return ep_plan;
}

bool
MaterializeExternalMaterializedCte(const yaap::PhysicalMaterializedCTE &cte,
                                   RecursiveDriverSession &sess)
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
		&sess.compile_error);
	if (ep_plan.empty() || !sess.SyncPublishedParams())
		return false;

	const dsa_pointer payload_dp = sess.tracker.AllocRetainedSpool(/*owns_segments=*/true);
	if (!DsaPointerIsValid(payload_dp))
		return false;

	pipeline::AcquireCompiledPlanPartitionLocks(ep_plan);
	const auto spools = BuildExternalSpoolMap(sess.external_ctes, payload_dp);
	if (!sess.runner.RunEpoch(std::move(ep_plan), /*is_final_output_epoch=*/false, &spools))
		return false;

	sess.external_ctes[cte.table_index.index] = ExternalCteSpool{
		layout,
		static_cast<uint64_t>(payload_dp),
		static_cast<uint64_t>(cte.table_index.index),
		std::move(cte_output_schema),
		estimated_groups};
	return true;
}

bool
LowerAndExecuteRecursiveNode(const yaap::PhysicalRecursiveCTE &rec,
                             RecursiveDriverSession &sess)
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
			rec, sess.bundle.type_registry, scan_schema, scan_layout))
		return false;

	dsa_area *dsa = sess.runner.dsa();
	const dsa_pointer scan_layout_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return pipeline::SerializeTupleDataLayout(scan_layout, dsa);
	});
	if (!DsaPointerIsValid(scan_layout_dp))
		return false;
	sess.tracker.TrackDsaAlloc(scan_layout_dp);
	const auto *dsa_scan_layout =
		static_cast<const pipeline::TupleDataLayout *>(dsa_get_address(dsa, scan_layout_dp));

	const uint32_t est_groups =
		static_cast<uint32_t>(std::max<size_t>(1, rec.estimated_cardinality));
	uint64_t outer_row_cap = 0;
	const bool has_outer_row_cap =
		TryExtractDirectOuterCteRowCap(rec.children[2].get(), rec.table_index, outer_row_cap);

	pipeline::recursive::RecursiveFixpointSpec fp_spec{};
	fp_spec.scan_layout = dsa_scan_layout;
	fp_spec.scan_layout_dp = scan_layout_dp;
	fp_spec.union_all = rec.union_all;
	fp_spec.has_outer_row_cap = has_outer_row_cap;
	fp_spec.outer_row_cap = outer_row_cap;

	pipeline::recursive::RecursiveFixpointCallbacks fp_cbs{};
	fp_cbs.run_anchor_epoch = [&](dsa_pointer round0_dp) -> bool {
		auto ep_plan = CompileAndPrepareBranchPlan(
			*rec.children[0], rec.output_bindings, scan_schema, scan_layout, sess);
		if (ep_plan.empty())
			return false;
		const auto spools = BuildExternalSpoolMap(sess.external_ctes, round0_dp);
		return sess.runner.RunEpoch(std::move(ep_plan), /*is_final_output_epoch=*/false, &spools);
	};
	fp_cbs.bind_working_spool = [&](dsa_pointer working_dp) {
		sess.external_ctes[rec.working_table_index.index] = ExternalCteSpool{
			scan_layout,
			static_cast<uint64_t>(working_dp),
			static_cast<uint64_t>(rec.working_table_index.index),
			scan_schema,
			est_groups};
	};
	fp_cbs.unbind_working_spool = [&]() {
		sess.external_ctes.erase(rec.working_table_index.index);
	};
	fp_cbs.compile_recursive_step = [&]() -> yaap::core::FrozenCompiledPlan {
		return CompileAndPrepareBranchPlan(
			*rec.children[1], rec.recursive_output_bindings, scan_schema, scan_layout, sess);
	};
	fp_cbs.run_recursive_epoch = [&](const yaap::core::FrozenCompiledPlan &step_plan,
	                                 dsa_pointer out_spool_dp) -> bool {
		const auto spools = BuildExternalSpoolMap(sess.external_ctes, out_spool_dp);
		return sess.runner.RunEpoch(step_plan.Clone(), /*is_final_output_epoch=*/false, &spools);
	};

	dsa_pointer accum_dp = InvalidDsaPointer;
	if (!pipeline::recursive::ExecuteRecursiveFixpoint(fp_spec, sess.tracker, fp_cbs, accum_dp))
		return false;

	sess.external_ctes[rec.table_index.index] = ExternalCteSpool{
		scan_layout,
		static_cast<uint64_t>(accum_dp),
		static_cast<uint64_t>(rec.table_index.index),
		std::move(scan_schema),
		est_groups};

	return MaterializeRecursiveSubtree(rec.children[2].get(), sess);
}

bool
MaterializeRecursiveSubtree(const yaap::PhysicalOperator *op,
                            RecursiveDriverSession &sess)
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

}  // namespace

bool
ExecuteRecursiveOptimizerPlan(QueryDesc *queryDesc,
                              PgYaapQueryState *state,
                              const OptimizerPlanBundle &bundle,
                              const char **failure_reason)
{
	if (failure_reason != nullptr)
		*failure_reason = nullptr;
	if (queryDesc == nullptr || state == nullptr || bundle.physical_plan == nullptr)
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
					return EvalOptimizerRuntimeExpr(queryDesc, bundle.type_registry, expr, out_val);
				};

			std::vector<yaap::core::RuntimeParamSpec> init_specs;
			if (bundle.precompiled_cache != nullptr)
				init_specs = bundle.precompiled_cache->param_specs;

			RecursiveDriverSession sess{
				queryDesc, state, bundle, runner, tracker, &runtime_resolver,
				{}, std::move(init_specs), std::nullopt, {}};

			if (bundle.precompiled_cache != nullptr && !sess.SyncPublishedParams())
			{
				if (failure_reason != nullptr)
					*failure_reason = "pg_yaap: failed to bind runtime parameters for recursive CTE";
				return false;
			}

			if (!MaterializeRecursiveSubtree(bundle.physical_plan.get(), sess))
			{
				if (failure_reason != nullptr && *failure_reason == nullptr)
				{
					if (sess.compile_error.empty())
					{
						*failure_reason = "pg_yaap: failed to execute recursive CTE fixpoint";
					}
					else
					{
						const std::string msg =
							"pg_yaap: failed to execute recursive CTE fixpoint: " + sess.compile_error;
						*failure_reason = yaap::postgres::InvokePgKernelCall([&]() {
							return MemoryContextStrdup(state->context, msg.c_str());
						});
					}
				}
				return false;
			}

			std::vector<yaap::core::RuntimeParamSpec> final_specs = sess.param_specs;
			auto final_plan = CompileOptimizerPlanWithExternalCtes(
				bundle,
				state->requires_leader_only,
				&runtime_resolver,
				&sess.external_ctes,
				final_specs,
				&sess.compile_error);
			if (final_plan.empty())
			{
				if (failure_reason != nullptr && *failure_reason == nullptr)
				{
					if (sess.compile_error.empty())
					{
						*failure_reason = "pg_yaap: failed to compile recursive CTE final consumer pipeline";
					}
					else
					{
						const std::string msg =
							"pg_yaap: failed to compile recursive CTE final consumer pipeline: " + sess.compile_error;
						*failure_reason = yaap::postgres::InvokePgKernelCall([&]() {
							return MemoryContextStrdup(state->context, msg.c_str());
						});
					}
				}
				return false;
			}
			sess.param_specs = std::move(final_specs);
			if (!sess.SyncPublishedParams())
			{
				if (failure_reason != nullptr && *failure_reason == nullptr)
					*failure_reason = "pg_yaap: failed to publish runtime parameters for recursive CTE consumer";
				return false;
			}
			pipeline::AcquireCompiledPlanPartitionLocks(final_plan);

			const auto spools = BuildExternalSpoolMap(sess.external_ctes);
			return runner.RunEpoch(std::move(final_plan), /*is_final_output_epoch=*/true, &spools);
		},
		failure_reason);
}

}  // namespace pg_yaap
