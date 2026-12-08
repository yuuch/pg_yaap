/*
 * postgres/extension/execute.cpp — thin C++ shim between PostgreSQL executor
 * hooks and the pg_yaap pipeline runtime.
 *
 *   1. pg_yaap_initialize_plan: look up the OptimizerPlanBundle for the
 *      PlannedStmt and lower it via BuildPipelineFromOptimizerPlan.
 *   2. pg_yaap_delete_plan: tear down the PhysicalOperator tree and DSM/DSA.
 *   3. pg_yaap_execute_query: dispatch to pipeline::PgYaapPipelineRun.
 */

extern "C" {
#include "postgres.h"
#include "executor/executor.h"
#include "miscadmin.h"
#include "nodes/plannodes.h"
#include "utils/elog.h"
#include "utils/memutils.h"
}

#include "execute.h"

#include "optimizer_registry.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/physical_operator.hpp"
#include "runtime/pipeline_leader.hpp"
#include "common/query_state.hpp"
#include "runtime/runtime_dsm.hpp"
#include "translator/yaap_pipeline_init.hpp"

extern "C" {
extern bool pg_yaap_trace_hooks;
extern bool pg_yaap_trace_execution_path;
}

/* Non-null sentinel confirming executor state completed plan initialization. */
static char pgyaap_parallel_scheduler_sentinel;
static char pgyaap_recursive_plan_sentinel;
extern "C" {

bool
pg_yaap_initialize_plan(QueryDesc *queryDesc, PgYaapQueryState *state_ptr)
{
	auto *state = reinterpret_cast<pg_yaap::PgYaapQueryState *>(state_ptr);

	if (state == nullptr || queryDesc == nullptr || queryDesc->plannedstmt == nullptr)
		return false;

	return yaap::postgres::InvokeWithCppToPgBridge([&]() -> bool {
		MemoryContext old_context = MemoryContextSwitchTo(state->context);

		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: initialize_plan root_nodeTag=%d parallelModeNeeded=%s operation=%d",
				 queryDesc->plannedstmt->planTree != nullptr
					 ? (int) nodeTag(queryDesc->plannedstmt->planTree) : -1,
				 queryDesc->plannedstmt->parallelModeNeeded ? "on" : "off",
				 (int) queryDesc->operation);

		state->parallel_plan = nullptr;
		state->parallel_scheduler = nullptr;
		state->requires_leader_only = false;

		{
			const char *dsm_err = nullptr;
			if (!pg_yaap::pipeline::CreateRuntimeDsm(state, &dsm_err))
			{
				MemoryContextSwitchTo(old_context);
				ereport(ERROR,
						(errmsg("pg_yaap: %s",
								dsm_err != nullptr ? dsm_err : "runtime DSM/DSA allocation failed")));
			}
		}

		std::unique_ptr<pg_yaap::pipeline::PhysicalOperator> root;
		pg_yaap::OptimizerPlanBundle *optimizer_bundle =
			pg_yaap::LookupOptimizerPlanBundle(queryDesc->plannedstmt);
		if (optimizer_bundle != nullptr)
		{
			state->requires_leader_only = optimizer_bundle->requires_leader_only;
			if (pg_yaap::PlanContainsRecursiveCte(*optimizer_bundle))
			{
				if (pg_yaap_trace_hooks)
				{
					const std::string desc = pg_yaap::DescribeOptimizerPlan(*optimizer_bundle);
					const char *desc_cstr = desc.c_str();
					yaap::postgres::InvokePgKernelCall([&]() {
						elog(LOG,
							 "pg_yaap: deferring recursive optimizer plan execution optimizer_plan=%s",
							 desc_cstr);
					});
				}
				MemoryContextSwitchTo(old_context);
				state->parallel_scheduler = &pgyaap_parallel_scheduler_sentinel;
				state->parallel_plan = &pgyaap_recursive_plan_sentinel;
				return true;
			}
			if (pg_yaap_trace_hooks)
			{
				const std::string desc = pg_yaap::DescribeOptimizerPlan(*optimizer_bundle);
				const char *desc_cstr = desc.c_str();
				yaap::postgres::InvokePgKernelCall([&]() {
					elog(LOG,
						 "pg_yaap: lowering optimizer physical plan into executor pipeline optimizer_plan=%s",
						 desc_cstr);
				});
			}
			try
			{
				root = pg_yaap::BuildPipelineFromOptimizerPlan(queryDesc, state, *optimizer_bundle);
			}
			catch (...)
			{
				MemoryContextSwitchTo(old_context);
				pg_yaap::pipeline::DestroyRuntimeDsm(state);
				throw;
			}
			if (root == nullptr)
			{
				MemoryContextSwitchTo(old_context);
				pg_yaap::pipeline::DestroyRuntimeDsm(state);
				ereport(ERROR,
						(errmsg("pg_yaap: optimizer physical plan could not be lowered; inspect optimizer-provided bindings and output dictionaries")));
			}
		}

		MemoryContextSwitchTo(old_context);

		if (root == nullptr)
		{
			pg_yaap::pipeline::DestroyRuntimeDsm(state);
			ereport(ERROR,
					(errmsg("pg_yaap: no optimizer physical plan bundle registered for execution")));
		}

		state->parallel_scheduler = &pgyaap_parallel_scheduler_sentinel;
		state->parallel_plan = static_cast<void *>(root.release());
		return true;
	});
}

void
pg_yaap_delete_plan(PgYaapQueryState *state_ptr)
{
	auto *state = reinterpret_cast<pg_yaap::PgYaapQueryState *>(state_ptr);

	if (state == nullptr)
		return;

	state->parallel_scheduler = nullptr;
	if (state->parallel_plan != nullptr)
	{
		if (state->parallel_plan == &pgyaap_recursive_plan_sentinel)
		{
			state->parallel_plan = nullptr;
		}
		else
		{
			auto *root = static_cast<pg_yaap::pipeline::PhysicalOperator *>(state->parallel_plan);
			state->parallel_plan = nullptr;

			/*
			 * Never call FlushErrorState() here: pg_yaap_delete_plan runs inside a
			 * MemoryContext reset callback during transaction abort, where
			 * FlushErrorState() would clobber PostgreSQL's active errordata stack.
			 */
			try
			{
				delete root;
			}
			catch (...)
			{
			}
		}
	}

	pg_yaap::pipeline::DestroyRuntimeDsm(state);
}

bool
pg_yaap_execute_query(QueryDesc *queryDesc, PgYaapQueryState *state_ptr,
						ScanDirection direction, uint64 count)
{
	auto *state = reinterpret_cast<pg_yaap::PgYaapQueryState *>(state_ptr);
	const char *failure_reason = nullptr;

	if (state == nullptr)
		return false;
	if (direction == NoMovementScanDirection)
		return true;
	if (direction != ForwardScanDirection)
		ereport(ERROR,
				(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
				 errmsg("pg_yaap: only forward scan direction is supported")));
	if (count > 0)
		ereport(ERROR,
				(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
				 errmsg("pg_yaap: bounded or incremental portal fetch (count=" UINT64_FORMAT ") is not supported",
						count)));
	if (state->executed)
		return true;
	if (state->parallel_scheduler == nullptr)
		ereport(ERROR,
				(errmsg("pg_yaap: executor state is registered without a scheduler")));

	if (state->parallel_plan == nullptr)
		ereport(ERROR,
			(errmsg("pg_yaap: executor state is registered without a physical plan")));
	bool ok = yaap::postgres::InvokeWithCppToPgBridge([&]() -> bool {
		if (state->parallel_plan == &pgyaap_recursive_plan_sentinel)
		{
			state->parallel_plan = nullptr;
			pg_yaap::OptimizerPlanBundle *optimizer_bundle =
				(queryDesc != nullptr && queryDesc->plannedstmt != nullptr)
					? pg_yaap::LookupOptimizerPlanBundle(queryDesc->plannedstmt)
					: nullptr;
			if (optimizer_bundle == nullptr)
				ereport(ERROR,
						(errmsg("pg_yaap: recursive optimizer plan bundle not found")));
			return pg_yaap::ExecuteRecursiveOptimizerPlan(
				queryDesc, state, *optimizer_bundle, &failure_reason);
		}
		return pg_yaap::pipeline::PgYaapPipelineRun(queryDesc, state, &failure_reason);
	});

	if (!ok)
	{
		ereport(ERROR,
				(errmsg("pg_yaap: optimizer pipeline execution failed: %s",
						failure_reason != nullptr ? failure_reason : "no reason recorded")));
	}
	state->executed = true;

	if (pg_yaap_trace_execution_path)
		elog(LOG, "pg_yaap_path: path=pipeline detail=yaap_pipeline");

	return true;
}

const char *
pg_yaap_get_explain_stats(PgYaapQueryState *state_ptr)
{
	auto *state = reinterpret_cast<pg_yaap::PgYaapQueryState *>(state_ptr);
	return state != nullptr ? state->explain_analyze_stats : nullptr;
}

}  /* extern "C" */
