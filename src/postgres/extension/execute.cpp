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
#include "plan/compiled_plan_arena.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/pipeline_leader.hpp"
#include "common/query_state.hpp"
#include "runtime/runtime_dsm.hpp"
#include "compiler/yaap_recursive_executor.hpp"
#include <chrono>

#include "compiler/pipeline_compiler.hpp"

#include "postgres/compat/pg_yaap_guc.h"

extern "C" {

bool
pg_yaap_initialize_plan(QueryDesc *queryDesc, PgYaapQueryState *state)
{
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
		state->plan_mode = PG_YAAP_PLAN_NONE;
		state->requires_leader_only = false;
		state->plan_logical_opt_ns = 0;
		state->plan_physical_plan_ns = 0;
		state->plan_physical_compile_ns = 0;
		state->exec_runtime_bind_ns = 0;

		pg_yaap::OptimizerPlanBundle *optimizer_bundle =
			pg_yaap::LookupOptimizerPlanBundle(queryDesc->plannedstmt);
		if (optimizer_bundle == nullptr)
		{
			MemoryContextSwitchTo(old_context);
			ereport(ERROR,
					(errmsg("pg_yaap: no optimizer physical plan bundle registered for execution")));
		}

		state->requires_leader_only = optimizer_bundle->requires_leader_only;
		state->plan_logical_opt_ns = optimizer_bundle->timings.logical_opt_ns;
		state->plan_physical_plan_ns = optimizer_bundle->timings.physical_plan_ns;
		state->plan_physical_compile_ns = optimizer_bundle->timings.physical_compile_ns;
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
			state->plan_mode = PG_YAAP_PLAN_RECURSIVE;
			state->parallel_plan = nullptr;
			return true;
		}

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

		yaap::core::FrozenCompiledPlan compiled_plan;
		{
			if (pg_yaap_trace_hooks)
			{
				const std::string desc = pg_yaap::DescribeOptimizerPlan(*optimizer_bundle);
				const char *desc_cstr = desc.c_str();
				yaap::postgres::InvokePgKernelCall([&]() {
					elog(LOG,
						 "pg_yaap: lowering optimizer physical plan into compiled pipeline plan optimizer_plan=%s",
						 desc_cstr);
				});
			}
			std::string compile_error;
			const auto t_bind_start = std::chrono::steady_clock::now();
			try
			{
				compiled_plan = pg_yaap::CompileOptimizerPlan(
					queryDesc, state, *optimizer_bundle, &compile_error);
			}
			catch (...)
			{
				MemoryContextSwitchTo(old_context);
				pg_yaap::pipeline::DestroyRuntimeDsm(state);
				throw;
			}
			state->exec_runtime_bind_ns = static_cast<uint64_t>(
				std::chrono::duration_cast<std::chrono::nanoseconds>(
					std::chrono::steady_clock::now() - t_bind_start).count());
			if (compiled_plan.empty())
			{
				const char *detail_cstr = compile_error.empty()
					? "unknown lowering failure"
					: MemoryContextStrdup(old_context, compile_error.c_str());
				MemoryContextSwitchTo(old_context);
				pg_yaap::pipeline::DestroyRuntimeDsm(state);
				ereport(ERROR,
						(errmsg("pg_yaap: optimizer physical plan could not be lowered: %s",
								detail_cstr)));
			}
		}

		if (compiled_plan.empty())
		{
			MemoryContextSwitchTo(old_context);
			pg_yaap::pipeline::DestroyRuntimeDsm(state);
			ereport(ERROR,
					(errmsg("pg_yaap: no optimizer physical plan bundle registered for execution")));
		}

		auto *holder = new pg_yaap::QueryCompiledPlanHolder(std::move(compiled_plan));
		MemoryContextSwitchTo(old_context);
		state->plan_mode = PG_YAAP_PLAN_PIPELINE;
		state->parallel_plan = static_cast<void *>(holder);
		return true;
	});
}

void
pg_yaap_delete_plan(PgYaapQueryState *state)
{
	if (state == nullptr)
		return;

	const PgYaapPlanMode mode = state->plan_mode;
	state->plan_mode = PG_YAAP_PLAN_NONE;
	if (state->parallel_plan != nullptr)
	{
		void *raw_plan = state->parallel_plan;
		state->parallel_plan = nullptr;
		if (mode == PG_YAAP_PLAN_PIPELINE)
		{
			auto *holder = static_cast<pg_yaap::QueryCompiledPlanHolder *>(raw_plan);

			/*
			 * Never call FlushErrorState() here: pg_yaap_delete_plan runs inside a
			 * MemoryContext reset callback during transaction abort, where
			 * FlushErrorState() would clobber PostgreSQL's active errordata stack.
			 */
			try
			{
				delete holder;
			}
			catch (...)
			{
			}
		}
	}

	pg_yaap::pipeline::DestroyRuntimeDsm(state);
}

bool
pg_yaap_execute_query(QueryDesc *queryDesc, PgYaapQueryState *state,
						ScanDirection direction, uint64 count)
{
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
	if (state->plan_mode == PG_YAAP_PLAN_NONE)
		ereport(ERROR,
				(errmsg("pg_yaap: executor state is registered without an initialized plan")));

	if (state->plan_mode == PG_YAAP_PLAN_PIPELINE && state->parallel_plan == nullptr)
		ereport(ERROR,
			(errmsg("pg_yaap: executor state is registered without a physical plan")));
	bool ok = yaap::postgres::InvokeWithCppToPgBridge([&]() -> bool {
		if (state->plan_mode == PG_YAAP_PLAN_RECURSIVE)
		{
			state->plan_mode = PG_YAAP_PLAN_NONE;
			pg_yaap::OptimizerPlanBundle *optimizer_bundle =
				(queryDesc != nullptr && queryDesc->plannedstmt != nullptr)
					? pg_yaap::LookupOptimizerPlanBundle(queryDesc->plannedstmt)
					: nullptr;
			if (optimizer_bundle == nullptr)
				ereport(ERROR,
						(errmsg("pg_yaap: recursive optimizer plan bundle not found")));
			if (state->runtime_dsa == nullptr)
			{
				const char *dsm_err = nullptr;
				if (!pg_yaap::pipeline::CreateRuntimeDsm(state, &dsm_err))
					ereport(ERROR,
							(errmsg("pg_yaap: %s",
									dsm_err != nullptr ? dsm_err : "runtime DSM/DSA allocation failed")));
			}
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

	CHECK_FOR_INTERRUPTS();
	return true;
}

const char *
pg_yaap_get_explain_stats(PgYaapQueryState *state)
{
	return state != nullptr ? state->explain_analyze_stats : nullptr;
}

}  /* extern "C" */
