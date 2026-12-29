/*
 * postgres/extension/execute.cpp — thin C++ shim between PostgreSQL executor
 * hooks and the pg_yaap pipeline runtime.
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

#include <chrono>
#include <vector>

#include "common/exec_runtime_config.hpp"
#include "common/query_state.hpp"
#include "compiler/lower_recursive_cte.hpp"
#include "compiler/pipeline_compiler.hpp"
#include "optimizer_registry.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "plan_partition_locks.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/compat/pg_server_priv.h"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/functions/pg_scalar_function.hpp"
#include "recursive_plan_driver.hpp"
#include "runtime/pipeline_leader.hpp"
#include "runtime/runtime_dsm.hpp"
#include "runtime_param_publisher.hpp"

extern "C" void
pg_yaap_sync_exec_runtime_config(void)
{
	pg_yaap::ExecRuntimeConfig cfg{};
	cfg.trace_hooks = pg_yaap_debug_hooks_enabled();
	cfg.trace_execution_path = pg_yaap_debug_path_enabled();
	cfg.jit_mode = static_cast<pg_yaap::ExecJitMode>(pg_yaap_jit_mode);
	cfg.trace_mode = static_cast<pg_yaap::ExecTraceMode>(pg_yaap_trace_mode);
	cfg.can_write_server_files = pg_yaap_compat_can_write_server_files();
	cfg.parallel_max_workers = pg_yaap_parallel_max_workers;
	cfg.memory_limit_mb = pg_yaap_memory_limit_mb;
	cfg.global_memory_limit_mb = pg_yaap_global_memory_limit_mb;
	cfg.runtime_dsa_tranche_id = pg_yaap_runtime_dsa_tranche_id();
	if (pg_yaap_trace_output_dir != nullptr)
		strlcpy(cfg.trace_output_dir, pg_yaap_trace_output_dir, sizeof(cfg.trace_output_dir));
	else
		cfg.trace_output_dir[0] = '\0';
	strlcpy(cfg.bgworker_library_path, pg_yaap_bgworker_library_path, sizeof(cfg.bgworker_library_path));
	pg_yaap::SetExecRuntimeConfig(cfg);
}

extern "C" {

bool
pg_yaap_initialize_plan(QueryDesc *queryDesc, PgYaapQueryState *state)
{
	pg_yaap_sync_exec_runtime_config();
	if (state == nullptr || queryDesc == nullptr || queryDesc->plannedstmt == nullptr)
		return false;

	return yaap::postgres::InvokeWithCppToPgBridge([&]() -> bool {
		MemoryContext old_context = MemoryContextSwitchTo(state->context);
		struct RestoreMcxtGuard {
			MemoryContext saved;
			~RestoreMcxtGuard() noexcept { MemoryContextSwitchTo(saved); }
		} mcxt_guard{old_context};

		if (pg_yaap_debug_hooks_enabled())
		{
			const int root_tag = queryDesc->plannedstmt->planTree != nullptr
				? (int) nodeTag(queryDesc->plannedstmt->planTree) : -1;
			const char *pm_str = queryDesc->plannedstmt->parallelModeNeeded ? "on" : "off";
			const int op_int = (int) queryDesc->operation;
			yaap::postgres::InvokePgKernelCall([&]() {
				elog(DEBUG2,
					 "pg_yaap: initialize_plan root_nodeTag=%d parallelModeNeeded=%s operation=%d",
					 root_tag, pm_str, op_int);
			});
		}

		state->parallel_plan = nullptr;
		state->plan_mode = PG_YAAP_PLAN_NONE;
		state->requires_leader_only = false;
		state->plan_logical_opt_ns = 0;
		state->plan_physical_plan_ns = 0;
		state->plan_physical_compile_ns = 0;
		state->exec_runtime_bind_ns = 0;

		pg_yaap::RegisteredOptimizerPlan *registered_plan =
			pg_yaap::LookupRegisteredOptimizerPlan(queryDesc->plannedstmt);
		if (registered_plan == nullptr)
			YAAP_ERROR("pg_yaap: no optimizer physical plan bundle registered for execution");
		pg_yaap::OptimizerPlanBundle &optimizer_bundle = registered_plan->bundle;
		const pg_yaap::PgPlanHostMetadata &host_meta = registered_plan->host_meta;

		MemoryContextSwitchTo(old_context);
		yaap::postgres::CheckHostFunctionExecuteAcls(host_meta.acl_check_func_oids);
		MemoryContextSwitchTo(state->context);

		state->requires_leader_only = optimizer_bundle.requires_leader_only;
		state->plan_logical_opt_ns = host_meta.timings.logical_opt_ns;
		state->plan_physical_plan_ns = host_meta.timings.physical_plan_ns;
		state->plan_physical_compile_ns = host_meta.timings.physical_compile_ns;
		if (pg_yaap::PlanContainsRecursiveCte(optimizer_bundle))
		{
			if (pg_yaap_debug_hooks_enabled())
			{
				const std::string desc = pg_yaap::DescribeOptimizerPlan(optimizer_bundle);
				const char *desc_cstr = desc.c_str();
				yaap::postgres::InvokePgKernelCall([&]() {
					elog(DEBUG2,
						 "pg_yaap: deferring recursive optimizer plan execution optimizer_plan=%s",
						 desc_cstr);
				});
			}
			state->plan_mode = PG_YAAP_PLAN_RECURSIVE;
			state->parallel_plan = nullptr;
			return true;
		}

		{
			const char *dsm_err = nullptr;
			if (!pg_yaap::pipeline::CreateRuntimeDsm(state, &dsm_err))
			{
				YAAP_ERROR("pg_yaap: %s",
						   dsm_err != nullptr ? dsm_err : "runtime DSM/DSA allocation failed");
			}
		}

		yaap::core::FrozenCompiledPlan compiled_plan;
		try
		{
			if (pg_yaap_debug_hooks_enabled())
			{
				const std::string desc = pg_yaap::DescribeOptimizerPlan(optimizer_bundle);
				const char *desc_cstr = desc.c_str();
				yaap::postgres::InvokePgKernelCall([&]() {
					elog(DEBUG2,
						 "pg_yaap: lowering optimizer physical plan into compiled pipeline plan optimizer_plan=%s",
						 desc_cstr);
				});
			}
			std::string compile_error;
			const auto t_bind_start = std::chrono::steady_clock::now();
			yaap::core::RuntimeValueResolver runtime_resolver =
				[&](const yaap::Expression &expr, yaap::core::Value &out_val) -> bool {
					return pg_yaap::EvalOptimizerRuntimeExpr(
						queryDesc, optimizer_bundle.physical_plan.type_registry, expr, out_val);
				};
			pg_yaap::PrunedScanPartitionMap runtime_pruned_parts;
			const pg_yaap::PrunedScanPartitionMap *pruned_parts_ptr = nullptr;
			if (!pg_yaap::CanReusePrecompiledPlan(optimizer_bundle, state->requires_leader_only) &&
			    pg_yaap::PlanHasPartitionedTableScan(optimizer_bundle.physical_plan.root.get()))
			{
				runtime_pruned_parts = pg_yaap::BuildPrunedScanPartitionMap(
					optimizer_bundle.physical_plan.root.get(),
					optimizer_bundle.physical_plan.type_registry,
					&runtime_resolver);
				pruned_parts_ptr = &runtime_pruned_parts;
			}
			std::vector<yaap::core::RuntimeParamSpec> param_specs;
			compiled_plan = pg_yaap::CompileOptimizerPlan(
				optimizer_bundle,
				state->requires_leader_only,
				&runtime_resolver,
				param_specs,
				&compile_error,
				pruned_parts_ptr);
			if (!compiled_plan.empty())
			{
				if (!pg_yaap::BindAndPublishRuntimeParams(
						queryDesc, state, optimizer_bundle.physical_plan.type_registry, param_specs))
				{
					compiled_plan = yaap::core::FrozenCompiledPlan{};
					if (compile_error.empty())
						compile_error = "failed to evaluate or publish runtime parameters into DSA";
				}
				else
				{
					pg_yaap::AcquireCompiledPlanPartitionLocks(compiled_plan);
				}
			}
			state->exec_runtime_bind_ns = static_cast<uint64_t>(
				std::chrono::duration_cast<std::chrono::nanoseconds>(
					std::chrono::steady_clock::now() - t_bind_start).count());
			if (compiled_plan.empty())
			{
				const char *detail_cstr = compile_error.empty()
					? "unknown lowering failure"
					: yaap::postgres::InvokePgKernelCall([&]() {
						  return MemoryContextStrdup(old_context, compile_error.c_str());
					  });
				YAAP_ERROR("pg_yaap: optimizer physical plan could not be lowered: %s",
						   detail_cstr);
			}

			auto holder = pg_yaap::MakePgUnique<pg_yaap::QueryCompiledPlanHolder>(
				state->context, std::move(compiled_plan));
			state->plan_mode = PG_YAAP_PLAN_PIPELINE;
			state->parallel_plan = static_cast<void *>(holder.release());
			return true;
		}
		catch (...)
		{
			pg_yaap::pipeline::DestroyRuntimeDsm(state);
			throw;
		}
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
			try
			{
				delete holder;
			}
			catch (...)
			{
				/*
				 * Runs inside MemoryContextResetCallback / abort cleanup where
				 * throwing or allocating is forbidden. Destructors of
				 * QueryCompiledPlanHolder and its owned plan tree must never
				 * throw or ereport().
				 */
				Assert(false);
			}
		}
	}

	pg_yaap::pipeline::DestroyRuntimeDsm(state);
}

bool
pg_yaap_execute_query(QueryDesc *queryDesc, PgYaapQueryState *state,
                      ScanDirection direction, uint64 count)
{
	pg_yaap_sync_exec_runtime_config();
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
				YAAP_ERROR("pg_yaap: recursive optimizer plan bundle not found");
			try
			{
				if (state->runtime_dsa == nullptr)
				{
					MemoryContext old_context = MemoryContextSwitchTo(state->context);
					struct RestoreMcxtGuard {
						MemoryContext saved;
						~RestoreMcxtGuard() noexcept { MemoryContextSwitchTo(saved); }
					} mcxt_guard{old_context};

					const char *dsm_err = nullptr;
					if (!pg_yaap::pipeline::CreateRuntimeDsm(state, &dsm_err))
						YAAP_ERROR("pg_yaap: %s",
								   dsm_err != nullptr ? dsm_err : "runtime DSM/DSA allocation failed");
				}
				const bool rec_ok = pg_yaap::ExecuteRecursiveOptimizerPlan(
					queryDesc, state, *optimizer_bundle, &failure_reason);
				if (!rec_ok)
					pg_yaap::pipeline::DestroyRuntimeDsm(state);
				return rec_ok;
			}
			catch (...)
			{
				pg_yaap::pipeline::DestroyRuntimeDsm(state);
				throw;
			}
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

	if (pg_yaap_debug_path_enabled())
		elog(DEBUG1, "pg_yaap_path: path=pipeline detail=yaap_pipeline");

	CHECK_FOR_INTERRUPTS();
	return true;
}

const char *
pg_yaap_get_explain_stats(PgYaapQueryState *state)
{
	return state != nullptr ? state->explain_analyze_stats : nullptr;
}

}  /* extern "C" */
