extern "C" {
#include "postgres.h"
#include "utils/elog.h"
#include "utils/memutils.h"
}

#include <cstdio>
#include <memory>
#include <string>
#include <unordered_map>

#include "adapter/postgres/binding/plan_capability_validator.hpp"
#include "adapter/postgres/binding/query_binder.hpp"
#include "optimizer/optimizer_core.hpp"
#include "physical/physical_planner.hpp"
#include "planner/logical_planner.hpp"
#include "parallel/pipeline/yaap_pipeline_init.hpp"

#include "optimizer_registry.hpp"

extern "C" bool pg_yaap_trace_hooks;

namespace pg_yaap {

using BundleMap = std::unordered_map<const PlannedStmt *, std::unique_ptr<OptimizerPlanBundle>>;

static BundleMap &
OptimizerPlans()
{
	static BundleMap plans;
	return plans;
}

OptimizerPlanBundle *
LookupOptimizerPlanBundle(PlannedStmt *plannedstmt)
{
	if (plannedstmt == nullptr)
		return nullptr;

	auto &plans = OptimizerPlans();
	auto it = plans.find(plannedstmt);
	return it == plans.end() ? nullptr : it->second.get();
}

namespace {

enum class BuildPlanOutcome : uint8_t {
	BUILT = 0,
	UNSUPPORTED = 1,
	FATAL_ERROR = 2,
};

/* Executes inside a pure C++ scope without calling ereport(ERROR), ensuring
 * all C++ stack objects unwind cleanly before any PostgreSQL longjmp. */
BuildPlanOutcome
TryBuildOptimizerPlanCpp(Query *parse,
						 void **out_bundle,
						 char *error_buf,
						 size_t error_buf_len) noexcept
{
	try
	{
		auto bundle = std::make_unique<OptimizerPlanBundle>();

		yaap::adapter::postgres::QueryBinder binder(bundle->type_registry);
		auto logical_plan = binder.BindQuery(parse);
		if (!logical_plan)
		{
			std::snprintf(error_buf, error_buf_len,
						  "pg_yaap: host query binding returned null");
			return BuildPlanOutcome::FATAL_ERROR;
		}

		yaap::LogicalPlanner logical_planner;
		logical_plan = logical_planner.Normalize(std::move(logical_plan));
		if (!logical_plan)
		{
			std::snprintf(error_buf, error_buf_len,
						  "pg_yaap: optimizer logical normalization returned null");
			return BuildPlanOutcome::FATAL_ERROR;
		}

		yaap::LogicalOptimizer logical_optimizer;
		auto optimized_plan = logical_optimizer.Optimize(std::move(logical_plan));
		if (!optimized_plan)
		{
			std::snprintf(error_buf, error_buf_len,
						  "pg_yaap: optimizer logical optimization returned null");
			return BuildPlanOutcome::FATAL_ERROR;
		}

		yaap::PhysicalPlanner physical_planner;
		auto physical_plan = physical_planner.CreatePlan(*optimized_plan);
		if (!physical_plan)
		{
			std::snprintf(error_buf, error_buf_len,
						  "pg_yaap: optimizer physical planning returned null");
			return BuildPlanOutcome::FATAL_ERROR;
		}

		bundle->logical_plan = std::move(optimized_plan);
		bundle->physical_plan = std::move(physical_plan);
		bundle->output_targetlist = static_cast<List *>(copyObjectImpl(parse->targetList));

		const auto cap = yaap::adapter::postgres::PlanCapabilityValidator::Validate(
			*bundle->physical_plan, bundle->type_registry);
		if (!cap.supported)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: capability validator rejected plan before registration: %s",
					 cap.reason.c_str());
			return BuildPlanOutcome::UNSUPPORTED;
		}

		const OptimizerPlanSupportStatus support = AnalyzeOptimizerPlanSupport(*bundle);
		if (!support.supported)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer rejected plan before registration at %s: %s",
					 support.path.c_str(),
					 support.detail.c_str());
			return BuildPlanOutcome::UNSUPPORTED;
		}
		if (pg_yaap_trace_hooks)
		{
			const std::string desc = DescribeOptimizerPlan(*bundle);
			elog(LOG, "pg_yaap: built optimizer physical plan %s", desc.c_str());
		}
		*out_bundle = bundle.release();
		return BuildPlanOutcome::BUILT;
	}
	catch (const yaap::UnsupportedQueryException &e)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer rejected query: %s",
				 e.what() != nullptr ? e.what() : "");
		return BuildPlanOutcome::UNSUPPORTED;
	}
	catch (const std::exception &e)
	{
		const std::string message = e.what() != nullptr ? e.what() : "";
		if (message.rfind("Unsupported query shape:", 0) == 0 ||
			message.rfind("Unsupported ", 0) == 0)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer rejected query: %s", message.c_str());
			return BuildPlanOutcome::UNSUPPORTED;
		}
		std::snprintf(error_buf, error_buf_len,
					  "pg_yaap: optimizer failed: %s",
					  e.what() != nullptr ? e.what() : "(null)");
		return BuildPlanOutcome::FATAL_ERROR;
	}
	catch (...)
	{
		std::snprintf(error_buf, error_buf_len,
					  "pg_yaap: optimizer failed with unknown exception");
		return BuildPlanOutcome::FATAL_ERROR;
	}
}

void
OnPlannedStmtMemoryContextReset(void *arg)
{
	pg_yaap_unregister_optimizer_plan(static_cast<PlannedStmt *>(arg));
}

}  // namespace

}  // namespace pg_yaap

extern "C" {

bool
pg_yaap_try_build_optimizer_plan(Query *parse, void **out_bundle)
{
	if (out_bundle == nullptr)
		return false;

	*out_bundle = nullptr;
	if (parse == nullptr || parse->commandType != CMD_SELECT)
		return false;

	char error_buf[512];
	error_buf[0] = '\0';
	const auto outcome = pg_yaap::TryBuildOptimizerPlanCpp(
		parse, out_bundle, error_buf, sizeof(error_buf));
	if (outcome == pg_yaap::BuildPlanOutcome::BUILT)
		return true;
	if (outcome == pg_yaap::BuildPlanOutcome::UNSUPPORTED)
		return false;

	ereport(ERROR, (errmsg("%s", error_buf[0] != '\0' ? error_buf : "pg_yaap: optimizer failed")));
	return false;
}

void
pg_yaap_register_optimizer_plan(PlannedStmt *plannedstmt, void *bundle)
{
	if (plannedstmt == nullptr || bundle == nullptr)
		return;

	auto &plans = pg_yaap::OptimizerPlans();
	const bool already_registered = (plans.find(plannedstmt) != plans.end());
	plans[plannedstmt] = std::unique_ptr<pg_yaap::OptimizerPlanBundle>(
		static_cast<pg_yaap::OptimizerPlanBundle *>(bundle));

	/* Tie bundle lifetime to the PlannedStmt's owning MemoryContext so any
	 * pre-ExecutorEnd abort, portal drop, or context reset frees the C++
	 * bundle before AllocSet can ever recycle the PlannedStmt* address. */
	if (!already_registered)
	{
		MemoryContext owner_mcxt = GetMemoryChunkContext(plannedstmt);
		if (owner_mcxt != nullptr)
		{
			auto *cb = static_cast<MemoryContextCallback *>(
				MemoryContextAlloc(owner_mcxt, sizeof(MemoryContextCallback)));
			cb->func = pg_yaap::OnPlannedStmtMemoryContextReset;
			cb->arg = plannedstmt;
			MemoryContextRegisterResetCallback(owner_mcxt, cb);
		}
	}
}

void *
pg_yaap_lookup_optimizer_plan(PlannedStmt *plannedstmt)
{
	return pg_yaap::LookupOptimizerPlanBundle(plannedstmt);
}

void
pg_yaap_unregister_optimizer_plan(PlannedStmt *plannedstmt)
{
	if (plannedstmt == nullptr)
		return;

	auto &plans = pg_yaap::OptimizerPlans();
	plans.erase(plannedstmt);
}

void
pg_yaap_discard_optimizer_plan(void *bundle)
{
	delete static_cast<pg_yaap::OptimizerPlanBundle *>(bundle);
}

TupleDesc
pg_yaap_build_optimizer_tupdesc(void *bundle)
{
	if (bundle == nullptr)
		return nullptr;
	return pg_yaap::BuildOptimizerOutputTupleDesc(
		*static_cast<pg_yaap::OptimizerPlanBundle *>(bundle));
}

char *
pg_yaap_describe_optimizer_plan(void *bundle)
{
	if (bundle == nullptr)
		return nullptr;

	const std::string text = pg_yaap::DescribeOptimizerPlan(
		*static_cast<pg_yaap::OptimizerPlanBundle *>(bundle));
	return pstrdup(text.c_str());
}

}  // extern "C"
