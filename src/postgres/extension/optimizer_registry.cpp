extern "C" {
#include "postgres.h"
#include "access/transam.h"
#include "executor/executor.h"
#include "nodes/makefuncs.h"
#include "nodes/pg_list.h"
#include "optimizer/optimizer.h"
#include "utils/elog.h"
#include "utils/memutils.h"
#include "utils/syscache.h"
}

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>

#include "postgres/binding/optimizer_plan_bundle.hpp"
#include "postgres/binding/partition_pruner.hpp"
#include "postgres/binding/plan_capability_validator.hpp"
#include "postgres/binding/query_binder.hpp"
#include "postgres/catalog/pg_stats_provider.hpp"
#include "optimizer/rules/optimizer_core.hpp"
#include "physical/physical_planner.hpp"
#include "planner/logical_planner.hpp"
#include "translator/yaap_pipeline_init.hpp"

#include "optimizer_registry.hpp"

extern "C" bool pg_yaap_trace_hooks;

namespace pg_yaap {

struct PlanRegistryEntry {
	std::unique_ptr<OptimizerPlanBundle> bundle;
	size_t refcount = 0;
};

using BundleMap = std::unordered_map<uint64_t, PlanRegistryEntry>;

static BundleMap &
OptimizerPlans()
{
	static BundleMap plans;
	return plans;
}

static uint64_t g_next_plan_id = 1;

OptimizerPlanBundle *
LookupOptimizerPlanBundle(PlannedStmt *plannedstmt)
{
	if (plannedstmt == nullptr)
		return nullptr;

	const uint64 plan_id = pg_yaap_extract_plan_id(plannedstmt);
	if (plan_id == 0)
		return nullptr;
	auto &plans = OptimizerPlans();
	auto it = plans.find(static_cast<uint64_t>(plan_id));
	return it == plans.end() ? nullptr : it->second.bundle.get();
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
						 ParamListInfo bound_params,
						 void **out_bundle,
						 char *error_buf,
						 size_t error_buf_len) noexcept
{
	try
	{
		auto bundle = std::make_unique<OptimizerPlanBundle>();

		yaap::postgres::QueryBinder binder(bundle->type_registry, nullptr, bound_params);
		auto logical_plan = binder.BindQuery(parse);
		if (!logical_plan)
		{
			std::snprintf(error_buf, error_buf_len,
						  "pg_yaap: host query binding returned null");
			return BuildPlanOutcome::FATAL_ERROR;
		}

		const auto &stats_provider = yaap::postgres::PgStatsProvider::Instance();
		yaap::LogicalPlanner logical_planner(&stats_provider);
		logical_plan = logical_planner.Normalize(std::move(logical_plan));
		if (!logical_plan)
		{
			std::snprintf(error_buf, error_buf_len,
						  "pg_yaap: optimizer logical normalization returned null");
			return BuildPlanOutcome::FATAL_ERROR;
		}

		yaap::LogicalOptimizer logical_optimizer(&stats_provider);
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
		for (uint32_t relid : binder.ReferencedRelids())
			AppendUniquePlanOid(bundle->relation_oids, relid);

		{
			auto prune_tree = [&](auto &self, yaap::PhysicalOperator *op) -> void {
				if (op == nullptr)
					return;
				if (op->type == yaap::PhysicalOperatorType::TABLE_SCAN)
				{
					auto &scan = static_cast<yaap::PhysicalTableScan &>(*op);
					if (scan.is_partitioned)
					{
						scan.partitions = yaap::postgres::PrunePartitionedTableScan(
							scan.relid,
							scan.filters,
							scan.table_index,
							bundle->type_registry,
							scan.partitions,
							/*resolve_runtime_leaves=*/false);
					}
				}
				for (auto &ch : op->children)
					self(self, ch.get());
			};
			prune_tree(prune_tree, bundle->physical_plan.get());
		}

		CollectOptimizerPlanDeps(bundle->physical_plan.get(), *bundle);
		if (binder.UsesTempTable())
			bundle->requires_leader_only = true;

		const auto cap = yaap::postgres::PlanCapabilityValidator::Validate(
			*bundle->physical_plan, bundle->type_registry);
		if (!cap.supported)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: capability validator rejected plan before registration: %s",
					 cap.reason.c_str());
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

struct PlanRefCallbackArg {
	uint64_t plan_id;
};

void
OnPlanTagMemoryContextReset(void *arg)
{
	auto *cb_arg = static_cast<PlanRefCallbackArg *>(arg);
	if (cb_arg != nullptr)
		pg_yaap_release_optimizer_plan_id(static_cast<uint64>(cb_arg->plan_id));
}

}  // namespace

}  // namespace pg_yaap

extern "C" {

bool
pg_yaap_try_build_optimizer_plan(Query *parse, ParamListInfo bound_params, void **out_bundle)
{
	if (out_bundle == nullptr)
		return false;

	*out_bundle = nullptr;
	if (parse == nullptr || parse->commandType != CMD_SELECT)
		return false;

	char error_buf[512];
	error_buf[0] = '\0';
	const auto outcome = pg_yaap::TryBuildOptimizerPlanCpp(
		parse, bound_params, out_bundle, error_buf, sizeof(error_buf));
	if (outcome == pg_yaap::BuildPlanOutcome::BUILT)
		return true;
	if (outcome == pg_yaap::BuildPlanOutcome::UNSUPPORTED)
		return false;

	ereport(ERROR, (errmsg("%s", error_buf[0] != '\0' ? error_buf : "pg_yaap: optimizer failed")));
	return false;
}

void
pg_yaap_populate_plannedstmt_deps(PlannedStmt *plannedstmt, Query *parse, void *bundle_ptr)
{
	if (plannedstmt == nullptr)
		return;

	MemoryContext target_mcxt = GetMemoryChunkContext(plannedstmt);
	MemoryContext old_mcxt = MemoryContextSwitchTo(target_mcxt);

	if (parse != nullptr)
	{
		List *dep_rels = NIL;
		List *dep_invals = NIL;
		bool depends_on_role = false;
		extract_query_dependencies(
			reinterpret_cast<Node *>(parse),
			&dep_rels,
			&dep_invals,
			&depends_on_role);

		ListCell *lc = nullptr;
		foreach(lc, dep_rels)
			plannedstmt->relationOids = list_append_unique_oid(plannedstmt->relationOids, lfirst_oid(lc));
		plannedstmt->invalItems = list_concat(plannedstmt->invalItems, dep_invals);
		if (depends_on_role)
			plannedstmt->dependsOnRole = true;
	}

	if (bundle_ptr != nullptr)
	{
		auto *bundle = static_cast<pg_yaap::OptimizerPlanBundle *>(bundle_ptr);
		for (uint32_t relid_u32 : bundle->relation_oids)
		{
			const Oid relid = static_cast<Oid>(relid_u32);
			if (OidIsValid(relid))
				plannedstmt->relationOids = list_append_unique_oid(plannedstmt->relationOids, relid);
		}
		for (uint32_t fn_u32 : bundle->inval_func_oids)
		{
			const Oid fn_oid = static_cast<Oid>(fn_u32);
			if (!OidIsValid(fn_oid) || fn_oid < static_cast<Oid>(FirstUnpinnedObjectId))
				continue;
			const uint32 hash_val = GetSysCacheHashValue1(PROCOID, ObjectIdGetDatum(fn_oid));
			bool already_present = false;
			ListCell *ic = nullptr;
			foreach(ic, plannedstmt->invalItems)
			{
				auto *existing = static_cast<PlanInvalItem *>(lfirst(ic));
				if (existing != nullptr && existing->cacheId == PROCOID && existing->hashValue == hash_val)
				{
					already_present = true;
					break;
				}
			}
			if (!already_present)
			{
				PlanInvalItem *item = makeNode(PlanInvalItem);
				item->cacheId = PROCOID;
				item->hashValue = hash_val;
				plannedstmt->invalItems = lappend(plannedstmt->invalItems, item);
			}
		}
	}

	MemoryContextSwitchTo(old_mcxt);
}

uint64
pg_yaap_register_optimizer_plan_id(void *bundle_ptr, MemoryContext owner_mcxt)
{
	if (bundle_ptr == nullptr)
		return 0;

	MemoryContext target_mcxt = (owner_mcxt != nullptr) ? owner_mcxt : CurrentMemoryContext;
	pg_yaap::PlanRefCallbackArg *cb_arg = nullptr;
	MemoryContextCallback *cb = nullptr;
	PG_TRY();
	{
		cb_arg = static_cast<pg_yaap::PlanRefCallbackArg *>(
			MemoryContextAlloc(target_mcxt, sizeof(pg_yaap::PlanRefCallbackArg)));
		cb = static_cast<MemoryContextCallback *>(
			MemoryContextAlloc(target_mcxt, sizeof(MemoryContextCallback)));
	}
	PG_CATCH();
	{
		delete static_cast<pg_yaap::OptimizerPlanBundle *>(bundle_ptr);
		PG_RE_THROW();
	}
	PG_END_TRY();

	const uint64_t plan_id = pg_yaap::g_next_plan_id;
	try
	{
		std::unique_ptr<pg_yaap::OptimizerPlanBundle> owned_bundle(
			static_cast<pg_yaap::OptimizerPlanBundle *>(bundle_ptr));
		auto &plans = pg_yaap::OptimizerPlans();
		auto &entry = plans[plan_id];
		entry.bundle = std::move(owned_bundle);
		entry.refcount = 1;
	}
	catch (...)
	{
		pfree(cb_arg);
		pfree(cb);
		ereport(ERROR,
				(errcode(ERRCODE_OUT_OF_MEMORY),
				 errmsg("pg_yaap: out of memory registering optimizer plan")));
	}

	++pg_yaap::g_next_plan_id;
	cb_arg->plan_id = plan_id;
	cb->func = pg_yaap::OnPlanTagMemoryContextReset;
	cb->arg = cb_arg;
	MemoryContextRegisterResetCallback(target_mcxt, cb);
	return static_cast<uint64>(plan_id);
}

void
pg_yaap_retain_optimizer_plan_id(uint64 plan_id, MemoryContext owner_mcxt)
{
	if (plan_id == 0)
		return;
	auto &plans = pg_yaap::OptimizerPlans();
	auto it = plans.find(static_cast<uint64_t>(plan_id));
	if (it == plans.end())
		return;

	MemoryContext target_mcxt = (owner_mcxt != nullptr) ? owner_mcxt : CurrentMemoryContext;
	auto *cb_arg = static_cast<pg_yaap::PlanRefCallbackArg *>(
		MemoryContextAlloc(target_mcxt, sizeof(pg_yaap::PlanRefCallbackArg)));
	auto *cb = static_cast<MemoryContextCallback *>(
		MemoryContextAlloc(target_mcxt, sizeof(MemoryContextCallback)));
	cb_arg->plan_id = static_cast<uint64_t>(plan_id);
	cb->func = pg_yaap::OnPlanTagMemoryContextReset;
	cb->arg = cb_arg;
	++it->second.refcount;
	MemoryContextRegisterResetCallback(target_mcxt, cb);
}

void
pg_yaap_release_optimizer_plan_id(uint64 plan_id)
{
	if (plan_id == 0)
		return;
	auto &plans = pg_yaap::OptimizerPlans();
	auto it = plans.find(static_cast<uint64_t>(plan_id));
	if (it == plans.end())
		return;
	if (it->second.refcount > 1)
	{
		--it->second.refcount;
		return;
	}
	plans.erase(it);
}

void *
pg_yaap_lookup_optimizer_plan_by_id(uint64 plan_id)
{
	if (plan_id == 0)
		return nullptr;
	auto &plans = pg_yaap::OptimizerPlans();
	auto it = plans.find(static_cast<uint64_t>(plan_id));
	return it == plans.end() ? nullptr : it->second.bundle.get();
}

void *
pg_yaap_lookup_optimizer_plan(PlannedStmt *plannedstmt)
{
	return pg_yaap::LookupOptimizerPlanBundle(plannedstmt);
}

void
pg_yaap_discard_optimizer_plan(void *bundle)
{
	delete static_cast<pg_yaap::OptimizerPlanBundle *>(bundle);
}

TupleDesc
pg_yaap_build_optimizer_tupdesc(PlannedStmt *plannedstmt)
{
	if (plannedstmt == nullptr ||
		plannedstmt->planTree == nullptr ||
		plannedstmt->planTree->targetlist == NIL)
		return nullptr;
	return ExecCleanTypeFromTL(plannedstmt->planTree->targetlist);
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
