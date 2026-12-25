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
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "compiler/optimizer_plan_bundle.hpp"
#include "compiler/pipeline_compiler.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/physical/physical_planner.hpp"
#include "optimizer/planner/logical_planner.hpp"
#include "optimizer/rules/logical_optimizer.hpp"
#include "plan_invalidation_deps.hpp"
#include "postgres/binding/plan_capability_validator.hpp"
#include "postgres/binding/plan_time_validator.h"
#include "postgres/binding/query_binder.hpp"
#include "postgres/catalog/partition_pruner.hpp"
#include "postgres/catalog/pg_access_path.hpp"
#include "postgres/catalog/pg_stats_provider.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/functions/function_binder.hpp"
#include "postgres/functions/pg_scalar_function.hpp"

#include "optimizer_registry.hpp"

extern "C" bool pg_yaap_trace_hooks;

namespace pg_yaap {

struct PlanRegistryEntry {
	std::unique_ptr<OptimizerPlanBundle> bundle;
	size_t refcount = 0;
	std::unordered_set<MemoryContext> registered_mcxts;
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
	PG_KERNEL_ERROR = 3,
};

/* Executes inside a pure C++ scope without calling ereport(ERROR), ensuring
 * all C++ stack objects unwind cleanly before any PostgreSQL longjmp. */
BuildPlanOutcome
TryBuildOptimizerPlanCpp(Query *parse,
						 ParamListInfo bound_params,
						 void **out_bundle,
						 ErrorData **out_pg_edata,
						 char *error_buf,
						 size_t error_buf_len) noexcept
{
	try
	{
		auto bundle = std::make_unique<OptimizerPlanBundle>();
		bundle->runtime_partition_prune_fn = &yaap::postgres::PrunePartitionedTableScan;

		yaap::postgres::QueryBinder binder(bundle->type_registry, nullptr, bound_params);
		auto logical_plan = binder.BindQuery(parse);
		if (!logical_plan)
		{
			std::snprintf(error_buf, error_buf_len,
						  "pg_yaap: host query binding returned null");
			return BuildPlanOutcome::FATAL_ERROR;
		}
		if (binder.SawHostAdapterBound() ||
			yaap::SubtreeUsesHostAdapterFunction(logical_plan.get()))
		{
			ErrorData *const_rethrow = nullptr;
			if (!pg_yaap_verify_plan_time_const_eval(parse, &const_rethrow))
			{
				if (const_rethrow != nullptr)
				{
					*out_pg_edata = const_rethrow;
					return BuildPlanOutcome::PG_KERNEL_ERROR;
				}
				return BuildPlanOutcome::UNSUPPORTED;
			}
		}

		using Clock = std::chrono::steady_clock;
		const auto t_log_start = Clock::now();
		const auto &stats_provider = yaap::postgres::PgStatsProvider::Instance();
		yaap::LogicalPlanner logical_planner(&stats_provider);
		logical_plan = logical_planner.Normalize(std::move(logical_plan));
		if (!logical_plan)
		{
			std::snprintf(error_buf, error_buf_len,
						  "pg_yaap: optimizer logical normalization returned null");
			return BuildPlanOutcome::FATAL_ERROR;
		}

		yaap::postgres::PgPartitionPruner partition_pruner(bundle->type_registry);
		yaap::LogicalOptimizer logical_optimizer(&stats_provider, &partition_pruner);
		auto optimized_plan = logical_optimizer.Optimize(std::move(logical_plan));
		if (!optimized_plan)
		{
			std::snprintf(error_buf, error_buf_len,
						  "pg_yaap: optimizer logical optimization returned null");
			return BuildPlanOutcome::FATAL_ERROR;
		}
		const auto t_phys_start = Clock::now();
		bundle->timings.logical_opt_ns = static_cast<uint64_t>(
			std::chrono::duration_cast<std::chrono::nanoseconds>(t_phys_start - t_log_start).count());

		const auto &access_path_provider = yaap::postgres::PgAccessPathProvider::Instance();
		yaap::PhysicalPlanner physical_planner;
		auto physical_plan = physical_planner.CreatePlan(
			std::move(optimized_plan), &access_path_provider, &bundle->type_registry);
		if (!physical_plan)
		{
			std::snprintf(error_buf, error_buf_len,
						  "pg_yaap: optimizer physical planning returned null");
			return BuildPlanOutcome::FATAL_ERROR;
		}
		const auto t_compile_start = Clock::now();
		bundle->timings.physical_plan_ns = static_cast<uint64_t>(
			std::chrono::duration_cast<std::chrono::nanoseconds>(t_compile_start - t_phys_start).count());

		bundle->physical_plan = std::move(physical_plan);
		for (uint32_t relid : binder.ReferencedRelids())
			AppendUniquePlanOid(bundle->relation_oids, relid);

		CollectOptimizerPlanDeps(bundle->physical_plan.get(), *bundle);
		yaap::postgres::CollectParseFuncAcls(parse, bundle->acl_check_func_oids);
		for (uint32_t fn_oid : binder.ExtraFuncAcls())
			AppendUniquePlanOid(bundle->acl_check_func_oids, fn_oid);
		if (binder.UsesTempTable())
			bundle->requires_leader_only = true;

		const auto cap = yaap::postgres::PlanCapabilityValidator::Validate(
			*bundle->physical_plan, bundle->type_registry);
		if (!cap.supported)
		{
			if (pg_yaap_trace_hooks)
			{
				const char *reason_cstr = cap.reason.c_str();
				yaap::postgres::InvokePgKernelCall([&]() {
					elog(LOG, "pg_yaap: capability validator rejected plan before registration: %s",
						 reason_cstr);
				});
			}
			return BuildPlanOutcome::UNSUPPORTED;
		}
		if (cap.used_live_heap_sample)
			bundle->transient_plan = true;
		std::string precompile_err;
		if (!PreCompileOptimizerPlan(*bundle, &precompile_err))
		{
			if (pg_yaap_trace_hooks)
			{
				const char *reason_cstr = precompile_err.c_str();
				yaap::postgres::InvokePgKernelCall([&]() {
					elog(LOG, "pg_yaap: plan-time precompile rejected plan before registration: %s",
						 reason_cstr);
				});
			}
			return BuildPlanOutcome::UNSUPPORTED;
		}
		bundle->timings.physical_compile_ns = static_cast<uint64_t>(
			std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t_compile_start).count());
		if (pg_yaap_trace_hooks)
		{
			const std::string desc = DescribeOptimizerPlan(*bundle);
			const char *desc_cstr = desc.c_str();
			yaap::postgres::InvokePgKernelCall([&]() {
				elog(LOG, "pg_yaap: built optimizer physical plan %s", desc_cstr);
			});
		}
		*out_bundle = bundle.release();
		return BuildPlanOutcome::BUILT;
	}
	catch (yaap::postgres::PgKernelErrorException &e)
	{
		if (out_pg_edata != nullptr)
			*out_pg_edata = e.Detach();
		return BuildPlanOutcome::PG_KERNEL_ERROR;
	}
	catch (const yaap::UnsupportedQueryException &e)
	{
		if (pg_yaap_trace_hooks)
		{
			char msg_copy[2048];
			std::snprintf(msg_copy, sizeof(msg_copy), "%s", e.what() != nullptr ? e.what() : "");
			try
			{
				yaap::postgres::InvokePgKernelCall([&]() {
					elog(LOG, "pg_yaap: optimizer rejected query: %s", msg_copy);
				});
			}
			catch (...)
			{
			}
		}
		return BuildPlanOutcome::UNSUPPORTED;
	}
	catch (const yaap::InternalPlanInvariantException &e)
	{
		std::snprintf(error_buf, error_buf_len,
					  "pg_yaap: internal physical plan invariant violation: %s",
					  e.what() != nullptr ? e.what() : "(null)");
		return BuildPlanOutcome::FATAL_ERROR;
	}
	catch (const std::exception &e)
	{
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
	MemoryContext owner_mcxt;
};

void
OnPlanTagMemoryContextReset(void *arg) noexcept
{
	auto *cb_arg = static_cast<PlanRefCallbackArg *>(arg);
	if (cb_arg == nullptr || cb_arg->plan_id == 0)
		return;
	try
	{
		auto &plans = OptimizerPlans();
		auto it = plans.find(cb_arg->plan_id);
		if (it == plans.end())
			return;
		it->second.registered_mcxts.erase(cb_arg->owner_mcxt);
		if (it->second.refcount > 1)
		{
			--it->second.refcount;
			return;
		}
		plans.erase(it);
	}
	catch (...)
	{
	}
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

	ErrorData *pg_edata = nullptr;
	char error_buf[2048];
	error_buf[0] = '\0';
	const auto outcome = pg_yaap::TryBuildOptimizerPlanCpp(
		parse, bound_params, out_bundle, &pg_edata, error_buf, sizeof(error_buf));
	if (outcome == pg_yaap::BuildPlanOutcome::BUILT)
		return true;
	if (outcome == pg_yaap::BuildPlanOutcome::UNSUPPORTED)
		return false;
	if (outcome == pg_yaap::BuildPlanOutcome::PG_KERNEL_ERROR)
		yaap::postgres::ReThrowTopMemoryErrorData(pg_edata);

	ereport(ERROR, (errmsg("%s", error_buf[0] != '\0' ? error_buf : "pg_yaap: optimizer failed")));
	return false;
}

void
pg_yaap_populate_plannedstmt_deps(PlannedStmt *plannedstmt, Query *parse, void *bundle_ptr)
{
	if (plannedstmt == nullptr)
		return;

	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		MemoryContext target_mcxt = GetMemoryChunkContext(plannedstmt);
		MemoryContext old_mcxt = MemoryContextSwitchTo(target_mcxt);

		struct RestoreContextGuard {
			MemoryContext old_ctx;
			~RestoreContextGuard() noexcept { MemoryContextSwitchTo(old_ctx); }
		} restore_guard{old_mcxt};

		if (parse != nullptr)
		{
			yaap::postgres::InvokePgKernelCall([&]() {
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
			});
		}

		if (bundle_ptr != nullptr)
		{
			auto *bundle = static_cast<pg_yaap::OptimizerPlanBundle *>(bundle_ptr);
			for (uint32_t relid_u32 : bundle->relation_oids)
			{
				const Oid relid = static_cast<Oid>(relid_u32);
				if (OidIsValid(relid))
				{
					yaap::postgres::InvokePgKernelCall([&]() {
						plannedstmt->relationOids = list_append_unique_oid(plannedstmt->relationOids, relid);
					});
				}
			}
			auto append_inval_oid = [&](int cache_id, uint32_t raw_oid) {
				const Oid obj_oid = static_cast<Oid>(raw_oid);
				if (!OidIsValid(obj_oid) || obj_oid < static_cast<Oid>(FirstUnpinnedObjectId))
					return;
				yaap::postgres::InvokePgKernelCall([&]() {
					const uint32 hash_val = GetSysCacheHashValue1(cache_id, ObjectIdGetDatum(obj_oid));
					ListCell *ic = nullptr;
					foreach(ic, plannedstmt->invalItems)
					{
						auto *existing = static_cast<PlanInvalItem *>(lfirst(ic));
						if (existing != nullptr && existing->cacheId == cache_id && existing->hashValue == hash_val)
							return;
					}
					PlanInvalItem *item = makeNode(PlanInvalItem);
					item->cacheId = cache_id;
					item->hashValue = hash_val;
					plannedstmt->invalItems = lappend(plannedstmt->invalItems, item);
				});
			};
			for (uint32_t fn_u32 : bundle->inval_func_oids)
				append_inval_oid(PROCOID, fn_u32);
			for (uint32_t type_u32 : bundle->inval_type_oids)
				append_inval_oid(TYPEOID, type_u32);
			for (uint32_t coll_u32 : bundle->inval_collation_oids)
				append_inval_oid(COLLOID, coll_u32);
		}
	});
}

uint64
pg_yaap_register_optimizer_plan_id(void *bundle_ptr, MemoryContext owner_mcxt)
{
	if (bundle_ptr == nullptr)
		return 0;

	return yaap::postgres::InvokeWithCppToPgBridge([&]() -> uint64 {
		std::unique_ptr<pg_yaap::OptimizerPlanBundle> owned_bundle(
			static_cast<pg_yaap::OptimizerPlanBundle *>(bundle_ptr));
		MemoryContext target_mcxt = (owner_mcxt != nullptr) ? owner_mcxt : CurrentMemoryContext;

		pg_yaap::PlanRefCallbackArg *cb_arg = nullptr;
		MemoryContextCallback *cb = nullptr;
		yaap::postgres::InvokePgKernelCall([&]() {
			cb_arg = static_cast<pg_yaap::PlanRefCallbackArg *>(
				MemoryContextAlloc(target_mcxt, sizeof(pg_yaap::PlanRefCallbackArg)));
			cb = static_cast<MemoryContextCallback *>(
				MemoryContextAlloc(target_mcxt, sizeof(MemoryContextCallback)));
		});

		const uint64_t plan_id = pg_yaap::g_next_plan_id;
		try
		{
			auto &plans = pg_yaap::OptimizerPlans();
			auto &entry = plans[plan_id];
			entry.registered_mcxts.insert(target_mcxt);
			entry.bundle = std::move(owned_bundle);
			entry.refcount = 1;
		}
		catch (...)
		{
			try
			{
				pg_yaap::OptimizerPlans().erase(plan_id);
			}
			catch (...)
			{
			}
			yaap::postgres::InvokePgKernelCall([&]() {
				pfree(cb_arg);
				pfree(cb);
			});
			throw;
		}

		++pg_yaap::g_next_plan_id;
		cb_arg->plan_id = plan_id;
		cb_arg->owner_mcxt = target_mcxt;
		cb->func = pg_yaap::OnPlanTagMemoryContextReset;
		cb->arg = cb_arg;
		MemoryContextRegisterResetCallback(target_mcxt, cb);
		return static_cast<uint64>(plan_id);
	});
}

void
pg_yaap_retain_optimizer_plan_id(uint64 plan_id, MemoryContext owner_mcxt)
{
	if (plan_id == 0)
		return;
	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		auto &plans = pg_yaap::OptimizerPlans();
		auto it = plans.find(static_cast<uint64_t>(plan_id));
		if (it == plans.end())
			return;

		MemoryContext target_mcxt = (owner_mcxt != nullptr) ? owner_mcxt : CurrentMemoryContext;
		if (it->second.registered_mcxts.count(target_mcxt) != 0)
			return;

		pg_yaap::PlanRefCallbackArg *cb_arg = nullptr;
		MemoryContextCallback *cb = nullptr;
		yaap::postgres::InvokePgKernelCall([&]() {
			cb_arg = static_cast<pg_yaap::PlanRefCallbackArg *>(
				MemoryContextAlloc(target_mcxt, sizeof(pg_yaap::PlanRefCallbackArg)));
			cb = static_cast<MemoryContextCallback *>(
				MemoryContextAlloc(target_mcxt, sizeof(MemoryContextCallback)));
		});
		try
		{
			it->second.registered_mcxts.insert(target_mcxt);
		}
		catch (...)
		{
			yaap::postgres::InvokePgKernelCall([&]() {
				pfree(cb_arg);
				pfree(cb);
			});
			throw;
		}
		cb_arg->plan_id = static_cast<uint64_t>(plan_id);
		cb_arg->owner_mcxt = target_mcxt;
		cb->func = pg_yaap::OnPlanTagMemoryContextReset;
		cb->arg = cb_arg;
		++it->second.refcount;
		MemoryContextRegisterResetCallback(target_mcxt, cb);
	});
}

void
pg_yaap_check_explain_table_permissions(Query *parse)
{
	if (parse == nullptr)
		return;
	MemoryContext old_mcxt = CurrentMemoryContext;
	MemoryContext tmp_mcxt = AllocSetContextCreate(old_mcxt, "yaap_explain_acl", ALLOCSET_SMALL_SIZES);
	MemoryContextSwitchTo(tmp_mcxt);
	PlannedStmt *dummy = makeNode(PlannedStmt);
	dummy->rtable = static_cast<List *>(copyObjectImpl(parse->rtable));
	dummy->permInfos = static_cast<List *>(copyObjectImpl(parse->rteperminfos));
	pg_yaap_flatten_subquery_permissions(parse, dummy);
	MemoryContextSwitchTo(old_mcxt);
	PG_TRY();
	{
		(void) ExecCheckPermissions(dummy->rtable, dummy->permInfos, true);
	}
	PG_CATCH();
	{
		MemoryContextDelete(tmp_mcxt);
		PG_RE_THROW();
	}
	PG_END_TRY();
	MemoryContextDelete(tmp_mcxt);
}

void
pg_yaap_check_optimizer_plan_acls(void *bundle_ptr)
{
	if (bundle_ptr == nullptr)
		return;
	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		auto *bundle = static_cast<pg_yaap::OptimizerPlanBundle *>(bundle_ptr);
		yaap::postgres::CheckHostFunctionExecuteAcls(bundle->acl_check_func_oids);
	});
}

bool
pg_yaap_optimizer_plan_is_transient(void *bundle_ptr)
{
	if (bundle_ptr == nullptr)
		return false;
	return static_cast<const pg_yaap::OptimizerPlanBundle *>(bundle_ptr)->transient_plan;
}

void *
pg_yaap_lookup_optimizer_plan_by_id(uint64 plan_id)
{
	if (plan_id == 0)
		return nullptr;
	try
	{
		auto &plans = pg_yaap::OptimizerPlans();
		auto it = plans.find(static_cast<uint64_t>(plan_id));
		return it == plans.end() ? nullptr : it->second.bundle.get();
	}
	catch (...)
	{
		return nullptr;
	}
}

void *
pg_yaap_lookup_optimizer_plan(PlannedStmt *plannedstmt)
{
	try
	{
		return pg_yaap::LookupOptimizerPlanBundle(plannedstmt);
	}
	catch (...)
	{
		return nullptr;
	}
}

void
pg_yaap_discard_optimizer_plan(void *bundle)
{
	try
	{
		delete static_cast<pg_yaap::OptimizerPlanBundle *>(bundle);
	}
	catch (...)
	{
	}
}

char *
pg_yaap_describe_optimizer_plan(void *bundle)
{
	if (bundle == nullptr)
		return nullptr;

	return yaap::postgres::InvokeWithCppToPgBridge([&]() -> char * {
		const std::string text = pg_yaap::DescribeOptimizerPlan(
			*static_cast<pg_yaap::OptimizerPlanBundle *>(bundle));
		const char *cstr = text.c_str();
		return yaap::postgres::InvokePgKernelCall([&]() { return pstrdup(cstr); });
	});
}

}  // extern "C"
