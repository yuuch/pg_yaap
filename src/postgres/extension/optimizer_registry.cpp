extern "C" {
#include "postgres.h"
#include "access/transam.h"
#include "executor/executor.h"
#include "nodes/makefuncs.h"
#include "nodes/pg_list.h"
#include "optimizer/optimizer.h"
#include "storage/ipc.h"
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
#include "optimizer/physical/physical_planner.hpp"
#include "optimizer/planner/logical_planner.hpp"
#include "optimizer/rules/logical_optimizer.hpp"
#include "plan_invalidation_deps.hpp"
#include "plan_partition_locks.hpp"
#include "postgres/binding/pg_query_readonly.hpp"
#include "postgres/binding/plan_capability_validator.hpp"
#include "postgres/binding/plan_time_validator.h"
#include "postgres/binding/query_binder.hpp"
#include "postgres/catalog/partition_pruner.hpp"
#include "postgres/catalog/pg_access_path.hpp"
#include "postgres/catalog/pg_stats_provider.hpp"
#include "postgres/compat/pg_chunk_allocator.hpp"
#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/functions/function_binder.hpp"
#include "postgres/functions/pg_scalar_function.hpp"

#include "optimizer_registry.hpp"

namespace pg_yaap {

struct PlanRegistryEntry {
	std::unique_ptr<RegisteredOptimizerPlan> plan;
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

static MemoryContext g_optimizer_plan_cache_mcxt = nullptr;

static MemoryContext
GetOptimizerPlanCacheMemoryContext()
{
	if (g_optimizer_plan_cache_mcxt == nullptr)
	{
		MemoryContext parent = (CacheMemoryContext != nullptr)
			? CacheMemoryContext
			: TopMemoryContext;
		g_optimizer_plan_cache_mcxt = yaap::postgres::InvokePgKernelCall([&]() {
			return AllocSetContextCreate(
				parent,
				"pg_yaap plan cache",
				ALLOCSET_DEFAULT_SIZES);
		});
	}
	return g_optimizer_plan_cache_mcxt;
}

static void
MaybeResetOptimizerPlanCacheMemoryContext() noexcept
{
	if (g_optimizer_plan_cache_mcxt != nullptr && OptimizerPlans().empty())
	{
		MemoryContext mcxt = g_optimizer_plan_cache_mcxt;
		yaap::postgres::InvokePgCleanupNoThrow([mcxt]() {
			MemoryContextReset(mcxt);
		});
	}
}

static bool g_optimizer_registry_exit_hook_registered = false;

static void
ReleaseOptimizerPlansOnExit(int /*code*/, Datum /*arg*/)
{
	/* Release plan objects and any pfree() calls into g_optimizer_plan_cache_mcxt
	 * while CacheMemoryContext is still alive so static destructors at
	 * __cxa_finalize become no-ops. */
	try
	{
		BundleMap drained;
		drained.swap(OptimizerPlans());
		drained.clear();
		MaybeResetOptimizerPlanCacheMemoryContext();
	}
	catch (...)
	{
	}
}

static void
EnsureOptimizerRegistryExitHook()
{
	if (g_optimizer_registry_exit_hook_registered)
		return;
	yaap::postgres::InvokePgKernelCall([]() {
		before_shmem_exit(ReleaseOptimizerPlansOnExit, (Datum) 0);
	});
	g_optimizer_registry_exit_hook_registered = true;
}

static uint64_t g_next_plan_id = 1;

static RegisteredOptimizerPlan *
LookupRegisteredOptimizerPlanById(uint64 plan_id)
{
	if (plan_id == 0)
		return nullptr;
	auto &plans = OptimizerPlans();
	auto it = plans.find(static_cast<uint64_t>(plan_id));
	return it == plans.end() ? nullptr : it->second.plan.get();
}

RegisteredOptimizerPlan *
LookupRegisteredOptimizerPlan(PlannedStmt *plannedstmt)
{
	if (plannedstmt == nullptr)
		return nullptr;
	return LookupRegisteredOptimizerPlanById(pg_yaap_extract_plan_id(plannedstmt));
}

OptimizerPlanBundle *
LookupOptimizerPlanBundle(PlannedStmt *plannedstmt)
{
	auto *registered = LookupRegisteredOptimizerPlan(plannedstmt);
	return registered != nullptr ? &registered->bundle : nullptr;
}

namespace {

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
		MaybeResetOptimizerPlanCacheMemoryContext();
	}
	catch (...)
	{
	}
}

uint64
RegisterOwnedOptimizerPlan(std::unique_ptr<RegisteredOptimizerPlan> owned_plan,
                           MemoryContext owner_mcxt)
{
	if (!owned_plan)
		return 0;
	const uint64_t plan_id = g_next_plan_id;
	EnsureOptimizerRegistryExitHook();
	if (owner_mcxt == nullptr)
	{
		auto &plans = OptimizerPlans();
		auto &entry = plans[plan_id];
		entry.plan = std::move(owned_plan);
		entry.refcount = 1;
		++g_next_plan_id;
		return static_cast<uint64>(plan_id);
	}

	PlanRefCallbackArg *cb_arg = nullptr;
	MemoryContextCallback *cb = nullptr;
	yaap::postgres::InvokePgKernelCall([&]() {
		cb_arg = static_cast<PlanRefCallbackArg *>(
			MemoryContextAlloc(owner_mcxt, sizeof(PlanRefCallbackArg)));
		cb = static_cast<MemoryContextCallback *>(
			MemoryContextAlloc(owner_mcxt, sizeof(MemoryContextCallback)));
	});

	try
	{
		auto &plans = OptimizerPlans();
		auto &entry = plans[plan_id];
		entry.registered_mcxts.insert(owner_mcxt);
		entry.plan = std::move(owned_plan);
		entry.refcount = 1;
	}
	catch (...)
	{
		try
		{
			OptimizerPlans().erase(plan_id);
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

	++g_next_plan_id;
	cb_arg->plan_id = plan_id;
	cb_arg->owner_mcxt = owner_mcxt;
	cb->func = OnPlanTagMemoryContextReset;
	cb->arg = cb_arg;
	MemoryContextRegisterResetCallback(owner_mcxt, cb);
	return static_cast<uint64>(plan_id);
}

enum class BuildPlanOutcome : uint8_t {
	BUILT = 0,
	UNSUPPORTED = 1,
	FATAL_ERROR = 2,
	PG_KERNEL_ERROR = 3,
};

/* Executes inside a pure C++ scope without calling ereport(ERROR), ensuring
 * all C++ stack objects unwind cleanly before any PostgreSQL longjmp. */
BuildPlanOutcome
TryBuildOptimizerPlanCpp(const Query *parse,
						 ParamListInfo bound_params,
						 MemoryContext owner_mcxt,
						 uint64 *out_plan_id,
						 ErrorData **out_pg_edata,
						 char *error_buf,
						 size_t error_buf_len) noexcept
{
	try
	{
		struct PlanCacheResetOnFailureGuard {
			bool active = false;
			~PlanCacheResetOnFailureGuard() noexcept
			{
				if (active)
					MaybeResetOptimizerPlanCacheMemoryContext();
			}
		} plan_cache_reset_guard;
		auto registered = std::make_unique<RegisteredOptimizerPlan>();
		auto &bundle = registered->bundle;
		auto &host_meta = registered->host_meta;
		host_meta.compiled_numeric_mode = static_cast<uint8_t>(pg_yaap_numeric_mode);

		yaap::core::TypeRegistry type_registry;
		std::unique_ptr<yaap::LogicalOperator> logical_plan;
		std::vector<uint32_t> binder_extra_func_acls;
		{
			yaap::postgres::QueryBinder binder(type_registry, nullptr, bound_params);
			logical_plan = binder.BindQuery(parse);
			if (!logical_plan)
			{
				std::snprintf(error_buf, error_buf_len,
							  "pg_yaap: host query binding returned null");
				return BuildPlanOutcome::FATAL_ERROR;
			}
			for (uint32_t relid : binder.ReferencedRelids())
				AppendUniquePlanOid(host_meta.relation_oids, relid);
			binder_extra_func_acls = binder.ExtraFuncAcls();
			if (binder.UsesTempTable())
				bundle.requires_leader_only = true;
		}

		using Clock = std::chrono::steady_clock;
		const auto t_log_start = Clock::now();
		const auto &stats_provider = yaap::postgres::PgStatsProvider::Instance();
		const bool verify_optimizer = pg_yaap_verify_optimizer;
		uint64_t disabled_passes = 0;
		if (pg_yaap_disabled_optimizers != nullptr && pg_yaap_disabled_optimizers[0] != '\0')
		{
			std::string bad_tok;
			if (!yaap::ParseDisabledOptimizers(pg_yaap_disabled_optimizers, disabled_passes, bad_tok))
			{
				std::snprintf(error_buf, error_buf_len,
							  "pg_yaap: invalid pg_yaap.disabled_optimizers token: %s",
							  bad_tok.c_str());
				return BuildPlanOutcome::FATAL_ERROR;
			}
		}
		yaap::LogicalPlanner logical_planner(&stats_provider, verify_optimizer);
		logical_plan = logical_planner.Normalize(std::move(logical_plan));
		if (!logical_plan)
		{
			std::snprintf(error_buf, error_buf_len,
						  "pg_yaap: optimizer logical normalization returned null");
			return BuildPlanOutcome::FATAL_ERROR;
		}

		std::unique_ptr<yaap::LogicalOperator> optimized_plan;
		{
			yaap::postgres::PgPartitionPruner partition_pruner(type_registry);
			yaap::LogicalOptimizer logical_optimizer(
				&stats_provider, &partition_pruner, disabled_passes, verify_optimizer);
			optimized_plan = logical_optimizer.Optimize(std::move(logical_plan));
		}
		if (!optimized_plan)
		{
			std::snprintf(error_buf, error_buf_len,
						  "pg_yaap: optimizer logical optimization returned null");
			return BuildPlanOutcome::FATAL_ERROR;
		}
		const auto t_phys_start = Clock::now();
		host_meta.timings.logical_opt_ns = static_cast<uint64_t>(
			std::chrono::duration_cast<std::chrono::nanoseconds>(t_phys_start - t_log_start).count());

		const auto &access_path_provider = yaap::postgres::PgAccessPathProvider::Instance();
		yaap::PhysicalPlanner physical_planner;
		auto physical_plan = physical_planner.CreatePlan(
			std::move(optimized_plan), &access_path_provider, std::move(type_registry), verify_optimizer);
		if (physical_plan.Empty())
		{
			std::snprintf(error_buf, error_buf_len,
						  "pg_yaap: optimizer physical planning returned null");
			return BuildPlanOutcome::FATAL_ERROR;
		}
		const auto t_compile_start = Clock::now();
		host_meta.timings.physical_plan_ns = static_cast<uint64_t>(
			std::chrono::duration_cast<std::chrono::nanoseconds>(t_compile_start - t_phys_start).count());

		bundle.physical_plan = std::move(physical_plan);
		if (CollectOptimizerPlanDeps(bundle.physical_plan, host_meta))
			bundle.requires_leader_only = true;
		yaap::postgres::CollectParseFuncAcls(parse, host_meta.acl_check_func_oids);
		for (uint32_t fn_oid : binder_extra_func_acls)
			AppendUniquePlanOid(host_meta.acl_check_func_oids, fn_oid);

		const auto cap = yaap::postgres::PlanCapabilityValidator::Validate(bundle.physical_plan);
		if (!cap.supported)
		{
			if (pg_yaap_debug_hooks_enabled())
			{
				const char *reason_cstr = cap.reason.c_str();
				yaap::postgres::InvokePgKernelCall([&]() {
					elog(DEBUG2, "pg_yaap: capability validator rejected plan before registration: %s",
						 reason_cstr);
				});
			}
			return BuildPlanOutcome::UNSUPPORTED;
		}
		MemoryContext plan_cache_mcxt = GetOptimizerPlanCacheMemoryContext();
		plan_cache_reset_guard.active = true;
		const auto plan_cache_res = yaap::core::ChunkMemoryResource::FromOps(
			&yaap::postgres::PgChunkAllocatorOps(),
			plan_cache_mcxt);
		PrunedScanPartitionMap plan_pruned_parts;
		const bool has_part_scans = PlanHasPartitionedTableScan(bundle.physical_plan.root.get());
		if (has_part_scans)
		{
			plan_pruned_parts = BuildPrunedScanPartitionMap(
				bundle.physical_plan.root.get(),
				bundle.physical_plan.type_registry,
				nullptr);
		}
		std::string precompile_err;
		if (!PreCompileOptimizerPlan(
				bundle,
				&precompile_err,
				plan_cache_res,
				has_part_scans ? &plan_pruned_parts : nullptr))
		{
			if (pg_yaap_debug_hooks_enabled())
			{
				const char *reason_cstr = precompile_err.c_str();
				yaap::postgres::InvokePgKernelCall([&]() {
					elog(DEBUG2, "pg_yaap: plan-time precompile rejected plan before registration: %s",
						 reason_cstr);
				});
			}
			return BuildPlanOutcome::UNSUPPORTED;
		}
		host_meta.timings.physical_compile_ns = static_cast<uint64_t>(
			std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t_compile_start).count());
		if (pg_yaap_debug_hooks_enabled())
		{
			const std::string desc = DescribeOptimizerPlan(bundle);
			const char *desc_cstr = desc.c_str();
			yaap::postgres::InvokePgKernelCall([&]() {
				elog(DEBUG2, "pg_yaap: built optimizer physical plan %s", desc_cstr);
			});
		}
		*out_plan_id = RegisterOwnedOptimizerPlan(std::move(registered), owner_mcxt);
		if (*out_plan_id != 0)
		{
			plan_cache_reset_guard.active = false;
			return BuildPlanOutcome::BUILT;
		}
		return BuildPlanOutcome::FATAL_ERROR;
	}
	catch (yaap::postgres::PgKernelErrorException &e)
	{
		if (e.sqlerrcode() == ERRCODE_STATEMENT_TOO_COMPLEX)
			return BuildPlanOutcome::UNSUPPORTED;
		if (out_pg_edata != nullptr)
			*out_pg_edata = e.Detach();
		return BuildPlanOutcome::PG_KERNEL_ERROR;
	}
	catch (const yaap::UnsupportedQueryException &e)
	{
		if (pg_yaap_debug_hooks_enabled())
		{
			char msg_copy[2048];
			std::snprintf(msg_copy, sizeof(msg_copy), "%s", e.what() != nullptr ? e.what() : "");
			try
			{
				yaap::postgres::InvokePgKernelCall([&]() {
					elog(DEBUG2, "pg_yaap: optimizer rejected query: %s", msg_copy);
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
					  "pg_yaap: internal plan invariant violation: %s",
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

}  // namespace

}  // namespace pg_yaap

extern "C" {

bool
pg_yaap_validate_disabled_optimizers_csv(const char *csv,
										 char *err_token_buf,
										 size_t err_token_buf_len)
{
	return yaap::postgres::InvokeWithCppToPgBridge([&]() -> bool {
		if (err_token_buf != nullptr && err_token_buf_len > 0)
			err_token_buf[0] = '\0';
		if (csv == nullptr || csv[0] == '\0')
			return true;
		uint64_t mask = 0;
		std::string bad_token;
		if (yaap::ParseDisabledOptimizers(csv, mask, bad_token))
			return true;
		if (err_token_buf != nullptr && err_token_buf_len > 0)
			std::snprintf(err_token_buf, err_token_buf_len, "%s", bad_token.c_str());
		return false;
	});
}

bool
pg_yaap_try_build_optimizer_plan(const Query *parse,
								 ParamListInfo bound_params,
								 MemoryContext owner_mcxt,
								 uint64 *out_plan_id)
{
	pg_yaap_sync_exec_runtime_config();
	if (out_plan_id == nullptr)
		return false;

	*out_plan_id = 0;
	if (parse == nullptr || parse->commandType != CMD_SELECT)
		return false;

	ErrorData *pg_edata = nullptr;
	char error_buf[2048];
	error_buf[0] = '\0';
	const auto outcome = pg_yaap::TryBuildOptimizerPlanCpp(
		parse, bound_params, owner_mcxt, out_plan_id, &pg_edata, error_buf, sizeof(error_buf));
	if (outcome == pg_yaap::BuildPlanOutcome::BUILT)
		return true;
	if (outcome == pg_yaap::BuildPlanOutcome::UNSUPPORTED)
		return false;
	if (outcome == pg_yaap::BuildPlanOutcome::PG_KERNEL_ERROR)
		yaap::postgres::ReThrowTopMemoryErrorData(pg_edata);

	ereport(ERROR, (errmsg("%s", error_buf[0] != '\0' ? error_buf : "pg_yaap: optimizer failed")));
	return false;
}

char *
pg_yaap_snapshot_query_tree(const Query *parse)
{
	if (parse == nullptr)
		return nullptr;
	return nodeToString(parse);
}

void
pg_yaap_verify_query_tree_unmodified(const Query *parse,
									 char *snapshot,
									 const char *hook_name)
{
	if (snapshot == nullptr)
		return;
	if (parse == nullptr)
	{
		pfree(snapshot);
		return;
	}
	char *after = nodeToString(parse);
	const bool changed = (after == nullptr || std::strcmp(snapshot, after) != 0);
	if (after != nullptr)
		pfree(after);
	pfree(snapshot);
	if (changed)
	{
		ereport(ERROR,
				(errcode(ERRCODE_INTERNAL_ERROR),
				 errmsg("pg_yaap: %s mutated incoming Query tree in-place",
						hook_name != nullptr ? hook_name : "hook")));
	}
}

void
pg_yaap_populate_plannedstmt_deps(PlannedStmt *plannedstmt, const Query *parse, uint64 plan_id)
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
			List *dep_rels = NIL;
			List *dep_invals = NIL;
			bool depends_on_role = false;
			yaap::postgres::binder_detail::PgExtractQueryDependenciesReadOnly(
				parse, &dep_rels, &dep_invals, &depends_on_role);
			yaap::postgres::InvokePgKernelCall([&]() {
				ListCell *lc = nullptr;
				foreach(lc, dep_rels)
					plannedstmt->relationOids = list_append_unique_oid(plannedstmt->relationOids, lfirst_oid(lc));
				plannedstmt->invalItems = list_concat(plannedstmt->invalItems, dep_invals);
				if (depends_on_role)
					plannedstmt->dependsOnRole = true;
			});
		}

		if (auto *registered = pg_yaap::LookupRegisteredOptimizerPlanById(plan_id))
		{
			const auto &host_meta = registered->host_meta;
			for (uint32_t relid_u32 : host_meta.relation_oids)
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
					const uint32 hash_val = GetSysCacheHashValue1(
						pg_yaap_compat_syscache_id(cache_id), ObjectIdGetDatum(obj_oid));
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
			for (uint32_t fn_u32 : host_meta.inval_func_oids)
				append_inval_oid(PROCOID, fn_u32);
			for (uint32_t type_u32 : host_meta.inval_type_oids)
				append_inval_oid(TYPEOID, type_u32);
			for (uint32_t coll_u32 : host_meta.inval_collation_oids)
				append_inval_oid(COLLOID, coll_u32);
		}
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
pg_yaap_check_explain_table_permissions(const Query *parse)
{
	if (parse == nullptr)
		return;
	MemoryContext volatile old_mcxt = CurrentMemoryContext;
	MemoryContext volatile tmp_mcxt = AllocSetContextCreate(
		old_mcxt, "yaap_explain_acl", ALLOCSET_SMALL_SIZES);
	PG_TRY();
	{
		MemoryContextSwitchTo(tmp_mcxt);
		PlannedStmt *dummy = makeNode(PlannedStmt);
		dummy->rtable = static_cast<List *>(copyObjectImpl(parse->rtable));
		pg_yaap_compat_copy_query_perminfos(dummy, parse);
		pg_yaap_flatten_subquery_permissions(parse, dummy);
		MemoryContextSwitchTo(old_mcxt);
		(void) PG_YAAP_EXEC_CHECK_PERMISSIONS(dummy, true);
	}
	PG_CATCH();
	{
		MemoryContextSwitchTo(old_mcxt);
		MemoryContextDelete(tmp_mcxt);
		PG_RE_THROW();
	}
	PG_END_TRY();
	MemoryContextDelete(tmp_mcxt);
}

void
pg_yaap_release_optimizer_plan_id(uint64 plan_id)
{
	if (plan_id == 0)
		return;
	try
	{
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
		pg_yaap::MaybeResetOptimizerPlanCacheMemoryContext();
	}
	catch (...)
	{
	}
}

void
pg_yaap_verify_optimizer_plan_gucs(uint64 plan_id)
{
	if (plan_id == 0)
		return;
	const auto *registered = pg_yaap::LookupRegisteredOptimizerPlanById(plan_id);
	if (registered != nullptr &&
		registered->host_meta.compiled_numeric_mode != static_cast<uint8_t>(pg_yaap_numeric_mode))
	{
		ereport(ERROR,
				(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
				 errmsg("pg_yaap: cached plan numeric_mode does not match active session pg_yaap.numeric_mode")));
	}
}

void
pg_yaap_check_optimizer_plan_acls(uint64 plan_id)
{
	if (plan_id == 0)
		return;
	pg_yaap_verify_optimizer_plan_gucs(plan_id);
	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		const auto *registered = pg_yaap::LookupRegisteredOptimizerPlanById(plan_id);
		if (registered != nullptr)
			yaap::postgres::CheckHostFunctionExecuteAcls(registered->host_meta.acl_check_func_oids);
	});
}

double
pg_yaap_optimizer_plan_estimated_rows(uint64 plan_id)
{
	if (plan_id == 0)
		return 1.0;
	try
	{
		const auto *registered = pg_yaap::LookupRegisteredOptimizerPlanById(plan_id);
		if (registered == nullptr || registered->bundle.physical_plan.Empty())
			return 1.0;
		const size_t est = registered->bundle.physical_plan.root->estimated_cardinality;
		return est > 1 ? static_cast<double>(est) : 1.0;
	}
	catch (...)
	{
		return 1.0;
	}
}

int
pg_yaap_optimizer_plan_estimated_width(uint64 plan_id)
{
	if (plan_id == 0)
		return 0;
	try
	{
		const auto *registered = pg_yaap::LookupRegisteredOptimizerPlanById(plan_id);
		if (registered == nullptr || registered->bundle.physical_plan.Empty())
			return 0;
		int total_width = 0;
		for (const auto &oc : registered->bundle.physical_plan.root->outputs)
		{
			int col_w = 8;
			switch (yaap::core::CanonicalBankType(oc.logical_type.StoragePhysicalType()))
			{
				case yaap::core::PhysicalType::BOOL:
				case yaap::core::PhysicalType::INT8:
					col_w = 1;
					break;
				case yaap::core::PhysicalType::INT16:
					col_w = 2;
					break;
				case yaap::core::PhysicalType::INT32:
				case yaap::core::PhysicalType::UINT32:
				case yaap::core::PhysicalType::FLOAT32:
					col_w = 4;
					break;
				case yaap::core::PhysicalType::INT64:
				case yaap::core::PhysicalType::FLOAT64:
					col_w = 8;
					break;
				case yaap::core::PhysicalType::INT128:
					col_w = 16;
					break;
				case yaap::core::PhysicalType::STRING:
				case yaap::core::PhysicalType::VAR_BYTES:
					col_w = 32;
					break;
				default:
					col_w = 8;
					break;
			}
			if (total_width <= 65536 - col_w)
				total_width += col_w;
		}
		return total_width;
	}
	catch (...)
	{
		return 0;
	}
}

extern "C++" {
namespace {

struct PhysicalCostPair {
	double startup = 0.0;
	double total = 0.0;
};

PhysicalCostPair
EstimatePhysicalOperatorCost(const yaap::PhysicalOperator *op)
{
	if (op == nullptr)
		return {0.0, 0.01};

	const double est_rows = std::max(1.0, static_cast<double>(op->estimated_cardinality));
	auto child_cost = [&](size_t idx) -> PhysicalCostPair {
		return (idx < op->children.size() && op->children[idx] != nullptr)
			? EstimatePhysicalOperatorCost(op->children[idx].get())
			: PhysicalCostPair{0.0, 0.0};
	};
	auto child_rows = [&](size_t idx) -> double {
		return (idx < op->children.size() && op->children[idx] != nullptr)
			? std::max(1.0, static_cast<double>(op->children[idx]->estimated_cardinality))
			: 1.0;
	};

	PhysicalCostPair res{};
	switch (op->type)
	{
		case yaap::PhysicalOperatorType::TABLE_SCAN:
		{
			const auto *scan = static_cast<const yaap::PhysicalTableScan *>(op);
			const bool is_indexed = scan->access_path.IsIndexOrBitmap();
			res.startup = is_indexed ? 0.5 : 0.0;
			res.total = res.startup + est_rows * (is_indexed ? 0.004 : 0.003);
			break;
		}
		case yaap::PhysicalOperatorType::HEAP_FETCH:
		{
			const auto c = child_cost(0);
			res.startup = c.startup;
			res.total = c.total + est_rows * 0.005;
			break;
		}
		case yaap::PhysicalOperatorType::DUMMY_SCAN:
		case yaap::PhysicalOperatorType::VALUES_SCAN:
		case yaap::PhysicalOperatorType::DELIM_SCAN:
		case yaap::PhysicalOperatorType::CTE_SCAN:
		{
			res.startup = 0.0;
			res.total = est_rows * 0.002;
			break;
		}
		case yaap::PhysicalOperatorType::PROJECTION:
		case yaap::PhysicalOperatorType::FILTER:
		{
			const auto c = child_cost(0);
			res.startup = c.startup;
			res.total = c.total + child_rows(0) * 0.001;
			break;
		}
		case yaap::PhysicalOperatorType::LIMIT:
		{
			const auto c = child_cost(0);
			const double frac = std::min(1.0, est_rows / child_rows(0));
			res.startup = c.startup;
			res.total = c.startup + (c.total - c.startup) * frac;
			break;
		}
		case yaap::PhysicalOperatorType::TOP_N:
		case yaap::PhysicalOperatorType::ORDER_BY:
		{
			const auto c = child_cost(0);
			const double in_rows = child_rows(0);
			const double heap_basis =
				(op->type == yaap::PhysicalOperatorType::TOP_N) ? est_rows : in_rows;
			const double sort_work =
				in_rows * 0.0025 * std::max(1.0, std::log2(std::max(2.0, heap_basis)));
			res.startup = c.total + sort_work;
			res.total = res.startup + est_rows * 0.001;
			break;
		}
		case yaap::PhysicalOperatorType::HASH_GROUP_BY:
		case yaap::PhysicalOperatorType::DISTINCT:
		case yaap::PhysicalOperatorType::WINDOW:
		{
			const auto c = child_cost(0);
			res.startup = c.total + child_rows(0) * 0.003;
			res.total = res.startup + est_rows * 0.001;
			break;
		}
		case yaap::PhysicalOperatorType::HASH_JOIN:
		case yaap::PhysicalOperatorType::RANGE_JOIN:
		case yaap::PhysicalOperatorType::CROSS_PRODUCT:
		{
			const auto lc = child_cost(0);
			const auto rc = child_cost(1);
			const double lrows = child_rows(0);
			const double rrows = child_rows(1);
			res.startup = rc.total + rrows * 0.003 + lc.startup;
			res.total = res.startup + (lc.total - lc.startup) + lrows * 0.002 + est_rows * 0.001;
			break;
		}
		default:
		{
			double sum_total = 0.0;
			for (size_t i = 0; i < op->children.size(); ++i)
				sum_total += child_cost(i).total;
			res.startup = 0.0;
			res.total = sum_total + est_rows * 0.002;
			break;
		}
	}

	if (!std::isfinite(res.startup) || res.startup < 0.0)
		res.startup = 0.0;
	if (!std::isfinite(res.total) || res.total < res.startup)
		res.total = res.startup;
	if (res.total < 0.01)
		res.total = 0.01;
	return res;
}

}  // namespace
}  // extern "C++"

void
pg_yaap_optimizer_plan_estimated_cost(uint64 plan_id,
									  double *out_startup_cost,
									  double *out_total_cost)
{
	double startup = 0.0;
	double total = 0.01;
	if (plan_id != 0)
	{
		try
		{
			const auto *registered = pg_yaap::LookupRegisteredOptimizerPlanById(plan_id);
			if (registered != nullptr && !registered->bundle.physical_plan.Empty())
			{
				const auto est = EstimatePhysicalOperatorCost(
					registered->bundle.physical_plan.root.get());
				startup = est.startup;
				total = est.total;
			}
		}
		catch (...)
		{
			startup = 0.0;
			total = 0.01;
		}
	}
	if (out_startup_cost != nullptr)
		*out_startup_cost = startup;
	if (out_total_cost != nullptr)
		*out_total_cost = total;
}

bool
pg_yaap_has_optimizer_plan_id(uint64 plan_id)
{
	try
	{
		return pg_yaap::LookupRegisteredOptimizerPlanById(plan_id) != nullptr;
	}
	catch (...)
	{
		return false;
	}
}

bool
pg_yaap_has_optimizer_plan(const PlannedStmt *plannedstmt)
{
	try
	{
		return pg_yaap::LookupRegisteredOptimizerPlan(const_cast<PlannedStmt *>(plannedstmt)) != nullptr;
	}
	catch (...)
	{
		return false;
	}
}

char *
pg_yaap_describe_optimizer_plan(uint64 plan_id)
{
	if (plan_id == 0)
		return nullptr;

	return yaap::postgres::InvokeWithCppToPgBridge([&]() -> char * {
		auto *registered = pg_yaap::LookupRegisteredOptimizerPlanById(plan_id);
		if (registered == nullptr)
			return nullptr;
		const std::string text = pg_yaap::DescribeOptimizerPlan(registered->bundle);
		const char *cstr = text.c_str();
		return yaap::postgres::InvokePgKernelCall([&]() { return pstrdup(cstr); });
	});
}

}  // extern "C"
