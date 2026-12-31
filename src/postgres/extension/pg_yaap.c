#include "postgres.h"

#include "access/parallel.h"
#include "access/xact.h"
#include "commands/explain.h"
#include "postgres/compat/pg_explain_compat.h"
#include "executor/executor.h"
#include "miscadmin.h"
#include "optimizer/planner.h"
#include "storage/ipc.h"
#include "tcop/utility.h"

#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/routing/query_router.h"
#include "custom_scan.h"
#include "execute.h"
#include "host_adapter_init.h"
#include "optimizer_registry.h"
#include "state.h"

PG_MODULE_MAGIC;

static planner_hook_type prev_planner_hook = NULL;
static ProcessUtility_hook_type prev_ProcessUtility = NULL;
static ExplainOneQuery_hook_type prev_ExplainOneQuery = NULL;
static ExecutorStart_hook_type prev_ExecutorStart = NULL;
static ExecutorRun_hook_type prev_ExecutorRun = NULL;
static ExecutorFinish_hook_type prev_ExecutorFinish = NULL;
static ExecutorEnd_hook_type prev_ExecutorEnd = NULL;

static int pg_yaap_utility_nesting = 0;
static int pg_yaap_explain_nesting = -1;
static int pg_yaap_executor_nesting = 0;

PGDLLEXPORT void _PG_init(void);
PGDLLEXPORT void _PG_fini(void);

static void
pg_yaap_xact_callback(XactEvent event, void *arg)
{
	(void) arg;
	if (event == XACT_EVENT_ABORT || event == XACT_EVENT_PARALLEL_ABORT)
	{
		pg_yaap_utility_nesting = 0;
		pg_yaap_explain_nesting = -1;
		pg_yaap_executor_nesting = 0;
	}
}

static PlannedStmt *
pg_yaap_planner_hook(PG_YAAP_PLANNER_HOOK_PARAMS)
{
	PlannedStmt *result = NULL;
	uint64 plan_id = 0;
	char *parse_snapshot = NULL;
	PG_YAAP_PLANNER_HOOK_UNUSED();

	if (IsParallelWorker() || IsInParallelMode() || pg_yaap_executor_nesting > 0)
	{
		if (prev_planner_hook)
			return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
		return PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	}

	if (pg_yaap_utility_nesting > 0 &&
		pg_yaap_utility_nesting != pg_yaap_explain_nesting)
	{
		if (prev_planner_hook)
			return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
		return PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	}

	if (parse == NULL || parse->commandType != CMD_SELECT ||
		parse->utilityStmt != NULL || !pg_yaap_has_nonjunk_targetlist(parse) ||
		parse->hasModifyingCTE ||
		pg_yaap_has_unsupported_cursor_options(cursorOptions))
	{
		if (prev_planner_hook)
			return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
		return PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	}

	/*
	 * PL/pgSQL's exec_save_simple_expr() (called via SPI_plan_get_cached_plan
	 * with an active error_context_stack) requires a Result plan node for any
	 * single-expression table-free query matching exec_is_simple_query().
	 * Returning a CustomScan raises "unexpected plan node type: 355".
	 */
	if (error_context_stack != NULL && pg_yaap_is_simple_table_free_query(parse))
	{
		if (prev_planner_hook)
			return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
		return PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	}

	if (pg_yaap_enabled && pg_yaap_verify_optimizer)
		parse_snapshot = pg_yaap_snapshot_query_tree(parse);

	if (pg_yaap_enabled && pg_yaap_should_route_query_to_yaap(parse, boundParams))
		(void) pg_yaap_try_build_optimizer_plan(parse, boundParams, CurrentMemoryContext, &plan_id);

	if (pg_yaap_enabled && plan_id != 0)
	{
		result = pg_yaap_build_plannedstmt(parse, plan_id);
		pg_yaap_populate_plannedstmt_deps(result, parse, plan_id);
		if (parse_snapshot != NULL)
			pg_yaap_verify_query_tree_unmodified(parse, parse_snapshot, "planner_hook");
		return result;
	}

	if (parse_snapshot != NULL)
		pg_yaap_verify_query_tree_unmodified(parse, parse_snapshot, "planner_hook");

	if (prev_planner_hook)
		return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
	return PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
}

static void
pg_yaap_ProcessUtility(PlannedStmt *pstmt,
					   const char *queryString,
					   bool readOnlyTree,
					   ProcessUtilityContext context,
					   ParamListInfo params,
					   QueryEnvironment *queryEnv,
					   DestReceiver *dest,
					   QueryCompletion *qc)
{
	Node *utility_stmt = pstmt != NULL ? pstmt->utilityStmt : NULL;
	bool is_explain_execute = false;
	volatile bool skip_nesting;

	if (utility_stmt != NULL && IsA(utility_stmt, ExplainStmt))
	{
		Node *equery = ((ExplainStmt *) utility_stmt)->query;

		if (equery != NULL && IsA(equery, ExecuteStmt))
			is_explain_execute = true;
		else if (equery != NULL && IsA(equery, Query) &&
				 ((Query *) equery)->commandType == CMD_UTILITY &&
				 ((Query *) equery)->utilityStmt != NULL &&
				 IsA(((Query *) equery)->utilityStmt, ExecuteStmt))
			is_explain_execute = true;
	}

	skip_nesting = utility_stmt != NULL &&
		(IsA(utility_stmt, ExecuteStmt) || is_explain_execute);

	if (!skip_nesting)
		pg_yaap_utility_nesting++;
	PG_TRY();
	{
		if (prev_ProcessUtility)
			prev_ProcessUtility(pstmt, queryString, readOnlyTree, context, params, queryEnv, dest, qc);
		else
			standard_ProcessUtility(pstmt, queryString, readOnlyTree, context, params, queryEnv, dest, qc);
		if (!skip_nesting && pg_yaap_utility_nesting > 0)
			pg_yaap_utility_nesting--;
	}
	PG_CATCH();
	{
		if (!skip_nesting && pg_yaap_utility_nesting > 0)
			pg_yaap_utility_nesting--;
		PG_RE_THROW();
	}
	PG_END_TRY();
}

static void
pg_yaap_ExplainOneQuery(Query *query,
						int cursorOptions,
						IntoClause *into,
						ExplainState *es,
						const char *queryString,
						ParamListInfo params,
						QueryEnvironment *queryEnv)
{
	uint64 plan_id = 0;
	char *volatile query_snapshot = NULL;

	if (IsParallelWorker() || IsInParallelMode() || pg_yaap_executor_nesting > 0)
	{
		if (prev_ExplainOneQuery)
			prev_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
		else
			pg_yaap_compat_standard_explain_one_query(query, cursorOptions, into, es, queryString, params, queryEnv);
		return;
	}

	if (pg_yaap_enabled && query != NULL && query->commandType == CMD_SELECT &&
		pg_yaap_has_nonjunk_targetlist(query) && !query->hasModifyingCTE &&
		into == NULL && !pg_yaap_has_unsupported_cursor_options(cursorOptions) &&
		!(es != NULL && es->analyze))
	{
		if (pg_yaap_verify_optimizer)
			query_snapshot = pg_yaap_snapshot_query_tree(query);
		if (pg_yaap_should_route_query_to_yaap(query, params))
		{
			/* Enforce uniform table ACL_SELECT before reading pg_statistic or heap
			 * sample blocks during optimizer plan building. */
			pg_yaap_check_explain_table_permissions(query);
			(void) pg_yaap_try_build_optimizer_plan(query, params, NULL, &plan_id);
		}
	}

	if (pg_yaap_enabled && plan_id != 0)
	{
		PG_TRY();
		{
			if (query_snapshot != NULL)
			{
				char *snap = query_snapshot;
				query_snapshot = NULL;
				pg_yaap_verify_query_tree_unmodified(query, snap, "ExplainOneQuery");
			}
			pg_yaap_check_optimizer_plan_acls(plan_id);
			ExplainOpenGroup("Query", NULL, true, es);
			pg_yaap_explain_optimizer_properties(plan_id, es);
			ExplainCloseGroup("Query", NULL, true, es);
		}
		PG_CATCH();
		{
			pg_yaap_release_optimizer_plan_id(plan_id);
			PG_RE_THROW();
		}
		PG_END_TRY();
		pg_yaap_release_optimizer_plan_id(plan_id);
		return;
	}

	if (query_snapshot != NULL)
	{
		char *snap = query_snapshot;
		query_snapshot = NULL;
		pg_yaap_verify_query_tree_unmodified(query, snap, "ExplainOneQuery");
	}

	if (es != NULL && es->analyze && into == NULL &&
		!pg_yaap_has_unsupported_cursor_options(cursorOptions))
	{
		int saved_nesting = pg_yaap_explain_nesting;
		pg_yaap_explain_nesting = pg_yaap_utility_nesting;
		PG_TRY();
		{
			if (prev_ExplainOneQuery)
				prev_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
			else
				pg_yaap_compat_standard_explain_one_query(query, cursorOptions, into, es, queryString, params, queryEnv);
		}
		PG_CATCH();
		{
			pg_yaap_explain_nesting = saved_nesting;
			PG_RE_THROW();
		}
		PG_END_TRY();
		pg_yaap_explain_nesting = saved_nesting;
		return;
	}
	if (prev_ExplainOneQuery)
		prev_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
	else
		pg_yaap_compat_standard_explain_one_query(query, cursorOptions, into, es, queryString, params, queryEnv);
}

static void
pg_yaap_ExecutorStart(QueryDesc *queryDesc, int eflags)
{
	PgYaapQueryState *state;
	bool has_optimizer_plan = queryDesc != NULL && queryDesc->plannedstmt != NULL &&
		pg_yaap_has_optimizer_plan(queryDesc->plannedstmt);
	bool optimizer_only = has_optimizer_plan &&
		pg_yaap_plannedstmt_has_targetlist(queryDesc->plannedstmt);
	Plan *plan = queryDesc != NULL && queryDesc->plannedstmt != NULL ?
		queryDesc->plannedstmt->planTree : NULL;

	if (prev_ExecutorStart)
		prev_ExecutorStart(queryDesc, eflags);
	else
		standard_ExecutorStart(queryDesc, eflags);

	if (!pg_yaap_enabled && !optimizer_only)
		return;

	if (pg_yaap_debug_hooks_enabled())
		elog(DEBUG2,
			 "pg_yaap: ExecutorStart pid=%d parallel_worker=%s root=%s nodeTag=%d",
			 MyProcPid,
			 IsParallelWorker() ? "on" : "off",
			 pg_yaap_plan_node_name(plan),
			 plan != NULL ? (int) nodeTag(plan) : -1);

	if (IsParallelWorker())
		return;

	if (optimizer_only &&
		(eflags & (EXEC_FLAG_BACKWARD | EXEC_FLAG_REWIND | EXEC_FLAG_MARK)) != 0)
		ereport(ERROR,
				(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
				 errmsg("pg_yaap: backward scan, rewind, and mark/restore are not supported")));

	if (optimizer_only)
		pg_yaap_verify_optimizer_plan_gucs(pg_yaap_extract_plan_id(queryDesc->plannedstmt));

	if (optimizer_only && (eflags & EXEC_FLAG_EXPLAIN_ONLY) != 0)
	{
		pg_yaap_check_optimizer_plan_acls(pg_yaap_extract_plan_id(queryDesc->plannedstmt));
		return;
	}

	state = pg_yaap_try_build_query_state(queryDesc, eflags);
	if (state == NULL)
	{
		if (!optimizer_only)
			return;
		ereport(ERROR, (errmsg("pg_yaap: optimizer-only query state admission failed")));
	}
	{
		volatile bool init_ok = false;
		PG_TRY();
		{
			pg_yaap_jit_check_required_or_error();
			init_ok = pg_yaap_initialize_plan(queryDesc, state);
		}
		PG_CATCH();
		{
			pg_yaap_close_query_state(state);
			PG_RE_THROW();
		}
		PG_END_TRY();
		if (init_ok)
		{
			pg_yaap_jit_warn_once_if_unavailable();
			pg_yaap_register_state(queryDesc, state);
		}
		else
		{
			pg_yaap_close_query_state(state);
			if (!optimizer_only)
				return;
			ereport(ERROR, (errmsg("pg_yaap: optimizer-only plan initialization returned false")));
		}
	}
}

static void
pg_yaap_ExecutorRun(PG_YAAP_EXECUTOR_RUN_HOOK_PARAMS)
{
	PgYaapQueryState *state = pg_yaap_lookup_state(queryDesc);
	volatile bool block_nested_yaap;

	if (IsParallelWorker())
	{
		if (prev_ExecutorRun)
			PG_YAAP_CALL_EXECUTOR_RUN(prev_ExecutorRun, queryDesc, direction, count,
									  PG_YAAP_EXECUTOR_RUN_EXECUTE_ONCE);
		else
			PG_YAAP_CALL_EXECUTOR_RUN(standard_ExecutorRun, queryDesc, direction, count,
									  PG_YAAP_EXECUTOR_RUN_EXECUTE_ONCE);
		return;
	}

	if (state != NULL && direction != ForwardScanDirection && direction != NoMovementScanDirection)
		ereport(ERROR,
				(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
				 errmsg("pg_yaap: only forward scan direction is supported")));

	block_nested_yaap =
		state != NULL ||
		IsInParallelMode() ||
		queryDesc == NULL ||
		!pg_yaap_is_bare_result_driver_plan(queryDesc->plannedstmt);

	if (block_nested_yaap)
		pg_yaap_executor_nesting++;
	PG_TRY();
	{
		if (state != NULL)
			pg_yaap_exec_custom_scan_run(queryDesc, state, direction, count,
										 PG_YAAP_EXECUTOR_RUN_EXECUTE_ONCE,
										 prev_ExecutorRun);
		else if (prev_ExecutorRun)
			PG_YAAP_CALL_EXECUTOR_RUN(prev_ExecutorRun, queryDesc, direction, count,
									  PG_YAAP_EXECUTOR_RUN_EXECUTE_ONCE);
		else
			PG_YAAP_CALL_EXECUTOR_RUN(standard_ExecutorRun, queryDesc, direction, count,
									  PG_YAAP_EXECUTOR_RUN_EXECUTE_ONCE);
	}
	PG_CATCH();
	{
		if (block_nested_yaap && pg_yaap_executor_nesting > 0)
			pg_yaap_executor_nesting--;
		PG_RE_THROW();
	}
	PG_END_TRY();
	if (block_nested_yaap && pg_yaap_executor_nesting > 0)
		pg_yaap_executor_nesting--;
}

static void
pg_yaap_ExecutorFinish(QueryDesc *queryDesc)
{
	PgYaapQueryState *state;
	volatile bool block_nested_yaap;

	if (IsParallelWorker())
	{
		if (prev_ExecutorFinish)
			prev_ExecutorFinish(queryDesc);
		else
			standard_ExecutorFinish(queryDesc);
		return;
	}

	state = pg_yaap_lookup_state(queryDesc);
	block_nested_yaap =
		state != NULL ||
		IsInParallelMode() ||
		queryDesc == NULL ||
		!pg_yaap_is_bare_result_driver_plan(queryDesc->plannedstmt);

	if (block_nested_yaap)
		pg_yaap_executor_nesting++;
	PG_TRY();
	{
		if (prev_ExecutorFinish)
			prev_ExecutorFinish(queryDesc);
		else
			standard_ExecutorFinish(queryDesc);
	}
	PG_CATCH();
	{
		if (block_nested_yaap && pg_yaap_executor_nesting > 0)
			pg_yaap_executor_nesting--;
		PG_RE_THROW();
	}
	PG_END_TRY();
	if (block_nested_yaap && pg_yaap_executor_nesting > 0)
		pg_yaap_executor_nesting--;
}

static void
pg_yaap_ExecutorEnd(QueryDesc *queryDesc)
{
	PgYaapQueryState *state = pg_yaap_lookup_state(queryDesc);
	if (IsParallelWorker())
	{
		if (prev_ExecutorEnd)
			prev_ExecutorEnd(queryDesc);
		else
			standard_ExecutorEnd(queryDesc);
		return;
	}

	pg_yaap_unregister_state(queryDesc);
	if (state != NULL)
		pg_yaap_close_query_state(state);

	if (prev_ExecutorEnd)
		prev_ExecutorEnd(queryDesc);
	else
		standard_ExecutorEnd(queryDesc);
}

void
_PG_init(void)
{
	pg_yaap_compat_register_shmem_hooks();
	pg_yaap_init_host_adapter();
	pg_yaap_resolve_bgworker_library_path();
	pg_yaap_register_custom_scan_nodes();

	pg_yaap_register_gucs();
	pg_yaap_init_state_table();
	RegisterXactCallback(pg_yaap_xact_callback, NULL);
	before_shmem_exit(pg_yaap_proc_exit_release_jit_contexts, (Datum) 0);

	prev_planner_hook = planner_hook;
	planner_hook = pg_yaap_planner_hook;

	prev_ProcessUtility = ProcessUtility_hook;
	ProcessUtility_hook = pg_yaap_ProcessUtility;

	prev_ExplainOneQuery = ExplainOneQuery_hook;
	ExplainOneQuery_hook = pg_yaap_ExplainOneQuery;

	prev_ExecutorStart = ExecutorStart_hook;
	ExecutorStart_hook = pg_yaap_ExecutorStart;

	prev_ExecutorRun = ExecutorRun_hook;
	ExecutorRun_hook = pg_yaap_ExecutorRun;

	prev_ExecutorFinish = ExecutorFinish_hook;
	ExecutorFinish_hook = pg_yaap_ExecutorFinish;

	prev_ExecutorEnd = ExecutorEnd_hook;
	ExecutorEnd_hook = pg_yaap_ExecutorEnd;
}

void
_PG_fini(void)
{
	UnregisterXactCallback(pg_yaap_xact_callback, NULL);
	planner_hook = prev_planner_hook;
	ProcessUtility_hook = prev_ProcessUtility;
	ExplainOneQuery_hook = prev_ExplainOneQuery;
	ExecutorStart_hook = prev_ExecutorStart;
	ExecutorRun_hook = prev_ExecutorRun;
	ExecutorFinish_hook = prev_ExecutorFinish;
	ExecutorEnd_hook = prev_ExecutorEnd;
}
