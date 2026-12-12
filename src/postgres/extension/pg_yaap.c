#include "postgres.h"

#include "access/parallel.h"
#include "access/relation.h"
#include "access/table.h"
#include "access/transam.h"
#include "catalog/pg_index.h"
#include "catalog/pg_type_d.h"
#include "commands/explain.h"
#include "commands/explain_format.h"
#include "commands/explain_state.h"
#include "executor/executor.h"
#include "executor/instrument.h"
#include "executor/tstoreReceiver.h"
#include "utils/tuplestore.h"
#include "jit/jit.h"
#include "lib/stringinfo.h"
#include "miscadmin.h"
#include "nodes/extensible.h"
#include "nodes/makefuncs.h"
#include "nodes/nodeFuncs.h"
#include "nodes/params.h"
#include "nodes/primnodes.h"
#include "nodes/readfuncs.h"
#include "optimizer/planner.h"
#include "parser/parsetree.h"
#include "parser/scansup.h"
#include "storage/dsm_registry.h"
#include "storage/ipc.h"
#include "storage/shmem.h"
#include "utils/builtins.h"
#include "vector/yaap_jit_shm_cache.hpp"
#include "storage/lwlock.h"
#include "tcop/utility.h"
#include "utils/builtins.h"
#include "utils/guc.h"
#include "utils/lsyscache.h"
#include "utils/rel.h"
#include "utils/snapmgr.h"
#include "utils/syscache.h"

#include <stdlib.h>
#include <string.h>

#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/host_adapter_init.h"
#include "execute.h"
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

static int
pg_yaap_forced_jit_flags(void)
{
	return PGJIT_PERFORM | PGJIT_EXPR | PGJIT_DEFORM | PGJIT_OPT3 | PGJIT_INLINE;
}

static int pg_yaap_utility_nesting = 0;
static int pg_yaap_explain_nesting = -1;

static PlannedStmt *pg_yaap_planner_hook(PG_YAAP_PLANNER_HOOK_PARAMS);
static void pg_yaap_ExplainOneQuery(Query *query,
									int cursorOptions,
									IntoClause *into,
									ExplainState *es,
									const char *queryString,
									ParamListInfo params,
									QueryEnvironment *queryEnv);
static void pg_yaap_ExecutorStart(QueryDesc *queryDesc, int eflags);
static void pg_yaap_ExecutorRun(QueryDesc *queryDesc, ScanDirection direction, uint64 count);
static void pg_yaap_ExecutorFinish(QueryDesc *queryDesc);
static void pg_yaap_ExecutorEnd(QueryDesc *queryDesc);
static PlannedStmt *pg_yaap_build_plannedstmt(Query *parse, uint64 plan_id);
static void pg_yaap_ProcessUtility(PlannedStmt *pstmt,
									  const char *queryString,
									  bool readOnlyTree,
									  ProcessUtilityContext context,
									  ParamListInfo params,
									  QueryEnvironment *queryEnv,
									  DestReceiver *dest,
									  QueryCompletion *qc);

typedef struct YaapPlanTagNode
{
	ExtensibleNode	ext;
	uint64			plan_id;
} YaapPlanTagNode;

static void
yaap_plan_tag_copy(ExtensibleNode *newnode, const ExtensibleNode *oldnode)
{
	YaapPlanTagNode *dst = (YaapPlanTagNode *) newnode;
	const YaapPlanTagNode *src = (const YaapPlanTagNode *) oldnode;

	dst->plan_id = src->plan_id;
	pg_yaap_retain_optimizer_plan_id(dst->plan_id, CurrentMemoryContext);
}

static bool
yaap_plan_tag_equal(const ExtensibleNode *a, const ExtensibleNode *b)
{
	const YaapPlanTagNode *na = (const YaapPlanTagNode *) a;
	const YaapPlanTagNode *nb = (const YaapPlanTagNode *) b;

	return na->plan_id == nb->plan_id;
}

static void
yaap_plan_tag_out(StringInfo str, const ExtensibleNode *node)
{
	const YaapPlanTagNode *n = (const YaapPlanTagNode *) node;

	appendStringInfo(str, " :plan_id " UINT64_FORMAT, n->plan_id);
}

static void
yaap_plan_tag_read(ExtensibleNode *node)
{
	YaapPlanTagNode *n = (YaapPlanTagNode *) node;
	const char *token;
	int			length;

	token = pg_strtok(&length);
	if (token != NULL && length == 8 && strncmp(token, ":plan_id", 8) == 0)
	{
		token = pg_strtok(&length);
		if (token != NULL && length > 0)
		{
			char	buf[32];
			int		copy_len = length < (int) sizeof(buf) - 1 ? length : (int) sizeof(buf) - 1;

			memcpy(buf, token, copy_len);
			buf[copy_len] = '\0';
			n->plan_id = (uint64) strtoull(buf, NULL, 10);
			if (pg_yaap_lookup_optimizer_plan_by_id(n->plan_id) != NULL)
				pg_yaap_retain_optimizer_plan_id(n->plan_id, CurrentMemoryContext);
			return;
		}
	}
	n->plan_id = 0;
}

static const ExtensibleNodeMethods yaap_plan_tag_methods = {
	.extnodename = "YaapPlanTag",
	.node_size = sizeof(YaapPlanTagNode),
	.nodeCopy = yaap_plan_tag_copy,
	.nodeEqual = yaap_plan_tag_equal,
	.nodeOut = yaap_plan_tag_out,
	.nodeRead = yaap_plan_tag_read,
};

typedef struct YaapScanState
{
	CustomScanState css;
	Tuplestorestate *store;
	TupleTableSlot *slot;
	char *explain_analyze_stats;
} YaapScanState;

static const CustomExecMethods yaap_plan_exec_methods;

static Node *
yaap_create_custom_scan_state(CustomScan *cscan)
{
	YaapScanState *state = (YaapScanState *) newNode(sizeof(YaapScanState), T_CustomScanState);

	(void) cscan;
	state->css.methods = &yaap_plan_exec_methods;
	return (Node *) state;
}

static const CustomScanMethods yaap_plan_scan_methods = {
	.CustomName = "YaapPlan",
	.CreateCustomScanState = yaap_create_custom_scan_state,
};

static void
yaap_plan_begin_custom_scan(CustomScanState *node, EState *estate, int eflags)
{
	(void) node;
	(void) estate;
	(void) eflags;
}

static TupleTableSlot *
yaap_plan_exec_custom_scan(CustomScanState *node)
{
	(void) node;
	ereport(ERROR, (errmsg("pg_yaap: optimizer plan reached standard executor without YAAP hook")));
	return NULL;
}

static void
yaap_plan_end_custom_scan(CustomScanState *node)
{
	YaapScanState *scan = (YaapScanState *) node;

	if (scan->slot != NULL)
		ExecDropSingleTupleTableSlot(scan->slot);
	if (scan->store != NULL)
		tuplestore_end(scan->store);
	if (scan->explain_analyze_stats != NULL)
	{
		pfree(scan->explain_analyze_stats);
		scan->explain_analyze_stats = NULL;
	}
}

static void
yaap_plan_rescan_custom_scan(CustomScanState *node)
{
	(void) node;
	ereport(ERROR,
			(errmsg("pg_yaap: optimizer plan reached standard executor without YAAP hook")));
}


static void
pg_yaap_explain_optimizer_properties(void *optimizer_bundle, ExplainState *es)
{
	ExplainPropertyText("Planner", "YAAP optimizer", es);
	pg_yaap_explain_jit_properties(es);
	if (optimizer_bundle != NULL)
	{
		char *plan_text = pg_yaap_describe_optimizer_plan(optimizer_bundle);

		ExplainPropertyText("YAAP Physical Plan",
							plan_text != NULL ? plan_text : "<null>",
							es);
		if (plan_text != NULL)
			pfree(plan_text);
	}
}

static void
yaap_plan_explain_custom_scan(CustomScanState *node, List *ancestors, ExplainState *es)
{
	CustomScan *cscan;
	ExtensibleNode *ext;
	void	   *optimizer_bundle = NULL;

	(void) ancestors;
	if (node == NULL || es == NULL || node->ss.ps.plan == NULL ||
		!IsA(node->ss.ps.plan, CustomScan))
		return;

	cscan = (CustomScan *) node->ss.ps.plan;
	if (list_length(cscan->custom_private) == 1)
	{
		ext = (ExtensibleNode *) linitial(cscan->custom_private);
		if (ext != NULL && IsA(ext, ExtensibleNode) &&
			ext->extnodename != NULL &&
			strcmp(ext->extnodename, "YaapPlanTag") == 0)
		{
			optimizer_bundle = pg_yaap_lookup_optimizer_plan_by_id(
				((const YaapPlanTagNode *) ext)->plan_id);
		}
	}

	pg_yaap_explain_optimizer_properties(optimizer_bundle, es);
	if (es->analyze && ((YaapScanState *) node)->explain_analyze_stats != NULL)
		ExplainPropertyText("YAAP Execution Stats",
							((YaapScanState *) node)->explain_analyze_stats,
							es);
}

static const CustomExecMethods yaap_plan_exec_methods = {
	.CustomName = "YaapPlan",
	.BeginCustomScan = yaap_plan_begin_custom_scan,
	.ExecCustomScan = yaap_plan_exec_custom_scan,
	.EndCustomScan = yaap_plan_end_custom_scan,
	.ReScanCustomScan = yaap_plan_rescan_custom_scan,
	.ExplainCustomScan = yaap_plan_explain_custom_scan,
};

uint64
pg_yaap_extract_plan_id(const PlannedStmt *stmt)
{
	CustomScan *cscan;
	ExtensibleNode *ext;

	if (stmt == NULL || stmt->planTree == NULL || !IsA(stmt->planTree, CustomScan))
		return 0;
	cscan = (CustomScan *) stmt->planTree;
	if (cscan->methods != &yaap_plan_scan_methods ||
		list_length(cscan->custom_private) != 1)
		return 0;
	ext = (ExtensibleNode *) linitial(cscan->custom_private);
	if (ext == NULL || !IsA(ext, ExtensibleNode) ||
		ext->extnodename == NULL ||
		strcmp(ext->extnodename, "YaapPlanTag") != 0)
		return 0;
	return ((const YaapPlanTagNode *) ext)->plan_id;
}



static shmem_request_hook_type prev_shmem_request_hook = NULL;
static shmem_startup_hook_type prev_shmem_startup_hook = NULL;

static void
pg_yaap_shmem_request(void)
{
	if (prev_shmem_request_hook)
		prev_shmem_request_hook();
	pg_yaap_jit_shm_request();
}

static void
pg_yaap_shmem_startup(void)
{
	if (prev_shmem_startup_hook)
		prev_shmem_startup_hook();
	pg_yaap_jit_shm_startup();
}

PG_FUNCTION_INFO_V1(pg_yaap_jit_shm_cache_stats);
Datum
pg_yaap_jit_shm_cache_stats(PG_FUNCTION_ARGS)
{
	YaapJitShmCacheStats st;
	char buf[512];
	pg_yaap_jit_shm_cache_get_stats(&st);
	snprintf(buf, sizeof(buf),
		"active=%d entries=%u/%u compiling=%u bytes_used=%u/%u hits=%llu misses=%llu stores=%llu single_flight_waits=%llu ring_resets=%llu bytes_stored=%llu",
		st.active ? 1 : 0,
		st.ready_entries,
		st.max_slots,
		st.compiling_entries,
		st.data_used,
		st.data_capacity,
		(unsigned long long) st.hits,
		(unsigned long long) st.misses,
		(unsigned long long) st.stores,
		(unsigned long long) st.single_flight_waits,
		(unsigned long long) st.ring_resets,
		(unsigned long long) st.bytes_stored);
	PG_RETURN_TEXT_P(cstring_to_text(buf));
}

void _PG_init(void);
void _PG_fini(void);

static const char *
pg_yaap_plan_node_name(Plan *plan)
{
	if (plan == NULL)
		return "NULL";
	if (IsA(plan, Gather))
		return "Gather";
	if (IsA(plan, GatherMerge))
		return "GatherMerge";
	if (IsA(plan, Agg))
		return "Agg";
	if (IsA(plan, Sort))
		return "Sort";
	if (IsA(plan, Limit))
		return "Limit";
	if (IsA(plan, SeqScan))
		return "SeqScan";
	if (IsA(plan, HashJoin))
		return "HashJoin";
	if (IsA(plan, MergeJoin))
		return "MergeJoin";
	if (IsA(plan, NestLoop))
		return "NestLoop";
	if (IsA(plan, SubqueryScan))
		return "SubqueryScan";
	if (IsA(plan, Material))
		return "Material";
	if (IsA(plan, Hash))
		return "Hash";
	if (IsA(plan, CustomScan))
		return "CustomScan";
	return "Other";
}

static bool
pg_yaap_has_unsupported_cursor_options(int cursorOptions)
{
	return (cursorOptions & (CURSOR_OPT_SCROLL | CURSOR_OPT_NO_SCROLL |
							  CURSOR_OPT_INSENSITIVE | CURSOR_OPT_ASENSITIVE |
							  CURSOR_OPT_HOLD | CURSOR_OPT_BINARY |
							  CURSOR_OPT_FAST_PLAN)) != 0;
}

static bool
pg_yaap_is_simple_table_free_query(const Query *parse)
{
	if (parse == NULL || parse->commandType != CMD_SELECT)
		return false;
	if (parse->rtable != NIL)
		return false;
	if (parse->hasAggs ||
		parse->hasWindowFuncs ||
		parse->hasTargetSRFs ||
		parse->hasSubLinks ||
		parse->cteList != NIL ||
		(parse->jointree != NULL &&
		 (parse->jointree->fromlist != NIL || parse->jointree->quals != NULL)) ||
		parse->groupClause != NIL ||
		parse->groupingSets != NIL ||
		parse->havingQual != NULL ||
		parse->windowClause != NIL ||
		parse->distinctClause != NIL ||
		parse->sortClause != NIL ||
		parse->limitOffset != NULL ||
		parse->limitCount != NULL ||
		parse->setOperations != NULL)
		return false;
	return list_length(parse->targetList) == 1;
}

#define YAAP_AUTO_ROUTING_MAX_POINT_SORT_ROWS INT64CONST(1000)
#define YAAP_INLINE_VISITED_CTES 16

typedef struct YaapQueryScope
{
	const Query *query;
	const struct YaapQueryScope *parent;
} YaapQueryScope;

typedef struct YaapQueryTreeProfile
{
	const YaapQueryScope *current_scope;
	ParamListInfo bound_params;
	int			user_rel_refs;
	int			catalog_rel_refs;
	int			other_from_refs;
	bool		has_olap_feature;
	bool		has_pg_only_feature;
	const CommonTableExpr *inline_visited_ctes[YAAP_INLINE_VISITED_CTES];
	int			num_inline_visited_ctes;
	List	   *extra_visited_ctes;
} YaapQueryTreeProfile;

static bool pg_yaap_profile_query_tree_walker(Node *node, void *context);

static const Node *
pg_yaap_unwrap_int_coercion(const Node *expr)
{
	while (expr != NULL)
	{
		if (IsA(expr, RelabelType))
		{
			const RelabelType *rt = (const RelabelType *) expr;

			if (rt->resulttype == INT8OID ||
				rt->resulttype == INT4OID ||
				rt->resulttype == INT2OID)
			{
				expr = (const Node *) rt->arg;
				continue;
			}
			break;
		}
		if (IsA(expr, FuncExpr))
		{
			const FuncExpr *fe = (const FuncExpr *) expr;

			if ((fe->funcformat == COERCE_IMPLICIT_CAST ||
				 fe->funcformat == COERCE_EXPLICIT_CAST) &&
				(fe->funcresulttype == INT8OID ||
				 fe->funcresulttype == INT4OID ||
				 fe->funcresulttype == INT2OID) &&
				list_length(fe->args) == 1)
			{
				expr = (const Node *) linitial(fe->args);
				continue;
			}
			break;
		}
		break;
	}
	return expr;
}

static bool
pg_yaap_extract_int_datum(Oid typid, Datum value, int64 *out_val)
{
	switch (typid)
	{
		case INT2OID:
			*out_val = (int64) DatumGetInt16(value);
			return true;
		case INT4OID:
			*out_val = (int64) DatumGetInt32(value);
			return true;
		case INT8OID:
			*out_val = DatumGetInt64(value);
			return true;
		default:
			return false;
	}
}

static bool
pg_yaap_try_extract_limit_clause_bound(const Node *expr,
									   ParamListInfo bound_params,
									   int64 *out_val,
									   bool *out_is_null,
									   bool *out_is_unbound_param)
{
	const Node *unwrapped;
	int64		val = 0;

	if (out_val != NULL)
		*out_val = 0;
	if (out_is_null != NULL)
		*out_is_null = false;
	if (out_is_unbound_param != NULL)
		*out_is_unbound_param = false;
	if (expr == NULL)
		return false;

	unwrapped = pg_yaap_unwrap_int_coercion(expr);
	if (unwrapped == NULL)
		return false;

	if (IsA(unwrapped, Const))
	{
		const Const *c = (const Const *) unwrapped;

		if (c->constisnull)
		{
			if (out_is_null != NULL)
				*out_is_null = true;
			return false;
		}
		if (!pg_yaap_extract_int_datum(c->consttype, c->constvalue, &val) || val < 0)
			return false;
		if (out_val != NULL)
			*out_val = val;
		return true;
	}

	if (IsA(unwrapped, Param))
	{
		const Param *p = (const Param *) unwrapped;

		if (p->paramkind != PARAM_EXTERN ||
			(p->paramtype != INT2OID &&
			 p->paramtype != INT4OID &&
			 p->paramtype != INT8OID))
			return false;

		if (bound_params != NULL &&
			p->paramid >= 1 &&
			p->paramid <= bound_params->numParams)
		{
			ParamExternData workspace;
			ParamExternData *prm;

			if (bound_params->paramFetch != NULL)
				prm = bound_params->paramFetch(bound_params, p->paramid, true, &workspace);
			else
				prm = &bound_params->params[p->paramid - 1];

			if (prm != NULL &&
				OidIsValid(prm->ptype) &&
				(prm->pflags & PARAM_FLAG_CONST) != 0)
			{
				if (prm->isnull)
				{
					if (out_is_null != NULL)
						*out_is_null = true;
					return false;
				}
				if (!pg_yaap_extract_int_datum(prm->ptype, prm->value, &val) || val < 0)
					return false;
				if (out_val != NULL)
					*out_val = val;
				return true;
			}
		}

		/*
		 * Unbound external integer parameter (e.g. Generic Plan probe with
		 * boundParams == NULL, or PL/pgSQL generic paramFetch without
		 * PARAM_FLAG_CONST). Keep single-table non-OLAP ORDER BY ... LIMIT $n
		 * on PostgreSQL during generic planning so YAAP's synthetic
		 * total_cost = 1.0 never hijacks custom IndexScan plans on run 6+,
		 * while large custom bounds (> 1000) still stay on YAAP because the
		 * generic PG sort cost exceeds custom YAAP cost 1.0.
		 */
		if (out_is_unbound_param != NULL)
			*out_is_unbound_param = true;
		return true;
	}

	return false;
}

static bool
pg_yaap_query_has_small_bounded_sort(const Query *q, ParamListInfo bound_params)
{
	int64		limit_val = 0;
	int64		offset_val = 0;
	bool		offset_is_null = false;

	if (q == NULL || q->sortClause == NIL)
		return true;
	if (q->limitOption == LIMIT_OPTION_WITH_TIES || q->limitCount == NULL)
		return false;
	if (!pg_yaap_try_extract_limit_clause_bound(q->limitCount,
												bound_params,
												&limit_val,
												NULL,
												NULL))
		return false;
	if (limit_val > YAAP_AUTO_ROUTING_MAX_POINT_SORT_ROWS)
		return false;

	if (q->limitOffset != NULL)
	{
		if (!pg_yaap_try_extract_limit_clause_bound(q->limitOffset,
													bound_params,
													&offset_val,
													&offset_is_null,
													NULL))
		{
			if (!offset_is_null)
				return false;
			offset_val = 0;
		}
		if (offset_val > YAAP_AUTO_ROUTING_MAX_POINT_SORT_ROWS ||
			limit_val + offset_val > YAAP_AUTO_ROUTING_MAX_POINT_SORT_ROWS)
			return false;
	}
	return true;
}

static bool
pg_yaap_mark_cte_visited(YaapQueryTreeProfile *profile, const CommonTableExpr *cte)
{
	int			i;

	for (i = 0; i < profile->num_inline_visited_ctes; i++)
	{
		if (profile->inline_visited_ctes[i] == cte)
			return true;
	}
	if (profile->extra_visited_ctes != NIL &&
		list_member_ptr(profile->extra_visited_ctes, cte))
		return true;

	if (profile->num_inline_visited_ctes < YAAP_INLINE_VISITED_CTES)
		profile->inline_visited_ctes[profile->num_inline_visited_ctes++] = cte;
	else
		profile->extra_visited_ctes = lappend(profile->extra_visited_ctes,
											  unconstify(CommonTableExpr *, cte));
	return false;
}

static const CommonTableExpr *
pg_yaap_resolve_cte(const YaapQueryScope *start_scope,
					const char *ctename,
					Index ctelevelsup,
					const YaapQueryScope **out_defining_scope)
{
	const YaapQueryScope *scope;
	Index		lvl;

	if (out_defining_scope != NULL)
		*out_defining_scope = NULL;
	if (start_scope == NULL || ctename == NULL)
		return NULL;

	scope = start_scope;
	for (lvl = 0; lvl < ctelevelsup && scope != NULL; lvl++)
		scope = scope->parent;

	if (scope != NULL && scope->query != NULL)
	{
		ListCell   *lc;

		foreach(lc, scope->query->cteList)
		{
			const CommonTableExpr *cte = lfirst_node(CommonTableExpr, lc);

			if (cte != NULL && cte->ctename != NULL &&
				strcmp(cte->ctename, ctename) == 0)
			{
				if (out_defining_scope != NULL)
					*out_defining_scope = scope;
				return cte;
			}
		}
	}

	for (scope = start_scope; scope != NULL; scope = scope->parent)
	{
		ListCell   *lc;

		if (scope->query == NULL)
			continue;
		foreach(lc, scope->query->cteList)
		{
			const CommonTableExpr *cte = lfirst_node(CommonTableExpr, lc);

			if (cte != NULL && cte->ctename != NULL &&
				strcmp(cte->ctename, ctename) == 0)
			{
				if (out_defining_scope != NULL)
					*out_defining_scope = scope;
				return cte;
			}
		}
	}
	return NULL;
}

static bool
pg_yaap_profile_cte_ref(const RangeTblEntry *rte, YaapQueryTreeProfile *profile)
{
	const YaapQueryScope *defining_scope = NULL;
	const YaapQueryScope *saved_scope;
	const CommonTableExpr *cte;
	bool		stop;

	if (rte == NULL)
		return false;
	if (rte->self_reference)
	{
		profile->has_olap_feature = true;
		return false;
	}

	cte = pg_yaap_resolve_cte(profile->current_scope,
							  rte->ctename,
							  rte->ctelevelsup,
							  &defining_scope);
	if (cte == NULL)
		return false;

	if (cte->search_clause != NULL || cte->cycle_clause != NULL)
	{
		profile->has_pg_only_feature = true;
		return true;
	}

	if (cte->cterecursive || cte->ctematerialized == CTEMaterializeAlways)
		profile->has_olap_feature = true;

	if (pg_yaap_mark_cte_visited(profile, cte))
	{
		/* Referenced more than once along the live reachable query tree. */
		profile->has_olap_feature = true;
		return false;
	}

	if (cte->ctequery == NULL)
		return false;

	saved_scope = profile->current_scope;
	profile->current_scope = defining_scope;
	stop = pg_yaap_profile_query_tree_walker(cte->ctequery, profile);
	profile->current_scope = saved_scope;
	return stop;
}

static bool
pg_yaap_profile_query_tree_walker(Node *node, void *context)
{
	YaapQueryTreeProfile *profile = (YaapQueryTreeProfile *) context;

	if (node == NULL)
		return false;

	if (IsA(node, Query))
	{
		const Query *q = (const Query *) node;
		const YaapQueryScope *saved_scope = profile->current_scope;
		YaapQueryScope this_scope;
		bool		stop;

		if (q->commandType != CMD_SELECT ||
			q->hasModifyingCTE ||
			q->hasRowSecurity ||
			q->hasForUpdate ||
			q->rowMarks != NIL ||
			q->hasTargetSRFs)
		{
			profile->has_pg_only_feature = true;
			return true;
		}

		if (q->hasAggs ||
			q->groupClause != NIL ||
			q->groupingSets != NIL ||
			q->havingQual != NULL ||
			q->hasGroupRTE ||
			q->hasWindowFuncs ||
			q->windowClause != NIL ||
			q->distinctClause != NIL ||
			q->setOperations != NULL ||
			q->hasSubLinks)
		{
			profile->has_olap_feature = true;
		}

		if (q->jointree != NULL && list_length(q->jointree->fromlist) > 1)
			profile->has_olap_feature = true;

		if (q->sortClause != NIL &&
			!pg_yaap_query_has_small_bounded_sort(q, profile->bound_params))
			profile->has_olap_feature = true;

		this_scope.query = q;
		this_scope.parent = saved_scope;
		profile->current_scope = &this_scope;
		stop = query_tree_walker((Query *) q,
								 pg_yaap_profile_query_tree_walker,
								 context,
								 QTW_IGNORE_RANGE_TABLE |
								 QTW_IGNORE_CTE_SUBQUERIES |
								 QTW_IGNORE_JOINALIASES);
		profile->current_scope = saved_scope;
		return stop;
	}

	if (IsA(node, RangeTblRef))
	{
		const RangeTblRef *rtr = (const RangeTblRef *) node;
		const Query *cur_q = profile->current_scope != NULL ?
			profile->current_scope->query : NULL;

		if (cur_q != NULL &&
			rtr->rtindex > 0 &&
			rtr->rtindex <= list_length(cur_q->rtable))
		{
			const RangeTblEntry *rte = rt_fetch(rtr->rtindex, cur_q->rtable);

			if (rte->securityQuals != NIL || rte->security_barrier)
			{
				profile->has_pg_only_feature = true;
				return true;
			}

			switch (rte->rtekind)
			{
				case RTE_RELATION:
					if (rte->tablesample != NULL)
						profile->has_olap_feature = true;
					/*
					 * System catalogs (pg_catalog) and initdb-created
					 * information_schema base tables (e.g. sql_features) have
					 * OIDs below FirstNormalObjectId (16384). User relations
					 * (and tables created later by CREATE EXTENSION) have
					 * OIDs >= FirstNormalObjectId; avoiding syscache lookups
					 * here keeps QueryTree routing zero-overhead.
					 */
					if (rte->relid >= FirstNormalObjectId)
						profile->user_rel_refs++;
					else if (OidIsValid(rte->relid))
						profile->catalog_rel_refs++;
					break;
				case RTE_SUBQUERY:
					if (rte->subquery != NULL &&
						pg_yaap_profile_query_tree_walker((Node *) rte->subquery, context))
						return true;
					break;
				case RTE_CTE:
					if (pg_yaap_profile_cte_ref(rte, profile))
						return true;
					break;
				case RTE_JOIN:
					profile->has_olap_feature = true;
					break;
				case RTE_VALUES:
					profile->other_from_refs++;
					if (rte->values_lists != NIL &&
						pg_yaap_profile_query_tree_walker((Node *) rte->values_lists, context))
						return true;
					break;
				case RTE_FUNCTION:
					profile->other_from_refs++;
					profile->has_pg_only_feature = true;
					return true;
				case RTE_TABLEFUNC:
					profile->other_from_refs++;
					profile->has_pg_only_feature = true;
					return true;
				case RTE_NAMEDTUPLESTORE:
					profile->other_from_refs++;
					profile->has_pg_only_feature = true;
					return true;
				default:
					profile->other_from_refs++;
					break;
			}
		}
		return false;
	}

	if (IsA(node, JoinExpr))
	{
		profile->has_olap_feature = true;
		return expression_tree_walker(node, pg_yaap_profile_query_tree_walker, context);
	}

	if (IsA(node, SubLink))
	{
		const SubLink *sublink = (const SubLink *) node;

		profile->has_olap_feature = true;
		if (sublink->subselect != NULL &&
			pg_yaap_profile_query_tree_walker(sublink->subselect, context))
			return true;
		if (sublink->testexpr != NULL &&
			pg_yaap_profile_query_tree_walker(sublink->testexpr, context))
			return true;
		return false;
	}

	if (IsA(node, Aggref) || IsA(node, WindowFunc) || IsA(node, GroupingFunc))
		profile->has_olap_feature = true;

	return expression_tree_walker(node, pg_yaap_profile_query_tree_walker, context);
}

#define YAAP_AUTO_ROUTING_MIN_INDEXED_OLTP_PAGES 1000
#define YAAP_OLTP_MAX_TRACKED_ATTS 32

typedef struct YaapOltpRelPreds
{
	Index		rtindex;
	Oid			relid;
	AttrNumber	eq_const_atts[YAAP_OLTP_MAX_TRACKED_ATTS];
	int			num_eq_const;
	AttrNumber	lower_const_atts[YAAP_OLTP_MAX_TRACKED_ATTS];
	int			num_lower_const;
	AttrNumber	upper_const_atts[YAAP_OLTP_MAX_TRACKED_ATTS];
	int			num_upper_const;
	AttrNumber	eq_join_atts[YAAP_OLTP_MAX_TRACKED_ATTS];
	int			num_eq_join;
} YaapOltpRelPreds;

static void
pg_yaap_record_att(AttrNumber *atts, int *count, AttrNumber attno)
{
	int			i;

	if (attno <= 0)
		return;
	for (i = 0; i < *count; i++)
	{
		if (atts[i] == attno)
			return;
	}
	if (*count < YAAP_OLTP_MAX_TRACKED_ATTS)
		atts[(*count)++] = attno;
}

static bool
pg_yaap_has_att(const AttrNumber *atts, int count, AttrNumber attno)
{
	int			i;

	for (i = 0; i < count; i++)
	{
		if (atts[i] == attno)
			return true;
	}
	return false;
}

static const Node *
pg_yaap_unwrap_relabel(const Node *expr)
{
	while (expr != NULL && IsA(expr, RelabelType))
		expr = (const Node *) ((const RelabelType *) expr)->arg;
	return expr;
}

static bool
pg_yaap_is_const_or_extern_param(const Node *expr)
{
	const Node *unwrapped = pg_yaap_unwrap_relabel(expr);

	if (unwrapped == NULL)
		return false;
	if (IsA(unwrapped, Const))
		return !((const Const *) unwrapped)->constisnull;
	if (IsA(unwrapped, Param))
		return ((const Param *) unwrapped)->paramkind == PARAM_EXTERN;
	return false;
}

static const Var *
pg_yaap_extract_base_var(const Node *expr)
{
	const Node *unwrapped = pg_yaap_unwrap_relabel(expr);

	if (unwrapped != NULL && IsA(unwrapped, Var))
	{
		const Var  *v = (const Var *) unwrapped;

		if (v->varlevelsup == 0 && v->varattno > 0)
			return v;
	}
	return NULL;
}

static int
pg_yaap_find_rel_slot(const YaapOltpRelPreds *rels, int nrels, Index rtindex)
{
	int			i;

	for (i = 0; i < nrels; i++)
	{
		if (rels[i].rtindex == rtindex)
			return i;
	}
	return -1;
}

static void
pg_yaap_collect_oltp_quals(const Node *qual, YaapOltpRelPreds *rels, int nrels)
{
	if (qual == NULL)
		return;

	if (IsA(qual, List))
	{
		ListCell   *lc;

		foreach(lc, (const List *) qual)
			pg_yaap_collect_oltp_quals((const Node *) lfirst(lc), rels, nrels);
		return;
	}

	if (IsA(qual, BoolExpr))
	{
		const BoolExpr *be = (const BoolExpr *) qual;

		if (be->boolop == AND_EXPR)
		{
			ListCell   *lc;

			foreach(lc, be->args)
				pg_yaap_collect_oltp_quals((const Node *) lfirst(lc), rels, nrels);
		}
		return;
	}

	if (IsA(qual, OpExpr))
	{
		const OpExpr *op = (const OpExpr *) qual;
		const Node *lhs;
		const Node *rhs;
		const Var  *lvar;
		const Var  *rvar;
		char	   *opname;

		if (list_length(op->args) != 2)
			return;
		lhs = (const Node *) linitial(op->args);
		rhs = (const Node *) lsecond(op->args);
		opname = get_opname(op->opno);
		if (opname == NULL)
			return;

		lvar = pg_yaap_extract_base_var(lhs);
		rvar = pg_yaap_extract_base_var(rhs);

		if (strcmp(opname, "=") == 0)
		{
			if (lvar != NULL && pg_yaap_is_const_or_extern_param(rhs))
			{
				int			slot = pg_yaap_find_rel_slot(rels, nrels, lvar->varno);

				if (slot >= 0)
					pg_yaap_record_att(rels[slot].eq_const_atts,
									   &rels[slot].num_eq_const,
									   lvar->varattno);
			}
			else if (rvar != NULL && pg_yaap_is_const_or_extern_param(lhs))
			{
				int			slot = pg_yaap_find_rel_slot(rels, nrels, rvar->varno);

				if (slot >= 0)
					pg_yaap_record_att(rels[slot].eq_const_atts,
									   &rels[slot].num_eq_const,
									   rvar->varattno);
			}
			else if (lvar != NULL && rvar != NULL && lvar->varno != rvar->varno)
			{
				int			lslot = pg_yaap_find_rel_slot(rels, nrels, lvar->varno);
				int			rslot = pg_yaap_find_rel_slot(rels, nrels, rvar->varno);

				if (lslot >= 0 && rslot >= 0)
				{
					pg_yaap_record_att(rels[lslot].eq_join_atts,
									   &rels[lslot].num_eq_join,
									   lvar->varattno);
					pg_yaap_record_att(rels[rslot].eq_join_atts,
									   &rels[rslot].num_eq_join,
									   rvar->varattno);
				}
			}
		}
		else if (strcmp(opname, "<") == 0 || strcmp(opname, "<=") == 0)
		{
			if (lvar != NULL && pg_yaap_is_const_or_extern_param(rhs))
			{
				int			slot = pg_yaap_find_rel_slot(rels, nrels, lvar->varno);

				if (slot >= 0)
					pg_yaap_record_att(rels[slot].upper_const_atts,
									   &rels[slot].num_upper_const,
									   lvar->varattno);
			}
			else if (rvar != NULL && pg_yaap_is_const_or_extern_param(lhs))
			{
				int			slot = pg_yaap_find_rel_slot(rels, nrels, rvar->varno);

				if (slot >= 0)
					pg_yaap_record_att(rels[slot].lower_const_atts,
									   &rels[slot].num_lower_const,
									   rvar->varattno);
			}
		}
		else if (strcmp(opname, ">") == 0 || strcmp(opname, ">=") == 0)
		{
			if (lvar != NULL && pg_yaap_is_const_or_extern_param(rhs))
			{
				int			slot = pg_yaap_find_rel_slot(rels, nrels, lvar->varno);

				if (slot >= 0)
					pg_yaap_record_att(rels[slot].lower_const_atts,
									   &rels[slot].num_lower_const,
									   lvar->varattno);
			}
			else if (rvar != NULL && pg_yaap_is_const_or_extern_param(lhs))
			{
				int			slot = pg_yaap_find_rel_slot(rels, nrels, rvar->varno);

				if (slot >= 0)
					pg_yaap_record_att(rels[slot].upper_const_atts,
									   &rels[slot].num_upper_const,
									   rvar->varattno);
			}
		}

		pfree(opname);
	}
}

static bool
pg_yaap_collect_flat_inner_rels(const Query *parse,
								const Node *from_node,
								YaapOltpRelPreds *rels,
								int *nrels,
								const Node **extra_join_qual)
{
	if (from_node == NULL)
		return false;

	if (IsA(from_node, RangeTblRef))
	{
		Index		rtindex = ((const RangeTblRef *) from_node)->rtindex;
		const RangeTblEntry *rte;

		if (*nrels >= 2 || rtindex == 0 || rtindex > (Index) list_length(parse->rtable))
			return false;
		rte = rt_fetch(rtindex, parse->rtable);
		if (rte->rtekind != RTE_RELATION ||
			rte->relid < FirstNormalObjectId ||
			rte->tablesample != NULL)
			return false;

		memset(&rels[*nrels], 0, sizeof(YaapOltpRelPreds));
		rels[*nrels].rtindex = rtindex;
		rels[*nrels].relid = rte->relid;
		(*nrels)++;
		return true;
	}

	if (IsA(from_node, JoinExpr))
	{
		const JoinExpr *j = (const JoinExpr *) from_node;

		if (j->jointype != JOIN_INNER || j->isNatural)
			return false;
		if (!pg_yaap_collect_flat_inner_rels(parse, j->larg, rels, nrels, extra_join_qual))
			return false;
		if (!pg_yaap_collect_flat_inner_rels(parse, j->rarg, rels, nrels, extra_join_qual))
			return false;
		if (j->quals != NULL)
			*extra_join_qual = j->quals;
		return true;
	}

	return false;
}

static void
pg_yaap_inspect_rel_indexes(const YaapOltpRelPreds *rp,
							bool *out_large,
							bool *out_selective_driving,
							bool *out_unique_join_lookup)
{
	Relation	rel;
	List	   *index_oids;
	ListCell   *lc;

	*out_large = false;
	*out_selective_driving = false;
	*out_unique_join_lookup = false;

	/*
	 * The planner already holds AccessShareLock on every RTE_RELATION in the
	 * query, so NoLock avoids redundant lock-table traffic.
	 */
	rel = table_open(rp->relid, NoLock);
	if (rel->rd_rel->relpages < YAAP_AUTO_ROUTING_MIN_INDEXED_OLTP_PAGES)
	{
		table_close(rel, NoLock);
		return;
	}
	*out_large = true;

	index_oids = RelationGetIndexList(rel);
	foreach(lc, index_oids)
	{
		Oid			idx_oid = lfirst_oid(lc);
		Relation	idx_rel = relation_open(idx_oid, AccessShareLock);
		Form_pg_index idx_form = idx_rel->rd_index;
		int			nkeys;
		int			k;
		int			eq_const_prefix = 0;
		bool		has_bounded_next = false;
		bool		all_covered_by_join_or_const = true;
		bool		uses_join_key = false;

		if (idx_form == NULL ||
			!idx_form->indisvalid ||
			!idx_form->indisready ||
			!idx_form->indislive ||
			RelationGetIndexPredicate(idx_rel) != NIL)
		{
			relation_close(idx_rel, AccessShareLock);
			continue;
		}

		nkeys = idx_form->indnkeyatts;
		if (nkeys <= 0 || nkeys > INDEX_MAX_KEYS)
		{
			relation_close(idx_rel, AccessShareLock);
			continue;
		}

		for (k = 0; k < nkeys; k++)
		{
			AttrNumber	attno = idx_form->indkey.values[k];

			if (attno <= 0)
			{
				all_covered_by_join_or_const = false;
				break;
			}
			if (k == eq_const_prefix &&
				pg_yaap_has_att(rp->eq_const_atts, rp->num_eq_const, attno))
			{
				eq_const_prefix++;
			}
			else if (k == eq_const_prefix && !has_bounded_next &&
					 pg_yaap_has_att(rp->lower_const_atts, rp->num_lower_const, attno) &&
					 pg_yaap_has_att(rp->upper_const_atts, rp->num_upper_const, attno))
			{
				has_bounded_next = true;
			}

			if (pg_yaap_has_att(rp->eq_join_atts, rp->num_eq_join, attno))
				uses_join_key = true;
			else if (!pg_yaap_has_att(rp->eq_const_atts, rp->num_eq_const, attno))
				all_covered_by_join_or_const = false;
		}

		if ((idx_form->indisunique && eq_const_prefix == nkeys) ||
			eq_const_prefix >= 3 ||
			(eq_const_prefix >= 2 && (has_bounded_next || eq_const_prefix == nkeys)))
		{
			*out_selective_driving = true;
		}

		if (idx_form->indisunique && all_covered_by_join_or_const && uses_join_key)
			*out_unique_join_lookup = true;

		relation_close(idx_rel, AccessShareLock);

		if (*out_selective_driving && *out_unique_join_lookup)
			break;
	}

	list_free(index_oids);
	table_close(rel, NoLock);
}

/*
 * Detect selective indexed OLTP queries on large tables (e.g. TPC-C Delivery,
 * Payment/OrderStatus customer-by-name, StockLevel) that have a flat 1- or
 * 2-table shape with an aggregate, ORDER BY, or 2-table inner join, where
 * PostgreSQL's B-tree index scan touches only tens of rows while YAAP's
 * full-table SeqScan would scan millions of rows.
 */
static bool
pg_yaap_is_selective_indexed_oltp_query(const Query *parse)
{
	YaapOltpRelPreds rels[2];
	int			nrels = 0;
	const Node *extra_join_qual = NULL;
	ListCell   *lc;
	bool		large[2] = {false, false};
	bool		driving[2] = {false, false};
	bool		unique_join[2] = {false, false};

	if (parse == NULL ||
		parse->commandType != CMD_SELECT ||
		parse->jointree == NULL ||
		parse->jointree->fromlist == NIL ||
		parse->groupClause != NIL ||
		parse->groupingSets != NIL ||
		parse->havingQual != NULL ||
		parse->hasGroupRTE ||
		parse->hasWindowFuncs ||
		parse->windowClause != NIL ||
		parse->distinctClause != NIL ||
		parse->setOperations != NULL ||
		parse->hasSubLinks ||
		parse->cteList != NIL)
		return false;

	foreach(lc, parse->jointree->fromlist)
	{
		if (!pg_yaap_collect_flat_inner_rels(parse,
											 (const Node *) lfirst(lc),
											 rels,
											 &nrels,
											 &extra_join_qual))
			return false;
	}

	if (nrels < 1 || nrels > 2)
		return false;

	pg_yaap_collect_oltp_quals(parse->jointree->quals, rels, nrels);
	if (extra_join_qual != NULL)
		pg_yaap_collect_oltp_quals(extra_join_qual, rels, nrels);

	if (nrels == 1)
	{
		if (rels[0].num_eq_const == 0)
			return false;
		pg_yaap_inspect_rel_indexes(&rels[0], &large[0], &driving[0], &unique_join[0]);
		return large[0] && driving[0];
	}

	/* 2-table inner join: one selective driving index + one unique index probe. */
	if (rels[0].num_eq_join == 0 || rels[1].num_eq_join == 0)
		return false;

	pg_yaap_inspect_rel_indexes(&rels[0], &large[0], &driving[0], &unique_join[0]);
	if (!large[0])
		return false;
	pg_yaap_inspect_rel_indexes(&rels[1], &large[1], &driving[1], &unique_join[1]);
	if (!large[1])
		return false;

	return (driving[0] && unique_join[1]) || (driving[1] && unique_join[0]);
}

static bool
pg_yaap_should_route_query_to_yaap(const Query *parse, ParamListInfo boundParams)
{
	YaapQueryTreeProfile profile;
	int			total_sources;

	if (parse == NULL || parse->commandType != CMD_SELECT)
		return false;
	if (pg_yaap_routing_mode == YAAP_ROUTING_FORCE)
		return true;

	memset(&profile, 0, sizeof(profile));
	profile.bound_params = boundParams;
	(void) pg_yaap_profile_query_tree_walker((Node *) unconstify(Query *, parse), &profile);
	if (profile.extra_visited_ctes != NIL)
		list_free(profile.extra_visited_ctes);

	if (profile.has_pg_only_feature)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: routing_mode=auto bypassed query with PostgreSQL-only feature");
		return false;
	}

	/* Table-free queries and pure system-catalog queries stay on PostgreSQL. */
	if (profile.user_rel_refs == 0)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: routing_mode=auto bypassed query with zero user tables (catalog_rels=%d, other_sources=%d)",
				 profile.catalog_rel_refs,
				 profile.other_from_refs);
		return false;
	}

	total_sources = profile.user_rel_refs + profile.catalog_rel_refs + profile.other_from_refs;
	if (total_sources > 1)
		profile.has_olap_feature = true;

	if (!profile.has_olap_feature)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: routing_mode=auto bypassed single-table non-OLAP query to PostgreSQL");
		return false;
	}

	if (pg_yaap_is_selective_indexed_oltp_query(parse))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: routing_mode=auto bypassed selective indexed OLTP query to PostgreSQL");
		return false;
	}

	return true;
}

void
_PG_init(void)
{
	pg_yaap_init_host_adapter();
	pg_yaap_resolve_bgworker_library_path();
	if (GetExtensibleNodeMethods("YaapPlanTag", true) == NULL)
		RegisterExtensibleNodeMethods(&yaap_plan_tag_methods);
	if (GetCustomScanMethods("YaapPlan", true) == NULL)
		RegisterCustomScanMethods(&yaap_plan_scan_methods);

	pg_yaap_register_gucs();
	pg_yaap_init_state_table();
	before_shmem_exit(pg_yaap_proc_exit_release_jit_contexts, (Datum) 0);

	if (process_shared_preload_libraries_in_progress)
	{
		prev_shmem_request_hook = shmem_request_hook;
		shmem_request_hook = pg_yaap_shmem_request;

		prev_shmem_startup_hook = shmem_startup_hook;
		shmem_startup_hook = pg_yaap_shmem_startup;
	}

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
	planner_hook = prev_planner_hook;
	ProcessUtility_hook = prev_ProcessUtility;
	ExplainOneQuery_hook = prev_ExplainOneQuery;
	ExecutorStart_hook = prev_ExecutorStart;
	ExecutorRun_hook = prev_ExecutorRun;
	ExecutorFinish_hook = prev_ExecutorFinish;
	ExecutorEnd_hook = prev_ExecutorEnd;
}

static PlannedStmt *
pg_yaap_planner_hook(PG_YAAP_PLANNER_HOOK_PARAMS)
{
	PlannedStmt *result = NULL;
	void *optimizer_bundle = NULL;
	PG_YAAP_PLANNER_HOOK_UNUSED();

	if (IsParallelWorker())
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
		parse->utilityStmt != NULL || parse->targetList == NIL ||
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

	if (pg_yaap_enabled && pg_yaap_should_route_query_to_yaap(parse, boundParams))
		(void) pg_yaap_try_build_optimizer_plan(parse, boundParams, &optimizer_bundle);

	if (pg_yaap_enabled && optimizer_bundle != NULL)
	{
		uint64 plan_id = pg_yaap_register_optimizer_plan_id(
			optimizer_bundle, CurrentMemoryContext);
		void *registered_bundle = pg_yaap_lookup_optimizer_plan_by_id(plan_id);
		result = pg_yaap_build_plannedstmt(parse, plan_id);
		pg_yaap_populate_plannedstmt_deps(result, parse, registered_bundle);
		return result;
	}

	if (prev_planner_hook)
		return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
	result = PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	return result;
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
	bool skip_nesting;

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
		if (!skip_nesting)
			pg_yaap_utility_nesting--;
	}
	PG_CATCH();
	{
		if (!skip_nesting)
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
	void *optimizer_bundle = NULL;

	if (IsParallelWorker())
	{
		if (prev_ExplainOneQuery)
			prev_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
		else
			standard_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
		return;
	}

	if (pg_yaap_enabled && query != NULL && query->commandType == CMD_SELECT &&
		query->targetList != NIL && !query->hasModifyingCTE &&
		into == NULL && !pg_yaap_has_unsupported_cursor_options(cursorOptions) &&
		!(es != NULL && es->analyze) &&
		pg_yaap_should_route_query_to_yaap(query, params))
		(void) pg_yaap_try_build_optimizer_plan(query, params, &optimizer_bundle);

	if (pg_yaap_enabled && optimizer_bundle != NULL)
	{
		ExplainOpenGroup("Query", NULL, true, es);
		pg_yaap_explain_optimizer_properties(optimizer_bundle, es);
		ExplainCloseGroup("Query", NULL, true, es);
		pg_yaap_discard_optimizer_plan(optimizer_bundle);
		return;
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
				standard_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
		}
		PG_FINALLY();
		{
			pg_yaap_explain_nesting = saved_nesting;
		}
		PG_END_TRY();
		return;
	}
	if (prev_ExplainOneQuery)
		prev_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
	else
		standard_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
}

/*
 * pg_yaap_flatten_subquery_permissions
 *
 * PostgreSQL's planner copies the rangetable entries and RTEPermissionInfos of
 * every query level (derived tables, CTE bodies, set-operation arms, expanded
 * views, SubLink subqueries) into PlannedStmt->rtable / ->permInfos, and the
 * executor checks that flat list once (setrefs.c, add_rte_to_flat_rtable).
 * The optimizer-only PlannedStmt built here only carried the top-level query's
 * entries, so relations referenced from a lower query level were executed
 * without any privilege check: `SELECT * FROM (SELECT * FROM t) s`, a CTE, a
 * UNION arm or a security_invoker view let a user read tables it holds no
 * SELECT privilege on.
 *
 * Append copies of the lower-level entries.  Top-level RTE indexes are kept, so
 * every varno that references the top-level rtable stays valid.
 */
typedef struct YaapPermissionFlattenContext
{
	List	  **rtable;			/* PlannedStmt->rtable being extended */
	List	  **permInfos;		/* PlannedStmt->permInfos being extended */
	List	   *current_rteperminfos;	/* rteperminfos of the query level being walked */
	int			query_level;	/* 1 = top-level query */
} YaapPermissionFlattenContext;

static bool
pg_yaap_flatten_permissions_walker(Node *node, void *context)
{
	YaapPermissionFlattenContext *ctx = (YaapPermissionFlattenContext *) context;

	if (node == NULL)
		return false;
	if (IsA(node, Query))
	{
		Query	   *query = (Query *) node;
		List	   *saved_rteperminfos = ctx->current_rteperminfos;
		int			saved_level = ctx->query_level;
		bool		stop;

		ctx->current_rteperminfos = query->rteperminfos;
		ctx->query_level++;
		stop = query_tree_walker(query, pg_yaap_flatten_permissions_walker, context,
								 QTW_EXAMINE_RTES_BEFORE);
		ctx->current_rteperminfos = saved_rteperminfos;
		ctx->query_level = saved_level;
		return stop;
	}
	if (IsA(node, RangeTblEntry))
	{
		RangeTblEntry *rte = (RangeTblEntry *) node;

		if (ctx->query_level > 1 &&
			rte->perminfoindex > 0 &&
			rte->perminfoindex <= list_length(ctx->current_rteperminfos))
		{
			RTEPermissionInfo *perminfo = list_nth_node(RTEPermissionInfo,
														ctx->current_rteperminfos,
														rte->perminfoindex - 1);
			RangeTblEntry  *flat_rte = copyObject(rte);
			RTEPermissionInfo *flat_perminfo = copyObject(perminfo);

			/* Only the permission check reads the appended entries: drop the
			 * sub-structure so the plan does not carry a second copy of every
			 * subquery (same as PostgreSQL's flat rangetable). */
			flat_rte->subquery = NULL;
			flat_rte->joinaliasvars = NIL;
			flat_rte->joinleftcols = NIL;
			flat_rte->joinrightcols = NIL;
			flat_rte->join_using_alias = NULL;
			flat_rte->functions = NIL;
			flat_rte->tablefunc = NULL;
			flat_rte->values_lists = NIL;
			flat_rte->coltypes = NIL;
			flat_rte->coltypmods = NIL;
			flat_rte->colcollations = NIL;
			flat_rte->securityQuals = NIL;
			*ctx->rtable = lappend(*ctx->rtable, flat_rte);
			flat_rte->perminfoindex = list_length(*ctx->permInfos) + 1;
			*ctx->permInfos = lappend(*ctx->permInfos, flat_perminfo);
		}
		return false;
	}
	return expression_tree_walker(node, pg_yaap_flatten_permissions_walker, context);
}

static void
pg_yaap_flatten_subquery_permissions(Query *parse, PlannedStmt *result)
{
	YaapPermissionFlattenContext ctx;

	ctx.rtable = &result->rtable;
	ctx.permInfos = &result->permInfos;
	ctx.current_rteperminfos = NIL;
	ctx.query_level = 0;
	pg_yaap_flatten_permissions_walker((Node *) parse, &ctx);
}

static PlannedStmt *
pg_yaap_build_plannedstmt(Query *parse, uint64 plan_id)
{
	PlannedStmt *result = makeNode(PlannedStmt);
	CustomScan *plan = makeNode(CustomScan);
	YaapPlanTagNode *tag = (YaapPlanTagNode *) newNode(sizeof(YaapPlanTagNode), T_ExtensibleNode);

	tag->ext.extnodename = "YaapPlanTag";
	tag->plan_id = plan_id;

	result->commandType = parse->commandType;
	result->queryId = parse->queryId;
	pg_yaap_compat_init_plannedstmt_fields(result);
	result->hasReturning = (parse->returningList != NIL);
	result->hasModifyingCTE = parse->hasModifyingCTE;
	result->canSetTag = parse->canSetTag;
	result->transientPlan = false;
	result->dependsOnRole = false;
	result->parallelModeNeeded = false;
	result->jitFlags = pg_yaap_forced_jit_flags();
	plan->scan.scanrelid = 0;
	/* The standard CustomScan initializer expects INDEX_VAR references into
	 * custom_scan_tlist, even though YAAP materializes rows via its pipeline. */
	plan->custom_scan_tlist = copyObject(parse->targetList);
	{
		ListCell *lc;
		int attno = 0;

		foreach(lc, parse->targetList)
		{
			TargetEntry *source = (TargetEntry *) lfirst(lc);
			TargetEntry *target = copyObject(source);
			Expr *expr = source->expr;

			attno++;
			target->expr = (Expr *) makeVar(INDEX_VAR, attno,
				exprType((Node *) expr), exprTypmod((Node *) expr),
				exprCollation((Node *) expr), 0);
			plan->scan.plan.targetlist = lappend(plan->scan.plan.targetlist, target);
		}
	}
	plan->scan.plan.qual = NIL;
	plan->scan.plan.lefttree = NULL;
	plan->scan.plan.righttree = NULL;
	plan->scan.plan.initPlan = NIL;
	plan->scan.plan.extParam = NULL;
	plan->scan.plan.allParam = NULL;
	plan->scan.plan.parallel_aware = false;
	plan->scan.plan.parallel_safe = false;
	plan->scan.plan.async_capable = false;
	plan->scan.plan.total_cost = 1.0;
	plan->scan.plan.plan_rows = 1.0;
	plan->scan.plan.plan_width = list_length(parse->targetList);
	plan->flags = 0;
	plan->custom_plans = NIL;
	plan->custom_exprs = NIL;
	plan->custom_private = list_make1(tag);
	plan->custom_relids = NULL;
	plan->methods = &yaap_plan_scan_methods;
	result->planTree = &plan->scan.plan;
	result->partPruneInfos = NIL;
	result->rtable = copyObject(parse->rtable);
	result->unprunableRelids = NULL;
	result->permInfos = copyObject(parse->rteperminfos);
	pg_yaap_flatten_subquery_permissions(parse, result);
	result->resultRelations = NIL;
	result->appendRelations = NIL;
	result->subplans = NIL;
	result->rewindPlanIDs = NULL;
	result->rowMarks = copyObject(parse->rowMarks);
	result->relationOids = NIL;
	result->invalItems = NIL;
	result->paramExecTypes = NIL;
	result->utilityStmt = NULL;
	result->stmt_location = parse->stmt_location;
	result->stmt_len = parse->stmt_len;

	return result;
}

static void
pg_yaap_ExecutorStart(QueryDesc *queryDesc, int eflags)
{
	PgYaapQueryState *state;
	void *optimizer_bundle = queryDesc != NULL && queryDesc->plannedstmt != NULL ?
		pg_yaap_lookup_optimizer_plan(queryDesc->plannedstmt) : NULL;
	bool optimizer_only = queryDesc != NULL &&
		queryDesc->plannedstmt != NULL &&
		optimizer_bundle != NULL &&
		pg_yaap_plannedstmt_has_targetlist(queryDesc->plannedstmt);
	Plan *plan = queryDesc != NULL && queryDesc->plannedstmt != NULL ?
		queryDesc->plannedstmt->planTree : NULL;

	if (prev_ExecutorStart)
		prev_ExecutorStart(queryDesc, eflags);
	else
		standard_ExecutorStart(queryDesc, eflags);


	if (!pg_yaap_enabled && !optimizer_only)
		return;

	if (pg_yaap_trace_hooks)
		elog(LOG,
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

	if (optimizer_only && (eflags & EXEC_FLAG_EXPLAIN_ONLY) != 0)
		return;

	state = pg_yaap_try_build_query_state(queryDesc, eflags);
	if (state == NULL)
	{
		if (!optimizer_only)
			return;
		ereport(ERROR, (errmsg("pg_yaap: optimizer-only query state admission failed")));
	}
	PG_TRY();
	{
		pg_yaap_jit_check_required_or_error();
	}
	PG_CATCH();
	{
		pg_yaap_close_query_state(state);
		PG_RE_THROW();
	}
	PG_END_TRY();
	if (pg_yaap_initialize_plan(queryDesc, state))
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

typedef struct YaapCountingReceiver
{
	DestReceiver receiver;
	DestReceiver *target;
	uint64 rows;
} YaapCountingReceiver;

static bool
yaap_receive_slot(TupleTableSlot *slot, DestReceiver *dest)
{
	YaapCountingReceiver *receiver = (YaapCountingReceiver *) dest;
	bool accepted = receiver->target->receiveSlot(slot, receiver->target);
	if (accepted)
		receiver->rows++;
	return accepted;
}

static void
yaap_receiver_start(DestReceiver *dest, int operation, TupleDesc tupdesc)
{
	YaapCountingReceiver *receiver = (YaapCountingReceiver *) dest;
	receiver->target->rStartup(receiver->target, operation, tupdesc);
}

static void
yaap_receiver_shutdown(DestReceiver *dest)
{
	YaapCountingReceiver *receiver = (YaapCountingReceiver *) dest;
	receiver->target->rShutdown(receiver->target);
}

static void
pg_yaap_ExecutorRun(QueryDesc *queryDesc, ScanDirection direction, uint64 count)
{
	PgYaapQueryState *state = pg_yaap_lookup_state(queryDesc);

	if (IsParallelWorker())
	{
		if (prev_ExecutorRun)
			prev_ExecutorRun(queryDesc, direction, count);
		else
			standard_ExecutorRun(queryDesc, direction, count);
		return;
	}

	if (state != NULL && direction != ForwardScanDirection && direction != NoMovementScanDirection)
		ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED), errmsg("pg_yaap: only forward scan direction is supported")));

	if (state != NULL)
	{
		DestReceiver *original = queryDesc->dest;
		Instrumentation *instrument = queryDesc->planstate->instrument;
		YaapScanState *scan;
		YaapCountingReceiver receiver = {{0}, original, 0};
		MemoryContext oldcontext = MemoryContextSwitchTo(queryDesc->estate->es_query_cxt);

		Assert(IsA(queryDesc->planstate, CustomScanState) &&
			   ((CustomScanState *) queryDesc->planstate)->methods == &yaap_plan_exec_methods);
		scan = (YaapScanState *) queryDesc->planstate;
		receiver.receiver.receiveSlot = yaap_receive_slot;
		receiver.receiver.rStartup = yaap_receiver_start;
		receiver.receiver.rShutdown = yaap_receiver_shutdown;
		receiver.receiver.mydest = original->mydest;
		queryDesc->estate->es_processed = 0;
		PG_TRY();
		{
			if (queryDesc->totaltime != NULL)
				InstrStartNode(queryDesc->totaltime);
			if (instrument != NULL && direction != NoMovementScanDirection)
				InstrStartNode(instrument);

			/* A bounded portal materializes the entire result on its first call,
			 * spilling to disk beyond work_mem, to preserve its position across calls.
			 * An unbounded first call keeps the direct, no-extra-copy path. */
			if (direction != NoMovementScanDirection && count > 0 && scan->store == NULL)
			{
				DestReceiver *store_receiver;
				scan->store = tuplestore_begin_heap(false, false, work_mem);
				store_receiver = CreateTuplestoreDestReceiver();
				SetTuplestoreDestReceiverParams(store_receiver, scan->store,
					queryDesc->estate->es_query_cxt, false, NULL, NULL);
				queryDesc->dest = store_receiver;
				PG_TRY();
				{
					const char *stats;

					if (!pg_yaap_execute_query(queryDesc, state, direction, 0))
						ereport(ERROR, (errmsg("pg_yaap: pipeline execution failed")));
					stats = pg_yaap_get_explain_stats(state);
					if (stats != NULL)
						scan->explain_analyze_stats =
							MemoryContextStrdup(queryDesc->estate->es_query_cxt, stats);
				}
				PG_FINALLY();
				{
					queryDesc->dest = original;
					store_receiver->rDestroy(store_receiver);
				}
				PG_END_TRY();
			}
			if (scan->store != NULL)
			{
				original->rStartup(original, queryDesc->operation, queryDesc->tupDesc);
				if (direction != NoMovementScanDirection)
				{
					if (scan->slot == NULL)
						scan->slot = MakeSingleTupleTableSlot(queryDesc->tupDesc, &TTSOpsMinimalTuple);
					while ((count == 0 || receiver.rows < count) &&
						   tuplestore_gettupleslot(scan->store, true, false, scan->slot))
					{
						if (!yaap_receive_slot(scan->slot, &receiver.receiver))
							break;
						ExecClearTuple(scan->slot);
					}
					ExecClearTuple(scan->slot);
				}
				original->rShutdown(original);
			}
			else if (direction == NoMovementScanDirection)
			{
				original->rStartup(original, queryDesc->operation, queryDesc->tupDesc);
				original->rShutdown(original);
			}
			else
			{
				const char *stats;

				queryDesc->dest = &receiver.receiver;
				if (!pg_yaap_execute_query(queryDesc, state, direction, count))
					ereport(ERROR, (errmsg("pg_yaap: pipeline execution failed")));
				stats = pg_yaap_get_explain_stats(state);
				if (stats != NULL)
					scan->explain_analyze_stats =
						MemoryContextStrdup(queryDesc->estate->es_query_cxt, stats);
			}
			if (instrument != NULL && direction != NoMovementScanDirection)
				InstrStopNode(instrument, (double) receiver.rows);
			queryDesc->estate->es_processed = receiver.rows;
			queryDesc->estate->es_total_processed += receiver.rows;
			if (queryDesc->totaltime != NULL)
				InstrStopNode(queryDesc->totaltime, (double) receiver.rows);
		}
		PG_FINALLY();
		{
			queryDesc->dest = original;
			MemoryContextSwitchTo(oldcontext);
		}
		PG_END_TRY();
		return;
	}

	if (prev_ExecutorRun)
		prev_ExecutorRun(queryDesc, direction, count);
	else
		standard_ExecutorRun(queryDesc, direction, count);
}

static void
pg_yaap_ExecutorFinish(QueryDesc *queryDesc)
{
	if (IsParallelWorker())
	{
		if (prev_ExecutorFinish)
			prev_ExecutorFinish(queryDesc);
		else
			standard_ExecutorFinish(queryDesc);
		return;
	}

	if (prev_ExecutorFinish)
		prev_ExecutorFinish(queryDesc);
	else
		standard_ExecutorFinish(queryDesc);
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
