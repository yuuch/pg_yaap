extern "C" {
#include "postgres.h"
#include "access/transam.h"
#include "catalog/pg_type_d.h"
#include "nodes/nodeFuncs.h"
#include "nodes/params.h"
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"
#include "nodes/primnodes.h"
#include "parser/parsetree.h"
}

#include <cstring>

#include "postgres/compat/pg_catalog_raii.hpp"
#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/routing/query_router.h"
#include "postgres/routing/query_router_oltp_index.hpp"

extern "C" bool
pg_yaap_has_unsupported_cursor_options(int cursorOptions)
{
	return (cursorOptions & (CURSOR_OPT_SCROLL | CURSOR_OPT_NO_SCROLL |
							  CURSOR_OPT_INSENSITIVE | CURSOR_OPT_ASENSITIVE |
							  CURSOR_OPT_HOLD | CURSOR_OPT_BINARY |
							  CURSOR_OPT_FAST_PLAN)) != 0;
}

extern "C" bool
pg_yaap_has_nonjunk_targetlist(const Query *parse)
{
	ListCell   *lc;

	if (parse == NULL || parse->targetList == NIL)
		return false;
	foreach(lc, parse->targetList)
	{
		const TargetEntry *tle = (const TargetEntry *) lfirst(lc);

		if (tle != NULL && !tle->resjunk)
			return true;
	}
	return false;
}

extern "C" bool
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
#define YAAP_INLINE_TRACKED_USER_RELS 32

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
	bool		user_relids_overflow;
	Oid			user_relids[YAAP_INLINE_TRACKED_USER_RELS];
	int			num_unique_user_relids;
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
											  const_cast<CommonTableExpr *>(cte));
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
			pg_yaap_compat_query_has_group_rte(q) ||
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
		stop = PG_YAAP_QUERY_TREE_WALKER((Query *) q,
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
					{
						int			ri;
						bool		seen_rel = false;

						profile->user_rel_refs++;
						for (ri = 0; ri < profile->num_unique_user_relids; ri++)
						{
							if (profile->user_relids[ri] == rte->relid)
							{
								seen_rel = true;
								break;
							}
						}
						if (!seen_rel)
						{
							if (profile->num_unique_user_relids < YAAP_INLINE_TRACKED_USER_RELS)
								profile->user_relids[profile->num_unique_user_relids++] = rte->relid;
							else
								profile->user_relids_overflow = true;
						}
					}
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
				case RTE_TABLEFUNC:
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
		return PG_YAAP_EXPR_TREE_WALKER(node, pg_yaap_profile_query_tree_walker, context);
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

	return PG_YAAP_EXPR_TREE_WALKER(node, pg_yaap_profile_query_tree_walker, context);
}

extern "C" bool
pg_yaap_should_route_query_to_yaap(const Query *parse, ParamListInfo boundParams)
{
	if (parse == NULL || parse->commandType != CMD_SELECT)
		return false;
	if (pg_yaap_routing_mode == YAAP_ROUTING_FORCE)
		return true;

	return yaap::postgres::InvokeWithCppToPgBridge([&]() -> bool {
		YaapQueryTreeProfile profile;
		int			total_sources;

		memset(&profile, 0, sizeof(profile));
		profile.bound_params = boundParams;
		{
			yaap::postgres::ScopedPgListRef extra_ctes_guard(profile.extra_visited_ctes);
			yaap::postgres::InvokePgKernelCall([&]() {
				(void) pg_yaap_profile_query_tree_walker((Node *) const_cast<Query *>(parse), &profile);
			});
		}

		if (profile.has_pg_only_feature)
		{
			if (pg_yaap_debug_hooks_enabled())
				yaap::postgres::InvokePgKernelCall([]() {
					elog(DEBUG2,
						 "pg_yaap: routing_mode=auto bypassed query with PostgreSQL-only feature");
				});
			return false;
		}

		/* Table-free queries and pure system-catalog queries stay on PostgreSQL. */
		if (profile.user_rel_refs == 0)
		{
			if (pg_yaap_debug_hooks_enabled())
			{
				const int cat_rels = profile.catalog_rel_refs;
				const int other_refs = profile.other_from_refs;
				yaap::postgres::InvokePgKernelCall([cat_rels, other_refs]() {
					elog(DEBUG2,
						 "pg_yaap: routing_mode=auto bypassed query with zero user tables (catalog_rels=%d, other_sources=%d)",
						 cat_rels,
						 other_refs);
				});
			}
			return false;
		}

		total_sources = profile.user_rel_refs + profile.catalog_rel_refs + profile.other_from_refs;
		if (total_sources > 1)
			profile.has_olap_feature = true;

		if (!profile.has_olap_feature)
		{
			if (pg_yaap_debug_hooks_enabled())
				yaap::postgres::InvokePgKernelCall([]() {
					elog(DEBUG2,
						 "pg_yaap: routing_mode=auto bypassed single-table non-OLAP query to PostgreSQL");
				});
			return false;
		}

		if (yaap::postgres::IsSelectiveIndexedOltpQuery(parse))
		{
			if (pg_yaap_debug_hooks_enabled())
				yaap::postgres::InvokePgKernelCall([]() {
					elog(DEBUG2,
						 "pg_yaap: routing_mode=auto bypassed selective indexed OLTP query to PostgreSQL");
				});
			return false;
		}

		return true;
	});
}

extern "C" bool
pg_yaap_is_bare_result_driver_plan(const PlannedStmt *pstmt)
{
	ListCell   *lc;

	if (pstmt == NULL ||
		pstmt->commandType != CMD_SELECT ||
		pstmt->planTree == NULL ||
		!IsA(pstmt->planTree, Result) ||
		pstmt->planTree->lefttree != NULL ||
		pstmt->planTree->righttree != NULL ||
		pstmt->planTree->initPlan != NIL ||
		pstmt->subplans != NIL)
		return false;

	foreach(lc, pstmt->rtable)
	{
		const RangeTblEntry *rte = lfirst_node(RangeTblEntry, lc);

		if (rte != NULL && rte->rtekind != RTE_RESULT)
			return false;
	}
	return true;
}
