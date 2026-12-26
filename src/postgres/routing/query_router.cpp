extern "C" {
#include "postgres.h"
#include "access/relation.h"
#include "access/table.h"
#include "catalog/pg_am_d.h"
#include "catalog/pg_index.h"
#include "catalog/pg_type_d.h"
#include "nodes/nodeFuncs.h"
#include "nodes/params.h"
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"
#include "nodes/primnodes.h"
#include "optimizer/clauses.h"
#include "optimizer/optimizer.h"
#include "parser/parsetree.h"
#include "storage/bufmgr.h"
#include "utils/builtins.h"
#include "utils/lsyscache.h"
#include "utils/rel.h"
#include "utils/syscache.h"
}

#include <cstdlib>
#include <cstring>

#include "postgres/compat/pg_catalog_raii.hpp"
#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/routing/query_router.h"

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
#define YAAP_OLTP_MAX_JOIN_RELS 4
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
	uint8		eq_join_partners[YAAP_OLTP_MAX_TRACKED_ATTS];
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

static void
pg_yaap_record_join_att(YaapOltpRelPreds *rp, AttrNumber attno, int partner_slot)
{
	int			i;
	uint8		bit = (partner_slot >= 0 && partner_slot < 8) ? (uint8) (1u << partner_slot) : 0;

	if (attno <= 0 || bit == 0)
		return;
	for (i = 0; i < rp->num_eq_join; i++)
	{
		if (rp->eq_join_atts[i] == attno)
		{
			rp->eq_join_partners[i] |= bit;
			return;
		}
	}
	if (rp->num_eq_join < YAAP_OLTP_MAX_TRACKED_ATTS)
	{
		rp->eq_join_atts[rp->num_eq_join] = attno;
		rp->eq_join_partners[rp->num_eq_join] = bit;
		rp->num_eq_join++;
	}
}

static uint8
pg_yaap_join_att_partners(const YaapOltpRelPreds *rp, AttrNumber attno)
{
	int			i;

	for (i = 0; i < rp->num_eq_join; i++)
	{
		if (rp->eq_join_atts[i] == attno)
			return rp->eq_join_partners[i];
	}
	return 0;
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
		yaap::postgres::ScopedPallocPtr<char> opname_guard(
			yaap::postgres::InvokePgKernelCall([&]() { return get_opname(op->opno); }));
		opname = opname_guard.get();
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
					pg_yaap_record_join_att(&rels[lslot], lvar->varattno, rslot);
					pg_yaap_record_join_att(&rels[rslot], rvar->varattno, lslot);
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

	}
}

static bool
pg_yaap_collect_flat_inner_rels(const Query *parse,
								const Node *from_node,
								YaapOltpRelPreds *rels,
								int *nrels,
								const Node **join_quals,
								int *num_join_quals)
{
	if (from_node == NULL)
		return false;

	if (IsA(from_node, RangeTblRef))
	{
		Index		rtindex = ((const RangeTblRef *) from_node)->rtindex;
		const RangeTblEntry *rte;

		if (*nrels >= YAAP_OLTP_MAX_JOIN_RELS || rtindex == 0 || rtindex > (Index) list_length(parse->rtable))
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
		if (!pg_yaap_collect_flat_inner_rels(parse, j->larg, rels, nrels, join_quals, num_join_quals))
			return false;
		if (!pg_yaap_collect_flat_inner_rels(parse, j->rarg, rels, nrels, join_quals, num_join_quals))
			return false;
		if (j->quals != NULL)
		{
			if (*num_join_quals >= YAAP_OLTP_MAX_JOIN_RELS)
				return false;
			join_quals[(*num_join_quals)++] = j->quals;
		}
		return true;
	}

	return false;
}

typedef struct YaapOltpRelIndexSummary
{
	bool		is_large;
	bool		selective_driving;
	int			num_unique_reqs;
	uint8		unique_req_masks[YAAP_OLTP_MAX_TRACKED_ATTS];
} YaapOltpRelIndexSummary;

/*
 * Check whether an index's nkeys columns can all be satisfied by eq_const_atts
 * plus equality joins to a single bitmask of required partner tables. If an
 * attribute is equated to multiple tables (a.k = b.k AND a.k = c.k), any one
 * of those partners suffices; record up to YAAP_OLTP_MAX_TRACKED_ATTS disjunct
 * requirement masks for this relation.
 */
static void
pg_yaap_record_unique_req_masks(YaapOltpRelIndexSummary *sum,
								const uint8 *key_partner_masks,
								int num_join_keys,
								int idx,
								uint8 acc_mask)
{
	int			p;

	if (sum->num_unique_reqs >= YAAP_OLTP_MAX_TRACKED_ATTS)
		return;
	if (idx == num_join_keys)
	{
		if (acc_mask != 0)
		{
			int			m;

			for (m = 0; m < sum->num_unique_reqs; m++)
			{
				if (sum->unique_req_masks[m] == acc_mask)
					return;
			}
			sum->unique_req_masks[sum->num_unique_reqs++] = acc_mask;
		}
		return;
	}
	for (p = 0; p < YAAP_OLTP_MAX_JOIN_RELS; p++)
	{
		if ((key_partner_masks[idx] & (1u << p)) != 0)
			pg_yaap_record_unique_req_masks(sum,
											key_partner_masks,
											num_join_keys,
											idx + 1,
											(uint8) (acc_mask | (uint8) (1u << p)));
	}
}

static void
pg_yaap_inspect_rel_indexes(const YaapOltpRelPreds *rp,
							YaapOltpRelIndexSummary *out_sum)
{
	ListCell   *lc;

	memset(out_sum, 0, sizeof(*out_sum));

	/*
	 * The planner already holds AccessShareLock on every RTE_RELATION in the
	 * query, so NoLock avoids redundant lock-table traffic. Inspect unique
	 * B-tree join-lookup indexes even on small dimension/lookup tables (< 1000
	 * pages) so a selective indexed lookup on a large table joined against a
	 * small PK lookup table is also recognized as an OLTP point join.
	 */
	auto rel_guard = yaap::postgres::ScopedRelation::OpenTable(rp->relid, NoLock);
	Relation rel = rel_guard.get();
	out_sum->is_large = (rel->rd_rel->relpages >= YAAP_AUTO_ROUTING_MIN_INDEXED_OLTP_PAGES);

	yaap::postgres::ScopedPgList index_oids_guard(
		yaap::postgres::InvokePgKernelCall([&]() { return RelationGetIndexList(rel); }));
	foreach(lc, index_oids_guard.get())
	{
		Oid			idx_oid = lfirst_oid(lc);
		auto		idx_guard = yaap::postgres::ScopedRelation::Open(idx_oid, AccessShareLock);
		Relation	idx_rel = idx_guard.get();
		Form_pg_index idx_form = idx_rel->rd_index;
		int			nkeys;
		int			k;
		int			eq_const_prefix = 0;
		bool		has_bounded_next = false;
		bool		all_covered_by_join_or_const = true;
		uint8		join_key_partners[INDEX_MAX_KEYS];
		int			num_join_keys = 0;

		List *idx_pred = yaap::postgres::InvokePgKernelCall([&]() {
			return RelationGetIndexPredicate(idx_rel);
		});
		yaap::postgres::ScopedPgList idx_pred_guard(idx_pred);
		if (idx_form == NULL ||
			idx_rel->rd_rel->relam != BTREE_AM_OID ||
			!idx_form->indisvalid ||
			!idx_form->indisready ||
			!idx_form->indislive ||
			idx_pred != NIL)
		{
			continue;
		}

		nkeys = idx_form->indnkeyatts;
		if (nkeys <= 0 || nkeys > INDEX_MAX_KEYS)
		{
			continue;
		}

		for (k = 0; k < nkeys; k++)
		{
			AttrNumber	attno = idx_form->indkey.values[k];
			bool		is_const_eq;
			uint8		partners;

			if (attno <= 0)
			{
				all_covered_by_join_or_const = false;
				break;
			}
			is_const_eq = pg_yaap_has_att(rp->eq_const_atts, rp->num_eq_const, attno);
			if (k == eq_const_prefix && is_const_eq)
			{
				eq_const_prefix++;
			}
			else if (k == eq_const_prefix && !has_bounded_next &&
					 pg_yaap_has_att(rp->lower_const_atts, rp->num_lower_const, attno) &&
					 pg_yaap_has_att(rp->upper_const_atts, rp->num_upper_const, attno))
			{
				has_bounded_next = true;
			}

			if (!is_const_eq)
			{
				partners = pg_yaap_join_att_partners(rp, attno);
				if (partners != 0)
					join_key_partners[num_join_keys++] = partners;
				else
					all_covered_by_join_or_const = false;
			}
		}

		if ((idx_form->indisunique && eq_const_prefix == nkeys) ||
			eq_const_prefix >= 3 ||
			(eq_const_prefix >= 2 && (has_bounded_next || eq_const_prefix == nkeys)))
		{
			out_sum->selective_driving = true;
		}

		if (idx_form->indisunique && all_covered_by_join_or_const && num_join_keys > 0)
			pg_yaap_record_unique_req_masks(out_sum, join_key_partners, num_join_keys, 0, 0);

	}
}

/*
 * Detect selective indexed OLTP queries on large tables (e.g. TPC-C Delivery,
 * Payment/OrderStatus customer-by-name, StockLevel) that have a flat 1..4-table
 * shape with an aggregate, ORDER BY, or inner join, where PostgreSQL's B-tree
 * index scan + nested-loop unique lookups touch only tens of rows while YAAP's
 * full-table SeqScan would scan millions of rows.
 */
static bool
pg_yaap_is_selective_indexed_oltp_query(const Query *parse)
{
	YaapOltpRelPreds rels[YAAP_OLTP_MAX_JOIN_RELS];
	YaapOltpRelIndexSummary sums[YAAP_OLTP_MAX_JOIN_RELS];
	int			nrels = 0;
	const Node *join_quals[YAAP_OLTP_MAX_JOIN_RELS];
	int			num_join_quals = 0;
	ListCell   *lc;
	int			i;
	bool		any_large = false;
	uint8		all_mask;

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
											 join_quals,
											 &num_join_quals))
			return false;
	}

	if (nrels < 1 || nrels > YAAP_OLTP_MAX_JOIN_RELS)
		return false;

	pg_yaap_collect_oltp_quals(parse->jointree->quals, rels, nrels);
	for (i = 0; i < num_join_quals; i++)
		pg_yaap_collect_oltp_quals(join_quals[i], rels, nrels);

	if (nrels == 1)
	{
		if (rels[0].num_eq_const == 0)
			return false;
		pg_yaap_inspect_rel_indexes(&rels[0], &sums[0]);
		return sums[0].is_large && sums[0].selective_driving;
	}

	/*
	 * 2..4-table inner join: require at least one large table, and at least
	 * one selective driving relation from which all remaining relations are
	 * topologically reachable via step-by-step unique B-tree index lookups.
	 */
	for (i = 0; i < nrels; i++)
	{
		if (rels[i].num_eq_join == 0)
			return false;
		pg_yaap_inspect_rel_indexes(&rels[i], &sums[i]);
		if (sums[i].is_large)
			any_large = true;
	}
	if (!any_large)
		return false;

	all_mask = (uint8) ((1u << nrels) - 1u);
	for (i = 0; i < nrels; i++)
	{
		uint8		resolved;
		bool		progressed = true;

		if (!sums[i].selective_driving)
			continue;
		resolved = (uint8) (1u << i);
		while (progressed && resolved != all_mask)
		{
			int			j;

			progressed = false;
			for (j = 0; j < nrels; j++)
			{
				int			m;

				if ((resolved & (1u << j)) != 0)
					continue;
				if (sums[j].selective_driving)
				{
					/* Another table independently selective on constants alone
					 * (still required to have num_eq_join > 0 above). */
					for (m = 0; m < rels[j].num_eq_join; m++)
					{
						if ((rels[j].eq_join_partners[m] & resolved) != 0)
						{
							resolved |= (uint8) (1u << j);
							progressed = true;
							break;
						}
					}
					if ((resolved & (1u << j)) != 0)
						continue;
				}
				for (m = 0; m < sums[j].num_unique_reqs; m++)
				{
					uint8		req = sums[j].unique_req_masks[m];

					if (req != 0 && (req & resolved) == req)
					{
						resolved |= (uint8) (1u << j);
						progressed = true;
						break;
					}
				}
			}
		}
		if (resolved == all_mask)
			return true;
	}
	return false;
}

static bool
pg_yaap_user_rels_below_min_pages(const YaapQueryTreeProfile *profile)
{
	int64		total_pages = 0;
	int			i;

	if (pg_yaap_auto_routing_min_pages <= 0 ||
		profile == NULL ||
		profile->num_unique_user_relids <= 0 ||
		profile->user_relids_overflow ||
		profile->other_from_refs > 0)
		return false;

	for (i = 0; i < profile->num_unique_user_relids; i++)
	{
		auto		rel_guard = yaap::postgres::ScopedRelation::OpenTable(
			profile->user_relids[i], AccessShareLock);
		Relation	rel = rel_guard.get();
		char		relkind = rel->rd_rel->relkind;
		bool		has_subclass = rel->rd_rel->relhassubclass;
		int64		pages = (int64) Max(rel->rd_rel->relpages, 0);

		if ((relkind != RELKIND_RELATION && relkind != RELKIND_MATVIEW) ||
			has_subclass)
		{
			return false;
		}
		if (RELKIND_HAS_STORAGE(relkind))
		{
			BlockNumber phys_blocks = yaap::postgres::InvokePgKernelCall([&]() {
				return RelationGetNumberOfBlocks(rel);
			});

			if ((int64) phys_blocks > pages)
				pages = (int64) phys_blocks;
		}
		rel_guard.Close();

		total_pages += pages;
		if (total_pages >= (int64) pg_yaap_auto_routing_min_pages)
			return false;
	}
	return total_pages < (int64) pg_yaap_auto_routing_min_pages;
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
			(void) pg_yaap_profile_query_tree_walker((Node *) unconstify(Query *, parse), &profile);
		});
	}

	if (profile.has_pg_only_feature)
	{
		if (pg_yaap_trace_hooks)
			yaap::postgres::InvokePgKernelCall([]() {
				elog(LOG,
					 "pg_yaap: routing_mode=auto bypassed query with PostgreSQL-only feature");
			});
		return false;
	}

	/* Table-free queries and pure system-catalog queries stay on PostgreSQL. */
	if (profile.user_rel_refs == 0)
	{
		if (pg_yaap_trace_hooks)
		{
			const int cat_rels = profile.catalog_rel_refs;
			const int other_refs = profile.other_from_refs;
			yaap::postgres::InvokePgKernelCall([cat_rels, other_refs]() {
				elog(LOG,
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
		if (pg_yaap_trace_hooks)
			yaap::postgres::InvokePgKernelCall([]() {
				elog(LOG,
					 "pg_yaap: routing_mode=auto bypassed single-table non-OLAP query to PostgreSQL");
			});
		return false;
	}

	if (pg_yaap_is_selective_indexed_oltp_query(parse))
	{
		if (pg_yaap_trace_hooks)
			yaap::postgres::InvokePgKernelCall([]() {
				elog(LOG,
					 "pg_yaap: routing_mode=auto bypassed selective indexed OLTP query to PostgreSQL");
			});
		return false;
	}

	if (pg_yaap_user_rels_below_min_pages(&profile))
	{
		if (pg_yaap_trace_hooks)
		{
			const int min_pages = pg_yaap_auto_routing_min_pages;
			yaap::postgres::InvokePgKernelCall([min_pages]() {
				elog(LOG,
					 "pg_yaap: routing_mode=auto bypassed small-table query below auto_routing_min_pages (%d)",
					 min_pages);
			});
		}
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

