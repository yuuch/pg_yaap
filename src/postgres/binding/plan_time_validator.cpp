extern "C" {
#include "postgres.h"
#include "catalog/pg_attribute.h"
#include "nodes/makefuncs.h"
#include "nodes/nodeFuncs.h"
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"
#include "nodes/primnodes.h"
#include "optimizer/optimizer.h"
#include "parser/parsetree.h"
#include "utils/elog.h"
#include "utils/memutils.h"
#include "utils/resowner.h"
#include "utils/syscache.h"
}

#include <cstring>

#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/compat/pg_planner_sandbox.hpp"
#include "postgres/binding/plan_time_validator.h"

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
	Query	   *current_query;
	Bitmapset  *current_from_rtes;
	int			query_level;	/* 1 = top-level query */
	bool		unplanned_subquery;
	bool		enclosing_singleton_const_false;
	bool		inherit_singleton_const_false;
	bool		enclosing_multi_rel_dummy_from;
	bool		inherit_multi_rel_dummy_from;
	bool		eval_const_error;
	bool		capture_rethrow;
	ErrorData  *rethrow_edata;
} YaapPermissionFlattenContext;

static Node *
pg_yaap_prune_const_false_quals(Node *qual)
{
	if (qual == NULL)
		return NULL;
	if (IsA(qual, Const))
	{
		const Const *c = (const Const *) qual;

		if (c->constisnull || (c->consttype == BOOLOID && !DatumGetBool(c->constvalue)))
			return (Node *) makeBoolConst(false, false);
		return qual;
	}
	if (IsA(qual, List))
	{
		List	   *qlist = (List *) qual;
		List	   *new_list = NIL;
		bool		saw_const_false = false;
		ListCell   *lc;

		foreach(lc, qlist)
		{
			Node	   *sub = pg_yaap_prune_const_false_quals((Node *) lfirst(lc));

			if (sub != NULL && IsA(sub, Const))
			{
				const Const *sc = (const Const *) sub;

				if (sc->constisnull || (sc->consttype == BOOLOID && !DatumGetBool(sc->constvalue)))
					saw_const_false = true;
			}
			new_list = lappend(new_list, sub);
		}
		if (saw_const_false && !contain_volatile_functions((Node *) new_list))
			return (Node *) list_make1(makeBoolConst(false, false));
		return (Node *) new_list;
	}
	if (IsA(qual, BoolExpr))
	{
		BoolExpr   *be = (BoolExpr *) qual;

		if (be->boolop == AND_EXPR)
		{
			List	   *new_args = NIL;
			bool		saw_const_false = false;
			ListCell   *lc;

			foreach(lc, be->args)
			{
				Node	   *sub = pg_yaap_prune_const_false_quals((Node *) lfirst(lc));

				if (sub != NULL && IsA(sub, Const))
				{
					const Const *sc = (const Const *) sub;

					if (sc->constisnull || (sc->consttype == BOOLOID && !DatumGetBool(sc->constvalue)))
						saw_const_false = true;
				}
				new_args = lappend(new_args, sub);
			}
			be->args = new_args;
			if (saw_const_false && !contain_volatile_functions((Node *) be))
				return (Node *) makeBoolConst(false, false);
		}
	}
	return qual;
}

static void
pg_yaap_collect_nonnullable_rtindexes(Node *jtnode, Bitmapset **out)
{
	if (jtnode == NULL)
		return;
	if (IsA(jtnode, RangeTblRef))
	{
		*out = bms_add_member(*out, ((RangeTblRef *) jtnode)->rtindex);
		return;
	}
	if (IsA(jtnode, FromExpr))
	{
		FromExpr   *fe = (FromExpr *) jtnode;
		ListCell   *lc;

		foreach(lc, fe->fromlist)
			pg_yaap_collect_nonnullable_rtindexes((Node *) lfirst(lc), out);
		return;
	}
	if (IsA(jtnode, JoinExpr))
	{
		JoinExpr   *je = (JoinExpr *) jtnode;

		switch (je->jointype)
		{
			case JOIN_INNER:
				pg_yaap_collect_nonnullable_rtindexes(je->larg, out);
				pg_yaap_collect_nonnullable_rtindexes(je->rarg, out);
				break;
			case JOIN_LEFT:
			case JOIN_SEMI:
			case JOIN_ANTI:
				pg_yaap_collect_nonnullable_rtindexes(je->larg, out);
				break;
			case JOIN_RIGHT:
				pg_yaap_collect_nonnullable_rtindexes(je->rarg, out);
				break;
			default:
				break;
		}
	}
}

static void
pg_yaap_collect_all_jointree_rtindexes(const Node *jtnode, Bitmapset **out)
{
	if (jtnode == NULL)
		return;
	if (IsA(jtnode, RangeTblRef))
	{
		*out = bms_add_member(*out, ((const RangeTblRef *) jtnode)->rtindex);
		return;
	}
	if (IsA(jtnode, FromExpr))
	{
		const FromExpr *fe = (const FromExpr *) jtnode;
		ListCell   *lc;

		foreach(lc, fe->fromlist)
			pg_yaap_collect_all_jointree_rtindexes((const Node *) lfirst(lc), out);
		return;
	}
	if (IsA(jtnode, JoinExpr))
	{
		const JoinExpr *je = (const JoinExpr *) jtnode;

		pg_yaap_collect_all_jointree_rtindexes(je->larg, out);
		pg_yaap_collect_all_jointree_rtindexes(je->rarg, out);
	}
}

static bool
pg_yaap_rte_is_in_from(const Query *q,
					   const Bitmapset *from_rtes,
					   const RangeTblEntry *target_rte)
{
	ListCell   *lc;
	int			rti = 1;

	if (q == NULL || target_rte == NULL || bms_is_empty(from_rtes))
		return false;
	foreach(lc, q->rtable)
	{
		if ((const RangeTblEntry *) lfirst(lc) == target_rte)
			return bms_is_member(rti, from_rtes);
		rti++;
	}
	return false;
}

static bool
pg_yaap_is_simple_pullup_subquery(const Query *subq)
{
	if (subq == NULL ||
		subq->commandType != CMD_SELECT ||
		subq->setOperations != NULL ||
		subq->hasAggs ||
		subq->hasWindowFuncs ||
		subq->hasTargetSRFs ||
		subq->hasModifyingCTE ||
		subq->hasForUpdate ||
		subq->rowMarks != NIL ||
		subq->groupClause != NIL ||
		subq->groupingSets != NIL ||
		subq->havingQual != NULL ||
		subq->windowClause != NIL ||
		subq->distinctClause != NIL ||
		subq->limitOffset != NULL ||
		subq->limitCount != NULL ||
		subq->cteList != NIL ||
		subq->hasGroupRTE)
		return false;
	if ((subq->jointree == NULL || subq->jointree->fromlist == NIL) &&
		contain_volatile_functions((Node *) subq->targetList))
		return false;
	return true;
}

static const CommonTableExpr *
pg_yaap_lookup_inlined_level0_cte(const Query *q, const RangeTblEntry *rte)
{
	ListCell   *lc;

	if (q == NULL || rte == NULL ||
		rte->rtekind != RTE_CTE ||
		rte->ctelevelsup != 0 ||
		rte->self_reference ||
		rte->ctename == NULL)
		return NULL;
	foreach(lc, q->cteList)
	{
		const CommonTableExpr *cte = lfirst_node(CommonTableExpr, lc);

		if (cte != NULL &&
			!cte->cterecursive &&
			cte->ctematerialized != CTEMaterializeAlways &&
			cte->cterefcount == 1 &&
			cte->ctename != NULL &&
			strcmp(cte->ctename, rte->ctename) == 0 &&
			cte->ctequery != NULL &&
			IsA(cte->ctequery, Query))
			return cte;
	}
	return NULL;
}

static bool
pg_yaap_query_has_rte_subquery(const Query *q)
{
	ListCell   *lc;

	if (q == NULL)
		return false;
	foreach(lc, q->rtable)
	{
		const RangeTblEntry *rte = lfirst_node(RangeTblEntry, lc);

		if (rte != NULL && rte->rtekind == RTE_SUBQUERY && rte->subquery != NULL)
			return true;
	}
	return false;
}

static bool
pg_yaap_quals_have_const_false_or_null(const Node *qual)
{
	if (qual == NULL)
		return false;
	if (IsA(qual, Const))
	{
		const Const *c = (const Const *) qual;

		return c->constisnull ||
			   (c->consttype == BOOLOID && !DatumGetBool(c->constvalue));
	}
	if (IsA(qual, List))
	{
		ListCell   *lc;

		foreach(lc, (const List *) qual)
		{
			if (pg_yaap_quals_have_const_false_or_null((const Node *) lfirst(lc)))
				return true;
		}
		return false;
	}
	if (IsA(qual, BoolExpr))
	{
		const BoolExpr *be = (const BoolExpr *) qual;

		if (be->boolop == AND_EXPR)
		{
			ListCell   *lc;

			foreach(lc, be->args)
			{
				if (pg_yaap_quals_have_const_false_or_null((const Node *) lfirst(lc)))
					return true;
			}
		}
	}
	return false;
}

static int
pg_yaap_count_effective_from_rels(const Query *q, const Node *jtnode, int depth);

static bool
pg_yaap_rel_att_is_notnull(Oid relid, AttrNumber attno)
{
	HeapTuple	tp;
	bool		is_notnull = false;

	if (!OidIsValid(relid) || attno <= 0)
		return false;
	tp = SearchSysCache2(ATTNUM, ObjectIdGetDatum(relid), Int16GetDatum(attno));
	if (HeapTupleIsValid(tp))
	{
		Form_pg_attribute att = (Form_pg_attribute) GETSTRUCT(tp);

		is_notnull = (!att->attisdropped && att->attnotnull);
		ReleaseSysCache(tp);
	}
	return is_notnull;
}

static bool
pg_yaap_var_is_nonnullable_notnull(const Query *q,
								   const Var *v,
								   const Bitmapset *nonnullable_rtes,
								   int depth)
{
	const RangeTblEntry *rte;
	const Query *subq = NULL;

	if (q == NULL || v == NULL || depth > 8 ||
		v->varlevelsup != 0 ||
		v->varattno <= 0 ||
		!bms_is_empty(v->varnullingrels) ||
		!bms_is_member(v->varno, nonnullable_rtes) ||
		v->varno <= 0 ||
		v->varno > list_length(q->rtable))
		return false;
	rte = rt_fetch(v->varno, q->rtable);
	if (rte == NULL)
		return false;
	if (rte->rtekind == RTE_RELATION)
		return pg_yaap_rel_att_is_notnull(rte->relid, v->varattno);
	if (rte->rtekind == RTE_SUBQUERY &&
		!rte->security_barrier &&
		pg_yaap_is_simple_pullup_subquery(rte->subquery))
	{
		subq = rte->subquery;
	}
	else if (rte->rtekind == RTE_CTE)
	{
		const CommonTableExpr *cte = pg_yaap_lookup_inlined_level0_cte(q, rte);

		if (cte != NULL &&
			pg_yaap_is_simple_pullup_subquery((const Query *) cte->ctequery))
			subq = (const Query *) cte->ctequery;
	}
	if (subq != NULL &&
		subq->jointree != NULL &&
		v->varattno <= list_length(subq->targetList))
	{
		const TargetEntry *tle = list_nth_node(TargetEntry,
											   subq->targetList,
											   v->varattno - 1);

		if (tle != NULL && tle->expr != NULL)
		{
			const Node *expr = (const Node *) tle->expr;

			while (expr != NULL && IsA(expr, RelabelType))
				expr = (const Node *) ((const RelabelType *) expr)->arg;
			if (expr != NULL && IsA(expr, Var))
			{
				Bitmapset  *sub_nonnullable = NULL;
				bool		ok;

				pg_yaap_collect_nonnullable_rtindexes(
					(Node *) subq->jointree, &sub_nonnullable);
				ok = pg_yaap_var_is_nonnullable_notnull(
					subq, (const Var *) expr, sub_nonnullable, depth + 1);
				if (sub_nonnullable != NULL)
					bms_free(sub_nonnullable);
				return ok;
			}
		}
	}
	return false;
}

static bool
pg_yaap_quals_have_notnull_is_null(const Query *q,
								   const Node *qual,
								   const Bitmapset *nonnullable_rtes,
								   int depth)
{
	if (qual == NULL)
		return false;
	if (IsA(qual, NullTest))
	{
		const NullTest *nt = (const NullTest *) qual;
		const Node *arg;

		if (nt->nulltesttype != IS_NULL || nt->argisrow || nt->arg == NULL)
			return false;
		arg = (const Node *) nt->arg;
		while (arg != NULL && IsA(arg, RelabelType))
			arg = (const Node *) ((const RelabelType *) arg)->arg;
		if (arg != NULL && IsA(arg, Var))
			return pg_yaap_var_is_nonnullable_notnull(
				q, (const Var *) arg, nonnullable_rtes, depth);
		return false;
	}
	if (IsA(qual, List))
	{
		ListCell   *lc;

		foreach(lc, (const List *) qual)
		{
			if (pg_yaap_quals_have_notnull_is_null(
					q, (const Node *) lfirst(lc), nonnullable_rtes, depth))
				return true;
		}
		return false;
	}
	if (IsA(qual, BoolExpr))
	{
		const BoolExpr *be = (const BoolExpr *) qual;

		if (be->boolop == AND_EXPR)
		{
			ListCell   *lc;

			foreach(lc, be->args)
			{
				if (pg_yaap_quals_have_notnull_is_null(
						q, (const Node *) lfirst(lc), nonnullable_rtes, depth))
					return true;
			}
		}
	}
	return false;
}

static bool
pg_yaap_nonnullable_spine_has_base_dummy_rel(const Query *q,
											 const Node *jtnode,
											 const Bitmapset *nonnullable_rtes,
											 int depth)
{
	if (q == NULL || jtnode == NULL || depth > 16)
		return false;
	if (IsA(jtnode, RangeTblRef))
	{
		Index		rti = ((const RangeTblRef *) jtnode)->rtindex;
		const Query *subq = NULL;

		if (!bms_is_member(rti, nonnullable_rtes) ||
			rti <= 0 || rti > (Index) list_length(q->rtable))
			return false;
		const RangeTblEntry *rte = rt_fetch(rti, q->rtable);

		if (rte != NULL && rte->rtekind == RTE_SUBQUERY &&
			!rte->security_barrier &&
			pg_yaap_is_simple_pullup_subquery(rte->subquery))
		{
			subq = rte->subquery;
		}
		else if (rte != NULL && rte->rtekind == RTE_CTE)
		{
			const CommonTableExpr *cte = pg_yaap_lookup_inlined_level0_cte(q, rte);

			if (cte != NULL &&
				pg_yaap_is_simple_pullup_subquery((const Query *) cte->ctequery))
				subq = (const Query *) cte->ctequery;
		}
		if (subq != NULL && subq->jointree != NULL)
		{
			Bitmapset  *sub_nonnullable = NULL;
			bool		dummy = false;

			if (pg_yaap_quals_have_const_false_or_null(subq->jointree->quals) &&
				pg_yaap_count_effective_from_rels(
					subq, (const Node *) subq->jointree, depth + 1) == 1)
				return true;
			pg_yaap_collect_nonnullable_rtindexes(
				(Node *) subq->jointree, &sub_nonnullable);
			dummy = pg_yaap_nonnullable_spine_has_base_dummy_rel(
				subq, (const Node *) subq->jointree, sub_nonnullable, depth + 1);
			if (sub_nonnullable != NULL)
				bms_free(sub_nonnullable);
			return dummy;
		}
		return false;
	}
	if (IsA(jtnode, FromExpr))
	{
		const FromExpr *fe = (const FromExpr *) jtnode;
		ListCell   *lc;

		if (pg_yaap_quals_have_notnull_is_null(q, fe->quals, nonnullable_rtes, depth))
			return true;
		foreach(lc, fe->fromlist)
		{
			if (pg_yaap_nonnullable_spine_has_base_dummy_rel(
					q, (const Node *) lfirst(lc), nonnullable_rtes, depth + 1))
				return true;
		}
		return false;
	}
	if (IsA(jtnode, JoinExpr))
	{
		const JoinExpr *je = (const JoinExpr *) jtnode;

		switch (je->jointype)
		{
			case JOIN_INNER:
				if (pg_yaap_quals_have_notnull_is_null(q, je->quals, nonnullable_rtes, depth))
					return true;
				return pg_yaap_nonnullable_spine_has_base_dummy_rel(
						   q, je->larg, nonnullable_rtes, depth + 1) ||
					   pg_yaap_nonnullable_spine_has_base_dummy_rel(
						   q, je->rarg, nonnullable_rtes, depth + 1);
			case JOIN_LEFT:
			case JOIN_SEMI:
			case JOIN_ANTI:
				return pg_yaap_nonnullable_spine_has_base_dummy_rel(
					q, je->larg, nonnullable_rtes, depth + 1);
			case JOIN_RIGHT:
				return pg_yaap_nonnullable_spine_has_base_dummy_rel(
					q, je->rarg, nonnullable_rtes, depth + 1);
			default:
				return false;
		}
	}
	return false;
}

static int
pg_yaap_count_effective_from_rels(const Query *q, const Node *jtnode, int depth)
{
	if (q == NULL || jtnode == NULL || depth > 16)
		return 0;
	if (IsA(jtnode, RangeTblRef))
	{
		Index		rti = ((const RangeTblRef *) jtnode)->rtindex;

		if (rti > 0 && rti <= (Index) list_length(q->rtable))
		{
			const RangeTblEntry *rte = rt_fetch(rti, q->rtable);

			if (rte != NULL && rte->rtekind == RTE_SUBQUERY &&
				!rte->security_barrier &&
				pg_yaap_is_simple_pullup_subquery(rte->subquery))
			{
				if (rte->subquery->jointree == NULL ||
					rte->subquery->jointree->fromlist == NIL)
					return 1;
				return pg_yaap_count_effective_from_rels(
					rte->subquery, (const Node *) rte->subquery->jointree, depth + 1);
			}
			if (rte != NULL && rte->rtekind == RTE_CTE)
			{
				const CommonTableExpr *cte = pg_yaap_lookup_inlined_level0_cte(q, rte);

				if (cte != NULL &&
					pg_yaap_is_simple_pullup_subquery((const Query *) cte->ctequery))
				{
					const Query *cq = (const Query *) cte->ctequery;

					if (cq->jointree == NULL || cq->jointree->fromlist == NIL)
						return 1;
					return pg_yaap_count_effective_from_rels(
						cq, (const Node *) cq->jointree, depth + 1);
				}
			}
		}
		return 1;
	}
	if (IsA(jtnode, FromExpr))
	{
		const FromExpr *fe = (const FromExpr *) jtnode;
		int			total = 0;
		ListCell   *lc;

		foreach(lc, fe->fromlist)
		{
			total += pg_yaap_count_effective_from_rels(
				q, (const Node *) lfirst(lc), depth + 1);
			if (total > 1)
				return 2;
		}
		return total;
	}
	if (IsA(jtnode, JoinExpr))
	{
		const JoinExpr *je = (const JoinExpr *) jtnode;
		int			total = pg_yaap_count_effective_from_rels(q, je->larg, depth + 1);

		if (total > 1)
			return 2;
		total += pg_yaap_count_effective_from_rels(q, je->rarg, depth + 1);
		return total > 1 ? 2 : total;
	}
	return 1;
}

static bool
pg_yaap_jointree_refs_level0_cte(const Query *q,
								 const Bitmapset *from_rtes,
								 const char *ctename)
{
	int			rti = -1;

	if (q == NULL || ctename == NULL || bms_is_empty(from_rtes))
		return false;
	while ((rti = bms_next_member(from_rtes, rti)) >= 0)
	{
		const RangeTblEntry *rte;

		if (rti <= 0 || rti > list_length(q->rtable))
			continue;
		rte = rt_fetch(rti, q->rtable);
		if (rte != NULL &&
			rte->rtekind == RTE_CTE &&
			rte->ctelevelsup == 0 &&
			!rte->self_reference &&
			rte->ctename != NULL &&
			strcmp(rte->ctename, ctename) == 0)
			return true;
	}
	return false;
}

typedef struct YaapInlineSubqConstCtx
{
	Query	   *query;
	Bitmapset  *pullup_rtes;
	int			sublevels_up;
} YaapInlineSubqConstCtx;

static Node *
pg_yaap_inline_subq_const_mutator(Node *node, void *context)
{
	YaapInlineSubqConstCtx *ictx = (YaapInlineSubqConstCtx *) context;

	if (node == NULL)
		return NULL;
	if (IsA(node, Var))
	{
		Var		   *v = (Var *) node;

		if (v->varlevelsup == (Index) ictx->sublevels_up &&
			v->varattno > 0 &&
			bms_is_empty(v->varnullingrels) &&
			bms_is_member(v->varno, ictx->pullup_rtes))
		{
			RangeTblEntry *rte = rt_fetch(v->varno, ictx->query->rtable);

			if (rte != NULL && rte->rtekind == RTE_SUBQUERY && rte->subquery != NULL &&
				v->varattno <= list_length(rte->subquery->targetList))
			{
				TargetEntry *tle = list_nth_node(TargetEntry,
												 rte->subquery->targetList,
												 v->varattno - 1);

				if (tle != NULL && tle->expr != NULL && IsA(tle->expr, Const))
					return static_cast<Node *>(copyObjectImpl(tle->expr));
			}
		}
		return static_cast<Node *>(copyObjectImpl(v));
	}
	if (IsA(node, Query))
	{
		Node	   *res;

		ictx->sublevels_up++;
		res = (Node *) query_tree_mutator((Query *) node,
										  pg_yaap_inline_subq_const_mutator,
										  context,
										  QTW_DONT_COPY_QUERY);
		ictx->sublevels_up--;
		return res;
	}
	return expression_tree_mutator(node, pg_yaap_inline_subq_const_mutator, context);
}

static void
pg_yaap_inline_pulled_up_subquery_consts(Query *q)
{
	Bitmapset  *nonnullable_rtes = NULL;
	Bitmapset  *pullup_rtes = NULL;
	int			rtindex = -1;

	if (q == NULL || q->jointree == NULL)
		return;
	pg_yaap_collect_nonnullable_rtindexes((Node *) q->jointree, &nonnullable_rtes);
	while ((rtindex = bms_next_member(nonnullable_rtes, rtindex)) >= 0)
	{
		RangeTblEntry *rte;

		if (rtindex <= 0 || rtindex > list_length(q->rtable))
			continue;
		rte = rt_fetch(rtindex, q->rtable);
		if (rte != NULL && rte->rtekind == RTE_SUBQUERY &&
			!rte->security_barrier &&
			pg_yaap_is_simple_pullup_subquery(rte->subquery))
		{
			pg_yaap_inline_pulled_up_subquery_consts(rte->subquery);
			rte->subquery->targetList = (List *) eval_const_expressions(
				NULL, (Node *) rte->subquery->targetList);
			pullup_rtes = bms_add_member(pullup_rtes, rtindex);
		}
	}
	if (!bms_is_empty(pullup_rtes))
	{
		YaapInlineSubqConstCtx ictx;

		ictx.query = q;
		ictx.pullup_rtes = pullup_rtes;
		ictx.sublevels_up = 0;
		q->targetList = (List *) pg_yaap_inline_subq_const_mutator((Node *) q->targetList, &ictx);
		q->jointree = (FromExpr *) pg_yaap_inline_subq_const_mutator((Node *) q->jointree, &ictx);
		if (q->havingQual != NULL)
			q->havingQual = pg_yaap_inline_subq_const_mutator(q->havingQual, &ictx);
		if (q->limitOffset != NULL)
			q->limitOffset = pg_yaap_inline_subq_const_mutator(q->limitOffset, &ictx);
		if (q->limitCount != NULL)
			q->limitCount = pg_yaap_inline_subq_const_mutator(q->limitCount, &ictx);
	}
}

static void
pg_yaap_eval_const_jointree_quals(Node *jtnode)
{
	if (jtnode == NULL)
		return;
	if (IsA(jtnode, FromExpr))
	{
		FromExpr   *fe = (FromExpr *) jtnode;
		ListCell   *lc;

		if (fe->quals != NULL)
			fe->quals = eval_const_expressions(NULL, fe->quals);
		foreach(lc, fe->fromlist)
			pg_yaap_eval_const_jointree_quals((Node *) lfirst(lc));
	}
	else if (IsA(jtnode, JoinExpr))
	{
		JoinExpr   *je = (JoinExpr *) jtnode;

		if (je->quals != NULL)
			je->quals = eval_const_expressions(NULL, je->quals);
		pg_yaap_eval_const_jointree_quals(je->larg);
		pg_yaap_eval_const_jointree_quals(je->rarg);
	}
}

static void
pg_yaap_prune_jointree_const_false_quals(Node *jtnode)
{
	if (jtnode == NULL)
		return;
	if (IsA(jtnode, FromExpr))
	{
		FromExpr   *fe = (FromExpr *) jtnode;
		ListCell   *lc;

		fe->quals = pg_yaap_prune_const_false_quals(fe->quals);
		foreach(lc, fe->fromlist)
			pg_yaap_prune_jointree_const_false_quals((Node *) lfirst(lc));
	}
	else if (IsA(jtnode, JoinExpr))
	{
		JoinExpr   *je = (JoinExpr *) jtnode;

		je->quals = pg_yaap_prune_const_false_quals(je->quals);
		pg_yaap_prune_jointree_const_false_quals(je->larg);
		pg_yaap_prune_jointree_const_false_quals(je->rarg);
	}
}

static bool
pg_yaap_flatten_permissions_walker(Node *node, void *context)
{
	YaapPermissionFlattenContext *ctx = (YaapPermissionFlattenContext *) context;

	if (node == NULL)
		return false;
	if (IsA(node, Query))
	{
		Query	   *query = (Query *) node;
		Query	   * volatile walk_query = query;
		List	   * volatile saved_rteperminfos = ctx->current_rteperminfos;
		Query	   * volatile saved_query = ctx->current_query;
		Bitmapset  * volatile saved_from_rtes = ctx->current_from_rtes;
		Bitmapset  * volatile this_from_rtes = NULL;
		volatile int saved_level = ctx->query_level;
		volatile bool saved_enclosing_false = ctx->enclosing_singleton_const_false;
		volatile bool saved_inherit_false = ctx->inherit_singleton_const_false;
		volatile bool saved_enclosing_multi_dummy = ctx->enclosing_multi_rel_dummy_from;
		volatile bool saved_inherit_multi_dummy = ctx->inherit_multi_rel_dummy_from;
		const bool	inherited_singleton_false = saved_inherit_false;
		const bool	inherited_multi_rel_dummy = saved_inherit_multi_dummy;
		volatile bool this_singleton_const_false = false;
		volatile bool this_multi_rel_dummy_from = false;
		MemoryContext volatile tmp_cxt = NULL;
		volatile bool stop = false;

		ctx->inherit_singleton_const_false = false;
		ctx->inherit_multi_rel_dummy_from = false;

		/*
		 * Match PostgreSQL's planner order (preprocess_expression ->
		 * eval_const_expressions + const_qual_eval before SS_process_sublinks,
		 * followed by set_base_rel_sizes -> restriction_is_always_false):
		 *  - At any planned query level, dead SubLinks inside strict-NULL
		 *    calls, dead CASE/boolean branches, or const-false/NULL top-level
		 *    AND quals are pruned before flattening rangetable/permInfos.
		 *  - Conversely, when a query's FromExpr reduces to a single relation
		 *    and has a top-level constant-FALSE/NULL qual, PostgreSQL's
		 *    set_rel_size marks that sole relation dummy before calling
		 *    set_subquery_pathlist, so an unpulled RTE_SUBQUERY (or inlined
		 *    single-ref unpulled CTE) is flattened unplanned without running
		 *    eval_const_expressions inside its body.
		 */
		if (!ctx->unplanned_subquery &&
			(query->hasSubLinks ||
			 ctx->rtable == NULL ||
			 query->cteList != NIL ||
			 pg_yaap_query_has_rte_subquery(query)))
		{
			Query *qcopy = NULL;
			ErrorData *rethrow_edata = NULL;
			MemoryContext kept_cxt = NULL;
			const bool ok = yaap::postgres::RunInPgPlannerSandbox(
				"yaap_perm_sublink_fold",
				[query, &qcopy](MemoryContext /*saved_mcxt*/) {
					qcopy = static_cast<Query *>(copyObjectImpl(query));
					pg_yaap_inline_pulled_up_subquery_consts(qcopy);
					qcopy->targetList = (List *) eval_const_expressions(NULL, (Node *) qcopy->targetList);
					if (qcopy->jointree != NULL)
					{
						pg_yaap_eval_const_jointree_quals((Node *) qcopy->jointree);
						pg_yaap_prune_jointree_const_false_quals((Node *) qcopy->jointree);
					}
					if (qcopy->havingQual != NULL)
					{
						qcopy->havingQual = eval_const_expressions(NULL, qcopy->havingQual);
						qcopy->havingQual = pg_yaap_prune_const_false_quals(qcopy->havingQual);
					}
					if (qcopy->limitOffset != NULL)
						qcopy->limitOffset = eval_const_expressions(NULL, qcopy->limitOffset);
					if (qcopy->limitCount != NULL)
						qcopy->limitCount = eval_const_expressions(NULL, qcopy->limitCount);
				},
				&rethrow_edata,
				&kept_cxt);
			if (!ok)
			{
				ctx->inherit_singleton_const_false = saved_inherit_false;
				ctx->inherit_multi_rel_dummy_from = saved_inherit_multi_dummy;
				if (rethrow_edata != NULL)
				{
					if (!ctx->capture_rethrow)
						yaap::postgres::ReThrowTopMemoryErrorData(rethrow_edata);
					ctx->rethrow_edata = rethrow_edata;
				}
				ctx->eval_const_error = true;
				return true;
			}
			tmp_cxt = kept_cxt;
			walk_query = qcopy;
		}

		if (walk_query->jointree != NULL)
		{
			Bitmapset  *local_from_rtes = NULL;

			pg_yaap_collect_all_jointree_rtindexes(
				(const Node *) walk_query->jointree, &local_from_rtes);
			this_from_rtes = local_from_rtes;
		}

		if (!ctx->unplanned_subquery &&
			walk_query->setOperations == NULL &&
			walk_query->jointree != NULL)
		{
			const int eff_from_rels = pg_yaap_count_effective_from_rels(
				walk_query, (const Node *) walk_query->jointree, 0);

			if ((inherited_singleton_false ||
				 pg_yaap_quals_have_const_false_or_null(walk_query->jointree->quals)) &&
				eff_from_rels == 1)
			{
				this_singleton_const_false = true;
			}
			else if (ctx->rtable != NULL &&
					 ctx->permInfos != NULL &&
					 eff_from_rels >= 2)
			{
				if (inherited_multi_rel_dummy)
				{
					this_multi_rel_dummy_from = true;
				}
				else
				{
					Bitmapset  *nonnullable_rtes = NULL;

					pg_yaap_collect_nonnullable_rtindexes(
						(Node *) walk_query->jointree, &nonnullable_rtes);
					if (pg_yaap_nonnullable_spine_has_base_dummy_rel(
							walk_query, (const Node *) walk_query->jointree, nonnullable_rtes, 0))
						this_multi_rel_dummy_from = true;
					if (nonnullable_rtes != NULL)
						bms_free(nonnullable_rtes);
				}
			}
		}

		ctx->current_rteperminfos = walk_query->rteperminfos;
		ctx->current_query = walk_query;
		ctx->current_from_rtes = this_from_rtes;
		ctx->query_level++;
		ctx->enclosing_singleton_const_false = this_singleton_const_false;
		ctx->enclosing_multi_rel_dummy_from = this_multi_rel_dummy_from;
		PG_TRY();
		{
			stop = query_tree_walker(walk_query, pg_yaap_flatten_permissions_walker, context,
									 QTW_EXAMINE_RTES_BEFORE |
									 QTW_IGNORE_RT_SUBQUERIES |
									 QTW_IGNORE_CTE_SUBQUERIES);
			if (!stop && walk_query->cteList != NIL)
			{
				ListCell   *clc;

				foreach(clc, walk_query->cteList)
				{
					CommonTableExpr *cte = lfirst_node(CommonTableExpr, clc);
					volatile bool saved_unplanned = ctx->unplanned_subquery;
					volatile bool saved_cte_inherit = ctx->inherit_singleton_const_false;
					volatile bool saved_cte_multi_inherit = ctx->inherit_multi_rel_dummy_from;
					bool		cte_unplanned = false;
					bool		cte_inherit_false = false;
					bool		cte_inherit_multi_dummy = false;

					if (cte == NULL || cte->ctequery == NULL)
						continue;
					if ((this_singleton_const_false || this_multi_rel_dummy_from) &&
						!cte->cterecursive &&
						cte->ctematerialized != CTEMaterializeAlways &&
						cte->cterefcount == 1 &&
						IsA(cte->ctequery, Query) &&
						pg_yaap_jointree_refs_level0_cte(
							walk_query, this_from_rtes, cte->ctename))
					{
						if (this_multi_rel_dummy_from)
						{
							if (!pg_yaap_is_simple_pullup_subquery((const Query *) cte->ctequery))
								continue;
							cte_inherit_multi_dummy = true;
						}
						else if (!pg_yaap_is_simple_pullup_subquery((const Query *) cte->ctequery))
						{
							cte_unplanned = true;
						}
						else
						{
							cte_inherit_false = true;
						}
					}
					if (cte_unplanned)
						ctx->unplanned_subquery = true;
					ctx->inherit_singleton_const_false = cte_inherit_false;
					ctx->inherit_multi_rel_dummy_from = cte_inherit_multi_dummy;
					PG_TRY();
					{
						stop = pg_yaap_flatten_permissions_walker(cte->ctequery, context);
					}
					PG_CATCH();
					{
						ctx->unplanned_subquery = saved_unplanned;
						ctx->inherit_singleton_const_false = saved_cte_inherit;
						ctx->inherit_multi_rel_dummy_from = saved_cte_multi_inherit;
						PG_RE_THROW();
					}
					PG_END_TRY();
					ctx->unplanned_subquery = saved_unplanned;
					ctx->inherit_singleton_const_false = saved_cte_inherit;
					ctx->inherit_multi_rel_dummy_from = saved_cte_multi_inherit;
					if (stop)
						break;
				}
			}
		}
		PG_CATCH();
		{
			ctx->inherit_multi_rel_dummy_from = saved_inherit_multi_dummy;
			ctx->enclosing_multi_rel_dummy_from = saved_enclosing_multi_dummy;
			ctx->inherit_singleton_const_false = saved_inherit_false;
			ctx->enclosing_singleton_const_false = saved_enclosing_false;
			ctx->current_from_rtes = saved_from_rtes;
			ctx->current_query = saved_query;
			ctx->current_rteperminfos = saved_rteperminfos;
			ctx->query_level = saved_level;
			if (this_from_rtes != NULL)
				bms_free(this_from_rtes);
			if (tmp_cxt != NULL)
				MemoryContextDelete(tmp_cxt);
			PG_RE_THROW();
		}
		PG_END_TRY();
		ctx->inherit_multi_rel_dummy_from = saved_inherit_multi_dummy;
		ctx->enclosing_multi_rel_dummy_from = saved_enclosing_multi_dummy;
		ctx->inherit_singleton_const_false = saved_inherit_false;
		ctx->enclosing_singleton_const_false = saved_enclosing_false;
		ctx->current_from_rtes = saved_from_rtes;
		ctx->current_query = saved_query;
		ctx->current_rteperminfos = saved_rteperminfos;
		ctx->query_level = saved_level;
		if (this_from_rtes != NULL)
			bms_free(this_from_rtes);
		if (tmp_cxt != NULL)
			MemoryContextDelete(tmp_cxt);
		return stop;
	}
	if (IsA(node, RangeTblEntry))
	{
		RangeTblEntry *rte = (RangeTblEntry *) node;

		if (ctx->rtable != NULL &&
			ctx->permInfos != NULL &&
			ctx->query_level > 1 &&
			rte->perminfoindex > 0 &&
			rte->perminfoindex <= (Index) list_length(ctx->current_rteperminfos))
		{
			RTEPermissionInfo *perminfo = list_nth_node(RTEPermissionInfo,
														ctx->current_rteperminfos,
														rte->perminfoindex - 1);
			RangeTblEntry  *flat_rte = static_cast<RangeTblEntry *>(copyObjectImpl(rte));
			RTEPermissionInfo *flat_perminfo = static_cast<RTEPermissionInfo *>(copyObjectImpl(perminfo));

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
		if (rte->rtekind == RTE_SUBQUERY && rte->subquery != NULL)
		{
			volatile bool saved_unplanned = ctx->unplanned_subquery;
			volatile bool saved_subq_inherit = ctx->inherit_singleton_const_false;
			volatile bool saved_subq_multi_inherit = ctx->inherit_multi_rel_dummy_from;
			volatile bool stop = false;
			bool		subq_in_from = false;

			if (ctx->enclosing_singleton_const_false || ctx->enclosing_multi_rel_dummy_from)
				subq_in_from = pg_yaap_rte_is_in_from(
					ctx->current_query, ctx->current_from_rtes, rte);

			if (ctx->enclosing_multi_rel_dummy_from && subq_in_from)
			{
				if (rte->security_barrier ||
					!pg_yaap_is_simple_pullup_subquery(rte->subquery))
					return false;
				ctx->inherit_multi_rel_dummy_from = true;
			}
			else
			{
				ctx->inherit_multi_rel_dummy_from = false;
			}

			if (ctx->enclosing_singleton_const_false && subq_in_from)
			{
				if (rte->security_barrier ||
					!pg_yaap_is_simple_pullup_subquery(rte->subquery))
					ctx->unplanned_subquery = true;
				else
					ctx->inherit_singleton_const_false = true;
			}
			else
			{
				ctx->inherit_singleton_const_false = false;
			}
			PG_TRY();
			{
				stop = pg_yaap_flatten_permissions_walker(
					(Node *) rte->subquery, context);
			}
			PG_CATCH();
			{
				ctx->unplanned_subquery = saved_unplanned;
				ctx->inherit_singleton_const_false = saved_subq_inherit;
				ctx->inherit_multi_rel_dummy_from = saved_subq_multi_inherit;
				PG_RE_THROW();
			}
			PG_END_TRY();
			ctx->unplanned_subquery = saved_unplanned;
			ctx->inherit_singleton_const_false = saved_subq_inherit;
			ctx->inherit_multi_rel_dummy_from = saved_subq_multi_inherit;
			return stop;
		}
		return false;
	}
	if (IsA(node, SubLink))
	{
		SubLink	   *sublink = (SubLink *) node;
		volatile bool saved_enclosing_false = ctx->enclosing_singleton_const_false;
		volatile bool saved_sublink_inherit = ctx->inherit_singleton_const_false;
		volatile bool saved_enclosing_multi_dummy = ctx->enclosing_multi_rel_dummy_from;
		volatile bool saved_sublink_multi_inherit = ctx->inherit_multi_rel_dummy_from;
		volatile bool stop = false;

		ctx->enclosing_singleton_const_false = false;
		ctx->inherit_singleton_const_false = false;
		ctx->enclosing_multi_rel_dummy_from = false;
		ctx->inherit_multi_rel_dummy_from = false;
		PG_TRY();
		{
			if (sublink->testexpr != NULL &&
				pg_yaap_flatten_permissions_walker(sublink->testexpr, context))
				stop = true;
			else if (sublink->subselect != NULL &&
					 pg_yaap_flatten_permissions_walker(sublink->subselect, context))
				stop = true;
		}
		PG_CATCH();
		{
			ctx->enclosing_singleton_const_false = saved_enclosing_false;
			ctx->inherit_singleton_const_false = saved_sublink_inherit;
			ctx->enclosing_multi_rel_dummy_from = saved_enclosing_multi_dummy;
			ctx->inherit_multi_rel_dummy_from = saved_sublink_multi_inherit;
			PG_RE_THROW();
		}
		PG_END_TRY();
		ctx->enclosing_singleton_const_false = saved_enclosing_false;
		ctx->inherit_singleton_const_false = saved_sublink_inherit;
		ctx->enclosing_multi_rel_dummy_from = saved_enclosing_multi_dummy;
		ctx->inherit_multi_rel_dummy_from = saved_sublink_multi_inherit;
		return stop;
	}
	return expression_tree_walker(node, pg_yaap_flatten_permissions_walker, context);
}

extern "C" void
pg_yaap_flatten_subquery_permissions(Query *parse, PlannedStmt *result)
{
	YaapPermissionFlattenContext ctx;

	memset(&ctx, 0, sizeof(ctx));
	ctx.rtable = &result->rtable;
	ctx.permInfos = &result->permInfos;
	ctx.current_rteperminfos = NIL;
	pg_yaap_flatten_permissions_walker((Node *) parse, &ctx);
}

extern "C" bool
pg_yaap_verify_plan_time_const_eval(Query *parse, ErrorData **out_rethrow_edata)
{
	YaapPermissionFlattenContext ctx;

	if (out_rethrow_edata != NULL)
		*out_rethrow_edata = NULL;
	if (parse == NULL)
		return true;
	memset(&ctx, 0, sizeof(ctx));
	ctx.current_rteperminfos = NIL;
	ctx.capture_rethrow = (out_rethrow_edata != NULL);
	(void) pg_yaap_flatten_permissions_walker((Node *) parse, &ctx);
	if (ctx.rethrow_edata != NULL && out_rethrow_edata != NULL)
		*out_rethrow_edata = ctx.rethrow_edata;
	return !ctx.eval_const_error;
}

