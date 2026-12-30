#ifndef PG_YAAP_ADAPTER_POSTGRES_COMPAT_H
#define PG_YAAP_ADAPTER_POSTGRES_COMPAT_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#if PG_VERSION_NUM >= 160000
#include "nodes/miscnodes.h"
#include "varatt.h"
#endif
#if PG_VERSION_NUM >= 180000
#include "rewrite/rewriteHandler.h"
#endif
#if PG_VERSION_NUM >= 190000
#include "access/table.h"
#include "nodes/makefuncs.h"
#include "nodes/nodeFuncs.h"
#include "parser/parsetree.h"
#include "utils/rel.h"
#endif
#include "catalog/pg_collation_d.h"
#include "fmgr.h"
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"
#include "nodes/primnodes.h"
#include "optimizer/optimizer.h"
#include "optimizer/planner.h"
#include "storage/lwlock.h"
#include "utils/lsyscache.h"
#include "utils/pg_locale.h"
#include "utils/relcache.h"
#include "utils/syscache.h"
#include "utils/typcache.h"
#include "postgres/compat/pg_dsm_compat.h"

#if PG_VERSION_NUM < 150000
#error "pg_yaap requires PostgreSQL 15 or newer"
#endif

#if PG_VERSION_NUM >= 190000
static inline Datum
Int8GetDatum(int8 X)
{
	return (Datum) X;
}
#endif

#if PG_VERSION_NUM >= 190000
static inline SysCacheIdentifier
pg_yaap_compat_syscache_id(int cache_id)
{
	return (SysCacheIdentifier) cache_id;
}
#else
static inline int
pg_yaap_compat_syscache_id(int cache_id)
{
	return cache_id;
}
#endif

static inline bool
pg_yaap_compat_domain_has_constraints(Oid type_id)
{
#if PG_VERSION_NUM >= 190000
	return DomainHasConstraints(type_id, NULL);
#else
	return DomainHasConstraints(type_id);
#endif
}

static inline bool
pg_yaap_compat_windowfunc_has_ignore_nulls(const WindowFunc *wfunc)
{
#if PG_VERSION_NUM >= 190000
	return wfunc != NULL &&
		(wfunc->ignore_nulls == IGNORE_NULLS ||
		 wfunc->ignore_nulls == PARSER_IGNORE_NULLS);
#else
	(void) wfunc;
	return false;
#endif
}

#if PG_VERSION_NUM >= 190000
#define PG_YAAP_NODE_INSTRUMENTATION NodeInstrumentation
#define PG_YAAP_QUERY_INSTR_START(qd) \
	do { \
		if ((qd)->query_instr != NULL) \
			InstrStart((qd)->query_instr); \
	} while (0)
#define PG_YAAP_QUERY_INSTR_STOP(qd, ntuples) \
	do { \
		(void) (ntuples); \
		if ((qd)->query_instr != NULL) \
			InstrStop((qd)->query_instr); \
	} while (0)
#else
#define PG_YAAP_NODE_INSTRUMENTATION Instrumentation
#define PG_YAAP_QUERY_INSTR_START(qd) \
	do { \
		if ((qd)->totaltime != NULL) \
			InstrStartNode((qd)->totaltime); \
	} while (0)
#define PG_YAAP_QUERY_INSTR_STOP(qd, ntuples) \
	do { \
		if ((qd)->totaltime != NULL) \
			InstrStopNode((qd)->totaltime, (ntuples)); \
	} while (0)
#endif

static inline int
pg_yaap_compat_new_tranche_id(const char *name)
{
#if PG_VERSION_NUM >= 190000
	return LWLockNewTrancheId(name);
#else
	int tranche_id = LWLockNewTrancheId();

	LWLockRegisterTranche(tranche_id, name);
	return tranche_id;
#endif
}

#if PG_VERSION_NUM >= 190000
#define PG_YAAP_PLANNER_HOOK_PARAMS \
	Query *parse, const char *query_string, int cursorOptions, \
	ParamListInfo boundParams, ExplainState *es
#define PG_YAAP_PLANNER_HOOK_UNUSED() ((void) es)
#define PG_YAAP_CALL_PLANNER(fn, parse, qs, opts, params) \
	(fn)((parse), (qs), (opts), (params), es)
#else
#define PG_YAAP_PLANNER_HOOK_PARAMS \
	Query *parse, const char *query_string, int cursorOptions, \
	ParamListInfo boundParams
#define PG_YAAP_PLANNER_HOOK_UNUSED() ((void) 0)
#define PG_YAAP_CALL_PLANNER(fn, parse, qs, opts, params) \
	(fn)((parse), (qs), (opts), (params))
#endif

static inline void
pg_yaap_compat_init_runtime_dsa_tranche(void *ptr)
{
	int *tranche_id = (int *) ptr;

#if PG_VERSION_NUM >= 190000
	*tranche_id = LWLockNewTrancheId("pg_yaap_runtime_dsa");
#else
	*tranche_id = LWLockNewTrancheId();
#endif
}

static inline int
pg_yaap_compat_runtime_dsa_tranche_id(void)
{
	static int cached_tranche_id = 0;
	bool found;
	int *tranche_id;

	if (cached_tranche_id > 0)
		return cached_tranche_id;

	/* Without a cross-backend named DSM/shmem registry (PG 15-16 loaded
	 * without shared_preload_libraries), calling LWLockNewTrancheId() per
	 * backend would leak global LWLockCounter IDs. Reuse the built-in
	 * parallel query DSA tranche instead. */
	if (!pg_yaap_compat_has_shared_named_dsm_registry())
	{
		cached_tranche_id = LWTRANCHE_PARALLEL_QUERY_DSA;
		return cached_tranche_id;
	}

	tranche_id = (int *) pg_yaap_compat_get_named_dsm_segment(
		"pg_yaap_runtime_dsa_tranche_id",
		sizeof(int),
		pg_yaap_compat_init_runtime_dsa_tranche,
		&found);
	if (tranche_id != NULL)
	{
#if PG_VERSION_NUM < 190000
		LWLockRegisterTranche(*tranche_id, "pg_yaap_runtime_dsa");
#endif
		cached_tranche_id = *tranche_id;
	}
	else
	{
		cached_tranche_id = LWTRANCHE_PARALLEL_QUERY_DSA;
	}
	return cached_tranche_id;
}

static inline void
pg_yaap_compat_init_jit_shm_cache_tranche(void *ptr)
{
	int *tranche_id = (int *) ptr;

#if PG_VERSION_NUM >= 190000
	*tranche_id = LWLockNewTrancheId("pg_yaap_jit_obj_cache");
#else
	*tranche_id = LWLockNewTrancheId();
#endif
}

static inline int
pg_yaap_compat_jit_shm_cache_tranche_id(void)
{
	static int cached_tranche_id = 0;
	bool found;
	int *tranche_id;

	if (cached_tranche_id > 0)
		return cached_tranche_id;

	if (!pg_yaap_compat_has_shared_named_dsm_registry())
	{
		cached_tranche_id = LWTRANCHE_PARALLEL_QUERY_DSA;
		return cached_tranche_id;
	}

	tranche_id = (int *) pg_yaap_compat_get_named_dsm_segment(
		"pg_yaap_jit_obj_cache_tranche_id",
		sizeof(int),
		pg_yaap_compat_init_jit_shm_cache_tranche,
		&found);
	if (tranche_id != NULL)
	{
#if PG_VERSION_NUM < 190000
		LWLockRegisterTranche(*tranche_id, "pg_yaap_jit_obj_cache");
#endif
		cached_tranche_id = *tranche_id;
	}
	else
	{
		cached_tranche_id = LWTRANCHE_PARALLEL_QUERY_DSA;
	}
	return cached_tranche_id;
}

#if PG_VERSION_NUM >= 180000
#define PG_YAAP_EXECUTOR_RUN_HOOK_PARAMS \
	QueryDesc *queryDesc, ScanDirection direction, uint64 count
#define PG_YAAP_EXECUTOR_RUN_EXECUTE_ONCE true
#define PG_YAAP_CALL_EXECUTOR_RUN(fn, qd, dir, cnt, exec_once) \
	do { (void) (exec_once); (fn)((qd), (dir), (cnt)); } while (0)
#else
#define PG_YAAP_EXECUTOR_RUN_HOOK_PARAMS \
	QueryDesc *queryDesc, ScanDirection direction, uint64 count, bool execute_once
#define PG_YAAP_EXECUTOR_RUN_EXECUTE_ONCE execute_once
#define PG_YAAP_CALL_EXECUTOR_RUN(fn, qd, dir, cnt, exec_once) \
	(fn)((qd), (dir), (cnt), (exec_once))
#endif

static inline void
pg_yaap_compat_init_plannedstmt_fields(PlannedStmt *stmt)
{
#if PG_VERSION_NUM >= 190000
	stmt->planOrigin = PLAN_STMT_INTERNAL;
	stmt->extension_state = NIL;
	stmt->resultRelationRelids = NULL;
#else
	stmt->resultRelations = NIL;
#endif
#if PG_VERSION_NUM >= 180000
	stmt->partPruneInfos = NIL;
	stmt->unprunableRelids = NULL;
#endif
}

static inline bool
pg_yaap_compat_is_ordering_op_asc(Oid expr_type, Oid sortop, bool *out_asc)
{
	TypeCacheEntry *typentry;

	if (!OidIsValid(expr_type) || !OidIsValid(sortop) || out_asc == NULL)
		return false;

	typentry = lookup_type_cache(expr_type, TYPECACHE_LT_OPR | TYPECACHE_GT_OPR);
	if (typentry == NULL)
		return false;
	if (sortop == typentry->lt_opr)
	{
		*out_asc = true;
		return true;
	}
	if (sortop == typentry->gt_opr)
	{
		*out_asc = false;
		return true;
	}
	return false;
}

static inline Node *
pg_yaap_compat_rte_group_expr(const RangeTblEntry *rte, int varattno)
{
#if PG_VERSION_NUM >= 180000
	if (rte != NULL && rte->rtekind == RTE_GROUP && rte->groupexprs != NULL &&
		varattno > 0 && varattno <= list_length(rte->groupexprs))
		return (Node *) list_nth(rte->groupexprs, varattno - 1);
#else
	(void) rte;
	(void) varattno;
#endif
	return NULL;
}

static inline bool
pg_yaap_compat_query_has_group_rte(const Query *q)
{
#if PG_VERSION_NUM >= 180000
	return q != NULL && q->hasGroupRTE;
#else
	(void) q;
	return false;
#endif
}

static inline bool
pg_yaap_compat_collation_is_c(Oid collid)
{
	if (collid == C_COLLATION_OID)
		return true;
	if (!OidIsValid(collid))
		return false;
#if PG_VERSION_NUM >= 180000
	{
		pg_locale_t loc = pg_newlocale_from_collation(collid);

		return loc != NULL && loc->collate_is_c;
	}
#else
	return lc_collate_is_c(collid);
#endif
}

static inline bool
pg_yaap_compat_collation_ctype_is_c(Oid collid)
{
	if (collid == C_COLLATION_OID)
		return true;
	if (!OidIsValid(collid))
		return false;
#if PG_VERSION_NUM >= 180000
	{
		pg_locale_t loc = pg_newlocale_from_collation(collid);

		return loc != NULL && loc->ctype_is_c;
	}
#else
	return lc_ctype_is_c(collid);
#endif
}

static inline bool
pg_yaap_compat_att_is_generated_virtual(const FormData_pg_attribute *attr)
{
#if PG_VERSION_NUM >= 180000
	return attr != NULL && attr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL;
#else
	(void) attr;
	return false;
#endif
}

static inline Node *
pg_yaap_compat_build_generation_expression(Relation rel, int attno)
{
#if PG_VERSION_NUM >= 180000
	return build_generation_expression(rel, attno);
#else
	(void) rel;
	(void) attno;
	return NULL;
#endif
}

static inline bool
pg_yaap_compat_tupdesc_has_generated_virtual(TupleDesc tupdesc)
{
#if PG_VERSION_NUM >= 180000
	return tupdesc != NULL && tupdesc->constr != NULL &&
		tupdesc->constr->has_generated_virtual;
#else
	(void) tupdesc;
	return false;
#endif
}

#if PG_VERSION_NUM >= 180000
#define PG_YAAP_COMPARE_LT COMPARE_LT
#define PG_YAAP_COMPARE_LE COMPARE_LE
#define PG_YAAP_COMPARE_GT COMPARE_GT
#define PG_YAAP_COMPARE_GE COMPARE_GE
static inline int
pg_yaap_compat_rowcompare_type(const RowCompareExpr *rc)
{
	return (int) rc->cmptype;
}
#else
#define PG_YAAP_COMPARE_LT ROWCOMPARE_LT
#define PG_YAAP_COMPARE_LE ROWCOMPARE_LE
#define PG_YAAP_COMPARE_GT ROWCOMPARE_GT
#define PG_YAAP_COMPARE_GE ROWCOMPARE_GE
static inline int
pg_yaap_compat_rowcompare_type(const RowCompareExpr *rc)
{
	return (int) rc->rctype;
}
#endif

#if PG_VERSION_NUM >= 160000
#define PG_YAAP_QUERY_TREE_WALKER(query, walker, context, flags) \
	query_tree_walker((query), (walker), (context), (flags))
#define PG_YAAP_EXPR_TREE_WALKER(node, walker, context) \
	expression_tree_walker((node), (walker), (context))
#define PG_YAAP_EXPR_TREE_MUTATOR(node, mutator, context) \
	expression_tree_mutator((node), (mutator), (context))
#define PG_YAAP_EXEC_CHECK_PERMISSIONS(stmt, ereport_on_violation) \
	ExecCheckPermissions((stmt)->rtable, (stmt)->permInfos, (ereport_on_violation))
#define PG_YAAP_ESTATE_ADD_TOTAL_PROCESSED(estate, rows) \
	((estate)->es_total_processed += (rows))
#define PG_YAAP_PROC_ACLCHECK(fn_oid, roleid, mode) \
	object_aclcheck(ProcedureRelationId, (fn_oid), (roleid), (mode))
#else
#ifdef __cplusplus
#define PG_YAAP_QUERY_TREE_WALKER(query, walker, context, flags) \
	query_tree_walker((query), reinterpret_cast<bool (*)()>(reinterpret_cast<void *>(walker)), (context), (flags))
#define PG_YAAP_EXPR_TREE_WALKER(node, walker, context) \
	expression_tree_walker((node), reinterpret_cast<bool (*)()>(reinterpret_cast<void *>(walker)), (context))
#define PG_YAAP_EXPR_TREE_MUTATOR(node, mutator, context) \
	expression_tree_mutator((node), reinterpret_cast<Node *(*)()>(reinterpret_cast<void *>(mutator)), (context))
#else
#define PG_YAAP_QUERY_TREE_WALKER(query, walker, context, flags) \
	query_tree_walker((query), (bool (*)()) (void *) (walker), (context), (flags))
#define PG_YAAP_EXPR_TREE_WALKER(node, walker, context) \
	expression_tree_walker((node), (bool (*)()) (void *) (walker), (context))
#define PG_YAAP_EXPR_TREE_MUTATOR(node, mutator, context) \
	expression_tree_mutator((node), (Node *(*)()) (void *) (mutator), (context))
#endif
#define PG_YAAP_EXEC_CHECK_PERMISSIONS(stmt, ereport_on_violation) \
	ExecCheckRTPerms((stmt)->rtable, (ereport_on_violation))
#define PG_YAAP_ESTATE_ADD_TOTAL_PROCESSED(estate, rows) ((void) 0)
#define PG_YAAP_PROC_ACLCHECK(fn_oid, roleid, mode) \
	pg_proc_aclcheck((fn_oid), (roleid), (mode))
#endif

static inline bool
pg_yaap_compat_eval_const_folds_notnull_nulltest(void)
{
#if PG_VERSION_NUM >= 190000
	return true;
#else
	return false;
#endif
}

#if PG_VERSION_NUM >= 190000
/*
 * PostgreSQL 19+'s eval_const_expressions(root, node) folds NullTest on NOT NULL
 * base-table columns before simplifying enclosing BoolExprs. Mirror that
 * reduction when invoking eval_const_expressions(NULL, ...) on a Query copy.
 */
static inline Node *
pg_yaap_compat_fold_notnull_nulltests(Node *node, void *context)
{
	Query *query = (Query *) context;

	if (node == NULL)
		return NULL;
	if (IsA(node, SubLink) || IsA(node, Query))
		return node;
	if (IsA(node, NullTest))
	{
		NullTest *nt = (NullTest *) node;

		if (!nt->argisrow && nt->arg != NULL && IsA(nt->arg, Var))
		{
			Var *var = (Var *) nt->arg;

			if (var->varlevelsup == 0 &&
				var->varattno > 0 &&
				bms_is_empty(var->varnullingrels) &&
				var->varno >= 1 &&
				var->varno <= list_length(query->rtable) &&
				!type_is_rowtype(var->vartype))
			{
				RangeTblEntry *rte = rt_fetch(var->varno, query->rtable);

				if (rte != NULL && rte->rtekind == RTE_RELATION && OidIsValid(rte->relid))
				{
					Relation rel = table_open(rte->relid, NoLock);
					TupleDesc desc = RelationGetDescr(rel);
					bool is_not_null = false;

					if (var->varattno <= desc->natts)
					{
						Form_pg_attribute attr = TupleDescAttr(desc, var->varattno - 1);
						is_not_null = (!attr->attisdropped && attr->attnotnull);
					}
					table_close(rel, NoLock);
					if (is_not_null)
						return makeBoolConst(nt->nulltesttype == IS_NOT_NULL, false);
				}
			}
		}
	}
	return expression_tree_mutator(node, pg_yaap_compat_fold_notnull_nulltests, context);
}
#endif

static inline Node *
pg_yaap_compat_eval_const_for_query(Query *query, Node *node)
{
	if (node == NULL)
		return NULL;
#if PG_VERSION_NUM >= 190000
	node = pg_yaap_compat_fold_notnull_nulltests(node, query);
#else
	(void) query;
#endif
	return eval_const_expressions(NULL, node);
}

static inline bool
pg_yaap_compat_var_has_nullingrels(const Var *v)
{
#if PG_VERSION_NUM >= 160000
	return v != NULL && !bms_is_empty(v->varnullingrels);
#else
	(void) v;
	return false;
#endif
}

static inline const Bitmapset *
pg_yaap_compat_rte_selected_cols(const RangeTblEntry *rte, List *rteperminfos, bool *out_has_perminfo)
{
#if PG_VERSION_NUM >= 160000
	if (rte != NULL && rte->perminfoindex > 0 && rteperminfos != NULL &&
		(int) rte->perminfoindex <= list_length(rteperminfos))
	{
		const RTEPermissionInfo *perminfo = list_nth_node(
			RTEPermissionInfo, rteperminfos, (int) rte->perminfoindex - 1);
		if (out_has_perminfo != NULL)
			*out_has_perminfo = true;
		return perminfo->selectedCols;
	}
	if (out_has_perminfo != NULL)
		*out_has_perminfo = false;
	return NULL;
#else
	(void) rteperminfos;
	if (rte != NULL && rte->requiredPerms != 0)
	{
		if (out_has_perminfo != NULL)
			*out_has_perminfo = true;
		return rte->selectedCols;
	}
	if (out_has_perminfo != NULL)
		*out_has_perminfo = false;
	return NULL;
#endif
}

static inline void
pg_yaap_compat_copy_query_perminfos(PlannedStmt *stmt, const Query *parse)
{
#if PG_VERSION_NUM >= 160000
	stmt->permInfos = (List *) copyObjectImpl(parse->rteperminfos);
#else
	(void) stmt;
	(void) parse;
#endif
}

static inline List **
pg_yaap_compat_plannedstmt_perminfos_ptr(PlannedStmt *stmt)
{
#if PG_VERSION_NUM >= 160000
	return &stmt->permInfos;
#else
	(void) stmt;
	return NULL;
#endif
}

static inline List *
pg_yaap_compat_query_rteperminfos(const Query *query)
{
#if PG_VERSION_NUM >= 160000
	return query != NULL ? query->rteperminfos : NIL;
#else
	(void) query;
	return NIL;
#endif
}

static inline void
pg_yaap_compat_append_flat_rte_perm(List **rtable,
									List **permInfos,
									List *current_rteperminfos,
									const RangeTblEntry *rte)
{
#if PG_VERSION_NUM >= 160000
	if (rtable != NULL && permInfos != NULL &&
		rte->perminfoindex > 0 &&
		rte->perminfoindex <= (Index) list_length(current_rteperminfos))
	{
		RTEPermissionInfo *perminfo = list_nth_node(
			RTEPermissionInfo, current_rteperminfos, rte->perminfoindex - 1);
		RangeTblEntry *flat_rte = (RangeTblEntry *) copyObjectImpl(rte);
		RTEPermissionInfo *flat_perminfo =
			(RTEPermissionInfo *) copyObjectImpl(perminfo);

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
		*rtable = lappend(*rtable, flat_rte);
		flat_rte->perminfoindex = list_length(*permInfos) + 1;
		*permInfos = lappend(*permInfos, flat_perminfo);
	}
#else
	(void) permInfos;
	(void) current_rteperminfos;
	if (rtable != NULL && rte->requiredPerms != 0)
	{
		RangeTblEntry *flat_rte = (RangeTblEntry *) copyObjectImpl(rte);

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
		*rtable = lappend(*rtable, flat_rte);
	}
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_ADAPTER_POSTGRES_COMPAT_H */
