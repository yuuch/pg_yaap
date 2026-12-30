#ifndef PG_YAAP_ADAPTER_POSTGRES_COMPAT_H
#define PG_YAAP_ADAPTER_POSTGRES_COMPAT_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "catalog/pg_collation_d.h"
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"
#include "nodes/primnodes.h"
#include "optimizer/planner.h"
#include "storage/dsm_registry.h"
#include "storage/lwlock.h"
#include "utils/lsyscache.h"
#include "utils/pg_locale.h"
#include "utils/syscache.h"
#include "utils/typcache.h"
#include "postgres/compat/pg_dsm_compat.h"

#if PG_VERSION_NUM < 170000
#error "pg_yaap requires PostgreSQL 17 or newer"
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

#if PG_VERSION_NUM >= 190000
static inline void
pg_yaap_compat_init_runtime_dsa_tranche(void *ptr, void *arg)
{
	int *tranche_id = (int *) ptr;

	(void) arg;
	*tranche_id = LWLockNewTrancheId("pg_yaap_runtime_dsa");
}
#else
static inline void
pg_yaap_compat_init_runtime_dsa_tranche(void *ptr)
{
	int *tranche_id = (int *) ptr;

	*tranche_id = LWLockNewTrancheId();
}
#endif

static inline int
pg_yaap_compat_runtime_dsa_tranche_id(void)
{
	static int cached_tranche_id = 0;
	bool found;
	int *tranche_id;

	if (cached_tranche_id > 0)
		return cached_tranche_id;

#if PG_VERSION_NUM >= 190000
	tranche_id = (int *) GetNamedDSMSegment("pg_yaap_runtime_dsa_tranche_id",
											sizeof(int),
											pg_yaap_compat_init_runtime_dsa_tranche,
											&found,
											NULL);
#else
	tranche_id = (int *) GetNamedDSMSegment("pg_yaap_runtime_dsa_tranche_id",
											sizeof(int),
											pg_yaap_compat_init_runtime_dsa_tranche,
											&found);
	LWLockRegisterTranche(*tranche_id, "pg_yaap_runtime_dsa");
#endif
	cached_tranche_id = *tranche_id;
	return cached_tranche_id;
}

#if PG_VERSION_NUM >= 190000
static inline void
pg_yaap_compat_init_jit_shm_cache_tranche(void *ptr, void *arg)
{
	int *tranche_id = (int *) ptr;

	(void) arg;
	*tranche_id = LWLockNewTrancheId("pg_yaap_jit_obj_cache");
}
#else
static inline void
pg_yaap_compat_init_jit_shm_cache_tranche(void *ptr)
{
	int *tranche_id = (int *) ptr;

	*tranche_id = LWLockNewTrancheId();
}
#endif

static inline int
pg_yaap_compat_jit_shm_cache_tranche_id(void)
{
	static int cached_tranche_id = 0;
	bool found;
	int *tranche_id;

	if (cached_tranche_id > 0)
		return cached_tranche_id;

#if PG_VERSION_NUM >= 190000
	tranche_id = (int *) GetNamedDSMSegment("pg_yaap_jit_obj_cache_tranche_id",
											sizeof(int),
											pg_yaap_compat_init_jit_shm_cache_tranche,
											&found,
											NULL);
#else
	tranche_id = (int *) GetNamedDSMSegment("pg_yaap_jit_obj_cache_tranche_id",
											sizeof(int),
											pg_yaap_compat_init_jit_shm_cache_tranche,
											&found);
	LWLockRegisterTranche(*tranche_id, "pg_yaap_jit_obj_cache");
#endif
	cached_tranche_id = *tranche_id;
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

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_ADAPTER_POSTGRES_COMPAT_H */
