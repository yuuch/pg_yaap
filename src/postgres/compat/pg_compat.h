#ifndef PG_YAAP_ADAPTER_POSTGRES_COMPAT_H
#define PG_YAAP_ADAPTER_POSTGRES_COMPAT_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "catalog/pg_collation_d.h"
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"
#include "optimizer/planner.h"
#include "storage/dsm_registry.h"
#include "storage/lwlock.h"
#include "utils/lsyscache.h"
#include "utils/pg_locale.h"
#include "utils/typcache.h"

#if PG_VERSION_NUM < 180000
#error "pg_yaap requires PostgreSQL 18 or newer"
#endif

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

	tranche_id = (int *) GetNamedDSMSegment("pg_yaap_runtime_dsa_tranche_id",
											sizeof(int),
											pg_yaap_compat_init_runtime_dsa_tranche,
											&found);
#if PG_VERSION_NUM < 190000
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

	tranche_id = (int *) GetNamedDSMSegment("pg_yaap_jit_obj_cache_tranche_id",
											sizeof(int),
											pg_yaap_compat_init_jit_shm_cache_tranche,
											&found);
#if PG_VERSION_NUM < 190000
	LWLockRegisterTranche(*tranche_id, "pg_yaap_jit_obj_cache");
#endif
	cached_tranche_id = *tranche_id;
	return cached_tranche_id;
}

typedef void (*PgYaapNamedDsmInitFn)(void *ptr);

#if PG_VERSION_NUM >= 190000
static inline void
pg_yaap_compat_named_dsm_trampoline(void *ptr, void *arg)
{
	PgYaapNamedDsmInitFn fn = (PgYaapNamedDsmInitFn) arg;

	if (fn != NULL)
		fn(ptr);
}
#endif

static inline void *
pg_yaap_compat_get_named_dsm_segment(const char *name,
									 size_t size,
									 PgYaapNamedDsmInitFn init_callback,
									 bool *found)
{
#if PG_VERSION_NUM >= 190000
	return GetNamedDSMSegment(name,
							  size,
							  pg_yaap_compat_named_dsm_trampoline,
							  found,
							  (void *) init_callback);
#else
	return GetNamedDSMSegment(name, size, init_callback, found);
#endif
}

static inline void
pg_yaap_compat_init_plannedstmt_fields(PlannedStmt *stmt)
{
#if PG_VERSION_NUM >= 190000
	stmt->planOrigin = PLAN_STMT_INTERNAL;
	stmt->extension_state = NIL;
#else
	(void) stmt;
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
	if (rte != NULL && rte->rtekind == RTE_GROUP && rte->groupexprs != NULL &&
		varattno > 0 && varattno <= list_length(rte->groupexprs))
		return (Node *) list_nth(rte->groupexprs, varattno - 1);
	return NULL;
}

static inline bool
pg_yaap_compat_collation_is_c(Oid collid)
{
	pg_locale_t loc;

	if (collid == C_COLLATION_OID)
		return true;
	if (!OidIsValid(collid))
		return false;
	loc = pg_newlocale_from_collation(collid);
	return loc != NULL && loc->collate_is_c;
}

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_ADAPTER_POSTGRES_COMPAT_H */
