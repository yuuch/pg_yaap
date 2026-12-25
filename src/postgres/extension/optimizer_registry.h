#ifndef PG_YAAP_OPTIMIZER_REGISTRY_H
#define PG_YAAP_OPTIMIZER_REGISTRY_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "nodes/parsenodes.h"
#include "nodes/params.h"
#include "nodes/plannodes.h"
#include "utils/memutils.h"

bool pg_yaap_try_build_optimizer_plan(Query *parse, ParamListInfo bound_params, void **out_bundle);
void pg_yaap_populate_plannedstmt_deps(PlannedStmt *plannedstmt, Query *parse, void *bundle);
uint64 pg_yaap_register_optimizer_plan_id(void *bundle, MemoryContext owner_mcxt);
void pg_yaap_retain_optimizer_plan_id(uint64 plan_id, MemoryContext owner_mcxt);
void *pg_yaap_lookup_optimizer_plan_by_id(uint64 plan_id);
void *pg_yaap_lookup_optimizer_plan(PlannedStmt *plannedstmt);
uint64 pg_yaap_extract_plan_id(const PlannedStmt *plannedstmt);
void pg_yaap_discard_optimizer_plan(void *bundle);
char *pg_yaap_describe_optimizer_plan(void *bundle);
void pg_yaap_check_explain_table_permissions(Query *parse);
void pg_yaap_check_optimizer_plan_acls(void *bundle);
bool pg_yaap_optimizer_plan_is_transient(void *bundle);

static inline bool
pg_yaap_plannedstmt_has_targetlist(const PlannedStmt *plannedstmt)
{
	return plannedstmt != NULL &&
		   plannedstmt->planTree != NULL &&
		   plannedstmt->planTree->targetlist != NIL;
}

#ifdef __cplusplus
}
#endif

#endif
