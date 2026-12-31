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

bool pg_yaap_try_build_optimizer_plan(const Query *parse,
									  ParamListInfo bound_params,
									  MemoryContext owner_mcxt,
									  uint64 *out_plan_id);
void pg_yaap_populate_plannedstmt_deps(PlannedStmt *plannedstmt, const Query *parse, uint64 plan_id);
char *pg_yaap_snapshot_query_tree(const Query *parse);
void pg_yaap_verify_query_tree_unmodified(const Query *parse, char *snapshot, const char *hook_name);
void pg_yaap_retain_optimizer_plan_id(uint64 plan_id, MemoryContext owner_mcxt);
void pg_yaap_release_optimizer_plan_id(uint64 plan_id);
bool pg_yaap_has_optimizer_plan_id(uint64 plan_id);
bool pg_yaap_has_optimizer_plan(const PlannedStmt *plannedstmt);
uint64 pg_yaap_extract_plan_id(const PlannedStmt *plannedstmt);
char *pg_yaap_describe_optimizer_plan(uint64 plan_id);
void pg_yaap_check_explain_table_permissions(const Query *parse);
void pg_yaap_check_optimizer_plan_acls(uint64 plan_id);
void pg_yaap_verify_optimizer_plan_gucs(uint64 plan_id);
double pg_yaap_optimizer_plan_estimated_rows(uint64 plan_id);
int pg_yaap_optimizer_plan_estimated_width(uint64 plan_id);
void pg_yaap_optimizer_plan_estimated_cost(uint64 plan_id,
										   double *out_startup_cost,
										   double *out_total_cost);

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
