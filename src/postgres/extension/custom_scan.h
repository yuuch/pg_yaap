#ifndef PG_YAAP_CUSTOM_SCAN_H
#define PG_YAAP_CUSTOM_SCAN_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "commands/explain.h"
#include "executor/executor.h"
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"

#ifdef __cplusplus
}
#endif

#include "state.h"

#ifdef __cplusplus
extern "C" {
#endif

void pg_yaap_register_custom_scan_nodes(void);
PlannedStmt *pg_yaap_build_plannedstmt(const Query *parse, uint64 plan_id);
uint64 pg_yaap_extract_plan_id(const PlannedStmt *stmt);
void pg_yaap_explain_optimizer_properties(uint64 plan_id, ExplainState *es);
const char *pg_yaap_plan_node_name(Plan *plan);
void pg_yaap_exec_custom_scan_run(QueryDesc *queryDesc,
								  PgYaapQueryState *state,
								  ScanDirection direction,
								  uint64 count,
								  bool execute_once,
								  ExecutorRun_hook_type prev_exec_run);

#ifdef __cplusplus
}
#endif

#endif
