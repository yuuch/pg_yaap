#ifndef PG_YAAP_QUERY_ROUTER_H
#define PG_YAAP_QUERY_ROUTER_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "nodes/params.h"
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"

bool pg_yaap_has_unsupported_cursor_options(int cursorOptions);
bool pg_yaap_has_nonjunk_targetlist(const Query *parse);
bool pg_yaap_is_simple_table_free_query(const Query *parse);
bool pg_yaap_is_bare_result_driver_plan(const PlannedStmt *pstmt);
bool pg_yaap_should_route_query_to_yaap(const Query *parse, ParamListInfo boundParams);

#ifdef __cplusplus
}
#endif

#endif
