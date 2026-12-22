#ifndef PG_YAAP_PLAN_TIME_VALIDATOR_H
#define PG_YAAP_PLAN_TIME_VALIDATOR_H

#include "postgres.h"
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"
#include "utils/elog.h"

#ifdef __cplusplus
#include <cstdint>
#include <vector>

extern "C" {
#endif

void pg_yaap_flatten_subquery_permissions(Query *parse, PlannedStmt *result);
bool pg_yaap_verify_plan_time_const_eval(Query *parse, ErrorData **out_rethrow_edata);

#ifdef __cplusplus
}

namespace yaap::postgres {

/*
 * Uniformly collect all function/operator/aggregate/window OIDs referenced in
 * the PostgreSQL Query parse tree so ExecutorStart enforces ACL_EXECUTE on
 * every referenced function regardless of subsequent optimizer folding or
 * pruning (mirroring pg_yaap_flatten_subquery_permissions for tables).
 */
void CollectParseFuncAcls(const Query *parse, std::vector<uint32_t> &out_func_oids);

}  // namespace yaap::postgres
#endif

#endif
