#ifndef PG_YAAP_PLAN_TIME_VALIDATOR_H
#define PG_YAAP_PLAN_TIME_VALIDATOR_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"
#include "utils/elog.h"

void pg_yaap_flatten_subquery_permissions(const Query *parse, PlannedStmt *result);
bool pg_yaap_verify_plan_time_const_eval(const Query *parse, ErrorData **out_rethrow_edata);

#ifdef __cplusplus
}

#include <cstdint>
#include <vector>

namespace yaap::postgres {

/*
 * Uniformly collect all function/operator/aggregate/window OIDs referenced in
 * a PostgreSQL parse/expression tree so ExecutorStart and EXPLAIN enforce
 * ACL_EXECUTE on every referenced function regardless of subsequent optimizer
 * folding or pruning (mirroring pg_yaap_flatten_subquery_permissions for tables).
 */
void CollectNodeFuncAcls(const Node *node, std::vector<uint32_t> &out_func_oids);
void CollectParseFuncAcls(const Query *parse, std::vector<uint32_t> &out_func_oids);

}  // namespace yaap::postgres
#endif

#endif
