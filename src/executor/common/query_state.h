#ifndef PG_YAAP_QUERY_STATE_H
#define PG_YAAP_QUERY_STATE_H

/*
 * common/query_state.h — single authoritative per-query state layout shared
 * between C extension hooks (state.c) and C++ executor runtime (execute.cpp,
 * pipeline_leader.cpp, runtime_dsm.cpp).
 */

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "utils/dsa.h"
#include "utils/memutils.h"

struct dsm_segment;

typedef enum PgYaapPlanMode
{
	PG_YAAP_PLAN_NONE = 0,
	PG_YAAP_PLAN_PIPELINE = 1,
	PG_YAAP_PLAN_RECURSIVE = 2
} PgYaapPlanMode;

typedef struct PgYaapQueryState
{
	MemoryContext context;
	void *parallel_plan;       /* owned by pipeline runtime (PhysicalOperator tree) */
	PgYaapPlanMode plan_mode;

	struct dsm_segment *runtime_dsm;
	dsa_area *runtime_dsa;
	bool executed;
	bool requires_leader_only;
	char *explain_analyze_stats;
} PgYaapQueryState;

#ifdef __cplusplus
}
#endif

#endif  /* PG_YAAP_QUERY_STATE_H */
