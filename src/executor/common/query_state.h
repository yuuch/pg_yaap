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

	/* 7-stage compile-time lowering & execution timing telemetry (nanoseconds). */
	uint64_t plan_logical_opt_ns;
	uint64_t plan_physical_plan_ns;
	uint64_t plan_physical_compile_ns;
	uint64_t exec_runtime_bind_ns;
} PgYaapQueryState;

#ifdef __cplusplus
}
#endif

#endif  /* PG_YAAP_QUERY_STATE_H */
