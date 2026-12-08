#pragma once

/*
 * common/query_state.hpp — opaque per-query handle.
 *
 * Holds per-query MemoryContext, runtime DSM/DSA handles, leader-only gate,
 * and opaque executor pointers for PG extension lifecycle hooks.
 *
 * Layout MUST match struct PgYaapQueryState in extension state.c.
 */

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
#include "utils/memutils.h"

struct dsm_segment;
}

namespace pg_yaap {

struct PgYaapQueryState {
	MemoryContext context;
	void *parallel_plan;       /* owned by pipeline runtime (PhysicalOperator tree) */
	void *parallel_scheduler;  /* owned by pipeline runtime (TaskScheduler) */

	struct dsm_segment *runtime_dsm;
	dsa_area *runtime_dsa;
	bool executed;
	bool requires_leader_only;
	char *explain_analyze_stats;
};

}  /* namespace pg_yaap */
