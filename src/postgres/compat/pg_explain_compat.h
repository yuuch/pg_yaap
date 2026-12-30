#ifndef PG_YAAP_ADAPTER_POSTGRES_EXPLAIN_COMPAT_H
#define PG_YAAP_ADAPTER_POSTGRES_EXPLAIN_COMPAT_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#if PG_VERSION_NUM >= 180000
#include "commands/explain_format.h"
#include "commands/explain_state.h"
#else
#include "commands/explain.h"
#endif
#if PG_VERSION_NUM < 170000
#include "tcop/tcopprot.h"
#endif

static inline void
pg_yaap_compat_standard_explain_one_query(Query *query,
										  int cursorOptions,
										  IntoClause *into,
										  ExplainState *es,
										  const char *queryString,
										  ParamListInfo params,
										  QueryEnvironment *queryEnv)
{
#if PG_VERSION_NUM >= 170000
	standard_ExplainOneQuery(query, cursorOptions, into, es,
							 queryString, params, queryEnv);
#else
	if (query->commandType == CMD_UTILITY)
	{
		ExplainOneUtility(query->utilityStmt, into, es,
						  queryString, params, queryEnv);
	}
	else
	{
		PlannedStmt *plan;
		instr_time	planstart,
					planduration;
		BufferUsage bufusage_start,
					bufusage;

		if (es->buffers)
			bufusage_start = pgBufferUsage;
		INSTR_TIME_SET_CURRENT(planstart);

		plan = pg_plan_query(query, queryString, cursorOptions, params);

		INSTR_TIME_SET_CURRENT(planduration);
		INSTR_TIME_SUBTRACT(planduration, planstart);

		if (es->buffers)
		{
			memset(&bufusage, 0, sizeof(BufferUsage));
			BufferUsageAccumDiff(&bufusage, &pgBufferUsage, &bufusage_start);
		}

		ExplainOnePlan(plan, into, es, queryString, params, queryEnv,
					   &planduration, (es->buffers ? &bufusage : NULL));
	}
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_ADAPTER_POSTGRES_EXPLAIN_COMPAT_H */
