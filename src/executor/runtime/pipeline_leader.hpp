#pragma once

extern "C" {
#include "postgres.h"
#include "executor/execdesc.h"
#include "utils/dsa.h"
#include "utils/memutils.h"
}

#include <memory>

#include "common/callable_ref.hpp"
#include "common/query_state.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap {

namespace pipeline {

struct ExecCtx;

class PipelineEpochRunner {
public:
	virtual ~PipelineEpochRunner() = default;
	virtual bool RunEpoch(yaap::core::FrozenCompiledPlan epoch_plan,
	                      bool is_final_output_epoch,
	                      const ExternalSpoolMap *external_spools = nullptr) = 0;
	virtual ExecCtx &leader_ctx() = 0;
	virtual dsa_area *dsa() = 0;
	virtual MemoryContext leader_mcxt() = 0;
};

bool PgYaapPipelineRun(QueryDesc *queryDesc,
                         PgYaapQueryState *state,
                         const char **failure_reason);

bool PgYaapPipelineRunWithDriver(QueryDesc *queryDesc,
                                   PgYaapQueryState *state,
                                   CallableRef<bool(PipelineEpochRunner &)> driver,
                                   const char **failure_reason);

}
}
