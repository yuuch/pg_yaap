#pragma once

extern "C" {
#include "postgres.h"
#include "executor/execdesc.h"
#include "utils/dsa.h"
#include "utils/memutils.h"
}

#include <functional>
#include <memory>

#include "common/query_state.hpp"

namespace pg_yaap {

namespace pipeline {

class PhysicalOperator;
struct ExecCtx;

class PipelineEpochRunner {
public:
	virtual ~PipelineEpochRunner() = default;
	virtual bool RunEpoch(std::unique_ptr<PhysicalOperator> epoch_root,
	                      bool is_final_output_epoch) = 0;
	virtual ExecCtx &leader_ctx() = 0;
	virtual dsa_area *dsa() = 0;
	virtual MemoryContext leader_mcxt() = 0;
};

bool PgYaapPipelineRun(QueryDesc *queryDesc,
                         PgYaapQueryState *state,
                         const char **failure_reason);

bool PgYaapPipelineRunWithDriver(QueryDesc *queryDesc,
                                   PgYaapQueryState *state,
                                   const std::function<bool(PipelineEpochRunner &)> &driver,
                                   const char **failure_reason);

}
}
