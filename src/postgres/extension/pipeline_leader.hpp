#pragma once

extern "C" {
#include "postgres.h"
#include "executor/execdesc.h"
}

#include "common/callable_ref.hpp"
#include "common/query_state.hpp"
#include "runtime/epoch_runner.hpp"

namespace pg_yaap::pipeline {

bool PgYaapPipelineRun(QueryDesc *queryDesc,
                       PgYaapQueryState *state,
                       const char **failure_reason);

bool PgYaapPipelineRunWithDriver(QueryDesc *queryDesc,
                                 PgYaapQueryState *state,
                                 CallableRef<bool(PipelineEpochRunner &)> driver,
                                 const char **failure_reason);

}  // namespace pg_yaap::pipeline
