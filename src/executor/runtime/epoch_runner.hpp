#pragma once

/*
 * runtime/epoch_runner.hpp
 *
 * Host-neutral multi-epoch execution session interface implemented by the host
 * parallel leader and consumed by the recursive CTE fixpoint driver.
 */

#include "common/exec_host_runtime.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "runtime/plan_publication.hpp"

namespace pg_yaap::pipeline {

struct ExecCtx;

class PipelineEpochRunner {
public:
	virtual ~PipelineEpochRunner() = default;
	virtual bool RunEpoch(yaap::core::FrozenCompiledPlan epoch_plan,
	                      bool is_final_output_epoch,
	                      const ExternalSpoolMap *external_spools = nullptr) = 0;
	virtual ExecCtx &leader_ctx() = 0;
	virtual YaapShmemArea *dsa() = 0;
	virtual YaapMemoryContext leader_mcxt() = 0;
};

}  // namespace pg_yaap::pipeline
