#pragma once

extern "C" {
#include "nodes/plannodes.h"
}

#include "postgres/binding/optimizer_plan_bundle.hpp"
#include "optimizer_registry.h"

namespace pg_yaap {

OptimizerPlanBundle *LookupOptimizerPlanBundle(PlannedStmt *plannedstmt);

}  // namespace pg_yaap
