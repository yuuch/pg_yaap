#pragma once

#include <cstdint>
#include <vector>

#include "optimizer/physical/physical_plan.hpp"

namespace pg_yaap {

struct PgPlanHostMetadata;

void AppendUniquePlanOid(std::vector<uint32_t> &dst, uint32_t oid);

/* Populates invalidation & ACL OIDs in `host_meta` from `plan`.
 * Returns true if any expression in `plan` requires LEADER_ONLY execution. */
bool CollectOptimizerPlanDeps(const yaap::PhysicalPlan &plan,
                              PgPlanHostMetadata &host_meta);

}  // namespace pg_yaap
