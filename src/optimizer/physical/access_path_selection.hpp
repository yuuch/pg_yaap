#pragma once

#include "optimizer/access_path_provider.hpp"
#include "optimizer/physical/physical_plan.hpp"

#include <memory>

namespace yaap {

/*
 * Selects physical table access paths (SeqScan, IndexScan, IndexOnlyScan,
 * BitmapHeapScan) and elides PhysicalOrderBy nodes satisfied by index order.
 * Depends only on AccessPathProvider rather than StatsProvider.
 */
void SelectPhysicalAccessPaths(
	PhysicalPlan &plan,
	const AccessPathProvider &access_path_provider);

}  // namespace yaap
