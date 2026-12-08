#pragma once

#include <cstdint>
#include <vector>

#include "types/external_type.hpp"
#include "optimizer/logical_operator.hpp"

namespace yaap::postgres {

std::vector<yaap::PartitionLeafSpec> PrunePartitionedTableScan(
	uint32_t parent_relid,
	const std::vector<yaap::Expression *> &filters,
	yaap::TableIndex scan_table_index,
	const yaap::core::TypeRegistry &type_registry,
	const std::vector<yaap::PartitionLeafSpec> &in_partitions,
	bool resolve_runtime_leaves);

}  // namespace yaap::postgres
