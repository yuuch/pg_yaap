#pragma once

#include <cstdint>
#include <vector>

#include "core/expression/expr_compiler.hpp"
#include "types/external_type.hpp"
#include "optimizer/logical_operator.hpp"

namespace yaap::postgres {

std::vector<yaap::PartitionLeafSpec> PrunePartitionedTableScan(
	uint32_t parent_relid,
	const std::vector<yaap::Expression *> &filters,
	yaap::TableIndex scan_table_index,
	const yaap::core::TypeRegistry &type_registry,
	const std::vector<yaap::PartitionLeafSpec> &in_partitions,
	const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr);

}  // namespace yaap::postgres
