#pragma once

#include "optimizer/physical/physical_capability_validator.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace yaap {

using PhysicalColBindingKey = std::pair<size_t, size_t>;

struct PhysicalBigintLineageNode {
	enum class Kind {
		TABLE_SCAN_COL,
		EXPR,
		MULTI_EXPR,
		FORWARD_BINDINGS,
	};
	Kind kind = Kind::EXPR;
	const PhysicalTableScan *scan = nullptr;
	size_t col_idx = 0;
	const Expression *expr = nullptr;
	std::vector<const Expression *> exprs;
	std::vector<PhysicalColBindingKey> sources;
};

using PhysicalBigintLineageMap = std::map<PhysicalColBindingKey, PhysicalBigintLineageNode>;

void CollectPhysicalBigintColumnLineage(const PhysicalOperator &op,
                                        PhysicalBigintLineageMap &lineage);

bool PhysicalExprBigintExceedsCap(const Expression *expr,
                                  int64_t cap,
                                  const PhysicalBigintLineageMap &lineage,
                                  TableScanBigintCapCheckFn scan_col_exceeds_cap,
                                  void *cap_ctx);

}  // namespace yaap
