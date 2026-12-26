#pragma once

#include "optimizer/physical/physical_plan.hpp"

#include <vector>

namespace yaap {

inline bool
PhysicalBindingEquals(const ColumnBinding &left, const ColumnBinding &right) noexcept
{
	return left.table_index.index == right.table_index.index &&
		   left.column_index.index == right.column_index.index;
}

inline bool
PhysicalOutputBindingVisible(
	const ColumnBinding &binding,
	const std::vector<PhysicalOperator::OutputColumn> &visible_outputs) noexcept
{
	for (const auto &output : visible_outputs) {
		if (PhysicalBindingEquals(output.binding, binding)) {
			return true;
		}
	}
	return false;
}

inline void
CopyPhysicalOutputs(PhysicalOperator &target, const PhysicalOperator &source)
{
	target.outputs = source.outputs;
}

inline void
AppendPhysicalOutputs(PhysicalOperator &target, const PhysicalOperator &source)
{
	target.outputs.insert(target.outputs.end(), source.outputs.begin(), source.outputs.end());
}

inline bool
IsScalarPhysicalNode(const PhysicalOperator *op) noexcept
{
	if (op == nullptr) {
		return false;
	}
	if (op->type == PhysicalOperatorType::HASH_GROUP_BY) {
		return static_cast<const PhysicalHashAggregate *>(op)->groups.empty();
	}
	if (op->type == PhysicalOperatorType::MATERIALIZED_CTE &&
		op->children.size() == 2 && op->children[1] != nullptr) {
		return IsScalarPhysicalNode(op->children[1].get());
	}
	if (op->type == PhysicalOperatorType::RECURSIVE_CTE &&
		op->children.size() == 3 && op->children[2] != nullptr) {
		return IsScalarPhysicalNode(op->children[2].get());
	}
	if ((op->type == PhysicalOperatorType::PROJECTION ||
		 op->type == PhysicalOperatorType::ORDER_BY ||
		 op->type == PhysicalOperatorType::TOP_N ||
		 op->type == PhysicalOperatorType::HEAP_FETCH) &&
		op->children.size() == 1 && op->children[0] != nullptr) {
		return IsScalarPhysicalNode(op->children[0].get());
	}
	return false;
}

}  // namespace yaap
