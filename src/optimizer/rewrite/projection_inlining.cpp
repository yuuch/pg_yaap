#include "optimizer/rewrite/projection_inlining.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"

#include <map>
#include <set>
#include <utility>

namespace yaap {

namespace {

void
InlinePassThroughProjections(
	std::unique_ptr<LogicalOperator> &op,
	bool positional_outputs,
	std::map<BindingKey, ColumnBinding> &remapped)
{
	if (!op)
		return;
	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			for (auto &ch : op->children)
				InlinePassThroughProjections(ch, false, remapped);
			auto *proj = static_cast<LogicalProjection *>(op.get());
			if (positional_outputs || proj->guards.BlocksFilterPushdown() ||
				!proj->guards.pinned_expression_indices.empty() ||
				proj->children.size() != 1 || !proj->children[0])
			{
				return;
			}
			const LogicalOperator *child = proj->children[0].get();
			const bool exposes_relational_subtree =
				child->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT ||
				child->type == LogicalOperatorType::LOGICAL_FILTER ||
				child->type == LogicalOperatorType::LOGICAL_PROJECTION ||
				(child->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
				 !static_cast<const LogicalComparisonJoin *>(child)->IsCorrelated());
			if (!exposes_relational_subtree)
				return;
			std::set<size_t> child_tables;
			CollectOutputTables(child, child_tables);
			std::vector<LogicalOutputColumn> child_outputs;
			const bool have_child_outputs = TryCollectLogicalOutputs(child, child_outputs);
			std::map<BindingKey, ColumnBinding> local_remap;
			std::set<BindingKey> seen_targets;
			for (size_t i = 0; i < proj->expressions.size(); ++i)
			{
				const Expression *e = proj->expressions[i].get();
				if (!e || e->type != ExpressionType::BOUND_COLUMN_REF)
					return;
				const auto *col = static_cast<const BoundColumnRefExpression *>(e);
				if (child_tables.find(col->binding.table_index.index) == child_tables.end())
					return;
				if (have_child_outputs && col->return_type.IsValid())
				{
					for (const auto &co : child_outputs)
					{
						if (co.binding.table_index.index == col->binding.table_index.index &&
							co.binding.column_index.index == col->binding.column_index.index)
						{
							if (co.type.IsValid() && !co.type.ExactEquals(col->return_type))
								return;
							break;
						}
					}
				}
				if (!seen_targets.insert(ToBindingKey(col->binding)).second)
					return;
				local_remap[{proj->table_index.index, i}] = col->binding;
			}
			for (const auto &kv : local_remap)
				remapped[kv.first] = kv.second;
			op = std::move(proj->children[0]);
			return;
		}
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_LIMIT:
		case LogicalOperatorType::LOGICAL_WINDOW:
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			for (auto &ch : op->children)
				InlinePassThroughProjections(ch, positional_outputs, remapped);
			return;
		case LogicalOperatorType::LOGICAL_DISTINCT:
			/* PhysicalDistinct groups on all columns of its direct child's output
			 * schema (both plain DISTINCT and lowered INTERSECT/EXCEPT), so never
			 * remove a column-narrowing projection directly below LOGICAL_DISTINCT. */
			for (auto &ch : op->children)
				InlinePassThroughProjections(ch, /*positional_outputs=*/true, remapped);
			return;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
			for (auto &ch : op->children)
				InlinePassThroughProjections(ch, false, remapped);
			return;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			const auto *j = static_cast<const LogicalComparisonJoin *>(op.get());
			const bool right_hidden =
				(j->join_type == JOIN_SEMI || j->join_type == JOIN_ANTI || j->join_type == JOIN_MARK);
			for (size_t c = 0; c < op->children.size(); ++c)
			{
				bool child_pos = (c == 1 && right_hidden) ? false : positional_outputs;
				if (c == 1 && j->join_type == JOIN_SINGLE)
					child_pos = true;
				InlinePassThroughProjections(op->children[c], child_pos, remapped);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			for (size_t c = 0; c < op->children.size(); ++c)
			{
				const bool child_pos = (c == 0) ? true : positional_outputs;
				InlinePassThroughProjections(op->children[c], child_pos, remapped);
			}
			return;
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			for (size_t c = 0; c < op->children.size(); ++c)
			{
				const bool child_pos = (c < 2) ? true : positional_outputs;
				InlinePassThroughProjections(op->children[c], child_pos, remapped);
			}
			return;
		default:
			for (auto &ch : op->children)
				InlinePassThroughProjections(ch, true, remapped);
			return;
	}
}

}  // namespace

void
InlinePassThroughProjectionsInPlan(std::unique_ptr<LogicalOperator> &plan)
{
	if (!plan)
		return;
	std::map<BindingKey, ColumnBinding> remapped;
	InlinePassThroughProjections(plan, /*positional_outputs=*/true, remapped);
	if (!remapped.empty())
		RemapPlanColumnBindings(plan.get(), remapped);
}

}  // namespace yaap
