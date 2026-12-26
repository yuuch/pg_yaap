#include "optimizer/planner/lowering/delim_join_cleanup.hpp"

#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"

#include <algorithm>
#include <set>
#include <vector>

namespace yaap {

namespace {

void
MarkChanged(bool *changed)
{
	if (changed) {
		*changed = true;
	}
}

void
CollectDefinedTableIndexes(const LogicalOperator *op, std::set<size_t> &out)
{
	if (!op) {
		return;
	}
	switch (op->type) {
		case LogicalOperatorType::LOGICAL_GET:
			out.insert(static_cast<const LogicalGet *>(op)->table_index.index);
			break;
		case LogicalOperatorType::LOGICAL_DUMMY:
			out.insert(static_cast<const LogicalDummyScan *>(op)->table_index.index);
			break;
		case LogicalOperatorType::LOGICAL_VALUES:
			out.insert(static_cast<const LogicalValues *>(op)->table_index.index);
			break;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			out.insert(static_cast<const LogicalProjection *>(op)->table_index.index);
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *agg = static_cast<const LogicalAggregate *>(op);
			out.insert(agg->group_index.index);
			out.insert(agg->aggregate_index.index);
			break;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
			out.insert(static_cast<const LogicalSetOperation *>(op)->table_index.index);
			break;
		case LogicalOperatorType::LOGICAL_WINDOW:
			out.insert(static_cast<const LogicalWindow *>(op)->table_index.index);
			break;
		case LogicalOperatorType::LOGICAL_DELIM_GET:
			out.insert(static_cast<const LogicalDelimGet *>(op)->table_index.index);
			break;
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			out.insert(static_cast<const LogicalMaterializedCTE *>(op)->table_index.index);
			break;
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
			const auto *rec = static_cast<const LogicalRecursiveCTE *>(op);
			out.insert(rec->table_index.index);
			out.insert(rec->working_table_index.index);
			break;
		}
		case LogicalOperatorType::LOGICAL_CTE_REF:
			out.insert(static_cast<const LogicalCTERef *>(op)->table_index.index);
			break;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto *join = static_cast<const LogicalComparisonJoin *>(op);
			if (join->mark_index.has_value()) {
				out.insert(join->mark_index->index);
			}
			break;
		}
		default:
			break;
	}
	for (const auto &child : op->children) {
		CollectDefinedTableIndexes(child.get(), out);
	}
}

bool
IsCorrelatedColumn(const ColumnBinding &binding,
				   const std::vector<ColumnBinding> &correlated_columns)
{
	for (const auto &corr : correlated_columns) {
		if (corr.table_index.index == binding.table_index.index &&
			corr.column_index.index == binding.column_index.index) {
			return true;
		}
	}
	return false;
}

bool
PruneUnexposedDelimCorrelationEqualities(LogicalOperator &join_op)
{
	if (join_op.children.size() != 2 || !join_op.children[0] || !join_op.children[1]) {
		return false;
	}
	const bool is_delim_or_dep =
		join_op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
		join_op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		(join_op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		 static_cast<const LogicalComparisonJoin &>(join_op).dependent);
	if (!is_delim_or_dep) {
		return false;
	}

	auto &join = static_cast<LogicalComparisonJoin &>(join_op);
	if (join.conditions.empty()) {
		return false;
	}

	std::vector<ColumnBinding> correlated_columns;
	if (join_op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
		join_op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN) {
		correlated_columns =
			static_cast<const LogicalDependentJoin &>(join_op).correlated_columns;
	}

	std::set<size_t> defined_in_children;
	CollectDefinedTableIndexes(join.children[0].get(), defined_in_children);
	CollectDefinedTableIndexes(join.children[1].get(), defined_in_children);

	std::set<size_t> exposed_left;
	std::set<size_t> exposed_right;
	CollectExposedOutputTables(join.children[0].get(), exposed_left);
	CollectExposedOutputTables(join.children[1].get(), exposed_right);

	auto is_hidden_internal = [&](const ColumnBinding &b) -> bool {
		return defined_in_children.count(b.table_index.index) > 0 &&
			   exposed_left.count(b.table_index.index) == 0 &&
			   exposed_right.count(b.table_index.index) == 0 &&
			   !IsCorrelatedColumn(b, correlated_columns);
	};

	const size_t before = join.conditions.size();
	join.conditions.erase(
		std::remove_if(
			join.conditions.begin(),
			join.conditions.end(),
			[&](const std::unique_ptr<Expression> &cond) {
				if (!cond || cond->type != ExpressionType::BOUND_FUNCTION) {
					return false;
				}
				const auto *fn = static_cast<const BoundFunctionExpression *>(cond.get());
				if (fn->function_name != "=" || fn->children.size() != 2) {
					return false;
				}
				const auto *lhs = dynamic_cast<const BoundColumnRefExpression *>(
					core::UnwrapTransparentCastExpr(fn->children[0].get()));
				const auto *rhs = dynamic_cast<const BoundColumnRefExpression *>(
					core::UnwrapTransparentCastExpr(fn->children[1].get()));
				if (!lhs || !rhs) {
					return false;
				}
				const bool lhs_hidden = is_hidden_internal(lhs->binding);
				const bool rhs_hidden = is_hidden_internal(rhs->binding);
				if (lhs_hidden && rhs_hidden) {
					return true;
				}
				if (lhs_hidden && exposed_right.count(rhs->binding.table_index.index) > 0) {
					return true;
				}
				if (rhs_hidden && exposed_right.count(lhs->binding.table_index.index) > 0) {
					return true;
				}
				return false;
			}),
		join.conditions.end());
	return join.conditions.size() != before;
}

}  // namespace

std::unique_ptr<LogicalOperator>
CleanupRedundantDelimJoins(std::unique_ptr<LogicalOperator> plan, bool *changed)
{
	if (!plan) {
		return nullptr;
	}

	for (auto &child : plan->children) {
		child = CleanupRedundantDelimJoins(std::move(child), changed);
	}

	if (PruneUnexposedDelimCorrelationEqualities(*plan)) {
		MarkChanged(changed);
	}

	if (plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN ||
		plan->children.size() != 2) {
		return plan;
	}

	auto *join = static_cast<LogicalComparisonJoin *>(plan.get());
	if (join->dependent || SubtreeContainsDelimGet(plan->children[1].get())) {
		return plan;
	}
	if (join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI) {
		return plan;
	}

	auto *dependent_join = static_cast<LogicalDependentJoin *>(plan.get());
	if (!dependent_join->correlated_columns.empty() || dependent_join->perform_delim) {
		return plan;
	}
	dependent_join->correlated_columns.clear();
	dependent_join->perform_delim = false;
	dependent_join->any_join = false;
	plan->type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
	MarkChanged(changed);
	return plan;
}

}  // namespace yaap
