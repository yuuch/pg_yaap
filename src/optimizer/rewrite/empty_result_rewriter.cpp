#include "optimizer/rewrite/empty_result_rewriter.hpp"

#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"

#include <memory>

namespace yaap {

void
ForceSubtreeScansEmpty(LogicalOperator *op, bool preserve_limit_barrier)
{
	if (!op)
		return;
	op->estimated_cardinality = 0;
	if (op->type == LogicalOperatorType::LOGICAL_GET)
	{
		auto *get = static_cast<LogicalGet *>(op);
		get->filters.clear();
		get->filters.push_back(std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
		return;
	}
	if (op->type == LogicalOperatorType::LOGICAL_VALUES)
	{
		static_cast<LogicalValues *>(op)->rows.clear();
		return;
	}
	const bool is_false_filter =
		(op->type == LogicalOperatorType::LOGICAL_FILTER &&
		 (!preserve_limit_barrier || IsSubtreeStaticallyEmpty(op)));
	if (is_false_filter)
	{
		auto *filter = static_cast<LogicalFilter *>(op);
		filter->expressions.clear();
		filter->expressions.push_back(
			std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
	}
	if (op->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
	{
		auto *agg = static_cast<LogicalAggregate *>(op);
		if (agg->groups.empty())
		{
			/*
			 * Scalar aggregation over empty input still emits 1 summary row;
			 * empty its input subtree without zeroing the aggregate's output.
			 */
			op->estimated_cardinality = 1;
			if (!op->children.empty() && op->children[0])
			{
				if (op->children[0]->type == LogicalOperatorType::LOGICAL_DUMMY)
				{
					op->children[0]->estimated_cardinality = 0;
					auto flt = std::make_unique<LogicalFilter>();
					flt->estimated_cardinality = 0;
					flt->expressions.push_back(
						std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
					flt->children.push_back(std::move(op->children[0]));
					op->children[0] = std::move(flt);
				}
				else
				{
					ForceSubtreeScansEmpty(op->children[0].get(), preserve_limit_barrier);
				}
			}
			return;
		}
	}
	for (auto &ch : op->children)
	{
		if (ch && ch->type == LogicalOperatorType::LOGICAL_DUMMY && !is_false_filter)
		{
			ch->estimated_cardinality = 0;
			auto flt = std::make_unique<LogicalFilter>();
			flt->estimated_cardinality = 0;
			flt->expressions.push_back(
				std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
			flt->children.push_back(std::move(ch));
			ch = std::move(flt);
			continue;
		}
		ForceSubtreeScansEmpty(ch.get(), preserve_limit_barrier);
	}
}

void
ForceSubtreeScansEmptyIfSafe(LogicalOperator *op)
{
	if (!op)
		return;
	ForceSubtreeScansEmpty(op, /*preserve_limit_barrier=*/false);
}

void
PropagateEmptySubtreesIfSafe(LogicalOperator *op)
{
	if (!op)
		return;
	for (auto &ch : op->children)
		PropagateEmptySubtreesIfSafe(ch.get());

	if (op->type == LogicalOperatorType::LOGICAL_FILTER &&
		op->children.size() == 1 &&
		op->children[0] &&
		IsSubtreeStaticallyEmpty(op->children[0].get()))
	{
		auto *filter = static_cast<LogicalFilter *>(op);
		const bool already_single_false =
			filter->expressions.size() == 1 &&
			filter->expressions[0] != nullptr &&
			filter->expressions[0]->type == ExpressionType::BOUND_CONSTANT &&
			!static_cast<const BoundConstantExpression *>(filter->expressions[0].get())->IsNull() &&
			IsConstFalseOrNullFilterExpr(filter->expressions[0].get());
		if (!already_single_false)
		{
			filter->expressions.clear();
			filter->expressions.push_back(
				std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
		}
		op->estimated_cardinality = 0;
	}
	else if (op->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
			 op->children.size() == 2 && op->children[0] && op->children[1])
	{
		if (IsSubtreeStaticallyEmpty(op->children[0].get()) ||
			IsSubtreeStaticallyEmpty(op->children[1].get()))
		{
			ForceSubtreeScansEmpty(op->children[0].get(), /*preserve_limit_barrier=*/false);
			ForceSubtreeScansEmpty(op->children[1].get(), /*preserve_limit_barrier=*/false);
			op->estimated_cardinality = 0;
		}
	}
	else if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
			 op->children.size() == 2 && op->children[0] && op->children[1])
	{
		auto *j = static_cast<LogicalComparisonJoin *>(op);
		const bool left_empty = IsSubtreeStaticallyEmpty(j->children[0].get());
		const bool right_empty =
			!j->IsCorrelated() && IsSubtreeStaticallyEmpty(j->children[1].get());
		if (j->join_type == JOIN_INNER || j->join_type == JOIN_SEMI)
		{
			if (left_empty || right_empty || IsSubtreeStaticallyEmpty(op))
			{
				ForceSubtreeScansEmpty(j->children[0].get(), /*preserve_limit_barrier=*/false);
				ForceSubtreeScansEmpty(j->children[1].get(), /*preserve_limit_barrier=*/false);
				op->estimated_cardinality = 0;
			}
		}
		else if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
				 j->join_type == JOIN_SINGLE || j->join_type == JOIN_MARK)
		{
			if (left_empty)
			{
				ForceSubtreeScansEmpty(j->children[0].get(), /*preserve_limit_barrier=*/false);
				ForceSubtreeScansEmpty(j->children[1].get(), /*preserve_limit_barrier=*/false);
				op->estimated_cardinality = 0;
			}
		}
		else if (j->join_type == JOIN_RIGHT)
		{
			if (right_empty)
			{
				ForceSubtreeScansEmpty(j->children[0].get(), /*preserve_limit_barrier=*/false);
				ForceSubtreeScansEmpty(j->children[1].get(), /*preserve_limit_barrier=*/false);
				op->estimated_cardinality = 0;
			}
		}
	}
}

}  // namespace yaap
