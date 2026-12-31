#include "optimizer/rewrite/empty_result_rewriter.hpp"

#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"

#include <memory>

namespace yaap {

void
ForceSubtreeScansEmpty(LogicalOperator *op,
					   bool preserve_limit_barrier,
					   bool clear_onetime_gates)
{
	if (!op)
		return;
	if (!clear_onetime_gates)
	{
		if (IsOnetimeGateOperator(op) &&
			static_cast<const LogicalProjection *>(op)->guards.preserve_throwing_expressions)
		{
			return;
		}
		if (IsDummyRootedGateSubtree(op) &&
			!IsSubplanGuaranteedNonThrowing(op, /*allow_single_join_if_at_most_one=*/true))
		{
			return;
		}
	}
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
		 (clear_onetime_gates || !preserve_limit_barrier || IsSubtreeStaticallyEmpty(op)));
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
					ForceSubtreeScansEmpty(op->children[0].get(),
										   preserve_limit_barrier,
										   clear_onetime_gates);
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
		ForceSubtreeScansEmpty(ch.get(),
							   preserve_limit_barrier,
							   clear_onetime_gates);
	}
}

void
ForceSubtreeScansEmptyIfSafe(LogicalOperator *op)
{
	if (!op)
		return;
	if (IsSubtreeStaticallyEmpty(op))
	{
		ForceSubtreeScansEmpty(op,
							   /*preserve_limit_barrier=*/false,
							   /*clear_onetime_gates=*/false);
	}
	else if (IsSubplanGuaranteedNonThrowing(op, /*allow_single_join_if_at_most_one=*/true))
	{
		ForceSubtreeScansEmpty(op,
							   /*preserve_limit_barrier=*/true,
							   /*clear_onetime_gates=*/false);
	}
}

void
PropagateEmptySubtreesIfSafe(LogicalOperator *op)
{
	if (!op)
		return;
	for (auto &ch : op->children)
		PropagateEmptySubtreesIfSafe(ch.get());

	auto is_authoritative_empty_gate = [](const LogicalOperator *side) {
		return side &&
			   IsSubtreeStaticallyEmpty(side) &&
			   IsSubplanGuaranteedNonThrowing(side, /*allow_single_join_if_at_most_one=*/true) &&
			   IsDummyRootedGateSubtree(side);
	};
	auto is_empty_side_vs_dummy_gate = [](const LogicalOperator *empty_side,
										  const LogicalOperator *gate_side) {
		return empty_side && gate_side &&
			   IsSubtreeStaticallyEmpty(empty_side, /*check_contradictory_conjuncts=*/false) &&
			   IsSubplanGuaranteedNonThrowing(empty_side,
											  /*allow_single_join_if_at_most_one=*/true) &&
			   IsDummyRootedGateSubtree(gate_side);
	};

	if (op->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
		op->children.size() == 2 && op->children[0] && op->children[1])
	{
		const bool c0_auth_empty = is_authoritative_empty_gate(op->children[0].get());
		const bool c1_auth_empty = is_authoritative_empty_gate(op->children[1].get());
		const bool empty_kills_gate =
			is_empty_side_vs_dummy_gate(op->children[0].get(), op->children[1].get()) ||
			is_empty_side_vs_dummy_gate(op->children[1].get(), op->children[0].get());
		if (c0_auth_empty || c1_auth_empty || empty_kills_gate)
		{
			ForceSubtreeScansEmpty(op->children[0].get(),
								   /*preserve_limit_barrier=*/false,
								   /*clear_onetime_gates=*/true);
			ForceSubtreeScansEmpty(op->children[1].get(),
								   /*preserve_limit_barrier=*/false,
								   /*clear_onetime_gates=*/true);
			op->estimated_cardinality = 0;
		}
		else if (IsSubtreeStaticallyEmpty(op->children[0].get()) ||
				 IsSubtreeStaticallyEmpty(op->children[1].get()))
		{
			ForceSubtreeScansEmptyIfSafe(op->children[0].get());
			ForceSubtreeScansEmptyIfSafe(op->children[1].get());
			op->estimated_cardinality = 0;
		}
	}
	else if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
			 op->children.size() == 2 && op->children[0] && op->children[1])
	{
		auto *j = static_cast<LogicalComparisonJoin *>(op);
		const bool is_correlated_empty_outer =
			j->IsCorrelated() &&
			IsSubtreeStaticallyEmpty(j->children[0].get()) &&
			IsSubplanGuaranteedNonThrowing(j->children[0].get(),
										   /*allow_single_join_if_at_most_one=*/true);
		if (j->join_type == JOIN_INNER || j->join_type == JOIN_SEMI)
		{
			const bool c0_auth_empty =
				is_authoritative_empty_gate(j->children[0].get()) ||
				is_correlated_empty_outer;
			const bool c1_auth_empty =
				!j->IsCorrelated() && is_authoritative_empty_gate(j->children[1].get());
			if (c0_auth_empty || c1_auth_empty)
			{
				ForceSubtreeScansEmpty(j->children[0].get(),
									   /*preserve_limit_barrier=*/false,
									   /*clear_onetime_gates=*/true);
				ForceSubtreeScansEmpty(j->children[1].get(),
									   /*preserve_limit_barrier=*/false,
									   /*clear_onetime_gates=*/true);
				op->estimated_cardinality = 0;
			}
			else if (IsSubtreeStaticallyEmpty(op))
			{
				ForceSubtreeScansEmptyIfSafe(j->children[0].get());
				ForceSubtreeScansEmptyIfSafe(j->children[1].get());
				op->estimated_cardinality = 0;
			}
		}
		else if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
				 j->join_type == JOIN_SINGLE || j->join_type == JOIN_MARK)
		{
			if (is_authoritative_empty_gate(j->children[0].get()) ||
				is_correlated_empty_outer)
			{
				ForceSubtreeScansEmpty(j->children[0].get(),
									   /*preserve_limit_barrier=*/false,
									   /*clear_onetime_gates=*/true);
				if (!j->IsCorrelated() || is_correlated_empty_outer)
				{
					ForceSubtreeScansEmpty(j->children[1].get(),
										   /*preserve_limit_barrier=*/false,
										   /*clear_onetime_gates=*/true);
				}
				else
				{
					ForceSubtreeScansEmptyIfSafe(j->children[1].get());
				}
				op->estimated_cardinality = 0;
			}
			else if (IsSubtreeStaticallyEmpty(j->children[0].get()))
			{
				ForceSubtreeScansEmptyIfSafe(j->children[1].get());
				op->estimated_cardinality = 0;
			}
		}
		else if (j->join_type == JOIN_RIGHT)
		{
			if (is_authoritative_empty_gate(j->children[1].get()))
			{
				ForceSubtreeScansEmpty(j->children[0].get(),
									   /*preserve_limit_barrier=*/false,
									   /*clear_onetime_gates=*/true);
				ForceSubtreeScansEmpty(j->children[1].get(),
									   /*preserve_limit_barrier=*/false,
									   /*clear_onetime_gates=*/true);
				op->estimated_cardinality = 0;
			}
			else if (IsSubtreeStaticallyEmpty(j->children[1].get()))
			{
				ForceSubtreeScansEmptyIfSafe(j->children[0].get());
				op->estimated_cardinality = 0;
			}
		}
	}
}

}  // namespace yaap
