#include "optimizer/rules/logical_optimizer.hpp"

#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/rules/aggregation/correlated_aggregate_reuse.hpp"
#include "optimizer/rules/aggregation/eager_aggregation.hpp"
#include "optimizer/rules/aggregation/scalar_aggregate_fusion.hpp"
#include "optimizer/rules/aggregation/self_join_aggregate_rewrite.hpp"
#include "optimizer/rules/column_pruning.hpp"
#include "optimizer/rules/common_subplan/common_subplan_elimination.hpp"
#include "optimizer/rules/join/mark_join_simplification.hpp"
#include "optimizer/rules/join/outer_join_simplification.hpp"
#include "optimizer/rules/join/residual_join_filter_folding.hpp"
#include "optimizer/rules/join_order/join_order_optimizer.hpp"
#include "optimizer/rules/limit/limit_pushdown.hpp"
#include "optimizer/rules/predicate/empty_result_pullup.hpp"
#include "optimizer/rules/predicate/filter_pushdown.hpp"
#include "optimizer/rules/predicate/join_predicate_extraction.hpp"
#include "optimizer/rules/predicate/predicate_ordering.hpp"
#include "optimizer/rules/predicate/predicate_propagation.hpp"
#include "optimizer/rules/predicate/scan_filter_folding.hpp"
#include "optimizer/rules/predicate/semi_join_simplification.hpp"
#include "optimizer/rules/projection/empty_projection_elimination.hpp"
#include "optimizer/rules/simplification/constant_simplification.hpp"
#include "optimizer/rules/subquery/onetime_gate_extraction.hpp"
#include "optimizer/rules/subquery/single_join_placement.hpp"
#include "optimizer/rules/window/window_rank_pushdown.hpp"
#include "optimizer/statistics/cardinality_estimator.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace yaap {

namespace {

struct PlanShapeFlags {
	bool has_filter = false;
	bool has_projection = false;
	bool has_window = false;
	bool has_limit = false;
	bool has_aggregate = false;
	bool has_partitioned_get = false;
	bool has_join_or_cross = false;
	bool has_mark_join = false;
	bool has_outer_join = false;
	bool has_semi_or_anti = false;
	bool has_single_join = false;
	bool has_join_conditions = false;
};

void
AccumulatePlanShapeFlags(const LogicalOperator *op, PlanShapeFlags &f) noexcept
{
	if (op == nullptr) {
		return;
	}
	switch (op->type) {
		case LogicalOperatorType::LOGICAL_FILTER:
			f.has_filter = true;
			break;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			f.has_projection = true;
			break;
		case LogicalOperatorType::LOGICAL_WINDOW:
			f.has_window = true;
			break;
		case LogicalOperatorType::LOGICAL_LIMIT:
			f.has_limit = true;
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
			f.has_aggregate = true;
			break;
		case LogicalOperatorType::LOGICAL_GET: {
			const auto &get = static_cast<const LogicalGet &>(*op);
			if (!get.filters.empty()) {
				f.has_filter = true;
			}
			if (get.is_partitioned && !get.partitions.empty()) {
				f.has_partitioned_get = true;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			f.has_join_or_cross = true;
			break;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			f.has_join_or_cross = true;
			const auto &j = static_cast<const LogicalComparisonJoin &>(*op);
			if (!j.conditions.empty()) {
				f.has_join_conditions = true;
			}
			switch (j.join_type) {
				case JOIN_MARK:
					f.has_mark_join = true;
					break;
				case JOIN_LEFT:
				case JOIN_RIGHT:
				case JOIN_FULL:
					f.has_outer_join = true;
					break;
				case JOIN_SEMI:
				case JOIN_ANTI:
					f.has_semi_or_anti = true;
					break;
				case JOIN_SINGLE:
					f.has_single_join = true;
					break;
				default:
					break;
			}
			break;
		}
		default:
			break;
	}
	for (const auto &child : op->children) {
		AccumulatePlanShapeFlags(child.get(), f);
	}
}

PlanShapeFlags
ScanPlanShapeFlags(const LogicalOperator *root) noexcept
{
	PlanShapeFlags flags{};
	AccumulatePlanShapeFlags(root, flags);
	return flags;
}

void
PrunePartitionsInPlan(LogicalOperator *op, const PartitionPruner *partition_pruner)
{
	if (op == nullptr || partition_pruner == nullptr) {
		return;
	}
	if (op->type == LogicalOperatorType::LOGICAL_GET) {
		auto &get = static_cast<LogicalGet &>(*op);
		if (get.is_partitioned && !get.partitions.empty() && !get.filters.empty()) {
			auto pruned = partition_pruner->PruneLogicalGet(get);
			if (pruned.size() < get.partitions.size()) {
				size_t total_rows = 0;
				for (const auto &leaf : pruned) {
					total_rows += leaf.estimated_cardinality;
				}
				get.partitions = std::move(pruned);
				get.SetBaseCardinality(get.partitions.empty() ? 0 : std::max<size_t>(1, total_rows));
			}
		}
	}
	for (auto &child : op->children) {
		PrunePartitionsInPlan(child.get(), partition_pruner);
	}
}

}  // namespace

void
LogicalOptimizer::RunOptimizer(OptimizerPass pass,
							   OptimizerRule &rule,
							   std::unique_ptr<LogicalOperator> &plan)
{
	if (!plan || rule.Pass() != pass) {
		return;
	}
	plan = rule.Optimize(std::move(plan));
}

std::unique_ptr<LogicalOperator>
LogicalOptimizer::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan) {
		return nullptr;
	}

	/*
	 * Compute the high-water TableIndex once and thread the shared monotonic
	 * counter through all TableIndex-allocating optimizer passes
	 * (OnetimeGateExtraction, WindowRankPushdown, EagerAggregation,
	 * ScalarAggregateFusion, CorrelatedAggregateReuse,
	 * SelfJoinAggregateRewrite, and CommonSubplanElimination).
	 */
	size_t next_table_index = FindMaxTableIndex(plan.get()) + 1;

	ConstantSimplification constant_simplification;
	MarkJoinSimplification mark_join_simplification;
	OuterJoinSimplification outer_join_simplification;
	JoinPredicateExtraction join_predicate_extraction;
	FilterPushdown filter_pushdown;
	OnetimeGateExtraction onetime_gate_extraction(&next_table_index);
	SingleJoinPlacement single_join_placement;
	EmptyResultPullup empty_result_pullup;
	PredicatePropagation predicate_propagation;
	WindowRankPushdown window_rank_pushdown(&next_table_index);
	ScanFilterFolding scan_filter_folding;
	RemoveUnusedColumns remove_unused_columns;
	EmptyProjectionElimination empty_projection_elimination;
	SemiJoinSimplification semi_join_simplification;
	LimitPushdown limit_pushdown;
	ResidualJoinFilterFolding residual_join_filter_folding;
	PredicateOrdering predicate_ordering;

	PlanShapeFlags shape = ScanPlanShapeFlags(plan.get());
	auto run_pass = [&](bool applicable, OptimizerPass pass, OptimizerRule &rule) {
		if (!applicable || !plan) {
			return;
		}
		RunOptimizer(pass, rule, plan);
		shape = ScanPlanShapeFlags(plan.get());
	};

	/* Phase 1: Initial expression simplification, join reduction, predicate pushdown & subquery placement. */
	run_pass(true, OptimizerPass::CONSTANT_SIMPLIFICATION, constant_simplification);
	run_pass(shape.has_mark_join, OptimizerPass::MARK_JOIN_SIMPLIFICATION, mark_join_simplification);
	run_pass(shape.has_outer_join, OptimizerPass::OUTER_JOIN_SIMPLIFICATION, outer_join_simplification);
	run_pass(shape.has_join_or_cross && shape.has_filter,
			 OptimizerPass::JOIN_PREDICATE_EXTRACTION, join_predicate_extraction);
	run_pass(shape.has_filter || shape.has_join_conditions,
			 OptimizerPass::FILTER_PUSHDOWN, filter_pushdown);
	run_pass(true, OptimizerPass::CONSTANT_SIMPLIFICATION, constant_simplification);
	run_pass(shape.has_mark_join, OptimizerPass::MARK_JOIN_SIMPLIFICATION, mark_join_simplification);
	run_pass(shape.has_outer_join, OptimizerPass::OUTER_JOIN_SIMPLIFICATION, outer_join_simplification);
	run_pass(shape.has_filter && (shape.has_projection || shape.has_single_join),
			 OptimizerPass::ONETIME_GATE_EXTRACTION, onetime_gate_extraction);
	run_pass(shape.has_single_join && shape.has_filter,
			 OptimizerPass::SINGLE_JOIN_PLACEMENT, single_join_placement);
	run_pass(shape.has_filter || shape.has_join_conditions,
			 OptimizerPass::FILTER_PUSHDOWN, filter_pushdown);
	run_pass(true, OptimizerPass::CONSTANT_SIMPLIFICATION, constant_simplification);
	run_pass(shape.has_filter || shape.has_join_conditions,
			 OptimizerPass::FILTER_PUSHDOWN, filter_pushdown);
	run_pass(shape.has_join_or_cross && shape.has_filter,
			 OptimizerPass::JOIN_PREDICATE_EXTRACTION, join_predicate_extraction);

	/* Phase 2: Equivalence & cross-side constant propagation, contradiction pruning & window rank bounds. */
	run_pass(shape.has_filter || shape.has_join_conditions,
			 OptimizerPass::PREDICATE_PROPAGATION, predicate_propagation);
	run_pass(shape.has_filter || shape.has_join_conditions,
			 OptimizerPass::FILTER_PUSHDOWN, filter_pushdown);
	run_pass(true, OptimizerPass::EMPTY_RESULT_PULLUP, empty_result_pullup);
	run_pass(shape.has_window, OptimizerPass::WINDOW_RANK_PUSHDOWN, window_rank_pushdown);

	/* Phase 3: Scan filter folding, column & pass-through projection pruning, semi-join & partition pruning. */
	run_pass(shape.has_filter, OptimizerPass::SCAN_FILTER_FOLDING, scan_filter_folding);
	run_pass(true, OptimizerPass::REMOVE_UNUSED_COLUMNS, remove_unused_columns);
	run_pass(shape.has_projection, OptimizerPass::EMPTY_PROJECTION_ELIMINATION, empty_projection_elimination);
	run_pass(shape.has_filter, OptimizerPass::SCAN_FILTER_FOLDING, scan_filter_folding);
	run_pass(shape.has_semi_or_anti || shape.has_mark_join,
			 OptimizerPass::SEMI_JOIN_SIMPLIFICATION, semi_join_simplification);
	if (shape.has_partitioned_get && partition_pruner_ != nullptr) {
		PrunePartitionsInPlan(plan.get(), partition_pruner_);
	}

	/* Phase 4: Cost-based DP Join Ordering & post-join-order cleanup. */
	CardinalityEstimator cardinality_estimator(stats_provider_);
	if (plan) {
		cardinality_estimator.Estimate(*plan);
	}

	if (shape.has_join_or_cross) {
		JoinOrderOptimizer join_order_optimizer(stats_provider_);
		run_pass(true, OptimizerPass::JOIN_ORDER, join_order_optimizer);
	}

	run_pass(shape.has_outer_join, OptimizerPass::OUTER_JOIN_SIMPLIFICATION, outer_join_simplification);
	run_pass(shape.has_filter || shape.has_join_conditions,
			 OptimizerPass::FILTER_PUSHDOWN, filter_pushdown);
	run_pass(shape.has_filter && (shape.has_projection || shape.has_single_join),
			 OptimizerPass::ONETIME_GATE_EXTRACTION, onetime_gate_extraction);
	run_pass(shape.has_single_join && shape.has_filter,
			 OptimizerPass::SINGLE_JOIN_PLACEMENT, single_join_placement);
	run_pass(shape.has_filter || shape.has_join_conditions,
			 OptimizerPass::FILTER_PUSHDOWN, filter_pushdown);
	run_pass(true, OptimizerPass::EMPTY_RESULT_PULLUP, empty_result_pullup);
	run_pass(shape.has_window, OptimizerPass::WINDOW_RANK_PUSHDOWN, window_rank_pushdown);
	run_pass(shape.has_filter, OptimizerPass::SCAN_FILTER_FOLDING, scan_filter_folding);
	run_pass(shape.has_semi_or_anti || shape.has_mark_join,
			 OptimizerPass::SEMI_JOIN_SIMPLIFICATION, semi_join_simplification);
	if (shape.has_partitioned_get && partition_pruner_ != nullptr) {
		PrunePartitionsInPlan(plan.get(), partition_pruner_);
	}

	if (plan) {
		cardinality_estimator.Estimate(*plan);
		next_table_index = std::max(next_table_index, FindMaxTableIndex(plan.get()) + 1);
	}

	/* Phase 5: Aggregation rewrites & Common Subplan Elimination. */
	if (shape.has_aggregate && shape.has_join_or_cross) {
		EagerAggregation eager_aggregation(stats_provider_, &next_table_index);
		run_pass(true, OptimizerPass::EAGER_AGGREGATION, eager_aggregation);
		if (plan) {
			cardinality_estimator.Estimate(*plan);
		}
	}

	if (shape.has_aggregate && shape.has_join_or_cross) {
		ScalarAggregateFusion scalar_aggregate_fusion(&next_table_index);
		run_pass(true, OptimizerPass::SCALAR_AGGREGATE_FUSION, scalar_aggregate_fusion);
	}

	if (shape.has_aggregate && shape.has_join_or_cross) {
		CorrelatedAggregateReuse correlated_aggregate_reuse(&next_table_index);
		run_pass(true, OptimizerPass::CORRELATED_AGGREGATE_REUSE, correlated_aggregate_reuse);
	}

	if (shape.has_aggregate && shape.has_join_or_cross) {
		SelfJoinAggregateRewrite self_join_aggregate_rewrite(&next_table_index);
		run_pass(true, OptimizerPass::SELF_JOIN_AGGREGATE_REWRITE, self_join_aggregate_rewrite);
	}

	if (shape.has_join_or_cross) {
		CommonSubplanElimination common_subplan_elimination(&next_table_index);
		run_pass(true, OptimizerPass::COMMON_SUBPLAN_ELIMINATION, common_subplan_elimination);
	}

	/* Phase 6: Final constant simplification, scan/partition folding, limit pushdown, projection cleanup, residual join folding & cost ordering. */
	run_pass(true, OptimizerPass::CONSTANT_SIMPLIFICATION, constant_simplification);
	run_pass(shape.has_filter || shape.has_join_conditions,
			 OptimizerPass::FILTER_PUSHDOWN, filter_pushdown);
	run_pass(shape.has_filter, OptimizerPass::SCAN_FILTER_FOLDING, scan_filter_folding);
	if (shape.has_partitioned_get && partition_pruner_ != nullptr) {
		PrunePartitionsInPlan(plan.get(), partition_pruner_);
	}
	run_pass(true, OptimizerPass::EMPTY_RESULT_PULLUP, empty_result_pullup);
	run_pass(shape.has_window, OptimizerPass::WINDOW_RANK_PUSHDOWN, window_rank_pushdown);
	run_pass(shape.has_limit, OptimizerPass::LIMIT_PUSHDOWN, limit_pushdown);
	run_pass(true, OptimizerPass::REMOVE_UNUSED_COLUMNS, remove_unused_columns);
	run_pass(shape.has_projection, OptimizerPass::EMPTY_PROJECTION_ELIMINATION, empty_projection_elimination);
	run_pass(shape.has_join_or_cross && shape.has_filter,
			 OptimizerPass::RESIDUAL_JOIN_FILTER_FOLDING, residual_join_filter_folding);
	run_pass(shape.has_filter || shape.has_join_conditions,
			 OptimizerPass::PREDICATE_ORDERING, predicate_ordering);

	if (plan) {
		cardinality_estimator.Estimate(*plan);
	}

	return plan;
}

}  // namespace yaap
