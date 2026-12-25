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
#include "optimizer/rules/subquery/single_join_placement.hpp"
#include "optimizer/rules/window/window_rank_pushdown.hpp"
#include "optimizer/statistics/cardinality_estimator.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace yaap {

namespace {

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
	 * (SingleJoinPlacement, WindowRankPushdown, EagerAggregation,
	 * ScalarAggregateFusion, CorrelatedAggregateReuse,
	 * SelfJoinAggregateRewrite, and CommonSubplanElimination).
	 */
	size_t next_table_index = FindMaxTableIndex(plan.get()) + 1;

	ConstantSimplification constant_simplification;
	MarkJoinSimplification mark_join_simplification;
	OuterJoinSimplification outer_join_simplification;
	JoinPredicateExtraction join_predicate_extraction;
	FilterPushdown filter_pushdown;
	SingleJoinPlacement single_join_placement(&next_table_index);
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

	/* Phase 1: Initial expression simplification, join reduction, predicate pushdown & subquery placement. */
	RunOptimizer(OptimizerPass::CONSTANT_SIMPLIFICATION, constant_simplification, plan);
	RunOptimizer(OptimizerPass::MARK_JOIN_SIMPLIFICATION, mark_join_simplification, plan);
	RunOptimizer(OptimizerPass::OUTER_JOIN_SIMPLIFICATION, outer_join_simplification, plan);
	RunOptimizer(OptimizerPass::JOIN_PREDICATE_EXTRACTION, join_predicate_extraction, plan);
	RunOptimizer(OptimizerPass::FILTER_PUSHDOWN, filter_pushdown, plan);
	RunOptimizer(OptimizerPass::CONSTANT_SIMPLIFICATION, constant_simplification, plan);
	RunOptimizer(OptimizerPass::MARK_JOIN_SIMPLIFICATION, mark_join_simplification, plan);
	RunOptimizer(OptimizerPass::OUTER_JOIN_SIMPLIFICATION, outer_join_simplification, plan);
	RunOptimizer(OptimizerPass::SINGLE_JOIN_PLACEMENT, single_join_placement, plan);
	RunOptimizer(OptimizerPass::FILTER_PUSHDOWN, filter_pushdown, plan);
	RunOptimizer(OptimizerPass::CONSTANT_SIMPLIFICATION, constant_simplification, plan);
	RunOptimizer(OptimizerPass::FILTER_PUSHDOWN, filter_pushdown, plan);
	RunOptimizer(OptimizerPass::JOIN_PREDICATE_EXTRACTION, join_predicate_extraction, plan);

	/* Phase 2: Equivalence & cross-side constant propagation, contradiction pruning & window rank bounds. */
	RunOptimizer(OptimizerPass::PREDICATE_PROPAGATION, predicate_propagation, plan);
	RunOptimizer(OptimizerPass::FILTER_PUSHDOWN, filter_pushdown, plan);
	RunOptimizer(OptimizerPass::EMPTY_RESULT_PULLUP, empty_result_pullup, plan);
	RunOptimizer(OptimizerPass::WINDOW_RANK_PUSHDOWN, window_rank_pushdown, plan);

	/* Phase 3: Scan filter folding, column & pass-through projection pruning, semi-join & partition pruning. */
	RunOptimizer(OptimizerPass::SCAN_FILTER_FOLDING, scan_filter_folding, plan);
	RunOptimizer(OptimizerPass::REMOVE_UNUSED_COLUMNS, remove_unused_columns, plan);
	RunOptimizer(OptimizerPass::EMPTY_PROJECTION_ELIMINATION, empty_projection_elimination, plan);
	RunOptimizer(OptimizerPass::SCAN_FILTER_FOLDING, scan_filter_folding, plan);
	RunOptimizer(OptimizerPass::SEMI_JOIN_SIMPLIFICATION, semi_join_simplification, plan);
	PrunePartitionsInPlan(plan.get(), partition_pruner_);

	/* Phase 4: Cost-based DP Join Ordering & post-join-order cleanup. */
	CardinalityEstimator cardinality_estimator(stats_provider_);
	if (plan) {
		cardinality_estimator.Estimate(*plan);
	}

	JoinOrderOptimizer join_order_optimizer(stats_provider_);
	RunOptimizer(OptimizerPass::JOIN_ORDER, join_order_optimizer, plan);

	RunOptimizer(OptimizerPass::OUTER_JOIN_SIMPLIFICATION, outer_join_simplification, plan);
	RunOptimizer(OptimizerPass::FILTER_PUSHDOWN, filter_pushdown, plan);
	RunOptimizer(OptimizerPass::SINGLE_JOIN_PLACEMENT, single_join_placement, plan);
	RunOptimizer(OptimizerPass::FILTER_PUSHDOWN, filter_pushdown, plan);
	RunOptimizer(OptimizerPass::EMPTY_RESULT_PULLUP, empty_result_pullup, plan);
	RunOptimizer(OptimizerPass::WINDOW_RANK_PUSHDOWN, window_rank_pushdown, plan);
	RunOptimizer(OptimizerPass::SCAN_FILTER_FOLDING, scan_filter_folding, plan);
	RunOptimizer(OptimizerPass::SEMI_JOIN_SIMPLIFICATION, semi_join_simplification, plan);
	PrunePartitionsInPlan(plan.get(), partition_pruner_);

	if (plan) {
		cardinality_estimator.Estimate(*plan);
		next_table_index = std::max(next_table_index, FindMaxTableIndex(plan.get()) + 1);
	}

	/* Phase 5: Aggregation rewrites & Common Subplan Elimination. */
	EagerAggregation eager_aggregation(stats_provider_, &next_table_index);
	RunOptimizer(OptimizerPass::EAGER_AGGREGATION, eager_aggregation, plan);

	if (plan) {
		cardinality_estimator.Estimate(*plan);
	}

	ScalarAggregateFusion scalar_aggregate_fusion(&next_table_index);
	RunOptimizer(OptimizerPass::SCALAR_AGGREGATE_FUSION, scalar_aggregate_fusion, plan);

	CorrelatedAggregateReuse correlated_aggregate_reuse(&next_table_index);
	RunOptimizer(OptimizerPass::CORRELATED_AGGREGATE_REUSE, correlated_aggregate_reuse, plan);

	SelfJoinAggregateRewrite self_join_aggregate_rewrite(&next_table_index);
	RunOptimizer(OptimizerPass::SELF_JOIN_AGGREGATE_REWRITE, self_join_aggregate_rewrite, plan);

	CommonSubplanElimination common_subplan_elimination(&next_table_index);
	RunOptimizer(OptimizerPass::COMMON_SUBPLAN_ELIMINATION, common_subplan_elimination, plan);

	/* Phase 6: Final constant simplification, scan/partition folding, limit pushdown, projection cleanup, residual join folding & cost ordering. */
	RunOptimizer(OptimizerPass::CONSTANT_SIMPLIFICATION, constant_simplification, plan);
	RunOptimizer(OptimizerPass::FILTER_PUSHDOWN, filter_pushdown, plan);
	RunOptimizer(OptimizerPass::SCAN_FILTER_FOLDING, scan_filter_folding, plan);
	PrunePartitionsInPlan(plan.get(), partition_pruner_);
	RunOptimizer(OptimizerPass::EMPTY_RESULT_PULLUP, empty_result_pullup, plan);
	RunOptimizer(OptimizerPass::WINDOW_RANK_PUSHDOWN, window_rank_pushdown, plan);
	RunOptimizer(OptimizerPass::LIMIT_PUSHDOWN, limit_pushdown, plan);
	RunOptimizer(OptimizerPass::REMOVE_UNUSED_COLUMNS, remove_unused_columns, plan);
	RunOptimizer(OptimizerPass::EMPTY_PROJECTION_ELIMINATION, empty_projection_elimination, plan);
	RunOptimizer(OptimizerPass::RESIDUAL_JOIN_FILTER_FOLDING, residual_join_filter_folding, plan);
	RunOptimizer(OptimizerPass::PREDICATE_ORDERING, predicate_ordering, plan);

	if (plan) {
		cardinality_estimator.Estimate(*plan);
	}

	return plan;
}

}  // namespace yaap
