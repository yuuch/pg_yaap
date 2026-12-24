#include "optimizer/rules/logical_optimizer.hpp"

#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/rewrite/constant_null_folding.hpp"
#include "optimizer/rewrite/constant_propagation.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/rules/aggregation/correlated_aggregate_reuse.hpp"
#include "optimizer/rules/aggregation/eager_aggregation.hpp"
#include "optimizer/rules/aggregation/scalar_aggregate_fusion.hpp"
#include "optimizer/rules/aggregation/self_join_aggregate_rewrite.hpp"
#include "optimizer/rules/column_pruning.hpp"
#include "optimizer/rules/common_subplan/common_subplan_elimination.hpp"
#include "optimizer/rules/join_order/join_order_optimizer.hpp"
#include "optimizer/rules/predicate/filter_pushdown.hpp"
#include "optimizer/rules/predicate/join_predicate_extraction.hpp"
#include "optimizer/rules/predicate/predicate_propagation.hpp"
#include "optimizer/rules/predicate/scan_filter_folding.hpp"
#include "optimizer/rules/predicate/semi_join_simplification.hpp"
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
	 * (FilterPushdown, WindowRankPushdown, EagerAggregation,
	 * ScalarAggregateFusion, CorrelatedAggregateReuse,
	 * SelfJoinAggregateRewrite, and CommonSubplanElimination).
	 */
	size_t next_table_index = FindMaxTableIndex(plan.get()) + 1;

	JoinPredicateExtraction join_predicate_extraction;
	RunOptimizer(OptimizerPass::JOIN_PREDICATE_EXTRACTION, join_predicate_extraction, plan);

	FilterPushdown filter_pushdown(&next_table_index);
	WindowRankPushdown window_rank_pushdown(&next_table_index);
	RunOptimizer(OptimizerPass::FILTER_PUSHDOWN, filter_pushdown, plan);
	RunOptimizer(OptimizerPass::JOIN_PREDICATE_EXTRACTION, join_predicate_extraction, plan);

	PredicatePropagation predicate_propagation;
	RunOptimizer(OptimizerPass::PREDICATE_PROPAGATION, predicate_propagation, plan);

	/*
	 * Push newly propagated predicates down, detect cross-table contradictions
	 * (e.g. a = 5000 AND a = b AND b <> 5000), and derive window rank bounds /
	 * unordered cross-product caps before column pruning and cardinality estimation.
	 */
	RunOptimizer(OptimizerPass::FILTER_PUSHDOWN, filter_pushdown, plan);
	RunOptimizer(OptimizerPass::WINDOW_RANK_PUSHDOWN, window_rank_pushdown, plan);

	ScanFilterFolding scan_filter_folding;
	RunOptimizer(OptimizerPass::SCAN_FILTER_FOLDING, scan_filter_folding, plan);

	RemoveUnusedColumns remove_unused_columns;
	RunOptimizer(OptimizerPass::REMOVE_UNUSED_COLUMNS, remove_unused_columns, plan);

	/*
	 * Column pruning can expose new FILTER -> GET shapes after the initial
	 * pushdown/folding pass. Fold once more so later cardinality/join-order
	 * work does not double-count scan-local predicates.
	 */
	RunOptimizer(OptimizerPass::SCAN_FILTER_FOLDING, scan_filter_folding, plan);

	SemiJoinSimplification semi_join_simplification;
	RunOptimizer(OptimizerPass::SEMI_JOIN_SIMPLIFICATION, semi_join_simplification, plan);

	/*
	 * Prune static partitions on LogicalGet right after scan-filter folding so
	 * CardinalityEstimator and JoinOrderOptimizer observe surviving-partition
	 * cardinalities rather than whole-table cardinalities.
	 */
	PrunePartitionsInPlan(plan.get(), partition_pruner_);

	CardinalityEstimator cardinality_estimator(stats_provider_);
	if (plan) {
		cardinality_estimator.Estimate(*plan);
	}

	JoinOrderOptimizer join_order_optimizer(stats_provider_);
	RunOptimizer(OptimizerPass::JOIN_ORDER, join_order_optimizer, plan);

	/*
	 * Join-order reconstruction can surface residual filters above rebuilt
	 * special joins; push them back to the owning child before physical planning.
	 */
	RunOptimizer(OptimizerPass::FILTER_PUSHDOWN, filter_pushdown, plan);
	RunOptimizer(OptimizerPass::WINDOW_RANK_PUSHDOWN, window_rank_pushdown, plan);
	RunOptimizer(OptimizerPass::SCAN_FILTER_FOLDING, scan_filter_folding, plan);
	RunOptimizer(OptimizerPass::SEMI_JOIN_SIMPLIFICATION, semi_join_simplification, plan);
	PrunePartitionsInPlan(plan.get(), partition_pruner_);

	if (plan) {
		cardinality_estimator.Estimate(*plan);
		next_table_index = std::max(next_table_index, FindMaxTableIndex(plan.get()) + 1);
	}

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

	/*
	 * JoinOrderOptimizer, EagerAggregation, aggregate rewrites, and
	 * CommonSubplanElimination can introduce or expose new Filter/Order ->
	 * constant-Projection shapes after LogicalPlanner finishes. Re-run
	 * constant propagation + folding, final column pruning, and residual
	 * inner-join filter folding here so PhysicalPlanGenerator and
	 * PhysicalPlanNormalizer remain purely physical.
	 */
	bool const_prop_changed = false;
	PropagateNonNullableProjectionConstants(plan.get(), const_prop_changed);
	if (const_prop_changed) {
		FoldConstantNullExpressionsInPlan(plan.get());
		PruneConstantOrderKeysInPlan(plan);
		RunOptimizer(OptimizerPass::FILTER_PUSHDOWN, filter_pushdown, plan);
		RunOptimizer(OptimizerPass::WINDOW_RANK_PUSHDOWN, window_rank_pushdown, plan);
	}

	PushUnorderedLimitsThroughSingleJoins(plan);
	RunOptimizer(OptimizerPass::REMOVE_UNUSED_COLUMNS, remove_unused_columns, plan);
	FoldResidualInnerJoinFiltersInPlan(plan);

	if (plan) {
		cardinality_estimator.Estimate(*plan);
	}

	return plan;
}

}  // namespace yaap
