#include "optimizer/planner/logical_planner.hpp"

#include "optimizer/analysis/logical_plan_verifier.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/planner/decorrelation/decorrelate_dependent_join.hpp"
#include "optimizer/planner/lowering/algebraic_plan_lowering.hpp"
#include "optimizer/planner/lowering/delim_join_cleanup.hpp"
#include "optimizer/planner/lowering/dependent_join_preparation.hpp"
#include "optimizer/planner/lowering/grouping_sets_lowering.hpp"
#include "optimizer/planner/lowering/subquery_plan_lowering.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rewrite/column_pruning_rewriter.hpp"
#include "optimizer/rewrite/constant_null_folding.hpp"
#include "optimizer/rewrite/constant_propagation.hpp"
#include "optimizer/rewrite/mark_join_normalization.hpp"
#include "optimizer/rewrite/semi_join_simplification.hpp"
#include "optimizer/statistics/cardinality_estimator.hpp"
#include "optimizer/trace_logger.hpp"

#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>

namespace yaap {

namespace {

constexpr size_t MAX_PLANNER_NORMALIZATION_ROUNDS = 8;
constexpr size_t MAX_SUBQUERY_CLEANUP_ITERATIONS = 8;

const char *
PlannerPassName(PlannerPass pass) noexcept
{
	switch (pass) {
		case PlannerPass::DECORRELATE_DEPENDENT_JOIN:
			return "LogicalPlanner::DECORRELATE_DEPENDENT_JOIN";
		case PlannerPass::EXISTS_STYLE_MARK_CLEANUP:
			return "LogicalPlanner::EXISTS_STYLE_MARK_CLEANUP";
		case PlannerPass::REDUNDANT_DELIM_CLEANUP:
			return "LogicalPlanner::REDUNDANT_DELIM_CLEANUP";
	}
	return "LogicalPlanner::UNKNOWN";
}

bool
SubtreeHasUnresolvedDependentJoin(const LogicalOperator *op) noexcept
{
	if (op == nullptr) {
		return false;
	}
	if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
		if (static_cast<const LogicalComparisonJoin *>(op)->IsDependent()) {
			return true;
		}
	}
	for (const auto &ch : op->children) {
		if (SubtreeHasUnresolvedDependentJoin(ch.get())) {
			return true;
		}
	}
	return false;
}

}  // namespace

void
LogicalPlanner::RunPass(PlannerPass pass,
						std::unique_ptr<LogicalOperator> &plan,
						bool &changed)
{
	if (!plan) {
		return;
	}

	switch (pass) {
		case PlannerPass::DECORRELATE_DEPENDENT_JOIN: {
			DecorrelateDependentJoin decorrelate_dependent_join(stats_provider_);
			plan = decorrelate_dependent_join.Optimize(std::move(plan), &changed);
			break;
		}
		case PlannerPass::EXISTS_STYLE_MARK_CLEANUP:
			plan = NormalizeExistsStyleMarkJoins(std::move(plan), &changed);
			break;
		case PlannerPass::REDUNDANT_DELIM_CLEANUP:
			plan = CleanupRedundantDelimJoins(std::move(plan), &changed);
			break;
	}
	if (plan && ShouldVerify()) {
		LogicalPlanVerifyOptions opts{};
		opts.level = InvariantLevel::Always;
		VerifyLogicalPlan(*plan, PlannerPassName(pass), opts);
	}
}

void
LogicalPlanner::RunSubqueryCleanupLoop(std::unique_ptr<LogicalOperator> &plan,
									   bool &changed)
{
	if (!plan) {
		return;
	}
	std::unordered_set<LogicalPlanSignature, LogicalPlanSignatureHash> seen_signatures;
	LogicalPlanSignature prev_sig = ComputeLogicalPlanSignature(*plan);
	seen_signatures.insert(prev_sig);

	for (size_t iteration = 0; iteration < MAX_SUBQUERY_CLEANUP_ITERATIONS; ++iteration) {
		bool iteration_changed = false;
		RunPass(PlannerPass::EXISTS_STYLE_MARK_CLEANUP, plan, iteration_changed);
		RunPass(PlannerPass::REDUNDANT_DELIM_CLEANUP, plan, iteration_changed);
		if (!plan) {
			return;
		}
		const LogicalPlanSignature cur_sig = ComputeLogicalPlanSignature(*plan);
		if (cur_sig == prev_sig) {
			return;
		}
		changed = true;
		if (!seen_signatures.insert(cur_sig).second) {
			if (OptimizerTraceEnabled()) {
				OptimizerTraceLog("yaap: logical-planner subquery cleanup detected plan oscillation at iteration " +
								  std::to_string(iteration + 1));
			}
			if (ShouldVerify()) {
				throw InternalPlanInvariantException(
					"LogicalPlanner::RunSubqueryCleanupLoop detected plan oscillation at iteration " +
					std::to_string(iteration + 1));
			}
			return;
		}
		prev_sig = cur_sig;
	}
	if (OptimizerTraceEnabled()) {
		OptimizerTraceLog("yaap: logical-planner subquery cleanup reached iteration cap (" +
						  std::to_string(MAX_SUBQUERY_CLEANUP_ITERATIONS) + ")");
	}
	if (ShouldVerify()) {
		throw InternalPlanInvariantException(
			"LogicalPlanner::RunSubqueryCleanupLoop did not converge within " +
			std::to_string(MAX_SUBQUERY_CLEANUP_ITERATIONS) + " iterations");
	}
}

std::unique_ptr<LogicalOperator>
LogicalPlanner::Normalize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan) {
		return nullptr;
	}

	const LogicalRootSchema input_root_schema = CaptureLogicalRootSchema(*plan);
	if (ShouldVerify()) {
		LogicalPlanVerifyOptions opts{};
		opts.level = InvariantLevel::Always;
		VerifyLogicalPlan(*plan, "LogicalPlanner::Input", opts);
	}

	/*
	 * Prune dead projection outputs up front and fold constant/NULL short-circuit
	 * branches before lowering subqueries, GROUPING SETS, and algebraic operators.
	 */
	plan = PruneUnusedColumnsInPlan(std::move(plan), /*allow_unsafe_single_prune=*/true);
	if (!plan) {
		return nullptr;
	}
	FoldConstantNullExpressionsInPlan(plan.get());

	size_t next_table_index = FindMaxTableIndex(plan.get()) + 1;
	LowerSubqueriesInPlan(plan, next_table_index);
	if (plan && ShouldVerify()) {
		LogicalPlanVerifyOptions opts{};
		opts.level = InvariantLevel::Always;
		VerifyLogicalPlan(*plan, "LogicalPlanner::LowerSubqueries", opts);
	}
	LowerGroupingSetsInPlan(plan, next_table_index);
	if (plan && ShouldVerify()) {
		LogicalPlanVerifyOptions opts{};
		opts.level = InvariantLevel::Always;
		VerifyLogicalPlan(*plan, "LogicalPlanner::LowerGroupingSets", opts);
	}
	LowerAlgebraicConstructsInPlan(plan, next_table_index);
	if (plan && ShouldVerify()) {
		LogicalPlanVerifyOptions opts{};
		opts.level = InvariantLevel::Always;
		VerifyLogicalPlan(*plan, "LogicalPlanner::LowerAlgebraic", opts);
	}
	plan = PruneUnusedColumnsInPlan(std::move(plan), /*allow_unsafe_single_prune=*/false);
	if (!plan) {
		return nullptr;
	}

	CardinalityEstimator cardinality_estimator(stats_provider_);
	std::unordered_set<LogicalPlanSignature, LogicalPlanSignatureHash> seen_signatures;
	LogicalPlanSignature prev_sig = ComputeLogicalPlanSignature(*plan);
	seen_signatures.insert(prev_sig);
	bool converged = false;
	for (size_t iteration = 0; iteration < MAX_PLANNER_NORMALIZATION_ROUNDS; ++iteration) {
		if (!plan) {
			converged = true;
			break;
		}
		bool iteration_changed = false;
		(void) PropagateNonNullableProjectionConstants(plan.get(), iteration_changed);
		FoldConstantNullExpressionsInPlan(plan.get());
		PruneConstantOrderKeysInPlan(plan);
		RunPass(PlannerPass::EXISTS_STYLE_MARK_CLEANUP, plan, iteration_changed);
		plan = PruneUnusedColumnsInPlan(std::move(plan));
		if (!plan) {
			converged = true;
			break;
		}
		cardinality_estimator.Estimate(*plan);

		std::map<BindingKey, ColumnBinding> lifted_replacements;
		const std::set<size_t> empty_outer_tables;
		bool prep_changed = false;
		PrepareDependentJoinsForDecorrelation(
			plan, empty_outer_tables, lifted_replacements, prep_changed);
		if (prep_changed) {
			iteration_changed = true;
		}
		if (!lifted_replacements.empty()) {
			RemapPlanColumnBindings(plan.get(), lifted_replacements);
		}
		bool bound_changed = false;
		BoundAllSemiAntiMarkUnusedBranches(plan, bound_changed);
		if (bound_changed) {
			iteration_changed = true;
		}
		if (prep_changed || !lifted_replacements.empty() || bound_changed) {
			plan = PruneUnusedColumnsInPlan(std::move(plan));
			if (!plan) {
				converged = true;
				break;
			}
			cardinality_estimator.Estimate(*plan);
			if (ShouldVerify()) {
				LogicalPlanVerifyOptions opts{};
				opts.level = InvariantLevel::Always;
				VerifyLogicalPlan(*plan, "LogicalPlanner::PrepareDependentJoins", opts);
			}
		}

		RunPass(PlannerPass::DECORRELATE_DEPENDENT_JOIN, plan, iteration_changed);
		RunSubqueryCleanupLoop(plan, iteration_changed);
		if (!plan) {
			converged = true;
			break;
		}
		const LogicalPlanSignature cur_sig = ComputeLogicalPlanSignature(*plan);
		if (cur_sig == prev_sig) {
			converged = true;
			break;
		}
		if (!seen_signatures.insert(cur_sig).second) {
			if (OptimizerTraceEnabled()) {
				OptimizerTraceLog("yaap: logical-planner normalization detected plan oscillation at round " +
								  std::to_string(iteration + 1));
			}
			if (ShouldVerify()) {
				throw InternalPlanInvariantException(
					"LogicalPlanner::Normalize detected plan oscillation at round " +
					std::to_string(iteration + 1));
			}
			converged = true;
			break;
		}
		prev_sig = cur_sig;
	}
	if (!converged) {
		if (OptimizerTraceEnabled()) {
			OptimizerTraceLog("yaap: logical-planner normalization reached round cap (" +
							  std::to_string(MAX_PLANNER_NORMALIZATION_ROUNDS) + ")");
		}
		if (ShouldVerify()) {
			throw InternalPlanInvariantException(
				"LogicalPlanner::Normalize did not converge within " +
				std::to_string(MAX_PLANNER_NORMALIZATION_ROUNDS) + " rounds");
		}
	}
	plan = PruneUnusedColumnsInPlan(std::move(plan));
	if (SubtreeHasUnresolvedDependentJoin(plan.get())) {
		throw UnsupportedQueryException(
			"Unsupported query shape: un-decorrelated dependent join after logical normalization");
	}
	if (plan) {
		AssertLogicalRootSchemaCompatible(
			input_root_schema, CaptureLogicalRootSchema(*plan), "LogicalPlanner::Normalize");
		if (ShouldVerify()) {
			LogicalPlanVerifyOptions opts{};
			opts.level = InvariantLevel::Executable;
			VerifyLogicalPlan(*plan, "LogicalPlanner::Normalize", opts);
		}
	}
	return plan;
}

}  // namespace yaap
