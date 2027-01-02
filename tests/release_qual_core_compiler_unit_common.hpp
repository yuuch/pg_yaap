#ifndef RELEASE_QUAL_CORE_COMPILER_UNIT_COMMON_HPP
#define RELEASE_QUAL_CORE_COMPILER_UNIT_COMMON_HPP

#include "types/varnumeric_compare.hpp"
/*
 * tests/release_qual_core_compiler_unit.cpp
 *
 * Release Qualification C++ unit tests covering:
 *  1. FrozenCompiledPlan true relocation, destruction of compile-time objects,
 *     byte-for-byte immutability, multi-worker independent state attach,
 *     repeated execution with distinct runtime parameters, and bounds/alignment checks.
 *  2. DataChunk<2048> capacity boundaries (0, 1, 2, N-1, N, and multi-chunk N+1..2N+1),
 *     non-contiguous & duplicate selection vectors, reset/reuse without stale state,
 *     and string heap ownership after source chunk destruction.
 *  3. Optimizer logical rewrite & physical planning invariants (FilterPushdown,
 *     RemoveUnusedColumns, PredicatePropagation, JoinOrderOptimizer with MockStatsProvider,
 *     and Outer Join NULL-extension filter safety).
 *  4. Aggregate state kernel combine-order and partition-split invariance across
 *     single-batch vs multi-partition combines.
 */

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "eval/eval_batch.hpp"
#include "optimizer/planner/lowering/dependent_join_preparation.hpp"
#include "optimizer/rewrite/semi_join_simplification.hpp"
#include "expression/expr_compiler.hpp"
#include "expression/expr_executor.hpp"
#include "expression/expression.hpp"
#include "functions/function_registry.hpp"
#include "functions/kernels/agg_state_kernels.hpp"
#include "optimizer/access_path_provider.hpp"
#include "optimizer/physical/access_path_cost_model.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_identity.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/logical_plan_verifier.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/physical/physical_plan_validator.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/physical/physical_capability_validator.hpp"
#include "optimizer/physical/physical_operator_selection.hpp"
#include "optimizer/physical/physical_plan_cost.hpp"
#include "optimizer/physical/physical_plan_generator.hpp"
#include "optimizer/physical/physical_plan_normalizer.hpp"
#include "optimizer/physical/access_path_selection.hpp"
#include "optimizer/physical/physical_planner.hpp"
#include "optimizer/planner/decorrelation/decorrelate_dependent_join.hpp"
#include "optimizer/planner/decorrelation/decorrelate_rewrite_utils.hpp"
#include "optimizer/planner/lowering/algebraic_plan_lowering.hpp"
#include "optimizer/planner/lowering/delim_join_cleanup.hpp"
#include "optimizer/planner/lowering/grouping_sets_lowering.hpp"
#include "optimizer/planner/lowering/subquery_plan_lowering.hpp"
#include "optimizer/partition_pruner.hpp"
#include "optimizer/planner/logical_planner.hpp"
#include "optimizer/rewrite/column_pruning_rewriter.hpp"
#include "optimizer/rewrite/constant_null_folding.hpp"
#include "optimizer/rewrite/constant_propagation.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/rewrite/mark_join_normalization.hpp"
#include "optimizer/rules/aggregation/correlated_aggregate_reuse.hpp"
#include "optimizer/rules/aggregation/eager_aggregation.hpp"
#include "optimizer/rules/aggregation/scalar_aggregate_fusion.hpp"
#include "optimizer/rules/aggregation/self_join_aggregate_rewrite.hpp"
#include "optimizer/rules/column_pruning.hpp"
#include "optimizer/rules/common_subplan/common_subplan_elimination.hpp"
#include "optimizer/rules/join_order/join_order_optimizer.hpp"
#include "optimizer/rules/logical_optimizer.hpp"
#include "optimizer/rewrite/empty_result_rewriter.hpp"
#include "optimizer/rewrite/projection_inlining.hpp"
#include "optimizer/rules/join/mark_join_simplification.hpp"
#include "optimizer/rules/join/outer_join_simplification.hpp"
#include "optimizer/rules/join/residual_join_filter_folding.hpp"
#include "optimizer/rules/limit/limit_pushdown.hpp"
#include "optimizer/rules/predicate/empty_result_pullup.hpp"
#include "optimizer/rules/projection/empty_projection_elimination.hpp"
#include "optimizer/rules/simplification/constant_simplification.hpp"
#include "optimizer/rules/subquery/single_join_placement.hpp"
#include "optimizer/rules/predicate/filter_pushdown.hpp"
#include "optimizer/rules/predicate/predicate_ordering.hpp"
#include "optimizer/rules/predicate/predicate_propagation.hpp"
#include "optimizer/rules/predicate/scan_filter_folding.hpp"
#include "optimizer/rules/predicate/semi_join_simplification.hpp"
#include "optimizer/rules/window/window_rank_pushdown.hpp"
#include "optimizer/statistics/cardinality_estimator.hpp"
#include "optimizer/statistics/relation_statistics.hpp"
#include "optimizer/trace_logger.hpp"
#include "compiler/pipeline_compiler.hpp"
#include "compiler/pipeline_graph_builder.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "runtime/plan/compiled_plan_header.hpp"
#include "types/decimal.hpp"
#include "types/logical_type.hpp"
#include "vector/data_chunk.hpp"

namespace {

using namespace yaap::core;

inline uint64_t
Fnv1aBytes(const void *data, size_t len) noexcept
{
	const auto *p = static_cast<const uint8_t *>(data);
	uint64_t h = 14695981039346656037ULL;
	for (size_t i = 0; i < len; ++i)
	{
		h ^= static_cast<uint64_t>(p[i]);
		h *= 1099511628211ULL;
	}
	return h;
}

struct alignas(64) QualPlanHeader {
	uint32_t            magic;
	uint32_t            version;
	uint32_t            total_bytes;
	uint32_t            pipeline_count;
	RelOffset           meta_offset;
	RelSlice<uint32_t>  pipeline_ids;
	FlatExprProgramDesc param_add_prog;
	FlatExprProgramDesc case_shortcircuit_prog;
};

struct QualPlanMeta {
	uint32_t output_cols;
	uint32_t param_count;
	uint64_t plan_tag;
};


}  // namespace

void TestFrozenPlanRelocationImmutabilityAndMultiWorkerAttach();
void TestDataChunkBoundarySizesReuseAndOwnership();
void TestOptimizerRewriteInvariants();
void TestAggregateCombinePartitionInvariance();
void TestClickHousePrewhereAndDictionaryDomainOptimizations();
void TestKernelReviewOptimizerFixes();
void TestCrossScaleDecimalComparisonNoOverflowAndSliceCapacity();
void TestSqlsmithBugfixRegressions();
void TestSqlsmithArchitecturalRemediation20261214();
void TestSqlsmithRun49334757102Remediation();
void TestConstantOrderPruningAndDistinctProp();
void TestOptimizerArchitectureRefactorInvariants();
void TestSqlsmithRun49517828515Remediation();
void TestSqlsmithRun49589314924Remediation();
void TestSqlsmithRun49844975630Remediation();
void TestPhysicalPlanValidatorUnsupportedVsInvariant();
void TestSqlsmithRun50274457533Remediation();
void TestSqlsmithRuns50778731128And50844617547Remediation();
void TestSqlsmithOpenIssues147To152Remediation();
void TestSqlsmithRun51108224250Remediation();
void TestPostPr166ArchitectureCleanupRegressions();
void TestSingleResponsibilityOptimizerPassDecoupling();
void TestRound2HostBoundaryAndTypedSemanticsInvariants();
void TestVarNumericCompareAndHash();
void TestStandaloneExecutorCompilerWithoutPgHeaders();
void TestAggregateHavingPushdownAndSingleJoinPlacement();
void TestTpcdsQ14AndQ23OptimizerFixes();
void TestSqlsmithRun52136697312Remediation();
void TestOptimizerAuditReviews1And2Remediation();
void TestOptimizerVerificationAndPassControls();
void TestOptimizerAuditM3Invariants();
void TestOptimizerAuditM4TraceDiff();
void TestOptimizerAuditR3PassFrameworkAndPhysicalPipeline();
void TestOptimizerAuditReviewFixes();
void TestOptimizerCorrectnessAuditFixes();
void TestPr274To276ReviewFixRegressions();
void TestSqlsmithRun52499328693Remediation();
void TestSqlsmithRun52562551095Remediation();
void TestCompiledPlanVerifierAndGraphInvariants();
void TestSqlsmithRun52729176724Remediation();
void TestSqlsmithRun52790298479Remediation();
void TestPr323ThinQueryBinderReviewFixes();
void TestPostBatch4ReviewRemediation();
void TestDepgifyBatch5ThinBinderAndOptimizerLowering();
void TestPostPr375DepgifyAuditFixes();

#endif  // RELEASE_QUAL_CORE_COMPILER_UNIT_COMMON_HPP
