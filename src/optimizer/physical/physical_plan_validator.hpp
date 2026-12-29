#pragma once

#include "optimizer/analysis/logical_plan_verifier.hpp"
#include "optimizer/physical/physical_plan.hpp"

#include <vector>

namespace yaap {

/*
 * Shared physical-plan one-time-gate predicates consumed across optimizer
 * physical planning and executor pipeline lowering.
 */
bool IsPhysicalExplicitOnetimeGate(const PhysicalOperator &op) noexcept;
bool IsPhysicalDummyGateSubtree(const PhysicalOperator *op) noexcept;

/*
 * Validates physical plan structural invariants:
 *  - ValidatePhysicalPlan: rejects unlowered / un-decorrelated query shapes
 *    (surviving BOUND_SUBQUERY, sublink BOUND_PARAM, unresolved window
 *    or __deferred_* functions, uncanonicalized BoundAggregateExpression
 *    outside PhysicalHashAggregate::expressions, or un-decorrelated dependent
 *    PhysicalHashJoin) with UnsupportedQueryException before normalization.
 *  - ValidatePhysicalPlanBindings: post-normalization walk verifying every
 *    BoundColumnRefExpression resolves against its operator's available input
 *    or pre-projection ColumnBindings, throwing InternalPlanInvariantException
 *    on internal plan-binding bugs.
 *  - CheckPhysicalPlanInvariants: unified two-tier physical invariant gate
 *    (InvariantLevel::Always vs InvariantLevel::Executable) with stage context.
 *  - CapturePhysicalRootSchema / AssertPhysicalRootSchemaCompatible: O(root_cols)
 *    root output schema conservation checks run across physical planning stages.
 */
void ValidatePhysicalPlan(const PhysicalOperator &root);
void ValidatePhysicalPlanBindings(const PhysicalOperator &root);

void CheckPhysicalPlanInvariants(const PhysicalOperator &root,
								 InvariantLevel level,
								 const char *stage_name = nullptr);

std::vector<core::LogicalType> CapturePhysicalRootSchema(const PhysicalOperator &root);

void AssertPhysicalRootSchemaCompatible(const std::vector<core::LogicalType> &expected,
										const std::vector<core::LogicalType> &actual,
										const char *stage_name);

}  // namespace yaap
