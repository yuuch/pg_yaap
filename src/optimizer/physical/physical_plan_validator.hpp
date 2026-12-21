#pragma once

#include "optimizer/physical/physical_plan.hpp"

#include <vector>

namespace yaap {

/*
 * Shared physical-plan emptiness and one-time-gate predicates consumed across
 * optimizer physical planning, executor pipeline lowering, and PostgreSQL
 * plan-invalidation/ACL dependency collection.
 */
bool IsPhysicalExplicitOnetimeGate(const PhysicalOperator &op) noexcept;
bool IsPhysicalDummyGateSubtree(const PhysicalOperator *op) noexcept;
bool PhysicalExprListHasPlanTimeFalseOrNull(const std::vector<Expression *> &exprs) noexcept;
bool IsPhysicalPlanTimePullUpEmpty(const PhysicalOperator &op) noexcept;

/*
 * Validates physical plan structural invariants:
 *  - ValidatePhysicalPlan: rejects unlowered / un-decorrelated query shapes
 *    (surviving BOUND_SUBQUERY, OPAQUE, sublink BOUND_PARAM, unresolved window
 *    or __deferred_* functions, uncanonicalized BoundAggregateExpression
 *    outside PhysicalHashAggregate::expressions, or un-decorrelated dependent
 *    PhysicalHashJoin) with UnsupportedQueryException before normalization.
 *  - ValidatePhysicalPlanBindings: post-normalization walk verifying every
 *    BoundColumnRefExpression resolves against its operator's available input
 *    or pre-projection ColumnBindings, throwing InternalPlanInvariantException
 *    on internal plan-binding bugs.
 */
void ValidatePhysicalPlan(const PhysicalOperator &root);
void ValidatePhysicalPlanBindings(const PhysicalOperator &root);

}  // namespace yaap
