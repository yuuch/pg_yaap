#include "optimizer/rules/limit/limit_pushdown.hpp"

#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/logical_operator.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace yaap {

namespace {

bool
TryExtractNonNegativeConstInt64(const Expression *expr, int64_t &out_val) noexcept
{
	const Expression *inner = core::UnwrapLimitCoercionExpr(expr);
	if (!inner || inner->type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const BoundConstantExpression *>(inner);
	if (c->IsNull() || !c->return_type.IsIntegral() || !c->val.HasInt64())
		return false;
	const int64_t v = c->val.GetInt64();
	if (v < 0)
		return false;
	out_val = v;
	return true;
}

void
PushUnorderedLimits(std::unique_ptr<LogicalOperator> &plan)
{
	if (!plan)
		return;
	for (auto &child : plan->children)
		PushUnorderedLimits(child);

	if (plan->type != LogicalOperatorType::LOGICAL_LIMIT ||
		plan->children.size() != 1 || !plan->children[0])
	{
		return;
	}
	auto *limit = static_cast<LogicalLimit *>(plan.get());
	if (limit->limit_with_ties || !limit->limit_count)
		return;

	int64_t limit_k = 0;
	if (!TryExtractNonNegativeConstInt64(limit->limit_count.get(), limit_k) || limit_k <= 0)
		return;

	if (limit->limit_offset != nullptr)
	{
		int64_t off_v = -1;
		if (!TryExtractNonNegativeConstInt64(limit->limit_offset.get(), off_v) || off_v != 0)
			return;
	}

	/* Peel 1-to-1 row-preserving projections (excluding explicit one-time gates)
	 * and uncorrelated JOIN_SINGLE operators. An uncorrelated JOIN_SINGLE emits
	 * strictly 1 row per outer row (raising 21000 iff outer is non-empty and
	 * inner > 1 row), so for K >= 1 and offset == 0:
	 *   LIMIT K (Proj*(JOIN_SINGLE+(L, R_i))) === Proj*(JOIN_SINGLE+(LIMIT K(L), R_i))
	 * preserving both 0-row outer short-circuiting and streaming K-row bounds. */
	std::unique_ptr<LogicalOperator> *cursor = &plan->children[0];
	while (*cursor && (*cursor)->type == LogicalOperatorType::LOGICAL_PROJECTION)
	{
		const auto *proj = static_cast<const LogicalProjection *>(cursor->get());
		if (proj->guards.is_onetime_gate || proj->children.size() != 1 || !proj->children[0])
			return;
		cursor = &(*cursor)->children[0];
	}

	std::unique_ptr<LogicalOperator> *target_outer = nullptr;
	std::vector<LogicalOperator *> adjusted_ancestors;
	for (std::unique_ptr<LogicalOperator> *probe = &plan->children[0];
		 probe != cursor && *probe;
		 probe = &(*probe)->children[0])
	{
		adjusted_ancestors.push_back(probe->get());
	}
	while (*cursor && (*cursor)->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
	{
		auto *join = static_cast<LogicalComparisonJoin *>(cursor->get());
		if (join->join_type != JOIN_SINGLE || join->IsCorrelated() ||
			!join->conditions.empty() ||
			join->children.size() != 2 || !join->children[0] || !join->children[1])
		{
			break;
		}
		adjusted_ancestors.push_back(join);
		target_outer = &join->children[0];
		cursor = &join->children[0];
	}
	if (target_outer == nullptr || !*target_outer)
		return;

	const size_t cap = static_cast<size_t>(limit_k);
	auto pushed_limit = std::make_unique<LogicalLimit>();
	pushed_limit->limit_count = limit->limit_count->Copy();
	pushed_limit->limit_offset = nullptr;
	pushed_limit->limit_with_ties = false;
	pushed_limit->estimated_cardinality =
		std::min((*target_outer)->estimated_cardinality, cap);
	pushed_limit->children.push_back(std::move(*target_outer));
	*target_outer = std::move(pushed_limit);

	for (LogicalOperator *anc : adjusted_ancestors)
		anc->estimated_cardinality = std::min(anc->estimated_cardinality, cap);

	plan = std::move(plan->children[0]);
	PushUnorderedLimits(*target_outer);
}

}  // namespace

OptimizerPass
LimitPushdown::Pass() const
{
	return OptimizerPass::LIMIT_PUSHDOWN;
}

std::unique_ptr<LogicalOperator>
LimitPushdown::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	PushUnorderedLimits(plan);
	return plan;
}

}  // namespace yaap
