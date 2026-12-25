#include "optimizer/rules/predicate/predicate_ordering.hpp"

#include "optimizer/analysis/expression_properties.hpp"

#include <algorithm>
#include <cctype>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

uint32_t
EstimateTypeDeformAndEvalPenalty(const core::LogicalType &t)
{
	if (t.IsStringLike() ||
		t.StoragePhysicalType() == core::PhysicalType::STRING ||
		t.StoragePhysicalType() == core::PhysicalType::FIXED_BYTES)
	{
		return 10;
	}
	if (t.id == core::LogicalTypeId::DECIMAL ||
		t.StoragePhysicalType() == core::PhysicalType::INT128)
	{
		return 5;
	}
	return 1;
}

bool
IsHeavyPatternOrStringFunction(const BoundFunctionExpression &fn)
{
	if (fn.bound_fn.IsNative() && core::IsNativeHeavyStringKernel(fn.bound_fn.native_kernel_id))
		return true;
	std::string n = fn.function_name;
	std::transform(n.begin(), n.end(), n.begin(),
				   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	return n == "like" || n == "ilike" || n == "not_like" || n == "not_ilike" ||
		   n == "like_escape" || n == "ilike_escape" ||
		   n == "not_like_escape" || n == "not_ilike_escape" ||
		   n == "substring" || n == "substr" ||
		   n == "lower" || n == "upper" ||
		   n == "btrim" || n == "ltrim" || n == "rtrim" || n == "trim" ||
		   n == "replace" || n == "strpos" || n == "position" ||
		   n == "concat" || n == "||";
}

}  // namespace

uint32_t
EstimateConjunctEvalCost(const Expression *expr)
{
	if (!expr)
		return 0;

	switch (expr->type)
	{
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_PARAM:
		case ExpressionType::BOUND_SQL_VALUE:
			return 1;
		case ExpressionType::BOUND_COLUMN_REF:
			return EstimateTypeDeformAndEvalPenalty(expr->return_type);
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			uint32_t cost = 2;
			if (cast->bound_fn.IsValid() &&
				cast->bound_fn.provider != core::FunctionProviderKind::NATIVE)
			{
				cost += 24;
			}
			else if (cast->return_type.IsStringLike() ||
					 (cast->child && cast->child->return_type.IsStringLike()))
			{
				cost += 6;
			}
			else if (cast->return_type.id == core::LogicalTypeId::DECIMAL ||
					 (cast->child &&
					  cast->child->return_type.id == core::LogicalTypeId::DECIMAL))
			{
				cost += 4;
			}
			return cost + EstimateConjunctEvalCost(cast->child.get());
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			uint32_t cost = (conj->conjunction_kind == ConjunctionKind::OR) ? 3 : 1;
			for (const auto &ch : conj->children)
				cost += EstimateConjunctEvalCost(ch.get());
			return cost;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			uint32_t cost = 3 + EstimateConjunctEvalCost(c->else_expr.get());
			for (const auto &chk : c->case_checks)
			{
				cost += EstimateConjunctEvalCost(chk.when_expr.get()) +
						EstimateConjunctEvalCost(chk.then_expr.get());
			}
			return cost;
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			uint32_t cost = 2;
			if (fn->bound_fn.IsValid() &&
				fn->bound_fn.provider != core::FunctionProviderKind::NATIVE)
			{
				cost += 48;
			}
			else if (IsHeavyPatternOrStringFunction(*fn))
			{
				cost += 20;
			}
			else
			{
				const std::string &n = fn->function_name;
				bool any_string_arg = false;
				bool any_decimal_arg = false;
				for (const auto &ch : fn->children)
				{
					if (!ch)
						continue;
					if (ch->return_type.IsStringLike() ||
						ch->return_type.StoragePhysicalType() == core::PhysicalType::STRING ||
						ch->return_type.StoragePhysicalType() ==
							core::PhysicalType::FIXED_BYTES)
					{
						any_string_arg = true;
					}
					else if (ch->return_type.id == core::LogicalTypeId::DECIMAL ||
							 ch->return_type.StoragePhysicalType() ==
								 core::PhysicalType::INT128)
					{
						any_decimal_arg = true;
					}
				}
				if (any_string_arg)
					cost += 6;
				else if (any_decimal_arg)
					cost += 4;
				else if (n == "*" || n == "/" || n == "%" || n == "+" || n == "-")
					cost += 1;
				if (n == "<" || n == "<=" || n == ">" || n == ">=")
					cost += 1;
				else if (n == "<>" || n == "!=" || n == "is_not_null")
					cost += 2;
			}
			for (const auto &ch : fn->children)
				cost += EstimateConjunctEvalCost(ch.get());
			return cost;
		}
		default:
			return 8;
	}
}

void
OrderFilterConjunctsInPlan(LogicalOperator *op)
{
	if (!op)
		return;

	auto sort_vec = [](std::vector<std::unique_ptr<Expression>> &exprs) {
		if (exprs.size() <= 1)
			return;
		struct RankedConjunct {
			std::unique_ptr<Expression> expr;
			bool may_throw = false;
			uint32_t cost = 0;
		};
		std::vector<RankedConjunct> ranked;
		ranked.reserve(exprs.size());
		for (auto &e : exprs)
		{
			const bool may_throw = ExprMayThrow(e.get());
			const uint32_t cost = EstimateConjunctEvalCost(e.get());
			ranked.push_back(RankedConjunct{std::move(e), may_throw, cost});
		}
		std::stable_sort(ranked.begin(), ranked.end(),
						 [](const RankedConjunct &a, const RankedConjunct &b) {
							 if (a.may_throw != b.may_throw)
								 return !a.may_throw;
							 return a.cost < b.cost;
						 });
		for (size_t i = 0; i < ranked.size(); ++i)
			exprs[i] = std::move(ranked[i].expr);
	};

	if (op->type == LogicalOperatorType::LOGICAL_FILTER)
		sort_vec(static_cast<LogicalFilter *>(op)->expressions);
	else if (op->type == LogicalOperatorType::LOGICAL_GET)
		sort_vec(static_cast<LogicalGet *>(op)->filters);

	for (auto &ch : op->children)
		OrderFilterConjunctsInPlan(ch.get());
}

OptimizerPass
PredicateOrdering::Pass() const
{
	return OptimizerPass::PREDICATE_ORDERING;
}

std::unique_ptr<LogicalOperator>
PredicateOrdering::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	OrderFilterConjunctsInPlan(plan.get());
	return plan;
}

}  // namespace yaap
