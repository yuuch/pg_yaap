#include "optimizer/rules/predicate/empty_result_pullup.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/empty_result_rewriter.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

bool
IsSubtreeBranchStaticallyFalse(const LogicalOperator *branch)
{
	if (!branch)
		return false;
	if (IsSubtreeStaticallyEmpty(branch, /*check_contradictory_conjuncts=*/true))
		return true;

	std::vector<const Expression *> active_filters;
	while (branch)
	{
		if (branch->type == LogicalOperatorType::LOGICAL_FILTER)
		{
			for (const auto &f : static_cast<const LogicalFilter *>(branch)->expressions)
			{
				if (f)
				{
					if (IsExpressionStaticallyFalse(f.get()))
						return true;
					active_filters.push_back(f.get());
				}
			}
			if (branch->children.size() != 1)
				return false;
			branch = branch->children[0].get();
			continue;
		}
		if (branch->type == LogicalOperatorType::LOGICAL_ORDER ||
			branch->type == LogicalOperatorType::LOGICAL_DISTINCT ||
			branch->type == LogicalOperatorType::LOGICAL_LIMIT ||
			branch->type == LogicalOperatorType::LOGICAL_EXPAND_ROWS)
		{
			if (branch->children.size() != 1)
				return false;
			branch = branch->children[0].get();
			continue;
		}
		if (branch->type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE)
		{
			if (branch->children.size() != 2)
				return false;
			branch = branch->children[1].get();
			continue;
		}
		if (branch->type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE)
		{
			if (branch->children.size() != 3)
				return false;
			branch = branch->children[2].get();
			continue;
		}
		break;
	}
	if (!branch || active_filters.empty())
		return false;

	if (branch->type == LogicalOperatorType::LOGICAL_PROJECTION)
	{
		const auto *proj = static_cast<const LogicalProjection *>(branch);
		std::map<BindingKey, Expression *> replacements;
		for (size_t i = 0; i < proj->expressions.size(); ++i)
			replacements.emplace(BindingKey{proj->table_index.index, i}, proj->expressions[i].get());
		for (const Expression *f : active_filters)
		{
			if (CanRewriteProjectionFilter(f, replacements))
			{
				auto rewritten = CloneExpressionWithExpressionReplacements(f, replacements);
				if (IsExpressionStaticallyFalse(rewritten.get()))
					return true;
			}
		}
	}
	return false;
}

std::unique_ptr<LogicalOperator>
PruneEmptyNodesRecursive(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;

	for (auto &ch : plan->children)
		ch = PruneEmptyNodesRecursive(std::move(ch));

	if (plan->type == LogicalOperatorType::LOGICAL_FILTER &&
		plan->children.size() == 1 &&
		plan->children[0])
	{
		auto *filter = static_cast<LogicalFilter *>(plan.get());
		SplitConjunctionList(filter->expressions);
		if (HasContradictoryConjuncts(filter->expressions))
		{
			const bool has_const_false = ExprListHasConstFalseOrNull(filter->expressions);
			if (has_const_false)
			{
				ForceSubtreeScansEmpty(plan->children[0].get(),
									   /*preserve_limit_barrier=*/false,
									   /*clear_onetime_gates=*/true);
			}
			else
			{
				ForceSubtreeScansEmptyIfSafe(plan->children[0].get());
			}
			if (has_const_false ||
				IsSubplanGuaranteedNonThrowing(plan->children[0].get(),
											   /*allow_single_join_if_at_most_one=*/true))
			{
				filter->expressions.clear();
				filter->expressions.push_back(
					std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
			}
			plan->estimated_cardinality = 0;
			return plan;
		}
	}

	if (plan->type == LogicalOperatorType::LOGICAL_SET_OPERATION &&
		plan->children.size() == 2 &&
		plan->children[0] && plan->children[1])
	{
		auto *setop = static_cast<LogicalSetOperation *>(plan.get());
		if (setop->setop_type == SetOperationType::UNION && setop->all &&
			!setop->output_names.empty())
		{
			const bool false0 = IsSubtreeBranchStaticallyFalse(setop->children[0].get()) &&
								IsSubplanGuaranteedNonThrowing(
									setop->children[0].get(),
									/*allow_single_join_if_at_most_one=*/true);
			const bool false1 = IsSubtreeBranchStaticallyFalse(setop->children[1].get()) &&
								IsSubplanGuaranteedNonThrowing(
									setop->children[1].get(),
									/*allow_single_join_if_at_most_one=*/true);
			if (false0 != false1)
			{
				const size_t survivor = false0 ? 1 : 0;
				const size_t ncols = setop->output_names.size();
				std::vector<ColumnBinding> surv_bindings;
				std::vector<std::string> surv_names;
				std::vector<core::LogicalType> surv_types;
				if (TryExtractBranchOutputs(
						setop->children[survivor].get(), ncols, surv_bindings, surv_names, &surv_types))
				{
					auto survivor_child = std::move(setop->children[survivor]);
					auto proj = std::make_unique<LogicalProjection>(setop->table_index);
					proj->output_names = setop->output_names;
					proj->output_semantic_keys = setop->output_semantic_keys;
					proj->expressions.reserve(ncols);
					for (size_t i = 0; i < ncols; ++i)
					{
						std::string col_name = i < setop->output_names.size()
							? setop->output_names[i]
							: "col" + std::to_string(i + 1);
						proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
							surv_bindings[i],
							"setop",
							std::move(col_name),
							i < surv_types.size() ? surv_types[i] : core::LogicalType::Invalid()));
					}
					proj->estimated_cardinality =
						survivor_child ? survivor_child->estimated_cardinality : 0;
					proj->children.push_back(std::move(survivor_child));
					return proj;
				}
			}
		}
	}

	return plan;
}

}  // namespace

OptimizerPass
EmptyResultPullup::Pass() const
{
	return OptimizerPass::EMPTY_RESULT_PULLUP;
}

std::unique_ptr<LogicalOperator>
EmptyResultPullup::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	plan = PruneEmptyNodesRecursive(std::move(plan));
	PropagateEmptySubtreesIfSafe(plan.get());
	return plan;
}

}  // namespace yaap
