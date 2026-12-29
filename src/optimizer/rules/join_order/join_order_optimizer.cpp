#include "optimizer/rules/join_order/join_order_optimizer.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/join_order/join_order_plan_enumerator.hpp"
#include "optimizer/trace_logger.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <set>
#include <stdexcept>
#include <utility>

namespace yaap {

namespace {

bool
NeedsPreCapDelimGet(LogicalOperator *plan)
{
	if (!plan || plan->children.size() != 2) {
		return false;
	}
	if (plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
		return true;
	}
	if (plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN) {
		return false;
	}
	return static_cast<LogicalComparisonJoin *>(plan)->join_type == JOIN_SINGLE;
}

void
NormalizeJoinCardinality(LogicalOperator *plan)
{
	if (!plan) {
		return;
	}
	for (auto &child : plan->children) {
		NormalizeJoinCardinality(child.get());
	}
	if ((plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		 plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		 plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
		plan->children.size() == 2 && plan->children[0]) {
		auto *join = static_cast<LogicalComparisonJoin *>(plan);
		if (!join->dependent && IsSemiOrAntiJoinType(join->join_type)) {
			plan->estimated_cardinality =
				std::min(plan->estimated_cardinality, plan->children[0]->estimated_cardinality);
		}
	}
}

void
RecomputeNonReorderableBinaryCardinality(LogicalOperator *plan, const StatsProvider *stats_provider)
{
	if (!plan) {
		return;
	}
	RelationStatisticsHelper statistics_helper(stats_provider);
	statistics_helper.RecomputeBinaryOperatorCardinality(*plan, /*cap_delim_rhs=*/true);
}

void
RecomputeUnaryCardinality(LogicalOperator *plan, const StatsProvider *stats_provider)
{
	if (!plan) {
		return;
	}
	RelationStatisticsHelper statistics_helper(stats_provider);
	statistics_helper.RecomputeUnaryOperatorCardinality(*plan);
}

bool
RemapSemiProjectionReferences(Expression *expr, const LogicalProjection &projection)
{
	if (expr == nullptr)
		return true;
	switch (expr->type) {
		case ExpressionType::BOUND_COLUMN_REF: {
			auto *ref = static_cast<BoundColumnRefExpression *>(expr);
			if (ref->binding.table_index.index != projection.table_index.index)
				return true;
			const size_t idx = ref->binding.column_index.index;
			if (idx >= projection.expressions.size() ||
				projection.expressions[idx] == nullptr ||
				projection.expressions[idx]->type != ExpressionType::BOUND_COLUMN_REF)
				return false;
			const auto *input = static_cast<const BoundColumnRefExpression *>(
				projection.expressions[idx].get());
			ref->binding = input->binding;
			ref->table_name = input->table_name;
			ref->column_name = input->column_name;
			return true;
		}
		case ExpressionType::BOUND_FUNCTION: {
			auto *function = static_cast<BoundFunctionExpression *>(expr);
			for (auto &child : function->children)
				if (!RemapSemiProjectionReferences(child.get(), projection))
					return false;
			if (function->filter_expr &&
				!RemapSemiProjectionReferences(function->filter_expr.get(), projection))
				return false;
			return true;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			auto *conjunction = static_cast<BoundConjunctionExpression *>(expr);
			for (auto &child : conjunction->children)
				if (!RemapSemiProjectionReferences(child.get(), projection))
					return false;
			return true;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			auto *aggregate = static_cast<BoundAggregateExpression *>(expr);
			for (auto &child : aggregate->children)
				if (!RemapSemiProjectionReferences(child.get(), projection))
					return false;
			if (aggregate->filter_expr &&
				!RemapSemiProjectionReferences(aggregate->filter_expr.get(), projection))
				return false;
			for (auto &ok : aggregate->order_by)
				if (!RemapSemiProjectionReferences(ok.expr.get(), projection))
					return false;
			for (auto &da : aggregate->direct_args)
				if (!RemapSemiProjectionReferences(da.get(), projection))
					return false;
			return true;
		}
		case ExpressionType::BOUND_SUBQUERY: {
			auto *subquery = static_cast<BoundSubqueryExpression *>(expr);
			for (auto &child : subquery->children)
				if (!RemapSemiProjectionReferences(child.get(), projection))
					return false;
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			auto *c = static_cast<BoundCaseExpression *>(expr);
			for (auto &chk : c->case_checks) {
				if (!RemapSemiProjectionReferences(chk.when_expr.get(), projection) ||
					!RemapSemiProjectionReferences(chk.then_expr.get(), projection))
					return false;
			}
			return !c->else_expr || RemapSemiProjectionReferences(c->else_expr.get(), projection);
		}
		case ExpressionType::BOUND_CAST:
			return RemapSemiProjectionReferences(
				static_cast<BoundCastExpression *>(expr)->child.get(), projection);
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return true;
		default:
			return false;
	}
}

bool
CollectSemiBindings(Expression *expr, std::set<ColumnBindingKey> &bindings)
{
	if (expr == nullptr)
		return true;
	switch (expr->type) {
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *ref = static_cast<const BoundColumnRefExpression *>(expr);
			bindings.insert(ColumnBindingKey{ref->binding.table_index.index, ref->binding.column_index.index});
			return true;
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *function = static_cast<const BoundFunctionExpression *>(expr);
			for (const auto &child : function->children)
				if (!CollectSemiBindings(child.get(), bindings)) return false;
			if (function->filter_expr &&
				!CollectSemiBindings(function->filter_expr.get(), bindings))
				return false;
			return true;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conjunction = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &child : conjunction->children)
				if (!CollectSemiBindings(child.get(), bindings)) return false;
			return true;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *aggregate = static_cast<const BoundAggregateExpression *>(expr);
			for (const auto &child : aggregate->children)
				if (!CollectSemiBindings(child.get(), bindings)) return false;
			if (aggregate->filter_expr &&
				!CollectSemiBindings(aggregate->filter_expr.get(), bindings))
				return false;
			for (const auto &ok : aggregate->order_by)
				if (!CollectSemiBindings(ok.expr.get(), bindings))
					return false;
			for (const auto &da : aggregate->direct_args)
				if (!CollectSemiBindings(da.get(), bindings))
					return false;
			return true;
		}
		case ExpressionType::BOUND_SUBQUERY: {
			const auto *subquery = static_cast<const BoundSubqueryExpression *>(expr);
			for (const auto &child : subquery->children)
				if (!CollectSemiBindings(child.get(), bindings)) return false;
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks) {
				if (!CollectSemiBindings(chk.when_expr.get(), bindings) ||
					!CollectSemiBindings(chk.then_expr.get(), bindings))
					return false;
			}
			return !c->else_expr || CollectSemiBindings(c->else_expr.get(), bindings);
		}
		case ExpressionType::BOUND_CAST:
			return CollectSemiBindings(
				static_cast<const BoundCastExpression *>(expr)->child.get(), bindings);
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return true;
		default:
			return false;
	}
}

bool
FindSemiPushChild(const LogicalComparisonJoin &semi,
				  const LogicalOperator &inner,
				  const LogicalProjection *projection,
				  std::set<size_t> &left_refs,
				  size_t &push_child)
{
	if (semi.conditions.empty()) {
		if (inner.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
			!SubtreeContainsDelimGet(semi.children[1].get()) &&
			!SubtreeContainsRecursiveCte(semi.children[1].get()) &&
			IsSubplanGuaranteedNonThrowing(semi.children[1].get(), /*allow_single_join_if_at_most_one=*/true) &&
			IsSubplanGuaranteedNonThrowing(inner.children[0].get(), /*allow_single_join_if_at_most_one=*/true) &&
			IsSubplanGuaranteedNonThrowing(inner.children[1].get(), /*allow_single_join_if_at_most_one=*/true)) {
			push_child = (inner.children[0]->estimated_cardinality <= inner.children[1]->estimated_cardinality)
				? 0
				: 1;
			return true;
		}
		return false;
	}
	std::set<size_t> semi_left_tables;
	std::set<size_t> semi_right_tables;
	std::set<size_t> inner_left_tables;
	std::set<size_t> inner_right_tables;
	CollectOutputTables(semi.children[0].get(), semi_left_tables);
	CollectOutputTables(semi.children[1].get(), semi_right_tables);
	CollectOutputTables(inner.children[0].get(), inner_left_tables);
	CollectOutputTables(inner.children[1].get(), inner_right_tables);
	std::set<size_t> right_refs;
	for (const auto &condition : semi.conditions) {
		std::set<ColumnBindingKey> refs;
		if (!CollectSemiBindings(condition.get(), refs))
			return false;
		for (const ColumnBindingKey &binding : refs) {
			size_t table = binding.table_index;
			if (projection != nullptr && table == projection->table_index.index) {
				if (binding.column_index >= projection->expressions.size() ||
					projection->expressions[binding.column_index] == nullptr ||
					projection->expressions[binding.column_index]->type != ExpressionType::BOUND_COLUMN_REF)
					return false;
				const auto *input = static_cast<const BoundColumnRefExpression *>(
					projection->expressions[binding.column_index].get());
				table = input->binding.table_index.index;
			}
			const bool is_left = semi_left_tables.count(table) != 0;
			const bool is_right = semi_right_tables.count(table) != 0;
			if (is_left == is_right)
				return false;
			if (is_left)
				left_refs.insert(table);
			else
				right_refs.insert(table);
		}
	}
	if (left_refs.empty() || right_refs.empty())
		return false;
	const auto subset = [](const std::set<size_t> &needles, const std::set<size_t> &haystack) {
		return std::all_of(needles.begin(), needles.end(), [&](size_t value) {
			return haystack.count(value) != 0;
		});
	};
	const bool in_left = subset(left_refs, inner_left_tables);
	const bool in_right = subset(left_refs, inner_right_tables);
	if (in_left == in_right)
		return false;
	push_child = in_left ? 0 : 1;
	return true;
}

void
FlattenAndExpression(std::unique_ptr<Expression> expression,
					 std::vector<std::unique_ptr<Expression>> &conjuncts)
{
	if (expression && expression->type == ExpressionType::BOUND_CONJUNCTION) {
		auto *conjunction = static_cast<BoundConjunctionExpression *>(expression.get());
		if (conjunction->conjunction_kind == ConjunctionKind::AND) {
			for (auto &child : conjunction->children)
				FlattenAndExpression(std::move(child), conjuncts);
			return;
		}
	}
	conjuncts.push_back(std::move(expression));
}

void
RemoveFiltersReferencing(std::vector<std::unique_ptr<Expression>> &expressions,
						 const std::set<size_t> &hidden_tables)
{
	std::vector<std::unique_ptr<Expression>> conjuncts;
	for (auto &expression : expressions)
		FlattenAndExpression(std::move(expression), conjuncts);
	std::vector<std::unique_ptr<Expression>> kept;
	for (auto &expression : conjuncts) {
		std::set<size_t> references;
		CollectReferencedTables(expression.get(), references);
		const bool references_hidden = std::any_of(
			references.begin(), references.end(), [&](size_t table) {
				return hidden_tables.count(table) != 0;
			});
		if (!references_hidden)
			kept.push_back(std::move(expression));
	}
	expressions = std::move(kept);
}

std::set<size_t>
PruneDanglingSemiReferences(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<const LogicalComparisonJoin *> &pushed_semis)
{
	if (!plan)
		return {};

	std::set<size_t> hidden_tables;
	for (auto &child : plan->children) {
		auto child_hidden = PruneDanglingSemiReferences(child, pushed_semis);
		hidden_tables.insert(child_hidden.begin(), child_hidden.end());
	}

	if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
		auto *join = static_cast<LogicalComparisonJoin *>(plan.get());
		if (pushed_semis.count(join) != 0) {
			std::set<size_t> semi_right_tables;
			CollectOutputTables(join->children[1].get(), semi_right_tables);
			hidden_tables.insert(semi_right_tables.begin(), semi_right_tables.end());
			return hidden_tables;
		}
		if (join->join_type == JOIN_INNER)
			RemoveFiltersReferencing(join->conditions, hidden_tables);
		if (join->join_type == JOIN_INNER && join->conditions.empty()) {
			auto cross_product = std::make_unique<LogicalCrossProduct>();
			cross_product->children = std::move(plan->children);
			cross_product->estimated_cardinality = SaturatingCardinalityMul(
				cross_product->children[0]->estimated_cardinality,
				cross_product->children[1]->estimated_cardinality);
			plan = std::move(cross_product);
		}
	} else if (plan->type == LogicalOperatorType::LOGICAL_FILTER) {
		auto *filter = static_cast<LogicalFilter *>(plan.get());
		RemoveFiltersReferencing(filter->expressions, hidden_tables);
		if (filter->expressions.empty() && plan->children.size() == 1)
			plan = std::move(plan->children[0]);
	}
	return hidden_tables;
}

std::unique_ptr<LogicalOperator>
PushSemiJoinIntoInnerChild(
	std::unique_ptr<LogicalOperator> semi_plan,
	std::unique_ptr<LogicalOperator> inner_plan,
	std::unique_ptr<LogicalOperator> semi_right,
	std::vector<std::unique_ptr<Expression>> conditions,
	size_t push_child,
	const StatsProvider *stats_provider)
{
	auto *inner = inner_plan.get();
	auto *semi = static_cast<LogicalComparisonJoin *>(semi_plan.get());
	const size_t semi_cardinality = semi->estimated_cardinality;
	semi->conditions = std::move(conditions);
	semi->children.clear();
	semi->children.push_back(std::move(inner->children[push_child]));
	semi->children.push_back(std::move(semi_right));
	semi->estimated_cardinality = std::min(
		semi->children[0]->estimated_cardinality, semi_cardinality);
	inner->children[push_child] = std::move(semi_plan);
	RecomputeNonReorderableBinaryCardinality(inner, stats_provider);
	return inner_plan;
}

std::unique_ptr<LogicalOperator>
PushSelectiveSemiJoinsDown(
	std::unique_ptr<LogicalOperator> plan,
	std::set<const LogicalComparisonJoin *> &pushed_semis,
	const StatsProvider *stats_provider)
{
	if (!plan)
		return nullptr;
	for (auto &child : plan->children)
		child = PushSelectiveSemiJoinsDown(std::move(child), pushed_semis, stats_provider);
	if (plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		plan->children.size() != 2)
		return plan;
	auto *semi = static_cast<LogicalComparisonJoin *>(plan.get());
	if (semi->join_type != JOIN_SEMI || semi->dependent || semi->mark_index.has_value() ||
		semi->children[0] == nullptr || semi->children[1] == nullptr)
		return plan;

	LogicalProjection *projection = nullptr;
	LogicalOperator *inner_op = semi->children[0].get();
	if (inner_op->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		inner_op->children.size() == 1 && inner_op->children[0] != nullptr) {
		projection = static_cast<LogicalProjection *>(inner_op);
		inner_op = projection->children[0].get();
	}
	if ((inner_op->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		 inner_op->type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT) ||
		inner_op->children.size() != 2)
		return plan;
	if (inner_op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
		auto *inner = static_cast<LogicalComparisonJoin *>(inner_op);
		if (inner->join_type != JOIN_INNER || inner->dependent)
			return plan;
	}
	if (inner_op->children[0] == nullptr || inner_op->children[1] == nullptr)
		return plan;

	std::set<size_t> left_refs;
	size_t push_child = 0;
	if (!FindSemiPushChild(*semi, *inner_op, projection, left_refs, push_child))
		return plan;

	const size_t target_card = inner_op->children[push_child]->estimated_cardinality;
	const size_t inner_card = inner_op->estimated_cardinality;
	const size_t semi_card = semi->estimated_cardinality;
	if (target_card > 0 && inner_card * 2 < target_card && semi_card * 2 >= inner_card)
		return plan;

	std::vector<std::unique_ptr<Expression>> rewritten_conditions;
	rewritten_conditions.reserve(semi->conditions.size());
	for (const auto &condition : semi->conditions) {
		auto rewritten = condition ? condition->Copy() : nullptr;
		if (!rewritten || (projection != nullptr &&
			!RemapSemiProjectionReferences(rewritten.get(), *projection)))
			return plan;
		rewritten_conditions.push_back(std::move(rewritten));
	}
	semi->conditions = std::move(rewritten_conditions);

	auto conditions = std::move(semi->conditions);
	auto semi_right = std::move(semi->children[1]);
	pushed_semis.insert(semi);
	std::unique_ptr<LogicalOperator> rewritten_inner;
	if (projection != nullptr) {
		auto projection_plan = std::move(plan->children[0]);
		auto inner_plan = std::move(projection_plan->children[0]);
		rewritten_inner = PushSemiJoinIntoInnerChild(std::move(plan), std::move(inner_plan),
			std::move(semi_right), std::move(conditions), push_child, stats_provider);
		projection_plan->children[0] = PushSelectiveSemiJoinsDown(std::move(rewritten_inner), pushed_semis, stats_provider);
		RecomputeUnaryCardinality(projection_plan.get(), stats_provider);
		return projection_plan;
	}
	auto inner_plan = std::move(plan->children[0]);
	return PushSelectiveSemiJoinsDown(PushSemiJoinIntoInnerChild(std::move(plan), std::move(inner_plan),
		std::move(semi_right), std::move(conditions), push_child, stats_provider), pushed_semis, stats_provider);
}

}  // namespace

std::unique_ptr<LogicalOperator>
JoinOrderOptimizer::OptimizeJoinSubset(
	uint64_t subset_mask,
	std::vector<JoinRelation> &relations,
	const std::vector<JoinCondition> &conditions)
{
	JoinOrderPlanEnumerator enumerator(*this, subset_mask, relations, conditions);
	return enumerator.Solve();
}

std::unique_ptr<LogicalOperator>
JoinOrderOptimizer::Rewrite(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan) {
		return nullptr;
	}

	if (!IsSafeJoinOrderTree(plan.get())) {
		if (NeedsPreCapDelimGet(plan.get()) && plan->children[0] && plan->children[1]) {
			plan->children[0] = Rewrite(std::move(plan->children[0]));
			if (!plan->children[0]) {
				return nullptr;
			}
			RelationStatisticsHelper statistics_helper(stats_provider_);
			statistics_helper.PropagateOuterCardinalityToDelimGets(*plan);
			plan->children[1] = Rewrite(std::move(plan->children[1]));
			if (!plan->children[1]) {
				return nullptr;
			}
		} else {
			for (auto &child : plan->children) {
				if (child) {
					child = Rewrite(std::move(child));
				}
			}
		}
		for (auto &child : plan->children) {
			if (!child) {
				return nullptr;
			}
		}
		if (plan->children.size() == 1 && plan->children[0]) {
			RecomputeUnaryCardinality(plan.get(), stats_provider_);
		} else {
			RecomputeNonReorderableBinaryCardinality(plan.get(), stats_provider_);
		}
		return plan;
	}

	if (!IsReorderableJoinTree(plan.get())) {
		if (NeedsPreCapDelimGet(plan.get()) && plan->children[0] && plan->children[1]) {
			plan->children[0] = Rewrite(std::move(plan->children[0]));
			if (!plan->children[0]) {
				return nullptr;
			}
			RelationStatisticsHelper statistics_helper(stats_provider_);
			statistics_helper.PropagateOuterCardinalityToDelimGets(*plan);
			plan->children[1] = Rewrite(std::move(plan->children[1]));
			if (!plan->children[1]) {
				return nullptr;
			}
		} else {
			for (auto &child : plan->children) {
				if (child) {
					child = Rewrite(std::move(child));
				}
			}
		}
		for (auto &child : plan->children) {
			if (!child) {
				return nullptr;
			}
		}
		if (plan->children.size() == 1 && plan->children[0]) {
			RecomputeUnaryCardinality(plan.get(), stats_provider_);
		} else {
			RecomputeNonReorderableBinaryCardinality(plan.get(), stats_provider_);
		}
		return plan;
	}

	std::vector<JoinRelation> relations;
	std::vector<JoinCondition> conditions;
	dp_stats_.clear();
	ExtractJoinGraph(std::move(plan), relations, conditions);

	if (OptimizerTraceEnabled()) {
		OptimizerTraceLog("yaap: join-order extracted relations=" +
						  std::to_string(relations.size()) + " conditions=" +
						  std::to_string(conditions.size()));
	}

	if (relations.size() < 2) {
		if (relations.empty()) {
			return nullptr;
		}
		auto result = std::move(relations[0].plan);
		std::vector<std::unique_ptr<Expression>> residual_filters;
		for (auto &condition : conditions) {
			if (std::popcount(condition.relation_mask) < 2) {
				residual_filters.push_back(std::move(condition.expression));
			}
		}
		if (!residual_filters.empty()) {
			auto filter = std::make_unique<LogicalFilter>();
			filter->expressions = std::move(residual_filters);
			filter->children.push_back(std::move(result));
			RelationStatisticsHelper statistics_helper(stats_provider_);
			filter->estimated_cardinality = statistics_helper.EstimateFilterCardinality(
				statistics_helper.Extract(*filter->children[0]), filter->expressions);
			result = std::move(filter);
		}
		return result;
	}

	if (relations.size() > 63) {
		RelationStatisticsHelper statistics_helper(stats_provider_);
		std::vector<bool> used(relations.size(), false);
		size_t start_idx = 0;
		for (size_t i = 1; i < relations.size(); ++i) {
			if (relations[i].estimated_cardinality < relations[start_idx].estimated_cardinality) {
				start_idx = i;
			}
		}
		used[start_idx] = true;
		std::unique_ptr<LogicalOperator> current = std::move(relations[start_idx].plan);
		std::set<size_t> current_tables = relations[start_idx].output_tables;

		std::vector<std::unique_ptr<Expression>> pending;
		pending.reserve(conditions.size());
		std::vector<std::unique_ptr<Expression>> single_rel_filters;
		for (auto &cond : conditions) {
			if (!cond.expression) {
				continue;
			}
			if (cond.join_type != JOIN_INNER || cond.invert_result) {
				throw UnsupportedQueryException("Join order optimizer supports >63 relations only for INNER joins");
			}
			std::set<size_t> refs;
			CollectReferencedTables(cond.expression.get(), refs);
			size_t hit_rels = 0;
			size_t last_rel = 0;
			for (size_t r = 0; r < relations.size(); ++r) {
				for (size_t t : refs) {
					if (relations[r].output_tables.count(t) != 0) {
						++hit_rels;
						last_rel = r;
						break;
					}
				}
			}
			if (hit_rels <= 1) {
				if (hit_rels == 1 && !used[last_rel]) {
					auto f = std::make_unique<LogicalFilter>();
					f->expressions.push_back(std::move(cond.expression));
					f->children.push_back(std::move(relations[last_rel].plan));
					f->estimated_cardinality = statistics_helper.EstimateFilterCardinality(
						statistics_helper.Extract(*f->children[0]), f->expressions);
					relations[last_rel].plan = std::move(f);
					relations[last_rel].estimated_cardinality = relations[last_rel].plan->estimated_cardinality;
				} else {
					single_rel_filters.push_back(std::move(cond.expression));
				}
			} else {
				pending.push_back(std::move(cond.expression));
			}
		}
		if (!single_rel_filters.empty()) {
			auto f = std::make_unique<LogicalFilter>();
			f->expressions = std::move(single_rel_filters);
			f->children.push_back(std::move(current));
			f->estimated_cardinality = statistics_helper.EstimateFilterCardinality(
				statistics_helper.Extract(*f->children[0]), f->expressions);
			current = std::move(f);
		}

		for (size_t step = 1; step < relations.size(); ++step) {
			size_t best_r = relations.size();
			bool best_connected = false;
			size_t best_card = 0;
			for (size_t r = 0; r < relations.size(); ++r) {
				if (used[r]) {
					continue;
				}
				bool connected = false;
				for (const auto &expr : pending) {
					if (!expr) continue;
					std::set<size_t> refs;
					CollectReferencedTables(expr.get(), refs);
					bool touches_cur = false;
					bool touches_r = false;
					bool touches_other = false;
					for (size_t t : refs) {
						if (current_tables.count(t) != 0) {
							touches_cur = true;
						} else if (relations[r].output_tables.count(t) != 0) {
							touches_r = true;
						} else {
							touches_other = true;
							break;
						}
					}
					if (!touches_other && touches_cur && touches_r) {
						connected = true;
						break;
					}
				}
				const size_t card = relations[r].estimated_cardinality;
				if (best_r == relations.size() ||
					(connected && !best_connected) ||
					(connected == best_connected && card < best_card)) {
					best_r = r;
					best_connected = connected;
					best_card = card;
				}
			}
			used[best_r] = true;
			current_tables.insert(
				relations[best_r].output_tables.begin(),
				relations[best_r].output_tables.end());

			std::vector<std::unique_ptr<Expression>> join_conds;
			std::vector<std::unique_ptr<Expression>> remaining;
			remaining.reserve(pending.size());
			for (auto &expr : pending) {
				if (!expr) continue;
				std::set<size_t> refs;
				CollectReferencedTables(expr.get(), refs);
				bool all_covered = true;
				for (size_t t : refs) {
					if (current_tables.count(t) == 0) {
						all_covered = false;
						break;
					}
				}
				if (all_covered) {
					join_conds.push_back(std::move(expr));
				} else {
					remaining.push_back(std::move(expr));
				}
			}
			pending = std::move(remaining);

			if (join_conds.empty()) {
				auto cp = std::make_unique<LogicalCrossProduct>();
				const size_t lc = current->estimated_cardinality;
				const size_t rc = relations[best_r].plan->estimated_cardinality;
				cp->children.push_back(std::move(current));
				cp->children.push_back(std::move(relations[best_r].plan));
				cp->estimated_cardinality = SaturatingCardinalityMul(lc, rc);
				current = std::move(cp);
			} else {
				auto j = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
				auto left_stats = statistics_helper.Extract(*current);
				auto right_stats = statistics_helper.Extract(*relations[best_r].plan);
				std::vector<Expression *> ptrs;
				ptrs.reserve(join_conds.size());
				for (auto &e : join_conds) ptrs.push_back(e.get());
				j->conditions = std::move(join_conds);
				j->children.push_back(std::move(current));
				j->children.push_back(std::move(relations[best_r].plan));
				j->estimated_cardinality = statistics_helper.EstimateJoinCardinality(left_stats, right_stats, ptrs);
				current = std::move(j);
			}
		}
		if (!pending.empty()) {
			auto f = std::make_unique<LogicalFilter>();
			f->expressions = std::move(pending);
			f->children.push_back(std::move(current));
			f->estimated_cardinality = statistics_helper.EstimateFilterCardinality(
				statistics_helper.Extract(*f->children[0]), f->expressions);
			current = std::move(f);
		}
		return current;
	}

	std::map<uint32_t, uint64_t> semi_group_outer_masks;
	std::map<uint32_t, uint64_t> semi_group_avail_masks;
	for (auto &condition : conditions) {
		if (!condition.preserve_join_sides || condition.semi_group_id == 0) {
			continue;
		}
		uint64_t avail_outer = 0;
		for (size_t r = 0; r < relations.size(); ++r) {
			if (r == condition.semi_inner_rel_idx) {
				continue;
			}
			for (size_t t : relations[r].output_tables) {
				if (condition.semi_outer_tables.count(t) != 0) {
					avail_outer |= (uint64_t{1} << r);
					break;
				}
			}
		}
		semi_group_avail_masks[condition.semi_group_id] |= avail_outer;
		const uint64_t ref_mask = ReferencedRelationMask(condition.expression.get(), relations);
		semi_group_outer_masks[condition.semi_group_id] |= (ref_mask & avail_outer);
	}
	for (auto &kv : semi_group_avail_masks) {
		uint64_t &om = semi_group_outer_masks[kv.first];
		if (om == 0 && kv.second != 0) {
			om = kv.second & (~kv.second + 1);
		}
	}

	std::vector<JoinCondition> join_conditions;
	std::vector<std::unique_ptr<Expression>> residual_filters;
	for (auto &condition : conditions) {
		if (condition.preserve_join_sides && condition.semi_group_id != 0 &&
			condition.semi_inner_rel_idx < relations.size()) {
			const uint64_t outer_m = semi_group_outer_masks[condition.semi_group_id];
			const uint64_t inner_m = uint64_t{1} << condition.semi_inner_rel_idx;
			if (outer_m != 0 && (outer_m & inner_m) == 0) {
				condition.left_relation_mask = outer_m;
				condition.right_relation_mask = inner_m;
				condition.relation_mask = outer_m | inner_m;
				join_conditions.push_back(std::move(condition));
				continue;
			}
		}
		condition.relation_mask = ReferencedRelationMask(condition.expression.get(), relations);
		if (std::popcount(condition.relation_mask) < 2) {
			residual_filters.push_back(std::move(condition.expression));
			continue;
		}
		uint64_t left_rel_mask = 0;
		uint64_t right_rel_mask = 0;
		if (TryExtractJoinRelationSides(condition.expression.get(), relations, left_rel_mask, right_rel_mask)) {
			condition.left_relation_mask = left_rel_mask;
			condition.right_relation_mask = right_rel_mask;
		}
		if (condition.left_relation_mask == 0 || condition.right_relation_mask == 0 ||
			(condition.left_relation_mask & condition.right_relation_mask) != 0) {
			if (condition.join_type == JOIN_INNER) {
				residual_filters.push_back(std::move(condition.expression));
				continue;
			}
		}
		join_conditions.push_back(std::move(condition));
	}

	auto components = FindJoinComponents(relations, join_conditions);
	if (components.empty()) {
		throw UnsupportedQueryException("Unsupported query shape: join-order component extraction failed");
	}

	if (OptimizerTraceEnabled()) {
		OptimizerTraceLog("yaap: join-order components=" + std::to_string(components.size()));
	}

	std::vector<std::unique_ptr<LogicalOperator>> component_plans;
	component_plans.reserve(components.size());
	for (auto component_mask : components) {
		auto component_plan = OptimizeJoinSubset(component_mask, relations, join_conditions);
		if (!component_plan) {
			throw UnsupportedQueryException("Unsupported query shape: join-order plan enumeration failed");
		}
		component_plans.push_back(std::move(component_plan));
	}

	if (component_plans.size() == 1) {
		auto result = std::move(component_plans[0]);
		if (!residual_filters.empty()) {
			auto filter = std::make_unique<LogicalFilter>();
			filter->expressions = std::move(residual_filters);
			filter->children.push_back(std::move(result));
			RelationStatisticsHelper statistics_helper(stats_provider_);
			filter->estimated_cardinality = statistics_helper.EstimateFilterCardinality(
				statistics_helper.Extract(*filter->children[0]), filter->expressions);
			result = std::move(filter);
		}
		return result;
	}

	RelationStatisticsHelper statistics_helper(stats_provider_);
	const size_t n_comp = component_plans.size();
	std::vector<std::set<size_t>> comp_tables(n_comp);
	for (size_t i = 0; i < n_comp; ++i) {
		CollectOutputTables(component_plans[i].get(), comp_tables[i]);
	}
	std::vector<std::set<size_t>> res_refs(residual_filters.size());
	for (size_t fi = 0; fi < residual_filters.size(); ++fi) {
		if (residual_filters[fi]) {
			CollectReferencedTables(residual_filters[fi].get(), res_refs[fi]);
		}
	}

	std::vector<bool> comp_throws(n_comp, false);
	for (size_t i = 0; i < n_comp; ++i) {
		comp_throws[i] = !IsSubplanGuaranteedNonThrowing(
			component_plans[i].get(), /*allow_single_join_if_at_most_one=*/false, true);
	}
	auto blocked_by_earlier_unused = [&](size_t cand, const std::vector<bool> &used) noexcept -> bool {
		if (!comp_throws[cand]) {
			return false;
		}
		for (size_t p = 0; p < cand; ++p) {
			if (!used[p]) {
				return true;
			}
		}
		return false;
	};

	/*
	 * Choose an initial component: if any pair of components satisfies a
	 * residual filter on its own, seed from the smaller member of the lowest-
	 * product pair so selective residual predicates fire before unrelated
	 * disconnected cross products. For disconnected cross products, never
	 * hoist a throwing component ahead of an earlier unused component so an
	 * earlier runtime-empty relation still gates a later throwing lateral.
	 */
	const std::vector<bool> none_used(n_comp, false);
	size_t start_c = 0;
	for (size_t i = 1; i < n_comp; ++i) {
		if (blocked_by_earlier_unused(i, none_used)) {
			continue;
		}
		if (component_plans[i]->estimated_cardinality < component_plans[start_c]->estimated_cardinality) {
			start_c = i;
		}
	}
	if (!residual_filters.empty() &&
		component_plans[start_c]->estimated_cardinality > 1) {
		bool found_pair = false;
		double best_pair_prod = 0.0;
		for (size_t i = 0; i < n_comp; ++i) {
			for (size_t j = i + 1; j < n_comp; ++j) {
				bool covers_any = false;
				for (size_t fi = 0; fi < residual_filters.size(); ++fi) {
					if (!residual_filters[fi] || res_refs[fi].empty()) continue;
					bool touches_i = false, touches_j = false, all_in_ij = true;
					for (size_t t : res_refs[fi]) {
						const bool in_i = comp_tables[i].count(t) != 0;
						const bool in_j = comp_tables[j].count(t) != 0;
						if (!in_i && !in_j) { all_in_ij = false; break; }
						if (in_i) touches_i = true;
						if (in_j) touches_j = true;
					}
					if (all_in_ij && touches_i && touches_j) {
						covers_any = true;
						break;
					}
				}
				if (!covers_any) continue;
				const double prod =
					static_cast<double>(std::max<size_t>(1, component_plans[i]->estimated_cardinality)) *
					static_cast<double>(std::max<size_t>(1, component_plans[j]->estimated_cardinality));
				if (!found_pair || prod < best_pair_prod) {
					found_pair = true;
					best_pair_prod = prod;
					start_c = (component_plans[i]->estimated_cardinality <=
							   component_plans[j]->estimated_cardinality) ? i : j;
				}
			}
		}
	}

	std::vector<bool> comp_used(n_comp, false);
	comp_used[start_c] = true;
	auto result = std::move(component_plans[start_c]);
	std::set<size_t> current_tables = comp_tables[start_c];

	for (size_t step = 1; step < n_comp; ++step) {
		size_t best_c = n_comp;
		bool best_covers_residual = false;
		size_t best_card = 0;
		for (size_t c = 0; c < n_comp; ++c) {
			if (comp_used[c]) continue;
			bool covers_res = false;
			for (size_t fi = 0; fi < residual_filters.size(); ++fi) {
				if (!residual_filters[fi] || res_refs[fi].empty()) continue;
				bool touches_c = false, all_covered = true;
				for (size_t t : res_refs[fi]) {
					const bool in_cur = current_tables.count(t) != 0;
					const bool in_c = comp_tables[c].count(t) != 0;
					if (!in_cur && !in_c) { all_covered = false; break; }
					if (in_c) touches_c = true;
				}
				if (all_covered && touches_c) {
					covers_res = true;
					break;
				}
			}
			if (!covers_res && blocked_by_earlier_unused(c, comp_used)) {
				continue;
			}
			const size_t card = component_plans[c]->estimated_cardinality;
			if (best_c == n_comp ||
				(covers_res && !best_covers_residual) ||
				(covers_res == best_covers_residual && card < best_card)) {
				best_c = c;
				best_covers_residual = covers_res;
				best_card = card;
			}
		}

		comp_used[best_c] = true;
		current_tables.insert(comp_tables[best_c].begin(), comp_tables[best_c].end());

		std::vector<std::unique_ptr<Expression>> step_conds;
		for (size_t fi = 0; fi < residual_filters.size(); ++fi) {
			if (!residual_filters[fi] || res_refs[fi].empty()) continue;
			bool all_cov = true;
			for (size_t t : res_refs[fi]) {
				if (current_tables.count(t) == 0) { all_cov = false; break; }
			}
			if (all_cov) {
				step_conds.push_back(std::move(residual_filters[fi]));
			}
		}

		if (step_conds.empty()) {
			auto cross_product = std::make_unique<LogicalCrossProduct>();
			cross_product->children.push_back(std::move(result));
			cross_product->children.push_back(std::move(component_plans[best_c]));
			cross_product->estimated_cardinality = SaturatingCardinalityMul(
				cross_product->children[0]->estimated_cardinality,
				cross_product->children[1]->estimated_cardinality);
			result = std::move(cross_product);
		} else {
			auto j = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
			auto left_stats = statistics_helper.Extract(*result);
			auto right_stats = statistics_helper.Extract(*component_plans[best_c]);
			std::vector<Expression *> ptrs;
			ptrs.reserve(step_conds.size());
			for (auto &e : step_conds) ptrs.push_back(e.get());
			j->conditions = std::move(step_conds);
			j->children.push_back(std::move(result));
			j->children.push_back(std::move(component_plans[best_c]));
			j->estimated_cardinality =
				statistics_helper.EstimateJoinCardinality(left_stats, right_stats, ptrs);
			result = std::move(j);
		}
	}

	std::vector<std::unique_ptr<Expression>> leftover_residuals;
	for (auto &rf : residual_filters) {
		if (rf) leftover_residuals.push_back(std::move(rf));
	}
	if (!leftover_residuals.empty()) {
		auto filter = std::make_unique<LogicalFilter>();
		filter->expressions = std::move(leftover_residuals);
		filter->children.push_back(std::move(result));
		filter->estimated_cardinality = statistics_helper.EstimateFilterCardinality(
			statistics_helper.Extract(*filter->children[0]), filter->expressions);
		result = std::move(filter);
	}
	return result;
}

static std::unique_ptr<LogicalOperator>
PushInnerJoinsBelowLeftJoins(
	std::unique_ptr<LogicalOperator> plan,
	const StatsProvider *stats_provider)
{
	if (!plan) {
		return nullptr;
	}
	for (auto &child : plan->children) {
		child = PushInnerJoinsBelowLeftJoins(std::move(child), stats_provider);
	}
	if (plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN || plan->children.size() != 2) {
		return plan;
	}
	auto *inner = static_cast<LogicalComparisonJoin *>(plan.get());
	if (inner->join_type != JOIN_INNER || inner->dependent || inner->conditions.empty() ||
		!inner->children[0] || !inner->children[1]) {
		return plan;
	}

	for (size_t lj_side = 0; lj_side < 2; ++lj_side) {
		const size_t other_side = 1 - lj_side;
		LogicalOperator *cand = inner->children[lj_side].get();
		LogicalFilter *wrap_filter = nullptr;
		if (cand->type == LogicalOperatorType::LOGICAL_FILTER &&
			cand->children.size() == 1 && cand->children[0]) {
			wrap_filter = static_cast<LogicalFilter *>(cand);
			cand = wrap_filter->children[0].get();
		}
		if (cand->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
			cand->children.size() != 2 || !cand->children[0] || !cand->children[1]) {
			continue;
		}
		auto *left_join = static_cast<LogicalComparisonJoin *>(cand);
		if (left_join->join_type != JOIN_LEFT || left_join->dependent) {
			continue;
		}

		std::set<size_t> a_tables;
		std::set<size_t> b_tables;
		std::set<size_t> c_tables;
		CollectOutputTables(left_join->children[0].get(), a_tables);
		CollectOutputTables(left_join->children[1].get(), b_tables);
		CollectOutputTables(inner->children[other_side].get(), c_tables);

		std::set<size_t> ac_tables = a_tables;
		ac_tables.insert(c_tables.begin(), c_tables.end());

		bool conds_valid = true;
		bool refs_a = false;
		bool refs_c = false;
		for (const auto &cond : inner->conditions) {
			if (!cond || !IsGuaranteedNonThrowingOptimizerExpr(cond.get())) {
				conds_valid = false;
				break;
			}
			std::set<size_t> refs;
			CollectReferencedTables(cond.get(), refs);
			if (refs.empty() || !IsSubset(refs, ac_tables)) {
				conds_valid = false;
				break;
			}
			for (size_t t : refs) {
				if (a_tables.count(t)) refs_a = true;
				if (c_tables.count(t)) refs_c = true;
			}
		}
		if (!conds_valid || !refs_a || !refs_c) {
			continue;
		}
		bool lj_conds_safe = true;
		for (const auto &lj_cond : left_join->conditions) {
			if (!lj_cond || !IsGuaranteedNonThrowingOptimizerExpr(lj_cond.get())) {
				lj_conds_safe = false;
				break;
			}
		}
		if (!lj_conds_safe ||
			!IsSubplanGuaranteedNonThrowing(left_join->children[1].get(), true)) {
			continue;
		}
		if (!IsSubplanGuaranteedNonThrowing(inner->children[other_side].get(), true) &&
			(wrap_filter != nullptr || !IsSubplanGuaranteedNonThrowing(left_join, true))) {
			continue;
		}

		if (wrap_filter != nullptr) {
			std::set<size_t> ab_tables = a_tables;
			ab_tables.insert(b_tables.begin(), b_tables.end());
			bool filter_valid = true;
			for (const auto &fe : wrap_filter->expressions) {
				if (!fe || !IsGuaranteedNonThrowingOptimizerExpr(fe.get())) {
					filter_valid = false;
					break;
				}
				std::set<size_t> refs;
				CollectReferencedTables(fe.get(), refs);
				if (!IsSubset(refs, ab_tables)) {
					filter_valid = false;
					break;
				}
			}
			if (!filter_valid) {
				continue;
			}
		}

		RelationStatisticsHelper stats_helper(stats_provider);
		auto a_stats = stats_helper.Extract(*left_join->children[0]);
		auto c_stats = stats_helper.Extract(*inner->children[other_side]);
		std::vector<Expression *> cond_ptrs;
		cond_ptrs.reserve(inner->conditions.size());
		for (const auto &c : inner->conditions) cond_ptrs.push_back(c.get());
		const size_t ac_card = stats_helper.EstimateJoinCardinality(a_stats, c_stats, cond_ptrs);
		if (a_stats.cardinality == 0 || ac_card >= a_stats.cardinality) {
			continue;
		}

		auto lj_subtree = std::move(inner->children[lj_side]);
		auto c_subtree = std::move(inner->children[other_side]);
		std::unique_ptr<LogicalOperator> a_subtree = std::move(left_join->children[0]);

		inner->children[0] = std::move(a_subtree);
		inner->children[1] = std::move(c_subtree);
		inner->estimated_cardinality = ac_card;

		auto new_inner = PushInnerJoinsBelowLeftJoins(std::move(plan), stats_provider);
		left_join->children[0] = std::move(new_inner);
		RecomputeNonReorderableBinaryCardinality(left_join, stats_provider);
		if (wrap_filter != nullptr) {
			wrap_filter->estimated_cardinality = stats_helper.EstimateFilterCardinality(
				stats_helper.Extract(*wrap_filter->children[0]), wrap_filter->expressions);
		}
		return lj_subtree;
	}
	return plan;
}

std::unique_ptr<LogicalOperator>
JoinOrderOptimizer::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan) {
		return nullptr;
	}
	plan = PushInnerJoinsBelowLeftJoins(std::move(plan), stats_provider_);
	{
		std::set<const LogicalComparisonJoin *> pre_pushed_semis;
		plan = PushSelectiveSemiJoinsDown(std::move(plan), pre_pushed_semis, stats_provider_);
		if (!pre_pushed_semis.empty())
			PruneDanglingSemiReferences(plan, pre_pushed_semis);
	}
	std::set<const LogicalComparisonJoin *> post_pushed_semis;
	auto rewritten = PushSelectiveSemiJoinsDown(
		Rewrite(std::move(plan)), post_pushed_semis, stats_provider_);
	if (!post_pushed_semis.empty())
		PruneDanglingSemiReferences(rewritten, post_pushed_semis);
	NormalizeJoinCardinality(rewritten.get());
	return rewritten;
}

}  // namespace yaap
