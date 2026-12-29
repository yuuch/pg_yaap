#include "optimizer/planner/decorrelation/decorrelate_dependent_join.hpp"

#include "functions/function_registry.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_identity.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/planner/decorrelation/decorrelate_internal.hpp"
#include "optimizer/planner/decorrelation/decorrelate_rewrite_utils.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <map>
#include <unordered_map>

namespace yaap {

namespace {

using namespace decorrelate_detail;

bool
OrdersReferenceOnlyAllowedTables(const LogicalOrder &order, const std::set<size_t> &allowed_tables)
{
	for (const auto &entry : order.orders) {
		if (!ExpressionReferencesOnlyAllowedTables(entry.expression.get(), allowed_tables)) {
			return false;
		}
	}
	return true;
}

bool
IsEqualityColumnComparison(Expression *expression,
						   BoundColumnRefExpression *&left,
						   BoundColumnRefExpression *&right)
{
	left = nullptr;
	right = nullptr;
	if (!expression || expression->type != ExpressionType::BOUND_FUNCTION) {
		return false;
	}
	auto *function = static_cast<BoundFunctionExpression *>(expression);
	if (function->function_name != "=" || function->children.size() != 2) {
		return false;
	}
	left = dynamic_cast<BoundColumnRefExpression *>(function->children[0].get());
	right = dynamic_cast<BoundColumnRefExpression *>(function->children[1].get());
	return left != nullptr && right != nullptr;
}

void
CollectSubtreeReferencedTables(LogicalOperator *op, std::set<size_t> &out)
{
	if (!op) {
		return;
	}
	CollectOutputTables(op, out);
	switch (op->type) {
		case LogicalOperatorType::LOGICAL_GET: {
			auto *get = static_cast<LogicalGet *>(op);
			for (auto &expression : get->filters) {
				CollectReferencedTables(expression.get(), out);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			auto *filter = static_cast<LogicalFilter *>(op);
			for (auto &expression : filter->expressions) {
				CollectReferencedTables(expression.get(), out);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			auto *projection = static_cast<LogicalProjection *>(op);
			for (auto &expression : projection->expressions) {
				CollectReferencedTables(expression.get(), out);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			auto *aggregate = static_cast<LogicalAggregate *>(op);
			for (auto &expression : aggregate->groups) {
				CollectReferencedTables(expression.get(), out);
			}
			for (auto &expression : aggregate->expressions) {
				CollectReferencedTables(expression.get(), out);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			auto *join = static_cast<LogicalComparisonJoin *>(op);
			for (auto &expression : join->conditions) {
				CollectReferencedTables(expression.get(), out);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			auto *distinct = static_cast<LogicalDistinct *>(op);
			for (auto &expression : distinct->expressions) {
				CollectReferencedTables(expression.get(), out);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			auto *order = static_cast<LogicalOrder *>(op);
			for (auto &entry : order->orders) {
				CollectReferencedTables(entry.expression.get(), out);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			auto *window = static_cast<LogicalWindow *>(op);
			for (auto &expression : window->partitions) {
				CollectReferencedTables(expression.get(), out);
			}
			for (auto &entry : window->orders) {
				CollectReferencedTables(entry.expression.get(), out);
			}
			for (auto &we : window->window_exprs) {
				for (auto &a : we.args) {
					CollectReferencedTables(a.get(), out);
				}
				CollectReferencedTables(we.filter_expr.get(), out);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			auto *limit = static_cast<LogicalLimit *>(op);
			CollectReferencedTables(limit->limit_count.get(), out);
			CollectReferencedTables(limit->limit_offset.get(), out);
			break;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
			auto *expand = static_cast<LogicalExpandRows *>(op);
			CollectReferencedTables(expand->repeat_count.get(), out);
			break;
		}
		default:
			break;
	}
	for (auto &child : op->children) {
		CollectSubtreeReferencedTables(child.get(), out);
	}
}

bool
BuildSemiJoinVisibleBindingReplacements(
	const LogicalComparisonJoin &join,
	std::set<size_t> &hidden_tables,
	std::map<std::pair<size_t, size_t>, ColumnBinding> &replacements)
{
	hidden_tables.clear();
	replacements.clear();
	if ((join.join_type != JOIN_SEMI &&
		 join.join_type != JOIN_ANTI &&
		 join.join_type != JOIN_MARK) ||
		join.children.size() != 2 || !join.children[0] || !join.children[1]) {
		return true;
	}

	std::set<size_t> visible_tables;
	CollectOutputTables(join.children[0].get(), visible_tables);
	CollectOutputTables(join.children[1].get(), hidden_tables);

	for (const auto &condition : join.conditions) {
		BoundColumnRefExpression *left = nullptr;
		BoundColumnRefExpression *right = nullptr;
		if (!IsEqualityColumnComparison(condition.get(), left, right)) {
			continue;
		}
		const bool left_visible = visible_tables.find(left->binding.table_index.index) != visible_tables.end();
		const bool right_visible = visible_tables.find(right->binding.table_index.index) != visible_tables.end();
		if (left_visible && !right_visible) {
			replacements[std::make_pair(right->binding.table_index.index, right->binding.column_index.index)] =
				left->binding;
		} else if (right_visible && !left_visible) {
			replacements[std::make_pair(left->binding.table_index.index, left->binding.column_index.index)] =
				right->binding;
		}
	}
	return true;
}

bool
RewriteSemiJoinExpressionsToVisibleOutputs(
	const std::set<size_t> &hidden_tables,
	const std::map<std::pair<size_t, size_t>, ColumnBinding> &replacements,
	std::vector<std::unique_ptr<Expression>> &expressions,
	bool drop_tautologies)
{
	if (expressions.empty() || (hidden_tables.empty() && replacements.empty())) {
		return true;
	}

	std::vector<std::unique_ptr<Expression>> rewritten_filters;
	rewritten_filters.reserve(expressions.size());
	for (auto &expression : expressions) {
		auto rewritten = CloneExpressionWithBindingReplacements(expression.get(), replacements);
		if (!rewritten) {
			return false;
		}
		BoundColumnRefExpression *left = nullptr;
		BoundColumnRefExpression *right = nullptr;
		if (drop_tautologies &&
			IsEqualityColumnComparison(rewritten.get(), left, right) &&
			left->binding.table_index.index == right->binding.table_index.index &&
			left->binding.column_index.index == right->binding.column_index.index) {
			continue;
		}
		std::set<size_t> referenced_tables;
		CollectReferencedTables(rewritten.get(), referenced_tables);
		for (auto table_index : referenced_tables) {
			if (hidden_tables.find(table_index) != hidden_tables.end()) {
				return false;
			}
		}
		rewritten_filters.push_back(std::move(rewritten));
	}
	expressions = std::move(rewritten_filters);
	return true;
}

void
KeepSemiJoinHiddenLiftedFiltersOnRight(
	const std::set<size_t> &allowed_tables,
	LogicalComparisonJoin &join,
	std::unique_ptr<LogicalOperator> &right_child,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	(void) allowed_tables;
	if ((join.join_type != JOIN_SEMI &&
		 join.join_type != JOIN_ANTI &&
		 join.join_type != JOIN_MARK) ||
		!right_child || lifted_filters.empty()) {
		return;
	}

	std::set<size_t> right_subtree_tables;
	CollectSubtreeReferencedTables(right_child.get(), right_subtree_tables);

	std::vector<std::unique_ptr<Expression>> hidden_filters;
	std::vector<std::unique_ptr<Expression>> keep_filters;
	hidden_filters.reserve(lifted_filters.size());
	keep_filters.reserve(lifted_filters.size());
	for (auto &expression : lifted_filters) {
		std::set<size_t> referenced_tables;
		CollectReferencedTables(expression.get(), referenced_tables);
		if (!referenced_tables.empty() && IsSubset(referenced_tables, right_subtree_tables)) {
			hidden_filters.push_back(std::move(expression));
		} else {
			keep_filters.push_back(std::move(expression));
		}
	}
	if (!hidden_filters.empty()) {
		right_child = MakeFilterNode(std::move(right_child), std::move(hidden_filters));
	}
	lifted_filters = std::move(keep_filters);
}

struct ParsedLiftedEquality {
	size_t projection_index = 0;
	std::unique_ptr<Expression> inner_expr;
	std::unique_ptr<Expression> outer_expr;
};

struct ProjOuterKey {
	size_t projection_index = 0;
	const Expression *outer_expr = nullptr;
};

struct ProjOuterKeyHash {
	size_t operator()(const ProjOuterKey &k) const noexcept
	{
		size_t h = std::hash<size_t>{}(k.projection_index);
		size_t eh = ExprPtrHash{}(k.outer_expr);
		return h ^ (eh + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
	}
};

struct ProjOuterKeyEqual {
	bool operator()(const ProjOuterKey &a, const ProjOuterKey &b) const noexcept
	{
		return a.projection_index == b.projection_index &&
			   ExpressionsSemanticallyEqual(a.outer_expr, b.outer_expr);
	}
};

using ProjOuterSet = std::unordered_map<ProjOuterKey, size_t, ProjOuterKeyHash, ProjOuterKeyEqual>;

ssize_t
FindProjectionExpressionIndex(LogicalProjection &projection, const Expression *target)
{
	for (size_t idx = 0; idx < projection.expressions.size(); ++idx) {
		if (ExpressionsSemanticallyEqual(projection.expressions[idx].get(), target)) {
			return static_cast<ssize_t>(idx);
		}
	}
	return -1;
}

bool
ParseLiftedEquality(Expression *expression,
					const std::set<size_t> &allowed_tables,
					ParsedLiftedEquality &parsed)
{
	std::unique_ptr<Expression> inner_expr;
	std::unique_ptr<Expression> outer_expr;
	if (!ExtractDecorrelatedEquality(expression, allowed_tables, inner_expr, outer_expr)) {
		return false;
	}
	parsed.inner_expr = std::move(inner_expr);
	parsed.outer_expr = std::move(outer_expr);
	return true;
}

bool
CollectUnaryBranchEqualities(LogicalProjection &projection,
							 LogicalOperator *op,
							 const std::set<size_t> &branch_allowed_tables,
							 std::vector<ParsedLiftedEquality> &out_entries,
							 ProjOuterSet &out_lookup)
{
	out_entries.clear();
	out_lookup.clear();
	bool found = false;

	auto record_expr = [&](const std::unique_ptr<Expression> &expression) -> bool {
		if (ExpressionReferencesOnlyAllowedTables(expression.get(), branch_allowed_tables)) {
			return false;
		}
		ParsedLiftedEquality parsed;
		if (!ParseLiftedEquality(expression.get(), branch_allowed_tables, parsed)) {
			return false;
		}
		ssize_t projection_index = FindProjectionExpressionIndex(projection, parsed.inner_expr.get());
		if (projection_index < 0) {
			return false;
		}
		parsed.projection_index = static_cast<size_t>(projection_index);
		ProjOuterKey key{parsed.projection_index, parsed.outer_expr.get()};
		if (out_lookup.find(key) != out_lookup.end()) {
			return false;
		}
		const size_t entry_idx = out_entries.size();
		out_entries.push_back(std::move(parsed));
		out_lookup.emplace(
			ProjOuterKey{out_entries[entry_idx].projection_index,
						 out_entries[entry_idx].outer_expr.get()},
			entry_idx);
		found = true;
		return true;
	};

	while (op) {
		if (op->type == LogicalOperatorType::LOGICAL_FILTER) {
			auto *filter = static_cast<LogicalFilter *>(op);
			for (const auto &expression : filter->expressions) {
				if (!record_expr(expression)) {
					return false;
				}
			}
		} else if (op->type == LogicalOperatorType::LOGICAL_GET) {
			auto *get = static_cast<LogicalGet *>(op);
			for (const auto &expression : get->filters) {
				if (!record_expr(expression)) {
					return false;
				}
			}
			return found;
		}

		if (op->children.size() != 1) {
			return false;
		}
		op = op->children[0].get();
	}
	return false;
}

LogicalOperator *
FindUnaryLeafRoot(LogicalOperator *op)
{
	while (op && op->type != LogicalOperatorType::LOGICAL_GET) {
		if (op->children.size() != 1) {
			return nullptr;
		}
		op = op->children[0].get();
	}
	return op;
}

}  // namespace

bool
DecorrelateDependentJoin::ExpressionReferencesAllowedTables(
	Expression *expression,
	const std::set<size_t> &allowed_tables) const
{
	return ExpressionReferencesOnlyAllowedTables(expression, allowed_tables);
}

bool
DecorrelateDependentJoin::SubtreeHasCorrelatedReferences(
	LogicalOperator *op,
	const std::set<size_t> &allowed_tables) const
{
	if (!op) {
		return false;
	}

	switch (op->type) {
		case LogicalOperatorType::LOGICAL_GET: {
			auto *get = static_cast<LogicalGet *>(op);
			if (!ExpressionsReferenceOnlyAllowedTables(get->filters, allowed_tables)) {
				return true;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			auto *filter = static_cast<LogicalFilter *>(op);
			if (!ExpressionsReferenceOnlyAllowedTables(filter->expressions, allowed_tables)) {
				return true;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			auto *projection = static_cast<LogicalProjection *>(op);
			if (!ExpressionsReferenceOnlyAllowedTables(projection->expressions, allowed_tables)) {
				return true;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			auto *aggregate = static_cast<LogicalAggregate *>(op);
			if (!ExpressionsReferenceOnlyAllowedTables(aggregate->groups, allowed_tables) ||
				!ExpressionsReferenceOnlyAllowedTables(aggregate->expressions, allowed_tables)) {
				return true;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
			break;
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			auto *distinct = static_cast<LogicalDistinct *>(op);
			if (!ExpressionsReferenceOnlyAllowedTables(distinct->expressions, allowed_tables)) {
				return true;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			auto *order = static_cast<LogicalOrder *>(op);
			if (!OrdersReferenceOnlyAllowedTables(*order, allowed_tables)) {
				return true;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			auto *window = static_cast<LogicalWindow *>(op);
			if (!ExpressionsReferenceOnlyAllowedTables(window->partitions, allowed_tables)) {
				return true;
			}
			for (const auto &order : window->orders) {
				if (!ExpressionReferencesAllowedTables(order.expression.get(), allowed_tables)) {
					return true;
				}
			}
			for (const auto &we : window->window_exprs) {
				if (!ExpressionsReferenceOnlyAllowedTables(we.args, allowed_tables) ||
					!ExpressionReferencesAllowedTables(we.filter_expr.get(), allowed_tables)) {
					return true;
				}
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			auto *limit = static_cast<LogicalLimit *>(op);
			if (!ExpressionReferencesAllowedTables(limit->limit_count.get(), allowed_tables) ||
				!ExpressionReferencesAllowedTables(limit->limit_offset.get(), allowed_tables)) {
				return true;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
			auto *expand = static_cast<LogicalExpandRows *>(op);
			if (!ExpressionReferencesAllowedTables(expand->repeat_count.get(), allowed_tables)) {
				return true;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			auto *join = static_cast<LogicalComparisonJoin *>(op);
			if (!ExpressionsReferenceOnlyAllowedTables(join->conditions, allowed_tables)) {
				return true;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		case LogicalOperatorType::LOGICAL_DELIM_GET:
		case LogicalOperatorType::LOGICAL_DUMMY:
			break;
		case LogicalOperatorType::LOGICAL_VALUES: {
			const auto *values = static_cast<const LogicalValues *>(op);
			for (const auto &row : values->rows) {
				if (!ExpressionsReferenceOnlyAllowedTables(row, allowed_tables)) {
					return true;
				}
			}
			break;
		}
		default:
			return true;
	}

	for (auto &child : op->children) {
		if (SubtreeHasCorrelatedReferences(child.get(), allowed_tables)) {
			return true;
		}
	}
	return false;
}

void
DecorrelateDependentJoin::InitializeTableIndexAllocator(LogicalOperator *plan)
{
	next_table_index_ = 0;
	std::set<size_t> table_indexes;
	CollectOutputTables(plan, table_indexes);
	for (auto table_index : table_indexes) {
		next_table_index_ = std::max(next_table_index_, table_index + 1);
	}
}

TableIndex
DecorrelateDependentJoin::AllocateTableIndex()
{
	return TableIndex{next_table_index_++};
}

void
DecorrelateDependentJoin::SplitConjunctions(std::vector<std::unique_ptr<Expression>> &expressions)
{
	SplitConjunctionList(expressions);
}

bool
DecorrelateDependentJoin::ContainsBlockingOperator(LogicalOperator *op) const
{
	if (!op) {
		return false;
	}

	switch (op->type) {
		case LogicalOperatorType::LOGICAL_GET:
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_PROJECTION:
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN:
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		case LogicalOperatorType::LOGICAL_DELIM_GET:
		case LogicalOperatorType::LOGICAL_DUMMY:
		case LogicalOperatorType::LOGICAL_VALUES:
			break;
		default:
			return true;
	}

	for (auto &child : op->children) {
		if (ContainsBlockingOperator(child.get())) {
			return true;
		}
	}
	return false;
}

void
DecorrelateDependentJoin::ExtractCorrelatedExpressions(
	std::vector<std::unique_ptr<Expression>> &expressions,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	SplitConjunctions(expressions);

	std::vector<std::unique_ptr<Expression>> keep_filters;
	for (auto &expression : expressions) {
		if (ExpressionReferencesAllowedTables(expression.get(), allowed_tables)) {
			keep_filters.push_back(std::move(expression));
		} else {
			lifted_filters.push_back(std::move(expression));
		}
	}
	expressions = std::move(keep_filters);
}

bool
DecorrelateDependentJoin::PushDownGet(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	auto *get = static_cast<LogicalGet *>(plan.get());
	ExtractCorrelatedExpressions(get->filters, allowed_tables, lifted_filters);
	return true;
}

bool
DecorrelateDependentJoin::PushDownFilter(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	if (plan->children.size() != 1) {
		return false;
	}
	std::vector<std::unique_ptr<Expression>> child_lifted_filters;
	if (!PushDownCorrelatedNode(plan->children[0], allowed_tables, child_lifted_filters)) {
		RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, child_lifted_filters);
		return false;
	}
	for (auto &expression : child_lifted_filters) {
		lifted_filters.push_back(std::move(expression));
	}

	auto *filter = static_cast<LogicalFilter *>(plan.get());
	ExtractCorrelatedExpressions(filter->expressions, allowed_tables, lifted_filters);
	if (filter->expressions.empty()) {
		auto child = std::move(plan->children[0]);
		plan = std::move(child);
	}
	return true;
}

bool
DecorrelateDependentJoin::PushDownProjection(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	auto *projection = static_cast<LogicalProjection *>(plan.get());
	if (!ExpressionsReferenceOnlyAllowedTables(projection->expressions, allowed_tables) ||
		plan->children.size() != 1) {
		return false;
	}
	std::vector<std::unique_ptr<Expression>> child_lifted_filters;
	if (!PushDownCorrelatedNode(plan->children[0], allowed_tables, child_lifted_filters) ||
		!RewriteLiftedFiltersThroughProjection(*projection, allowed_tables, child_lifted_filters)) {
		RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, child_lifted_filters);
		return false;
	}
	for (auto &expression : child_lifted_filters) {
		lifted_filters.push_back(std::move(expression));
	}
	return true;
}

bool
DecorrelateDependentJoin::PushDownAggregate(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	auto *aggregate = static_cast<LogicalAggregate *>(plan.get());
	if (!ExpressionsReferenceOnlyAllowedTables(aggregate->groups, allowed_tables) ||
		!ExpressionsReferenceOnlyAllowedTables(aggregate->expressions, allowed_tables) ||
		plan->children.size() != 1) {
		return false;
	}
	std::vector<std::unique_ptr<Expression>> child_lifted_filters;
	if (!PushDownCorrelatedNode(plan->children[0], allowed_tables, child_lifted_filters) ||
		!RewriteLiftedFiltersThroughAggregate(*aggregate, allowed_tables, child_lifted_filters)) {
		RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, child_lifted_filters);
		return false;
	}
	for (auto &expression : child_lifted_filters) {
		lifted_filters.push_back(std::move(expression));
	}
	return true;
}

bool
DecorrelateDependentJoin::PushDownDistinct(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	auto *distinct = static_cast<LogicalDistinct *>(plan.get());
	if (!ExpressionsReferenceOnlyAllowedTables(distinct->expressions, allowed_tables) ||
		plan->children.size() != 1) {
		return false;
	}
	std::vector<std::unique_ptr<Expression>> child_lifted_filters;
	if (!PushDownCorrelatedNode(plan->children[0], allowed_tables, child_lifted_filters) ||
		!AddCorrelatedKeysToDistinct(*distinct, allowed_tables, child_lifted_filters)) {
		RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, child_lifted_filters);
		return false;
	}
	for (auto &expression : child_lifted_filters) {
		lifted_filters.push_back(std::move(expression));
	}
	return true;
}

bool
DecorrelateDependentJoin::PushDownSetOperation(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	auto *setop = static_cast<LogicalSetOperation *>(plan.get());
	if (setop->setop_type != SetOperationType::UNION || !setop->all || plan->children.size() != 2) {
		return false;
	}

	auto *left_projection = plan->children[0] && plan->children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION
		? static_cast<LogicalProjection *>(plan->children[0].get())
		: nullptr;
	auto *right_projection = plan->children[1] && plan->children[1]->type == LogicalOperatorType::LOGICAL_PROJECTION
		? static_cast<LogicalProjection *>(plan->children[1].get())
		: nullptr;
	if (!left_projection || !right_projection ||
		!ExpressionsReferenceOnlyAllowedTables(left_projection->expressions, allowed_tables) ||
		!ExpressionsReferenceOnlyAllowedTables(right_projection->expressions, allowed_tables) ||
		plan->children[0]->children.size() != 1 ||
		plan->children[1]->children.size() != 1) {
		return false;
	}

	std::set<size_t> left_allowed_tables;
	std::set<size_t> right_allowed_tables;
	CollectOutputTables(plan->children[0]->children[0].get(), left_allowed_tables);
	CollectOutputTables(plan->children[1]->children[0].get(), right_allowed_tables);

	if (!FindUnaryLeafRoot(plan->children[0]->children[0].get()) ||
		!FindUnaryLeafRoot(plan->children[1]->children[0].get())) {
		return false;
	}

	std::vector<ParsedLiftedEquality> left_entries;
	ProjOuterSet left_lookup;
	std::vector<ParsedLiftedEquality> right_entries;
	ProjOuterSet right_lookup;
	if (!CollectUnaryBranchEqualities(*left_projection, plan->children[0]->children[0].get(), left_allowed_tables,
									  left_entries, left_lookup) ||
		!CollectUnaryBranchEqualities(*right_projection, plan->children[1]->children[0].get(), right_allowed_tables,
									  right_entries, right_lookup)) {
		return false;
	}

	if (left_entries.size() != right_entries.size()) {
		return false;
	}
	for (const auto &entry : left_entries) {
		ProjOuterKey key{entry.projection_index, entry.outer_expr.get()};
		if (right_lookup.find(key) == right_lookup.end() ||
			entry.projection_index >= setop->output_names.size()) {
			return false;
		}
	}

	std::vector<std::unique_ptr<Expression>> left_lifted_filters;
	std::vector<std::unique_ptr<Expression>> right_lifted_filters;
	if (!PushDownCorrelatedNode(plan->children[0]->children[0], left_allowed_tables, left_lifted_filters) ||
		!PushDownCorrelatedNode(plan->children[1]->children[0], right_allowed_tables, right_lifted_filters) ||
		left_lifted_filters.size() != left_entries.size() ||
		right_lifted_filters.size() != left_entries.size()) {
		RestoreLiftedFiltersToChild(
			plan->children[0]->children[0], plan->children[0]->estimated_cardinality, left_lifted_filters);
		RestoreLiftedFiltersToChild(
			plan->children[1]->children[0], plan->children[1]->estimated_cardinality, right_lifted_filters);
		return false;
	}

	std::vector<std::unique_ptr<Expression>> rewritten_filters;
	rewritten_filters.reserve(left_entries.size());
	for (auto &entry : left_entries) {
		const auto out_type = entry.outer_expr ? entry.outer_expr->return_type : core::LogicalType::Invalid();
		auto equality = MakeBoundComparison(
			"=",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{setop->table_index, ProjectionIndex{entry.projection_index}},
				"setop",
				setop->output_names[entry.projection_index],
				out_type),
			std::move(entry.outer_expr));
		rewritten_filters.push_back(std::move(equality));
	}

	lifted_filters = std::move(rewritten_filters);
	return true;
}

bool
DecorrelateDependentJoin::PushDownOrder(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	auto *order = static_cast<LogicalOrder *>(plan.get());
	if (!OrdersReferenceOnlyAllowedTables(*order, allowed_tables) || plan->children.size() != 1) {
		return false;
	}
	return PushDownCorrelatedNode(plan->children[0], allowed_tables, lifted_filters);
}

bool
DecorrelateDependentJoin::PushDownExpandRows(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	auto *expand = static_cast<LogicalExpandRows *>(plan.get());
	if (!ExpressionReferencesAllowedTables(expand->repeat_count.get(), allowed_tables) ||
		plan->children.size() != 1) {
		return false;
	}
	return PushDownCorrelatedNode(plan->children[0], allowed_tables, lifted_filters);
}

bool
DecorrelateDependentJoin::PushDownWindow(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	auto *window = static_cast<LogicalWindow *>(plan.get());
	if (!ExpressionsReferenceOnlyAllowedTables(window->partitions, allowed_tables) ||
		plan->children.size() != 1) {
		return false;
	}
	for (const auto &order : window->orders) {
		if (!ExpressionReferencesAllowedTables(order.expression.get(), allowed_tables)) {
			return false;
		}
	}
	for (const auto &we : window->window_exprs) {
		if (!ExpressionsReferenceOnlyAllowedTables(we.args, allowed_tables) ||
			!ExpressionReferencesAllowedTables(we.filter_expr.get(), allowed_tables)) {
			return false;
		}
	}

	std::vector<std::unique_ptr<Expression>> child_lifted_filters;
	if (!PushDownCorrelatedNode(plan->children[0], allowed_tables, child_lifted_filters)) {
		RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, child_lifted_filters);
		return false;
	}

	const size_t initial_part_count = window->partitions.size();
	ExprIdentitySet partition_exprs;
	for (const auto &part : window->partitions) {
		partition_exprs.insert(part.get());
	}

	for (const auto &expression : child_lifted_filters) {
		std::unique_ptr<Expression> inner_expr;
		std::unique_ptr<Expression> outer_expr;
		if (ExtractDecorrelatedEquality(expression.get(), allowed_tables, inner_expr, outer_expr)) {
			auto *fn = static_cast<BoundFunctionExpression *>(expression.get());
			if ((fn->bound_fn.IsValid() && fn->bound_fn.provider != core::FunctionProviderKind::NATIVE) ||
				!inner_expr->return_type.SupportsHashEq()) {
				window->partitions.resize(initial_part_count);
				RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, child_lifted_filters);
				return false;
			}
			if (partition_exprs.find(inner_expr.get()) == partition_exprs.end()) {
				const Expression *key = inner_expr.get();
				window->partitions.push_back(std::move(inner_expr));
				partition_exprs.insert(key);
			}
			continue;
		}
		if (ExpressionReferencesAnyAllowedTable(expression.get(), allowed_tables)) {
			window->partitions.resize(initial_part_count);
			RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, child_lifted_filters);
			return false;
		}
	}

	for (auto &expression : child_lifted_filters) {
		lifted_filters.push_back(std::move(expression));
	}
	return true;
}

bool
DecorrelateDependentJoin::PushDownLimit(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	auto *limit = static_cast<LogicalLimit *>(plan.get());
	Expression *eff_limit_count = nullptr;
	Expression *eff_limit_offset = nullptr;
	if (!ValidateDecorrelatedLimitSpecs(limit, eff_limit_count, eff_limit_offset) ||
		!ExpressionReferencesAllowedTables(limit->limit_count.get(), allowed_tables) ||
		!ExpressionReferencesAllowedTables(limit->limit_offset.get(), allowed_tables) ||
		plan->children.size() != 1) {
		return false;
	}

	LogicalOperator *base_child = plan->children[0].get();
	if (base_child && base_child->type == LogicalOperatorType::LOGICAL_ORDER) {
		auto *order = static_cast<LogicalOrder *>(base_child);
		if (!OrdersReferenceOnlyAllowedTables(*order, allowed_tables) || order->children.size() != 1) {
			return false;
		}
		base_child = order->children[0].get();
	}

	if (!SubtreeHasCorrelatedReferences(base_child, allowed_tables)) {
		return PushDownCorrelatedNode(plan->children[0], allowed_tables, lifted_filters);
	}

	std::vector<OrderByNode> orders;
	std::unique_ptr<LogicalOperator> child = std::move(plan->children[0]);
	std::unique_ptr<LogicalOperator> order_holder;
	if (child && child->type == LogicalOperatorType::LOGICAL_ORDER) {
		auto *order = static_cast<LogicalOrder *>(child.get());
		orders = CloneDecorrelatedOrders(order->orders);
		order_holder = std::move(child);
		child = std::move(order->children[0]);
	}

	std::vector<std::unique_ptr<Expression>> child_lifted_filters;
	auto restore_child = [&]() {
		if (!child_lifted_filters.empty()) {
			auto restored_filter = std::make_unique<LogicalFilter>();
			restored_filter->estimated_cardinality = child ? child->estimated_cardinality : plan->estimated_cardinality;
			restored_filter->expressions = std::move(child_lifted_filters);
			restored_filter->children.push_back(std::move(child));
			child = std::move(restored_filter);
		}
		if (order_holder) {
			order_holder->children[0] = std::move(child);
			plan->children[0] = std::move(order_holder);
		} else {
			plan->children[0] = std::move(child);
		}
	};

	if (!PushDownCorrelatedNode(child, allowed_tables, child_lifted_filters)) {
		restore_child();
		return false;
	}

	if (eff_limit_count == nullptr && eff_limit_offset == nullptr) {
		if (order_holder) {
			order_holder->children[0] = std::move(child);
			plan = std::move(order_holder);
		} else {
			plan = std::move(child);
		}
		for (auto &expression : child_lifted_filters) {
			lifted_filters.push_back(std::move(expression));
		}
		return true;
	}

	auto rownum_filter = BuildDecorrelatedLimitRowNumberFilter(
		eff_limit_count,
		eff_limit_offset,
		AllocateTableIndex());
	if (!rownum_filter) {
		next_table_index_--;
		restore_child();
		return false;
	}

	std::vector<std::unique_ptr<Expression>> partitions;
	ExprIdentitySet partition_exprs;
	for (const auto &expression : child_lifted_filters) {
		std::set<size_t> referenced_tables;
		CollectReferencedTables(expression.get(), referenced_tables);

		bool has_allowed_ref = false;
		for (auto table_index : referenced_tables) {
			if (allowed_tables.find(table_index) != allowed_tables.end()) {
				has_allowed_ref = true;
				break;
			}
		}

		std::unique_ptr<Expression> inner_expr;
		std::unique_ptr<Expression> outer_expr;
		if (ExtractDecorrelatedEquality(expression.get(), allowed_tables, inner_expr, outer_expr)) {
			auto *fn = static_cast<BoundFunctionExpression *>(expression.get());
			if ((fn->bound_fn.IsValid() && fn->bound_fn.provider != core::FunctionProviderKind::NATIVE) ||
				!inner_expr->return_type.SupportsHashEq()) {
				next_table_index_--;
				restore_child();
				return false;
			}
			if (partition_exprs.find(inner_expr.get()) == partition_exprs.end()) {
				const Expression *key = inner_expr.get();
				partitions.push_back(std::move(inner_expr));
				partition_exprs.insert(key);
			}
			continue;
		}
		if (has_allowed_ref) {
			next_table_index_--;
			restore_child();
			return false;
		}
	}

	if (partitions.empty()) {
		next_table_index_--;
		restore_child();
		return false;
	}

	const TableIndex window_table_index{next_table_index_ - 1};
	const bool use_rank = limit->limit_with_ties;
	auto window = std::make_unique<LogicalWindow>(window_table_index);
	window->estimated_cardinality = child->estimated_cardinality;
	WindowExprNode wn;
	wn.function_name = use_rank ? "rank" : "row_number";
	wn.kind = use_rank ? WindowFunctionKind::RANK : WindowFunctionKind::ROW_NUMBER;
	wn.return_type = core::LogicalType::Bigint();
	wn.output_name = "limit_rownum";
	window->function_names.push_back(wn.function_name);
	window->output_names.push_back(wn.output_name);
	window->window_exprs.push_back(std::move(wn));
	window->partitions = std::move(partitions);
	window->orders = std::move(orders);
	window->children.push_back(std::move(child));

	auto filter = std::make_unique<LogicalFilter>();
	filter->estimated_cardinality = plan->estimated_cardinality;
	filter->expressions.push_back(std::move(rownum_filter));
	filter->children.push_back(std::move(window));
	plan = std::move(filter);

	for (auto &expression : child_lifted_filters) {
		lifted_filters.push_back(std::move(expression));
	}
	return true;
}

bool
DecorrelateDependentJoin::PushDownJoin(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	auto *join = static_cast<LogicalComparisonJoin *>(plan.get());
	if (join->dependent || plan->children.size() != 2) {
		return false;
	}

	std::set<size_t> semi_join_hidden_tables;
	std::map<std::pair<size_t, size_t>, ColumnBinding> semi_join_replacements;
	if (!BuildSemiJoinVisibleBindingReplacements(*join, semi_join_hidden_tables, semi_join_replacements)) {
		return false;
	}
	/*
	 * Do NOT rewrite join->conditions through semi_join_replacements:
	 * join->conditions is the predicate connecting children[0] (visible) and
	 * children[1] (hidden). Rewriting it with drop_tautologies=true turns
	 * "left.x = right.y" into "left.x = left.x" and deletes the join predicate,
	 * breaking correlated EXISTS plans (e.g. DataFusion subquery*.slt).
	 */

	bool left_has_correlation = SubtreeHasCorrelatedReferences(plan->children[0].get(), allowed_tables);
	bool right_has_correlation = SubtreeHasCorrelatedReferences(plan->children[1].get(), allowed_tables);
	bool join_conditions_are_local = ExpressionsReferenceOnlyAllowedTables(join->conditions, allowed_tables);

	if (IsOuterJoinType(join->join_type) && !join_conditions_are_local) {
		return false;
	}

	std::vector<std::unique_ptr<Expression>> left_lifted_filters;
	std::vector<std::unique_ptr<Expression>> right_lifted_filters;
	auto restore_children = [&]() {
		RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, left_lifted_filters);
		RestoreLiftedFiltersToChild(plan->children[1], plan->estimated_cardinality, right_lifted_filters);
	};

	switch (join->join_type) {
		case JOIN_INNER:
			if ((left_has_correlation &&
				 !PushDownCorrelatedNode(plan->children[0], allowed_tables, left_lifted_filters)) ||
				(right_has_correlation &&
				 !PushDownCorrelatedNode(plan->children[1], allowed_tables, right_lifted_filters))) {
				restore_children();
				return false;
			}
			break;
		case JOIN_LEFT:
			if (right_has_correlation) {
				return false;
			}
			if (left_has_correlation &&
				!PushDownCorrelatedNode(plan->children[0], allowed_tables, left_lifted_filters)) {
				restore_children();
				return false;
			}
			break;
		case JOIN_RIGHT:
			if (left_has_correlation) {
				return false;
			}
			if (right_has_correlation &&
				!PushDownCorrelatedNode(plan->children[1], allowed_tables, right_lifted_filters)) {
				restore_children();
				return false;
			}
			break;
		case JOIN_FULL:
			if (left_has_correlation || right_has_correlation) {
				return false;
			}
			break;
		case JOIN_SEMI:
		case JOIN_ANTI:
		case JOIN_MARK:
			if (right_has_correlation || !join_conditions_are_local) {
				return false;
			}
			if (left_has_correlation &&
				!PushDownCorrelatedNode(plan->children[0], allowed_tables, left_lifted_filters)) {
				restore_children();
				return false;
			}
			break;
		case JOIN_SINGLE:
			if (left_has_correlation || right_has_correlation || !join_conditions_are_local) {
				return false;
			}
			break;
		default:
			return false;
	}

	std::vector<std::unique_ptr<Expression>> staged_join_conditions;
	staged_join_conditions.reserve(join->conditions.size());
	for (const auto &cond : join->conditions) {
		staged_join_conditions.push_back(cond ? cond->Copy() : nullptr);
	}
	std::vector<std::unique_ptr<Expression>> staged_lifted_filters;
	staged_lifted_filters.reserve(
		left_lifted_filters.size() + right_lifted_filters.size() + staged_join_conditions.size());
	for (const auto &f : left_lifted_filters) {
		staged_lifted_filters.push_back(f ? f->Copy() : nullptr);
	}
	for (const auto &f : right_lifted_filters) {
		staged_lifted_filters.push_back(f ? f->Copy() : nullptr);
	}
	ExtractCorrelatedExpressions(staged_join_conditions, allowed_tables, staged_lifted_filters);

	std::unique_ptr<LogicalOperator> staged_right_probe = std::move(plan->children[1]);
	const LogicalOperator *orig_right_ptr = staged_right_probe.get();
	KeepSemiJoinHiddenLiftedFiltersOnRight(allowed_tables, *join, staged_right_probe, staged_lifted_filters);
	if (!RewriteSemiJoinExpressionsToVisibleOutputs(
			semi_join_hidden_tables, semi_join_replacements, staged_lifted_filters, false)) {
		if (staged_right_probe.get() != orig_right_ptr && !staged_right_probe->children.empty()) {
			plan->children[1] = std::move(staged_right_probe->children[0]);
		} else {
			plan->children[1] = std::move(staged_right_probe);
		}
		restore_children();
		return false;
	}

	plan->children[1] = std::move(staged_right_probe);
	join->conditions = std::move(staged_join_conditions);
	for (auto &expression : staged_lifted_filters) {
		lifted_filters.push_back(std::move(expression));
	}
	if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		join->join_type == JOIN_INNER &&
		join->conditions.empty()) {
		auto cross = std::make_unique<LogicalCrossProduct>();
		cross->estimated_cardinality = plan->estimated_cardinality;
		cross->children.push_back(std::move(plan->children[0]));
		cross->children.push_back(std::move(plan->children[1]));
		plan = std::move(cross);
	}
	return true;
}

bool
DecorrelateDependentJoin::PushDownCrossProduct(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	if (plan->children.size() != 2) {
		return false;
	}

	bool left_has_correlation = SubtreeHasCorrelatedReferences(plan->children[0].get(), allowed_tables);
	bool right_has_correlation = SubtreeHasCorrelatedReferences(plan->children[1].get(), allowed_tables);

	std::vector<std::unique_ptr<Expression>> left_lifted_filters;
	if (left_has_correlation &&
		!PushDownCorrelatedNode(plan->children[0], allowed_tables, left_lifted_filters)) {
		RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, left_lifted_filters);
		return false;
	}
	std::vector<std::unique_ptr<Expression>> right_lifted_filters;
	if (right_has_correlation &&
		!PushDownCorrelatedNode(plan->children[1], allowed_tables, right_lifted_filters)) {
		RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, left_lifted_filters);
		RestoreLiftedFiltersToChild(plan->children[1], plan->estimated_cardinality, right_lifted_filters);
		return false;
	}

	for (auto &expression : left_lifted_filters) {
		lifted_filters.push_back(std::move(expression));
	}
	for (auto &expression : right_lifted_filters) {
		lifted_filters.push_back(std::move(expression));
	}
	return true;
}

bool
DecorrelateDependentJoin::PushDownCorrelatedNode(
	std::unique_ptr<LogicalOperator> &plan,
	const std::set<size_t> &allowed_tables,
	std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	if (!plan) {
		return true;
	}

	switch (plan->type) {
		case LogicalOperatorType::LOGICAL_FILTER:
			return PushDownFilter(plan, allowed_tables, lifted_filters);
		case LogicalOperatorType::LOGICAL_PROJECTION:
			return PushDownProjection(plan, allowed_tables, lifted_filters);
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
			return PushDownAggregate(plan, allowed_tables, lifted_filters);
		case LogicalOperatorType::LOGICAL_DISTINCT:
			return PushDownDistinct(plan, allowed_tables, lifted_filters);
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
			return PushDownSetOperation(plan, allowed_tables, lifted_filters);
		case LogicalOperatorType::LOGICAL_ORDER:
			return PushDownOrder(plan, allowed_tables, lifted_filters);
		case LogicalOperatorType::LOGICAL_WINDOW:
			return PushDownWindow(plan, allowed_tables, lifted_filters);
		case LogicalOperatorType::LOGICAL_LIMIT:
			return PushDownLimit(plan, allowed_tables, lifted_filters);
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			return PushDownExpandRows(plan, allowed_tables, lifted_filters);
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN:
			return PushDownJoin(plan, allowed_tables, lifted_filters);
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			return PushDownCrossProduct(plan, allowed_tables, lifted_filters);
		case LogicalOperatorType::LOGICAL_GET:
			return PushDownGet(plan, allowed_tables, lifted_filters);
		case LogicalOperatorType::LOGICAL_DELIM_GET:
		case LogicalOperatorType::LOGICAL_DUMMY:
		case LogicalOperatorType::LOGICAL_VALUES:
			return true;
		default:
			return false;
	}
}

}  // namespace yaap
