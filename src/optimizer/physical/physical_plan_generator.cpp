#include "physical_plan_generator.hpp"

#include "expression/expr_compiler.hpp"
#include "functions/aggregate_function.hpp"
#include "functions/function_registry.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <sstream>
#include <string_view>

namespace yaap {

namespace {

using OutputColumn = PhysicalOperator::OutputColumn;

struct AggregateRewriteCandidate {
	std::string semantic_key;
	std::unique_ptr<Expression> expression;
};

std::string ExprTableName(Expression *expr, const std::string &fallback) {
    auto *col = dynamic_cast<BoundColumnRefExpression *>(expr);
    return (col != nullptr && !col->table_name.empty()) ? col->table_name : fallback;
}

std::string ExprColumnName(Expression *expr, const std::string &fallback) {
    auto *col = dynamic_cast<BoundColumnRefExpression *>(expr);
    return (col != nullptr && !col->column_name.empty()) ? col->column_name : fallback;
}

void CopyOutputs(PhysicalOperator &target, const PhysicalOperator &source) {
    target.outputs = source.outputs;
}

void AppendOutputs(PhysicalOperator &target, const PhysicalOperator &source) {
    target.outputs.insert(target.outputs.end(), source.outputs.begin(), source.outputs.end());
}

bool ChooseHashJoinBuildLeft(const PhysicalOperator &left, const PhysicalOperator &right) {
	if (left.estimated_cardinality > 0 && right.estimated_cardinality > 0)
		return left.estimated_cardinality < right.estimated_cardinality;
	return left.outputs.size() < right.outputs.size();
}

bool OutputBindingVisible(const ColumnBinding& binding,
						  const std::vector<OutputColumn>& visible_outputs) {
	for (const auto& output : visible_outputs) {
		if (output.binding.table_index.index == binding.table_index.index &&
			output.binding.column_index.index == binding.column_index.index) {
			return true;
		}
	}
	return false;
}

std::string_view BaseColumnName(const std::string& name) {
	std::string_view view{name};
	const size_t dot = view.rfind('.');
	if (dot != std::string_view::npos && dot + 1 < view.size()) {
		view.remove_prefix(dot + 1);
	}
	return view;
}

bool SameVisibleColumnName(const BoundColumnRefExpression& left, const BoundColumnRefExpression& right) {
	const auto left_name = BaseColumnName(left.column_name);
	const auto right_name = BaseColumnName(right.column_name);
	if (!left_name.empty() && !right_name.empty()) {
		return left_name == right_name;
	}
	return left.binding.column_index.index == right.binding.column_index.index;
}

const Expression* UnwrapTransparentCastExpr(const Expression* expression) {
	return core::UnwrapTransparentCastExpr(expression);
}

bool BindingEquals(const ColumnBinding& left, const ColumnBinding& right) {
	return left.table_index.index == right.table_index.index &&
		   left.column_index.index == right.column_index.index;
}

bool IsCorrelatedBinding(const ColumnBinding& binding, const std::vector<ColumnBinding>& correlated_columns) {
	for (const auto& correlated : correlated_columns) {
		if (BindingEquals(binding, correlated)) {
			return true;
		}
	}
	return false;
}

bool IsRedundantPhysicalDelimCorrelationEquality(const Expression* expression,
												 const PhysicalOperator& left,
												 const PhysicalOperator& right,
												 const std::vector<ColumnBinding>& correlated_columns) {
	if (expression == nullptr || expression->type != ExpressionType::BOUND_FUNCTION) {
		return false;
	}
	auto* function = static_cast<const BoundFunctionExpression*>(expression);
	if (function->function_name != "=" || function->children.size() != 2) {
		return false;
	}
	auto* left_column = dynamic_cast<const BoundColumnRefExpression*>(
		UnwrapTransparentCastExpr(function->children[0].get()));
	auto* right_column = dynamic_cast<const BoundColumnRefExpression*>(
		UnwrapTransparentCastExpr(function->children[1].get()));
	if (left_column == nullptr || right_column == nullptr) {
		return false;
	}

	auto hidden_to_delim = [&](const BoundColumnRefExpression& hidden,
							  const BoundColumnRefExpression& visible) {
		return !OutputBindingVisible(hidden.binding, left.outputs) &&
			   !OutputBindingVisible(hidden.binding, right.outputs) &&
			   !IsCorrelatedBinding(hidden.binding, correlated_columns) &&
			   OutputBindingVisible(visible.binding, right.outputs) &&
			   SameVisibleColumnName(hidden, visible);
	};

	const bool left_visible =
		OutputBindingVisible(left_column->binding, left.outputs) ||
		OutputBindingVisible(left_column->binding, right.outputs);
	const bool right_visible =
		OutputBindingVisible(right_column->binding, left.outputs) ||
		OutputBindingVisible(right_column->binding, right.outputs);
	if (!left_visible && !right_visible &&
		!IsCorrelatedBinding(left_column->binding, correlated_columns) &&
		!IsCorrelatedBinding(right_column->binding, correlated_columns)) {
		return true;
	}

	return hidden_to_delim(*left_column, *right_column) ||
		   hidden_to_delim(*right_column, *left_column);
}

std::vector<Expression*> TakeJoinConditionsForPhysical(
	LogicalComparisonJoin& logical_join,
	const PhysicalOperator& left,
	const PhysicalOperator& right,
	PhysicalOperator& owner) {
	const bool may_have_delim_correlation =
		logical_join.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		logical_join.type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
		logical_join.dependent;
	std::vector<Expression*> result;
	result.reserve(logical_join.conditions.size());
	std::vector<ColumnBinding> correlated_columns;
	if (logical_join.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		logical_join.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
		const auto& dependent_join = static_cast<const LogicalDependentJoin&>(logical_join);
		correlated_columns = dependent_join.correlated_columns;
	}
	for (size_t idx = 0; idx < logical_join.conditions.size(); ++idx) {
		auto& condition = logical_join.conditions[idx];
		if (may_have_delim_correlation &&
			IsRedundantPhysicalDelimCorrelationEquality(condition.get(), left, right, correlated_columns)) {
			continue;
		}
		result.push_back(owner.OwnExpression(std::move(condition)));
	}
	return result;
}

void BindDelimScansToOuter(PhysicalOperator* op,
						   const PhysicalOperator* outer_child,
						   const std::vector<ColumnBinding>& outer_bindings) {
	if (op == nullptr || outer_child == nullptr) {
		return;
	}
	if (op->type == PhysicalOperatorType::DELIM_SCAN) {
		auto* scan = static_cast<PhysicalDelimScan*>(op);
		if (scan->delim_outer_child == nullptr) {
			if (!scan->delim_outer_bindings.empty()) {
				std::set<std::pair<size_t, size_t>> exposed;
				for (const auto& oc : outer_child->outputs) {
					exposed.insert({oc.binding.table_index.index, oc.binding.column_index.index});
				}
				bool all_present = true;
				for (const auto& b : scan->delim_outer_bindings) {
					if (exposed.find({b.table_index.index, b.column_index.index}) == exposed.end()) {
						all_present = false;
						break;
					}
				}
				if (all_present) {
					scan->delim_outer_child = outer_child;
				}
			} else {
				scan->delim_outer_child = outer_child;
				scan->delim_outer_bindings = outer_bindings;
			}
			if (scan->delim_outer_child == outer_child) {
				for (size_t i = 0; i < scan->outputs.size() && i < scan->delim_outer_bindings.size(); ++i) {
					if (scan->outputs[i].logical_type.IsValid()) {
						continue;
					}
					for (const auto& oc : outer_child->outputs) {
						if (BindingEquals(oc.binding, scan->delim_outer_bindings[i])) {
							scan->outputs[i].logical_type = oc.logical_type;
							break;
						}
					}
				}
			}
		}
	}
	for (auto& child : op->children) {
		BindDelimScansToOuter(child.get(), outer_child, outer_bindings);
	}
}

std::string ExpressionSemanticKey(const Expression* expression) {
	return expression ? ("h:" + std::to_string(expression->Hash())) : "<null>";
}

void CollectAggregateProducedColumns(
	const BoundAggregateExpression* aggregate_expr,
	const PhysicalOperator* source_op,
	const std::vector<OutputColumn>& visible_outputs,
	std::vector<std::unique_ptr<Expression>>& matches) {
	if (aggregate_expr == nullptr || source_op == nullptr) {
		return;
	}
	if (source_op->type == PhysicalOperatorType::PROJECTION &&
		source_op->children.size() == 1 &&
		source_op->children[0] != nullptr) {
		const auto* projection = static_cast<const PhysicalProjection*>(source_op);
		std::vector<std::unique_ptr<Expression>> child_matches;
		CollectAggregateProducedColumns(
			aggregate_expr, projection->children[0].get(), projection->children[0]->outputs, child_matches);
		for (const auto& child_match : child_matches) {
			if (!child_match || child_match->type != ExpressionType::BOUND_COLUMN_REF) {
				continue;
			}
			const auto& target_ref = static_cast<const BoundColumnRefExpression&>(*child_match);
			for (size_t idx = 0; idx < projection->select_list.size(); ++idx) {
				const Expression* sel = projection->select_list[idx];
				if (sel != nullptr && sel->type == ExpressionType::BOUND_COLUMN_REF) {
					const auto& sel_ref = static_cast<const BoundColumnRefExpression&>(*sel);
					if (sel_ref.binding.table_index.index == target_ref.binding.table_index.index &&
						sel_ref.binding.column_index.index == target_ref.binding.column_index.index) {
						const ColumnBinding proj_binding{projection->table_index, ProjectionIndex{idx}};
						if (OutputBindingVisible(proj_binding, visible_outputs)) {
							matches.push_back(std::make_unique<BoundColumnRefExpression>(
								proj_binding,
								target_ref.table_name,
								target_ref.column_name,
								target_ref.return_type));
						}
					}
				}
			}
		}
		if (!matches.empty()) {
			return;
		}
	}
	if ((source_op->type == PhysicalOperatorType::FILTER ||
		 source_op->type == PhysicalOperatorType::PROJECTION ||
		 source_op->type == PhysicalOperatorType::ORDER_BY ||
		 source_op->type == PhysicalOperatorType::LIMIT ||
		 source_op->type == PhysicalOperatorType::EXPAND_ROWS) &&
		source_op->children.size() == 1 &&
		source_op->children[0] != nullptr) {
		CollectAggregateProducedColumns(aggregate_expr, source_op->children[0].get(), visible_outputs, matches);
		return;
	}
	if (source_op->type == PhysicalOperatorType::HASH_GROUP_BY) {
		auto* aggregate = static_cast<const PhysicalHashAggregate*>(source_op);
		const std::string fingerprint = ExpressionSemanticKey(aggregate_expr);
		for (size_t idx = 0; idx < aggregate->expressions.size(); ++idx) {
			if (ExpressionSemanticKey(aggregate->expressions[idx]) != fingerprint) {
				continue;
			}
			const ColumnBinding binding{aggregate->aggregate_index, ProjectionIndex{idx}};
			if (!OutputBindingVisible(binding, visible_outputs)) {
				continue;
			}
			std::string column_name = idx < aggregate->aggregate_names.size()
				? aggregate->aggregate_names[idx]
				: aggregate_expr->function_name;
			matches.push_back(std::make_unique<BoundColumnRefExpression>(
				binding,
				"agg",
				std::move(column_name),
				aggregate->expressions[idx] ? aggregate->expressions[idx]->return_type : aggregate_expr->return_type));
		}
		return;
	}
	for (const auto& child : source_op->children) {
		CollectAggregateProducedColumns(aggregate_expr, child.get(), visible_outputs, matches);
	}
}

void CollectAggregateProducedColumnsByFunction(
	const BoundAggregateExpression* aggregate_expr,
	const PhysicalOperator* source_op,
	const std::vector<OutputColumn>& visible_outputs,
	std::vector<AggregateRewriteCandidate>& matches) {
	if (aggregate_expr == nullptr || source_op == nullptr) {
		return;
	}
	if ((source_op->type == PhysicalOperatorType::FILTER ||
		 source_op->type == PhysicalOperatorType::PROJECTION ||
		 source_op->type == PhysicalOperatorType::ORDER_BY ||
		 source_op->type == PhysicalOperatorType::LIMIT ||
		 source_op->type == PhysicalOperatorType::EXPAND_ROWS) &&
		source_op->children.size() == 1 &&
		source_op->children[0] != nullptr) {
		CollectAggregateProducedColumnsByFunction(aggregate_expr, source_op->children[0].get(), visible_outputs, matches);
		return;
	}
	if (source_op->type == PhysicalOperatorType::HASH_GROUP_BY) {
		auto* aggregate = static_cast<const PhysicalHashAggregate*>(source_op);
		for (size_t idx = 0; idx < aggregate->expressions.size(); ++idx) {
			auto* produced = dynamic_cast<const BoundAggregateExpression*>(aggregate->expressions[idx]);
			if (produced == nullptr || produced->function_name != aggregate_expr->function_name) {
				continue;
			}
			const ColumnBinding binding{aggregate->aggregate_index, ProjectionIndex{idx}};
			if (!OutputBindingVisible(binding, visible_outputs)) {
				continue;
			}
			std::string column_name = idx < aggregate->aggregate_names.size()
				? aggregate->aggregate_names[idx]
				: aggregate_expr->function_name;
			matches.push_back(AggregateRewriteCandidate{
				ExpressionSemanticKey(produced),
				std::make_unique<BoundColumnRefExpression>(
					binding,
					"agg",
					std::move(column_name),
					produced->return_type)});
		}
		return;
	}
	for (const auto& child : source_op->children) {
		CollectAggregateProducedColumnsByFunction(aggregate_expr, child.get(), visible_outputs, matches);
	}
}

std::unique_ptr<Expression> RewriteAggregateExprToProducedColumn(
	const BoundAggregateExpression* aggregate_expr,
	const std::vector<const PhysicalOperator*>& sources) {
	std::vector<std::unique_ptr<Expression>> matches;
	for (const PhysicalOperator* source : sources) {
		CollectAggregateProducedColumns(aggregate_expr, source, source->outputs, matches);
	}
	if (matches.size() == 1) {
		return std::move(matches[0]);
	}
	if (!matches.empty()) {
		return nullptr;
	}

	std::vector<AggregateRewriteCandidate> function_matches;
	for (const PhysicalOperator* source : sources) {
		CollectAggregateProducedColumnsByFunction(aggregate_expr, source, source->outputs, function_matches);
	}
	if (function_matches.empty()) {
		return nullptr;
	}
	const std::string& candidate_key = function_matches.front().semantic_key;
	for (const auto& candidate : function_matches) {
		if (candidate.semantic_key != candidate_key) {
			return nullptr;
		}
	}
	return std::move(function_matches.front().expression);
}

std::unique_ptr<Expression> RewriteAggregateRefs(
	const Expression* expression,
	const std::vector<const PhysicalOperator*>& sources,
	bool& changed) {
	if (expression == nullptr) {
		return nullptr;
	}
	switch (expression->type) {
		case ExpressionType::BOUND_AGGREGATE: {
			auto* aggregate = static_cast<const BoundAggregateExpression*>(expression);
			if (auto rewritten = RewriteAggregateExprToProducedColumn(aggregate, sources)) {
				changed = true;
				return rewritten;
			}
			auto clone = aggregate->CloneHeader();
			bool child_changed = false;
			for (const auto& child : aggregate->children) {
				clone->children.push_back(RewriteAggregateRefs(child.get(), sources, child_changed));
			}
			if (aggregate->filter_expr) {
				clone->filter_expr = RewriteAggregateRefs(aggregate->filter_expr.get(), sources, child_changed);
			}
			clone->order_by.reserve(aggregate->order_by.size());
			for (const auto& ok : aggregate->order_by) {
				clone->order_by.push_back(AggregateOrderKey{
					RewriteAggregateRefs(ok.expr.get(), sources, child_changed),
					ok.ascending,
					ok.nulls_first,
					ok.collation_tag});
			}
			for (const auto& da : aggregate->direct_args) {
				clone->direct_args.push_back(RewriteAggregateRefs(da.get(), sources, child_changed));
			}
			if (child_changed) {
				changed = true;
				return clone;
			}
			return expression->Copy();
		}
		case ExpressionType::BOUND_FUNCTION: {
			auto* function = static_cast<const BoundFunctionExpression*>(expression);
			auto clone = function->CloneHeader();
			bool child_changed = false;
			for (const auto& child : function->children) {
				clone->children.push_back(RewriteAggregateRefs(child.get(), sources, child_changed));
			}
			if (child_changed) {
				changed = true;
				return clone;
			}
			return expression->Copy();
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			auto* conjunction = static_cast<const BoundConjunctionExpression*>(expression);
			auto clone = std::make_unique<BoundConjunctionExpression>(conjunction->conjunction_kind);
			clone->return_type = conjunction->return_type;
			bool child_changed = false;
			for (const auto& child : conjunction->children) {
				clone->children.push_back(RewriteAggregateRefs(child.get(), sources, child_changed));
			}
			if (child_changed) {
				changed = true;
				return clone;
			}
			return expression->Copy();
		}
		case ExpressionType::BOUND_CASE: {
			auto* c = static_cast<const BoundCaseExpression*>(expression);
			auto clone = std::make_unique<BoundCaseExpression>(c->return_type);
			clone->case_checks.reserve(c->case_checks.size());
			bool child_changed = false;
			for (const auto& chk : c->case_checks) {
				CaseCheck cc;
				cc.when_expr = RewriteAggregateRefs(chk.when_expr.get(), sources, child_changed);
				cc.then_expr = RewriteAggregateRefs(chk.then_expr.get(), sources, child_changed);
				clone->case_checks.push_back(std::move(cc));
			}
			if (c->else_expr) {
				clone->else_expr = RewriteAggregateRefs(c->else_expr.get(), sources, child_changed);
			}
			if (child_changed) {
				changed = true;
				return clone;
			}
			return expression->Copy();
		}
		case ExpressionType::BOUND_CAST: {
			auto* cast = static_cast<const BoundCastExpression*>(expression);
			bool child_changed = false;
			auto inner = RewriteAggregateRefs(cast->child.get(), sources, child_changed);
			if (child_changed) {
				changed = true;
				return std::make_unique<BoundCastExpression>(
					std::move(inner), cast->return_type, cast->bound_fn, cast->try_cast);
			}
			return expression->Copy();
		}
		default:
			return expression->Copy();
	}
}

void CanonicalizeAggregateRefs(
	PhysicalOperator& owner,
	std::vector<Expression*>& expressions,
	const std::vector<const PhysicalOperator*>& sources) {
	owner.expression_storage.reserve(owner.expression_storage.size() + expressions.size());
	for (Expression*& expression : expressions) {
		bool changed = false;
		auto rewritten = RewriteAggregateRefs(expression, sources, changed);
		if (!changed || !rewritten) {
			continue;
		}
		owner.expression_storage.push_back(std::move(rewritten));
		expression = owner.expression_storage.back().get();
	}
}

bool ExpressionContainsBoundAggregate(const Expression* expression, bool allow_root_aggregate = false) {
	if (expression == nullptr) {
		return false;
	}
	if (expression->type == ExpressionType::BOUND_AGGREGATE) {
		auto* aggregate = static_cast<const BoundAggregateExpression*>(expression);
		for (const auto& child : aggregate->children) {
			if (ExpressionContainsBoundAggregate(child.get(), false)) {
				return true;
			}
		}
		if (aggregate->filter_expr && ExpressionContainsBoundAggregate(aggregate->filter_expr.get(), false)) {
			return true;
		}
		for (const auto& ok : aggregate->order_by) {
			if (ExpressionContainsBoundAggregate(ok.expr.get(), false)) {
				return true;
			}
		}
		for (const auto& da : aggregate->direct_args) {
			if (ExpressionContainsBoundAggregate(da.get(), false)) {
				return true;
			}
		}
		return !allow_root_aggregate;
	}
	if (expression->type == ExpressionType::BOUND_FUNCTION) {
		auto* function = static_cast<const BoundFunctionExpression*>(expression);
		for (const auto& child : function->children) {
			if (ExpressionContainsBoundAggregate(child.get(), false)) {
				return true;
			}
		}
		return false;
	}
	if (expression->type == ExpressionType::BOUND_CONJUNCTION) {
		auto* conjunction = static_cast<const BoundConjunctionExpression*>(expression);
		for (const auto& child : conjunction->children) {
			if (ExpressionContainsBoundAggregate(child.get(), false)) {
				return true;
			}
		}
		return false;
	}
	if (expression->type == ExpressionType::BOUND_CASE) {
		auto* c = static_cast<const BoundCaseExpression*>(expression);
		for (const auto& chk : c->case_checks) {
			if (ExpressionContainsBoundAggregate(chk.when_expr.get(), false) ||
				ExpressionContainsBoundAggregate(chk.then_expr.get(), false)) {
				return true;
			}
		}
		return c->else_expr && ExpressionContainsBoundAggregate(c->else_expr.get(), false);
	}
	if (expression->type == ExpressionType::BOUND_CAST) {
		return ExpressionContainsBoundAggregate(
			static_cast<const BoundCastExpression*>(expression)->child.get(), false);
	}
	if (expression->type == ExpressionType::BOUND_SUBQUERY) {
		auto* subquery = static_cast<const BoundSubqueryExpression*>(expression);
		for (const auto& child : subquery->children) {
			if (ExpressionContainsBoundAggregate(child.get(), false)) {
				return true;
			}
		}
	}
	return false;
}

void VerifyNoBoundAggregateExpressions(const std::vector<Expression*>& expressions,
									   const char* context,
									   bool allow_root_aggregate = false) {
	for (const Expression* expression : expressions) {
		if (ExpressionContainsBoundAggregate(expression, allow_root_aggregate)) {
			throw UnsupportedQueryException(std::string("Unsupported query shape: uncanonicalized aggregate expression remains in ") + context);
		}
	}
}

void FinalizeAggregateCanonicalization(PhysicalOperator& op) {
	for (auto& child : op.children) {
		if (child != nullptr) {
			FinalizeAggregateCanonicalization(*child);
		}
	}

	switch (op.type) {
		case PhysicalOperatorType::TABLE_SCAN: {
			auto& scan = static_cast<PhysicalTableScan&>(op);
			VerifyNoBoundAggregateExpressions(scan.filters, "PhysicalTableScan.filters");
			return;
		}
		case PhysicalOperatorType::DUMMY_SCAN:
			return;
		case PhysicalOperatorType::VALUES_SCAN: {
			auto& values = static_cast<PhysicalValuesScan&>(op);
			for (const auto& row : values.rows) {
				VerifyNoBoundAggregateExpressions(row, "PhysicalValuesScan.rows");
			}
			return;
		}
		case PhysicalOperatorType::PROJECTION: {
			auto& projection = static_cast<PhysicalProjection&>(op);
			if (projection.children.size() == 1 && projection.children[0] != nullptr) {
				CanonicalizeAggregateRefs(op, projection.select_list, {projection.children[0].get()});
			}
			VerifyNoBoundAggregateExpressions(projection.select_list, "PhysicalProjection.select_list");
			return;
		}
		case PhysicalOperatorType::FILTER: {
			auto& filter = static_cast<PhysicalFilter&>(op);
			if (filter.children.size() == 1 && filter.children[0] != nullptr) {
				CanonicalizeAggregateRefs(op, filter.expressions, {filter.children[0].get()});
			}
			VerifyNoBoundAggregateExpressions(filter.expressions, "PhysicalFilter.expressions");
			return;
		}
		case PhysicalOperatorType::DISTINCT: {
			auto& distinct = static_cast<PhysicalDistinct&>(op);
			if (distinct.children.size() == 1 && distinct.children[0] != nullptr) {
				CanonicalizeAggregateRefs(op, distinct.expressions, {distinct.children[0].get()});
			}
			VerifyNoBoundAggregateExpressions(distinct.expressions, "PhysicalDistinct.expressions");
			return;
		}
		case PhysicalOperatorType::LIMIT: {
			auto& limit = static_cast<PhysicalLimit&>(op);
			std::vector<Expression*> limit_exprs;
			if (limit.limit_count != nullptr) {
				limit_exprs.push_back(limit.limit_count);
			}
			if (limit.limit_offset != nullptr) {
				limit_exprs.push_back(limit.limit_offset);
			}
			VerifyNoBoundAggregateExpressions(limit_exprs, "PhysicalLimit");
			return;
		}
		case PhysicalOperatorType::EXPAND_ROWS: {
			auto& expand = static_cast<PhysicalExpandRows&>(op);
			if (expand.repeat_count != nullptr) {
				if (expand.children.size() == 1 && expand.children[0] != nullptr) {
					std::vector<Expression*> rvec{expand.repeat_count};
					CanonicalizeAggregateRefs(op, rvec, {expand.children[0].get()});
					expand.repeat_count = rvec[0];
				}
				VerifyNoBoundAggregateExpressions({expand.repeat_count}, "PhysicalExpandRows.repeat_count");
			}
			return;
		}
		case PhysicalOperatorType::WINDOW: {
			auto& window = static_cast<PhysicalWindow&>(op);
			if (window.children.size() == 1 && window.children[0] != nullptr) {
				CanonicalizeAggregateRefs(op, window.partitions, {window.children[0].get()});
				CanonicalizeAggregateRefs(op, window.orders, {window.children[0].get()});
				for (auto& pw : window.window_exprs) {
					CanonicalizeAggregateRefs(op, pw.args, {window.children[0].get()});
					if (pw.filter_expr != nullptr) {
						std::vector<Expression*> fvec{pw.filter_expr};
						CanonicalizeAggregateRefs(op, fvec, {window.children[0].get()});
						pw.filter_expr = fvec[0];
					}
				}
			}
			VerifyNoBoundAggregateExpressions(window.partitions, "PhysicalWindow.partitions");
			VerifyNoBoundAggregateExpressions(window.orders, "PhysicalWindow.orders");
			for (const auto& pw : window.window_exprs) {
				VerifyNoBoundAggregateExpressions(pw.args, "PhysicalWindow.window_exprs.args");
				if (pw.filter_expr != nullptr) {
					VerifyNoBoundAggregateExpressions(std::vector<Expression*>{pw.filter_expr}, "PhysicalWindow.window_exprs.filter_expr");
				}
			}
			return;
		}
		case PhysicalOperatorType::HASH_JOIN: {
			auto& join = static_cast<PhysicalHashJoin&>(op);
			if (join.children.size() == 2 && join.children[0] != nullptr && join.children[1] != nullptr) {
				CanonicalizeAggregateRefs(op, join.conditions, {join.children[0].get(), join.children[1].get()});
			}
			VerifyNoBoundAggregateExpressions(join.conditions, "PhysicalHashJoin.conditions");
			return;
		}
		case PhysicalOperatorType::HASH_GROUP_BY: {
			auto& aggregate = static_cast<PhysicalHashAggregate&>(op);
			VerifyNoBoundAggregateExpressions(aggregate.groups, "PhysicalHashAggregate.groups");
			VerifyNoBoundAggregateExpressions(aggregate.expressions, "PhysicalHashAggregate.expressions", true);
			return;
		}
		case PhysicalOperatorType::ORDER_BY: {
			auto& order = static_cast<PhysicalOrderBy&>(op);
			if (order.children.size() == 1 && order.children[0] != nullptr) {
				CanonicalizeAggregateRefs(op, order.orders, {order.children[0].get()});
			}
			VerifyNoBoundAggregateExpressions(order.orders, "PhysicalOrderBy.orders");
			return;
		}
		case PhysicalOperatorType::SET_OPERATION:
		case PhysicalOperatorType::DELIM_SCAN:
		case PhysicalOperatorType::MATERIALIZED_CTE:
		case PhysicalOperatorType::RECURSIVE_CTE:
		case PhysicalOperatorType::CTE_SCAN:
		case PhysicalOperatorType::CROSS_PRODUCT:
			return;
	}
}

bool IsScalarPhysicalNode(const PhysicalOperator* op) {
	if (op == nullptr) {
		return false;
	}
	if (op->type == PhysicalOperatorType::HASH_GROUP_BY) {
		auto* aggregate = static_cast<const PhysicalHashAggregate*>(op);
		return aggregate->groups.empty();
	}
	if (op->type == PhysicalOperatorType::MATERIALIZED_CTE && op->children.size() == 2) {
		return IsScalarPhysicalNode(op->children[1].get());
	}
	if (op->type == PhysicalOperatorType::RECURSIVE_CTE && op->children.size() == 3) {
		return IsScalarPhysicalNode(op->children[2].get());
	}
	if ((op->type == PhysicalOperatorType::PROJECTION ||
		 op->type == PhysicalOperatorType::ORDER_BY) &&
		op->children.size() == 1) {
		return IsScalarPhysicalNode(op->children[0].get());
	}
	return false;
}

std::unique_ptr<PhysicalHashJoin> MakeInnerJoin(
	std::unique_ptr<PhysicalOperator> left,
	std::unique_ptr<PhysicalOperator> right,
	std::vector<std::unique_ptr<Expression>>* owned_conditions,
	size_t estimated_cardinality) {
	auto join = std::make_unique<PhysicalHashJoin>(
		JOIN_INNER,
		std::vector<Expression*>{},
		estimated_cardinality);
	if (owned_conditions != nullptr) {
		join->conditions = join->OwnExpressions(*owned_conditions);
	}
	join->children.push_back(std::move(left));
	join->children.push_back(std::move(right));
	AppendOutputs(*join, *join->children[0]);
	AppendOutputs(*join, *join->children[1]);
	join->build_left = ChooseHashJoinBuildLeft(*join->children[0], *join->children[1]);
	CanonicalizeAggregateRefs(*join, join->conditions, {join->children[0].get(), join->children[1].get()});
	return join;
}

core::LogicalType UnifySetOpOutputType(const core::LogicalType& l,
									   const core::LogicalType& r) {
	if (!l.IsValid() || l.id == core::LogicalTypeId::UNTYPED_NULL) {
		return r;
	}
	if (!r.IsValid() || r.id == core::LogicalTypeId::UNTYPED_NULL) {
		return l;
	}
	if (l.id == core::LogicalTypeId::DECIMAL && r.id == core::LogicalTypeId::DECIMAL) {
		const int8_t ms = std::max(l.scale, r.scale);
		const bool wide = (l.precision > 18 || r.precision > 18 ||
						   l.StoragePhysicalType() == core::PhysicalType::INT128 ||
						   r.StoragePhysicalType() == core::PhysicalType::INT128 ||
						   ms > 6);
		return core::LogicalType::Decimal(wide ? 38 : 18, ms);
	}
	const bool l_str_like =
		l.StoragePhysicalType() == core::PhysicalType::STRING || l.IsSingleByteChar();
	const bool r_str_like =
		r.StoragePhysicalType() == core::PhysicalType::STRING || r.IsSingleByteChar();
	if (l_str_like && r_str_like && l.IsSingleByteChar() != r.IsSingleByteChar()) {
		return (l.StoragePhysicalType() == core::PhysicalType::STRING) ? l : r;
	}
	return l;
}

void CollectMaxTableIndex(const PhysicalOperator& op, size_t& max_idx) {
	auto bump = [&](TableIndex ti) {
		if (ti.index != static_cast<size_t>(-1) && ti.index > max_idx) {
			max_idx = ti.index;
		}
	};
	for (const auto& oc : op.outputs) {
		bump(oc.binding.table_index);
	}
	switch (op.type) {
		case PhysicalOperatorType::TABLE_SCAN:
			bump(static_cast<const PhysicalTableScan&>(op).table_index);
			break;
		case PhysicalOperatorType::DUMMY_SCAN:
			bump(static_cast<const PhysicalDummyScan&>(op).table_index);
			break;
		case PhysicalOperatorType::VALUES_SCAN:
			bump(static_cast<const PhysicalValuesScan&>(op).table_index);
			break;
		case PhysicalOperatorType::PROJECTION:
			bump(static_cast<const PhysicalProjection&>(op).table_index);
			break;
		case PhysicalOperatorType::SET_OPERATION:
			bump(static_cast<const PhysicalSetOperation&>(op).table_index);
			break;
		case PhysicalOperatorType::WINDOW:
			bump(static_cast<const PhysicalWindow&>(op).table_index);
			break;
		case PhysicalOperatorType::HASH_JOIN: {
			const auto& hj = static_cast<const PhysicalHashJoin&>(op);
			if (hj.has_mark_index) {
				bump(hj.mark_index);
			}
			break;
		}
		case PhysicalOperatorType::DELIM_SCAN:
			bump(static_cast<const PhysicalDelimScan&>(op).table_index);
			break;
		case PhysicalOperatorType::MATERIALIZED_CTE:
			bump(static_cast<const PhysicalMaterializedCTE&>(op).table_index);
			break;
		case PhysicalOperatorType::RECURSIVE_CTE: {
			const auto& rc = static_cast<const PhysicalRecursiveCTE&>(op);
			bump(rc.table_index);
			bump(rc.working_table_index);
			break;
		}
		case PhysicalOperatorType::CTE_SCAN:
			bump(static_cast<const PhysicalCTEScan&>(op).table_index);
			break;
		case PhysicalOperatorType::HASH_GROUP_BY: {
			const auto& agg = static_cast<const PhysicalHashAggregate&>(op);
			bump(agg.group_index);
			bump(agg.aggregate_index);
			break;
		}
		default:
			break;
	}
	for (const auto& ch : op.children) {
		if (ch != nullptr) {
			CollectMaxTableIndex(*ch, max_idx);
		}
	}
}

void CollectExprColumnBindings(const Expression* expr, std::vector<ColumnBinding>& out) {
	if (expr == nullptr) {
		return;
	}
	switch (expr->type) {
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto& b = static_cast<const BoundColumnRefExpression*>(expr)->binding;
			for (const auto& existing : out) {
				if (BindingEquals(existing, b)) {
					return;
				}
			}
			out.push_back(b);
			return;
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
			for (const auto& ch : fn->children) {
				CollectExprColumnBindings(ch.get(), out);
			}
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
			for (const auto& ch : conj->children) {
				CollectExprColumnBindings(ch.get(), out);
			}
			return;
		}
		case ExpressionType::BOUND_CASE: {
			const auto* cs = static_cast<const BoundCaseExpression*>(expr);
			for (const auto& chk : cs->case_checks) {
				CollectExprColumnBindings(chk.when_expr.get(), out);
				CollectExprColumnBindings(chk.then_expr.get(), out);
			}
			CollectExprColumnBindings(cs->else_expr.get(), out);
			return;
		}
		case ExpressionType::BOUND_CAST:
			CollectExprColumnBindings(static_cast<const BoundCastExpression*>(expr)->child.get(), out);
			return;
		case ExpressionType::BOUND_AGGREGATE: {
			const auto* agg = static_cast<const BoundAggregateExpression*>(expr);
			for (const auto& ch : agg->children) {
				CollectExprColumnBindings(ch.get(), out);
			}
			CollectExprColumnBindings(agg->filter_expr.get(), out);
			for (const auto& ok : agg->order_by) {
				CollectExprColumnBindings(ok.expr.get(), out);
			}
			for (const auto& da : agg->direct_args) {
				CollectExprColumnBindings(da.get(), out);
			}
			return;
		}
		default:
			return;
	}
}

std::vector<core::ExprInputColumn> BuildSideExprInputs(const std::vector<OutputColumn>& outputs) {
	std::vector<core::ExprInputColumn> inputs;
	inputs.reserve(outputs.size());
	for (size_t i = 0; i < outputs.size(); ++i) {
		core::ExprInputColumn col{};
		col.primary_binding = outputs[i].binding;
		col.has_primary = true;
		col.chunk_slot = static_cast<uint16_t>(i);
		col.type = outputs[i].logical_type;
		col.storage_phys = col.type.IsValid() ? col.type.StoragePhysicalType() : core::PhysicalType::INVALID;
		inputs.push_back(col);
	}
	return inputs;
}

bool ResolveJoinKeyOperandType(
	const Expression* expr,
	const std::vector<OutputColumn>& side_outputs,
	const std::vector<core::ExprInputColumn>& side_inputs,
	core::LogicalType& out_lt) {
	if (expr == nullptr) {
		return false;
	}
	if (expr->type == ExpressionType::BOUND_COLUMN_REF) {
		const auto* cr = static_cast<const BoundColumnRefExpression*>(expr);
		for (const auto& oc : side_outputs) {
			if (BindingEquals(oc.binding, cr->binding) && oc.logical_type.IsValid()) {
				out_lt = oc.logical_type;
				return true;
			}
		}
		if (cr->return_type.IsValid()) {
			out_lt = cr->return_type;
			return true;
		}
		return false;
	}
	core::LogicalType lt = core::LogicalType::Invalid();
	if (!core::InferExprType(expr, side_inputs, lt) || !lt.IsValid()) {
		lt = expr->return_type;
	}
	if (!lt.IsValid()) {
		return false;
	}
	if (lt.id == core::LogicalTypeId::DECIMAL) {
		const uint8_t out_prec =
			(lt.precision > 18 || lt.physical_type == core::PhysicalType::INT128) ? 38 : 18;
		lt = core::LogicalType::Decimal(out_prec, lt.scale);
	}
	if ((expr->type == ExpressionType::BOUND_PARAM || expr->type == ExpressionType::BOUND_SQL_VALUE) &&
		lt.id == core::LogicalTypeId::BPCHAR && lt.IsSingleByteChar()) {
		lt.flags &= ~core::kFlagBpcharSingleByte;
		lt.physical_type = core::PhysicalType::STRING;
	}
	out_lt = lt;
	return true;
}

bool SameJoinKeyStorageType(const core::LogicalType& a, const core::LogicalType& b) noexcept {
	using core::LogicalTypeId;
	const bool a_dec = (a.id == LogicalTypeId::DECIMAL);
	const bool b_dec = (b.id == LogicalTypeId::DECIMAL);
	const bool a_date = (a.id == LogicalTypeId::DATE);
	const bool b_date = (b.id == LogicalTypeId::DATE);
	if (a.StoragePhysicalType() != b.StoragePhysicalType() ||
		a_dec != b_dec ||
		a.IsSingleByteChar() != b.IsSingleByteChar() ||
		a_date != b_date) {
		return false;
	}
	if (a_dec) {
		return a.scale == b.scale;
	}
	return true;
}

bool ComputeJoinKeyTypeAlignment(
	const core::LogicalType& ls,
	const core::LogicalType& rs,
	bool& cast_left,
	core::LogicalType& left_target,
	core::NativeKernelId& left_kid,
	bool& cast_right,
	core::LogicalType& right_target,
	core::NativeKernelId& right_kid) noexcept {
	using core::LogicalType;
	using core::LogicalTypeId;
	using core::NativeKernelId;
	using core::PhysicalType;

	cast_left = false;
	cast_right = false;
	const PhysicalType l_phys = ls.StoragePhysicalType();
	const PhysicalType r_phys = rs.StoragePhysicalType();
	const bool l_char1 = ls.IsSingleByteChar() && ls.id != LogicalTypeId::TINYINT;
	const bool r_char1 = rs.IsSingleByteChar() && rs.id != LogicalTypeId::TINYINT;
	const bool l_single_byte = ls.IsSingleByteChar();
	const bool r_single_byte = rs.IsSingleByteChar();
	(void) l_char1;
	(void) r_char1;
	const bool l_dec = (ls.id == LogicalTypeId::DECIMAL);
	const bool r_dec = (rs.id == LogicalTypeId::DECIMAL);

	auto is_plain_int = [](const LogicalType& lt) noexcept {
		if (lt.id == LogicalTypeId::DECIMAL ||
			lt.IsSingleByteChar() ||
			lt.id == LogicalTypeId::BOOLEAN ||
			lt.id == LogicalTypeId::DATE ||
			lt.id == LogicalTypeId::TIME ||
			lt.id == LogicalTypeId::TIMESTAMP ||
			lt.id == LogicalTypeId::TIMESTAMPTZ) {
			return false;
		}
		const PhysicalType p = lt.StoragePhysicalType();
		return p == PhysicalType::INT16 ||
			   p == PhysicalType::INT32 ||
			   p == PhysicalType::UINT32 ||
			   p == PhysicalType::INT64 ||
			   p == PhysicalType::INT128;
	};

	if (l_single_byte && r_phys == PhysicalType::STRING) {
		cast_left = true;
		left_target = ls;
		left_target.flags &= ~core::kFlagBpcharSingleByte;
		if (left_target.id == LogicalTypeId::TINYINT) {
			left_target = LogicalType::Varchar();
		} else {
			left_target.physical_type = PhysicalType::STRING;
		}
		left_kid = NativeKernelId::kChar1ByteToStr;
		return true;
	}
	if (r_single_byte && l_phys == PhysicalType::STRING) {
		cast_right = true;
		right_target = rs;
		right_target.flags &= ~core::kFlagBpcharSingleByte;
		if (right_target.id == LogicalTypeId::TINYINT) {
			right_target = LogicalType::Varchar();
		} else {
			right_target.physical_type = PhysicalType::STRING;
		}
		right_kid = NativeKernelId::kChar1ByteToStr;
		return true;
	}
	if ((l_phys == PhysicalType::FLOAT32 || l_phys == PhysicalType::FLOAT64) &&
		(r_phys == PhysicalType::FLOAT32 || r_phys == PhysicalType::FLOAT64)) {
		if (l_phys != PhysicalType::FLOAT64) {
			cast_left = true;
			left_target = LogicalType::Double();
			left_kid = NativeKernelId::kCastFloatToFloat;
		}
		if (r_phys != PhysicalType::FLOAT64) {
			cast_right = true;
			right_target = LogicalType::Double();
			right_kid = NativeKernelId::kCastFloatToFloat;
		}
		return cast_left || cast_right;
	}
	if (ls.id == LogicalTypeId::DATE && rs.id == LogicalTypeId::TIMESTAMP) {
		cast_left = true;
		left_target = LogicalType::Timestamp();
		left_kid = NativeKernelId::kCastDateToTimestamp;
		return true;
	}
	if (rs.id == LogicalTypeId::DATE && ls.id == LogicalTypeId::TIMESTAMP) {
		cast_right = true;
		right_target = LogicalType::Timestamp();
		right_kid = NativeKernelId::kCastDateToTimestamp;
		return true;
	}
	if (l_dec && r_dec) {
		const int8_t max_sc = std::max(ls.scale, rs.scale);
		const bool wide = (l_phys == PhysicalType::INT128 ||
						   r_phys == PhysicalType::INT128 ||
						   ls.precision > 18 ||
						   rs.precision > 18 ||
						   max_sc > 6);
		const LogicalType target = LogicalType::Decimal(wide ? 38 : 18, max_sc);
		if (l_phys != target.StoragePhysicalType() || ls.scale != max_sc) {
			cast_left = true;
			left_target = target;
			left_kid = NativeKernelId::kCastDecToDec;
		}
		if (r_phys != target.StoragePhysicalType() || rs.scale != max_sc) {
			cast_right = true;
			right_target = target;
			right_kid = NativeKernelId::kCastDecToDec;
		}
		return cast_left || cast_right;
	}
	if (l_dec && is_plain_int(rs)) {
		const bool wide = (l_phys == PhysicalType::INT128 ||
						   ls.precision > 18 ||
						   ls.scale > 6 ||
						   r_phys == PhysicalType::INT64 ||
						   r_phys == PhysicalType::INT128);
		const LogicalType target = LogicalType::Decimal(wide ? 38 : 18, ls.scale);
		if (l_phys != target.StoragePhysicalType()) {
			cast_left = true;
			left_target = target;
			left_kid = NativeKernelId::kCastDecToDec;
		}
		cast_right = true;
		right_target = target;
		right_kid = NativeKernelId::kCastIntToDec;
		return true;
	}
	if (r_dec && is_plain_int(ls)) {
		const bool wide = (r_phys == PhysicalType::INT128 ||
						   rs.precision > 18 ||
						   rs.scale > 6 ||
						   l_phys == PhysicalType::INT64 ||
						   l_phys == PhysicalType::INT128);
		const LogicalType target = LogicalType::Decimal(wide ? 38 : 18, rs.scale);
		cast_left = true;
		left_target = target;
		left_kid = NativeKernelId::kCastIntToDec;
		if (r_phys != target.StoragePhysicalType()) {
			cast_right = true;
			right_target = target;
			right_kid = NativeKernelId::kCastDecToDec;
		}
		return true;
	}
	if (is_plain_int(ls) && is_plain_int(rs)) {
		LogicalType target = LogicalType::Integer();
		if (l_phys == PhysicalType::INT128 || r_phys == PhysicalType::INT128) {
			target = LogicalType::Hugeint();
		} else if (l_phys == PhysicalType::INT64 || r_phys == PhysicalType::INT64 ||
				   ((l_phys == PhysicalType::UINT32) != (r_phys == PhysicalType::UINT32))) {
			target = LogicalType::Bigint();
		} else if (l_phys == PhysicalType::UINT32 && r_phys == PhysicalType::UINT32) {
			target = LogicalType::UInteger();
		} else if (l_phys == PhysicalType::INT32 || r_phys == PhysicalType::INT32) {
			target = LogicalType::Integer();
		} else {
			target = LogicalType::Smallint();
		}
		const PhysicalType tphys = target.StoragePhysicalType();
		if (l_phys != tphys) {
			cast_left = true;
			left_target = target;
			left_kid = (tphys == PhysicalType::INT128) ? NativeKernelId::kCopySlot : NativeKernelId::kCastIntToInt;
		}
		if (r_phys != tphys) {
			cast_right = true;
			right_target = target;
			right_kid = (tphys == PhysicalType::INT128) ? NativeKernelId::kCopySlot : NativeKernelId::kCastIntToInt;
		}
		return cast_left || cast_right;
	}
	return false;
}

void NormalizeHashJoinNodeKeys(PhysicalHashJoin& join, size_t& next_synth_table_idx) {
	if (join.children.size() != 2 || join.children[0] == nullptr || join.children[1] == nullptr) {
		return;
	}
	const auto& left_outputs = join.children[0]->outputs;
	const auto& right_outputs = join.children[1]->outputs;
	const auto left_inputs = BuildSideExprInputs(left_outputs);
	const auto right_inputs = BuildSideExprInputs(right_outputs);

	std::vector<Expression*> flat_conds;
	flat_conds.reserve(join.conditions.size());
	auto flatten = [&](auto& self, Expression* expr) -> void {
		if (expr == nullptr) {
			return;
		}
		if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
			auto* conj = static_cast<BoundConjunctionExpression*>(expr);
			if (conj->conjunction_kind == ConjunctionKind::AND) {
				for (auto& ch : conj->children) {
					self(self, ch.get());
				}
				return;
			}
		}
		flat_conds.push_back(expr);
	};
	for (Expression* c : join.conditions) {
		flatten(flatten, c);
	}
	join.conditions = std::move(flat_conds);

	auto all_refs_in_side = [](const std::vector<ColumnBinding>& refs,
							   const std::vector<OutputColumn>& side_outputs) -> bool {
		if (refs.empty()) {
			return false;
		}
		for (const auto& r : refs) {
			if (!OutputBindingVisible(r, side_outputs)) {
				return false;
			}
		}
		return true;
	};

	bool has_left_table = false;
	TableIndex left_key_ti{0};
	bool has_right_table = false;
	TableIndex right_key_ti{0};

	auto intern_key_proj = [&](bool is_left,
							   std::unique_ptr<Expression> key_expr,
							   const core::LogicalType& key_lt) -> ColumnBinding {
		auto& projs = is_left ? join.left_key_projections : join.right_key_projections;
		for (const auto& existing : projs) {
			if (existing.expr != nullptr &&
				existing.expr->Equals(*key_expr) &&
				existing.logical_type == key_lt &&
				existing.logical_type.flags == key_lt.flags) {
				return existing.binding;
			}
		}
		if (is_left && !has_left_table) {
			left_key_ti = TableIndex{next_synth_table_idx++};
			has_left_table = true;
		} else if (!is_left && !has_right_table) {
			right_key_ti = TableIndex{next_synth_table_idx++};
			has_right_table = true;
		}
		const TableIndex ti = is_left ? left_key_ti : right_key_ti;
		const ColumnBinding binding{ti, ProjectionIndex{projs.size()}};
		Expression* owned = join.OwnExpression(std::move(key_expr));
		projs.push_back(PhysicalHashJoin::JoinKeyProjection{binding, owned, key_lt});
		return binding;
	};

	auto make_aligned_expr = [](std::unique_ptr<Expression> base,
								const core::LogicalType& src_lt,
								const core::LogicalType& target_lt,
								core::NativeKernelId kid) -> std::unique_ptr<Expression> {
		const char* fn_name =
			(kid == core::NativeKernelId::kChar1ByteToStr) ? "char1_to_str" : "cast";
		auto bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
			kid, fn_name, {src_lt}, target_lt);
		return std::make_unique<BoundCastExpression>(std::move(base), target_lt, std::move(bf));
	};

	for (size_t i = 0; i < join.conditions.size(); ++i) {
		Expression* expr = join.conditions[i];
		if (expr == nullptr || expr->type != ExpressionType::BOUND_FUNCTION) {
			continue;
		}
		auto* fn = static_cast<BoundFunctionExpression*>(expr);
		if (fn->function_name != "=" || fn->children.size() != 2 ||
			fn->children[0] == nullptr || fn->children[1] == nullptr) {
			continue;
		}
		std::vector<ColumnBinding> lhs_refs;
		std::vector<ColumnBinding> rhs_refs;
		CollectExprColumnBindings(fn->children[0].get(), lhs_refs);
		CollectExprColumnBindings(fn->children[1].get(), rhs_refs);

		const Expression* left_raw = nullptr;
		const Expression* right_raw = nullptr;
		if (all_refs_in_side(lhs_refs, left_outputs) && all_refs_in_side(rhs_refs, right_outputs)) {
			left_raw = fn->children[0].get();
			right_raw = fn->children[1].get();
		} else if (all_refs_in_side(lhs_refs, right_outputs) && all_refs_in_side(rhs_refs, left_outputs)) {
			left_raw = fn->children[1].get();
			right_raw = fn->children[0].get();
		} else {
			continue;
		}

		const Expression* left_expr = left_raw;
		const Expression* right_expr = right_raw;

		core::LogicalType left_lt{};
		core::LogicalType right_lt{};
		if (!ResolveJoinKeyOperandType(left_expr, left_outputs, left_inputs, left_lt) ||
			!ResolveJoinKeyOperandType(right_expr, right_outputs, right_inputs, right_lt)) {
			continue;
		}

		bool cast_left = false;
		bool cast_right = false;
		core::LogicalType left_target = left_lt;
		core::LogicalType right_target = right_lt;
		core::NativeKernelId left_kid = core::NativeKernelId::kNone;
		core::NativeKernelId right_kid = core::NativeKernelId::kNone;
		if (!SameJoinKeyStorageType(left_lt, right_lt)) {
			if (!ComputeJoinKeyTypeAlignment(
					left_lt, right_lt,
					cast_left, left_target, left_kid,
					cast_right, right_target, right_kid)) {
				/* Incompatible storage banks that cannot be aligned remain residual predicates. */
				continue;
			}
		}

		const bool left_is_col = (left_expr->type == ExpressionType::BOUND_COLUMN_REF);
		const bool right_is_col = (right_expr->type == ExpressionType::BOUND_COLUMN_REF);
		const bool need_left_proj = !left_is_col || cast_left;
		const bool need_right_proj = !right_is_col || cast_right;
		if (!need_left_proj && !need_right_proj &&
			left_expr == left_raw && right_expr == right_raw) {
			continue;
		}

		ColumnBinding lb{};
		core::LogicalType final_left_lt = cast_left ? left_target : left_lt;
		if (need_left_proj) {
			auto l_copy = left_expr->Copy();
			if (cast_left) {
				l_copy = make_aligned_expr(std::move(l_copy), left_lt, left_target, left_kid);
			}
			lb = intern_key_proj(/*is_left=*/true, std::move(l_copy), final_left_lt);
		} else {
			lb = static_cast<const BoundColumnRefExpression*>(left_expr)->binding;
		}

		ColumnBinding rb{};
		core::LogicalType final_right_lt = cast_right ? right_target : right_lt;
		if (need_right_proj) {
			auto r_copy = right_expr->Copy();
			if (cast_right) {
				r_copy = make_aligned_expr(std::move(r_copy), right_lt, right_target, right_kid);
			}
			rb = intern_key_proj(/*is_left=*/false, std::move(r_copy), final_right_lt);
		} else {
			rb = static_cast<const BoundColumnRefExpression*>(right_expr)->binding;
		}

		auto eq = std::make_unique<BoundFunctionExpression>("=");
		eq->return_type = core::LogicalType::Boolean();
		SynthesizedBinaryBinding cmp_binding{};
		if (TryResolveComparisonBinding("=", final_left_lt, final_right_lt, cmp_binding) &&
			cmp_binding.bound_fn.IsValid()) {
			eq->bound_fn = std::move(cmp_binding.bound_fn);
		} else if (fn->bound_fn.IsValid()) {
			eq->bound_fn = fn->bound_fn;
		} else if (final_left_lt.SupportsByteHashEq()) {
			eq->bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				core::NativeKernelId::kCmpBytesEqNe,
				"=",
				{final_left_lt, final_right_lt},
				core::LogicalType::Boolean(),
				core::KernelBindData::Cmp(core::CmpKind::EQ));
		}
		eq->children.push_back(std::make_unique<BoundColumnRefExpression>(lb, "join_key", "lhs", final_left_lt));
		eq->children.push_back(std::make_unique<BoundColumnRefExpression>(rb, "join_key", "rhs", final_right_lt));
		join.conditions[i] = join.OwnExpression(std::move(eq));
	}
}

void NormalizePhysicalHashJoinKeysTree(PhysicalOperator& op, size_t& next_synth_table_idx) {
	for (auto& ch : op.children) {
		if (ch != nullptr) {
			NormalizePhysicalHashJoinKeysTree(*ch, next_synth_table_idx);
		}
	}
	if (op.type == PhysicalOperatorType::HASH_JOIN) {
		NormalizeHashJoinNodeKeys(static_cast<PhysicalHashJoin&>(op), next_synth_table_idx);
	}
}

void AppendUniqueBinding(const ColumnBinding& b, std::vector<ColumnBinding>& out) {
	for (const auto& existing : out) {
		if (BindingEquals(existing, b)) {
			return;
		}
	}
	out.push_back(b);
}

bool ContainsBinding(const std::vector<ColumnBinding>& list, const ColumnBinding& target) {
	for (const auto& b : list) {
		if (BindingEquals(b, target)) {
			return true;
		}
	}
	return false;
}

bool OutputBindingListsMatch(const std::vector<OutputColumn>& lhs,
                             const std::vector<OutputColumn>& rhs) {
	if (lhs.size() != rhs.size()) {
		return false;
	}
	for (size_t i = 0; i < lhs.size(); ++i) {
		if (!BindingEquals(lhs[i].binding, rhs[i].binding)) {
			return false;
		}
	}
	return true;
}

size_t CountOutputMatches(const PhysicalOperator* source_op,
                          const std::vector<ColumnBinding>* required_refs) {
	if (source_op == nullptr || required_refs == nullptr || required_refs->empty()) {
		return 0;
	}
	size_t matched = 0;
	for (const auto& req : *required_refs) {
		for (const auto& oc : source_op->outputs) {
			if (BindingEquals(req, oc.binding)) {
				++matched;
				break;
			}
		}
	}
	return matched;
}

bool IsScalarSubplanNode(const PhysicalOperator* op) {
	if (op == nullptr) {
		return false;
	}
	if (op->type == PhysicalOperatorType::HASH_GROUP_BY) {
		return static_cast<const PhysicalHashAggregate*>(op)->groups.empty();
	}
	if (op->type == PhysicalOperatorType::MATERIALIZED_CTE &&
	    op->children.size() == 2 && op->children[1] != nullptr) {
		return IsScalarSubplanNode(op->children[1].get());
	}
	if ((op->type == PhysicalOperatorType::PROJECTION ||
	     op->type == PhysicalOperatorType::ORDER_BY) &&
	    op->children.size() == 1 && op->children[0] != nullptr) {
		return IsScalarSubplanNode(op->children[0].get());
	}
	return false;
}

std::unique_ptr<Expression> FoldFilterThroughConstProjections(
    const Expression* expr,
    const PhysicalOperator* source_op,
    bool& changed) {
	if (expr == nullptr) {
		return nullptr;
	}
	switch (expr->type) {
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto* col = static_cast<const BoundColumnRefExpression*>(expr);
			const PhysicalOperator* cur = source_op;
			while (cur != nullptr &&
			       (cur->type == PhysicalOperatorType::FILTER ||
			        cur->type == PhysicalOperatorType::ORDER_BY ||
			        cur->type == PhysicalOperatorType::LIMIT ||
			        cur->type == PhysicalOperatorType::EXPAND_ROWS) &&
			       cur->children.size() == 1 && cur->children[0] != nullptr) {
				cur = cur->children[0].get();
			}
			if (cur != nullptr && cur->type == PhysicalOperatorType::PROJECTION) {
				const auto* proj = static_cast<const PhysicalProjection*>(cur);
				for (size_t i = 0; i < proj->outputs.size() && i < proj->select_list.size(); ++i) {
					if (BindingEquals(proj->outputs[i].binding, col->binding) &&
					    proj->select_list[i] != nullptr &&
					    proj->select_list[i]->type == ExpressionType::BOUND_CONSTANT) {
						changed = true;
						return proj->select_list[i]->Copy();
					}
				}
			}
			return col->Clone();
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
			auto clone = fn->CloneHeader();
			for (const auto& ch : fn->children) {
				clone->children.push_back(FoldFilterThroughConstProjections(ch.get(), source_op, changed));
			}
			return clone;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
			auto clone = std::make_unique<BoundConjunctionExpression>(conj->conjunction_kind);
			clone->return_type = conj->return_type;
			for (const auto& ch : conj->children) {
				clone->children.push_back(FoldFilterThroughConstProjections(ch.get(), source_op, changed));
			}
			return clone;
		}
		case ExpressionType::BOUND_CASE: {
			const auto* cs = static_cast<const BoundCaseExpression*>(expr);
			auto clone = std::make_unique<BoundCaseExpression>(cs->return_type);
			clone->case_checks.reserve(cs->case_checks.size());
			for (const auto& chk : cs->case_checks) {
				CaseCheck out_chk;
				out_chk.when_expr = FoldFilterThroughConstProjections(chk.when_expr.get(), source_op, changed);
				out_chk.then_expr = FoldFilterThroughConstProjections(chk.then_expr.get(), source_op, changed);
				clone->case_checks.push_back(std::move(out_chk));
			}
			if (cs->else_expr != nullptr) {
				clone->else_expr = FoldFilterThroughConstProjections(cs->else_expr.get(), source_op, changed);
			}
			return clone;
		}
		case ExpressionType::BOUND_CAST: {
			const auto* cast = static_cast<const BoundCastExpression*>(expr);
			return std::make_unique<BoundCastExpression>(
			    FoldFilterThroughConstProjections(cast->child.get(), source_op, changed),
			    cast->return_type,
			    cast->bound_fn,
			    cast->try_cast);
		}
		default:
			return expr->Copy();
	}
}

void FoldPhysicalFiltersTree(PhysicalOperator& op) {
	for (auto& ch : op.children) {
		if (ch != nullptr) {
			FoldPhysicalFiltersTree(*ch);
		}
	}
	if (op.type == PhysicalOperatorType::FILTER &&
	    op.children.size() == 1 && op.children[0] != nullptr) {
		auto& filter = static_cast<PhysicalFilter&>(op);
		for (Expression*& expr : filter.expressions) {
			bool changed = false;
			auto folded = FoldFilterThroughConstProjections(expr, filter.children[0].get(), changed);
			if (changed && folded != nullptr) {
				expr = filter.OwnExpression(std::move(folded));
			}
		}
	}
}

ColumnBinding InternPhysicalPreProjection(
    std::vector<PhysicalPreProjection>& projs,
    PhysicalOperator& owner,
    bool& has_ti,
    TableIndex& pre_ti,
    size_t& next_synth_ti,
    std::unique_ptr<Expression> candidate) {
	const core::LogicalType lt = candidate->return_type;
	for (const auto& existing : projs) {
		if (existing.expr != nullptr &&
		    existing.expr->Equals(*candidate) &&
		    existing.logical_type == lt &&
		    existing.logical_type.flags == lt.flags) {
			return existing.binding;
		}
	}
	if (!has_ti) {
		pre_ti = TableIndex{next_synth_ti++};
		has_ti = true;
	}
	const ColumnBinding binding{pre_ti, ProjectionIndex{projs.size()}};
	Expression* owned = owner.OwnExpression(std::move(candidate));
	projs.push_back(PhysicalPreProjection{binding, owned, lt});
	return binding;
}

void NormalizePhysicalPreProjectionsTree(PhysicalOperator& op, size_t& next_synth_ti) {
	for (auto& ch : op.children) {
		if (ch != nullptr) {
			NormalizePhysicalPreProjectionsTree(*ch, next_synth_ti);
		}
	}
	auto wrap_with_filter = [](const Expression* orig_filter,
	                           std::unique_ptr<Expression> arg) -> std::unique_ptr<Expression> {
		if (orig_filter == nullptr || arg == nullptr ||
		    arg->type == ExpressionType::BOUND_COLUMN_REF ||
		    arg->type == ExpressionType::BOUND_CONSTANT) {
			return arg;
		}
		const core::LogicalType ret_type = arg->return_type;
		auto c = std::make_unique<BoundCaseExpression>(ret_type);
		CaseCheck chk;
		chk.when_expr = orig_filter->Copy();
		chk.then_expr = std::move(arg);
		c->case_checks.push_back(std::move(chk));
		c->else_expr = std::make_unique<BoundConstantExpression>(core::Value::Null(ret_type));
		return c;
	};
	if (op.type == PhysicalOperatorType::HASH_GROUP_BY) {
		auto& agg = static_cast<PhysicalHashAggregate&>(op);
		bool has_ti = false;
		TableIndex pre_ti{0};
		for (size_t i = 0; i < agg.groups.size(); ++i) {
			Expression* g = agg.groups[i];
			if (g == nullptr || g->type == ExpressionType::BOUND_COLUMN_REF) {
				continue;
			}
			const core::LogicalType lt = g->return_type;
			const ColumnBinding b = InternPhysicalPreProjection(
			    agg.pre_projections, agg, has_ti, pre_ti, next_synth_ti, g->Copy());
			agg.groups[i] = agg.OwnExpression(
			    std::make_unique<BoundColumnRefExpression>(b, "agg_pre", "grp_" + std::to_string(i), lt));
		}
		for (Expression* expr : agg.expressions) {
			auto* ba = dynamic_cast<BoundAggregateExpression*>(expr);
			if (ba == nullptr) {
				continue;
			}
			std::unique_ptr<Expression> orig_filter =
			    ba->filter_expr != nullptr ? ba->filter_expr->Copy() : nullptr;
			if (ba->filter_expr != nullptr && ba->filter_expr->type != ExpressionType::BOUND_COLUMN_REF) {
				const core::LogicalType lt = ba->filter_expr->return_type;
				const ColumnBinding b = InternPhysicalPreProjection(
				    agg.pre_projections, agg, has_ti, pre_ti, next_synth_ti, ba->filter_expr->Copy());
				ba->filter_expr = std::make_unique<BoundColumnRefExpression>(b, "agg_pre", "filter", lt);
			}
			for (auto& ch : ba->children) {
				if (ch != nullptr && ch->type != ExpressionType::BOUND_COLUMN_REF) {
					const core::LogicalType lt = ch->return_type;
					auto wrapped = wrap_with_filter(orig_filter.get(), ch->Copy());
					const ColumnBinding b = InternPhysicalPreProjection(
					    agg.pre_projections, agg, has_ti, pre_ti, next_synth_ti, std::move(wrapped));
					ch = std::make_unique<BoundColumnRefExpression>(b, "agg_pre", "arg", lt);
				}
			}
			for (auto& ok : ba->order_by) {
				if (ok.expr != nullptr && ok.expr->type != ExpressionType::BOUND_COLUMN_REF) {
					const core::LogicalType lt = ok.expr->return_type;
					auto wrapped = wrap_with_filter(orig_filter.get(), ok.expr->Copy());
					const ColumnBinding b = InternPhysicalPreProjection(
					    agg.pre_projections, agg, has_ti, pre_ti, next_synth_ti, std::move(wrapped));
					ok.expr = std::make_unique<BoundColumnRefExpression>(b, "agg_pre", "ord", lt);
				}
			}
		}
	} else if (op.type == PhysicalOperatorType::WINDOW) {
		auto& win = static_cast<PhysicalWindow&>(op);
		bool has_ti = false;
		TableIndex pre_ti{0};
		auto rewrite_slot = [&](Expression*& slot) {
			if (slot == nullptr || slot->type == ExpressionType::BOUND_COLUMN_REF) {
				return;
			}
			const core::LogicalType lt = slot->return_type;
			const ColumnBinding b = InternPhysicalPreProjection(
			    win.pre_projections, win, has_ti, pre_ti, next_synth_ti, slot->Copy());
			slot = win.OwnExpression(
			    std::make_unique<BoundColumnRefExpression>(b, "win_pre", "in", lt));
		};
		for (Expression*& p : win.partitions) {
			rewrite_slot(p);
		}
		for (Expression*& o : win.orders) {
			rewrite_slot(o);
		}
		for (auto& we : win.window_exprs) {
			std::unique_ptr<Expression> orig_filter =
			    we.filter_expr != nullptr ? we.filter_expr->Copy() : nullptr;
			if (we.filter_expr != nullptr) {
				rewrite_slot(we.filter_expr);
			}
			const std::string& fn = we.function_name;
			if (fn == "lag" || fn == "lead") {
				if (!we.args.empty()) {
					rewrite_slot(we.args[0]);
				}
				if (we.args.size() >= 3) {
					rewrite_slot(we.args[2]);
				}
			} else if (fn == "nth_value") {
				if (we.args.size() >= 1) {
					rewrite_slot(we.args[0]);
				}
				if (we.args.size() >= 2) {
					rewrite_slot(we.args[1]);
				}
			} else if (fn == "first_value" || fn == "last_value" || fn == "ntile") {
				if (!we.args.empty()) {
					rewrite_slot(we.args[0]);
				}
			} else if (fn == "sum" || fn == "count" || fn == "avg" || fn == "min" || fn == "max") {
				if (!we.args.empty() && we.args[0] != nullptr &&
				    we.args[0]->type != ExpressionType::BOUND_COLUMN_REF) {
					if (orig_filter != nullptr && we.args[0]->type != ExpressionType::BOUND_CONSTANT) {
						const core::LogicalType lt = we.args[0]->return_type;
						auto wrapped = wrap_with_filter(orig_filter.get(), we.args[0]->Copy());
						const ColumnBinding b = InternPhysicalPreProjection(
						    win.pre_projections, win, has_ti, pre_ti, next_synth_ti, std::move(wrapped));
						we.args[0] = win.OwnExpression(
						    std::make_unique<BoundColumnRefExpression>(b, "win_pre", "in", lt));
					} else {
						rewrite_slot(we.args[0]);
					}
				}
			}
		}
	}
}

bool SubtreeFindBindingInfo(const PhysicalOperator& node,
                            const ColumnBinding& target,
                            OutputColumn& out_info) {
	for (const auto& oc : node.outputs) {
		if (BindingEquals(oc.binding, target)) {
			out_info = oc;
			return true;
		}
	}
	if (node.type == PhysicalOperatorType::TABLE_SCAN) {
		const auto& scan = static_cast<const PhysicalTableScan&>(node);
		if (target.table_index == scan.table_index &&
		    target.column_index.index < scan.column_types.size() &&
		    scan.column_types[target.column_index.index].logical_type.IsValid()) {
			out_info = OutputColumn{
			    target,
			    scan.table_name,
			    "col" + std::to_string(target.column_index.index + 1),
			    scan.column_types[target.column_index.index].logical_type};
			return true;
		}
		return false;
	}
	if (node.type == PhysicalOperatorType::VALUES_SCAN) {
		const auto& scan = static_cast<const PhysicalValuesScan&>(node);
		if (target.table_index == scan.table_index &&
		    target.column_index.index < scan.column_types.size()) {
			out_info = OutputColumn{
			    target,
			    "values",
			    "column" + std::to_string(target.column_index.index + 1),
			    scan.column_types[target.column_index.index].logical_type};
			return true;
		}
		return false;
	}
	switch (node.type) {
		case PhysicalOperatorType::PROJECTION:
		case PhysicalOperatorType::FILTER:
		case PhysicalOperatorType::ORDER_BY:
		case PhysicalOperatorType::LIMIT:
		case PhysicalOperatorType::EXPAND_ROWS:
		case PhysicalOperatorType::WINDOW:
			return !node.children.empty() && node.children[0] != nullptr &&
			       SubtreeFindBindingInfo(*node.children[0], target, out_info);
		case PhysicalOperatorType::CROSS_PRODUCT:
			for (const auto& ch : node.children) {
				if (ch != nullptr && SubtreeFindBindingInfo(*ch, target, out_info)) {
					return true;
				}
			}
			return false;
		case PhysicalOperatorType::HASH_JOIN: {
			const auto& hj = static_cast<const PhysicalHashJoin&>(node);
			if (hj.children.size() != 2 || hj.children[0] == nullptr || hj.children[1] == nullptr) {
				return false;
			}
			if (hj.join_type == JOIN_MARK) {
				return SubtreeFindBindingInfo(*hj.children[0], target, out_info);
			}
			if (hj.join_type == JOIN_SEMI || hj.join_type == JOIN_ANTI) {
				const bool right_out = OutputBindingListsMatch(hj.outputs, hj.children[1]->outputs);
				return SubtreeFindBindingInfo(*(right_out ? hj.children[1] : hj.children[0]), target, out_info);
			}
			return SubtreeFindBindingInfo(*hj.children[0], target, out_info) ||
			       SubtreeFindBindingInfo(*hj.children[1], target, out_info);
		}
		case PhysicalOperatorType::MATERIALIZED_CTE:
			return node.children.size() == 2 && node.children[1] != nullptr &&
			       SubtreeFindBindingInfo(*node.children[1], target, out_info);
		case PhysicalOperatorType::RECURSIVE_CTE:
			return node.children.size() == 3 && node.children[2] != nullptr &&
			       SubtreeFindBindingInfo(*node.children[2], target, out_info);
		default:
			return false;
	}
}

void CollectDelimOuterBindingsForTarget(const PhysicalOperator* sub,
                                        const PhysicalOperator* outer_target,
                                        std::vector<ColumnBinding>& out) {
	if (sub == nullptr || outer_target == nullptr) {
		return;
	}
	if (sub->type == PhysicalOperatorType::DELIM_SCAN) {
		const auto* ds = static_cast<const PhysicalDelimScan*>(sub);
		if (ds->delim_outer_child == outer_target) {
			const auto& bindings = (ds->delim_outer_bindings.size() == ds->correlated_columns.size())
			    ? ds->delim_outer_bindings
			    : ds->correlated_columns;
			for (const auto& b : bindings) {
				AppendUniqueBinding(b, out);
			}
		}
	}
	for (const auto& ch : sub->children) {
		CollectDelimOuterBindingsForTarget(ch.get(), outer_target, out);
	}
}

void PrunePhysicalPlanColumns(PhysicalOperator& op,
                              const std::vector<ColumnBinding>* required_from_parent) {
	switch (op.type) {
		case PhysicalOperatorType::TABLE_SCAN: {
			auto& scan = static_cast<PhysicalTableScan&>(op);
			if (required_from_parent == nullptr || scan.projected_columns.empty()) {
				return;
			}
			std::vector<ProjectionIndex> kept_proj;
			std::vector<OutputColumn> kept_outputs;
			for (size_t i = 0; i < scan.projected_columns.size(); ++i) {
				const ColumnBinding b{scan.table_index, scan.projected_columns[i]};
				if (ContainsBinding(*required_from_parent, b)) {
					kept_proj.push_back(scan.projected_columns[i]);
					if (i < scan.outputs.size()) {
						kept_outputs.push_back(scan.outputs[i]);
					}
				}
			}
			for (const auto& req : *required_from_parent) {
				if (req.table_index != scan.table_index) {
					continue;
				}
				bool already = false;
				for (const auto& p : kept_proj) {
					if (p == req.column_index) {
						already = true;
						break;
					}
				}
				if (!already &&
				    req.column_index.index < scan.column_types.size() &&
				    scan.column_types[req.column_index.index].logical_type.IsValid()) {
					kept_proj.push_back(req.column_index);
					kept_outputs.push_back(OutputColumn{
					    req,
					    scan.table_name,
					    "col" + std::to_string(req.column_index.index + 1),
					    scan.column_types[req.column_index.index].logical_type});
				}
			}
			if (kept_proj.empty()) {
				kept_proj.push_back(scan.projected_columns[0]);
				if (!scan.outputs.empty()) {
					kept_outputs.push_back(scan.outputs[0]);
				}
			}
			if (kept_proj.size() == kept_outputs.size()) {
				scan.projected_columns = std::move(kept_proj);
				scan.outputs = std::move(kept_outputs);
			}
			return;
		}
		case PhysicalOperatorType::VALUES_SCAN: {
			auto& scan = static_cast<PhysicalValuesScan&>(op);
			if (required_from_parent == nullptr || scan.outputs.empty()) {
				return;
			}
			std::vector<ProjectionIndex> kept_proj;
			std::vector<OutputColumn> kept_outputs;
			for (const auto& oc : scan.outputs) {
				if (ContainsBinding(*required_from_parent, oc.binding)) {
					kept_proj.push_back(oc.binding.column_index);
					kept_outputs.push_back(oc);
				}
			}
			if (kept_outputs.empty()) {
				kept_proj.push_back(scan.outputs[0].binding.column_index);
				kept_outputs.push_back(scan.outputs[0]);
			}
			scan.projected_columns = std::move(kept_proj);
			scan.outputs = std::move(kept_outputs);
			return;
		}
		case PhysicalOperatorType::DUMMY_SCAN:
		case PhysicalOperatorType::DELIM_SCAN:
		case PhysicalOperatorType::CTE_SCAN:
			return;
		case PhysicalOperatorType::PROJECTION: {
			auto& proj = static_cast<PhysicalProjection&>(op);
			if (proj.children.size() != 1 || proj.children[0] == nullptr ||
			    proj.select_list.size() != proj.outputs.size()) {
				return;
			}
			std::vector<Expression*> kept_selects;
			std::vector<OutputColumn> kept_outputs;
			std::vector<ColumnBinding> passthrough_candidates;
			if (required_from_parent == nullptr || required_from_parent->empty()) {
				if (required_from_parent != nullptr && required_from_parent->empty() && !proj.select_list.empty()) {
					kept_selects.push_back(proj.select_list[0]);
					kept_outputs.push_back(proj.outputs[0]);
				} else {
					kept_selects = proj.select_list;
					kept_outputs = proj.outputs;
				}
			} else {
				for (size_t i = 0; i < proj.select_list.size(); ++i) {
					if (ContainsBinding(*required_from_parent, proj.outputs[i].binding)) {
						kept_selects.push_back(proj.select_list[i]);
						kept_outputs.push_back(proj.outputs[i]);
					}
				}
				for (const auto& req : *required_from_parent) {
					bool produced_here = false;
					for (const auto& oc : proj.outputs) {
						if (BindingEquals(oc.binding, req)) {
							produced_here = true;
							break;
						}
					}
					if (produced_here) {
						continue;
					}
					OutputColumn info{};
					if (SubtreeFindBindingInfo(*proj.children[0], req, info)) {
						AppendUniqueBinding(req, passthrough_candidates);
					}
				}
				if (kept_selects.empty() && passthrough_candidates.empty() && !proj.select_list.empty()) {
					kept_selects.push_back(proj.select_list[0]);
					kept_outputs.push_back(proj.outputs[0]);
				}
			}
			std::vector<ColumnBinding> child_required;
			for (const Expression* e : kept_selects) {
				CollectExprColumnBindings(e, child_required);
			}
			for (const auto& pt : passthrough_candidates) {
				AppendUniqueBinding(pt, child_required);
			}
			PrunePhysicalPlanColumns(*proj.children[0], &child_required);
			for (const auto& pt : passthrough_candidates) {
				for (const auto& child_oc : proj.children[0]->outputs) {
					if (BindingEquals(child_oc.binding, pt)) {
						Expression* col_ref = proj.OwnExpression(
						    std::make_unique<BoundColumnRefExpression>(
						        child_oc.binding, child_oc.table_name, child_oc.column_name, child_oc.logical_type));
						kept_selects.push_back(col_ref);
						kept_outputs.push_back(child_oc);
						break;
					}
				}
			}
			proj.select_list = std::move(kept_selects);
			proj.outputs = std::move(kept_outputs);
			return;
		}
		case PhysicalOperatorType::FILTER: {
			auto& flt = static_cast<PhysicalFilter&>(op);
			if (flt.children.size() != 1 || flt.children[0] == nullptr) {
				return;
			}
			if (required_from_parent == nullptr) {
				PrunePhysicalPlanColumns(*flt.children[0], nullptr);
			} else {
				std::vector<ColumnBinding> child_req = *required_from_parent;
				for (const Expression* e : flt.expressions) {
					CollectExprColumnBindings(e, child_req);
				}
				PrunePhysicalPlanColumns(*flt.children[0], &child_req);
			}
			CopyOutputs(flt, *flt.children[0]);
			return;
		}
		case PhysicalOperatorType::ORDER_BY: {
			auto& ord = static_cast<PhysicalOrderBy&>(op);
			if (ord.children.size() != 1 || ord.children[0] == nullptr) {
				return;
			}
			if (required_from_parent == nullptr) {
				PrunePhysicalPlanColumns(*ord.children[0], nullptr);
			} else {
				std::vector<ColumnBinding> child_req = *required_from_parent;
				for (const Expression* e : ord.orders) {
					CollectExprColumnBindings(e, child_req);
				}
				PrunePhysicalPlanColumns(*ord.children[0], &child_req);
			}
			CopyOutputs(ord, *ord.children[0]);
			return;
		}
		case PhysicalOperatorType::LIMIT: {
			if (op.children.size() != 1 || op.children[0] == nullptr) {
				return;
			}
			PrunePhysicalPlanColumns(*op.children[0], required_from_parent);
			CopyOutputs(op, *op.children[0]);
			return;
		}
		case PhysicalOperatorType::EXPAND_ROWS: {
			auto& exp = static_cast<PhysicalExpandRows&>(op);
			if (exp.children.size() != 1 || exp.children[0] == nullptr) {
				return;
			}
			if (required_from_parent == nullptr) {
				PrunePhysicalPlanColumns(*exp.children[0], nullptr);
			} else {
				std::vector<ColumnBinding> child_req = *required_from_parent;
				CollectExprColumnBindings(exp.repeat_count, child_req);
				PrunePhysicalPlanColumns(*exp.children[0], &child_req);
			}
			CopyOutputs(exp, *exp.children[0]);
			return;
		}
		case PhysicalOperatorType::HASH_GROUP_BY: {
			auto& agg = static_cast<PhysicalHashAggregate&>(op);
			if (agg.children.size() != 1 || agg.children[0] == nullptr) {
				return;
			}
			std::vector<ColumnBinding> child_req;
			bool need_full = false;
			for (const Expression* g : agg.groups) {
				CollectExprColumnBindings(g, child_req);
			}
			for (const Expression* e : agg.expressions) {
				CollectExprColumnBindings(e, child_req);
				if (e != nullptr && e->type == ExpressionType::BOUND_AGGREGATE &&
				    static_cast<const BoundAggregateExpression*>(e)->is_distinct) {
					need_full = true;
				}
			}
			for (const auto& pp : agg.pre_projections) {
				CollectExprColumnBindings(pp.expr, child_req);
			}
			PrunePhysicalPlanColumns(*agg.children[0], need_full ? nullptr : &child_req);
			return;
		}
		case PhysicalOperatorType::DISTINCT: {
			auto& dist = static_cast<PhysicalDistinct&>(op);
			if (dist.children.size() != 1 || dist.children[0] == nullptr) {
				return;
			}
			std::vector<ColumnBinding> child_req;
			for (const Expression* e : dist.expressions) {
				CollectExprColumnBindings(e, child_req);
			}
			for (const auto& oc : dist.outputs) {
				AppendUniqueBinding(oc.binding, child_req);
			}
			PrunePhysicalPlanColumns(*dist.children[0], child_req.empty() ? nullptr : &child_req);
			return;
		}
		case PhysicalOperatorType::SET_OPERATION: {
			for (auto& ch : op.children) {
				if (ch != nullptr) {
					PrunePhysicalPlanColumns(*ch, nullptr);
				}
			}
			return;
		}
		case PhysicalOperatorType::WINDOW: {
			auto& win = static_cast<PhysicalWindow&>(op);
			if (win.children.size() != 1 || win.children[0] == nullptr) {
				return;
			}
			std::vector<ColumnBinding> child_req;
			if (required_from_parent != nullptr && !required_from_parent->empty()) {
				for (const auto& req : *required_from_parent) {
					if (req.table_index != win.table_index) {
						AppendUniqueBinding(req, child_req);
					}
				}
			} else {
				for (const auto& oc : win.children[0]->outputs) {
					AppendUniqueBinding(oc.binding, child_req);
				}
			}
			for (const Expression* p : win.partitions) {
				CollectExprColumnBindings(p, child_req);
			}
			for (const Expression* o : win.orders) {
				CollectExprColumnBindings(o, child_req);
			}
			for (const auto& we : win.window_exprs) {
				for (const Expression* a : we.args) {
					CollectExprColumnBindings(a, child_req);
				}
				CollectExprColumnBindings(we.filter_expr, child_req);
			}
			for (const auto& pp : win.pre_projections) {
				CollectExprColumnBindings(pp.expr, child_req);
			}
			PrunePhysicalPlanColumns(*win.children[0], &child_req);
			std::vector<OutputColumn> win_own_outputs;
			for (const auto& oc : win.outputs) {
				if (oc.binding.table_index == win.table_index) {
					win_own_outputs.push_back(oc);
				}
			}
			win.outputs = win.children[0]->outputs;
			win.outputs.insert(win.outputs.end(), win_own_outputs.begin(), win_own_outputs.end());
			return;
		}
		case PhysicalOperatorType::MATERIALIZED_CTE: {
			auto& cte = static_cast<PhysicalMaterializedCTE&>(op);
			if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.children[1] == nullptr) {
				return;
			}
			PrunePhysicalPlanColumns(*cte.children[0], cte.output_bindings.empty() ? nullptr : &cte.output_bindings);
			PrunePhysicalPlanColumns(*cte.children[1], required_from_parent);
			CopyOutputs(cte, *cte.children[1]);
			return;
		}
		case PhysicalOperatorType::RECURSIVE_CTE: {
			auto& rec = static_cast<PhysicalRecursiveCTE&>(op);
			if (rec.children.size() != 3 || rec.children[0] == nullptr ||
			    rec.children[1] == nullptr || rec.children[2] == nullptr) {
				return;
			}
			PrunePhysicalPlanColumns(*rec.children[0], rec.output_bindings.empty() ? nullptr : &rec.output_bindings);
			PrunePhysicalPlanColumns(*rec.children[1], rec.recursive_output_bindings.empty() ? nullptr : &rec.recursive_output_bindings);
			PrunePhysicalPlanColumns(*rec.children[2], required_from_parent);
			CopyOutputs(rec, *rec.children[2]);
			return;
		}
		case PhysicalOperatorType::CROSS_PRODUCT: {
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr) {
				return;
			}
			std::vector<ColumnBinding> eff_req;
			if (required_from_parent != nullptr && !required_from_parent->empty()) {
				eff_req = *required_from_parent;
			} else {
				for (const auto& oc : op.outputs) {
					AppendUniqueBinding(oc.binding, eff_req);
				}
			}
			PrunePhysicalPlanColumns(*op.children[0], &eff_req);
			PrunePhysicalPlanColumns(*op.children[1], &eff_req);
			std::vector<OutputColumn> avail = op.children[0]->outputs;
			avail.insert(avail.end(), op.children[1]->outputs.begin(), op.children[1]->outputs.end());
			if (required_from_parent == nullptr) {
				op.outputs = std::move(avail);
			} else {
				std::vector<OutputColumn> filtered;
				for (const auto& req : *required_from_parent) {
					for (const auto& oc : avail) {
						if (BindingEquals(oc.binding, req) && !OutputBindingVisible(oc.binding, filtered)) {
							filtered.push_back(oc);
							break;
						}
					}
				}
				op.outputs = filtered.empty() ? std::move(avail) : std::move(filtered);
			}
			return;
		}
		case PhysicalOperatorType::HASH_JOIN: {
			auto& join = static_cast<PhysicalHashJoin&>(op);
			if (join.children.size() != 2 || join.children[0] == nullptr || join.children[1] == nullptr) {
				return;
			}
			const bool semi_or_anti = (join.join_type == JOIN_SEMI || join.join_type == JOIN_ANTI);
			const bool mark_join = (join.join_type == JOIN_MARK);
			const bool scalar_delim = (join.delim_join && join.join_type == JOIN_SINGLE);
			const ColumnBinding mark_ref{join.mark_index, ProjectionIndex{0}};
			const bool mark_requested = mark_join &&
			    !join.invert_result &&
			    required_from_parent != nullptr &&
			    ContainsBinding(*required_from_parent, mark_ref);

			const bool left_matches = semi_or_anti && OutputBindingListsMatch(join.outputs, join.children[0]->outputs);
			const bool right_matches = semi_or_anti && OutputBindingListsMatch(join.outputs, join.children[1]->outputs);
			const size_t left_req_cnt = semi_or_anti ? CountOutputMatches(join.children[0].get(), required_from_parent) : 0;
			const size_t right_req_cnt = semi_or_anti ? CountOutputMatches(join.children[1].get(), required_from_parent) : 0;
			const bool use_req_side = semi_or_anti && (left_req_cnt != right_req_cnt) && (left_req_cnt > 0 || right_req_cnt > 0);
			const bool use_join_side = semi_or_anti && join.join_type == JOIN_SEMI && (left_matches != right_matches);
			const bool right_output_semi = semi_or_anti &&
			    (use_req_side ? (right_req_cnt > left_req_cnt) : (use_join_side ? right_matches : false));
			if (semi_or_anti) {
				join.build_output = (join.build_left != right_output_semi);
			}

			std::vector<ColumnBinding> cond_req;
			for (const Expression* e : join.conditions) {
				CollectExprColumnBindings(e, cond_req);
			}
			std::vector<ColumnBinding> left_req = cond_req;
			std::vector<ColumnBinding> right_req = cond_req;
			for (const auto& kp : join.left_key_projections) {
				CollectExprColumnBindings(kp.expr, left_req);
			}
			for (const auto& kp : join.right_key_projections) {
				CollectExprColumnBindings(kp.expr, right_req);
			}
			std::vector<ColumnBinding> eff_req;
			if (required_from_parent != nullptr && !required_from_parent->empty()) {
				eff_req = *required_from_parent;
			} else {
				for (const auto& oc : join.outputs) {
					AppendUniqueBinding(oc.binding, eff_req);
				}
			}
			if (!semi_or_anti && !mark_join) {
				for (const auto& r : eff_req) {
					AppendUniqueBinding(r, left_req);
					AppendUniqueBinding(r, right_req);
				}
			} else if (semi_or_anti) {
				auto& target_req = right_output_semi ? right_req : left_req;
				for (const auto& r : eff_req) {
					AppendUniqueBinding(r, target_req);
				}
			} else if (mark_join) {
				for (const auto& r : eff_req) {
					if (!BindingEquals(r, mark_ref)) {
						AppendUniqueBinding(r, left_req);
					}
				}
				if (required_from_parent == nullptr) {
					for (const auto& oc : join.children[0]->outputs) {
						AppendUniqueBinding(oc.binding, left_req);
					}
				}
			}
			if (join.delim_join) {
				for (const auto& corr : join.correlated_columns) {
					AppendUniqueBinding(corr, left_req);
				}
				CollectDelimOuterBindingsForTarget(join.children[1].get(), join.children[0].get(), left_req);
			}
			if (!semi_or_anti && !mark_join && required_from_parent == nullptr) {
				for (const auto& oc : join.children[0]->outputs) {
					AppendUniqueBinding(oc.binding, left_req);
				}
				for (const auto& oc : join.children[1]->outputs) {
					AppendUniqueBinding(oc.binding, right_req);
				}
			}
			const bool scalar_child =
			    IsScalarSubplanNode(join.children[0].get()) || IsScalarSubplanNode(join.children[1].get());
			PrunePhysicalPlanColumns(*join.children[0],
			    (scalar_child || left_req.empty()) ? nullptr : &left_req);
			PrunePhysicalPlanColumns(*join.children[1],
			    (scalar_child || right_req.empty()) ? nullptr : &right_req);

			if (semi_or_anti) {
				join.outputs = right_output_semi ? join.children[1]->outputs : join.children[0]->outputs;
			} else if (mark_join) {
				OutputColumn saved_mark{mark_ref, "mark", "mark", core::LogicalType::Boolean()};
				for (const auto& oc : join.outputs) {
					if (BindingEquals(oc.binding, mark_ref)) {
						saved_mark = oc;
						break;
					}
				}
				join.outputs = join.children[0]->outputs;
				if (mark_requested) {
					join.outputs.push_back(saved_mark);
				}
			} else if (scalar_delim) {
				join.outputs = join.children[0]->outputs;
				join.outputs.insert(join.outputs.end(),
				                    join.children[1]->outputs.begin(),
				                    join.children[1]->outputs.end());
			} else {
				std::vector<OutputColumn> avail = join.children[0]->outputs;
				avail.insert(avail.end(), join.children[1]->outputs.begin(), join.children[1]->outputs.end());
				if (required_from_parent == nullptr) {
					join.outputs = std::move(avail);
				} else {
					std::vector<OutputColumn> filtered;
					for (const auto& req : *required_from_parent) {
						for (const auto& oc : avail) {
							if (BindingEquals(oc.binding, req) && !OutputBindingVisible(oc.binding, filtered)) {
								filtered.push_back(oc);
								break;
							}
						}
					}
					join.outputs = filtered.empty() ? std::move(avail) : std::move(filtered);
				}
			}
			return;
		}
	}
}

void FlattenTableScanConjuncts(PhysicalTableScan& scan) {
	if (scan.filters.empty()) {
		return;
	}
	std::vector<Expression*> flat;
	flat.reserve(scan.filters.size());
	auto flatten = [&](auto& self, Expression* expr) -> void {
		if (expr == nullptr) {
			return;
		}
		if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
			auto* conj = static_cast<BoundConjunctionExpression*>(expr);
			if (conj->conjunction_kind == ConjunctionKind::AND) {
				for (auto& ch : conj->children) {
					self(self, ch.get());
				}
				return;
			}
		}
		flat.push_back(expr);
	};
	for (Expression* f : scan.filters) {
		flatten(flatten, f);
	}
	scan.filters = std::move(flat);
}

bool TryExtractScanOrderRequirement(
	const PhysicalOrderBy& ord,
	const PhysicalLimit* parent_limit,
	PhysicalTableScan*& out_scan,
	IndexOrderRequirement& out_req,
	bool& out_has_intervening_filter) {
	out_scan = nullptr;
	out_req = IndexOrderRequirement{};
	out_has_intervening_filter = false;
	if (ord.orders.empty() || ord.children.size() != 1 || ord.children[0] == nullptr) {
		return false;
	}

	std::vector<const PhysicalOperator*> chain;
	PhysicalOperator* cur = ord.children[0].get();
	while (cur != nullptr &&
	       (cur->type == PhysicalOperatorType::PROJECTION ||
	        cur->type == PhysicalOperatorType::FILTER) &&
	       cur->children.size() == 1 &&
	       cur->children[0] != nullptr) {
		if (cur->type == PhysicalOperatorType::FILTER) {
			out_has_intervening_filter = true;
		}
		chain.push_back(cur);
		cur = cur->children[0].get();
	}
	if (cur == nullptr || cur->type != PhysicalOperatorType::TABLE_SCAN) {
		return false;
	}
	auto* scan = static_cast<PhysicalTableScan*>(cur);
	if (scan->tablesample.method != TableSampleMethod::NONE) {
		return false;
	}
	if (scan->is_partitioned && scan->partitions.size() != 1) {
		return false;
	}

	out_req.keys.reserve(ord.orders.size());
	for (size_t i = 0; i < ord.orders.size(); ++i) {
		const Expression* expr = ord.orders[i];
		if (expr == nullptr || expr->type != ExpressionType::BOUND_COLUMN_REF) {
			return false;
		}
		const auto* col_ref = static_cast<const BoundColumnRefExpression*>(expr);
		ColumnBinding binding = col_ref->binding;
		uint32_t coll_tag = col_ref->return_type.collation_tag;

		for (const PhysicalOperator* step : chain) {
			if (step->type != PhysicalOperatorType::PROJECTION) {
				continue;
			}
			const auto* proj = static_cast<const PhysicalProjection*>(step);
			if (binding.table_index != proj->table_index) {
				continue;
			}
			bool mapped = false;
			for (size_t k = 0; k < proj->outputs.size() && k < proj->select_list.size(); ++k) {
				if (BindingEquals(proj->outputs[k].binding, binding)) {
					const Expression* sel = proj->select_list[k];
					if (sel == nullptr || sel->type != ExpressionType::BOUND_COLUMN_REF) {
						return false;
					}
					const auto* inner_ref = static_cast<const BoundColumnRefExpression*>(sel);
					binding = inner_ref->binding;
					if (coll_tag == 0) {
						coll_tag = inner_ref->return_type.collation_tag;
					}
					mapped = true;
					break;
				}
			}
			if (!mapped) {
				return false;
			}
		}

		if (binding.table_index != scan->table_index ||
		    binding.column_index.index >= scan->column_types.size()) {
			return false;
		}
		if (coll_tag == 0) {
			coll_tag = scan->column_types[binding.column_index.index].logical_type.collation_tag;
		}
		const bool asc = (i < ord.ascending.size()) ? ord.ascending[i] : true;
		const bool nf = (i < ord.nulls_first.size()) ? ord.nulls_first[i] : !asc;
		out_req.keys.push_back(IndexOrderRequirement::OrderKey{
			binding.column_index,
			asc,
			nf,
			coll_tag});
	}

	if (parent_limit != nullptr && !parent_limit->with_ties &&
	    !core::IsNullLimitConstantExpr(parent_limit->limit_count)) {
		out_req.has_limit = true;
		uint64_t cnt = 0;
		uint64_t off = 0;
		if (core::TryParseLimitConstantUInt64(parent_limit->limit_count, cnt)) {
			(void) core::TryParseLimitConstantUInt64(parent_limit->limit_offset, off);
			out_req.limit_rows = (off <= UINT64_MAX - cnt) ? (cnt + off) : UINT64_MAX;
		} else {
			out_req.limit_rows = 0;
		}
	}

	out_scan = scan;
	return true;
}

void SelectAccessPathForScan(
	PhysicalTableScan& scan,
	const StatsProvider& stats_provider,
	const core::TypeRegistry* type_registry,
	const IndexOrderRequirement* order_req,
	size_t effective_output_rows) {
	if (scan.relid == 0 || scan.tablesample.method != TableSampleMethod::NONE) {
		return;
	}
	if (scan.is_partitioned && scan.partitions.empty()) {
		return;
	}
	FlattenTableScanConjuncts(scan);

	TableAccessPathRequest req{};
	req.relid = scan.relid;
	req.table_index = scan.table_index;
	req.is_partitioned = scan.is_partitioned;
	req.partitions = &scan.partitions;
	req.column_types = &scan.column_types;
	req.projected_columns = &scan.projected_columns;
	req.filters = &scan.filters;
	req.estimated_output_rows = effective_output_rows;
	req.order_req = order_req;
	req.type_registry = type_registry;

	TableAccessPath chosen;
	if (stats_provider.SelectTableAccessPath(req, chosen) && chosen.IsIndexOrBitmap()) {
		scan.access_path = std::move(chosen);
	}
}

void SelectAccessPathsNode(
	std::unique_ptr<PhysicalOperator>& node,
	const StatsProvider& stats_provider,
	const core::TypeRegistry* type_registry,
	const PhysicalLimit* parent_limit,
	bool forbid_order_elision = false) {
	if (node == nullptr) {
		return;
	}

	if (node->type == PhysicalOperatorType::LIMIT) {
		auto& lim = static_cast<PhysicalLimit&>(*node);
		if (lim.children.size() == 1 && lim.children[0] != nullptr) {
			SelectAccessPathsNode(
				lim.children[0],
				stats_provider,
				type_registry,
				lim.with_ties ? nullptr : &lim,
				lim.with_ties);
		}
		return;
	}

	if (node->type == PhysicalOperatorType::ORDER_BY) {
		auto& ord = static_cast<PhysicalOrderBy&>(*node);
		if (!forbid_order_elision) {
			PhysicalTableScan* target_scan = nullptr;
			IndexOrderRequirement order_req{};
			bool has_intervening_filter = false;
			if (TryExtractScanOrderRequirement(ord, parent_limit, target_scan, order_req, has_intervening_filter) &&
			    target_scan != nullptr) {
				const size_t eff_rows = has_intervening_filter
					? std::min(target_scan->estimated_cardinality, ord.estimated_cardinality)
					: target_scan->estimated_cardinality;
				SelectAccessPathForScan(*target_scan, stats_provider, type_registry, &order_req, eff_rows);
				if (target_scan->access_path.preserves_order &&
				    (target_scan->access_path.method == TableAccessMethod::INDEX_SCAN ||
				     target_scan->access_path.method == TableAccessMethod::INDEX_ONLY_SCAN)) {
					/* Phase 3: Physical B-tree scan order satisfies ORDER BY; elide PhysicalOrderBy. */
					node = std::move(ord.children[0]);
				}
				return;
			}
		}
		for (auto& ch : ord.children) {
			SelectAccessPathsNode(ch, stats_provider, type_registry, nullptr, false);
		}
		return;
	}

	if (node->type == PhysicalOperatorType::TABLE_SCAN) {
		auto& scan = static_cast<PhysicalTableScan&>(*node);
		if (!scan.access_path.IsIndexOrBitmap()) {
			SelectAccessPathForScan(
				scan, stats_provider, type_registry, nullptr, scan.estimated_cardinality);
		}
		return;
	}

	for (auto& ch : node->children) {
		SelectAccessPathsNode(ch, stats_provider, type_registry, nullptr, false);
	}
}

void NormalizePhysicalPlan(PhysicalOperator& root) {
	FoldPhysicalFiltersTree(root);
	size_t max_ti = 0;
	CollectMaxTableIndex(root, max_ti);
	size_t next_synth_ti = max_ti + 1;
	NormalizePhysicalHashJoinKeysTree(root, next_synth_ti);
	NormalizePhysicalPreProjectionsTree(root, next_synth_ti);
	PrunePhysicalPlanColumns(root, nullptr);
}

} // namespace

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::Plan(LogicalOperator& op) {
	auto plan = CreatePlan(op);
	if (plan != nullptr) {
		FinalizeAggregateCanonicalization(*plan);
		NormalizePhysicalPlan(*plan);
	}
	return plan;
}

void PhysicalPlanGenerator::SelectAccessPaths(
	std::unique_ptr<PhysicalOperator>& root,
	const StatsProvider& stats_provider,
	const core::TypeRegistry* type_registry) {
	SelectAccessPathsNode(root, stats_provider, type_registry, nullptr);
}

size_t PhysicalPlanGenerator::EstimateCardinality(LogicalOperator& op) {
    return op.estimated_cardinality;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalOperator& op) {
    switch (op.type) {
        case LogicalOperatorType::LOGICAL_GET:
            return CreatePlan(static_cast<LogicalGet&>(op));
        case LogicalOperatorType::LOGICAL_DUMMY:
            return CreatePlan(static_cast<LogicalDummyScan&>(op));
        case LogicalOperatorType::LOGICAL_VALUES:
            return CreatePlan(static_cast<LogicalValues&>(op));
        case LogicalOperatorType::LOGICAL_FILTER:
            return CreatePlan(static_cast<LogicalFilter&>(op));
        case LogicalOperatorType::LOGICAL_LIMIT:
            return CreatePlan(static_cast<LogicalLimit&>(op));
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            return CreatePlan(static_cast<LogicalExpandRows&>(op));
        case LogicalOperatorType::LOGICAL_WINDOW:
            return CreatePlan(static_cast<LogicalWindow&>(op));
        case LogicalOperatorType::LOGICAL_PROJECTION:
            return CreatePlan(static_cast<LogicalProjection&>(op));
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
            return CreatePlan(static_cast<LogicalAggregate&>(op));
        case LogicalOperatorType::LOGICAL_DISTINCT:
            return CreatePlan(static_cast<LogicalDistinct&>(op));
        case LogicalOperatorType::LOGICAL_SET_OPERATION:
            return CreatePlan(static_cast<LogicalSetOperation&>(op));
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
            return CreatePlan(static_cast<LogicalComparisonJoin&>(op));
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
            return CreatePlan(static_cast<LogicalDependentJoin&>(op));
        case LogicalOperatorType::LOGICAL_DELIM_JOIN:
            return CreatePlan(static_cast<LogicalDependentJoin&>(op));
        case LogicalOperatorType::LOGICAL_DELIM_GET:
            return CreatePlan(static_cast<LogicalDelimGet&>(op));
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
            return CreatePlan(static_cast<LogicalMaterializedCTE&>(op));
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
            return CreatePlan(static_cast<LogicalRecursiveCTE&>(op));
        case LogicalOperatorType::LOGICAL_CTE_REF:
            return CreatePlan(static_cast<LogicalCTERef&>(op));
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            return CreatePlan(static_cast<LogicalCrossProduct&>(op));
        case LogicalOperatorType::LOGICAL_ORDER:
            return CreatePlan(static_cast<LogicalOrder&>(op));
        default:
            throw UnsupportedQueryException("Unsupported logical operator for physical planning");
    }
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalDummyScan& op) {
    return std::make_unique<PhysicalDummyScan>(op.table_index, std::max<size_t>(1, EstimateCardinality(op)));
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalValues& op) {
    auto scan = std::make_unique<PhysicalValuesScan>(
        op.table_index,
        op.output_names,
        op.output_types,
        op.projected_columns,
        std::vector<std::vector<Expression*>>{},
        op.rows.size());
    scan->rows.reserve(op.rows.size());
    for (auto& row : op.rows) {
        scan->rows.push_back(scan->OwnExpressions(row));
    }
    if (op.projected_columns.empty()) {
        for (size_t idx = 0; idx < op.output_types.size(); ++idx) {
            std::string cname = idx < op.output_names.size() ? op.output_names[idx] : ("column" + std::to_string(idx + 1));
            scan->outputs.push_back(OutputColumn{
                ColumnBinding{op.table_index, ProjectionIndex{idx}},
                "values",
                std::move(cname),
                op.output_types[idx].logical_type});
        }
    } else {
        for (auto proj_idx : op.projected_columns) {
            std::string cname = proj_idx.index < op.output_names.size()
                ? op.output_names[proj_idx.index]
                : ("column" + std::to_string(proj_idx.index + 1));
            core::LogicalType lt = proj_idx.index < op.output_types.size()
                ? op.output_types[proj_idx.index].logical_type
                : core::LogicalType::Invalid();
            scan->outputs.push_back(OutputColumn{
                ColumnBinding{op.table_index, proj_idx},
                "values",
                std::move(cname),
                lt});
        }
    }
    return scan;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalGet& op) {
    auto scan = std::make_unique<PhysicalTableScan>(
        op.table_index,
        op.pg_rtindex,
        op.relid,
        op.table_name,
		op.output_types,
        op.projected_columns,
		std::vector<Expression*>{},
        EstimateCardinality(op));
    scan->filters = scan->OwnExpressions(op.filters);
    scan->is_partitioned = op.is_partitioned;
    scan->partitions = op.partitions;
    scan->tablesample = op.tablesample;
    for (auto proj_idx : op.projected_columns) {
        std::string column_name =
            proj_idx.index < op.output_names.size() ? op.output_names[proj_idx.index]
                                                    : "col" + std::to_string(proj_idx.index + 1);
        scan->outputs.push_back(OutputColumn{
            ColumnBinding{op.table_index, proj_idx},
            op.table_name,
			std::move(column_name),
			proj_idx.index < op.output_types.size() ? op.output_types[proj_idx.index].logical_type
													: core::LogicalType::Invalid()});
    }
	return scan;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalProjection& op) {
    if (op.children.size() != 1) {
        throw std::runtime_error("LogicalProjection expects one child");
    }
    auto child = CreatePlan(*op.children[0]);
    auto projection = std::make_unique<PhysicalProjection>(op.table_index,
                                                            std::vector<Expression*>{}, op.output_names,
                                                            EstimateCardinality(op));
    projection->select_list = projection->OwnExpressions(op.expressions);
    projection->outputs.reserve(projection->select_list.size());
    for (size_t idx = 0; idx < projection->select_list.size(); ++idx) {
        Expression* sel_expr = projection->select_list[idx];
        std::string column_name =
            idx < op.output_names.size() ? op.output_names[idx]
                                         : ExprColumnName(sel_expr, "col" + std::to_string(idx + 1));
        projection->outputs.push_back(OutputColumn{
            ColumnBinding{op.table_index, ProjectionIndex{idx}},
            ExprTableName(sel_expr, "proj"),
            std::move(column_name),
            sel_expr ? sel_expr->return_type : core::LogicalType::Invalid()});
    }
    projection->children.push_back(std::move(child));
	CanonicalizeAggregateRefs(*projection, projection->select_list, {projection->children[0].get()});
    return projection;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalFilter& op) {
    if (op.children.size() != 1) {
        throw std::runtime_error("LogicalFilter expects one child");
    }
    auto child = CreatePlan(*op.children[0]);
	if (child->type == PhysicalOperatorType::CROSS_PRODUCT &&
		child->children.size() == 2 &&
		child->children[0] != nullptr &&
		child->children[1] != nullptr) {
		auto left = std::move(child->children[0]);
		auto right = std::move(child->children[1]);
		return MakeInnerJoin(std::move(left), std::move(right), &op.expressions, EstimateCardinality(op));
	}
	if (child->type == PhysicalOperatorType::HASH_JOIN &&
		static_cast<PhysicalHashJoin*>(child.get())->join_type == JOIN_INNER) {
		auto* join = static_cast<PhysicalHashJoin*>(child.get());
		std::vector<Expression*> filters = join->OwnExpressions(op.expressions);
		join->conditions.insert(join->conditions.end(), filters.begin(), filters.end());
		CanonicalizeAggregateRefs(*join, join->conditions, {join->children[0].get(), join->children[1].get()});
		join->estimated_cardinality = EstimateCardinality(op);
		return child;
	}
    auto filter = std::make_unique<PhysicalFilter>(std::vector<Expression*>{}, EstimateCardinality(op));
    filter->expressions = filter->OwnExpressions(op.expressions);
    filter->children.push_back(std::move(child));
    CopyOutputs(*filter, *filter->children[0]);
	CanonicalizeAggregateRefs(*filter, filter->expressions, {filter->children[0].get()});
    return filter;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalDistinct& op) {
    if (op.children.size() != 1) {
        throw std::runtime_error("LogicalDistinct expects one child");
    }
    auto child = CreatePlan(*op.children[0]);
    auto distinct = std::make_unique<PhysicalDistinct>(std::vector<Expression*>{}, EstimateCardinality(op));
    distinct->expressions = distinct->OwnExpressions(op.expressions);
    distinct->children.push_back(std::move(child));
    CopyOutputs(*distinct, *distinct->children[0]);
	CanonicalizeAggregateRefs(*distinct, distinct->expressions, {distinct->children[0].get()});
    return distinct;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalSetOperation& op) {
    if (op.children.size() != 2) {
        throw std::runtime_error("LogicalSetOperation expects two children");
    }
    auto left = CreatePlan(*op.children[0]);
    auto right = CreatePlan(*op.children[1]);
    auto setop = std::make_unique<PhysicalSetOperation>(
        op.table_index,
        op.setop_type,
        op.all,
        op.output_names,
        EstimateCardinality(op));
    setop->outputs.reserve(op.output_names.size());
    for (size_t idx = 0; idx < op.output_names.size(); ++idx) {
        const core::LogicalType left_lt =
            (left != nullptr && idx < left->outputs.size())
                ? left->outputs[idx].logical_type
                : core::LogicalType::Invalid();
        const core::LogicalType right_lt =
            (right != nullptr && idx < right->outputs.size())
                ? right->outputs[idx].logical_type
                : core::LogicalType::Invalid();
        core::LogicalType out_t =
            (idx < op.output_types.size() && op.output_types[idx].IsValid())
                ? op.output_types[idx]
                : UnifySetOpOutputType(left_lt, right_lt);
        if (out_t.id == core::LogicalTypeId::DECIMAL) {
            out_t = UnifySetOpOutputType(out_t, UnifySetOpOutputType(left_lt, right_lt));
        }
        setop->outputs.push_back(OutputColumn{
            ColumnBinding{op.table_index, ProjectionIndex{idx}},
            "setop",
            op.output_names[idx],
            out_t});
    }
    setop->children.push_back(std::move(left));
    setop->children.push_back(std::move(right));
    return setop;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalLimit& op) {
    if (op.children.size() != 1) {
        throw std::runtime_error("LogicalLimit expects one child");
    }
    auto child = CreatePlan(*op.children[0]);
    auto limit = std::make_unique<PhysicalLimit>(nullptr, nullptr, EstimateCardinality(op));
    limit->limit_count = limit->OwnExpression(std::move(op.limit_count));
    limit->limit_offset = limit->OwnExpression(std::move(op.limit_offset));
    limit->with_ties = op.limit_with_ties;
    limit->children.push_back(std::move(child));
    CopyOutputs(*limit, *limit->children[0]);
    return limit;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalExpandRows& op) {
    if (op.children.size() != 1) {
        throw std::runtime_error("LogicalExpandRows expects one child");
    }
    auto child = CreatePlan(*op.children[0]);
    auto expand = std::make_unique<PhysicalExpandRows>(nullptr, EstimateCardinality(op));
    expand->repeat_count = expand->OwnExpression(std::move(op.repeat_count));
    expand->children.push_back(std::move(child));
    CopyOutputs(*expand, *expand->children[0]);
    return expand;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalWindow& op) {
    if (op.children.size() != 1) {
        throw std::runtime_error("LogicalWindow expects one child");
    }
    auto child = CreatePlan(*op.children[0]);
    auto window = std::make_unique<PhysicalWindow>(
        op.table_index,
        op.function_names,
        op.output_names,
        std::vector<PhysicalWindowExpr>{},
        std::vector<Expression*>{},
        std::vector<Expression*>{},
        std::vector<bool>{},
        std::vector<bool>{},
        EstimateCardinality(op));
    window->partitions = window->OwnExpressions(op.partitions);
    window->orders.reserve(op.orders.size());
    window->order_ascending.reserve(op.orders.size());
    window->order_nulls_first.reserve(op.orders.size());
    for (auto& order : op.orders) {
        window->orders.push_back(window->OwnExpression(std::move(order.expression)));
        window->order_ascending.push_back(order.ascending);
        window->order_nulls_first.push_back(order.nulls_first);
    }
    window->window_exprs.reserve(op.window_exprs.size());
    for (auto& wexpr : op.window_exprs) {
        PhysicalWindowExpr pw;
        pw.function_name = wexpr.function_name;
        pw.kind = wexpr.kind;
        pw.return_type = wexpr.return_type;
        pw.output_name = wexpr.output_name;
        pw.args = window->OwnExpressions(wexpr.args);
        pw.filter_expr = window->OwnExpression(std::move(wexpr.filter_expr));
        pw.frame_mode = wexpr.frame_mode;
        pw.frame_start = wexpr.frame_start;
        pw.frame_end = wexpr.frame_end;
        pw.frame_exclude = wexpr.frame_exclude;
        pw.start_offset = wexpr.start_offset;
        pw.end_offset = wexpr.end_offset;
        pw.start_range_offset = wexpr.start_range_offset;
        pw.end_range_offset = wexpr.end_range_offset;
        window->window_exprs.push_back(std::move(pw));
    }
    window->rank_limit = op.rank_limit;
    if (child) {
        CopyOutputs(*window, *child);
        CanonicalizeAggregateRefs(*window, window->partitions, {child.get()});
        CanonicalizeAggregateRefs(*window, window->orders, {child.get()});
        for (auto& pw : window->window_exprs) {
            CanonicalizeAggregateRefs(*window, pw.args, {child.get()});
            if (pw.filter_expr != nullptr) {
                std::vector<Expression*> fvec{pw.filter_expr};
                CanonicalizeAggregateRefs(*window, fvec, {child.get()});
                pw.filter_expr = fvec[0];
            }
        }
    }
    for (size_t idx = 0; idx < op.function_names.size(); ++idx) {
        std::string column_name =
            idx < op.output_names.size() ? op.output_names[idx] : "window" + std::to_string(idx + 1);
        const core::LogicalType ret_type =
            idx < window->window_exprs.size() ? window->window_exprs[idx].return_type : core::LogicalType::Invalid();
        window->outputs.push_back(OutputColumn{
            ColumnBinding{op.table_index, ProjectionIndex{idx}},
            "window",
            std::move(column_name),
            ret_type});
    }
    window->children.push_back(std::move(child));
    return window;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalComparisonJoin& op) {
    if (op.children.size() != 2) {
        throw std::runtime_error("LogicalComparisonJoin expects two children");
    }
    auto left = CreatePlan(*op.children[0]);
    auto right = CreatePlan(*op.children[1]);
    auto hash_join = std::make_unique<PhysicalHashJoin>(
        op.join_type,
        std::vector<Expression*>{},
        EstimateCardinality(op));
    hash_join->conditions = TakeJoinConditionsForPhysical(op, *left, *right, *hash_join);
    hash_join->dependent = op.dependent;
    hash_join->mark_index = op.mark_index;
    hash_join->has_mark_index = op.has_mark_index;
    hash_join->invert_result = op.invert_result;
    hash_join->null_keys_match = op.null_keys_match;
    hash_join->null_aware_mark = op.null_aware_mark;
    hash_join->children.push_back(std::move(left));
    hash_join->children.push_back(std::move(right));
    const bool semi_or_anti = op.join_type == JOIN_SEMI || op.join_type == JOIN_ANTI;
    const bool mark_join = op.join_type == JOIN_MARK;
    AppendOutputs(*hash_join, *hash_join->children[0]);
    if (!semi_or_anti && !mark_join) {
        AppendOutputs(*hash_join, *hash_join->children[1]);
    }
	hash_join->build_left = mark_join ? false : ChooseHashJoinBuildLeft(*hash_join->children[0], *hash_join->children[1]);
	hash_join->build_output = semi_or_anti && hash_join->build_left;
    if (op.has_mark_index) {
        hash_join->outputs.push_back(OutputColumn{
            ColumnBinding{op.mark_index, ProjectionIndex{0}},
            "mark",
            "mark",
            core::LogicalType::Boolean()});
    }
	CanonicalizeAggregateRefs(*hash_join, hash_join->conditions, {hash_join->children[0].get(), hash_join->children[1].get()});
    return hash_join;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalDependentJoin& op) {
    auto physical = CreatePlan(static_cast<LogicalComparisonJoin&>(op));
    auto* hash_join = static_cast<PhysicalHashJoin*>(physical.get());
    hash_join->correlated_columns = op.correlated_columns;
    hash_join->delim_join =
        (op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) ||
        (op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
         (op.join_type == JOIN_SEMI || op.join_type == JOIN_ANTI || op.join_type == JOIN_SINGLE));
    hash_join->mark_index = op.mark_index;
    hash_join->has_mark_index = op.has_mark_index;
    hash_join->invert_result = op.invert_result;
	if (hash_join->delim_join &&
		hash_join->children.size() == 2 &&
		hash_join->children[0] != nullptr &&
		hash_join->children[1] != nullptr &&
		!hash_join->correlated_columns.empty()) {
		BindDelimScansToOuter(hash_join->children[1].get(),
							  hash_join->children[0].get(),
							  hash_join->correlated_columns);
	}
    return physical;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalDelimGet& op) {
    auto physical = std::make_unique<PhysicalDelimScan>(op.table_index, EstimateCardinality(op));
    physical->correlated_columns = op.correlated_columns;
    physical->delim_outer_bindings = op.outer_bindings;
    physical->output_names = op.output_names;
    physical->outputs.reserve(op.correlated_columns.size());
    for (size_t idx = 0; idx < op.correlated_columns.size(); ++idx) {
        std::string column_name =
            idx < op.output_names.size() ? op.output_names[idx] : "delim" + std::to_string(idx + 1);
        const core::LogicalType out_type =
            idx < op.output_types.size() ? op.output_types[idx] : core::LogicalType::Invalid();
        physical->outputs.push_back(OutputColumn{
            ColumnBinding{op.table_index, ProjectionIndex{idx}},
            "delim",
            std::move(column_name),
            out_type});
    }
    return physical;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalMaterializedCTE& op) {
    if (op.children.size() != 2 || !op.children[0] || !op.children[1]) {
        throw std::runtime_error("LogicalMaterializedCTE expects two children");
    }
    auto producer = CreatePlan(*op.children[0]);
    std::vector<OutputColumn> resolved_outputs;
    resolved_outputs.reserve(op.output_bindings.size());
    for (size_t idx = 0; idx < op.output_bindings.size(); ++idx) {
        const auto& target_binding = op.output_bindings[idx];
        OutputColumn col{};
        col.binding = target_binding;
        col.table_name = op.cte_name.empty() ? "cte" : op.cte_name;
        col.column_name = idx < op.output_names.size() ? op.output_names[idx] : "c" + std::to_string(idx);
        for (const auto& prod_out : producer->outputs) {
            if (BindingEquals(prod_out.binding, target_binding)) {
                col.table_name = prod_out.table_name;
                col.column_name = prod_out.column_name;
                col.logical_type = prod_out.logical_type;
                break;
            }
        }
        resolved_outputs.push_back(std::move(col));
    }
    cte_outputs_[op.table_index.index] = std::move(resolved_outputs);
    auto consumer = CreatePlan(*op.children[1]);
    cte_outputs_.erase(op.table_index.index);

    auto physical = std::make_unique<PhysicalMaterializedCTE>(
        op.table_index, op.cte_name, op.output_bindings, EstimateCardinality(op));
    CopyOutputs(*physical, *consumer);
    physical->children.push_back(std::move(producer));
    physical->children.push_back(std::move(consumer));
    return physical;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalRecursiveCTE& op) {
    if (op.children.size() != 3 || !op.children[0] || !op.children[1] || !op.children[2]) {
        throw std::runtime_error("LogicalRecursiveCTE expects three children");
    }
    auto non_rec = CreatePlan(*op.children[0]);
    std::vector<OutputColumn> resolved_outputs;
    resolved_outputs.reserve(op.output_bindings.size());
    for (size_t idx = 0; idx < op.output_bindings.size(); ++idx) {
        const auto& target_binding = op.output_bindings[idx];
        OutputColumn col{};
        col.binding = target_binding;
        col.table_name = op.cte_name.empty() ? "cte" : op.cte_name;
        col.column_name = idx < op.output_names.size() ? op.output_names[idx] : "c" + std::to_string(idx);
        if (idx < op.output_types.size() && op.output_types[idx].IsValid()) {
            col.logical_type = op.output_types[idx];
        }
        for (const auto& prod_out : non_rec->outputs) {
            if (BindingEquals(prod_out.binding, target_binding)) {
                col.table_name = prod_out.table_name;
                col.column_name = prod_out.column_name;
                if (!col.logical_type.IsValid()) {
                    col.logical_type = prod_out.logical_type;
                }
                break;
            }
        }
        resolved_outputs.push_back(std::move(col));
    }

    cte_outputs_[op.working_table_index.index] = resolved_outputs;
    auto rec = CreatePlan(*op.children[1]);
    cte_outputs_.erase(op.working_table_index.index);

    cte_outputs_[op.table_index.index] = resolved_outputs;
    auto consumer = CreatePlan(*op.children[2]);
    cte_outputs_.erase(op.table_index.index);

    auto physical = std::make_unique<PhysicalRecursiveCTE>(
        op.table_index,
        op.working_table_index,
        op.cte_name,
        op.union_all,
        op.output_bindings,
        op.recursive_output_bindings,
        op.output_names,
        op.output_types,
        EstimateCardinality(op));
    CopyOutputs(*physical, *consumer);
    physical->children.push_back(std::move(non_rec));
    physical->children.push_back(std::move(rec));
    physical->children.push_back(std::move(consumer));
    return physical;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalCTERef& op) {
    auto physical = std::make_unique<PhysicalCTEScan>(
        op.table_index, op.cte_index, op.cte_name, EstimateCardinality(op));
    physical->output_names = op.output_names;
    auto it = cte_outputs_.find(op.cte_index.index);
    if (it != cte_outputs_.end()) {
        physical->outputs.reserve(it->second.size());
        for (size_t idx = 0; idx < it->second.size(); ++idx) {
            OutputColumn col = it->second[idx];
            col.binding = ColumnBinding{op.table_index, ProjectionIndex{idx}};
            physical->outputs.push_back(std::move(col));
        }
    } else {
        physical->outputs.reserve(op.output_names.size());
        for (size_t idx = 0; idx < op.output_names.size(); ++idx) {
            physical->outputs.push_back(OutputColumn{
                ColumnBinding{op.table_index, ProjectionIndex{idx}},
                op.cte_name.empty() ? "cte" : op.cte_name,
                op.output_names[idx]});
        }
    }
    return physical;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalCrossProduct& op) {
    if (op.children.size() != 2) {
        throw std::runtime_error("LogicalCrossProduct expects two children");
    }
    auto left = CreatePlan(*op.children[0]);
    auto right = CreatePlan(*op.children[1]);
	if (IsScalarPhysicalNode(left.get()) || IsScalarPhysicalNode(right.get())) {
		return MakeInnerJoin(std::move(left), std::move(right), nullptr, EstimateCardinality(op));
	}
    auto cross_product = std::make_unique<PhysicalCrossProduct>(EstimateCardinality(op));
    cross_product->children.push_back(std::move(left));
    cross_product->children.push_back(std::move(right));
    AppendOutputs(*cross_product, *cross_product->children[0]);
    AppendOutputs(*cross_product, *cross_product->children[1]);
    return cross_product;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalAggregate& op) {
    if (op.children.size() != 1) {
        throw std::runtime_error("LogicalAggregate expects one child");
    }
    auto child = CreatePlan(*op.children[0]);
    /* SQL: an aggregate without GROUP BY always produces exactly one row, even
     * when the query has no aggregate function at all (e.g. `SELECT 1 FROM t
     * HAVING <const>`).  The pipeline hash aggregate carries that row in an
     * aggregate state and cannot build a zero-width row, so add an internal
     * count(*).  No expression above the aggregate references its binding, so it
     * is invisible in the query result. */
    if (op.groups.empty() && op.expressions.empty()) {
        bool found = false;
        auto count_star = core::AggregateRegistry::Instance().Resolve(
            "count", {}, true, core::LogicalType::Bigint(), &found);
        if (!found) {
            throw std::runtime_error("count(*) aggregate is not registered");
        }
        op.expressions.push_back(std::make_unique<BoundAggregateExpression>(
            "count", std::move(count_star), false, core::LogicalType::Bigint()));
        op.aggregate_names.push_back("count_star_internal");
    }
    auto hash_aggregate = std::make_unique<PhysicalHashAggregate>(
        op.group_index,
        op.aggregate_index,
        std::vector<Expression*>{},
        std::vector<Expression*>{},
        op.group_names,
        op.aggregate_names,
        EstimateCardinality(op));
    hash_aggregate->groups = hash_aggregate->OwnExpressions(op.groups);
    hash_aggregate->expressions = hash_aggregate->OwnExpressions(op.expressions);
    hash_aggregate->outputs.reserve(hash_aggregate->groups.size() + hash_aggregate->expressions.size());
    for (size_t idx = 0; idx < hash_aggregate->groups.size(); ++idx) {
        Expression* grp_expr = hash_aggregate->groups[idx];
        std::string column_name =
            idx < op.group_names.size() ? op.group_names[idx]
                                        : ExprColumnName(grp_expr, "group" + std::to_string(idx + 1));
        hash_aggregate->outputs.push_back(OutputColumn{
            ColumnBinding{op.group_index, ProjectionIndex{idx}},
            ExprTableName(grp_expr, "group"),
            std::move(column_name),
            grp_expr ? grp_expr->return_type : core::LogicalType::Invalid()});
    }
    for (size_t idx = 0; idx < hash_aggregate->expressions.size(); ++idx) {
        Expression* agg_expr = hash_aggregate->expressions[idx];
        std::string column_name =
            idx < op.aggregate_names.size() ? op.aggregate_names[idx] : "agg" + std::to_string(idx + 1);
        hash_aggregate->outputs.push_back(OutputColumn{
            ColumnBinding{op.aggregate_index, ProjectionIndex{idx}},
            "agg",
            std::move(column_name),
            agg_expr ? agg_expr->return_type : core::LogicalType::Invalid()});
    }
    hash_aggregate->children.push_back(std::move(child));
    return hash_aggregate;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalOrder& op) {
    if (op.children.size() != 1) {
        throw std::runtime_error("LogicalOrder expects one child");
    }
    auto child = CreatePlan(*op.children[0]);
    auto physical_order = std::make_unique<PhysicalOrderBy>(
        std::vector<Expression*>{}, EstimateCardinality(op));
    physical_order->orders.reserve(op.orders.size());
    physical_order->ascending.reserve(op.orders.size());
    physical_order->nulls_first.reserve(op.orders.size());
    for (auto& order : op.orders) {
        physical_order->orders.push_back(physical_order->OwnExpression(std::move(order.expression)));
        physical_order->ascending.push_back(order.ascending);
        physical_order->nulls_first.push_back(order.nulls_first);
    }
    physical_order->children.push_back(std::move(child));
    CopyOutputs(*physical_order, *physical_order->children[0]);
	CanonicalizeAggregateRefs(*physical_order, physical_order->orders, {physical_order->children[0].get()});
    return physical_order;
}

} // namespace yaap
