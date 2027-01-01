#include "optimizer/planner/decorrelation/decorrelate_rewrite_utils.hpp"

#include "optimizer/analysis/expression_identity.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/logical_operator.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <utility>

namespace yaap {

namespace {

bool
IsEqualityFunction(const Expression *expression)
{
	if (!expression || expression->type != ExpressionType::BOUND_FUNCTION) {
		return false;
	}
	const auto *function = static_cast<const BoundFunctionExpression *>(expression);
	return function->function_name == "=" && function->children.size() == 2;
}

}  // namespace

std::string
DerivedDecorrelatedOutputName(const Expression *expression, size_t index)
{
	if (!expression) {
		return "group" + std::to_string(index + 1);
	}
	if (expression->type == ExpressionType::BOUND_COLUMN_REF) {
		return static_cast<const BoundColumnRefExpression *>(expression)->column_name;
	}
	if (expression->type == ExpressionType::BOUND_AGGREGATE) {
		return static_cast<const BoundAggregateExpression *>(expression)->function_name;
	}
	return "group" + std::to_string(index + 1);
}

bool
ExtractDecorrelatedEquality(Expression *expression,
							const std::set<size_t> &allowed_tables,
							std::unique_ptr<Expression> &inner_expr,
							std::unique_ptr<Expression> &outer_expr)
{
	if (!IsEqualityFunction(expression)) {
		return false;
	}

	auto *function = static_cast<BoundFunctionExpression *>(expression);
	if (!CanPropagateNativeEquality(function)) {
		return false;
	}
	auto *left = function->children[0].get();
	auto *right = function->children[1].get();
	if (!left || !right ||
		!left->return_type.SupportsHashEq() ||
		!right->return_type.SupportsHashEq()) {
		return false;
	}
	const bool left_only_inner =
		ExpressionReferencesAnyAllowedTable(left, allowed_tables) &&
		ExpressionReferencesOnlyAllowedTables(left, allowed_tables);
	const bool right_only_inner =
		ExpressionReferencesAnyAllowedTable(right, allowed_tables) &&
		ExpressionReferencesOnlyAllowedTables(right, allowed_tables);
	const bool left_pure_outer = !ExpressionReferencesAnyAllowedTable(left, allowed_tables);
	const bool right_pure_outer = !ExpressionReferencesAnyAllowedTable(right, allowed_tables);
	if (left_only_inner && right_pure_outer) {
		inner_expr = left->Copy();
		outer_expr = right->Copy();
	} else if (right_only_inner && left_pure_outer) {
		inner_expr = right->Copy();
		outer_expr = left->Copy();
	} else {
		return false;
	}
	return inner_expr != nullptr && outer_expr != nullptr;
}

std::vector<OrderByNode>
CloneDecorrelatedOrders(const std::vector<OrderByNode> &orders)
{
	std::vector<OrderByNode> result;
	result.reserve(orders.size());
	for (const auto &order : orders) {
		OrderByNode clone;
		clone.expression = CloneDecorrelateExpr(order.expression.get());
		clone.ascending = order.ascending;
		clone.nulls_first = order.nulls_first;
		result.push_back(std::move(clone));
	}
	return result;
}

std::unique_ptr<Expression>
BuildDecorrelatedLimitRowNumberFilter(Expression *limit_count,
									  Expression *limit_offset,
									  TableIndex window_table_index)
{
	auto make_rownum_ref = [&]() {
		return std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{window_table_index, ProjectionIndex{0}},
			"window",
			"limit_rownum",
			core::LogicalType::Bigint());
	};

	std::unique_ptr<Expression> condition;
	if (limit_count) {
		bool omit_upper_bound = false;
		std::unique_ptr<Expression> upper_bound;
		if (limit_offset) {
			int64_t cnt_val = 0;
			int64_t off_val = 0;
			if (TryExtractConstNonNegInt64(limit_count, cnt_val) &&
				TryExtractConstNonNegInt64(limit_offset, off_val)) {
				const uint64_t sum =
					static_cast<uint64_t>(cnt_val) + static_cast<uint64_t>(off_val);
				if (sum >= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
					omit_upper_bound = true;
				} else {
					upper_bound = std::make_unique<BoundConstantExpression>(
						core::Value::Bigint(static_cast<int64_t>(sum)));
				}
			} else {
				upper_bound = MakeBoundBinaryArith(
					"+", limit_count->Copy(), limit_offset->Copy());
			}
		} else {
			upper_bound = limit_count->Copy();
		}

		if (!omit_upper_bound) {
			condition = MakeBoundComparison("<=", make_rownum_ref(), std::move(upper_bound));
		}
	}

	if (limit_offset) {
		auto lower = MakeBoundComparison(">", make_rownum_ref(), limit_offset->Copy());
		if (condition) {
			auto conjunction = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::AND);
			conjunction->children.push_back(std::move(lower));
			conjunction->children.push_back(std::move(condition));
			condition = std::move(conjunction);
		} else {
			condition = std::move(lower);
		}
	}

	return condition;
}

namespace {

bool
HasLiveSubqueryPlan(const Expression *expr) noexcept
{
	if (!expr) {
		return false;
	}
	switch (expr->type) {
		case ExpressionType::BOUND_SUBQUERY:
			return static_cast<const BoundSubqueryExpression *>(expr)->subquery_plan != nullptr;
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			for (const auto &ch : fn->children) {
				if (HasLiveSubqueryPlan(ch.get()))
					return true;
			}
			return HasLiveSubqueryPlan(fn->filter_expr.get());
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			for (const auto &ch : agg->children) {
				if (HasLiveSubqueryPlan(ch.get()))
					return true;
			}
			if (HasLiveSubqueryPlan(agg->filter_expr.get()))
				return true;
			for (const auto &ok : agg->order_by) {
				if (HasLiveSubqueryPlan(ok.expr.get()))
					return true;
			}
			for (const auto &da : agg->direct_args) {
				if (HasLiveSubqueryPlan(da.get()))
					return true;
			}
			return false;
		}
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(expr)->children) {
				if (HasLiveSubqueryPlan(ch.get()))
					return true;
			}
			return false;
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks) {
				if (HasLiveSubqueryPlan(chk.when_expr.get()) ||
					HasLiveSubqueryPlan(chk.then_expr.get())) {
					return true;
				}
			}
			return HasLiveSubqueryPlan(c->else_expr.get());
		}
		case ExpressionType::BOUND_CAST:
			return HasLiveSubqueryPlan(
				static_cast<const BoundCastExpression *>(expr)->child.get());
		case ExpressionType::BOUND_LET: {
			const auto *let = static_cast<const BoundLetExpression *>(expr);
			for (const auto &b : let->bindings) {
				if (HasLiveSubqueryPlan(b.get()))
					return true;
			}
			return HasLiveSubqueryPlan(let->body.get());
		}
		default:
			return false;
	}
}

}  // namespace

std::unique_ptr<Expression>
CloneDecorrelateExpr(const Expression *expr)
{
	if (!expr) {
		return nullptr;
	}
	if (!HasLiveSubqueryPlan(expr)) {
		return expr->Copy();
	}
	switch (expr->type) {
		case ExpressionType::BOUND_SUBQUERY: {
			const auto *src = static_cast<const BoundSubqueryExpression *>(expr);
			auto dst = std::make_unique<BoundSubqueryExpression>(src->subquery_kind);
			dst->return_type = src->return_type;
			dst->subplan_semantic_key = src->subplan_semantic_key;
			if (src->empty_array_const != nullptr) {
				dst->empty_array_const = src->empty_array_const->Clone();
			}
			dst->children = CloneDecorrelateExprList(src->children);
			if (src->subquery_plan) {
				dst->subquery_plan = CloneLogicalOperatorTree(src->subquery_plan.get());
			}
			return dst;
		}
		case ExpressionType::BOUND_LET: {
			const auto *src = static_cast<const BoundLetExpression *>(expr);
			return std::make_unique<BoundLetExpression>(
				src->let_table_index,
				CloneDecorrelateExprList(src->bindings),
				CloneDecorrelateExpr(src->body.get()),
				src->return_type);
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *src = static_cast<const BoundFunctionExpression *>(expr);
			auto dst = src->CloneHeader();
			dst->children = CloneDecorrelateExprList(src->children);
			dst->filter_expr = CloneDecorrelateExpr(src->filter_expr.get());
			return dst;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *src = static_cast<const BoundAggregateExpression *>(expr);
			auto dst = src->CloneHeader();
			dst->children = CloneDecorrelateExprList(src->children);
			dst->filter_expr = CloneDecorrelateExpr(src->filter_expr.get());
			dst->order_by.reserve(src->order_by.size());
			for (const auto &ok : src->order_by) {
				AggregateOrderKey ok_copy;
				ok_copy.expr = CloneDecorrelateExpr(ok.expr.get());
				ok_copy.ascending = ok.ascending;
				ok_copy.nulls_first = ok.nulls_first;
				ok_copy.collation_tag = ok.collation_tag;
				ok_copy.byte_orderable = ok.byte_orderable;
				dst->order_by.push_back(std::move(ok_copy));
			}
			dst->direct_args = CloneDecorrelateExprList(src->direct_args);
			return dst;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *src = static_cast<const BoundConjunctionExpression *>(expr);
			auto dst = std::make_unique<BoundConjunctionExpression>(src->conjunction_kind);
			dst->return_type = src->return_type;
			dst->children = CloneDecorrelateExprList(src->children);
			return dst;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *src = static_cast<const BoundCaseExpression *>(expr);
			auto dst = std::make_unique<BoundCaseExpression>(src->return_type);
			dst->case_checks.reserve(src->case_checks.size());
			for (const auto &chk : src->case_checks) {
				dst->case_checks.push_back(CaseCheck{
					CloneDecorrelateExpr(chk.when_expr.get()),
					CloneDecorrelateExpr(chk.then_expr.get())});
			}
			dst->else_expr = CloneDecorrelateExpr(src->else_expr.get());
			return dst;
		}
		case ExpressionType::BOUND_CAST: {
			const auto *src = static_cast<const BoundCastExpression *>(expr);
			return std::make_unique<BoundCastExpression>(
				CloneDecorrelateExpr(src->child.get()),
				src->return_type,
				src->bound_fn,
				src->try_cast);
		}
		default:
			return expr->Copy();
	}
}

std::vector<std::unique_ptr<Expression>>
CloneDecorrelateExprList(const std::vector<std::unique_ptr<Expression>> &src)
{
	std::vector<std::unique_ptr<Expression>> out;
	out.reserve(src.size());
	for (const auto &e : src) {
		out.push_back(CloneDecorrelateExpr(e.get()));
	}
	return out;
}

std::unique_ptr<LogicalOperator>
CloneLogicalOperatorTree(const LogicalOperator *op)
{
	if (!op) {
		return nullptr;
	}
	std::unique_ptr<LogicalOperator> out;
	switch (op->type) {
		case LogicalOperatorType::LOGICAL_GET: {
			const auto *src = static_cast<const LogicalGet *>(op);
			auto dst = std::make_unique<LogicalGet>(src->table_index, src->relid, src->table_name);
			dst->output_names = src->output_names;
			dst->output_types = src->output_types;
			dst->projected_columns = src->projected_columns;
			dst->filters = CloneDecorrelateExprList(src->filters);
			dst->is_partitioned = src->is_partitioned;
			dst->partitions = src->partitions;
			dst->tablesample = src->tablesample;
			dst->base_cardinality = src->base_cardinality;
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			const auto *src = static_cast<const LogicalFilter *>(op);
			auto dst = std::make_unique<LogicalFilter>();
			dst->expressions = CloneDecorrelateExprList(src->expressions);
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			const auto *src = static_cast<const LogicalProjection *>(op);
			auto dst = std::make_unique<LogicalProjection>(src->table_index);
			dst->expressions = CloneDecorrelateExprList(src->expressions);
			dst->output_names = src->output_names;
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *src = static_cast<const LogicalAggregate *>(op);
			auto dst = std::make_unique<LogicalAggregate>(src->group_index, src->aggregate_index);
			dst->grouping_func_index = src->grouping_func_index;
			dst->groups = CloneDecorrelateExprList(src->groups);
			dst->expressions = CloneDecorrelateExprList(src->expressions);
			dst->group_names = src->group_names;
			dst->aggregate_names = src->aggregate_names;
			dst->grouping_sets = src->grouping_sets;
			dst->grouping_functions = src->grouping_functions;
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			const auto *src = static_cast<const LogicalDistinct *>(op);
			auto dst = std::make_unique<LogicalDistinct>();
			dst->is_distinct_on = src->is_distinct_on;
			dst->expressions = CloneDecorrelateExprList(src->expressions);
			dst->distinct_on_orders = CloneDecorrelatedOrders(src->distinct_on_orders);
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION: {
			const auto *src = static_cast<const LogicalSetOperation *>(op);
			auto dst = std::make_unique<LogicalSetOperation>(
				src->table_index, src->setop_type, src->all);
			dst->output_names = src->output_names;
			dst->output_types = src->output_types;
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			out = std::make_unique<LogicalCrossProduct>();
			break;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			const auto *src = static_cast<const LogicalComparisonJoin *>(op);
			auto dst = std::make_unique<LogicalComparisonJoin>(
				src->join_type, src->correlation_mode);
			dst->mark_index = src->mark_index;
			dst->convert_mark_to_semi = src->convert_mark_to_semi;
			dst->invert_result = src->invert_result;
			dst->null_aware_mark = src->null_aware_mark;
			dst->null_keys_match = src->null_keys_match;
			dst->conditions = CloneDecorrelateExprList(src->conditions);
			dst->correlated_columns = src->correlated_columns;
			dst->any_join = src->any_join;
			dst->has_branch_guard = src->has_branch_guard;
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_DELIM_GET: {
			const auto *src = static_cast<const LogicalDelimGet *>(op);
			auto dst = std::make_unique<LogicalDelimGet>(src->table_index);
			dst->correlated_columns = src->correlated_columns;
			dst->outer_bindings = src->outer_bindings;
			dst->output_names = src->output_names;
			dst->output_types = src->output_types;
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
			const auto *src = static_cast<const LogicalMaterializedCTE *>(op);
			auto dst = std::make_unique<LogicalMaterializedCTE>(src->table_index, src->cte_name);
			dst->output_bindings = src->output_bindings;
			dst->output_names = src->output_names;
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
			const auto *src = static_cast<const LogicalRecursiveCTE *>(op);
			auto dst = std::make_unique<LogicalRecursiveCTE>(
				src->table_index, src->working_table_index, src->cte_name, src->union_all);
			dst->output_bindings = src->output_bindings;
			dst->recursive_output_bindings = src->recursive_output_bindings;
			dst->output_names = src->output_names;
			dst->output_types = src->output_types;
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_CTE_REF: {
			const auto *src = static_cast<const LogicalCTERef *>(op);
			auto dst = std::make_unique<LogicalCTERef>(
				src->table_index, src->cte_index, src->cte_name);
			dst->output_names = src->output_names;
			dst->output_types = src->output_types;
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			const auto *src = static_cast<const LogicalOrder *>(op);
			auto dst = std::make_unique<LogicalOrder>();
			dst->orders = CloneDecorrelatedOrders(src->orders);
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto *src = static_cast<const LogicalWindow *>(op);
			auto dst = std::make_unique<LogicalWindow>(src->table_index);
			dst->winref = src->winref;
			dst->function_names = src->function_names;
			dst->output_names = src->output_names;
			dst->partitions = CloneDecorrelateExprList(src->partitions);
			dst->orders = CloneDecorrelatedOrders(src->orders);
			dst->rank_limit = src->rank_limit;
			dst->window_exprs.reserve(src->window_exprs.size());
			for (const auto &we : src->window_exprs) {
				WindowExprNode wc;
				wc.function_name = we.function_name;
				wc.kind = we.kind;
				wc.return_type = we.return_type;
				wc.output_name = we.output_name;
				wc.args = CloneDecorrelateExprList(we.args);
				wc.filter_expr = CloneDecorrelateExpr(we.filter_expr.get());
				wc.frame_mode = we.frame_mode;
				wc.frame_start = we.frame_start;
				wc.frame_end = we.frame_end;
				wc.frame_exclude = we.frame_exclude;
				wc.start_offset = we.start_offset;
				wc.end_offset = we.end_offset;
				wc.start_range_offset = we.start_range_offset;
				wc.end_range_offset = we.end_range_offset;
				dst->window_exprs.push_back(std::move(wc));
			}
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *src = static_cast<const LogicalLimit *>(op);
			auto dst = std::make_unique<LogicalLimit>();
			dst->limit_count = CloneDecorrelateExpr(src->limit_count.get());
			dst->limit_offset = CloneDecorrelateExpr(src->limit_offset.get());
			dst->limit_with_ties = src->limit_with_ties;
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
			const auto *src = static_cast<const LogicalExpandRows *>(op);
			auto dst = std::make_unique<LogicalExpandRows>();
			dst->repeat_count = CloneDecorrelateExpr(src->repeat_count.get());
			out = std::move(dst);
			break;
		}
		case LogicalOperatorType::LOGICAL_DUMMY:
			out = std::make_unique<LogicalDummyScan>(
				static_cast<const LogicalDummyScan *>(op)->table_index);
			break;
		case LogicalOperatorType::LOGICAL_VALUES: {
			const auto *src = static_cast<const LogicalValues *>(op);
			auto dst = std::make_unique<LogicalValues>(src->table_index);
			dst->output_names = src->output_names;
			dst->output_types = src->output_types;
			dst->projected_columns = src->projected_columns;
			dst->rows.reserve(src->rows.size());
			for (const auto &row : src->rows) {
				dst->rows.push_back(CloneDecorrelateExprList(row));
			}
			out = std::move(dst);
			break;
		}
	}
	if (!out) {
		return nullptr;
	}
	out->estimated_cardinality = op->estimated_cardinality;
	out->children.reserve(op->children.size());
	for (const auto &ch : op->children) {
		out->children.push_back(CloneLogicalOperatorTree(ch.get()));
	}
	return out;
}

bool
RewriteLiftedFiltersThroughProjection(LogicalProjection &projection,
									  const std::set<size_t> &allowed_tables,
									  std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	std::set<size_t> child_allowed_tables = allowed_tables;
	child_allowed_tables.erase(projection.table_index.index);
	const size_t initial_expr_count = projection.expressions.size();
	const size_t initial_name_count = projection.output_names.size();
	ExprIdentityMap<size_t> materialized_indexes;
	for (size_t i = 0; i < projection.expressions.size(); ++i) {
		materialized_indexes.emplace(projection.expressions[i].get(), i);
	}

	auto materialize_expression = [&](std::unique_ptr<Expression> inner_expr) -> std::unique_ptr<Expression> {
		auto it = materialized_indexes.find(inner_expr.get());
		size_t projection_index;
		std::string output_name;
		if (it != materialized_indexes.end()) {
			projection_index = it->second;
			output_name = projection_index < projection.output_names.size()
				? projection.output_names[projection_index]
				: DerivedDecorrelatedOutputName(inner_expr.get(), projection_index);
		} else {
			projection_index = projection.expressions.size();
			output_name = DerivedDecorrelatedOutputName(inner_expr.get(), projection_index);
			const Expression *key = inner_expr.get();
			projection.expressions.push_back(std::move(inner_expr));
			projection.output_names.push_back(output_name);
			materialized_indexes.emplace(key, projection_index);
		}
		const auto expr_type = projection_index < projection.expressions.size() && projection.expressions[projection_index]
			? projection.expressions[projection_index]->return_type
			: core::LogicalType::Invalid();
		return std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{projection.table_index, ProjectionIndex{projection_index}},
			"proj",
			output_name,
			expr_type);
	};

	std::function<void(std::unique_ptr<Expression> &)> rewrite_allowed_refs =
		[&](std::unique_ptr<Expression> &expr) {
			if (!expr) {
				return;
			}
			switch (expr->type) {
				case ExpressionType::BOUND_COLUMN_REF: {
					auto *col_ref = static_cast<BoundColumnRefExpression *>(expr.get());
					if (child_allowed_tables.find(col_ref->binding.table_index.index) != child_allowed_tables.end()) {
						expr = materialize_expression(std::move(expr));
					}
					break;
				}
				case ExpressionType::BOUND_FUNCTION: {
					auto *fn = static_cast<BoundFunctionExpression *>(expr.get());
					for (auto &ch : fn->children) {
						rewrite_allowed_refs(ch);
					}
					if (fn->filter_expr) {
						rewrite_allowed_refs(fn->filter_expr);
					}
					break;
				}
				case ExpressionType::BOUND_CONJUNCTION:
					for (auto &ch : static_cast<BoundConjunctionExpression *>(expr.get())->children) {
						rewrite_allowed_refs(ch);
					}
					break;
				case ExpressionType::BOUND_CASE: {
					auto *c = static_cast<BoundCaseExpression *>(expr.get());
					for (auto &chk : c->case_checks) {
						rewrite_allowed_refs(chk.when_expr);
						rewrite_allowed_refs(chk.then_expr);
					}
					rewrite_allowed_refs(c->else_expr);
					break;
				}
				case ExpressionType::BOUND_CAST:
					rewrite_allowed_refs(static_cast<BoundCastExpression *>(expr.get())->child);
					break;
				case ExpressionType::BOUND_AGGREGATE: {
					auto *agg = static_cast<BoundAggregateExpression *>(expr.get());
					for (auto &ch : agg->children) {
						rewrite_allowed_refs(ch);
					}
					if (agg->filter_expr) {
						rewrite_allowed_refs(agg->filter_expr);
					}
					for (auto &ok : agg->order_by) {
						rewrite_allowed_refs(ok.expr);
					}
					for (auto &da : agg->direct_args) {
						rewrite_allowed_refs(da);
					}
					break;
				}
				default:
					break;
			}
		};

	std::vector<std::unique_ptr<Expression>> rewritten_filters;
	for (auto &expression : lifted_filters) {
		std::unique_ptr<Expression> inner_expr;
		std::unique_ptr<Expression> outer_expr;
		if (ExtractDecorrelatedEquality(expression.get(), allowed_tables, inner_expr, outer_expr)) {
			auto equality = MakeBoundComparison("=", materialize_expression(std::move(inner_expr)), std::move(outer_expr));
			rewritten_filters.push_back(std::move(equality));
			continue;
		}
		if (ExpressionReferencesOnlyAllowedTables(expression.get(), allowed_tables)) {
			projection.expressions.resize(initial_expr_count);
			projection.output_names.resize(initial_name_count);
			return false;
		}
		if (ExpressionReferencesAnyAllowedTable(expression.get(), child_allowed_tables)) {
			auto candidate = expression->Copy();
			rewrite_allowed_refs(candidate);
			if (ExpressionReferencesAnyAllowedTable(candidate.get(), child_allowed_tables)) {
				projection.expressions.resize(initial_expr_count);
				projection.output_names.resize(initial_name_count);
				return false;
			}
			rewritten_filters.push_back(std::move(candidate));
			continue;
		}
		rewritten_filters.push_back(std::move(expression));
	}
	lifted_filters = std::move(rewritten_filters);
	return true;
}

bool
RewriteLiftedFiltersThroughAggregate(LogicalAggregate &aggregate,
									 const std::set<size_t> &allowed_tables,
									 std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	const size_t initial_group_count = aggregate.groups.size();
	const size_t initial_name_count = aggregate.group_names.size();
	const bool originally_ungrouped = aggregate.groups.empty();
	if (originally_ungrouped) {
		return lifted_filters.empty();
	}

	ExprIdentityMap<size_t> group_indexes;
	for (size_t i = 0; i < aggregate.groups.size(); ++i) {
		group_indexes.emplace(aggregate.groups[i].get(), i);
	}

	auto materialize_group = [&](std::unique_ptr<Expression> inner_expr) -> std::unique_ptr<Expression> {
		auto it = group_indexes.find(inner_expr.get());
		size_t group_index;
		std::string output_name;
		if (it != group_indexes.end()) {
			group_index = it->second;
			output_name = group_index < aggregate.group_names.size()
				? aggregate.group_names[group_index]
				: DerivedDecorrelatedOutputName(inner_expr.get(), group_index);
		} else {
			group_index = aggregate.groups.size();
			output_name = DerivedDecorrelatedOutputName(inner_expr.get(), group_index);
			const Expression *key = inner_expr.get();
			aggregate.groups.push_back(std::move(inner_expr));
			aggregate.group_names.push_back(output_name);
			group_indexes.emplace(key, group_index);
		}
		const auto expr_type = group_index < aggregate.groups.size() && aggregate.groups[group_index]
			? aggregate.groups[group_index]->return_type
			: core::LogicalType::Invalid();
		return std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{aggregate.group_index, ProjectionIndex{group_index}},
			"agg",
			output_name,
			expr_type);
	};

	std::vector<std::unique_ptr<Expression>> rewritten_filters;
	for (auto &expression : lifted_filters) {
		std::unique_ptr<Expression> inner_expr;
		std::unique_ptr<Expression> outer_expr;
		if (ExtractDecorrelatedEquality(expression.get(), allowed_tables, inner_expr, outer_expr)) {
			auto equality = MakeBoundComparison("=", materialize_group(std::move(inner_expr)), std::move(outer_expr));
			rewritten_filters.push_back(std::move(equality));
			continue;
		}
		if (originally_ungrouped ||
			ExpressionReferencesAnyAllowedTable(expression.get(), allowed_tables)) {
			aggregate.groups.resize(initial_group_count);
			aggregate.group_names.resize(initial_name_count);
			return false;
		}
		rewritten_filters.push_back(std::move(expression));
	}
	lifted_filters = std::move(rewritten_filters);
	return true;
}

bool
AddCorrelatedKeysToDistinct(LogicalDistinct &distinct,
							const std::set<size_t> &allowed_tables,
							const std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	const size_t initial_expr_count = distinct.expressions.size();

	ExprIdentitySet distinct_exprs;
	for (const auto &expression : distinct.expressions) {
		distinct_exprs.insert(expression.get());
	}

	for (const auto &expression : lifted_filters) {
		std::unique_ptr<Expression> inner_expr;
		std::unique_ptr<Expression> outer_expr;
		if (ExtractDecorrelatedEquality(expression.get(), allowed_tables, inner_expr, outer_expr)) {
			if (distinct_exprs.find(inner_expr.get()) == distinct_exprs.end()) {
				const Expression *key = inner_expr.get();
				distinct.expressions.push_back(std::move(inner_expr));
				distinct_exprs.insert(key);
			}
			continue;
		}
		if (ExpressionReferencesAnyAllowedTable(expression.get(), allowed_tables)) {
			distinct.expressions.resize(initial_expr_count);
			return false;
		}
	}
	return true;
}

}  // namespace yaap
