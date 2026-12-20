#include "optimizer/analysis/logical_properties.hpp"

#include "optimizer/analysis/expression_properties.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>

namespace yaap {

namespace {

const BoundConstantExpression *
UnwrapLimitConstExpr(const Expression *expr) noexcept
{
	const auto *inner = core::UnwrapLimitCoercionExpr(expr);
	if (inner != nullptr && inner->type == ExpressionType::BOUND_CONSTANT)
		return static_cast<const BoundConstantExpression *>(inner);
	return UnwrapConstantExpr(expr);
}

bool
IsNullNonParamLimitExpr(const Expression *expr) noexcept
{
	if (expr == nullptr)
		return true;
	const auto *c = UnwrapLimitConstExpr(expr);
	return c != nullptr && c->IsNull();
}

bool
TryParseNonParamLimitUInt64(const Expression *expr, uint64_t &out) noexcept
{
	if (expr == nullptr)
		return false;
	const auto *c = UnwrapLimitConstExpr(expr);
	if (c == nullptr || c->IsNull())
		return false;
	if (core::TryParseLimitConstantUInt64(expr, out))
		return true;
	if (c->val.HasInt64())
	{
		const int64_t v = c->val.GetInt64();
		if (v < 0)
			return false;
		out = static_cast<uint64_t>(v);
		return true;
	}
	return core::TryParseLimitUInt64Text(c->Text(), out);
}

size_t
SaturatingAdd(size_t a, size_t b) noexcept
{
	return (a > SIZE_MAX - b) ? SIZE_MAX : (a + b);
}

size_t
SaturatingMul(size_t a, size_t b) noexcept
{
	if (a == 0 || b == 0)
		return 0;
	return (a > SIZE_MAX / b) ? SIZE_MAX : (a * b);
}

}  // namespace

bool
WindowClausesMayThrow(const LogicalWindow &window) noexcept
{
	for (const auto &p : window.partitions)
	{
		if (!IsGuaranteedNonThrowingOptimizerExpr(p.get()))
			return true;
	}
	for (const auto &o : window.orders)
	{
		if (!IsGuaranteedNonThrowingOptimizerExpr(o.expression.get()))
			return true;
	}
	return false;
}

bool
WindowHasRangeOffset(const WindowExprNode &we) noexcept
{
	return (we.frame_mode == WindowFrameMode::RANGE) &&
		   (we.frame_start == WindowFrameBound::OFFSET_PRECEDING ||
			we.frame_start == WindowFrameBound::OFFSET_FOLLOWING ||
			we.frame_end == WindowFrameBound::OFFSET_PRECEDING ||
			we.frame_end == WindowFrameBound::OFFSET_FOLLOWING);
}

bool
WindowExprMayThrow(const WindowExprNode &we) noexcept
{
	const bool kind_safe =
		we.kind == WindowFunctionKind::ROW_NUMBER ||
		we.kind == WindowFunctionKind::RANK ||
		we.kind == WindowFunctionKind::DENSE_RANK ||
		we.kind == WindowFunctionKind::PERCENT_RANK ||
		we.kind == WindowFunctionKind::CUME_DIST ||
		we.kind == WindowFunctionKind::COUNT ||
		we.kind == WindowFunctionKind::COUNT_STAR ||
		we.kind == WindowFunctionKind::MIN ||
		we.kind == WindowFunctionKind::MAX ||
		we.kind == WindowFunctionKind::FIRST_VALUE ||
		we.kind == WindowFunctionKind::LAST_VALUE ||
		we.kind == WindowFunctionKind::LAG ||
		we.kind == WindowFunctionKind::LEAD;
	if (!kind_safe || WindowHasRangeOffset(we) ||
		!IsGuaranteedNonThrowingOptimizerExpr(we.filter_expr.get()))
	{
		return true;
	}
	for (const auto &a : we.args)
	{
		if (!IsGuaranteedNonThrowingOptimizerExpr(a.get()))
			return true;
	}
	return false;
}

bool
LogicalWindowTargetlistMayThrow(const LogicalProjection &proj,
								const LogicalWindow &win) noexcept
{
	for (const auto &pe : proj.expressions)
	{
		if (ExprMayThrow(pe.get()))
			return true;
	}
	if (WindowClausesMayThrow(win))
		return true;
	for (const auto &we : win.window_exprs)
	{
		if (WindowExprMayThrow(we))
			return true;
	}
	return false;
}

bool
ProjectionExprRefsThrowingWindow(const Expression *expr, const LogicalOperator *child)
{
	if (!expr || !child)
		return false;
	const LogicalOperator *cur = child;
	while (cur != nullptr &&
		   (cur->type == LogicalOperatorType::LOGICAL_FILTER ||
			cur->type == LogicalOperatorType::LOGICAL_ORDER ||
			cur->type == LogicalOperatorType::LOGICAL_LIMIT ||
			cur->type == LogicalOperatorType::LOGICAL_DISTINCT) &&
		   cur->children.size() == 1 && cur->children[0])
	{
		cur = cur->children[0].get();
	}
	if (!cur || cur->type != LogicalOperatorType::LOGICAL_WINDOW)
		return false;
	const auto &win = static_cast<const LogicalWindow &>(*cur);
	std::set<BindingKey> refs;
	CollectExpressionBindings(expr, refs);
	const bool clauses_may_throw = WindowClausesMayThrow(win);
	for (const auto &rk : refs)
	{
		if (rk.first == win.table_index.index && rk.second < win.window_exprs.size())
		{
			if (clauses_may_throw || WindowExprMayThrow(win.window_exprs[rk.second]))
				return true;
		}
	}
	return false;
}

bool
OperatorLocalConditionMayThrow(const LogicalOperator *op) noexcept
{
	if (!op)
		return false;
	if (op->type == LogicalOperatorType::LOGICAL_FILTER)
	{
		for (const auto &e : static_cast<const LogicalFilter *>(op)->expressions)
		{
			if (e && !IsGuaranteedNonThrowingOptimizerExpr(e.get()))
				return true;
		}
		return false;
	}
	if (op->type == LogicalOperatorType::LOGICAL_LIMIT)
	{
		const auto *lim = static_cast<const LogicalLimit *>(op);
		return (lim->limit_count && !IsGuaranteedNonThrowingOptimizerExpr(lim->limit_count.get())) ||
			   (lim->limit_offset && !IsGuaranteedNonThrowingOptimizerExpr(lim->limit_offset.get()));
	}
	if (op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		for (const auto &c : static_cast<const LogicalComparisonJoin *>(op)->conditions)
		{
			if (c && !IsGuaranteedNonThrowingOptimizerExpr(c.get()))
				return true;
		}
		return false;
	}
	return false;
}

bool
ChildAncestorMayThrow(const LogicalOperator *op,
					  size_t child_idx,
					  bool base_anc_throwing) noexcept
{
	if (base_anc_throwing)
		return true;
	if (!op || op->children.size() != 2 || !op->children[0] || !op->children[1])
		return false;
	if (op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		const auto *j = static_cast<const LogicalComparisonJoin *>(op);
		if (child_idx == 0)
		{
			return (j->join_type == JOIN_INNER || j->join_type == JOIN_RIGHT) &&
				   !j->dependent &&
				   !IsSubplanGuaranteedNonThrowing(op->children[1].get(), true);
		}
		if (child_idx == 1)
			return !IsSubplanGuaranteedNonThrowing(op->children[0].get(), true);
		return false;
	}
	if (op->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
	{
		const size_t other = (child_idx == 0) ? 1 : 0;
		return !IsSubplanGuaranteedNonThrowing(op->children[other].get(), true);
	}
	return false;
}

bool
ShouldHoldRuntimeFoldedThrowingFilter(const Expression *expr,
									  bool sibling_may_gate,
									  bool strict_non_throwing) noexcept
{
	if (!sibling_may_gate || !expr)
		return false;
	const bool may_throw = strict_non_throwing
		? !IsGuaranteedNonThrowingOptimizerExpr(expr)
		: ExprMayThrow(expr);
	return may_throw && ExprHasNonNotNullRuntimeDerivedConst(expr);
}

bool
IsUncorrelatedSingleJoinLink(const LogicalOperator *op) noexcept
{
	if (!op || op->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		op->children.size() != 2 || !op->children[0] || !op->children[1])
	{
		return false;
	}
	const auto *sj = static_cast<const LogicalComparisonJoin *>(op);
	return sj->join_type == JOIN_SINGLE &&
		   !sj->dependent &&
		   !sj->has_mark_index &&
		   sj->conditions.empty() &&
		   !SubtreeContainsDelimGet(sj->children[1].get());
}

bool
IsSubplanProvablyAtMostOneRow(const LogicalOperator *op)
{
	while (op != nullptr)
	{
		switch (op->type)
		{
			case LogicalOperatorType::LOGICAL_PROJECTION:
			case LogicalOperatorType::LOGICAL_FILTER:
			case LogicalOperatorType::LOGICAL_ORDER:
			case LogicalOperatorType::LOGICAL_WINDOW:
				if (op->children.size() != 1 || op->children[0] == nullptr)
					return false;
				op = op->children[0].get();
				continue;
			case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
				if (op->children.size() != 2 || op->children[1] == nullptr)
					return false;
				op = op->children[1].get();
				continue;
			case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
				if (op->children.size() != 3 || op->children[2] == nullptr)
					return false;
				op = op->children[2].get();
				continue;
			case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
				return static_cast<const LogicalAggregate *>(op)->groups.empty();
			case LogicalOperatorType::LOGICAL_DUMMY:
				return true;
			case LogicalOperatorType::LOGICAL_VALUES:
				return static_cast<const LogicalValues *>(op)->rows.size() <= 1;
			case LogicalOperatorType::LOGICAL_LIMIT: {
				const auto *lim = static_cast<const LogicalLimit *>(op);
				uint64_t lv = 0;
				if (lim->limit_count &&
					TryParseNonParamLimitUInt64(lim->limit_count.get(), lv) &&
					(lv == 0 || (!lim->limit_with_ties && lv <= 1)))
				{
					return true;
				}
				if (op->children.size() != 1 || op->children[0] == nullptr)
					return false;
				op = op->children[0].get();
				continue;
			}
			default:
				return false;
		}
	}
	return false;
}

bool
IsSubtreeStaticallyEmpty(const LogicalOperator *op, bool check_contradictory_conjuncts)
{
	if (op == nullptr)
		return false;

	auto exprs_statically_false = [&](const std::vector<std::unique_ptr<Expression>> &exprs) {
		if (check_contradictory_conjuncts)
			return HasContradictoryConjuncts(exprs);
		for (const auto &e : exprs)
		{
			if (IsConstFalseOrNullFilterExpr(e.get()))
				return true;
		}
		return false;
	};

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_FILTER: {
			const auto *f = static_cast<const LogicalFilter *>(op);
			if (exprs_statically_false(f->expressions))
				return true;
			return !f->children.empty() &&
				   IsSubtreeStaticallyEmpty(f->children[0].get(), check_contradictory_conjuncts);
		}
		case LogicalOperatorType::LOGICAL_GET: {
			const auto *get = static_cast<const LogicalGet *>(op);
			return exprs_statically_false(get->filters);
		}
		case LogicalOperatorType::LOGICAL_VALUES:
			return static_cast<const LogicalValues *>(op)->rows.empty();
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(op);
			uint64_t cnt = 1;
			if (TryParseNonParamLimitUInt64(lim->limit_count.get(), cnt) && cnt == 0)
				return true;
			return !lim->children.empty() &&
				   IsSubtreeStaticallyEmpty(lim->children[0].get(), check_contradictory_conjuncts);
		}
		case LogicalOperatorType::LOGICAL_PROJECTION:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_DISTINCT:
		case LogicalOperatorType::LOGICAL_WINDOW:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			return !op->children.empty() &&
				   IsSubtreeStaticallyEmpty(op->children[0].get(), check_contradictory_conjuncts);
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			return op->children.size() == 2 &&
				   (IsSubtreeStaticallyEmpty(op->children[0].get(), check_contradictory_conjuncts) ||
					IsSubtreeStaticallyEmpty(op->children[1].get(), check_contradictory_conjuncts));
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto *j = static_cast<const LogicalComparisonJoin *>(op);
			if (j->children.size() != 2)
				return false;
			if (check_contradictory_conjuncts &&
				j->join_type == JOIN_INNER &&
				HasContradictoryConjuncts(j->conditions))
			{
				return true;
			}
			const bool l_empty =
				IsSubtreeStaticallyEmpty(j->children[0].get(), check_contradictory_conjuncts);
			const bool r_empty =
				IsSubtreeStaticallyEmpty(j->children[1].get(), check_contradictory_conjuncts);
			if (j->join_type == JOIN_INNER || j->join_type == JOIN_SEMI)
				return l_empty || r_empty;
			if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
				j->join_type == JOIN_MARK || j->join_type == JOIN_SINGLE)
			{
				return l_empty;
			}
			if (j->join_type == JOIN_RIGHT)
				return r_empty;
			if (j->join_type == JOIN_FULL)
				return l_empty && r_empty;
			return false;
		}
		default:
			return false;
	}
}

bool
IsSubtreePullUpEmpty(const LogicalOperator *op, bool plan_time_only)
{
	if (!op)
		return false;

	auto exprs_false = [&](const std::vector<std::unique_ptr<Expression>> &exprs) {
		return plan_time_only ? ExprListHasConstFalseOrNull(exprs)
							  : HasContradictoryConjuncts(exprs);
	};

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_LIMIT:
		case LogicalOperatorType::LOGICAL_WINDOW:
		case LogicalOperatorType::LOGICAL_DISTINCT:
			return false;
		case LogicalOperatorType::LOGICAL_FILTER: {
			const auto *f = static_cast<const LogicalFilter *>(op);
			if (exprs_false(f->expressions))
				return true;
			return !f->children.empty() &&
				   IsSubtreePullUpEmpty(f->children[0].get(), plan_time_only);
		}
		case LogicalOperatorType::LOGICAL_GET:
			return exprs_false(static_cast<const LogicalGet *>(op)->filters);
		case LogicalOperatorType::LOGICAL_VALUES:
			return static_cast<const LogicalValues *>(op)->rows.empty();
		case LogicalOperatorType::LOGICAL_PROJECTION:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			return !op->children.empty() &&
				   IsSubtreePullUpEmpty(op->children[0].get(), plan_time_only);
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			return op->children.size() == 2 &&
				   (IsSubtreePullUpEmpty(op->children[0].get(), plan_time_only) ||
					IsSubtreePullUpEmpty(op->children[1].get(), plan_time_only));
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto *j = static_cast<const LogicalComparisonJoin *>(op);
			if (j->children.size() != 2)
				return false;
			if (j->join_type == JOIN_INNER && exprs_false(j->conditions))
				return true;
			const bool l_empty = IsSubtreePullUpEmpty(j->children[0].get(), plan_time_only);
			const bool r_empty = IsSubtreePullUpEmpty(j->children[1].get(), plan_time_only);
			if (j->join_type == JOIN_INNER || j->join_type == JOIN_SEMI)
				return l_empty || r_empty;
			if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
				j->join_type == JOIN_MARK || j->join_type == JOIN_SINGLE)
			{
				return l_empty;
			}
			if (j->join_type == JOIN_RIGHT)
				return r_empty;
			if (j->join_type == JOIN_FULL)
				return l_empty && r_empty;
			return false;
		}
		default:
			return false;
	}
}

bool
SubtreeBlocksSubqueryPullup(const LogicalOperator *sub) noexcept
{
	while (sub != nullptr)
	{
		switch (sub->type)
		{
			case LogicalOperatorType::LOGICAL_LIMIT:
			case LogicalOperatorType::LOGICAL_WINDOW:
			case LogicalOperatorType::LOGICAL_DISTINCT:
			case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
			case LogicalOperatorType::LOGICAL_SET_OPERATION:
			case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			case LogicalOperatorType::LOGICAL_VALUES:
			case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
				return true;
			case LogicalOperatorType::LOGICAL_PROJECTION:
			case LogicalOperatorType::LOGICAL_FILTER:
			case LogicalOperatorType::LOGICAL_ORDER:
				if (sub->children.size() == 1 && sub->children[0] != nullptr)
				{
					sub = sub->children[0].get();
					continue;
				}
				return false;
			default:
				return false;
		}
	}
	return false;
}

bool
IsOnetimeGateOperator(const LogicalOperator *op) noexcept
{
	return op != nullptr &&
		   op->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		   static_cast<const LogicalProjection *>(op)->is_onetime_gate;
}

bool
IsDummyRootedGateSubtree(const LogicalOperator *op, bool include_row_gates_and_joins) noexcept
{
	if (!op)
		return false;
	if (IsOnetimeGateOperator(op))
		return true;
	const LogicalOperator *cur = op;
	while (cur != nullptr)
	{
		switch (cur->type)
		{
			case LogicalOperatorType::LOGICAL_DUMMY:
				return true;
			case LogicalOperatorType::LOGICAL_FILTER:
			case LogicalOperatorType::LOGICAL_PROJECTION:
				if (cur->children.size() != 1 || !cur->children[0])
					return false;
				cur = cur->children[0].get();
				continue;
			case LogicalOperatorType::LOGICAL_LIMIT:
			case LogicalOperatorType::LOGICAL_ORDER:
			case LogicalOperatorType::LOGICAL_DISTINCT:
			case LogicalOperatorType::LOGICAL_WINDOW:
			case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
				if (!include_row_gates_and_joins || cur->children.size() != 1 || !cur->children[0])
					return false;
				cur = cur->children[0].get();
				continue;
			case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
				if (!include_row_gates_and_joins ||
					static_cast<const LogicalAggregate *>(cur)->groups.empty() ||
					cur->children.size() != 1 || !cur->children[0])
				{
					return false;
				}
				cur = cur->children[0].get();
				continue;
			case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
				if (!include_row_gates_and_joins || cur->children.size() != 2)
					return false;
				return IsDummyRootedGateSubtree(cur->children[0].get(), true) ||
					   IsDummyRootedGateSubtree(cur->children[1].get(), true);
			case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
			case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
			case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
				const auto *j = static_cast<const LogicalComparisonJoin *>(cur);
				if (cur->children.size() != 2)
					return false;
				if ((j->join_type == JOIN_SINGLE || j->join_type == JOIN_SEMI ||
					 j->join_type == JOIN_ANTI || j->join_type == JOIN_MARK) &&
					cur->children[0])
				{
					if (include_row_gates_and_joins && j->join_type == JOIN_SEMI)
					{
						return IsDummyRootedGateSubtree(cur->children[0].get(), true) ||
							   IsDummyRootedGateSubtree(cur->children[1].get(), true);
					}
					cur = cur->children[0].get();
					continue;
				}
				if (include_row_gates_and_joins)
				{
					if (j->join_type == JOIN_INNER)
					{
						return IsDummyRootedGateSubtree(cur->children[0].get(), true) ||
							   IsDummyRootedGateSubtree(cur->children[1].get(), true);
					}
					if (j->join_type == JOIN_LEFT)
						return IsDummyRootedGateSubtree(cur->children[0].get(), true);
					if (j->join_type == JOIN_RIGHT)
						return IsDummyRootedGateSubtree(cur->children[1].get(), true);
				}
				return false;
			}
			default:
				return false;
		}
	}
	return false;
}

bool
IsSubplanGuaranteedNonThrowing(const LogicalOperator *op,
							   bool allow_single_join_if_at_most_one,
							   bool allow_setop_and_cte)
{
	if (op == nullptr)
		return true;

	auto all_safe = [](const std::vector<std::unique_ptr<Expression>> &exprs) {
		for (const auto &e : exprs)
		{
			if (!IsGuaranteedNonThrowingOptimizerExpr(e.get()))
				return false;
		}
		return true;
	};

	auto non_neg_limit_arg = [](const Expression *e) {
		if (IsNullNonParamLimitExpr(e))
			return true;
		uint64_t parsed = 0;
		return TryParseNonParamLimitUInt64(e, parsed);
	};

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_GET:
			if (!all_safe(static_cast<const LogicalGet *>(op)->filters))
				return false;
			break;
		case LogicalOperatorType::LOGICAL_FILTER:
			if (!all_safe(static_cast<const LogicalFilter *>(op)->expressions))
				return false;
			break;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			if (!all_safe(static_cast<const LogicalProjection *>(op)->expressions))
				return false;
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *agg = static_cast<const LogicalAggregate *>(op);
			if (!all_safe(agg->groups) || !all_safe(agg->expressions))
				return false;
			break;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT:
			if (!all_safe(static_cast<const LogicalDistinct *>(op)->expressions))
				return false;
			break;
		case LogicalOperatorType::LOGICAL_ORDER:
			for (const auto &o : static_cast<const LogicalOrder *>(op)->orders)
			{
				if (!IsGuaranteedNonThrowingOptimizerExpr(o.expression.get()))
					return false;
			}
			break;
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto &win = static_cast<const LogicalWindow &>(*op);
			if (WindowClausesMayThrow(win))
				return false;
			for (const auto &we : win.window_exprs)
			{
				if (WindowExprMayThrow(we))
					return false;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(op);
			if (!IsGuaranteedNonThrowingOptimizerExpr(lim->limit_count.get()) ||
				!IsGuaranteedNonThrowingOptimizerExpr(lim->limit_offset.get()) ||
				!non_neg_limit_arg(lim->limit_count.get()) ||
				!non_neg_limit_arg(lim->limit_offset.get()))
			{
				return false;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_VALUES:
			for (const auto &row : static_cast<const LogicalValues *>(op)->rows)
			{
				if (!all_safe(row))
					return false;
			}
			break;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto *j = static_cast<const LogicalComparisonJoin *>(op);
			if (!all_safe(j->conditions))
				return false;
			if (j->join_type == JOIN_SINGLE)
			{
				if (!allow_single_join_if_at_most_one ||
					op->children.size() != 2 ||
					!(IsSubplanProvablyAtMostOneRow(op->children[1].get()) ||
					  IsSubtreeStaticallyEmpty(op->children[1].get())))
				{
					return false;
				}
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_DUMMY:
		case LogicalOperatorType::LOGICAL_DELIM_GET:
		case LogicalOperatorType::LOGICAL_CTE_REF:
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			break;
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			if (!allow_setop_and_cte)
				return false;
			break;
		default:
			return false;
	}

	for (const auto &ch : op->children)
	{
		if (!IsSubplanGuaranteedNonThrowing(
				ch.get(), allow_single_join_if_at_most_one, allow_setop_and_cte))
		{
			return false;
		}
	}
	return true;
}

bool
SubtreeContainsDelimGet(const LogicalOperator *op) noexcept
{
	if (op == nullptr)
		return false;
	if (op->type == LogicalOperatorType::LOGICAL_DELIM_GET)
		return true;
	for (const auto &ch : op->children)
	{
		if (SubtreeContainsDelimGet(ch.get()))
			return true;
	}
	return false;
}

bool
SubtreeContainsRecursiveCte(const LogicalOperator *op) noexcept
{
	if (op == nullptr)
		return false;
	if (op->type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE)
		return true;
	for (const auto &ch : op->children)
	{
		if (SubtreeContainsRecursiveCte(ch.get()))
			return true;
	}
	return false;
}

bool
SubtreeUsesHostAdapterFunction(const LogicalOperator *op) noexcept
{
	if (op == nullptr)
		return false;
	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_GET:
			for (const auto &e : static_cast<const LogicalGet *>(op)->filters)
				if (ExprUsesHostAdapterFunction(e.get()))
					return true;
			break;
		case LogicalOperatorType::LOGICAL_FILTER:
			for (const auto &e : static_cast<const LogicalFilter *>(op)->expressions)
				if (ExprUsesHostAdapterFunction(e.get()))
					return true;
			break;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			for (const auto &e : static_cast<const LogicalProjection *>(op)->expressions)
				if (ExprUsesHostAdapterFunction(e.get()))
					return true;
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *agg = static_cast<const LogicalAggregate *>(op);
			for (const auto &e : agg->groups)
				if (ExprUsesHostAdapterFunction(e.get()))
					return true;
			for (const auto &e : agg->expressions)
				if (ExprUsesHostAdapterFunction(e.get()))
					return true;
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER:
			for (const auto &o : static_cast<const LogicalOrder *>(op)->orders)
				if (ExprUsesHostAdapterFunction(o.expression.get()))
					return true;
			break;
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(op);
			if (ExprUsesHostAdapterFunction(lim->limit_count.get()) ||
				ExprUsesHostAdapterFunction(lim->limit_offset.get()))
			{
				return true;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			if (ExprUsesHostAdapterFunction(
					static_cast<const LogicalExpandRows *>(op)->repeat_count.get()))
			{
				return true;
			}
			break;
		case LogicalOperatorType::LOGICAL_VALUES:
			for (const auto &row : static_cast<const LogicalValues *>(op)->rows)
			{
				for (const auto &e : row)
					if (ExprUsesHostAdapterFunction(e.get()))
						return true;
			}
			break;
		case LogicalOperatorType::LOGICAL_DISTINCT:
			for (const auto &e : static_cast<const LogicalDistinct *>(op)->expressions)
				if (ExprUsesHostAdapterFunction(e.get()))
					return true;
			break;
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto *win = static_cast<const LogicalWindow *>(op);
			for (const auto &we : win->window_exprs)
			{
				for (const auto &a : we.args)
					if (ExprUsesHostAdapterFunction(a.get()))
						return true;
				if (ExprUsesHostAdapterFunction(we.filter_expr.get()))
					return true;
			}
			for (const auto &p : win->partitions)
				if (ExprUsesHostAdapterFunction(p.get()))
					return true;
			for (const auto &o : win->orders)
				if (ExprUsesHostAdapterFunction(o.expression.get()))
					return true;
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN:
			for (const auto &e : static_cast<const LogicalComparisonJoin *>(op)->conditions)
				if (ExprUsesHostAdapterFunction(e.get()))
					return true;
			break;
		default:
			break;
	}
	for (const auto &ch : op->children)
	{
		if (SubtreeUsesHostAdapterFunction(ch.get()))
			return true;
	}
	return false;
}

void
CollectKnownOutputConstants(
	const LogicalOperator *op,
	std::map<BindingKey, const BoundConstantExpression *> &out)
{
	if (!op)
		return;

	auto scan_exprs = [&](const std::vector<std::unique_ptr<Expression>> &exprs) {
		std::function<void(const Expression *)> visit = [&](const Expression *e) {
			if (!e)
				return;
			if (e->type == ExpressionType::BOUND_CONJUNCTION)
			{
				const auto *conj = static_cast<const BoundConjunctionExpression *>(e);
				if (conj->conjunction_kind == ConjunctionKind::AND)
				{
					for (const auto &ch : conj->children)
						visit(ch.get());
				}
				return;
			}
			if (e->type != ExpressionType::BOUND_FUNCTION)
				return;
			const auto *fn = static_cast<const BoundFunctionExpression *>(e);
			if (fn->function_name != "=" || fn->children.size() != 2)
				return;
			const BoundColumnRefExpression *col = nullptr;
			const BoundConstantExpression *con = nullptr;
			if (fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF)
			{
				col = static_cast<const BoundColumnRefExpression *>(fn->children[0].get());
				con = UnwrapConstantExpr(fn->children[1].get());
			}
			else if (fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF)
			{
				col = static_cast<const BoundColumnRefExpression *>(fn->children[1].get());
				con = UnwrapConstantExpr(fn->children[0].get());
			}
			if (col && con && !con->IsNull())
				out[ToBindingKey(col->binding)] = con;
		};
		for (const auto &expr : exprs)
			visit(expr.get());
	};

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_GET:
			scan_exprs(static_cast<const LogicalGet *>(op)->filters);
			return;
		case LogicalOperatorType::LOGICAL_FILTER: {
			const auto *f = static_cast<const LogicalFilter *>(op);
			if (!f->children.empty())
				CollectKnownOutputConstants(f->children[0].get(), out);
			scan_exprs(f->expressions);
			return;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			const auto *proj = static_cast<const LogicalProjection *>(op);
			if (!proj->children.empty())
				CollectKnownOutputConstants(proj->children[0].get(), out);
			for (size_t i = 0; i < proj->expressions.size(); ++i)
			{
				const Expression *pe = proj->expressions[i].get();
				if (!pe)
					continue;
				if (pe->type == ExpressionType::BOUND_CONSTANT)
				{
					const auto *con = static_cast<const BoundConstantExpression *>(pe);
					if (!con->IsNull())
						out[{proj->table_index.index, i}] = con;
				}
				else if (pe->type == ExpressionType::BOUND_COLUMN_REF)
				{
					const auto *ref = static_cast<const BoundColumnRefExpression *>(pe);
					auto it = out.find(ToBindingKey(ref->binding));
					if (it != out.end())
						out[{proj->table_index.index, i}] = it->second;
				}
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *agg = static_cast<const LogicalAggregate *>(op);
			if (!agg->children.empty())
				CollectKnownOutputConstants(agg->children[0].get(), out);
			for (size_t i = 0; i < agg->groups.size(); ++i)
			{
				const Expression *ge = agg->groups[i].get();
				if (ge && ge->type == ExpressionType::BOUND_COLUMN_REF)
				{
					const auto *ref = static_cast<const BoundColumnRefExpression *>(ge);
					auto it = out.find(ToBindingKey(ref->binding));
					if (it != out.end())
						out[{agg->group_index.index, i}] = it->second;
				}
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto *j = static_cast<const LogicalComparisonJoin *>(op);
			if (j->children.size() == 2)
			{
				if (j->join_type == JOIN_INNER)
				{
					CollectKnownOutputConstants(j->children[0].get(), out);
					CollectKnownOutputConstants(j->children[1].get(), out);
				}
				else if (j->join_type == JOIN_RIGHT)
				{
					CollectKnownOutputConstants(j->children[1].get(), out);
				}
				else if (j->join_type != JOIN_FULL)
				{
					CollectKnownOutputConstants(j->children[0].get(), out);
				}
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			for (const auto &ch : op->children)
				CollectKnownOutputConstants(ch.get(), out);
			return;
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_DISTINCT:
		case LogicalOperatorType::LOGICAL_LIMIT:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
		case LogicalOperatorType::LOGICAL_WINDOW:
			if (!op->children.empty())
				CollectKnownOutputConstants(op->children[0].get(), out);
			return;
		default:
			return;
	}
}

CardinalityBounds
DeriveCardinalityBounds(const LogicalOperator *op)
{
	CardinalityBounds bounds;
	if (op == nullptr)
	{
		bounds.has_upper_bound = true;
		bounds.max_rows = 0;
		return bounds;
	}
	if (IsSubtreeStaticallyEmpty(op, /*check_contradictory_conjuncts=*/true))
	{
		bounds.min_rows = 0;
		bounds.has_upper_bound = true;
		bounds.max_rows = 0;
		return bounds;
	}

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_DUMMY:
			bounds.min_rows = 1;
			bounds.has_upper_bound = true;
			bounds.max_rows = 1;
			return bounds;
		case LogicalOperatorType::LOGICAL_VALUES: {
			const size_t n = static_cast<const LogicalValues *>(op)->rows.size();
			bounds.min_rows = n;
			bounds.has_upper_bound = true;
			bounds.max_rows = n;
			return bounds;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *agg = static_cast<const LogicalAggregate *>(op);
			if (agg->groups.empty())
			{
				bounds.min_rows = 1;
				bounds.has_upper_bound = true;
				bounds.max_rows = 1;
				return bounds;
			}
			if (op->children.size() == 1 && op->children[0] != nullptr)
			{
				const CardinalityBounds child = DeriveCardinalityBounds(op->children[0].get());
				bounds.min_rows = (child.min_rows >= 1) ? 1 : 0;
				if (child.has_upper_bound)
				{
					bounds.has_upper_bound = true;
					bounds.max_rows = child.max_rows;
				}
			}
			return bounds;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION:
		case LogicalOperatorType::LOGICAL_ORDER:
			if (op->children.size() == 1 && op->children[0] != nullptr)
				return DeriveCardinalityBounds(op->children[0].get());
			return bounds;
		case LogicalOperatorType::LOGICAL_WINDOW: {
			if (op->children.size() == 1 && op->children[0] != nullptr)
			{
				const CardinalityBounds child = DeriveCardinalityBounds(op->children[0].get());
				const auto *win = static_cast<const LogicalWindow *>(op);
				bounds.min_rows = (win->rank_limit == 0) ? child.min_rows : 0;
				if (child.has_upper_bound)
				{
					bounds.has_upper_bound = true;
					bounds.max_rows = child.max_rows;
				}
			}
			return bounds;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			if (op->children.size() == 1 && op->children[0] != nullptr)
			{
				const CardinalityBounds child = DeriveCardinalityBounds(op->children[0].get());
				if (child.has_upper_bound)
				{
					bounds.has_upper_bound = true;
					bounds.max_rows = child.max_rows;
				}
			}
			return bounds;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			if (op->children.size() == 1 && op->children[0] != nullptr)
			{
				const CardinalityBounds child = DeriveCardinalityBounds(op->children[0].get());
				bounds.min_rows = (child.min_rows >= 1) ? 1 : 0;
				if (child.has_upper_bound)
				{
					bounds.has_upper_bound = true;
					bounds.max_rows = child.max_rows;
				}
			}
			return bounds;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(op);
			const CardinalityBounds child =
				(op->children.size() == 1 && op->children[0] != nullptr)
					? DeriveCardinalityBounds(op->children[0].get())
					: CardinalityBounds{};

			bool has_const_off = false;
			size_t off = 0;
			uint64_t parsed_off = 0;
			if (IsNullNonParamLimitExpr(lim->limit_offset.get()))
			{
				has_const_off = true;
				off = 0;
			}
			else if (TryParseNonParamLimitUInt64(lim->limit_offset.get(), parsed_off))
			{
				has_const_off = true;
				off = static_cast<size_t>(parsed_off);
			}

			const size_t after_off_min =
				has_const_off ? ((child.min_rows > off) ? (child.min_rows - off) : 0) : 0;
			const size_t after_off_max = child.has_upper_bound
				? (has_const_off ? ((child.max_rows > off) ? (child.max_rows - off) : 0)
								 : child.max_rows)
				: 0;

			if (IsNullNonParamLimitExpr(lim->limit_count.get()))
			{
				bounds.min_rows = after_off_min;
				if (child.has_upper_bound)
				{
					bounds.has_upper_bound = true;
					bounds.max_rows = after_off_max;
				}
				return bounds;
			}

			uint64_t parsed_cnt = 0;
			if (TryParseNonParamLimitUInt64(lim->limit_count.get(), parsed_cnt))
			{
				const size_t k = static_cast<size_t>(parsed_cnt);
				bounds.min_rows = std::min(k, after_off_min);
				if (!lim->limit_with_ties || k == 0)
				{
					bounds.has_upper_bound = true;
					bounds.max_rows = child.has_upper_bound ? std::min(k, after_off_max) : k;
				}
				else if (child.has_upper_bound)
				{
					bounds.has_upper_bound = true;
					bounds.max_rows = after_off_max;
				}
				return bounds;
			}

			if (child.has_upper_bound)
			{
				bounds.has_upper_bound = true;
				bounds.max_rows = after_off_max;
			}
			return bounds;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			if (op->children.size() == 2 && op->children[1] != nullptr)
				return DeriveCardinalityBounds(op->children[1].get());
			return bounds;
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			if (op->children.size() == 3 && op->children[2] != nullptr)
				return DeriveCardinalityBounds(op->children[2].get());
			return bounds;
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
			if (op->children.size() == 2 && op->children[0] != nullptr &&
				op->children[1] != nullptr)
			{
				const CardinalityBounds l = DeriveCardinalityBounds(op->children[0].get());
				const CardinalityBounds r = DeriveCardinalityBounds(op->children[1].get());
				bounds.min_rows = SaturatingMul(l.min_rows, r.min_rows);
				if ((l.has_upper_bound && l.max_rows == 0) ||
					(r.has_upper_bound && r.max_rows == 0))
				{
					bounds.has_upper_bound = true;
					bounds.max_rows = 0;
				}
				else if (l.has_upper_bound && r.has_upper_bound &&
						 l.max_rows <= SIZE_MAX / std::max<size_t>(1, r.max_rows))
				{
					bounds.has_upper_bound = true;
					bounds.max_rows = l.max_rows * r.max_rows;
				}
			}
			return bounds;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto *j = static_cast<const LogicalComparisonJoin *>(op);
			if (j->dependent || op->children.size() != 2 ||
				op->children[0] == nullptr || op->children[1] == nullptr)
			{
				return bounds;
			}
			const CardinalityBounds l = DeriveCardinalityBounds(op->children[0].get());
			const CardinalityBounds r = DeriveCardinalityBounds(op->children[1].get());
			if (j->join_type == JOIN_MARK || j->join_type == JOIN_SINGLE)
				return l;
			if (j->join_type == JOIN_SEMI)
			{
				if (l.has_upper_bound)
				{
					bounds.has_upper_bound = true;
					bounds.max_rows = l.max_rows;
				}
				return bounds;
			}
			if (j->join_type == JOIN_ANTI)
			{
				if (r.IsStaticallyEmpty())
					return l;
				if (l.has_upper_bound)
				{
					bounds.has_upper_bound = true;
					bounds.max_rows = l.max_rows;
				}
				return bounds;
			}
			if (j->join_type == JOIN_LEFT)
			{
				bounds.min_rows = l.min_rows;
				if (l.has_upper_bound && r.has_upper_bound)
				{
					const size_t factor = std::max<size_t>(1, r.max_rows);
					if (l.max_rows <= SIZE_MAX / factor)
					{
						bounds.has_upper_bound = true;
						bounds.max_rows = l.max_rows * factor;
					}
				}
				return bounds;
			}
			if (j->join_type == JOIN_RIGHT)
			{
				bounds.min_rows = r.min_rows;
				if (l.has_upper_bound && r.has_upper_bound)
				{
					const size_t factor = std::max<size_t>(1, l.max_rows);
					if (r.max_rows <= SIZE_MAX / factor)
					{
						bounds.has_upper_bound = true;
						bounds.max_rows = r.max_rows * factor;
					}
				}
				return bounds;
			}
			if (j->join_type == JOIN_INNER)
			{
				if (l.has_upper_bound && r.has_upper_bound &&
					l.max_rows <= SIZE_MAX / std::max<size_t>(1, r.max_rows))
				{
					bounds.has_upper_bound = true;
					bounds.max_rows = l.max_rows * r.max_rows;
				}
				return bounds;
			}
			return bounds;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION: {
			if (op->children.size() == 2 && op->children[0] != nullptr &&
				op->children[1] != nullptr)
			{
				const auto *setop = static_cast<const LogicalSetOperation *>(op);
				if (setop->setop_type == SetOperationType::UNION)
				{
					const CardinalityBounds l = DeriveCardinalityBounds(op->children[0].get());
					const CardinalityBounds r = DeriveCardinalityBounds(op->children[1].get());
					bounds.min_rows = setop->all
						? SaturatingAdd(l.min_rows, r.min_rows)
						: ((l.min_rows >= 1 || r.min_rows >= 1) ? 1 : 0);
					if (l.has_upper_bound && r.has_upper_bound &&
						l.max_rows <= SIZE_MAX - r.max_rows)
					{
						bounds.has_upper_bound = true;
						bounds.max_rows = l.max_rows + r.max_rows;
					}
				}
			}
			return bounds;
		}
		default:
			break;
	}

	if (IsSubplanProvablyAtMostOneRow(op))
	{
		bounds.has_upper_bound = true;
		bounds.max_rows = 1;
	}
	return bounds;
}

LogicalProperties
AnalyzeLogicalProperties(const LogicalOperator *op)
{
	LogicalProperties props;
	if (op == nullptr)
	{
		props.cardinality_bounds.has_upper_bound = true;
		props.cardinality_bounds.max_rows = 0;
		props.may_throw = false;
		return props;
	}
	(void) TryCollectLogicalOutputs(op, props.output_columns);
	CollectExposedOutputTables(op, props.exposed_tables);
	CollectSubtreeBindings(op, props.referenced_bindings);
	props.cardinality_bounds = DeriveCardinalityBounds(op);
	props.may_throw = !IsSubplanGuaranteedNonThrowing(
		op, /*allow_single_join_if_at_most_one=*/true, /*allow_setop_and_cte=*/false);
	props.contains_delim_get = SubtreeContainsDelimGet(op);
	props.contains_recursive_cte = SubtreeContainsRecursiveCte(op);
	return props;
}

}  // namespace yaap
