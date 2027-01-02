#include "optimizer/planner/lowering/subquery_plan_lowering.hpp"
#include "functions/aggregate_function.hpp"
#include "functions/function_registry.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

enum class SqlBoolTestKind : uint8_t {
	IS_FALSE,
	IS_NOT_FALSE,
	IS_NOT_TRUE,
};

std::unique_ptr<BoundConstantExpression>
MakeBoolConst(bool v)
{
	return std::make_unique<BoundConstantExpression>(core::Value::Boolean(v));
}

std::unique_ptr<Expression>
MakeNullCheckExpr(bool is_not_null, std::unique_ptr<Expression> child)
{
	const core::NativeKernelId kid = is_not_null
		? core::NativeKernelId::kIsNotNull
		: core::NativeKernelId::kIsNull;
	const char *fname = is_not_null ? "is_not_null" : "is_null";
	const core::LogicalType arg_lt = child ? child->return_type : core::LogicalType::Invalid();
	auto bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		kid, fname, {arg_lt}, core::LogicalType::Boolean());
	auto fn = std::make_unique<BoundFunctionExpression>(
		fname, std::move(bf), core::LogicalType::Boolean());
	fn->children.push_back(std::move(child));
	return fn;
}

std::unique_ptr<Expression>
MakeBoolIsFalseExpr(bool is_not_false, std::unique_ptr<Expression> child)
{
	const core::NativeKernelId kid = is_not_false
		? core::NativeKernelId::kIsNotFalse
		: core::NativeKernelId::kIsFalse;
	const char *fname = is_not_false ? "is_not_false" : "is_false";
	auto bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		kid, fname, {core::LogicalType::Boolean()}, core::LogicalType::Boolean());
	auto fn = std::make_unique<BoundFunctionExpression>(
		fname, std::move(bf), core::LogicalType::Boolean());
	fn->children.push_back(std::move(child));
	return fn;
}

std::unique_ptr<Expression>
MakeBoolTestExpr(SqlBoolTestKind kind, std::unique_ptr<Expression> cond)
{
	if (!cond)
		return nullptr;
	if (kind == SqlBoolTestKind::IS_NOT_TRUE)
	{
		auto c = std::make_unique<BoundCaseExpression>(core::LogicalType::Boolean());
		c->case_checks.push_back(CaseCheck{std::move(cond), MakeBoolConst(false)});
		c->else_expr = MakeBoolConst(true);
		return c;
	}
	return MakeBoolIsFalseExpr(kind == SqlBoolTestKind::IS_NOT_FALSE, std::move(cond));
}

std::unique_ptr<Expression>
MakeIsTrueGuardExpr(std::unique_ptr<Expression> cond)
{
	auto c = std::make_unique<BoundCaseExpression>(core::LogicalType::Boolean());
	c->case_checks.push_back(CaseCheck{std::move(cond), MakeBoolConst(true)});
	c->else_expr = MakeBoolConst(false);
	return c;
}

std::unique_ptr<Expression>
MakeIsNotTrueGuardExpr(std::unique_ptr<Expression> cond)
{
	auto c = std::make_unique<BoundCaseExpression>(core::LogicalType::Boolean());
	c->case_checks.push_back(CaseCheck{std::move(cond), MakeBoolConst(false)});
	c->else_expr = MakeBoolConst(true);
	return c;
}

std::unique_ptr<Expression>
ConjoinGuardExprs(const Expression *lhs, std::unique_ptr<Expression> rhs)
{
	if (!rhs)
		return lhs ? lhs->Copy() : nullptr;
	if (!lhs)
		return rhs;
	auto conj = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::AND);
	conj->return_type = core::LogicalType::Boolean();
	conj->children.push_back(lhs->Copy());
	conj->children.push_back(std::move(rhs));
	return conj;
}

bool
ExprContainsSubqueryImpl(const Expression *expr, bool include_let) noexcept
{
	if (!expr)
		return false;
	switch (expr->type)
	{
		case ExpressionType::BOUND_SUBQUERY:
			return true;
		case ExpressionType::BOUND_LET: {
			if (include_let)
				return true;
			const auto *let = static_cast<const BoundLetExpression *>(expr);
			for (const auto &b : let->bindings)
			{
				if (ExprContainsSubqueryImpl(b.get(), false))
					return true;
			}
			return ExprContainsSubqueryImpl(let->body.get(), false);
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			for (const auto &ch : fn->children)
			{
				if (ExprContainsSubqueryImpl(ch.get(), include_let))
					return true;
			}
			return ExprContainsSubqueryImpl(fn->filter_expr.get(), include_let);
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			for (const auto &ch : agg->children)
			{
				if (ExprContainsSubqueryImpl(ch.get(), include_let))
					return true;
			}
			if (ExprContainsSubqueryImpl(agg->filter_expr.get(), include_let))
				return true;
			for (const auto &ok : agg->order_by)
			{
				if (ExprContainsSubqueryImpl(ok.expr.get(), include_let))
					return true;
			}
			for (const auto &da : agg->direct_args)
			{
				if (ExprContainsSubqueryImpl(da.get(), include_let))
					return true;
			}
			return false;
		}
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(expr)->children)
			{
				if (ExprContainsSubqueryImpl(ch.get(), include_let))
					return true;
			}
			return false;
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (ExprContainsSubqueryImpl(chk.when_expr.get(), include_let) ||
					ExprContainsSubqueryImpl(chk.then_expr.get(), include_let))
				{
					return true;
				}
			}
			return ExprContainsSubqueryImpl(c->else_expr.get(), include_let);
		}
		case ExpressionType::BOUND_CAST:
			return ExprContainsSubqueryImpl(
				static_cast<const BoundCastExpression *>(expr)->child.get(), include_let);
		default:
			return false;
	}
}

bool
ExprContainsSubqueryOrLet(const Expression *expr) noexcept
{
	return ExprContainsSubqueryImpl(expr, /*include_let=*/true);
}

bool
ExprContainsRawSubquery(const Expression *expr) noexcept
{
	return ExprContainsSubqueryImpl(expr, /*include_let=*/false);
}

std::vector<ColumnBinding>
CollectAllowedColumnBindings(const Expression *expression,
							 const std::set<size_t> &allowed_tables)
{
	std::vector<ColumnBinding> all_refs;
	CollectUniqueExpressionColumnRefs(expression, all_refs);
	if (allowed_tables.empty())
		return all_refs;
	std::vector<ColumnBinding> filtered;
	filtered.reserve(all_refs.size());
	for (const auto &b : all_refs)
	{
		if (allowed_tables.count(b.table_index.index) != 0)
			filtered.push_back(b);
	}
	return filtered;
}

bool
IsGuaranteedNonThrowingExpr(const Expression *expr) noexcept
{
	return core::IsGuaranteedNonThrowingExpr(
		expr, /*allow_window_ref=*/true, /*allow_single_table_i16_sum_i64=*/false);
}

bool
IsGuaranteedNonThrowingSubplan(const LogicalOperator *op) noexcept
{
	return IsSubplanGuaranteedNonThrowing(
		op,
		/*allow_single_join_if_at_most_one=*/false,
		/*allow_setop_and_cte=*/true);
}

bool
IsNonThrowingEqualityFilter(const Expression *expr) noexcept
{
	if (!expr || expr->type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
	if (fn->function_name != "=" || fn->children.size() != 2)
		return false;
	return IsGuaranteedNonThrowingExpr(fn);
}

std::unique_ptr<Expression>
WrapFilterWithGuardCase(const Expression &guard_expr,
						std::unique_ptr<Expression> pred)
{
	if (!pred || IsNonThrowingEqualityFilter(pred.get()) || IsGuaranteedNonThrowingExpr(pred.get()))
		return pred;
	auto c = std::make_unique<BoundCaseExpression>(core::LogicalType::Boolean());
	c->case_checks.push_back(CaseCheck{guard_expr.Copy(), std::move(pred)});
	c->else_expr = MakeBoolConst(false);
	return c;
}

std::unique_ptr<Expression>
WrapValueExprWithGuardCase(const Expression &guard_expr,
						   std::unique_ptr<Expression> expr)
{
	if (!expr || IsGuaranteedNonThrowingExpr(expr.get()) || !expr->return_type.IsValid())
		return expr;
	const core::LogicalType ret_lt = expr->return_type;
	auto c = std::make_unique<BoundCaseExpression>(ret_lt);
	c->case_checks.push_back(CaseCheck{guard_expr.Copy(), std::move(expr)});
	c->else_expr = std::make_unique<BoundConstantExpression>(core::Value::Null(ret_lt));
	return c;
}

void
InjectSubqueryBranchGuard(std::unique_ptr<LogicalOperator> &op,
						  const Expression &guard_expr)
{
	if (!op)
		return;
	auto wrap_with_guard_filter = [&](std::unique_ptr<LogicalOperator> &slot) {
		auto flt = std::make_unique<LogicalFilter>();
		flt->expressions.push_back(guard_expr.Copy());
		flt->children.push_back(std::move(slot));
		slot = std::move(flt);
	};
	const bool zero_col_guard = CollectAllowedColumnBindings(&guard_expr, {}).empty();
	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			auto *proj = static_cast<LogicalProjection *>(op.get());
			if (zero_col_guard)
			{
				for (auto &e : proj->expressions)
					e = WrapValueExprWithGuardCase(guard_expr, std::move(e));
			}
			for (auto &ch : op->children)
				InjectSubqueryBranchGuard(ch, guard_expr);
			return;
		}
		case LogicalOperatorType::LOGICAL_WINDOW:
			for (auto &ch : op->children)
				InjectSubqueryBranchGuard(ch, guard_expr);
			if (!op->children.empty() && op->children[0] && zero_col_guard)
				wrap_with_guard_filter(op->children[0]);
			return;
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
			for (auto &ch : op->children)
				InjectSubqueryBranchGuard(ch, guard_expr);
			if (zero_col_guard)
				wrap_with_guard_filter(op);
			return;
		case LogicalOperatorType::LOGICAL_GET:
			for (auto &f : static_cast<LogicalGet *>(op.get())->filters)
				f = WrapFilterWithGuardCase(guard_expr, std::move(f));
			wrap_with_guard_filter(op);
			return;
		case LogicalOperatorType::LOGICAL_DUMMY:
		case LogicalOperatorType::LOGICAL_VALUES:
		case LogicalOperatorType::LOGICAL_CTE_REF:
		case LogicalOperatorType::LOGICAL_DELIM_GET:
			wrap_with_guard_filter(op);
			return;
		case LogicalOperatorType::LOGICAL_FILTER: {
			auto *flt = static_cast<LogicalFilter *>(op.get());
			for (auto &e : flt->expressions)
				e = WrapFilterWithGuardCase(guard_expr, std::move(e));
			if (!flt->children.empty())
				InjectSubqueryBranchGuard(flt->children[0], guard_expr);
			return;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			if (IsGuaranteedNonThrowingSubplan(op.get()))
			{
				wrap_with_guard_filter(op);
				return;
			}
			for (auto &ch : op->children)
				InjectSubqueryBranchGuard(ch, guard_expr);
			return;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			auto *j = static_cast<LogicalComparisonJoin *>(op.get());
			if (j->join_type == JOIN_INNER && IsGuaranteedNonThrowingSubplan(op.get()))
			{
				wrap_with_guard_filter(op);
				return;
			}
			for (auto &c : j->conditions)
				c = WrapFilterWithGuardCase(guard_expr, std::move(c));
			if (j->join_type == JOIN_INNER || j->join_type == JOIN_FULL)
			{
				for (auto &ch : j->children)
					InjectSubqueryBranchGuard(ch, guard_expr);
			}
			else if (j->join_type == JOIN_RIGHT)
			{
				if (!j->children.empty() && !IsGuaranteedNonThrowingSubplan(j->children[0].get()))
					InjectSubqueryBranchGuard(j->children[0], guard_expr);
				if (j->children.size() > 1)
					InjectSubqueryBranchGuard(j->children[1], guard_expr);
			}
			else if (!j->children.empty())
			{
				InjectSubqueryBranchGuard(j->children[0], guard_expr);
				if (j->children.size() > 1 && !IsGuaranteedNonThrowingSubplan(j->children[1].get()))
					InjectSubqueryBranchGuard(j->children[1], guard_expr);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			if (op->children.size() == 2)
			{
				InjectSubqueryBranchGuard(op->children[0], guard_expr);
				InjectSubqueryBranchGuard(op->children[1], guard_expr);
			}
			return;
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			if (op->children.size() == 3)
			{
				InjectSubqueryBranchGuard(op->children[0], guard_expr);
				InjectSubqueryBranchGuard(op->children[2], guard_expr);
			}
			return;
		default:
			for (auto &ch : op->children)
				InjectSubqueryBranchGuard(ch, guard_expr);
			return;
	}
}

bool
ContainsUnmaterializedAggOrWindow(const Expression *expr) noexcept
{
	if (!expr)
		return false;
	switch (expr->type)
	{
		case ExpressionType::BOUND_AGGREGATE:
		case ExpressionType::BOUND_SUBQUERY:
		case ExpressionType::BOUND_LET:
			return true;
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->winref != 0)
				return true;
			for (const auto &ch : fn->children)
			{
				if (ContainsUnmaterializedAggOrWindow(ch.get()))
					return true;
			}
			return ContainsUnmaterializedAggOrWindow(fn->filter_expr.get());
		}
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(expr)->children)
			{
				if (ContainsUnmaterializedAggOrWindow(ch.get()))
					return true;
			}
			return false;
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (ContainsUnmaterializedAggOrWindow(chk.when_expr.get()) ||
					ContainsUnmaterializedAggOrWindow(chk.then_expr.get()))
				{
					return true;
				}
			}
			return ContainsUnmaterializedAggOrWindow(c->else_expr.get());
		}
		case ExpressionType::BOUND_CAST:
			return ContainsUnmaterializedAggOrWindow(
				static_cast<const BoundCastExpression *>(expr)->child.get());
		default:
			return false;
	}
}

bool
IsStrictCast(const BoundCastExpression *cast) noexcept
{
	if (!cast || cast->try_cast)
		return false;
	if (!cast->bound_fn.IsValid())
		return true;
	return cast->bound_fn.IsNative()
		? !core::IsNativeNonStrictKernel(cast->bound_fn.native_kernel_id, cast->bound_fn.bind_data)
		: cast->bound_fn.properties.default_null_behavior;
}

bool
IsStrictNonVolatileFunction(const BoundFunctionExpression *fn) noexcept
{
	if (!fn || fn->winref != 0 || fn->filter_expr != nullptr ||
		!fn->bound_fn.IsValid() || fn->function_name.rfind("__", 0) == 0)
	{
		return false;
	}
	const bool is_strict = fn->bound_fn.IsNative()
		? !core::IsNativeNonStrictKernel(fn->bound_fn.native_kernel_id, fn->bound_fn.bind_data)
		: fn->bound_fn.properties.default_null_behavior;
	const bool non_volatile = fn->bound_fn.properties.deterministic ||
		(fn->bound_fn.properties.env_deps & core::kFuncEnvDepSessionGuc) != 0;
	return is_strict && non_volatile;
}

bool
IsDeterministicZeroColTree(const Expression *e, int depth = 0) noexcept
{
	if (!e || depth > 16)
		return false;
	switch (e->type)
	{
		case ExpressionType::BOUND_CONSTANT:
			return true;
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(e);
			if (cast->bound_fn.IsValid() && !cast->bound_fn.properties.deterministic &&
				(cast->bound_fn.properties.env_deps & core::kFuncEnvDepSessionGuc) == 0)
			{
				return false;
			}
			return IsDeterministicZeroColTree(cast->child.get(), depth + 1);
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(e);
			if (fn->winref != 0 || fn->filter_expr != nullptr ||
				fn->function_name.rfind("__", 0) == 0 || !fn->bound_fn.IsValid() ||
				(!fn->bound_fn.properties.deterministic &&
				 (fn->bound_fn.properties.env_deps & core::kFuncEnvDepSessionGuc) == 0))
			{
				return false;
			}
			for (const auto &ch : fn->children)
			{
				if (!IsDeterministicZeroColTree(ch.get(), depth + 1))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(e)->children)
			{
				if (!IsDeterministicZeroColTree(ch.get(), depth + 1))
					return false;
			}
			return true;
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(e);
			for (const auto &chk : c->case_checks)
			{
				if (!IsDeterministicZeroColTree(chk.when_expr.get(), depth + 1) ||
					!IsDeterministicZeroColTree(chk.then_expr.get(), depth + 1))
				{
					return false;
				}
			}
			return !c->else_expr || IsDeterministicZeroColTree(c->else_expr.get(), depth + 1);
		}
		default:
			return false;
	}
}

bool IsSafeZeroColGuardOperand(const Expression *e, int depth = 0) noexcept;

bool
IsGuaranteedZeroColNullExpr(const Expression *e, int depth = 0) noexcept
{
	if (!e || depth > 16)
		return false;
	switch (e->type)
	{
		case ExpressionType::BOUND_CONSTANT:
			return static_cast<const BoundConstantExpression *>(e)->IsNull();
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(e);
			return IsStrictCast(cast) &&
				   IsGuaranteedZeroColNullExpr(cast->child.get(), depth + 1);
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(e);
			if (!IsStrictNonVolatileFunction(fn) || fn->children.empty())
				return false;
			bool any_null_child = false;
			for (const auto &ch : fn->children)
			{
				if (!IsSafeZeroColGuardOperand(ch.get(), depth + 1))
					return false;
				if (IsGuaranteedZeroColNullExpr(ch.get(), depth + 1))
					any_null_child = true;
			}
			return any_null_child;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(e);
			if (c->else_expr && !IsGuaranteedZeroColNullExpr(c->else_expr.get(), depth + 1))
				return false;
			for (const auto &chk : c->case_checks)
			{
				if (!IsSafeZeroColGuardOperand(chk.when_expr.get(), depth + 1) ||
					!IsGuaranteedZeroColNullExpr(chk.then_expr.get(), depth + 1))
				{
					return false;
				}
			}
			return true;
		}
		default:
			return false;
	}
}

bool
IsSafeZeroColGuardOperand(const Expression *e, int depth) noexcept
{
	if (!e || depth > 16 || !IsDeterministicZeroColTree(e, depth))
		return false;
	return IsGuaranteedNonThrowingExpr(e) || IsGuaranteedZeroColNullExpr(e, depth + 1);
}

std::unique_ptr<LogicalOperator>
WrapArraySublinkPlan(std::unique_ptr<LogicalOperator> sub_plan,
					 const core::LogicalType &sublink_lt,
					 std::unique_ptr<BoundConstantExpression> empty_arr_const,
					 size_t &next_table_index)
{
	if (!sub_plan || !empty_arr_const)
		throw UnsupportedQueryException("Invalid ARRAY_SUBLINK plan");

	std::vector<LogicalOutputColumn> outputs;
	if (!TryCollectLogicalOutputs(sub_plan.get(), outputs, /*respect_projected_columns=*/false) ||
		outputs.size() != 1)
	{
		throw UnsupportedQueryException("ARRAY(SELECT ...) subquery must return 1 column");
	}

	auto convert_orders = [](const std::vector<OrderByNode> &orders, bool clone) {
		std::vector<AggregateOrderKey> out;
		out.reserve(orders.size());
		for (const auto &ord : orders)
		{
			auto expr = clone
				? (ord.expression ? ord.expression->Copy() : nullptr)
				: std::move(const_cast<OrderByNode &>(ord).expression);
			const bool byte_ord = expr ? expr->return_type.SupportsByteOrder() : false;
			const uint32_t coll_tag = (expr && !byte_ord) ? expr->return_type.collation_tag : 0u;
			out.push_back(AggregateOrderKey{
				std::move(expr), ord.ascending, ord.nulls_first, coll_tag, byte_ord});
		}
		return out;
	};

	auto make_output_col_ref = [&]() {
		const auto &o = outputs.front();
		const core::LogicalType lt = o.type.IsValid() ? o.type : core::LogicalType::Invalid();
		return std::make_unique<BoundColumnRefExpression>(
			o.binding, "array_subq", o.name.empty() ? "col1" : o.name, lt);
	};

	std::unique_ptr<Expression> val_expr;
	std::vector<AggregateOrderKey> agg_order_by;
	std::unique_ptr<LogicalOperator> agg_input;

	if (sub_plan->type == LogicalOperatorType::LOGICAL_ORDER &&
		sub_plan->children.size() == 1)
	{
		auto *ord = static_cast<LogicalOrder *>(sub_plan.get());
		agg_order_by = convert_orders(ord->orders, false);
		agg_input = std::move(ord->children[0]);
		val_expr = make_output_col_ref();
	}
	else if (sub_plan->type == LogicalOperatorType::LOGICAL_PROJECTION &&
			 sub_plan->children.size() == 1 &&
			 static_cast<LogicalProjection *>(sub_plan.get())->expressions.size() == 1 &&
			 sub_plan->children[0] != nullptr &&
			 sub_plan->children[0]->type == LogicalOperatorType::LOGICAL_ORDER &&
			 sub_plan->children[0]->children.size() == 1)
	{
		auto *proj = static_cast<LogicalProjection *>(sub_plan.get());
		auto *ord = static_cast<LogicalOrder *>(proj->children[0].get());
		agg_order_by = convert_orders(ord->orders, false);
		val_expr = std::move(proj->expressions[0]);
		agg_input = std::move(ord->children[0]);
	}
	else if (sub_plan->type == LogicalOperatorType::LOGICAL_LIMIT &&
			 sub_plan->children.size() == 1 &&
			 sub_plan->children[0] != nullptr &&
			 sub_plan->children[0]->type == LogicalOperatorType::LOGICAL_ORDER)
	{
		auto *ord = static_cast<LogicalOrder *>(sub_plan->children[0].get());
		agg_order_by = convert_orders(ord->orders, true);
		agg_input = std::move(sub_plan);
		val_expr = make_output_col_ref();
	}
	else if (sub_plan->type == LogicalOperatorType::LOGICAL_PROJECTION &&
			 sub_plan->children.size() == 1 &&
			 static_cast<LogicalProjection *>(sub_plan.get())->expressions.size() == 1 &&
			 sub_plan->children[0] != nullptr &&
			 sub_plan->children[0]->type == LogicalOperatorType::LOGICAL_LIMIT &&
			 sub_plan->children[0]->children.size() == 1 &&
			 sub_plan->children[0]->children[0] != nullptr &&
			 sub_plan->children[0]->children[0]->type == LogicalOperatorType::LOGICAL_ORDER)
	{
		auto *proj = static_cast<LogicalProjection *>(sub_plan.get());
		auto *ord = static_cast<LogicalOrder *>(proj->children[0]->children[0].get());
		agg_order_by = convert_orders(ord->orders, true);
		val_expr = std::move(proj->expressions[0]);
		agg_input = std::move(proj->children[0]);
	}
	else
	{
		agg_input = std::move(sub_plan);
		val_expr = make_output_col_ref();
	}

	if (!val_expr || !val_expr->return_type.IsValid() || !val_expr->return_type.IsPassThroughSafe())
		throw UnsupportedQueryException("Unsupported ARRAY_SUBLINK element expression type");

	bool found_agg = false;
	core::BoundAggregateFunction bound_agg =
		core::AggregateRegistry::Instance().Resolve(
			"array_agg", {val_expr->return_type}, false, sublink_lt, &found_agg);
	if (!found_agg || !bound_agg.IsValid())
		throw UnsupportedQueryException("Failed to resolve array_agg for ARRAY_SUBLINK");

	auto agg_fn = std::make_unique<BoundAggregateExpression>(
		"array_agg", std::move(bound_agg), false, sublink_lt);
	agg_fn->children.push_back(std::move(val_expr));
	agg_fn->order_by = std::move(agg_order_by);

	const TableIndex arr_grp_ti{next_table_index++};
	const TableIndex arr_agg_ti{next_table_index++};
	auto agg_op = std::make_unique<LogicalAggregate>(arr_grp_ti, arr_agg_ti);
	agg_op->aggregate_names.push_back("array_agg");
	agg_op->expressions.push_back(std::move(agg_fn));
	agg_op->children.push_back(std::move(agg_input));

	auto agg_ref = std::make_unique<BoundColumnRefExpression>(
		ColumnBinding{agg_op->aggregate_index, ProjectionIndex{0}},
		"agg",
		"array_agg",
		sublink_lt);

	auto coal_bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		core::NativeKernelId::kCoalesce, "coalesce", {sublink_lt, sublink_lt}, sublink_lt);
	auto coal_fn = std::make_unique<BoundFunctionExpression>(
		"coalesce", std::move(coal_bf), sublink_lt);
	coal_fn->children.push_back(std::move(agg_ref));
	coal_fn->children.push_back(std::move(empty_arr_const));

	auto out_proj = std::make_unique<LogicalProjection>(TableIndex{next_table_index++});
	out_proj->output_names.push_back("array");
	out_proj->expressions.push_back(std::move(coal_fn));
	out_proj->children.push_back(std::move(agg_op));
	return out_proj;
}

void LowerSubqueriesInOperator(std::unique_ptr<LogicalOperator> &op, size_t &next_table_index);
void RestorePositionalOutputsIfNeeded(std::unique_ptr<LogicalOperator> &plan,
									  const std::vector<LogicalOutputColumn> &expected_cols,
									  size_t &next_table_index,
									  std::map<BindingKey, ColumnBinding> *out_root_remaps = nullptr);
bool LowerExpressionSubqueries(std::unique_ptr<Expression> &expression,
							   std::unique_ptr<LogicalOperator> &plan,
							   size_t &next_table_index,
							   const Expression *active_guard);

void
LowerSubplanAndRemapOutputs(BoundSubqueryExpression &subquery, size_t &next_table_index)
{
	if (!subquery.subquery_plan)
		return;
	std::vector<LogicalOutputColumn> orig_cols;
	const bool had_orig_cols = TryCollectLogicalOutputs(
		subquery.subquery_plan.get(), orig_cols, /*respect_projected_columns=*/true);
	LowerSubqueriesInOperator(subquery.subquery_plan, next_table_index);
	if (!had_orig_cols)
		return;
	std::map<BindingKey, ColumnBinding> root_remaps;
	RestorePositionalOutputsIfNeeded(
		subquery.subquery_plan, orig_cols, next_table_index, &root_remaps);
	if (!root_remaps.empty())
	{
		for (auto &b : subquery.inner_output_bindings)
		{
			auto it = root_remaps.find(ToBindingKey(b));
			if (it != root_remaps.end())
				b = it->second;
		}
		for (auto &ch : subquery.children)
			RemapExpressionBindings(ch.get(), root_remaps);
	}
}

std::unique_ptr<LogicalOperator>
BuildDependentJoin(std::unique_ptr<LogicalOperator> left,
				   BoundSubqueryExpression *subquery,
				   bool negated,
				   bool top_level_where,
				   size_t &next_table_index,
				   bool subplan_already_lowered = false)
{
	if (!subquery || !subquery->subquery_plan)
		throw UnsupportedQueryException("Unsupported subquery predicate");

	if (subquery->subquery_kind == SubqueryKind::ALL && !top_level_where)
		throw UnsupportedQueryException("Unsupported ALL subquery outside top-level WHERE");

	if (!subplan_already_lowered)
		LowerSubplanAndRemapOutputs(*subquery, next_table_index);
	std::unique_ptr<LogicalOperator> right = std::move(subquery->subquery_plan);

	int join_type = JOIN_SEMI;
	switch (subquery->subquery_kind)
	{
		case SubqueryKind::EXISTS:
			join_type = top_level_where ? (negated ? JOIN_ANTI : JOIN_SEMI) : JOIN_MARK;
			break;
		case SubqueryKind::ANY:
			join_type = (top_level_where && !negated) ? JOIN_SEMI : JOIN_MARK;
			break;
		case SubqueryKind::ALL:
			join_type = negated ? JOIN_SEMI : JOIN_ANTI;
			break;
		case SubqueryKind::ROWCOMPARE:
		case SubqueryKind::SCALAR:
		case SubqueryKind::MULTIEXPR:
		case SubqueryKind::ARRAY:
			join_type = JOIN_SINGLE;
			break;
	}

	auto join = std::make_unique<LogicalComparisonJoin>(
		join_type, CorrelationMode::DEPENDENT);
	join->invert_result = (join_type == JOIN_MARK) ? negated : false;
	join->null_aware_mark = false;
	join->children.push_back(std::move(left));
	join->children.push_back(std::move(right));

	if (!subquery->children.empty() && subquery->children[0] != nullptr)
	{
		auto condition = std::move(subquery->children[0]);
		if (ExprContainsSubqueryOrLet(condition.get()))
		{
			/* Expand any pure BoundLetExpression on the comparison condition
			 * while rejecting nested subqueries in ANY/ALL comparison tests. */
			if (ExprContainsRawSubquery(condition.get()))
			{
				throw UnsupportedQueryException(
					"Unsupported nested subquery in subquery comparison condition");
			}
			std::unique_ptr<LogicalOperator> dummy;
			LowerExpressionSubqueries(condition, dummy, next_table_index, nullptr);
		}
		if (subquery->subquery_kind == SubqueryKind::ALL)
		{
			condition = MakeBoolTestExpr(
				negated ? SqlBoolTestKind::IS_FALSE : SqlBoolTestKind::IS_NOT_TRUE,
				std::move(condition));
		}
		join->conditions.push_back(std::move(condition));
	}
	if (subquery->subquery_kind == SubqueryKind::ALL && join->conditions.empty())
		throw UnsupportedQueryException("Unsupported ALL subquery without comparison condition");

	if (subquery->subquery_kind == SubqueryKind::ANY && (negated || !top_level_where))
	{
		bool has_equality = false;
		bool keys_proven_not_null = true;
		for (const auto &condition : join->conditions)
		{
			if (!condition || condition->type != ExpressionType::BOUND_FUNCTION)
				continue;
			const auto *function = static_cast<const BoundFunctionExpression *>(condition.get());
			if (function->function_name != "=" || function->children.size() != 2 ||
				function->children[0]->type != ExpressionType::BOUND_COLUMN_REF ||
				function->children[1]->type != ExpressionType::BOUND_COLUMN_REF)
			{
				continue;
			}
			has_equality = true;
			keys_proven_not_null = keys_proven_not_null &&
				static_cast<const BoundColumnRefExpression *>(function->children[0].get())->not_null &&
				static_cast<const BoundColumnRefExpression *>(function->children[1].get())->not_null;
		}
		if (top_level_where && negated && !has_equality)
		{
			join->join_type = JOIN_ANTI;
			join->invert_result = false;
			join->null_aware_mark = false;
			for (auto &condition : join->conditions)
				condition = MakeBoolTestExpr(SqlBoolTestKind::IS_NOT_FALSE, std::move(condition));
			if (join->conditions.empty())
				throw UnsupportedQueryException("Unsupported negated ANY subquery without condition");
		}
		else
		{
			join->null_aware_mark = !has_equality || !keys_proven_not_null;
		}
	}

	if (join->join_type == JOIN_MARK)
		join->mark_index = TableIndex{next_table_index++};

	std::set<size_t> left_tables;
	CollectOutputTables(join->children[0].get(), left_tables);
	CollectUniqueSubtreeColumnRefs(join->children[1].get(), left_tables, join->correlated_columns);
	if (!join->correlated_columns.empty())
	{
		join->any_join = (join->join_type == JOIN_MARK);
	}
	else
	{
		join->correlation_mode = CorrelationMode::NONE;
		join->any_join = false;
		if (subquery->subquery_kind == SubqueryKind::EXISTS &&
			join->conditions.empty() &&
			join->children.size() == 2 &&
			join->children[1] != nullptr &&
			!IsSubplanProvablyAtMostOneRow(join->children[1].get()))
		{
			auto lim = std::make_unique<LogicalLimit>();
			lim->limit_count = std::make_unique<BoundConstantExpression>(core::Value::Bigint(1));
			lim->children.push_back(std::move(join->children[1]));
			join->children[1] = std::move(lim);
		}
	}
	return join;
}

bool
LowerExpressionSubqueries(std::unique_ptr<Expression> &expression,
						  std::unique_ptr<LogicalOperator> &plan,
						  size_t &next_table_index,
						  const Expression *active_guard)
{
	if (!expression || !ExprContainsSubqueryOrLet(expression.get()))
		return false;

	switch (expression->type)
	{
		case ExpressionType::BOUND_FUNCTION: {
			bool promoted = false;
			auto *fn = static_cast<BoundFunctionExpression *>(expression.get());
			if (fn->function_name == "coalesce" ||
				(fn->bound_fn.IsNative() &&
				 fn->bound_fn.native_kernel_id == core::NativeKernelId::kCoalesce))
			{
				std::unique_ptr<Expression> running_guard =
					active_guard ? active_guard->Copy() : nullptr;
				for (auto &c : fn->children)
				{
					promoted = LowerExpressionSubqueries(
						c, plan, next_table_index, running_guard.get()) || promoted;
					if (c)
					{
						if (ExprContainsSubqueryOrLet(c.get()))
						{
							throw UnsupportedQueryException(
								"Unsupported unlowered subquery inside COALESCE");
						}
						running_guard = ConjoinGuardExprs(
							running_guard.get(), MakeNullCheckExpr(/*is_not_null=*/false, c->Copy()));
					}
				}
				return promoted;
			}
			if (fn->winref != 0 && fn->filter_expr != nullptr)
			{
				std::unique_ptr<Expression> elem_guard =
					active_guard ? active_guard->Copy() : nullptr;
				promoted = LowerExpressionSubqueries(
					fn->filter_expr, plan, next_table_index, elem_guard.get()) || promoted;
				if (fn->filter_expr)
				{
					if (ExprContainsSubqueryOrLet(fn->filter_expr.get()))
					{
						throw UnsupportedQueryException(
							"Unsupported unlowered subquery inside window FILTER");
					}
					elem_guard = ConjoinGuardExprs(
						elem_guard.get(), MakeIsTrueGuardExpr(fn->filter_expr->Copy()));
				}
				for (auto &c : fn->children)
				{
					promoted = LowerExpressionSubqueries(
						c, plan, next_table_index, elem_guard.get()) || promoted;
				}
				return promoted;
			}

			const bool strict_non_vol_fn = IsStrictNonVolatileFunction(fn);
			for (size_t i = 0; i < fn->children.size(); ++i)
			{
				if (strict_non_vol_fn && ExprContainsSubqueryOrLet(fn->children[i].get()))
				{
					std::unique_ptr<Expression> child_guard =
						active_guard ? active_guard->Copy() : nullptr;
					for (size_t j = 0; j < fn->children.size(); ++j)
					{
						if (j != i && fn->children[j] &&
							IsSafeZeroColGuardOperand(fn->children[j].get()))
						{
							child_guard = ConjoinGuardExprs(
								child_guard.get(),
								MakeNullCheckExpr(/*is_not_null=*/true, fn->children[j]->Copy()));
						}
					}
					promoted = LowerExpressionSubqueries(
						fn->children[i], plan, next_table_index, child_guard.get()) || promoted;
				}
				else
				{
					promoted = LowerExpressionSubqueries(
						fn->children[i], plan, next_table_index, active_guard) || promoted;
				}
			}
			if (fn->filter_expr)
			{
				promoted = LowerExpressionSubqueries(
					fn->filter_expr, plan, next_table_index, active_guard) || promoted;
			}
			return promoted;
		}
		case ExpressionType::BOUND_LET: {
			auto *let = static_cast<BoundLetExpression *>(expression.get());
			if (!let->body)
				throw UnsupportedQueryException("Failed to expand BoundLetExpression body");
			std::vector<size_t> ref_counts(let->bindings.size(), 0);
			CountLetBindingReferences(let->body.get(), let->let_table_index.index, ref_counts);
			bool promoted = false;
			std::map<BindingKey, Expression *> repl_map;
			for (size_t i = 0; i < let->bindings.size(); ++i)
			{
				promoted = LowerExpressionSubqueries(
					let->bindings[i], plan, next_table_index, active_guard) || promoted;
				if (!let->bindings[i] || ExprContainsSubqueryOrLet(let->bindings[i].get()))
				{
					throw UnsupportedQueryException(
						"Unsupported unlowered subquery inside BoundLet binding");
				}
				if (ref_counts[i] > 1 &&
					!IsSingleEvalSafeForDuplicateInlining(let->bindings[i].get()))
				{
					throw UnsupportedQueryException(
						"Unsupported non-deterministic multi-use BoundLet binding");
				}
				repl_map[{let->let_table_index.index, i}] = let->bindings[i].get();
			}
			const core::LogicalType let_ret_lt = let->return_type;
			auto expanded_body = std::move(let->body);
			ReplaceExpressionBindingsInPlace(expanded_body, repl_map);
			promoted = LowerExpressionSubqueries(
				expanded_body, plan, next_table_index, active_guard) || promoted;
			if (let_ret_lt.IsValid() &&
				let_ret_lt.id != core::LogicalTypeId::UNTYPED_NULL &&
				expanded_body &&
				expanded_body->return_type.IsValid() &&
				!expanded_body->return_type.ExactEquals(let_ret_lt) &&
				expanded_body->return_type.SameLogicalKind(let_ret_lt) &&
				expanded_body->return_type.StoragePhysicalType() == let_ret_lt.StoragePhysicalType() &&
				(let_ret_lt.id != core::LogicalTypeId::DECIMAL ||
				 (expanded_body->return_type.precision == let_ret_lt.precision &&
				  expanded_body->return_type.scale == let_ret_lt.scale)))
			{
				auto bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
					core::NativeKernelId::kCastReinterpret, "cast",
					{expanded_body->return_type}, let_ret_lt);
				expanded_body = std::make_unique<BoundCastExpression>(
					std::move(expanded_body), let_ret_lt, std::move(bf), false);
			}
			expression = std::move(expanded_body);
			return promoted;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			bool promoted = false;
			auto *agg = static_cast<BoundAggregateExpression *>(expression.get());
			std::unique_ptr<Expression> elem_guard =
				active_guard ? active_guard->Copy() : nullptr;
			if (agg->filter_expr)
			{
				promoted = LowerExpressionSubqueries(
					agg->filter_expr, plan, next_table_index, elem_guard.get()) || promoted;
				if (agg->filter_expr)
				{
					if (ExprContainsSubqueryOrLet(agg->filter_expr.get()))
					{
						throw UnsupportedQueryException(
							"Unsupported unlowered subquery inside aggregate FILTER");
					}
					elem_guard = ConjoinGuardExprs(
						elem_guard.get(), MakeIsTrueGuardExpr(agg->filter_expr->Copy()));
				}
			}
			for (auto &c : agg->children)
			{
				promoted = LowerExpressionSubqueries(
					c, plan, next_table_index, elem_guard.get()) || promoted;
			}
			for (auto &ok : agg->order_by)
			{
				promoted = LowerExpressionSubqueries(
					ok.expr, plan, next_table_index, elem_guard.get()) || promoted;
			}
			for (auto &da : agg->direct_args)
			{
				promoted = LowerExpressionSubqueries(
					da, plan, next_table_index, active_guard) || promoted;
			}
			return promoted;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			bool promoted = false;
			auto *conj = static_cast<BoundConjunctionExpression *>(expression.get());
			if (conj->conjunction_kind == ConjunctionKind::AND ||
				conj->conjunction_kind == ConjunctionKind::OR)
			{
				const bool is_and = (conj->conjunction_kind == ConjunctionKind::AND);
				std::unique_ptr<Expression> running_guard =
					active_guard ? active_guard->Copy() : nullptr;
				for (size_t i = 0; i < conj->children.size(); ++i)
				{
					auto &c = conj->children[i];
					if (ExprContainsSubqueryOrLet(c.get()))
					{
						std::unique_ptr<Expression> child_guard =
							running_guard ? running_guard->Copy() : nullptr;
						for (size_t j = i + 1; j < conj->children.size(); ++j)
						{
							const auto &sib = conj->children[j];
							if (sib && IsSafeZeroColGuardOperand(sib.get()))
							{
								auto sib_guard = is_and
									? MakeBoolIsFalseExpr(/*is_not_false=*/true, sib->Copy())
									: MakeIsNotTrueGuardExpr(sib->Copy());
								child_guard = ConjoinGuardExprs(
									child_guard.get(), std::move(sib_guard));
							}
						}
						promoted = LowerExpressionSubqueries(
							c, plan, next_table_index, child_guard.get()) || promoted;
					}
					else
					{
						promoted = LowerExpressionSubqueries(
							c, plan, next_table_index, running_guard.get()) || promoted;
					}
					if (c)
					{
						if (ExprContainsSubqueryOrLet(c.get()))
						{
							throw UnsupportedQueryException(
								"Unsupported unlowered subquery inside conjunction");
						}
						auto step_guard = is_and
							? MakeBoolIsFalseExpr(/*is_not_false=*/true, c->Copy())
							: MakeIsNotTrueGuardExpr(c->Copy());
						running_guard = ConjoinGuardExprs(running_guard.get(), std::move(step_guard));
					}
				}
				return promoted;
			}
			for (auto &c : conj->children)
			{
				promoted = LowerExpressionSubqueries(
					c, plan, next_table_index, active_guard) || promoted;
			}
			return promoted;
		}
		case ExpressionType::BOUND_CASE: {
			bool promoted = false;
			auto *c = static_cast<BoundCaseExpression *>(expression.get());
			std::unique_ptr<Expression> running_guard =
				active_guard ? active_guard->Copy() : nullptr;
			for (auto &chk : c->case_checks)
			{
				promoted = LowerExpressionSubqueries(
					chk.when_expr, plan, next_table_index, running_guard.get()) || promoted;
				if (chk.when_expr && ExprContainsSubqueryOrLet(chk.when_expr.get()))
					throw UnsupportedQueryException("Unsupported unlowered subquery inside CASE WHEN");
				std::unique_ptr<Expression> then_guard = chk.when_expr
					? ConjoinGuardExprs(running_guard.get(), MakeIsTrueGuardExpr(chk.when_expr->Copy()))
					: (running_guard ? running_guard->Copy() : nullptr);
				promoted = LowerExpressionSubqueries(
					chk.then_expr, plan, next_table_index, then_guard.get()) || promoted;
				if (chk.when_expr)
				{
					running_guard = ConjoinGuardExprs(
						running_guard.get(), MakeIsNotTrueGuardExpr(chk.when_expr->Copy()));
				}
			}
			if (c->else_expr)
			{
				promoted = LowerExpressionSubqueries(
					c->else_expr, plan, next_table_index, running_guard.get()) || promoted;
			}
			return promoted;
		}
		case ExpressionType::BOUND_CAST:
			return LowerExpressionSubqueries(
				static_cast<BoundCastExpression *>(expression.get())->child,
				plan,
				next_table_index,
				active_guard);
		case ExpressionType::BOUND_SUBQUERY: {
			auto *subquery = static_cast<BoundSubqueryExpression *>(expression.get());
			if (!subquery->subquery_plan)
				throw UnsupportedQueryException("Subquery expression missing subquery_plan");

			if (subquery->subquery_kind == SubqueryKind::ALL)
				throw UnsupportedQueryException("Unsupported ALL subquery outside top-level WHERE");

			if (subquery->subquery_kind == SubqueryKind::EXISTS ||
				subquery->subquery_kind == SubqueryKind::ANY)
			{
				LowerSubplanAndRemapOutputs(*subquery, next_table_index);
				if (!subquery->children.empty() && subquery->children[0])
				{
					if (ExprContainsRawSubquery(subquery->children[0].get()))
					{
						throw UnsupportedQueryException(
							"Unsupported nested subquery in subquery comparison condition");
					}
					if (ExprContainsSubqueryOrLet(subquery->children[0].get()))
					{
						LowerExpressionSubqueries(
							subquery->children[0], plan, next_table_index, active_guard);
					}
				}
				if (!plan)
					plan = std::make_unique<LogicalDummyScan>(TableIndex{next_table_index++});

				std::unique_ptr<Expression> guard_expr;
				const bool mark_may_throw =
					!IsGuaranteedNonThrowingSubplan(subquery->subquery_plan.get()) ||
					(!subquery->children.empty() &&
					 !IsGuaranteedNonThrowingExpr(subquery->children[0].get()));
				if (active_guard != nullptr && mark_may_throw)
				{
					guard_expr = active_guard->Copy();
					if (!guard_expr || ContainsUnmaterializedAggOrWindow(guard_expr.get()))
						throw UnsupportedQueryException("Unsupported conditional mark subquery guard");
					InjectSubqueryBranchGuard(subquery->subquery_plan, *guard_expr);
				}

				auto join_plan = BuildDependentJoin(
					std::move(plan),
					subquery,
					/*negated=*/false,
					/*top_level_where=*/false,
					next_table_index,
					/*subplan_already_lowered=*/true);
				auto *join = static_cast<LogicalComparisonJoin *>(join_plan.get());
				if (!join->mark_index.has_value())
					throw UnsupportedQueryException("Failed to allocate mark join index");
				if (guard_expr != nullptr)
				{
					for (auto &cond : join->conditions)
						cond = WrapFilterWithGuardCase(*guard_expr, std::move(cond));
					if (join->IsDependent())
					{
						std::set<size_t> guard_left_tables;
						CollectOutputTables(join_plan->children[0].get(), guard_left_tables);
						if (!CollectAllowedColumnBindings(guard_expr.get(), guard_left_tables).empty())
							join->has_branch_guard = true;
					}
					else if (join_plan->children.size() == 2 && join_plan->children[1] &&
							 CollectAllowedColumnBindings(guard_expr.get(), {}).empty())
					{
						auto flt = std::make_unique<LogicalFilter>();
						flt->expressions.push_back(guard_expr->Copy());
						flt->children.push_back(std::move(join_plan->children[1]));
						join_plan->children[1] = std::move(flt);
					}
				}
				expression = std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{*join->mark_index, ProjectionIndex{0}},
					"subquery",
					"mark",
					core::LogicalType::Boolean());
				plan = std::move(join_plan);
				return true;
			}

			LowerSubplanAndRemapOutputs(*subquery, next_table_index);
			const bool is_array_sublink = (subquery->subquery_kind == SubqueryKind::ARRAY);
			if (is_array_sublink)
			{
				subquery->subquery_plan = WrapArraySublinkPlan(
					std::move(subquery->subquery_plan),
					subquery->return_type,
					std::move(subquery->empty_array_const),
					next_table_index);
			}

			std::vector<LogicalOutputColumn> outputs;
			if (!TryCollectLogicalOutputs(
					subquery->subquery_plan.get(), outputs, /*respect_projected_columns=*/false))
			{
				throw UnsupportedQueryException("Failed to collect scalar subquery outputs");
			}
			const bool is_rowcompare = (subquery->subquery_kind == SubqueryKind::ROWCOMPARE);
			if (is_rowcompare ? (outputs.empty() || subquery->children.empty() || !subquery->children[0])
							  : (outputs.size() != 1))
			{
				throw UnsupportedQueryException("Invalid scalar/rowcompare subquery output arity");
			}

			std::unique_ptr<Expression> replacement_expr;
			if (is_rowcompare)
			{
				replacement_expr = std::move(subquery->children[0]);
			}
			else
			{
				const auto &output = outputs.front();
				const core::LogicalType col_lt = output.type.IsValid()
					? output.type
					: expression->return_type;
				replacement_expr = std::make_unique<BoundColumnRefExpression>(
					output.binding,
					"subquery",
					output.name.empty() ? "col1" : output.name,
					col_lt);
				const core::LogicalType &expected_lt = expression->return_type;
				if (expected_lt.IsValid() &&
					expected_lt.id != core::LogicalTypeId::UNTYPED_NULL &&
					col_lt.IsValid() &&
					!col_lt.ExactEquals(expected_lt))
				{
					if (col_lt.SameLogicalKind(expected_lt) &&
						col_lt.StoragePhysicalType() == expected_lt.StoragePhysicalType() &&
						(col_lt.id != core::LogicalTypeId::DECIMAL ||
						 (col_lt.precision == expected_lt.precision && col_lt.scale == expected_lt.scale)))
					{
						auto bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
							core::NativeKernelId::kCastReinterpret, "cast", {col_lt}, expected_lt);
						replacement_expr = std::make_unique<BoundCastExpression>(
							std::move(replacement_expr), expected_lt, std::move(bf), false);
					}
					else
					{
						throw UnsupportedQueryException(
							"Scalar subquery output type mismatch at lowering boundary");
					}
				}
			}

			auto subquery_plan = std::move(subquery->subquery_plan);
			if (!plan)
				plan = std::make_unique<LogicalDummyScan>(TableIndex{next_table_index++});

			const bool need_branch_guard =
				active_guard != nullptr &&
				((!is_array_sublink && !IsSubplanProvablyAtMostOneRow(subquery_plan.get())) ||
				 !IsGuaranteedNonThrowingSubplan(subquery_plan.get()));
			bool guard_has_outer_refs = false;
			std::unique_ptr<Expression> zero_col_root_guard;
			if (need_branch_guard)
			{
				auto guard_expr = active_guard->Copy();
				if (!guard_expr || ContainsUnmaterializedAggOrWindow(guard_expr.get()))
					throw UnsupportedQueryException("Unsupported conditional scalar subquery guard");
				std::set<size_t> guard_left_tables;
				CollectOutputTables(plan.get(), guard_left_tables);
				guard_has_outer_refs =
					!CollectAllowedColumnBindings(guard_expr.get(), guard_left_tables).empty();
				InjectSubqueryBranchGuard(subquery_plan, *guard_expr);
				if (!is_array_sublink && CollectAllowedColumnBindings(guard_expr.get(), {}).empty())
					zero_col_root_guard = std::move(guard_expr);
			}

			auto join = std::make_unique<LogicalComparisonJoin>(
				JOIN_SINGLE, CorrelationMode::DEPENDENT);
			join->has_branch_guard = guard_has_outer_refs;
			join->children.push_back(std::move(plan));
			join->children.push_back(std::move(subquery_plan));
			std::set<size_t> left_tables;
			CollectOutputTables(join->children[0].get(), left_tables);
			CollectUniqueSubtreeColumnRefs(join->children[1].get(), left_tables, join->correlated_columns);
			if (join->correlated_columns.empty())
			{
				join->correlation_mode = CorrelationMode::NONE;
				join->any_join = false;
				join->has_branch_guard = false;
				if (zero_col_root_guard != nullptr)
				{
					auto flt = std::make_unique<LogicalFilter>();
					flt->expressions.push_back(std::move(zero_col_root_guard));
					flt->children.push_back(std::move(join->children[1]));
					join->children[1] = std::move(flt);
				}
			}
			plan = std::move(join);
			if (is_rowcompare)
				LowerExpressionSubqueries(replacement_expr, plan, next_table_index, active_guard);
			expression = std::move(replacement_expr);
			return true;
		}
		default:
			return false;
	}
}

bool
IsNotConjunction(const Expression *expression) noexcept
{
	if (!expression || expression->type != ExpressionType::BOUND_CONJUNCTION)
		return false;
	const auto *conj = static_cast<const BoundConjunctionExpression *>(expression);
	return conj->conjunction_kind == ConjunctionKind::NOT && conj->children.size() == 1;
}

BoundSubqueryExpression *
ExtractTopLevelQuantifiedOrExistsSubquery(Expression *expression) noexcept
{
	if (!expression)
		return nullptr;
	auto is_quantified_or_exists = [](const BoundSubqueryExpression *sq) noexcept {
		return sq != nullptr &&
			   (sq->subquery_kind == SubqueryKind::EXISTS ||
				sq->subquery_kind == SubqueryKind::ALL ||
				sq->subquery_kind == SubqueryKind::ANY);
	};
	if (expression->type == ExpressionType::BOUND_SUBQUERY)
	{
		auto *sq = static_cast<BoundSubqueryExpression *>(expression);
		return is_quantified_or_exists(sq) ? sq : nullptr;
	}
	if (IsNotConjunction(expression))
	{
		auto *conj = static_cast<BoundConjunctionExpression *>(expression);
		if (conj->children[0] &&
			conj->children[0]->type == ExpressionType::BOUND_SUBQUERY)
		{
			auto *sq = static_cast<BoundSubqueryExpression *>(conj->children[0].get());
			return is_quantified_or_exists(sq) ? sq : nullptr;
		}
	}
	return nullptr;
}

std::unique_ptr<LogicalOperator>
LowerFilterConjuncts(std::unique_ptr<LogicalOperator> input_plan,
					 std::vector<std::unique_ptr<Expression>> filter_exprs,
					 size_t &next_table_index)
{
	std::vector<std::unique_ptr<Expression>> conjuncts;
	std::function<void(std::unique_ptr<Expression>)> flatten_and =
		[&](std::unique_ptr<Expression> expr) {
			if (expr && expr->type == ExpressionType::BOUND_CONJUNCTION &&
				static_cast<BoundConjunctionExpression *>(expr.get())->conjunction_kind ==
					ConjunctionKind::AND)
			{
				for (auto &ch : static_cast<BoundConjunctionExpression *>(expr.get())->children)
					flatten_and(std::move(ch));
				return;
			}
			if (expr)
				conjuncts.push_back(std::move(expr));
		};
	for (auto &fe : filter_exprs)
		flatten_and(std::move(fe));

	bool any_raw_subq = false;
	for (const auto &ce : conjuncts)
	{
		if (ExprContainsRawSubquery(ce.get()))
		{
			any_raw_subq = true;
			break;
		}
	}
	if (!any_raw_subq)
	{
		for (auto &ce : conjuncts)
			LowerExpressionSubqueries(ce, input_plan, next_table_index, nullptr);
		auto flt = std::make_unique<LogicalFilter>();
		flt->expressions = std::move(conjuncts);
		flt->children.push_back(std::move(input_plan));
		return flt;
	}

	std::vector<std::unique_ptr<Expression>> pure_filters;
	std::vector<std::unique_ptr<Expression>> subq_conjuncts;
	for (auto &ce : conjuncts)
	{
		if (ExprContainsRawSubquery(ce.get()))
		{
			subq_conjuncts.push_back(std::move(ce));
		}
		else
		{
			LowerExpressionSubqueries(ce, input_plan, next_table_index, nullptr);
			pure_filters.push_back(std::move(ce));
		}
	}

	if (!subq_conjuncts.empty() && !pure_filters.empty())
	{
		std::vector<std::unique_ptr<Expression>> early_pure;
		early_pure.reserve(pure_filters.size());
		for (auto &pf : pure_filters)
		{
			if (IsGuaranteedNonThrowingExpr(pf.get()))
				early_pure.push_back(std::move(pf));
			else
				subq_conjuncts.push_back(std::move(pf));
		}
		pure_filters = std::move(early_pure);
	}

	if (!pure_filters.empty())
	{
		auto filter = std::make_unique<LogicalFilter>();
		filter->expressions = std::move(pure_filters);
		filter->children.push_back(std::move(input_plan));
		input_plan = std::move(filter);
	}

	std::vector<std::unique_ptr<Expression>> rem;
	for (auto &ce : subq_conjuncts)
	{
		auto *top_subq = ExtractTopLevelQuantifiedOrExistsSubquery(ce.get());
		if (top_subq)
		{
			const bool negated = IsNotConjunction(ce.get());
			if (!top_subq->children.empty() && top_subq->children[0] &&
				!ExprContainsRawSubquery(top_subq->children[0].get()) &&
				ExprContainsSubqueryOrLet(top_subq->children[0].get()))
			{
				LowerExpressionSubqueries(
					top_subq->children[0], input_plan, next_table_index, nullptr);
			}
			input_plan = BuildDependentJoin(
				std::move(input_plan), top_subq, negated, /*top_level_where=*/true, next_table_index);
			continue;
		}
		if (!rem.empty())
		{
			std::vector<std::unique_ptr<Expression>> safe_early;
			std::vector<std::unique_ptr<Expression>> deferred_throwing;
			for (auto &re : rem)
			{
				if (IsGuaranteedNonThrowingExpr(re.get()))
					safe_early.push_back(std::move(re));
				else
					deferred_throwing.push_back(std::move(re));
			}
			rem = std::move(deferred_throwing);
			if (!safe_early.empty())
			{
				auto filter = std::make_unique<LogicalFilter>();
				filter->expressions = std::move(safe_early);
				filter->children.push_back(std::move(input_plan));
				input_plan = std::move(filter);
			}
		}
		LowerExpressionSubqueries(ce, input_plan, next_table_index, nullptr);
		rem.push_back(std::move(ce));
	}
	if (!rem.empty())
	{
		auto filter = std::make_unique<LogicalFilter>();
		filter->expressions = std::move(rem);
		filter->children.push_back(std::move(input_plan));
		input_plan = std::move(filter);
	}
	return input_plan;
}

void
RestorePositionalOutputsIfNeeded(std::unique_ptr<LogicalOperator> &plan,
								 const std::vector<LogicalOutputColumn> &expected_cols,
								 size_t &next_table_index,
								 std::map<BindingKey, ColumnBinding> *out_root_remaps)
{
	if (!plan || expected_cols.empty())
		return;
	std::vector<LogicalOutputColumn> cur_cols;
	if (TryCollectLogicalOutputs(plan.get(), cur_cols, /*respect_projected_columns=*/true) &&
		cur_cols.size() == expected_cols.size())
	{
		return;
	}
	const TableIndex proj_ti{next_table_index++};
	auto proj = std::make_unique<LogicalProjection>(proj_ti);
	proj->expressions.reserve(expected_cols.size());
	proj->output_names.reserve(expected_cols.size());
	for (size_t i = 0; i < expected_cols.size(); ++i)
	{
		const auto &col = expected_cols[i];
		proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			col.binding,
			"out",
			col.name.empty() ? ("col" + std::to_string(i + 1)) : col.name,
			col.type));
		proj->output_names.push_back(col.name);
		if (out_root_remaps != nullptr)
			(*out_root_remaps)[ToBindingKey(col.binding)] = ColumnBinding{proj_ti, ProjectionIndex{i}};
	}
	proj->children.push_back(std::move(plan));
	plan = std::move(proj);
}

void
LowerSubqueriesInOperator(std::unique_ptr<LogicalOperator> &op, size_t &next_table_index)
{
	if (!op)
		return;

	if (op->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
	{
		auto *agg = static_cast<LogicalAggregate *>(op.get());
		const bool all_gsets_empty =
			!agg->grouping_sets.empty() &&
			std::all_of(agg->grouping_sets.begin(),
						agg->grouping_sets.end(),
						[](const std::set<size_t> &s) { return s.empty(); });
		if (agg->expressions.empty() && agg->grouping_functions.empty() &&
			((agg->groups.empty() && agg->grouping_sets.empty()) ||
			 (agg->grouping_sets.size() == 1 && all_gsets_empty)))
		{
			op = std::make_unique<LogicalDummyScan>(TableIndex{next_table_index++});
			return;
		}
	}

	if (op->type == LogicalOperatorType::LOGICAL_SET_OPERATION)
	{
		for (auto &ch : op->children)
		{
			std::vector<LogicalOutputColumn> branch_cols;
			const bool had_branch_cols =
				TryCollectLogicalOutputs(ch.get(), branch_cols, /*respect_projected_columns=*/true);
			LowerSubqueriesInOperator(ch, next_table_index);
			if (had_branch_cols)
				RestorePositionalOutputsIfNeeded(ch, branch_cols, next_table_index);
		}
		return;
	}

	for (auto &ch : op->children)
		LowerSubqueriesInOperator(ch, next_table_index);

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_FILTER: {
			auto *flt = static_cast<LogicalFilter *>(op.get());
			if (flt->children.size() == 1)
			{
				op = LowerFilterConjuncts(
					std::move(flt->children[0]), std::move(flt->expressions), next_table_index);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			auto *proj = static_cast<LogicalProjection *>(op.get());
			if (proj->children.size() == 1)
			{
				for (auto &e : proj->expressions)
					LowerExpressionSubqueries(e, proj->children[0], next_table_index, nullptr);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			auto *agg = static_cast<LogicalAggregate *>(op.get());
			if (agg->children.size() == 1)
			{
				for (auto &g : agg->groups)
					LowerExpressionSubqueries(g, agg->children[0], next_table_index, nullptr);
				for (auto &e : agg->expressions)
					LowerExpressionSubqueries(e, agg->children[0], next_table_index, nullptr);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			auto *win = static_cast<LogicalWindow *>(op.get());
			if (win->children.size() == 1)
			{
				for (auto &p : win->partitions)
					LowerExpressionSubqueries(p, win->children[0], next_table_index, nullptr);
				for (auto &ord : win->orders)
					LowerExpressionSubqueries(ord.expression, win->children[0], next_table_index, nullptr);
				for (auto &we : win->window_exprs)
				{
					std::unique_ptr<Expression> arg_guard;
					if (we.filter_expr)
					{
						LowerExpressionSubqueries(
							we.filter_expr, win->children[0], next_table_index, nullptr);
						if (we.filter_expr)
							arg_guard = MakeIsTrueGuardExpr(we.filter_expr->Copy());
					}
					for (auto &arg : we.args)
					{
						LowerExpressionSubqueries(
							arg, win->children[0], next_table_index, arg_guard.get());
					}
				}
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			auto *dist = static_cast<LogicalDistinct *>(op.get());
			if (dist->children.size() == 1)
			{
				for (auto &e : dist->expressions)
					LowerExpressionSubqueries(e, dist->children[0], next_table_index, nullptr);
				for (auto &ord : dist->distinct_on_orders)
					LowerExpressionSubqueries(ord.expression, dist->children[0], next_table_index, nullptr);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			auto *ord = static_cast<LogicalOrder *>(op.get());
			if (ord->children.size() == 1)
			{
				for (auto &node : ord->orders)
					LowerExpressionSubqueries(node.expression, ord->children[0], next_table_index, nullptr);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			auto *join = static_cast<LogicalComparisonJoin *>(op.get());
			for (auto &cond : join->conditions)
			{
				if (ExprContainsRawSubquery(cond.get()))
				{
					throw UnsupportedQueryException(
						"Unsupported unlowered subquery expression in join condition");
				}
				if (ExprContainsSubqueryOrLet(cond.get()))
				{
					std::unique_ptr<LogicalOperator> dummy;
					LowerExpressionSubqueries(cond, dummy, next_table_index, nullptr);
				}
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			auto *lim = static_cast<LogicalLimit *>(op.get());
			if (ExprContainsRawSubquery(lim->limit_count.get()) ||
				ExprContainsRawSubquery(lim->limit_offset.get()))
			{
				throw UnsupportedQueryException(
					"Unsupported unlowered subquery expression in LIMIT/OFFSET");
			}
			std::unique_ptr<LogicalOperator> dummy;
			if (ExprContainsSubqueryOrLet(lim->limit_count.get()))
				LowerExpressionSubqueries(lim->limit_count, dummy, next_table_index, nullptr);
			if (ExprContainsSubqueryOrLet(lim->limit_offset.get()))
				LowerExpressionSubqueries(lim->limit_offset, dummy, next_table_index, nullptr);
			return;
		}
		case LogicalOperatorType::LOGICAL_VALUES: {
			auto *vals = static_cast<LogicalValues *>(op.get());
			for (auto &row : vals->rows)
			{
				for (auto &cell : row)
				{
					if (ExprContainsRawSubquery(cell.get()))
					{
						throw UnsupportedQueryException(
							"Unsupported correlated or subquery expression inside VALUES");
					}
					if (ExprContainsSubqueryOrLet(cell.get()))
					{
						std::unique_ptr<LogicalOperator> dummy;
						LowerExpressionSubqueries(cell, dummy, next_table_index, nullptr);
					}
				}
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
			auto *exp = static_cast<LogicalExpandRows *>(op.get());
			if (ExprContainsRawSubquery(exp->repeat_count.get()))
			{
				throw UnsupportedQueryException(
					"Unsupported subquery expression inside ExpandRows");
			}
			if (ExprContainsSubqueryOrLet(exp->repeat_count.get()))
			{
				std::unique_ptr<LogicalOperator> dummy;
				LowerExpressionSubqueries(exp->repeat_count, dummy, next_table_index, nullptr);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_GET: {
			auto *get = static_cast<LogicalGet *>(op.get());
			for (auto &f : get->filters)
			{
				if (ExprContainsRawSubquery(f.get()))
					throw UnsupportedQueryException("Unsupported subquery expression inside scan filter");
				if (ExprContainsSubqueryOrLet(f.get()))
				{
					std::unique_ptr<LogicalOperator> dummy;
					LowerExpressionSubqueries(f, dummy, next_table_index, nullptr);
				}
			}
			return;
		}
		default:
			return;
	}
}

}  // namespace

void
LowerSubqueriesInPlan(std::unique_ptr<LogicalOperator> &plan,
					  size_t &next_table_index)
{
	if (!plan)
		return;
	std::vector<LogicalOutputColumn> orig_root_cols;
	const bool had_root_cols =
		TryCollectLogicalOutputs(plan.get(), orig_root_cols, /*respect_projected_columns=*/true);
	LowerSubqueriesInOperator(plan, next_table_index);
	if (had_root_cols)
		RestorePositionalOutputsIfNeeded(plan, orig_root_cols, next_table_index);
}

}  // namespace yaap
