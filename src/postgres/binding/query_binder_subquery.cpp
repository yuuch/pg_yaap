#include "postgres/binding/query_binder_internal.hpp"

namespace yaap::postgres {

using namespace binder_detail;

namespace {

std::vector<yaap::ColumnBinding>
CollectColumnBindings(const yaap::Expression *expression, const std::set<size_t> &allowed_tables)
{
	std::vector<yaap::ColumnBinding> all_refs;
	yaap::CollectUniqueExpressionColumnRefs(expression, all_refs);
	if (allowed_tables.empty())
		return all_refs;
	std::vector<yaap::ColumnBinding> filtered;
	filtered.reserve(all_refs.size());
	for (const auto &b : all_refs)
	{
		if (allowed_tables.count(b.table_index.index) != 0)
			filtered.push_back(b);
	}
	return filtered;
}

bool
IsNotConjunction(yaap::Expression *expression)
{
	if (!expression || expression->type != yaap::ExpressionType::BOUND_CONJUNCTION)
		return false;
	auto *conj = static_cast<yaap::BoundConjunctionExpression *>(expression);
	return conj->conjunction_kind == yaap::ConjunctionKind::NOT && conj->children.size() == 1;
}

yaap::BoundSubqueryExpression *
ExtractTopLevelSubquery(yaap::Expression *expression)
{
	if (!expression)
		return nullptr;
	auto is_quantified_or_exists = [](const yaap::BoundSubqueryExpression *sq) noexcept {
		return sq != nullptr &&
			   (sq->sublink_type == static_cast<int>(EXISTS_SUBLINK) ||
				sq->sublink_type == static_cast<int>(ALL_SUBLINK) ||
				sq->sublink_type == static_cast<int>(ANY_SUBLINK));
	};
	if (expression->type == yaap::ExpressionType::BOUND_SUBQUERY)
	{
		auto *sq = static_cast<yaap::BoundSubqueryExpression *>(expression);
		return is_quantified_or_exists(sq) ? sq : nullptr;
	}
	if (IsNotConjunction(expression))
	{
		auto *conj = static_cast<yaap::BoundConjunctionExpression *>(expression);
		if (conj->children[0] &&
			conj->children[0]->type == yaap::ExpressionType::BOUND_SUBQUERY)
		{
			auto *sq = static_cast<yaap::BoundSubqueryExpression *>(conj->children[0].get());
			return is_quantified_or_exists(sq) ? sq : nullptr;
		}
	}
	return nullptr;
}

std::unique_ptr<yaap::Expression>
RewriteSubqueryParams(std::unique_ptr<yaap::Expression> expression,
					  const std::vector<ProducedOutput> &outputs,
					  std::set<size_t> &matched_outputs,
					  bool &had_invalid_param,
					  TypeRegistry *reg = nullptr)
{
	if (!expression)
		return nullptr;
	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			auto *fn = static_cast<yaap::BoundFunctionExpression *>(expression.get());
			for (auto &ch : fn->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, matched_outputs, had_invalid_param, reg);
			if (fn->filter_expr)
				fn->filter_expr = RewriteSubqueryParams(
					std::move(fn->filter_expr), outputs, matched_outputs, had_invalid_param, reg);
			return expression;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			auto *agg = static_cast<yaap::BoundAggregateExpression *>(expression.get());
			for (auto &ch : agg->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, matched_outputs, had_invalid_param, reg);
			if (agg->filter_expr)
				agg->filter_expr = RewriteSubqueryParams(
					std::move(agg->filter_expr), outputs, matched_outputs, had_invalid_param, reg);
			for (auto &ok : agg->order_by)
				ok.expr = RewriteSubqueryParams(std::move(ok.expr), outputs, matched_outputs, had_invalid_param, reg);
			for (auto &da : agg->direct_args)
				da = RewriteSubqueryParams(std::move(da), outputs, matched_outputs, had_invalid_param, reg);
			return expression;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (auto &ch : static_cast<yaap::BoundConjunctionExpression *>(expression.get())->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, matched_outputs, had_invalid_param, reg);
			return expression;
		case yaap::ExpressionType::BOUND_SUBQUERY:
			for (auto &ch : static_cast<yaap::BoundSubqueryExpression *>(expression.get())->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, matched_outputs, had_invalid_param, reg);
			return expression;
		case yaap::ExpressionType::BOUND_CASE:
		{
			auto *c = static_cast<yaap::BoundCaseExpression *>(expression.get());
			for (auto &chk : c->case_checks)
			{
				chk.when_expr = RewriteSubqueryParams(
					std::move(chk.when_expr), outputs, matched_outputs, had_invalid_param, reg);
				chk.then_expr = RewriteSubqueryParams(
					std::move(chk.then_expr), outputs, matched_outputs, had_invalid_param, reg);
			}
			if (c->else_expr)
				c->else_expr = RewriteSubqueryParams(
					std::move(c->else_expr), outputs, matched_outputs, had_invalid_param, reg);
			return expression;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			auto *cast = static_cast<yaap::BoundCastExpression *>(expression.get());
			cast->child = RewriteSubqueryParams(std::move(cast->child), outputs, matched_outputs, had_invalid_param, reg);
			return expression;
		}
		case yaap::ExpressionType::BOUND_PARAM:
		{
			auto *p = static_cast<yaap::BoundParamExpression *>(expression.get());
			if (p->IsSublink())
			{
				if (p->param_id < 1 || static_cast<size_t>(p->param_id) > outputs.size())
				{
					had_invalid_param = true;
					return expression;
				}
				const size_t out_idx = static_cast<size_t>(p->param_id - 1);
				matched_outputs.insert(out_idx);
				const auto &output = outputs[out_idx];
				const LogicalType rt = output.logical_type.IsValid()
					? output.logical_type
					: p->return_type;
				std::unique_ptr<yaap::Expression> col_ref =
					std::make_unique<yaap::BoundColumnRefExpression>(
						output.binding, "subquery", output.name, rt);
				if (reg != nullptr &&
					p->return_type.IsValid() &&
					p->return_type.id != LogicalTypeId::UNTYPED_NULL &&
					rt.IsValid() &&
					(rt.id != p->return_type.id ||
					 rt.StoragePhysicalType() != p->return_type.StoragePhysicalType() ||
					 (rt.id == LogicalTypeId::DECIMAL && rt.scale != p->return_type.scale)))
				{
					col_ref = CastOrAdoptType(std::move(col_ref), p->return_type, *reg);
				}
				return col_ref;
			}
			return expression;
		}
		default:
			return expression;
	}
}

std::unique_ptr<yaap::LogicalOperator>
BuildDependentJoin(QueryBinder &binder,
				   std::unique_ptr<yaap::LogicalOperator> left,
				   yaap::BoundSubqueryExpression *subquery,
				   bool negated,
				   bool top_level_where = false)
{
	if (!subquery || !subquery->subquery_plan)
		throw yaap::UnsupportedQueryException("Unsupported subquery predicate");

	if (subquery->sublink_name == "ALL" && !top_level_where)
		throw yaap::UnsupportedQueryException("Unsupported ALL subquery outside top-level WHERE");

	auto make_bool_test_case = [](int booltesttype, std::unique_ptr<yaap::Expression> cond)
		-> std::unique_ptr<yaap::Expression> {
		if (!cond)
			return nullptr;
		if (booltesttype == IS_NOT_TRUE)
		{
			auto c = std::make_unique<yaap::BoundCaseExpression>(yaap::core::LogicalType::Boolean());
			c->case_checks.push_back(yaap::CaseCheck{std::move(cond), MakeTypedBoolConst(false)});
			c->else_expr = MakeTypedBoolConst(true);
			return c;
		}
		return MakeBoolIsFalseExpr(booltesttype == IS_NOT_FALSE, std::move(cond));
	};

	std::unique_ptr<yaap::LogicalOperator> right = std::move(subquery->subquery_plan);
	int join_type = yaap::JOIN_SEMI;
	if (subquery->sublink_name == "EXISTS")
	{
		if (top_level_where)
			join_type = negated ? yaap::JOIN_ANTI : yaap::JOIN_SEMI;
		else
			join_type = yaap::JOIN_MARK;
	}
	else if (subquery->sublink_name == "ANY")
	{
		if (top_level_where && !negated)
			join_type = yaap::JOIN_SEMI;
		else
			join_type = yaap::JOIN_MARK;
	}
	else if (subquery->sublink_name == "ALL")
	{
		join_type = negated ? yaap::JOIN_SEMI : yaap::JOIN_ANTI;
	}
	else if (subquery->sublink_name == "ROWCOMPARE" ||
			 subquery->sublink_name == "EXPR" ||
			 subquery->sublink_name == "MULTIEXPR" ||
			 subquery->sublink_name == "ARRAY")
	{
		join_type = yaap::JOIN_SINGLE;
	}

	auto join = std::make_unique<yaap::LogicalComparisonJoin>(
		join_type, yaap::CorrelationMode::DEPENDENT);
	join->invert_result = (join_type == yaap::JOIN_MARK) ? negated : false;
	join->null_aware_mark = false;
	join->children.push_back(std::move(left));
	join->children.push_back(std::move(right));

	if (!subquery->children.empty())
	{
		auto outputs = CollectProducedOutputs(join->children[1].get(), &binder.SharedState());
		if (!outputs.empty())
		{
			std::set<size_t> matched_outputs;
			bool had_invalid_param = false;
			auto condition = RewriteSubqueryParams(
				std::move(subquery->children[0]), outputs, matched_outputs, had_invalid_param,
				&binder.GetTypeRegistry());
			if (had_invalid_param)
				throw yaap::UnsupportedQueryException("Invalid SubLink PARAM_SUBLINK column reference");
			if (condition && ExpressionContainsSubquery(condition.get()))
				throw yaap::UnsupportedQueryException("Unsupported nested subquery in subquery comparison condition");
			if (condition)
			{
				if (subquery->sublink_name == "ALL")
					condition = make_bool_test_case(negated ? IS_FALSE : IS_NOT_TRUE, std::move(condition));
				join->conditions.push_back(std::move(condition));
			}
		}
	}
	if (subquery->sublink_name == "ALL" && join->conditions.empty())
		throw yaap::UnsupportedQueryException("Unsupported ALL subquery without comparison condition");

	if (subquery->sublink_name == "ANY" && (negated || !top_level_where))
	{
		bool has_equality = false;
		bool keys_proven_not_null = true;
		for (const auto &condition : join->conditions)
		{
			if (!condition || condition->type != yaap::ExpressionType::BOUND_FUNCTION)
				continue;
			auto *function = static_cast<yaap::BoundFunctionExpression *>(condition.get());
			if (function->function_name != "=" || function->children.size() != 2 ||
				function->children[0]->type != yaap::ExpressionType::BOUND_COLUMN_REF ||
				function->children[1]->type != yaap::ExpressionType::BOUND_COLUMN_REF)
				continue;
			has_equality = true;
			keys_proven_not_null = keys_proven_not_null &&
				static_cast<yaap::BoundColumnRefExpression *>(function->children[0].get())->not_null &&
				static_cast<yaap::BoundColumnRefExpression *>(function->children[1].get())->not_null;
		}
		if (top_level_where && negated && !has_equality)
		{
			/* Non-equality `NOT (x op ANY (subq))` lowers to ANTI join with
			 * `(x op y) IS NOT FALSE` so any NULL comparison rejects the row. */
			join->join_type = yaap::JOIN_ANTI;
			join->invert_result = false;
			join->null_aware_mark = false;
			for (auto &condition : join->conditions)
				condition = make_bool_test_case(IS_NOT_FALSE, std::move(condition));
			if (join->conditions.empty())
				throw yaap::UnsupportedQueryException("Unsupported negated ANY subquery without condition");
		}
		else
		{
			join->null_aware_mark = !has_equality || !keys_proven_not_null;
		}
	}

	if (join->join_type == yaap::JOIN_MARK)
	{
		join->mark_index = binder.GenerateTableIndex();
	}

	std::set<size_t> left_tables;
	CollectOutputTables(join->children[0].get(), left_tables);
	join->correlated_columns = CollectCorrelatedColumnsFromPlan(join->children[1].get(), left_tables);
	if (!join->correlated_columns.empty())
	{
		join->any_join = (join->join_type == yaap::JOIN_MARK);
	}
	else
	{
		join->correlation_mode = yaap::CorrelationMode::NONE;
		join->any_join = false;
		if (subquery->sublink_name == "EXISTS" &&
			join->conditions.empty() &&
			join->children.size() == 2 &&
			join->children[1] != nullptr &&
			!yaap::IsSubplanProvablyAtMostOneRow(join->children[1].get()))
		{
			auto lim = std::make_unique<yaap::LogicalLimit>();
			lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(
				yaap::core::Value::Bigint(1));
			lim->children.push_back(std::move(join->children[1]));
			join->children[1] = std::move(lim);
		}
	}
	return join;
}


}  // namespace

namespace binder_detail {

static std::unique_ptr<yaap::Expression>
MakeIsTrueGuardExpr(std::unique_ptr<yaap::Expression> cond)
{
	auto c = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
	c->case_checks.push_back(yaap::CaseCheck{std::move(cond), MakeTypedBoolConst(true)});
	c->else_expr = MakeTypedBoolConst(false);
	return c;
}

static std::unique_ptr<yaap::Expression>
MakeIsNotTrueGuardExpr(std::unique_ptr<yaap::Expression> cond)
{
	auto c = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
	c->case_checks.push_back(yaap::CaseCheck{std::move(cond), MakeTypedBoolConst(false)});
	c->else_expr = MakeTypedBoolConst(true);
	return c;
}

static std::unique_ptr<yaap::Expression>
ConjoinGuardExprs(const yaap::Expression *lhs, std::unique_ptr<yaap::Expression> rhs)
{
	if (!rhs)
		return lhs ? lhs->Copy() : nullptr;
	if (!lhs)
		return rhs;
	auto conj = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::AND);
	conj->return_type = LogicalType::Boolean();
	conj->children.push_back(lhs->Copy());
	conj->children.push_back(std::move(rhs));
	return conj;
}

static bool
IsGuaranteedNonThrowingExpr(const yaap::Expression *expr) noexcept
{
	return yaap::core::IsGuaranteedNonThrowingExpr(
		expr, /*allow_window_ref=*/true, /*allow_single_table_i16_sum_i64=*/false);
}

bool
IsGuaranteedNonThrowingSubplan(const yaap::LogicalOperator *op) noexcept
{
	return yaap::IsSubplanGuaranteedNonThrowing(
		op,
		/*allow_single_join_if_at_most_one=*/false,
		/*allow_setop_and_cte=*/true);
}

static bool
IsNonThrowingEqualityFilter(const yaap::Expression *expr) noexcept
{
	if (!expr || expr->type != yaap::ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(expr);
	if (fn->function_name != "=" || fn->children.size() != 2)
		return false;
	return IsGuaranteedNonThrowingExpr(fn);
}

static std::unique_ptr<yaap::Expression>
WrapFilterWithGuardCase(const yaap::Expression &guard_expr,
						std::unique_ptr<yaap::Expression> pred)
{
	if (!pred || IsNonThrowingEqualityFilter(pred.get()) || IsGuaranteedNonThrowingExpr(pred.get()))
		return pred;
	auto c = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
	c->case_checks.push_back(yaap::CaseCheck{guard_expr.Copy(), std::move(pred)});
	c->else_expr = MakeTypedBoolConst(false);
	return c;
}

static std::unique_ptr<yaap::Expression>
WrapValueExprWithGuardCase(const yaap::Expression &guard_expr,
						   std::unique_ptr<yaap::Expression> expr)
{
	if (!expr || IsGuaranteedNonThrowingExpr(expr.get()) || !expr->return_type.IsValid())
		return expr;
	const LogicalType ret_lt = expr->return_type;
	auto c = std::make_unique<yaap::BoundCaseExpression>(ret_lt);
	c->case_checks.push_back(yaap::CaseCheck{guard_expr.Copy(), std::move(expr)});
	c->else_expr = std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(ret_lt));
	return c;
}

static void
InjectSubqueryBranchGuard(std::unique_ptr<yaap::LogicalOperator> &op,
						  const yaap::Expression &guard_expr)
{
	if (!op)
		return;
	auto wrap_with_guard_filter = [&](std::unique_ptr<yaap::LogicalOperator> &slot) {
		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(guard_expr.Copy());
		flt->children.push_back(std::move(slot));
		slot = std::move(flt);
	};
	const bool zero_col_guard = CollectColumnBindings(&guard_expr, {}).empty();
	switch (op->type)
	{
		case yaap::LogicalOperatorType::LOGICAL_PROJECTION:
		{
			auto *proj = static_cast<yaap::LogicalProjection *>(op.get());
			if (!proj->guards.is_onetime_gate && zero_col_guard)
			{
				for (auto &e : proj->expressions)
					e = WrapValueExprWithGuardCase(guard_expr, std::move(e));
			}
			for (auto &ch : op->children)
				InjectSubqueryBranchGuard(ch, guard_expr);
			return;
		}
		case yaap::LogicalOperatorType::LOGICAL_WINDOW:
			for (auto &ch : op->children)
				InjectSubqueryBranchGuard(ch, guard_expr);
			if (!op->children.empty() && op->children[0] && zero_col_guard)
				wrap_with_guard_filter(op->children[0]);
			return;
		case yaap::LogicalOperatorType::LOGICAL_SET_OPERATION:
			for (auto &ch : op->children)
				InjectSubqueryBranchGuard(ch, guard_expr);
			if (zero_col_guard)
				wrap_with_guard_filter(op);
			return;
		case yaap::LogicalOperatorType::LOGICAL_GET:
			for (auto &f : static_cast<yaap::LogicalGet *>(op.get())->filters)
				f = WrapFilterWithGuardCase(guard_expr, std::move(f));
			wrap_with_guard_filter(op);
			return;
		case yaap::LogicalOperatorType::LOGICAL_DUMMY:
		case yaap::LogicalOperatorType::LOGICAL_VALUES:
		case yaap::LogicalOperatorType::LOGICAL_CTE_REF:
		case yaap::LogicalOperatorType::LOGICAL_DELIM_GET:
			wrap_with_guard_filter(op);
			return;
		case yaap::LogicalOperatorType::LOGICAL_FILTER:
		{
			auto *flt = static_cast<yaap::LogicalFilter *>(op.get());
			for (auto &e : flt->expressions)
				e = WrapFilterWithGuardCase(guard_expr, std::move(e));
			if (!flt->children.empty())
				InjectSubqueryBranchGuard(flt->children[0], guard_expr);
			return;
		}
		case yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			if (IsGuaranteedNonThrowingSubplan(op.get()))
			{
				wrap_with_guard_filter(op);
				return;
			}
			for (auto &ch : op->children)
				InjectSubqueryBranchGuard(ch, guard_expr);
			return;
		case yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		{
			auto *j = static_cast<yaap::LogicalComparisonJoin *>(op.get());
			if (j->join_type == yaap::JOIN_INNER && IsGuaranteedNonThrowingSubplan(op.get()))
			{
				wrap_with_guard_filter(op);
				return;
			}
			for (auto &c : j->conditions)
				c = WrapFilterWithGuardCase(guard_expr, std::move(c));
			if (j->join_type == yaap::JOIN_INNER || j->join_type == yaap::JOIN_FULL)
			{
				for (auto &ch : j->children)
					InjectSubqueryBranchGuard(ch, guard_expr);
			}
			else if (j->join_type == yaap::JOIN_RIGHT)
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
		case yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			if (op->children.size() == 2)
			{
				InjectSubqueryBranchGuard(op->children[0], guard_expr);
				InjectSubqueryBranchGuard(op->children[1], guard_expr);
			}
			return;
		case yaap::LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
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

static bool
ContainsUnmaterializedAggOrWindow(const yaap::Expression *expr)
{
	if (!expr)
		return false;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_AGGREGATE:
		case yaap::ExpressionType::BOUND_SUBQUERY:
			return true;
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(expr);
			if (fn->winref != 0)
				return true;
			for (const auto &ch : fn->children)
				if (ContainsUnmaterializedAggOrWindow(ch.get()))
					return true;
			return ContainsUnmaterializedAggOrWindow(fn->filter_expr.get());
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression *>(expr)->children)
				if (ContainsUnmaterializedAggOrWindow(ch.get()))
					return true;
			return false;
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto *c = static_cast<const yaap::BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (ContainsUnmaterializedAggOrWindow(chk.when_expr.get()) ||
					ContainsUnmaterializedAggOrWindow(chk.then_expr.get()))
					return true;
			}
			return ContainsUnmaterializedAggOrWindow(c->else_expr.get());
		}
		case yaap::ExpressionType::BOUND_CAST:
			return ContainsUnmaterializedAggOrWindow(
				static_cast<const yaap::BoundCastExpression *>(expr)->child.get());
		default:
			return false;
	}
}

static bool
IsStrictNonValidatingCast(const yaap::BoundCastExpression *cast) noexcept
{
	if (!cast || cast->try_cast) return false;
	if (!cast->bound_fn.IsValid()) return true;
	const bool is_strict = cast->bound_fn.IsNative()
		? !yaap::core::IsNativeNonStrictKernel(cast->bound_fn.native_kernel_id, cast->bound_fn.bind_data)
		: cast->bound_fn.properties.default_null_behavior;
	return is_strict && !cast->bound_fn.properties.validates_const_args_on_null;
}

static bool
IsStrictNonValidatingFunction(const yaap::BoundFunctionExpression *fn) noexcept
{
	if (!fn || fn->winref != 0 || fn->filter_expr != nullptr ||
		!fn->bound_fn.IsValid() || fn->function_name.rfind("__", 0) == 0)
		return false;
	const bool is_strict = fn->bound_fn.IsNative()
		? !yaap::core::IsNativeNonStrictKernel(fn->bound_fn.native_kernel_id, fn->bound_fn.bind_data)
		: fn->bound_fn.properties.default_null_behavior;
	const bool non_volatile = fn->bound_fn.properties.deterministic ||
		(fn->bound_fn.properties.env_deps & yaap::core::kFuncEnvDepSessionGuc) != 0;
	return is_strict && non_volatile && !fn->bound_fn.properties.validates_const_args_on_null;
}

static bool
IsDeterministicZeroColTree(const yaap::Expression *e, int depth = 0) noexcept
{
	if (!e || depth > 16) return false;
	switch (e->type)
	{
		case yaap::ExpressionType::BOUND_CONSTANT:
			return true;
		case yaap::ExpressionType::BOUND_CAST:
		{
			const auto *cast = static_cast<const yaap::BoundCastExpression *>(e);
			if (cast->bound_fn.IsValid() && !cast->bound_fn.properties.deterministic &&
				(cast->bound_fn.properties.env_deps & yaap::core::kFuncEnvDepSessionGuc) == 0)
				return false;
			return IsDeterministicZeroColTree(cast->child.get(), depth + 1);
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(e);
			if (fn->winref != 0 || fn->filter_expr != nullptr ||
				fn->function_name.rfind("__", 0) == 0 || !fn->bound_fn.IsValid() ||
				(!fn->bound_fn.properties.deterministic &&
				 (fn->bound_fn.properties.env_deps & yaap::core::kFuncEnvDepSessionGuc) == 0))
				return false;
			for (const auto &ch : fn->children)
				if (!IsDeterministicZeroColTree(ch.get(), depth + 1)) return false;
			return true;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression *>(e)->children)
				if (!IsDeterministicZeroColTree(ch.get(), depth + 1)) return false;
			return true;
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto *c = static_cast<const yaap::BoundCaseExpression *>(e);
			for (const auto &chk : c->case_checks)
				if (!IsDeterministicZeroColTree(chk.when_expr.get(), depth + 1) ||
					!IsDeterministicZeroColTree(chk.then_expr.get(), depth + 1))
					return false;
			return !c->else_expr || IsDeterministicZeroColTree(c->else_expr.get(), depth + 1);
		}
		default:
			return false;
	}
}

static bool IsSafeZeroColGuardOperand(const yaap::Expression *e, int depth = 0) noexcept;

static bool
IsGuaranteedZeroColNullExpr(const yaap::Expression *e, int depth = 0) noexcept
{
	if (!e || depth > 16) return false;
	switch (e->type)
	{
		case yaap::ExpressionType::BOUND_CONSTANT:
			return static_cast<const yaap::BoundConstantExpression *>(e)->IsNull();
		case yaap::ExpressionType::BOUND_CAST:
		{
			const auto *cast = static_cast<const yaap::BoundCastExpression *>(e);
			return IsStrictNonValidatingCast(cast) &&
				   IsGuaranteedZeroColNullExpr(cast->child.get(), depth + 1);
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(e);
			if (!IsStrictNonValidatingFunction(fn) || fn->children.empty()) return false;
			bool any_null_child = false;
			for (const auto &ch : fn->children)
			{
				if (!IsSafeZeroColGuardOperand(ch.get(), depth + 1)) return false;
				if (IsGuaranteedZeroColNullExpr(ch.get(), depth + 1)) any_null_child = true;
			}
			return any_null_child;
		}
		default:
			return false;
	}
}

static bool
IsSafeZeroColGuardOperand(const yaap::Expression *e, int depth) noexcept
{
	if (!e || depth > 16 || !IsDeterministicZeroColTree(e, depth)) return false;
	return IsGuaranteedNonThrowingExpr(e) || IsGuaranteedZeroColNullExpr(e, depth + 1);
}

static bool
PromoteScalarSubqueryExpressionImpl(std::unique_ptr<yaap::Expression> &expression,
									std::unique_ptr<yaap::LogicalOperator> &plan,
									QueryBinder &binder,
									const yaap::Expression *active_guard)
{
	if (!expression)
		return false;

	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			bool promoted = false;
			auto *fn = static_cast<yaap::BoundFunctionExpression *>(expression.get());
			if (fn->function_name == "coalesce" ||
				fn->bound_fn.native_kernel_id == yaap::core::NativeKernelId::kCoalesce)
			{
				std::unique_ptr<yaap::Expression> running_guard =
					active_guard ? active_guard->Copy() : nullptr;
				for (auto &c : fn->children)
				{
					promoted = PromoteScalarSubqueryExpressionImpl(
						c, plan, binder, running_guard.get()) || promoted;
					if (c)
					{
						if (ExpressionContainsSubquery(c.get()))
							throw yaap::UnsupportedQueryException("Unsupported unlowered subquery inside COALESCE");
						running_guard = ConjoinGuardExprs(
							running_guard.get(),
							MakeNullCheckExpr(/*invert=*/false, c->Copy()));
					}
				}
				return promoted;
			}
			if (fn->winref != 0 && fn->filter_expr != nullptr)
			{
				std::unique_ptr<yaap::Expression> elem_guard =
					active_guard ? active_guard->Copy() : nullptr;
				promoted = PromoteScalarSubqueryExpressionImpl(
					fn->filter_expr, plan, binder, elem_guard.get()) || promoted;
				if (fn->filter_expr)
				{
					if (ExpressionContainsSubquery(fn->filter_expr.get()))
						throw yaap::UnsupportedQueryException("Unsupported unlowered subquery inside window FILTER");
					elem_guard = ConjoinGuardExprs(
						elem_guard.get(), MakeIsTrueGuardExpr(fn->filter_expr->Copy()));
				}
				for (auto &c : fn->children)
					promoted = PromoteScalarSubqueryExpressionImpl(
						c, plan, binder, elem_guard.get()) || promoted;
				return promoted;
			}
			if (fn->function_name == "__deferred_nullif" && fn->children.size() == 2)
			{
				PromoteScalarSubqueryExpressionImpl(fn->children[0], plan, binder, active_guard);
				std::unique_ptr<yaap::Expression> rhs_guard =
					active_guard ? active_guard->Copy() : nullptr;
				if (fn->children[0] && IsSafeZeroColGuardOperand(fn->children[0].get()))
				{
					rhs_guard = ConjoinGuardExprs(
						rhs_guard.get(),
						MakeNullCheckExpr(/*invert=*/true, fn->children[0]->Copy()));
				}
				PromoteScalarSubqueryExpressionImpl(fn->children[1], plan, binder, rhs_guard.get());
				const uint32_t opfuncid = static_cast<uint32_t>(fn->bound_fn.bind_data.i32);
				const uint32_t inputcollid = static_cast<uint32_t>(fn->bound_fn.bind_data.i64);
				const bool reconcile_untyped = (fn->bound_fn.bind_data.flags != 0);
				expression = ExpandNullIfCase(
					std::move(fn->children[0]),
					std::move(fn->children[1]),
					opfuncid,
					inputcollid,
					reconcile_untyped,
					fn->return_type,
					binder.GetTypeRegistry());
				return true;
			}
			static constexpr const char kDeferredSaopPrefix[] = "__deferred_saop:";
			static constexpr size_t kDeferredSaopPrefixLen = sizeof(kDeferredSaopPrefix) - 1;
			if (fn->function_name.rfind(kDeferredSaopPrefix, 0) == 0 && !fn->children.empty())
			{
				for (auto &ch : fn->children)
				{
					if (ExpressionContainsSubquery(ch.get()))
						PromoteScalarSubqueryExpressionImpl(ch, plan, binder, active_guard);
				}
				const std::string opname = fn->function_name.substr(kDeferredSaopPrefixLen);
				const bool use_or = (fn->bound_fn.bind_data.flags != 0);
				const uint32_t opfuncid = static_cast<uint32_t>(fn->bound_fn.bind_data.i32);
				const uint32_t inputcollid = static_cast<uint32_t>(fn->bound_fn.bind_data.i64);
				auto lhs = std::move(fn->children[0]);
				std::vector<std::unique_ptr<yaap::Expression>> elems;
				elems.reserve(fn->children.size() - 1);
				for (size_t i = 1; i < fn->children.size(); ++i)
					elems.push_back(std::move(fn->children[i]));
				expression = ExpandScalarArrayOp(
					std::move(lhs),
					std::move(elems),
					use_or,
					opname,
					opfuncid,
					inputcollid,
					binder.GetTypeRegistry());
				PromoteScalarSubqueryExpressionImpl(expression, plan, binder, active_guard);
				return true;
			}

			const bool strict_non_val_fn = IsStrictNonValidatingFunction(fn);
			for (size_t i = 0; i < fn->children.size(); ++i)
			{
				if (strict_non_val_fn && ExpressionContainsSubquery(fn->children[i].get()))
				{
					std::unique_ptr<yaap::Expression> child_guard =
						active_guard ? active_guard->Copy() : nullptr;
					for (size_t j = 0; j < fn->children.size(); ++j)
					{
						if (j != i && fn->children[j] &&
							IsSafeZeroColGuardOperand(fn->children[j].get()))
						{
							child_guard = ConjoinGuardExprs(
								child_guard.get(),
								MakeNullCheckExpr(/*invert=*/true, fn->children[j]->Copy()));
						}
					}
					promoted = PromoteScalarSubqueryExpressionImpl(
						fn->children[i], plan, binder, child_guard.get()) || promoted;
				}
				else
				{
					promoted = PromoteScalarSubqueryExpressionImpl(
						fn->children[i], plan, binder, active_guard) || promoted;
				}
			}
			if (fn->filter_expr)
				promoted = PromoteScalarSubqueryExpressionImpl(fn->filter_expr, plan, binder, active_guard) || promoted;

			if (fn->function_name == "__deferred_distinct_from" && fn->children.size() == 1)
			{
				expression = ExpandDistinctExprCase(std::move(fn->children[0]));
				return true;
			}
			if (fn->function_name == "__deferred_row_compare")
			{
				if (fn->bound_fn.host_payload.size() < sizeof(int32_t) + sizeof(uint32_t) ||
					(fn->children.size() % 2) != 0)
					return false;
				int32_t cmptype = 0;
				uint32_t n_pairs = 0;
				std::memcpy(&cmptype, fn->bound_fn.host_payload.data(), sizeof(cmptype));
				std::memcpy(&n_pairs, fn->bound_fn.host_payload.data() + sizeof(cmptype), sizeof(n_pairs));
				const size_t expected_bytes = sizeof(cmptype) + sizeof(n_pairs) +
					static_cast<size_t>(n_pairs) * sizeof(RowComparePairMeta);
				if (n_pairs == 0 || fn->children.size() != static_cast<size_t>(n_pairs) * 2 ||
					fn->bound_fn.host_payload.size() != expected_bytes)
					return false;
				std::vector<RowComparePairMeta> pairs(n_pairs);
				std::memcpy(pairs.data(),
							fn->bound_fn.host_payload.data() + sizeof(cmptype) + sizeof(n_pairs),
							static_cast<size_t>(n_pairs) * sizeof(RowComparePairMeta));
				std::vector<std::unique_ptr<yaap::Expression>> largs;
				std::vector<std::unique_ptr<yaap::Expression>> rargs;
				largs.reserve(n_pairs);
				rargs.reserve(n_pairs);
				for (uint32_t i = 0; i < n_pairs; ++i)
				{
					largs.push_back(std::move(fn->children[i * 2]));
					rargs.push_back(std::move(fn->children[i * 2 + 1]));
				}
				expression = ExpandRowCompareExpr(
					cmptype, pairs, largs, rargs, binder.GetTypeRegistry());
				return true;
			}
			return promoted;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			bool promoted = false;
			auto *agg = static_cast<yaap::BoundAggregateExpression *>(expression.get());
			std::unique_ptr<yaap::Expression> elem_guard =
				active_guard ? active_guard->Copy() : nullptr;
			if (agg->filter_expr)
			{
				promoted = PromoteScalarSubqueryExpressionImpl(
					agg->filter_expr, plan, binder, elem_guard.get()) || promoted;
				if (agg->filter_expr)
				{
					if (ExpressionContainsSubquery(agg->filter_expr.get()))
						throw yaap::UnsupportedQueryException("Unsupported unlowered subquery inside aggregate FILTER");
					elem_guard = ConjoinGuardExprs(
						elem_guard.get(), MakeIsTrueGuardExpr(agg->filter_expr->Copy()));
				}
			}
			for (auto &c : agg->children)
				promoted = PromoteScalarSubqueryExpressionImpl(c, plan, binder, elem_guard.get()) || promoted;
			for (auto &ok : agg->order_by)
				promoted = PromoteScalarSubqueryExpressionImpl(ok.expr, plan, binder, elem_guard.get()) || promoted;
			for (auto &da : agg->direct_args)
				promoted = PromoteScalarSubqueryExpressionImpl(da, plan, binder, active_guard) || promoted;
			return promoted;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			bool promoted = false;
			auto *conj = static_cast<yaap::BoundConjunctionExpression *>(expression.get());
			if (conj->conjunction_kind == yaap::ConjunctionKind::AND ||
				conj->conjunction_kind == yaap::ConjunctionKind::OR)
			{
				const bool is_and = (conj->conjunction_kind == yaap::ConjunctionKind::AND);
				std::unique_ptr<yaap::Expression> running_guard =
					active_guard ? active_guard->Copy() : nullptr;
				for (size_t i = 0; i < conj->children.size(); ++i)
				{
					auto &c = conj->children[i];
					if (ExpressionContainsSubquery(c.get()))
					{
						std::unique_ptr<yaap::Expression> child_guard =
							running_guard ? running_guard->Copy() : nullptr;
						for (size_t j = i + 1; j < conj->children.size(); ++j)
						{
							const auto &sib = conj->children[j];
							if (sib && IsSafeZeroColGuardOperand(sib.get()))
							{
								auto sib_guard = is_and
									? std::unique_ptr<yaap::Expression>(
										  MakeBoolIsFalseExpr(/*invert=*/true, sib->Copy()))
									: MakeIsNotTrueGuardExpr(sib->Copy());
								child_guard = ConjoinGuardExprs(
									child_guard.get(), std::move(sib_guard));
							}
						}
						promoted = PromoteScalarSubqueryExpressionImpl(
							c, plan, binder, child_guard.get()) || promoted;
					}
					else
					{
						promoted = PromoteScalarSubqueryExpressionImpl(
							c, plan, binder, running_guard.get()) || promoted;
					}
					if (c)
					{
						if (ExpressionContainsSubquery(c.get()))
							throw yaap::UnsupportedQueryException("Unsupported unlowered subquery inside conjunction");
						auto step_guard = is_and
							? std::unique_ptr<yaap::Expression>(
								  MakeBoolIsFalseExpr(/*invert=*/true, c->Copy()))
							: MakeIsNotTrueGuardExpr(c->Copy());
						running_guard = ConjoinGuardExprs(running_guard.get(), std::move(step_guard));
					}
				}
				return promoted;
			}
			for (auto &c : conj->children)
				promoted = PromoteScalarSubqueryExpressionImpl(c, plan, binder, active_guard) || promoted;
			return promoted;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			bool promoted = false;
			auto *c = static_cast<yaap::BoundCaseExpression *>(expression.get());
			std::unique_ptr<yaap::Expression> running_guard =
				active_guard ? active_guard->Copy() : nullptr;
			for (auto &chk : c->case_checks)
			{
				promoted = PromoteScalarSubqueryExpressionImpl(
					chk.when_expr, plan, binder, running_guard.get()) || promoted;
				if (chk.when_expr && ExpressionContainsSubquery(chk.when_expr.get()))
					throw yaap::UnsupportedQueryException("Unsupported unlowered subquery inside CASE WHEN");
				std::unique_ptr<yaap::Expression> then_guard = chk.when_expr
					? ConjoinGuardExprs(running_guard.get(), MakeIsTrueGuardExpr(chk.when_expr->Copy()))
					: (running_guard ? running_guard->Copy() : nullptr);
				promoted = PromoteScalarSubqueryExpressionImpl(
					chk.then_expr, plan, binder, then_guard.get()) || promoted;
				if (chk.when_expr)
					running_guard = ConjoinGuardExprs(
						running_guard.get(), MakeIsNotTrueGuardExpr(chk.when_expr->Copy()));
			}
			if (c->else_expr)
				promoted = PromoteScalarSubqueryExpressionImpl(
					c->else_expr, plan, binder, running_guard.get()) || promoted;
			return promoted;
		}
		case yaap::ExpressionType::BOUND_CAST:
			return PromoteScalarSubqueryExpressionImpl(
				static_cast<yaap::BoundCastExpression *>(expression.get())->child,
				plan, binder, active_guard);
		case yaap::ExpressionType::BOUND_SUBQUERY:
		{
			auto *subquery = static_cast<yaap::BoundSubqueryExpression *>(expression.get());
			if (!subquery->subquery_plan)
				return false;
			if (subquery->sublink_type == 0 || subquery->sublink_type == 2)
			{
				if (!plan)
					plan = std::make_unique<yaap::LogicalDummyScan>(binder.GenerateTableIndex());
				std::unique_ptr<yaap::Expression> guard_expr;
				const bool mark_may_throw =
					!IsGuaranteedNonThrowingSubplan(subquery->subquery_plan.get()) ||
					(!subquery->children.empty() && !IsGuaranteedNonThrowingExpr(subquery->children[0].get()));
				if (active_guard != nullptr && mark_may_throw)
				{
					guard_expr = RewriteToProducedBinding(plan.get(), active_guard->Copy(), &binder.SharedState());
					if (!guard_expr || ContainsUnmaterializedAggOrWindow(guard_expr.get()))
						throw yaap::UnsupportedQueryException(
							"Unsupported conditional mark subquery guard");
					InjectSubqueryBranchGuard(subquery->subquery_plan, *guard_expr);
				}
				auto join_plan = BuildDependentJoin(binder, std::move(plan), subquery, false);
				auto *join = static_cast<yaap::LogicalComparisonJoin *>(join_plan.get());
				if (!join->mark_index.has_value())
					return false;
				if (guard_expr != nullptr)
				{
					for (auto &cond : join->conditions)
						cond = WrapFilterWithGuardCase(*guard_expr, std::move(cond));
					if (join->IsDependent())
					{
						std::set<size_t> guard_left_tables;
						CollectOutputTables(join_plan->children[0].get(), guard_left_tables);
						if (!CollectColumnBindings(guard_expr.get(), guard_left_tables).empty())
							join->has_branch_guard = true;
					}
					else if (join_plan->children.size() == 2 && join_plan->children[1] &&
							 CollectColumnBindings(guard_expr.get(), {}).empty())
					{
						auto flt = std::make_unique<yaap::LogicalFilter>();
						flt->expressions.push_back(guard_expr->Copy());
						flt->children.push_back(std::move(join_plan->children[1]));
						join_plan->children[1] = std::move(flt);
					}
				}
				expression = std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{*join->mark_index, yaap::ProjectionIndex{0}},
					"subquery", "mark", LogicalType::Boolean());
				plan = std::move(join_plan);
				return true;
			}
			if (subquery->sublink_type != 3 &&
				subquery->sublink_type != 4 &&
				subquery->sublink_type != 5 &&
				subquery->sublink_type != static_cast<int>(ARRAY_SUBLINK))
				return false;

			auto outputs = CollectProducedOutputs(subquery->subquery_plan.get(), &binder.SharedState());
			const bool is_rowcompare = (subquery->sublink_type == static_cast<int>(ROWCOMPARE_SUBLINK));
			if (is_rowcompare ? (outputs.empty() || subquery->children.empty())
							  : (outputs.size() != 1))
				return false;

			std::unique_ptr<yaap::Expression> replacement_expr;
			if (is_rowcompare)
			{
				std::set<size_t> matched_outputs;
				bool had_invalid_param = false;
				replacement_expr = RewriteSubqueryParams(
					std::move(subquery->children[0]), outputs, matched_outputs, had_invalid_param,
					&binder.GetTypeRegistry());
				if (!replacement_expr || had_invalid_param || matched_outputs.size() != outputs.size())
					return false;
			}
			else
			{
				auto output = outputs.front();
				const LogicalType col_lt = output.logical_type.IsValid()
					? output.logical_type
					: expression->return_type;
				replacement_expr = std::make_unique<yaap::BoundColumnRefExpression>(
					output.binding, "subquery", output.name, col_lt);
				/*
				 * Preserve the binding-time type/bank invariant: enclosing
				 * expressions (host arg codecs, COALESCE/CASE output banks,
				 * comparison kernels) were already bound against
				 * expression->return_type, so never silently swap banks.
				 */
				const LogicalType &expected_lt = expression->return_type;
				if (expected_lt.IsValid() &&
					expected_lt.id != LogicalTypeId::UNTYPED_NULL &&
					col_lt.IsValid() &&
					(col_lt.id != expected_lt.id ||
					 col_lt.StoragePhysicalType() != expected_lt.StoragePhysicalType() ||
					 (col_lt.id == LogicalTypeId::DECIMAL &&
					  col_lt.scale != expected_lt.scale)))
				{
					replacement_expr = CastOrAdoptType(
						std::move(replacement_expr), expected_lt, binder.GetTypeRegistry());
				}
			}

			auto subquery_plan = std::move(subquery->subquery_plan);

			if (!plan)
				plan = std::make_unique<yaap::LogicalDummyScan>(binder.GenerateTableIndex());

			const bool is_array_sublink =
				(subquery->sublink_type == static_cast<int>(ARRAY_SUBLINK));
			const bool need_branch_guard =
				active_guard != nullptr &&
				((!is_array_sublink && !yaap::IsSubplanProvablyAtMostOneRow(subquery_plan.get())) ||
				 !IsGuaranteedNonThrowingSubplan(subquery_plan.get()));
			bool guard_has_outer_refs = false;
			std::unique_ptr<yaap::Expression> zero_col_root_guard;
			if (need_branch_guard)
			{
				auto guard_expr = RewriteToProducedBinding(plan.get(), active_guard->Copy(), &binder.SharedState());
				if (!guard_expr || ContainsUnmaterializedAggOrWindow(guard_expr.get()))
					throw yaap::UnsupportedQueryException(
						"Unsupported conditional scalar subquery guard");
				std::set<size_t> guard_left_tables;
				CollectOutputTables(plan.get(), guard_left_tables);
				guard_has_outer_refs =
					!CollectColumnBindings(guard_expr.get(), guard_left_tables).empty();
				InjectSubqueryBranchGuard(subquery_plan, *guard_expr);
				if (!is_array_sublink && CollectColumnBindings(guard_expr.get(), {}).empty())
					zero_col_root_guard = std::move(guard_expr);
			}

			auto join = std::make_unique<yaap::LogicalComparisonJoin>(
				yaap::JOIN_SINGLE, yaap::CorrelationMode::DEPENDENT);
			join->has_branch_guard = guard_has_outer_refs;
			join->children.push_back(std::move(plan));
			join->children.push_back(std::move(subquery_plan));
			std::set<size_t> left_tables;
			CollectOutputTables(join->children[0].get(), left_tables);
			join->correlated_columns = CollectCorrelatedColumnsFromPlan(join->children[1].get(), left_tables);
			if (join->correlated_columns.empty())
			{
				join->correlation_mode = yaap::CorrelationMode::NONE;
				join->any_join = false;
				join->has_branch_guard = false;
				if (zero_col_root_guard != nullptr)
				{
					auto flt = std::make_unique<yaap::LogicalFilter>();
					flt->expressions.push_back(std::move(zero_col_root_guard));
					flt->children.push_back(std::move(join->children[1]));
					join->children[1] = std::move(flt);
				}
			}
			plan = std::move(join);
			if (is_rowcompare)
				PromoteScalarSubqueryExpressionImpl(replacement_expr, plan, binder, active_guard);
			expression = std::move(replacement_expr);
			return true;
		}
		default:
			return false;
	}
}

bool
PromoteScalarSubqueryExpression(std::unique_ptr<yaap::Expression> &expression,
								std::unique_ptr<yaap::LogicalOperator> &plan,
								QueryBinder &binder)
{
	return PromoteScalarSubqueryExpressionImpl(expression, plan, binder, nullptr);
}

bool
PromoteScalarSubqueryExpressionWithGuard(std::unique_ptr<yaap::Expression> &expression,
										 std::unique_ptr<yaap::LogicalOperator> &plan,
										 QueryBinder &binder,
										 const yaap::Expression *active_guard)
{
	return PromoteScalarSubqueryExpressionImpl(expression, plan, binder, active_guard);
}



std::unique_ptr<yaap::LogicalOperator>
BindFilterWithSubqueries(QueryBinder &binder,
						 std::unique_ptr<yaap::LogicalOperator> plan,
						 std::unique_ptr<yaap::Expression> filter_expr,
						 bool allow_onetime_gate)
{
	std::vector<std::unique_ptr<yaap::Expression>> conjuncts;
	std::function<void(std::unique_ptr<yaap::Expression>)> flatten_and =
		[&](std::unique_ptr<yaap::Expression> expr) {
			if (expr && expr->type == yaap::ExpressionType::BOUND_CONJUNCTION &&
				static_cast<yaap::BoundConjunctionExpression *>(expr.get())->conjunction_kind == yaap::ConjunctionKind::AND)
			{
				for (auto &ch : static_cast<yaap::BoundConjunctionExpression *>(expr.get())->children)
					flatten_and(std::move(ch));
				return;
			}
			if (expr)
				conjuncts.push_back(std::move(expr));
		};
	flatten_and(std::move(filter_expr));



	std::set<size_t> plan_tables;
	if (allow_onetime_gate && plan != nullptr)
	{
		CollectOutputTables(plan.get(), plan_tables);
		binder.CollectOuterScopeTables(plan_tables);
	}

	auto expr_needs_per_row_eval = [&](auto &&self, const yaap::Expression *e) -> bool {
		if (!e)
			return false;
		switch (e->type)
		{
			case yaap::ExpressionType::BOUND_COLUMN_REF:
			case yaap::ExpressionType::BOUND_AGGREGATE:
				return true;
			case yaap::ExpressionType::BOUND_FUNCTION:
			{
				const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(e);
				if (fn->winref != 0)
					return true;
				if (fn->bound_fn.IsValid() &&
					!fn->bound_fn.properties.deterministic &&
					(fn->bound_fn.properties.env_deps & yaap::core::kFuncEnvDepSessionGuc) == 0)
				{
					return true;
				}
				for (const auto &ch : fn->children)
					if (self(self, ch.get()))
						return true;
				return self(self, fn->filter_expr.get());
			}
			case yaap::ExpressionType::BOUND_SUBQUERY:
			{
				const auto *sq = static_cast<const yaap::BoundSubqueryExpression *>(e);
				for (const auto &ch : sq->children)
					if (self(self, ch.get()))
						return true;
				if (sq->subquery_plan &&
					!CollectCorrelatedColumnsFromPlan(sq->subquery_plan.get(), plan_tables).empty())
					return true;
				return false;
			}
			case yaap::ExpressionType::BOUND_CONJUNCTION:
				for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression *>(e)->children)
					if (self(self, ch.get()))
						return true;
				return false;
			case yaap::ExpressionType::BOUND_CASE:
			{
				const auto *c = static_cast<const yaap::BoundCaseExpression *>(e);
				for (const auto &chk : c->case_checks)
					if (self(self, chk.when_expr.get()) || self(self, chk.then_expr.get()))
						return true;
				return self(self, c->else_expr.get());
			}
			case yaap::ExpressionType::BOUND_CAST:
			{
				const auto *cast = static_cast<const yaap::BoundCastExpression *>(e);
				if (cast->bound_fn.IsValid() &&
					!cast->bound_fn.properties.deterministic &&
					(cast->bound_fn.properties.env_deps & yaap::core::kFuncEnvDepSessionGuc) == 0)
				{
					return true;
				}
				return self(self, cast->child.get());
			}
			default:
				return false;
		}
	};

	auto apply_subq_conjuncts = [&](std::unique_ptr<yaap::LogicalOperator> target_plan,
									std::vector<std::unique_ptr<yaap::Expression>> &subqs) {
		std::vector<std::unique_ptr<yaap::Expression>> rem;
		for (auto &ce : subqs)
		{
			auto *top_subq = ExtractTopLevelSubquery(ce.get());
			if (top_subq)
			{
				const bool negated = IsNotConjunction(ce.get());
				target_plan = BuildDependentJoin(binder, std::move(target_plan), top_subq, negated, true);
				continue;
			}
			if (!rem.empty())
			{
				std::vector<std::unique_ptr<yaap::Expression>> safe_early;
				std::vector<std::unique_ptr<yaap::Expression>> deferred_throwing;
				for (auto &re : rem)
				{
					if (yaap::core::IsGuaranteedNonThrowingExpr(
							re.get(), /*allow_window_ref=*/true, /*allow_single_table_i16_sum_i64=*/false))
						safe_early.push_back(std::move(re));
					else
						deferred_throwing.push_back(std::move(re));
				}
				rem = std::move(deferred_throwing);
				if (!safe_early.empty())
				{
					auto filter = std::make_unique<yaap::LogicalFilter>();
					filter->expressions = std::move(safe_early);
					filter->children.push_back(std::move(target_plan));
					target_plan = std::move(filter);
				}
			}
			PromoteScalarSubqueryExpression(ce, target_plan, binder);
			rem.push_back(std::move(ce));
		}
		if (!rem.empty())
		{
			auto filter = std::make_unique<yaap::LogicalFilter>();
			filter->expressions = std::move(rem);
			filter->children.push_back(std::move(target_plan));
			target_plan = std::move(filter);
		}
		return target_plan;
	};

	const bool can_use_onetime_gate =
		allow_onetime_gate &&
		plan != nullptr &&
		plan->type != yaap::LogicalOperatorType::LOGICAL_DUMMY;

	std::vector<std::unique_ptr<yaap::Expression>> onetime_pure_filters;
	std::vector<std::unique_ptr<yaap::Expression>> onetime_subq_conjuncts;
	std::vector<std::unique_ptr<yaap::Expression>> pure_filters;
	std::vector<std::unique_ptr<yaap::Expression>> subq_conjuncts;

	for (auto &ce : conjuncts)
	{
		const bool has_subq = ExpressionContainsSubquery(ce.get());
		const bool is_onetime = can_use_onetime_gate &&
			!expr_needs_per_row_eval(expr_needs_per_row_eval, ce.get());
		if (has_subq)
		{
			if (is_onetime)
				onetime_subq_conjuncts.push_back(std::move(ce));
			else
				subq_conjuncts.push_back(std::move(ce));
		}
		else
		{
			/* Still expand any __deferred_* functions on pure conjuncts. */
			PromoteScalarSubqueryExpression(ce, plan, binder);
			if (is_onetime)
				onetime_pure_filters.push_back(std::move(ce));
			else
				pure_filters.push_back(std::move(ce));
		}
	}

	if (onetime_subq_conjuncts.empty() && !onetime_pure_filters.empty())
	{
		bool all_onetime_pure_non_throwing = true;
		for (const auto &op : onetime_pure_filters)
		{
			if (!IsGuaranteedNonThrowingExpr(op.get()))
			{
				all_onetime_pure_non_throwing = false;
				break;
			}
		}
		if (all_onetime_pure_non_throwing && IsGuaranteedNonThrowingSubplan(plan.get()))
		{
			for (auto &op : onetime_pure_filters)
				pure_filters.push_back(std::move(op));
			onetime_pure_filters.clear();
		}
	}

	if (!subq_conjuncts.empty() && !pure_filters.empty())
	{
		std::vector<std::unique_ptr<yaap::Expression>> early_pure;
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
		auto filter = std::make_unique<yaap::LogicalFilter>();
		filter->expressions = std::move(pure_filters);
		filter->children.push_back(std::move(plan));
		plan = std::move(filter);
	}

	plan = apply_subq_conjuncts(std::move(plan), subq_conjuncts);

	if (!onetime_subq_conjuncts.empty() || !onetime_pure_filters.empty())
	{
		std::unique_ptr<yaap::LogicalOperator> gate_plan =
			std::make_unique<yaap::LogicalDummyScan>(binder.GenerateTableIndex());
		if (!onetime_pure_filters.empty())
		{
			auto gflt = std::make_unique<yaap::LogicalFilter>();
			gflt->expressions = std::move(onetime_pure_filters);
			gflt->children.push_back(std::move(gate_plan));
			gate_plan = std::move(gflt);
		}
		if (!onetime_subq_conjuncts.empty())
			gate_plan = apply_subq_conjuncts(std::move(gate_plan), onetime_subq_conjuncts);
		auto gproj = std::make_unique<yaap::LogicalProjection>(binder.GenerateTableIndex());
		gproj->guards.is_onetime_gate = true;
		gproj->expressions.push_back(MakeTypedBoolConst(true));
		gproj->output_names.push_back("__yaap_onetime_gate");
		gproj->children.push_back(std::move(gate_plan));

		std::unique_ptr<yaap::LogicalOperator> *gate_slot = &plan;
		while (*gate_slot != nullptr &&
			   (*gate_slot)->children.size() == 1 &&
			   (*gate_slot)->children[0] != nullptr &&
			   ((*gate_slot)->type == yaap::LogicalOperatorType::LOGICAL_FILTER ||
				(*gate_slot)->type == yaap::LogicalOperatorType::LOGICAL_ORDER ||
				(*gate_slot)->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION))
		{
			gate_slot = &(*gate_slot)->children[0];
		}

		auto is_explicit_onetime_gate = [](const yaap::LogicalOperator *op) noexcept {
			return op != nullptr &&
				   op->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION &&
				   static_cast<const yaap::LogicalProjection *>(op)->guards.is_onetime_gate;
		};
		if (*gate_slot != nullptr &&
			(*gate_slot)->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
			(*gate_slot)->children.size() == 2 &&
			is_explicit_onetime_gate((*gate_slot)->children[1].get()))
		{
			/*
			 * An inner simple subquery without a pull-up barrier was pulled up
			 * by PostgreSQL ahead of the outer WHERE clause, so its One-Time
			 * Filter evaluates first and gates the outer One-Time Filter.
			 */
			auto *inner_gate_proj =
				static_cast<yaap::LogicalProjection *>((*gate_slot)->children[1].get());
			const bool combined_preserve =
				inner_gate_proj->guards.preserve_throwing_expressions ||
				gproj->guards.preserve_throwing_expressions;
			auto gate_cp = std::make_unique<yaap::LogicalCrossProduct>();
			gate_cp->children.push_back(std::move((*gate_slot)->children[1]));
			gate_cp->children.push_back(std::move(gproj));

			auto combined_gproj =
				std::make_unique<yaap::LogicalProjection>(binder.GenerateTableIndex());
			combined_gproj->guards.is_onetime_gate = true;
			combined_gproj->guards.preserve_throwing_expressions = combined_preserve;
			combined_gproj->expressions.push_back(MakeTypedBoolConst(true));
			combined_gproj->output_names.push_back("__yaap_onetime_gate");
			combined_gproj->children.push_back(std::move(gate_cp));
			(*gate_slot)->children[1] = std::move(combined_gproj);
		}
		else
		{
			auto cp = std::make_unique<yaap::LogicalCrossProduct>();
			cp->children.push_back(std::move(*gate_slot));
			cp->children.push_back(std::move(gproj));
			*gate_slot = std::move(cp);
		}
	}
	return plan;
}


std::unique_ptr<yaap::LogicalOperator>
WrapArraySublinkPlan(QueryBinder &binder,
					 std::unique_ptr<yaap::LogicalOperator> sub_plan,
					 const LogicalType &sublink_lt,
					 std::unique_ptr<yaap::BoundConstantExpression> empty_arr_const)
{
	if (!sub_plan || !empty_arr_const)
		throw yaap::UnsupportedQueryException("Invalid ARRAY_SUBLINK plan");

	auto outputs = CollectProducedOutputs(sub_plan.get(), &binder.SharedState());
	if (outputs.size() != 1)
		throw yaap::UnsupportedQueryException("ARRAY(SELECT ...) subquery must return 1 column");

	auto convert_orders = [](const std::vector<yaap::OrderByNode> &orders, bool clone) {
		std::vector<yaap::AggregateOrderKey> out;
		out.reserve(orders.size());
		for (const auto &ord : orders)
		{
			auto expr = clone
				? (ord.expression ? ord.expression->Copy() : nullptr)
				: std::move(const_cast<yaap::OrderByNode &>(ord).expression);
			const bool byte_ord = expr ? expr->return_type.SupportsByteOrder() : false;
			const uint32_t coll_tag = (expr && !byte_ord) ? expr->return_type.collation_tag : 0u;
			out.push_back(yaap::AggregateOrderKey{
				std::move(expr), ord.ascending, ord.nulls_first, coll_tag, byte_ord});
		}
		return out;
	};

	auto make_output_col_ref = [&]() {
		const auto &o = outputs.front();
		const LogicalType lt = o.logical_type.IsValid() ? o.logical_type : LogicalType::Invalid();
		auto ref = std::make_unique<yaap::BoundColumnRefExpression>(
			o.binding, o.table_name.empty() ? "array_subq" : o.table_name, o.name, lt);
		ref->not_null = o.not_null;
		return ref;
	};

	std::unique_ptr<yaap::Expression> val_expr;
	std::vector<yaap::AggregateOrderKey> agg_order_by;
	std::unique_ptr<yaap::LogicalOperator> agg_input;

	if (sub_plan->type == yaap::LogicalOperatorType::LOGICAL_ORDER &&
		sub_plan->children.size() == 1)
	{
		auto *ord = static_cast<yaap::LogicalOrder *>(sub_plan.get());
		agg_order_by = convert_orders(ord->orders, false);
		agg_input = std::move(ord->children[0]);
		val_expr = make_output_col_ref();
	}
	else if (sub_plan->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION &&
			 sub_plan->children.size() == 1 &&
			 static_cast<yaap::LogicalProjection *>(sub_plan.get())->expressions.size() == 1 &&
			 sub_plan->children[0] != nullptr &&
			 sub_plan->children[0]->type == yaap::LogicalOperatorType::LOGICAL_ORDER &&
			 sub_plan->children[0]->children.size() == 1)
	{
		auto *proj = static_cast<yaap::LogicalProjection *>(sub_plan.get());
		auto *ord = static_cast<yaap::LogicalOrder *>(proj->children[0].get());
		agg_order_by = convert_orders(ord->orders, false);
		val_expr = std::move(proj->expressions[0]);
		agg_input = std::move(ord->children[0]);
	}
	else if (sub_plan->type == yaap::LogicalOperatorType::LOGICAL_LIMIT &&
			 sub_plan->children.size() == 1 &&
			 sub_plan->children[0] != nullptr &&
			 sub_plan->children[0]->type == yaap::LogicalOperatorType::LOGICAL_ORDER)
	{
		auto *ord = static_cast<yaap::LogicalOrder *>(sub_plan->children[0].get());
		agg_order_by = convert_orders(ord->orders, true);
		agg_input = std::move(sub_plan);
		val_expr = make_output_col_ref();
	}
	else if (sub_plan->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION &&
			 sub_plan->children.size() == 1 &&
			 static_cast<yaap::LogicalProjection *>(sub_plan.get())->expressions.size() == 1 &&
			 sub_plan->children[0] != nullptr &&
			 sub_plan->children[0]->type == yaap::LogicalOperatorType::LOGICAL_LIMIT &&
			 sub_plan->children[0]->children.size() == 1 &&
			 sub_plan->children[0]->children[0] != nullptr &&
			 sub_plan->children[0]->children[0]->type == yaap::LogicalOperatorType::LOGICAL_ORDER)
	{
		auto *proj = static_cast<yaap::LogicalProjection *>(sub_plan.get());
		auto *ord = static_cast<yaap::LogicalOrder *>(proj->children[0]->children[0].get());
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
		throw yaap::UnsupportedQueryException("Unsupported ARRAY_SUBLINK element expression type");

	bool found_agg = false;
	yaap::core::BoundAggregateFunction bound_agg =
		yaap::core::AggregateRegistry::Instance().Resolve(
			"array_agg", {val_expr->return_type}, false, sublink_lt, &found_agg);
	if (!found_agg || !bound_agg.IsValid())
		throw yaap::UnsupportedQueryException("Failed to resolve array_agg for ARRAY_SUBLINK");

	auto agg_fn = std::make_unique<yaap::BoundAggregateExpression>(
		"array_agg", std::move(bound_agg), false, sublink_lt);
	agg_fn->children.push_back(std::move(val_expr));
	agg_fn->order_by = std::move(agg_order_by);

	auto agg_op = std::make_unique<yaap::LogicalAggregate>(
		binder.GenerateTableIndex(), binder.GenerateTableIndex());
	agg_op->aggregate_names.push_back("array_agg");
	agg_op->expressions.push_back(std::move(agg_fn));
	agg_op->children.push_back(std::move(agg_input));

	auto agg_ref = std::make_unique<yaap::BoundColumnRefExpression>(
		yaap::ColumnBinding{agg_op->aggregate_index, yaap::ProjectionIndex{0}},
		"agg",
		"array_agg",
		sublink_lt);

	auto coal_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
		yaap::core::NativeKernelId::kCoalesce, "coalesce", {sublink_lt, sublink_lt}, sublink_lt);
	auto coal_fn = std::make_unique<yaap::BoundFunctionExpression>(
		"coalesce", std::move(coal_bf), sublink_lt);
	coal_fn->children.push_back(std::move(agg_ref));
	coal_fn->children.push_back(std::move(empty_arr_const));

	auto out_proj = std::make_unique<yaap::LogicalProjection>(binder.GenerateTableIndex());
	out_proj->output_names.push_back("array");
	out_proj->expressions.push_back(std::move(coal_fn));
	out_proj->children.push_back(std::move(agg_op));
	return out_proj;
}

}  // namespace binder_detail


}  // namespace yaap::postgres
