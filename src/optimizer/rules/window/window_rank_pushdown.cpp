#include "optimizer/rules/window/window_rank_pushdown.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace yaap {

namespace {

bool
AsciiEqualsIgnoreCase(std::string_view a, std::string_view b) noexcept
{
	if (a.size() != b.size())
		return false;
	for (size_t i = 0; i < a.size(); ++i)
	{
		unsigned char ca = static_cast<unsigned char>(a[i]);
		unsigned char cb = static_cast<unsigned char>(b[i]);
		if (ca >= 'A' && ca <= 'Z')
			ca = static_cast<unsigned char>(ca + ('a' - 'A'));
		if (cb >= 'A' && cb <= 'Z')
			cb = static_cast<unsigned char>(cb + ('a' - 'A'));
		if (ca != cb)
			return false;
	}
	return true;
}

const Expression *
UnwrapNumericRankCast(const Expression *e) noexcept
{
	while (e != nullptr)
	{
		if (e->type == ExpressionType::BOUND_CAST)
		{
			const auto *cast = static_cast<const BoundCastExpression *>(e);
			const auto kid = cast->bound_fn.native_kernel_id;
			if (kid == core::NativeKernelId::kCastIntToInt ||
				kid == core::NativeKernelId::kCastIntToDec ||
				kid == core::NativeKernelId::kCastIntToFloat)
			{
				e = cast->child.get();
				continue;
			}
			break;
		}
		if (e->type == ExpressionType::BOUND_FUNCTION)
		{
			const auto *fn = static_cast<const BoundFunctionExpression *>(e);
			if (core::IsBoundCastLikeFunction(fn) &&
				(fn->return_type.IsNumericOrInt() || fn->return_type.IsFloatingPoint()))
			{
				e = fn->children[0].get();
				continue;
			}
		}
		break;
	}
	return e;
}

bool
TryParseRankIntBound(const BoundConstantExpression *c, int64_t &out) noexcept
{
	if (c == nullptr || c->IsNull())
		return false;
	if (c->val.HasInt64())
	{
		out = c->val.GetInt64();
		return true;
	}
	const std::string &txt = c->Text();
	if (txt.empty())
		return false;
	char *end = nullptr;
	errno = 0;
	const long long val = std::strtoll(txt.c_str(), &end, 10);
	if (errno != 0 || end == txt.c_str() || *end != '\0')
		return false;
	out = static_cast<int64_t>(val);
	return true;
}

void
CollectRankBoundFromPredicate(const Expression *expr, LogicalWindow &win) noexcept
{
	if (expr == nullptr)
		return;
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
		if (conj->conjunction_kind == ConjunctionKind::AND)
		{
			for (const auto &ch : conj->children)
				CollectRankBoundFromPredicate(ch.get(), win);
		}
		return;
	}
	if (expr->type != ExpressionType::BOUND_FUNCTION)
		return;
	const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
	if (fn->children.size() != 2 ||
		(fn->bound_fn.IsValid() && !fn->bound_fn.IsNative()))
	{
		return;
	}

	const Expression *lhs = UnwrapNumericRankCast(fn->children[0].get());
	const Expression *rhs = UnwrapNumericRankCast(fn->children[1].get());
	const BoundColumnRefExpression *col = nullptr;
	const BoundConstantExpression *con = nullptr;
	bool col_on_left = true;
	if (lhs != nullptr && rhs != nullptr &&
		lhs->type == ExpressionType::BOUND_COLUMN_REF &&
		rhs->type == ExpressionType::BOUND_CONSTANT)
	{
		col = static_cast<const BoundColumnRefExpression *>(lhs);
		con = static_cast<const BoundConstantExpression *>(rhs);
		col_on_left = true;
	}
	else if (lhs != nullptr && rhs != nullptr &&
			 rhs->type == ExpressionType::BOUND_COLUMN_REF &&
			 lhs->type == ExpressionType::BOUND_CONSTANT)
	{
		col = static_cast<const BoundColumnRefExpression *>(rhs);
		con = static_cast<const BoundConstantExpression *>(lhs);
		col_on_left = false;
	}
	else
	{
		return;
	}

	if (col->binding.table_index.index != win.table_index.index ||
		col->binding.column_index.index != 0)
	{
		return;
	}

	int64_t k = 0;
	if (!TryParseRankIntBound(con, k))
		return;

	int64_t eff_k = 0;
	const std::string &op = fn->function_name;
	if ((col_on_left && (op == "<=" || op == "=")) ||
		(!col_on_left && (op == ">=" || op == "=")))
	{
		eff_k = k;
	}
	else if ((col_on_left && op == "<") || (!col_on_left && op == ">"))
	{
		if (k <= 0)
			return;
		eff_k = k - 1;
	}
	else
	{
		return;
	}

	if (eff_k > 0)
	{
		const uint64_t lim = static_cast<uint64_t>(eff_k);
		win.rank_limit = (win.rank_limit == 0) ? lim : std::min(win.rank_limit, lim);
	}
}

void
TryExtractWindowRankLimit(const LogicalFilter &filter, LogicalWindow &win) noexcept
{
	if (win.window_exprs.size() != 1)
		return;
	const auto &we = win.window_exprs[0];
	const bool is_row_number =
		we.kind == WindowFunctionKind::ROW_NUMBER ||
		AsciiEqualsIgnoreCase(we.function_name, "row_number");
	const bool is_ordered_rank =
		!win.orders.empty() &&
		(we.kind == WindowFunctionKind::RANK ||
		 we.kind == WindowFunctionKind::DENSE_RANK ||
		 AsciiEqualsIgnoreCase(we.function_name, "rank") ||
		 AsciiEqualsIgnoreCase(we.function_name, "dense_rank"));
	if (!is_row_number && !is_ordered_rank)
		return;

	for (const auto &expr : filter.expressions)
		CollectRankBoundFromPredicate(expr.get(), win);
}

}  // namespace

OptimizerPass
WindowRankPushdown::Pass() const
{
	return OptimizerPass::WINDOW_RANK_PUSHDOWN;
}

void
WindowRankPushdown::TryCapCrossProductUnderUnorderedRankWindow(LogicalWindow &win)
{
	if (win.rank_limit == 0 || win.rank_limit > 65536 ||
		!win.orders.empty() || win.partitions.empty() ||
		win.window_exprs.size() != 1 ||
		(win.window_exprs[0].kind != WindowFunctionKind::ROW_NUMBER &&
		 !AsciiEqualsIgnoreCase(win.window_exprs[0].function_name, "row_number")) ||
		win.children.empty() || win.children[0] == nullptr)
	{
		return;
	}

	LogicalProjection *mid_proj = nullptr;
	LogicalOperator *cross = win.children[0].get();
	if (cross->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		cross->children.size() == 1 && cross->children[0] != nullptr)
	{
		mid_proj = static_cast<LogicalProjection *>(cross);
		cross = mid_proj->children[0].get();
	}
	if (!cross || cross->type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT ||
		cross->children.size() != 2 || !cross->children[0] || !cross->children[1])
	{
		return;
	}

	std::map<BindingKey, Expression *> proj_replacements;
	if (mid_proj != nullptr)
	{
		for (size_t i = 0; i < mid_proj->expressions.size(); ++i)
		{
			if (mid_proj->expressions[i] != nullptr)
			{
				proj_replacements[{mid_proj->table_index.index, i}] =
					mid_proj->expressions[i].get();
			}
		}
	}

	std::vector<std::unique_ptr<Expression>> remapped_parts;
	std::set<size_t> part_tables;
	for (const auto &p : win.partitions)
	{
		if (!p)
			return;
		std::unique_ptr<Expression> rp;
		if (mid_proj != nullptr)
		{
			if (!CanRewriteProjectionFilter(p.get(), proj_replacements))
				return;
			rp = CloneExpressionWithExpressionReplacements(p.get(), proj_replacements);
		}
		else
		{
			rp = p->Copy();
		}
		if (!rp || ExprMayThrow(rp.get()))
			return;
		CollectReferencedTables(rp.get(), part_tables);
		remapped_parts.push_back(std::move(rp));
	}
	if (part_tables.empty())
		return;

	std::set<size_t> t0;
	std::set<size_t> t1;
	CollectOutputTables(cross->children[0].get(), t0);
	CollectOutputTables(cross->children[1].get(), t1);
	auto disjoint = [](const std::set<size_t> &a, const std::set<size_t> &b) {
		for (size_t x : a)
		{
			if (b.find(x) != b.end())
				return false;
		}
		return true;
	};
	int u_idx = -1;
	if (disjoint(part_tables, t0) && IsSubset(part_tables, t1))
		u_idx = 0;
	else if (disjoint(part_tables, t1) && IsSubset(part_tables, t0))
		u_idx = 1;
	if (u_idx < 0)
		return;

	const int c_idx = 1 - u_idx;
	LogicalOperator *u_side = cross->children[u_idx].get();
	LogicalOperator *c_side = cross->children[c_idx].get();
	if (IsSubplanProvablyAtMostOneRow(u_side) ||
		IsSubplanProvablyAtMostOneRow(c_side) ||
		!IsSubplanGuaranteedNonThrowing(u_side, /*allow_single_join_if_at_most_one=*/true) ||
		SubtreeContainsDelimGet(u_side) ||
		SubtreeContainsRecursiveCte(u_side))
	{
		return;
	}

	const uint64_t k = win.rank_limit;
	if (u_side->type != LogicalOperatorType::LOGICAL_LIMIT)
	{
		auto lim = std::make_unique<LogicalLimit>();
		lim->limit_count = std::make_unique<BoundConstantExpression>(
			core::Value::Bigint(static_cast<int64_t>(k)));
		lim->estimated_cardinality = std::min<size_t>(
			u_side->estimated_cardinality, static_cast<size_t>(k));
		lim->children.push_back(std::move(cross->children[u_idx]));
		cross->children[u_idx] = std::move(lim);
	}

	if (c_side->type == LogicalOperatorType::LOGICAL_FILTER &&
		c_side->children.size() == 1 && c_side->children[0] != nullptr &&
		c_side->children[0]->type == LogicalOperatorType::LOGICAL_WINDOW)
	{
		const auto *cw = static_cast<const LogicalWindow *>(c_side->children[0].get());
		if (cw->rank_limit > 0 && cw->rank_limit <= k)
			return;
	}

	const TableIndex inner_win_ti = AllocTableIndex();
	auto inner_win = std::make_unique<LogicalWindow>(inner_win_ti);
	inner_win->estimated_cardinality = c_side->estimated_cardinality;
	inner_win->rank_limit = k;
	WindowExprNode wn;
	wn.function_name = "row_number";
	wn.kind = WindowFunctionKind::ROW_NUMBER;
	wn.return_type = core::LogicalType::Bigint();
	wn.output_name = "cross_cap_rownum";
	inner_win->function_names.push_back(wn.function_name);
	inner_win->output_names.push_back(wn.output_name);
	inner_win->window_exprs.push_back(std::move(wn));
	inner_win->partitions = std::move(remapped_parts);
	inner_win->children.push_back(std::move(cross->children[c_idx]));

	auto rn_ref = std::make_unique<BoundColumnRefExpression>(
		ColumnBinding{inner_win_ti, ProjectionIndex{0}},
		"window",
		"cross_cap_rownum",
		core::LogicalType::Bigint());
	auto k_const = std::make_unique<BoundConstantExpression>(
		core::Value::Bigint(static_cast<int64_t>(k)));
	auto rn_pred = MakeBoundComparison("<=", std::move(rn_ref), std::move(k_const));

	auto inner_flt = std::make_unique<LogicalFilter>();
	inner_flt->estimated_cardinality = inner_win->estimated_cardinality;
	inner_flt->expressions.push_back(std::move(rn_pred));
	inner_flt->children.push_back(std::move(inner_win));
	cross->children[c_idx] = std::move(inner_flt);
}

std::unique_ptr<LogicalOperator>
WindowRankPushdown::Rewrite(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;

	if (plan->type == LogicalOperatorType::LOGICAL_FILTER &&
		plan->children.size() == 1 && plan->children[0] != nullptr &&
		plan->children[0]->type == LogicalOperatorType::LOGICAL_WINDOW)
	{
		TryExtractWindowRankLimit(
			static_cast<const LogicalFilter &>(*plan),
			static_cast<LogicalWindow &>(*plan->children[0]));
	}

	for (auto &child : plan->children)
	{
		if (child != nullptr)
			child = Rewrite(std::move(child));
	}

	if (plan->type == LogicalOperatorType::LOGICAL_WINDOW)
		TryCapCrossProductUnderUnorderedRankWindow(static_cast<LogicalWindow &>(*plan));

	return plan;
}

std::unique_ptr<LogicalOperator>
WindowRankPushdown::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;

	size_t &counter =
		shared_next_table_index_ ? *shared_next_table_index_ : local_next_table_index_;
	counter = std::max(counter, FindMaxTableIndex(plan.get()) + 1);
	return Rewrite(std::move(plan));
}

}  // namespace yaap
