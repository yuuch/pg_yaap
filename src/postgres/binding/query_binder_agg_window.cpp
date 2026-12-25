#include "postgres/binding/query_binder_internal.hpp"

namespace yaap::postgres {

using namespace binder_detail;

namespace {

struct AggrefWalkContext {
	std::vector<Aggref *> *aggrefs = nullptr;
	std::exception_ptr cpp_exc;
};

bool
CollectAggrefNodesWalker(::Node *node, void *context)
{
	if (node == nullptr)
		return false;
	auto *ctx = static_cast<AggrefWalkContext *>(context);
	if (IsA(node, Aggref))
	{
		try
		{
			auto *aggref = reinterpret_cast<Aggref *>(node);
			if (aggref->agglevelsup == 0 &&
				std::find(ctx->aggrefs->begin(), ctx->aggrefs->end(), aggref) == ctx->aggrefs->end())
				ctx->aggrefs->push_back(aggref);
			return false;
		}
		catch (...)
		{
			ctx->cpp_exc = std::current_exception();
			return true;
		}
	}
	if (IsA(node, SubLink))
	{
		auto *sublink = reinterpret_cast<SubLink *>(node);
		return CollectAggrefNodesWalker(sublink->testexpr, context);
	}
	return expression_tree_walker(node, CollectAggrefNodesWalker, context);
}

std::vector<Aggref *>
CollectQueryAggregates(::Query *pg_query)
{
	std::vector<Aggref *> aggrefs;
	if (pg_query == nullptr)
		return aggrefs;

	AggrefWalkContext wctx{&aggrefs, nullptr};
	auto walk = [&](::Node *n) {
		InvokePgKernelCall([&]() { (void) CollectAggrefNodesWalker(n, &wctx); });
		if (wctx.cpp_exc)
			std::rethrow_exception(wctx.cpp_exc);
	};

	ListCell *lc = nullptr;
	foreach(lc, pg_query->targetList)
	{
		auto *te = reinterpret_cast<TargetEntry *>(lfirst(lc));
		if (te == nullptr || te->resjunk)
			continue;
		walk(reinterpret_cast<Node *>(te->expr));
	}
	if (pg_query->havingQual != nullptr)
		walk(pg_query->havingQual);
	if (pg_query->distinctClause != nullptr)
	{
		foreach(lc, pg_query->distinctClause)
		{
			auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(lc));
			auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (tle != nullptr && tle->resjunk)
				walk(reinterpret_cast<Node *>(tle->expr));
		}
	}
	if (pg_query->sortClause != nullptr)
	{
		foreach(lc, pg_query->sortClause)
		{
			auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(lc));
			auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (tle != nullptr && tle->resjunk)
				walk(reinterpret_cast<Node *>(tle->expr));
		}
	}
	if (pg_query->windowClause != nullptr)
	{
		foreach(lc, pg_query->windowClause)
		{
			auto *wc = reinterpret_cast<WindowClause *>(lfirst(lc));
			if (wc == nullptr)
				continue;
			ListCell *wlc = nullptr;
			foreach(wlc, wc->partitionClause)
			{
				auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(wlc));
				auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
				if (tle != nullptr && tle->resjunk)
					walk(reinterpret_cast<Node *>(tle->expr));
			}
			foreach(wlc, wc->orderClause)
			{
				auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(wlc));
				auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
				if (tle != nullptr && tle->resjunk)
					walk(reinterpret_cast<Node *>(tle->expr));
			}
		}
	}
	return aggrefs;
}

struct GroupingFuncWalkContext {
	std::vector<GroupingFunc *> *gfuncs = nullptr;
	std::exception_ptr cpp_exc;
};

bool
CollectGroupingFuncNodesWalker(::Node *node, void *context)
{
	if (node == nullptr)
		return false;
	auto *ctx = static_cast<GroupingFuncWalkContext *>(context);
	if (IsA(node, GroupingFunc))
	{
		try
		{
			auto *gf = reinterpret_cast<GroupingFunc *>(node);
			if (gf->agglevelsup == 0)
				ctx->gfuncs->push_back(gf);
			return false;
		}
		catch (...)
		{
			ctx->cpp_exc = std::current_exception();
			return true;
		}
	}
	if (IsA(node, SubLink))
	{
		auto *sublink = reinterpret_cast<SubLink *>(node);
		return CollectGroupingFuncNodesWalker(sublink->testexpr, context);
	}
	return expression_tree_walker(node, CollectGroupingFuncNodesWalker, context);
}

std::vector<GroupingFunc *>
CollectQueryGroupingFuncs(::Query *pg_query)
{
	std::vector<GroupingFunc *> gfuncs;
	if (pg_query == nullptr)
		return gfuncs;
	GroupingFuncWalkContext wctx{&gfuncs, nullptr};
	auto walk = [&](::Node *n) {
		InvokePgKernelCall([&]() { (void) CollectGroupingFuncNodesWalker(n, &wctx); });
		if (wctx.cpp_exc)
			std::rethrow_exception(wctx.cpp_exc);
	};
	ListCell *lc = nullptr;
	foreach(lc, pg_query->targetList)
	{
		auto *te = reinterpret_cast<TargetEntry *>(lfirst(lc));
		if (te != nullptr && te->expr != nullptr)
			walk(reinterpret_cast<Node *>(te->expr));
	}
	if (pg_query->havingQual != nullptr)
		walk(pg_query->havingQual);
	return gfuncs;
}

WindowClause *
FindWindowClause(::Query *pg_query, Index winref)
{
	if (!pg_query)
		return nullptr;
	ListCell *lc;
	foreach(lc, pg_query->windowClause)
	{
		auto *wc = static_cast<WindowClause *>(lfirst(lc));
		if (wc->winref == winref)
			return wc;
	}
	return nullptr;
}

std::vector<std::set<Index>>
ExpandGroupingSetNode(GroupingSet *gs)
{
	if (gs == nullptr)
		return {{}};
	switch (gs->kind)
	{
		case GROUPING_SET_EMPTY:
			return {{}};
		case GROUPING_SET_SIMPLE:
		{
			std::set<Index> refs;
			ListCell *lc;
			foreach(lc, gs->content)
				refs.insert(static_cast<Index>(lfirst_int(lc)));
			return {std::move(refs)};
		}
		case GROUPING_SET_ROLLUP:
		{
			std::vector<std::vector<std::set<Index>>> parts;
			ListCell *lc;
			foreach(lc, gs->content)
				parts.push_back(ExpandGroupingSetNode(static_cast<GroupingSet *>(lfirst(lc))));
			std::vector<std::set<Index>> out;
			for (size_t prefix_len = parts.size(); ; --prefix_len)
			{
				std::vector<std::set<Index>> cur = {{}};
				for (size_t i = 0; i < prefix_len; ++i)
				{
					std::vector<std::set<Index>> next;
					for (const auto &lhs : cur)
					{
						for (const auto &rhs : parts[i])
						{
							std::set<Index> merged = lhs;
							merged.insert(rhs.begin(), rhs.end());
							next.push_back(std::move(merged));
						}
					}
					cur = std::move(next);
				}
				for (auto &s : cur)
					out.push_back(std::move(s));
				if (prefix_len == 0)
					break;
			}
			return out;
		}
		case GROUPING_SET_CUBE:
		{
			std::vector<std::vector<std::set<Index>>> parts;
			ListCell *lc;
			foreach(lc, gs->content)
				parts.push_back(ExpandGroupingSetNode(static_cast<GroupingSet *>(lfirst(lc))));
			if (parts.size() > 16)
				throw yaap::UnsupportedQueryException("CUBE with more than 16 elements is not supported");
			std::vector<std::set<Index>> out;
			const size_t total = size_t{1} << parts.size();
			for (size_t mask = total; mask-- > 0;)
			{
				std::vector<std::set<Index>> cur = {{}};
				for (size_t i = 0; i < parts.size(); ++i)
				{
					if (((mask >> i) & 1u) == 0)
						continue;
					std::vector<std::set<Index>> next;
					for (const auto &lhs : cur)
					{
						for (const auto &rhs : parts[i])
						{
							std::set<Index> merged = lhs;
							merged.insert(rhs.begin(), rhs.end());
							next.push_back(std::move(merged));
						}
					}
					cur = std::move(next);
				}
				for (auto &s : cur)
					out.push_back(std::move(s));
			}
			return out;
		}
		case GROUPING_SET_SETS:
		{
			std::vector<std::set<Index>> out;
			ListCell *lc;
			foreach(lc, gs->content)
			{
				auto sub = ExpandGroupingSetNode(static_cast<GroupingSet *>(lfirst(lc)));
				for (auto &s : sub)
					out.push_back(std::move(s));
			}
			return out;
		}
		default:
			throw yaap::UnsupportedQueryException("Unsupported GroupingSet kind");
	}
}

std::vector<std::set<Index>>
ExpandQueryGroupingSets(::Query *pg_query)
{
	if (pg_query == nullptr || pg_query->groupingSets == nullptr)
		return {};
	std::vector<std::set<Index>> cur = {{}};
	ListCell *lc;
	foreach(lc, pg_query->groupingSets)
	{
		auto part = ExpandGroupingSetNode(static_cast<GroupingSet *>(lfirst(lc)));
		std::vector<std::set<Index>> next;
		for (const auto &lhs : cur)
		{
			for (const auto &rhs : part)
			{
				std::set<Index> merged = lhs;
				merged.insert(rhs.begin(), rhs.end());
				next.push_back(std::move(merged));
			}
		}
		cur = std::move(next);
	}
	if (pg_query->groupDistinct)
	{
		std::set<std::set<Index>> seen;
		std::vector<std::set<Index>> deduped;
		deduped.reserve(cur.size());
		for (auto &gs : cur)
		{
			if (seen.insert(gs).second)
				deduped.push_back(std::move(gs));
		}
		cur = std::move(deduped);
	}
	return cur;
}

void
CollectExprColRefs(const yaap::Expression *expr,
				   std::vector<const yaap::BoundColumnRefExpression *> &out,
				   std::set<std::pair<size_t, size_t>> &seen)
{
	if (!expr)
		return;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		{
			auto *col = static_cast<const yaap::BoundColumnRefExpression *>(expr);
			if (seen.insert({col->binding.table_index.index, col->binding.column_index.index}).second)
				out.push_back(col);
			break;
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(expr);
			for (const auto &ch : fn->children)
				CollectExprColRefs(ch.get(), out, seen);
			if (fn->filter_expr)
				CollectExprColRefs(fn->filter_expr.get(), out, seen);
			break;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto *agg = static_cast<const yaap::BoundAggregateExpression *>(expr);
			for (const auto &ch : agg->children)
				CollectExprColRefs(ch.get(), out, seen);
			if (agg->filter_expr)
				CollectExprColRefs(agg->filter_expr.get(), out, seen);
			for (const auto &ok : agg->order_by)
				CollectExprColRefs(ok.expr.get(), out, seen);
			for (const auto &da : agg->direct_args)
				CollectExprColRefs(da.get(), out, seen);
			break;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression *>(expr)->children)
				CollectExprColRefs(ch.get(), out, seen);
			break;
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto *c = static_cast<const yaap::BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				CollectExprColRefs(chk.when_expr.get(), out, seen);
				CollectExprColRefs(chk.then_expr.get(), out, seen);
			}
			CollectExprColRefs(c->else_expr.get(), out, seen);
			break;
		}
		case yaap::ExpressionType::BOUND_CAST:
			CollectExprColRefs(
				static_cast<const yaap::BoundCastExpression *>(expr)->child.get(), out, seen);
			break;
		default:
			break;
	}
}

std::unique_ptr<yaap::Expression>
CloneExprWithBindingMap(const yaap::Expression *expr,
						const std::map<std::pair<size_t, size_t>, yaap::ColumnBinding> &bmap)
{
	if (!expr)
		return nullptr;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		{
			auto *col = static_cast<const yaap::BoundColumnRefExpression *>(expr);
			auto it = bmap.find({col->binding.table_index.index, col->binding.column_index.index});
			yaap::ColumnBinding new_b = (it != bmap.end()) ? it->second : col->binding;
			auto copy = std::make_unique<yaap::BoundColumnRefExpression>(
				new_b, col->table_name, col->column_name, col->return_type);
			copy->not_null = col->not_null;
			return copy;
		}
		case yaap::ExpressionType::BOUND_CONSTANT:
			return static_cast<const yaap::BoundConstantExpression *>(expr)->Clone();
		case yaap::ExpressionType::BOUND_SQL_VALUE:
		case yaap::ExpressionType::BOUND_PARAM:
			return expr->Copy();
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			auto *fn = static_cast<const yaap::BoundFunctionExpression *>(expr);
			auto copy = fn->CloneHeader();
			for (const auto &ch : fn->children)
				copy->children.push_back(CloneExprWithBindingMap(ch.get(), bmap));
			if (fn->filter_expr)
				copy->filter_expr = CloneExprWithBindingMap(fn->filter_expr.get(), bmap);
			return copy;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			auto *agg = static_cast<const yaap::BoundAggregateExpression *>(expr);
			auto copy = agg->CloneHeader();
			for (const auto &ch : agg->children)
				copy->children.push_back(CloneExprWithBindingMap(ch.get(), bmap));
			if (agg->filter_expr)
				copy->filter_expr = CloneExprWithBindingMap(agg->filter_expr.get(), bmap);
			copy->order_by.reserve(agg->order_by.size());
			for (const auto &ok : agg->order_by)
			{
				copy->order_by.push_back(yaap::AggregateOrderKey{
					CloneExprWithBindingMap(ok.expr.get(), bmap),
					ok.ascending,
					ok.nulls_first,
					ok.collation_tag,
					ok.byte_orderable});
			}
			copy->direct_args.reserve(agg->direct_args.size());
			for (const auto &da : agg->direct_args)
				copy->direct_args.push_back(CloneExprWithBindingMap(da.get(), bmap));
			return copy;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			auto *conj = static_cast<const yaap::BoundConjunctionExpression *>(expr);
			auto copy = std::make_unique<yaap::BoundConjunctionExpression>(conj->conjunction_kind);
			copy->return_type = conj->return_type;
			for (const auto &ch : conj->children)
				copy->children.push_back(CloneExprWithBindingMap(ch.get(), bmap));
			return copy;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			auto *c = static_cast<const yaap::BoundCaseExpression *>(expr);
			auto copy = std::make_unique<yaap::BoundCaseExpression>(c->return_type);
			copy->case_checks.reserve(c->case_checks.size());
			for (const auto &chk : c->case_checks)
			{
				yaap::CaseCheck cc;
				cc.when_expr = CloneExprWithBindingMap(chk.when_expr.get(), bmap);
				cc.then_expr = CloneExprWithBindingMap(chk.then_expr.get(), bmap);
				copy->case_checks.push_back(std::move(cc));
			}
			copy->else_expr = CloneExprWithBindingMap(c->else_expr.get(), bmap);
			return copy;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			auto *cast = static_cast<const yaap::BoundCastExpression *>(expr);
			return std::make_unique<yaap::BoundCastExpression>(
				CloneExprWithBindingMap(cast->child.get(), bmap),
				cast->return_type,
				cast->bound_fn,
				cast->try_cast);
		}
		default:
			throw yaap::UnsupportedQueryException("Unsupported expression inside GROUPING SETS / ROLLUP");
	}
}

/*
 * Context for collecting the window functions of a target-list entry.
 *
 * `at_top` is still true while the walk has only passed through relabels, i.e.
 * while the window function is the whole entry: only then does the entry's name
 * become the window output's name.
 */
struct YaapWindowFuncCollectContext
{
	std::vector<std::pair<::WindowFunc *, std::string>> *out;
	std::string name;
	bool		at_top = true;
};

/*
 * Walks every expression node with expression_tree_walker, so a window function
 * is found however deeply it is wrapped.  The previous hand-written walker only
 * descended through operators, functions, CASE, COALESCE, boolean tests,
 * relabels, null tests and NULLIF: under anything else (an I/O conversion cast
 * such as lag(x)::text, GREATEST/LEAST, an array constructor, a domain
 * coercion, ...) the window function was never registered, no window operator
 * was built, and its placeholder -- a plain copy of the first argument -- was
 * evaluated instead: lag(id) OVER (...)::text returned id, rank() OVER (...)::text
 * returned the first column of the row.
 */
static bool
pg_yaap_collect_window_funcs_walker(::Node *node, void *cptr)
{
	auto *ctx = static_cast<YaapWindowFuncCollectContext *>(cptr);

	if (node == nullptr)
		return false;
	if (IsA(node, WindowFunc))
	{
		ctx->out->emplace_back(reinterpret_cast<::WindowFunc *>(node),
							   ctx->at_top ? ctx->name : std::string{});
		return false;
	}
	const bool saved_at_top = ctx->at_top;
	ctx->at_top = saved_at_top && IsA(node, RelabelType);
	const bool stop = expression_tree_walker(node, pg_yaap_collect_window_funcs_walker, cptr);
	ctx->at_top = saved_at_top;
	return stop;
}

void
CollectWindowFuncsInNode(::Node *node,
						 const std::string &top_name,
						 std::vector<std::pair<::WindowFunc *, std::string>> &out)
{
	if (!node)
		return;
	YaapWindowFuncCollectContext ctx;
	ctx.out = &out;
	ctx.name = top_name;
	ctx.at_top = true;
	InvokePgKernelCall([&]() { (void) pg_yaap_collect_window_funcs_walker(node, &ctx); });
}

bool
ExtractFrameOffsetConst(::Node *offset_node, int64_t &out_val)
{
	if (!offset_node)
		return false;
	::Node *folded = InvokePgKernelCall([&]() {
		return eval_const_expressions(nullptr, offset_node);
	});
	if (folded == nullptr || !IsA(folded, Const))
		return false;
	auto *c = reinterpret_cast<Const *>(folded);
	if (c->constisnull)
		return false;
	int64_t v = 0;
	switch (c->consttype)
	{
		case INT2OID: v = DatumGetInt16(c->constvalue); break;
		case INT4OID: v = DatumGetInt32(c->constvalue); break;
		case INT8OID: v = DatumGetInt64(c->constvalue); break;
		default:      return false;
	}
	if (v < 0)
		return false;
	out_val = v;
	return true;
}

bool
ExtractRangeOffsetConst(::Node *offset_node, yaap::WindowRangeOffset &out)
{
	out = yaap::WindowRangeOffset{};
	if (!offset_node)
		return false;

	::Node *folded = InvokePgKernelCall([&]() {
		return eval_const_expressions(nullptr, offset_node);
	});
	if (folded == nullptr || !IsA(folded, Const))
		return false;

	auto *c = reinterpret_cast<Const *>(folded);
	if (c->constisnull)
	{
		out.is_null = true;
		return false;
	}

	switch (c->consttype)
	{
		case INT2OID:
		{
			const int64_t v = DatumGetInt16(c->constvalue);
			if (v < 0)
			{
				out.is_negative = true;
				return false;
			}
			out.kind = yaap::WindowRangeOffsetKind::INT64;
			out.i64_val = v;
			return true;
		}
		case INT4OID:
		{
			const int64_t v = DatumGetInt32(c->constvalue);
			if (v < 0)
			{
				out.is_negative = true;
				return false;
			}
			out.kind = yaap::WindowRangeOffsetKind::INT64;
			out.i64_val = v;
			return true;
		}
		case INT8OID:
		{
			const int64_t v = DatumGetInt64(c->constvalue);
			if (v < 0)
			{
				out.is_negative = true;
				return false;
			}
			out.kind = yaap::WindowRangeOffsetKind::INT64;
			out.i64_val = v;
			return true;
		}
		case FLOAT4OID:
		case FLOAT8OID:
		{
			const double v = (c->consttype == FLOAT4OID)
				? static_cast<double>(DatumGetFloat4(c->constvalue))
				: DatumGetFloat8(c->constvalue);
			if (std::isnan(v))
			{
				out.is_nan = true;
				return false;
			}
			if (v < 0.0)
			{
				out.is_negative = true;
				return false;
			}
			out.kind = yaap::WindowRangeOffsetKind::FLOAT64;
			out.f64_val = v;
			if (std::isinf(v) && v > 0.0)
				out.inf_sign = 1;
			return true;
		}
		case NUMERICOID:
		{
			struct varlena *raw_vl = reinterpret_cast<struct varlena *>(DatumGetPointer(c->constvalue));
			if (raw_vl == nullptr)
			{
				out.is_null = true;
				return false;
			}
			struct varlena *packed_vl = VARATT_IS_EXTENDED(raw_vl)
				? InvokePgKernelCall([&]() { return PG_DETOAST_DATUM_PACKED(c->constvalue); })
				: raw_vl;
			ScopedPallocPtr<struct varlena> cleanup(packed_vl, raw_vl);

			if (PgNumericIsSpecial(packed_vl))
			{
				const int sign = PgNumericInfinitySign(packed_vl);
				if (sign == 0)
				{
					out.is_nan = true;
					return false;
				}
				if (sign < 0)
				{
					out.is_negative = true;
					return false;
				}
				out.kind = yaap::WindowRangeOffsetKind::DECIMAL_WIDE;
				out.inf_sign = 1;
				out.decimal_scale = 0;
				return true;
			}

			const int dscale = PgNumericDscale(packed_vl);
			if (dscale < 0 || dscale > 18)
				return false;

			yaap::core::NumericWideInt cw{};
			if (!TryFastNumericToScaledWideInt(PointerGetDatum(packed_vl), dscale, &cw) ||
				!yaap::core::DecimalFitsBank128(cw))
				return false;
			if (cw < 0)
			{
				out.is_negative = true;
				return false;
			}
			out.kind = yaap::WindowRangeOffsetKind::DECIMAL_WIDE;
			out.decimal_scale = static_cast<int8_t>(dscale);
			out.wide_val = cw;
			return true;
		}
		case INTERVALOID:
		{
			static_assert(sizeof(Interval) == 16);
			Interval zero_iv{};
			const bool is_neg = InvokePgKernelCall([&]() {
				return DatumGetBool(DirectFunctionCall2(
					interval_lt, c->constvalue, IntervalPGetDatum(&zero_iv)));
			});
			if (is_neg)
			{
				out.is_negative = true;
				return false;
			}
			out.kind = yaap::WindowRangeOffsetKind::INTERVAL;
			std::memcpy(out.interval_bytes, DatumGetIntervalP(c->constvalue), 16);
			return true;
		}
		default:
			return false;
	}
}

}  // namespace

namespace binder_detail {

LogicalType
ComputeWindowReturnType(yaap::WindowFunctionKind kind,
						const LogicalType &pg_bound_ret,
						const std::vector<std::unique_ptr<yaap::Expression>> &args)
{
	switch (kind)
	{
		case yaap::WindowFunctionKind::ROW_NUMBER:
		case yaap::WindowFunctionKind::RANK:
		case yaap::WindowFunctionKind::DENSE_RANK:
		case yaap::WindowFunctionKind::COUNT:
		case yaap::WindowFunctionKind::COUNT_STAR:
			return LogicalType::Bigint();
		case yaap::WindowFunctionKind::AVG:
		{
			if (!args.empty() && args[0] && args[0]->return_type.IsFloatingPoint())
				return LogicalType::Double();
			if (pg_bound_ret.id == LogicalTypeId::VARNUMERIC ||
				(!args.empty() && args[0] && args[0]->return_type.id == LogicalTypeId::VARNUMERIC))
				return LogicalType::VarNumeric();
			const bool is_dec_in =
				(!args.empty() && args[0] && args[0]->return_type.id == LogicalTypeId::DECIMAL);
			const int8_t in_scale = is_dec_in ? args[0]->return_type.scale : int8_t{0};
			const int in_prec = is_dec_in ? static_cast<int>(args[0]->return_type.precision) : 0;
			const int8_t out_scale = yaap::core::ComputeAvgDecimalScale(
				in_prec, static_cast<int>(in_scale), is_dec_in);
			return LogicalType::Decimal(38, out_scale);
		}
		case yaap::WindowFunctionKind::SUM:
		{
			if (!args.empty() && args[0])
			{
				const LogicalType &arg_lt = args[0]->return_type;
				if (arg_lt.id == LogicalTypeId::VARNUMERIC)
					return LogicalType::VarNumeric();
				if (arg_lt.IsFloatingPoint())
					return LogicalType::Double();
				if (arg_lt.id == LogicalTypeId::DECIMAL)
					return LogicalType::Decimal(38, arg_lt.scale);
				if (arg_lt.id == LogicalTypeId::BIGINT)
					return LogicalType::Decimal(38, 0);
				if (arg_lt.IsIntegral() && pg_bound_ret.IsIntegral())
					return LogicalType::Bigint();
			}
			return pg_bound_ret;
		}
		case yaap::WindowFunctionKind::NTILE:
			return LogicalType::Integer();
		case yaap::WindowFunctionKind::PERCENT_RANK:
		case yaap::WindowFunctionKind::CUME_DIST:
			return LogicalType::Double();
		case yaap::WindowFunctionKind::MIN:
		case yaap::WindowFunctionKind::MAX:
		case yaap::WindowFunctionKind::LAG:
		case yaap::WindowFunctionKind::LEAD:
		case yaap::WindowFunctionKind::FIRST_VALUE:
		case yaap::WindowFunctionKind::LAST_VALUE:
		case yaap::WindowFunctionKind::NTH_VALUE:
			if (!args.empty() && args[0] && args[0]->return_type.IsValid())
				return args[0]->return_type;
			return pg_bound_ret;
		default:
			return pg_bound_ret;
	}
}

}  // namespace binder_detail

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindAggregate(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	/*
	 * SQL semantics: a HAVING clause without GROUP BY is one implicit group even
	 * when the query has no aggregate function.  PostgreSQL never looks at the
	 * table for it: the HAVING is a one-time filter over a single dummy row, so
	 * the WHERE clause is not evaluated either (SELECT 1 FROM t WHERE 1/a = 1
	 * HAVING true returns one row; see create_degenerate_grouping_paths in
	 * PG planner.c).  Bind this shape directly over LogicalDummyScan and let
	 * BindHaving attach the post-group filter.
	 */
	if (!pg_query->hasAggs && pg_query->groupClause == nullptr && pg_query->groupingSets == nullptr)
	{
		if (pg_query->havingQual != nullptr)
			return std::make_unique<yaap::LogicalDummyScan>(GenerateTableIndex());
		return input;
	}

	auto gsets = ExpandQueryGroupingSets(pg_query);
	auto raw_gfuncs = CollectQueryGroupingFuncs(pg_query);
	bool use_grouping_sets_expansion = false;
	if (pg_query->groupingSets != nullptr && !gsets.empty())
	{
		if (gsets.size() > 1 || !raw_gfuncs.empty())
		{
			use_grouping_sets_expansion = true;
		}
		else
		{
			ListCell *lc;
			foreach(lc, pg_query->groupClause)
			{
				auto *sgc = static_cast<SortGroupClause *>(lfirst(lc));
				if (gsets[0].find(sgc->tleSortGroupRef) == gsets[0].end())
				{
					use_grouping_sets_expansion = true;
					break;
				}
			}
		}
	}

	if (use_grouping_sets_expansion)
	{
		std::vector<Index> group_refs;
		std::vector<std::unique_ptr<yaap::Expression>> group_exprs;
		std::vector<std::string> raw_group_keys;
		std::vector<std::string> group_names;
		std::vector<LogicalType> group_types;

		ListCell *lc;
		foreach(lc, pg_query->groupClause)
		{
			SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
			TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (!tle)
				throw yaap::UnsupportedQueryException("Group reference not found in targetList");
			auto group_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			const std::string raw_group_key = ExpressionSemanticKey(group_expr.get());
			PromoteScalarSubqueryExpression(group_expr, input, *this);
			group_refs.push_back(sgc->tleSortGroupRef);
			group_names.push_back(
				tle->resname ? tle->resname : DerivedColumnName(group_expr.get(), group_names.size()));
			raw_group_keys.push_back(raw_group_key);
			group_types.push_back(group_expr->return_type);
			group_exprs.push_back(std::move(group_expr));
		}

		auto aggrefs = CollectQueryAggregates(pg_query);
		std::set<std::string> aggregate_fingerprints;
		std::vector<std::unique_ptr<yaap::Expression>> agg_exprs;
		std::vector<std::string> raw_agg_keys;
		std::vector<std::string> agg_names;
		for (auto *aggref : aggrefs)
		{
			auto aggregate_expr = BindExpression(reinterpret_cast<::Node *>(aggref));
			const std::string raw_fp = ExpressionSemanticKey(aggregate_expr.get());
			if (!aggregate_fingerprints.insert(raw_fp).second)
				continue;
			PromoteScalarSubqueryExpression(aggregate_expr, input, *this);
			agg_names.push_back(DerivedColumnName(aggregate_expr.get(), agg_names.size()));
			raw_agg_keys.push_back(raw_fp);
			agg_exprs.push_back(std::move(aggregate_expr));
		}

		struct UniqueGroupingFunc {
			std::vector<Index> refs;
			std::string raw_key;
			std::string name;
		};
		std::vector<UniqueGroupingFunc> unique_gfuncs;
		std::set<std::string> gfunc_seen;
		for (auto *gf : raw_gfuncs)
		{
			auto gf_expr = BindExpression(reinterpret_cast<::Node *>(gf));
			const std::string raw_key = ExpressionSemanticKey(gf_expr.get());
			if (!gfunc_seen.insert(raw_key).second)
				continue;
			UniqueGroupingFunc entry;
			entry.raw_key = raw_key;
			entry.name = "grouping_" + std::to_string(unique_gfuncs.size() + 1);
			ListCell *rlc;
			foreach(rlc, gf->refs)
				entry.refs.push_back(static_cast<Index>(lfirst_int(rlc)));
			unique_gfuncs.push_back(std::move(entry));
		}

		auto can_chain_rollup = [&]() -> bool {
			if (gsets.size() < 2)
				return false;
			for (const auto &ae : agg_exprs)
			{
				if (!ae || ae->type != yaap::ExpressionType::BOUND_AGGREGATE)
					return false;
				const auto *agg = static_cast<const yaap::BoundAggregateExpression *>(ae.get());
				if (agg->is_distinct ||
					agg->filter_expr != nullptr ||
					!agg->order_by.empty() ||
					agg->is_ordered_set ||
					!agg->direct_args.empty() ||
					agg->children.size() != 1 ||
					agg->children[0] == nullptr)
					return false;
				if (agg->bound_agg.IsAvg())
				{
					if (agg->return_type.id != LogicalTypeId::DECIMAL ||
						agg->return_type.scale < 0 ||
						agg->return_type.scale > 17)
						return false;
					const LogicalType &arg_lt = agg->children[0]->return_type;
					const bool ok_int = arg_lt.IsSignedIntegral();
					const bool ok_dec =
						(arg_lt.id == LogicalTypeId::DECIMAL &&
						 !arg_lt.IsUnconstrainedDecimal() &&
						 arg_lt.precision >= 1 &&
						 arg_lt.precision <= 18 &&
						 arg_lt.scale >= 0 &&
						 arg_lt.scale <= 12);
					if (!ok_int && !ok_dec)
						return false;
					continue;
				}
				if (!agg->bound_agg.IsSum() &&
					!agg->bound_agg.IsMin() &&
					!agg->bound_agg.IsMax())
					return false;
			}
			std::vector<size_t> ord(gsets.size());
			for (size_t i = 0; i < gsets.size(); ++i) ord[i] = i;
			std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
				return gsets[a].size() > gsets[b].size();
			});
			for (size_t k = 1; k < ord.size(); ++k)
			{
				for (Index r : gsets[ord[k]])
				{
					if (gsets[ord[k - 1]].find(r) == gsets[ord[k - 1]].end())
						return false;
				}
			}
			return true;
		};

		std::vector<std::string> unified_names;
		std::vector<std::string> unified_keys;
		for (size_t g = 0; g < group_exprs.size(); ++g)
		{
			unified_names.push_back(group_names[g]);
			unified_keys.push_back(raw_group_keys[g]);
		}
		for (size_t a = 0; a < agg_exprs.size(); ++a)
		{
			unified_names.push_back(agg_names[a]);
			unified_keys.push_back(raw_agg_keys[a]);
		}
		for (size_t f = 0; f < unique_gfuncs.size(); ++f)
		{
			unified_names.push_back(unique_gfuncs[f].name);
			unified_keys.push_back(unique_gfuncs[f].raw_key);
		}

		if (can_chain_rollup())
		{
			std::vector<size_t> ord(gsets.size());
			for (size_t i = 0; i < gsets.size(); ++i) ord[i] = i;
			std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
				return gsets[a].size() > gsets[b].size();
			});

			struct RollupAggPlan {
				std::string combine_fn;
				yaap::core::BoundAggregateFunction combine_agg{};
				LogicalType sum_type = LogicalType::Invalid();
				LogicalType final_type = LogicalType::Invalid();
				bool is_avg = false;
				size_t sum_idx = 0;
				size_t cnt_idx = 0;
			};
			std::vector<RollupAggPlan> agg_plans(agg_exprs.size());
			size_t n_partial_aggs = 0;
			for (size_t a = 0; a < agg_exprs.size(); ++a)
			{
				const auto *agg = static_cast<const yaap::BoundAggregateExpression *>(agg_exprs[a].get());
				agg_plans[a].final_type = agg->return_type;
				if (agg->bound_agg.IsAvg())
				{
					agg_plans[a].combine_fn = "sum";
					agg_plans[a].is_avg = true;
					const LogicalType &arg_lt = agg->children[0]->return_type;
					if (arg_lt.id == LogicalTypeId::DECIMAL)
						agg_plans[a].sum_type = LogicalType::Decimal(38, arg_lt.scale);
					else if (arg_lt.IsIntegral())
						agg_plans[a].sum_type = LogicalType::Decimal(38, 0);
					else
						agg_plans[a].sum_type = LogicalType::Double();
					agg_plans[a].combine_agg = yaap::core::AggregateRegistry::Instance().Resolve(
						"sum", {agg_plans[a].sum_type}, false, agg_plans[a].sum_type);
					agg_plans[a].sum_idx = n_partial_aggs++;
					agg_plans[a].cnt_idx = n_partial_aggs++;
				}
				else
				{
					agg_plans[a].combine_fn = agg->function_name;
					agg_plans[a].sum_type = agg->return_type;
					auto resolved = yaap::core::AggregateRegistry::Instance().Resolve(
						agg->function_name, {agg_plans[a].sum_type}, false, agg_plans[a].sum_type);
					agg_plans[a].combine_agg = resolved.IsValid() ? std::move(resolved) : agg->bound_agg;
					agg_plans[a].sum_idx = n_partial_aggs++;
				}
			}

			const size_t n_levels = ord.size();
			std::vector<std::unique_ptr<yaap::LogicalMaterializedCTE>> ctes;
			ctes.reserve(n_levels - 1);
			std::vector<yaap::TableIndex> cte_tis(n_levels - 1);
			std::vector<std::string> cte_names(n_levels - 1);
			std::vector<std::vector<std::string>> cte_out_names(n_levels - 1);
			std::vector<std::vector<yaap::ColumnTypeInfo>> cte_out_types(n_levels - 1);
			std::vector<std::vector<ssize_t>> level_group_pos(
				n_levels, std::vector<ssize_t>(group_exprs.size(), -1));
			std::vector<size_t> level_ngroups(n_levels, 0);
			std::unique_ptr<yaap::LogicalAggregate> last_agg;

			std::map<std::pair<size_t, size_t>, yaap::ColumnBinding> empty_bmap;
			for (size_t lvl = 0; lvl < n_levels; ++lvl)
			{
				const auto &gset = gsets[ord[lvl]];
				auto agg_l = std::make_unique<yaap::LogicalAggregate>(
					GenerateTableIndex(), GenerateTableIndex());

				if (lvl == 0)
				{
					for (size_t g = 0; g < group_exprs.size(); ++g)
					{
						if (gset.find(group_refs[g]) != gset.end())
						{
							level_group_pos[lvl][g] = static_cast<ssize_t>(agg_l->groups.size());
							agg_l->groups.push_back(std::move(group_exprs[g]));
							agg_l->raw_group_keys.push_back(raw_group_keys[g]);
							agg_l->group_names.push_back(group_names[g]);
						}
					}
					for (size_t a = 0; a < agg_exprs.size(); ++a)
					{
						auto *orig = static_cast<yaap::BoundAggregateExpression *>(agg_exprs[a].get());
						if (agg_plans[a].is_avg)
						{
							auto partial_sum_agg = yaap::core::AggregateRegistry::Instance().Resolve(
								"sum", {orig->children[0]->return_type}, false, agg_plans[a].sum_type);
							auto partial_cnt_agg = yaap::core::AggregateRegistry::Instance().Resolve(
								"count", {orig->children[0]->return_type}, false, LogicalType::Bigint());
							auto sum_expr = std::make_unique<yaap::BoundAggregateExpression>(
								"sum", std::move(partial_sum_agg), false, agg_plans[a].sum_type);
							auto cnt_expr = std::make_unique<yaap::BoundAggregateExpression>(
								"count", std::move(partial_cnt_agg), false, LogicalType::Bigint());
							cnt_expr->children.push_back(CloneExprWithBindingMap(orig->children[0].get(), empty_bmap));
							sum_expr->children.push_back(std::move(orig->children[0]));
							agg_l->expressions.push_back(std::move(sum_expr));
							agg_l->raw_aggregate_keys.push_back(raw_agg_keys[a] + "__sum");
							agg_l->aggregate_names.push_back(agg_names[a] + "__sum");
							agg_l->expressions.push_back(std::move(cnt_expr));
							agg_l->raw_aggregate_keys.push_back(raw_agg_keys[a] + "__cnt");
							agg_l->aggregate_names.push_back(agg_names[a] + "__cnt");
						}
						else
						{
							agg_l->expressions.push_back(std::move(agg_exprs[a]));
							agg_l->raw_aggregate_keys.push_back(raw_agg_keys[a]);
							agg_l->aggregate_names.push_back(agg_names[a]);
						}
					}
					agg_l->children.push_back(std::move(input));
				}
				else
				{
					const size_t prev = lvl - 1;
					yaap::TableIndex scan_ti = GenerateTableIndex();
					auto prev_ref = std::make_unique<yaap::LogicalCTERef>(
						scan_ti, cte_tis[prev], cte_names[prev]);
					prev_ref->output_names = cte_out_names[prev];
					prev_ref->output_types = cte_out_types[prev];

					for (size_t g = 0; g < group_exprs.size(); ++g)
					{
						if (gset.find(group_refs[g]) != gset.end())
						{
							const size_t prev_col = static_cast<size_t>(level_group_pos[prev][g]);
							level_group_pos[lvl][g] = static_cast<ssize_t>(agg_l->groups.size());
							agg_l->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
								yaap::ColumnBinding{scan_ti, yaap::ProjectionIndex{prev_col}},
								"rollup", group_names[g], group_types[g]));
							agg_l->raw_group_keys.push_back(raw_group_keys[g]);
							agg_l->group_names.push_back(group_names[g]);
						}
					}
					const size_t prev_agg_base = level_ngroups[prev];
					for (size_t a = 0; a < agg_exprs.size(); ++a)
					{
						const auto &plan = agg_plans[a];
						auto comb = std::make_unique<yaap::BoundAggregateExpression>(
							plan.combine_fn, plan.combine_agg, false, plan.sum_type);
						comb->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{scan_ti, yaap::ProjectionIndex{prev_agg_base + plan.sum_idx}},
							"rollup",
							plan.is_avg ? (agg_names[a] + "__sum") : agg_names[a],
							plan.sum_type));
						agg_l->expressions.push_back(std::move(comb));
						agg_l->raw_aggregate_keys.push_back(
							plan.is_avg ? (raw_agg_keys[a] + "__sum") : raw_agg_keys[a]);
						agg_l->aggregate_names.push_back(
							plan.is_avg ? (agg_names[a] + "__sum") : agg_names[a]);
						if (plan.is_avg)
						{
							auto cnt_comb_agg = yaap::core::AggregateRegistry::Instance().Resolve(
								"sum", {LogicalType::Bigint()}, false, LogicalType::Bigint());
							auto cnt_comb = std::make_unique<yaap::BoundAggregateExpression>(
								"sum", std::move(cnt_comb_agg), false, LogicalType::Bigint());
							cnt_comb->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
								yaap::ColumnBinding{scan_ti, yaap::ProjectionIndex{prev_agg_base + plan.cnt_idx}},
								"rollup",
								agg_names[a] + "__cnt",
								LogicalType::Bigint()));
							agg_l->expressions.push_back(std::move(cnt_comb));
							agg_l->raw_aggregate_keys.push_back(raw_agg_keys[a] + "__cnt");
							agg_l->aggregate_names.push_back(agg_names[a] + "__cnt");
						}
					}
					agg_l->children.push_back(std::move(prev_ref));
				}

				level_ngroups[lvl] = agg_l->groups.size();
				if (lvl + 1 < n_levels)
				{
					auto mat_proj = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
					std::vector<yaap::ColumnTypeInfo> out_types;
					for (size_t k = 0; k < agg_l->groups.size(); ++k)
					{
						const LogicalType gt = agg_l->groups[k]->return_type;
						mat_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{agg_l->group_index, yaap::ProjectionIndex{k}},
							"group", agg_l->group_names[k], gt));
						mat_proj->output_names.push_back(agg_l->group_names[k]);
						out_types.emplace_back(gt);
					}
					for (size_t k = 0; k < agg_l->expressions.size(); ++k)
					{
						const LogicalType at = agg_l->expressions[k]->return_type;
						mat_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{agg_l->aggregate_index, yaap::ProjectionIndex{k}},
							"agg", agg_l->aggregate_names[k], at));
						mat_proj->output_names.push_back(agg_l->aggregate_names[k]);
						out_types.emplace_back(at);
					}
					if (mat_proj->expressions.empty())
					{
						mat_proj->expressions.push_back(MakeTypedInt32Const(1));
						mat_proj->output_names.push_back("__dummy");
						out_types.emplace_back(LogicalType::Integer());
					}
					mat_proj->children.push_back(std::move(agg_l));

					yaap::TableIndex cte_ti = GenerateTableIndex();
					std::string cte_name = "__yaap_rollup_" + std::to_string(cte_ti.index);
					auto cte_l = std::make_unique<yaap::LogicalMaterializedCTE>(cte_ti, cte_name);
					cte_l->output_names = mat_proj->output_names;
					for (size_t k = 0; k < mat_proj->expressions.size(); ++k)
						cte_l->output_bindings.push_back(yaap::ColumnBinding{mat_proj->table_index, yaap::ProjectionIndex{k}});
					cte_tis[lvl] = cte_ti;
					cte_names[lvl] = cte_name;
					cte_out_names[lvl] = cte_l->output_names;
					cte_out_types[lvl] = std::move(out_types);
					cte_l->children.push_back(std::move(mat_proj));
					ctes.push_back(std::move(cte_l));
				}
				else
				{
					last_agg = std::move(agg_l);
				}
			}

			std::unique_ptr<yaap::LogicalOperator> union_tree;
			for (size_t lvl = 0; lvl < n_levels; ++lvl)
			{
				const auto &gset = gsets[ord[lvl]];
				auto proj_s = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
				std::unique_ptr<yaap::LogicalOperator> branch_in;
				yaap::TableIndex grp_ti{};
				yaap::TableIndex agg_ti{};
				size_t agg_col_offset = 0;

				if (lvl + 1 < n_levels)
				{
					yaap::TableIndex scan_ti = GenerateTableIndex();
					auto cte_ref = std::make_unique<yaap::LogicalCTERef>(
						scan_ti, cte_tis[lvl], cte_names[lvl]);
					cte_ref->output_names = cte_out_names[lvl];
					cte_ref->output_types = cte_out_types[lvl];
					grp_ti = scan_ti;
					agg_ti = scan_ti;
					agg_col_offset = level_ngroups[lvl];
					branch_in = std::move(cte_ref);
				}
				else
				{
					grp_ti = last_agg->group_index;
					agg_ti = last_agg->aggregate_index;
					agg_col_offset = 0;
					branch_in = std::move(last_agg);
				}

				for (size_t g = 0; g < group_exprs.size(); ++g)
				{
					if (level_group_pos[lvl][g] >= 0)
					{
						proj_s->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{grp_ti, yaap::ProjectionIndex{static_cast<size_t>(level_group_pos[lvl][g])}},
							"group", group_names[g], group_types[g]));
					}
					else
					{
						proj_s->expressions.push_back(std::make_unique<yaap::BoundConstantExpression>(
							"NULL", true, group_types[g]));
					}
				}
				for (size_t a = 0; a < agg_exprs.size(); ++a)
				{
					const auto &plan = agg_plans[a];
					if (plan.is_avg)
					{
						auto sum_ref = std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{agg_ti, yaap::ProjectionIndex{agg_col_offset + plan.sum_idx}},
							"agg", agg_names[a] + "__sum", plan.sum_type);
						auto cnt_ref = std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{agg_ti, yaap::ProjectionIndex{agg_col_offset + plan.cnt_idx}},
							"agg", agg_names[a] + "__cnt", LogicalType::Bigint());
						auto zero_i8 = std::make_unique<yaap::BoundConstantExpression>(
							yaap::core::Value::Bigint(0));
						auto nbf = FunctionRegistry::Instance().MakeNativeBoundFunction(
							NativeKernelId::kNullIf, "nullif",
							{LogicalType::Bigint(), LogicalType::Bigint()}, LogicalType::Bigint());
						auto nullif_fn = std::make_unique<yaap::BoundFunctionExpression>(
							"nullif", std::move(nbf), LogicalType::Bigint());
						nullif_fn->children.push_back(std::move(cnt_ref));
						nullif_fn->children.push_back(std::move(zero_i8));
						std::unique_ptr<yaap::Expression> num_expr = std::move(sum_ref);
						std::unique_ptr<yaap::Expression> den_expr = std::move(nullif_fn);
						if (plan.final_type.id == LogicalTypeId::DECIMAL)
						{
							if (num_expr->return_type.IsIntegral())
							{
								num_expr = FunctionBinder::MakeExplicitCast(
									std::move(num_expr), LogicalType::Decimal(38, 0), type_registry_);
							}
							den_expr = FunctionBinder::MakeExplicitCast(
								std::move(den_expr), LogicalType::Decimal(38, 0), type_registry_);
							const int8_t div_scale = static_cast<int8_t>(plan.final_type.scale + 1);
							const LogicalType div_lt = LogicalType::Decimal(38, div_scale);
							auto div_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
								NativeKernelId::kDivDec, "/",
								{num_expr->return_type, den_expr->return_type}, div_lt);
							auto div_fn = std::make_unique<yaap::BoundFunctionExpression>(
								"/", std::move(div_bf), div_lt);
							div_fn->children.push_back(std::move(num_expr));
							div_fn->children.push_back(std::move(den_expr));
							auto rnd_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
								NativeKernelId::kRoundDec, "round",
								{div_lt}, plan.final_type,
								yaap::core::KernelBindData::RoundDigits(plan.final_type.scale));
							auto rnd_fn = std::make_unique<yaap::BoundFunctionExpression>(
								"round", std::move(rnd_bf), plan.final_type);
							rnd_fn->children.push_back(std::move(div_fn));
							proj_s->expressions.push_back(std::move(rnd_fn));
						}
						else
						{
							if (plan.final_type.IsFloatingPoint() &&
								!num_expr->return_type.IsFloatingPoint())
							{
								num_expr = FunctionBinder::MakeExplicitCast(
									std::move(num_expr), LogicalType::Double(), type_registry_);
							}
							proj_s->expressions.push_back(
								yaap::MakeBoundBinaryArith("/", std::move(num_expr), std::move(den_expr)));
						}
					}
					else
					{
						proj_s->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{agg_ti, yaap::ProjectionIndex{agg_col_offset + plan.sum_idx}},
							"agg", agg_names[a], plan.final_type));
					}
				}
				for (size_t f = 0; f < unique_gfuncs.size(); ++f)
				{
					int32_t mask_val = 0;
					for (Index r : unique_gfuncs[f].refs)
						mask_val = (mask_val << 1) | (gset.find(r) != gset.end() ? 0 : 1);
					proj_s->expressions.push_back(MakeTypedInt32Const(mask_val));
				}
				proj_s->output_names = unified_names;
				proj_s->children.push_back(std::move(branch_in));

				if (!union_tree)
				{
					union_tree = std::move(proj_s);
				}
				else
				{
					auto setop = std::make_unique<yaap::LogicalSetOperation>(
						GenerateTableIndex(), yaap::SetOperationType::UNION, true);
					setop->output_names = unified_names;
					setop->children.push_back(std::move(union_tree));
					setop->children.push_back(std::move(proj_s));
					union_tree = std::move(setop);
				}
			}

			if (union_tree->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION)
				static_cast<yaap::LogicalSetOperation *>(union_tree.get())->output_semantic_keys = unified_keys;
			else if (union_tree->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION)
				static_cast<yaap::LogicalProjection *>(union_tree.get())->output_semantic_keys = unified_keys;

			std::unique_ptr<yaap::LogicalOperator> wrapped = std::move(union_tree);
			for (size_t i = ctes.size(); i > 0; --i)
			{
				auto &cte_node = ctes[i - 1];
				cte_node->children.push_back(std::move(wrapped));
				wrapped = std::move(cte_node);
			}
			return wrapped;
		}

		/* General GROUPING SETS fallback: materialize input once in a CTE. */
		std::vector<const yaap::BoundColumnRefExpression *> input_refs;
		std::set<std::pair<size_t, size_t>> seen_input_refs;
		for (const auto &ge : group_exprs)
			CollectExprColRefs(ge.get(), input_refs, seen_input_refs);
		for (const auto &ae : agg_exprs)
			CollectExprColRefs(ae.get(), input_refs, seen_input_refs);

		auto input_proj = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
		std::vector<yaap::ColumnTypeInfo> cte_types;
		if (input_refs.empty())
		{
			input_proj->expressions.push_back(MakeTypedInt32Const(1));
			input_proj->output_names.push_back("__dummy");
			cte_types.emplace_back(LogicalType::Integer());
		}
		else
		{
			for (const auto *ref : input_refs)
			{
				input_proj->output_names.push_back(
					ref->column_name.empty()
						? "col" + std::to_string(input_proj->output_names.size() + 1)
						: ref->column_name);
				cte_types.emplace_back(ref->return_type);
				input_proj->expressions.push_back(ref->Clone());
			}
		}
		input_proj->children.push_back(std::move(input));

		yaap::TableIndex cte_ti = GenerateTableIndex();
		std::string cte_name = "__yaap_gset_" + std::to_string(cte_ti.index);
		auto cte = std::make_unique<yaap::LogicalMaterializedCTE>(cte_ti, cte_name);
		cte->output_names = input_proj->output_names;
		for (size_t k = 0; k < input_proj->expressions.size(); ++k)
			cte->output_bindings.push_back(yaap::ColumnBinding{input_proj->table_index, yaap::ProjectionIndex{k}});
		cte->children.push_back(std::move(input_proj));

		std::unique_ptr<yaap::LogicalOperator> union_tree;
		for (size_t s = 0; s < gsets.size(); ++s)
		{
			const auto &gset = gsets[s];
			yaap::TableIndex scan_ti = GenerateTableIndex();
			auto cte_ref = std::make_unique<yaap::LogicalCTERef>(scan_ti, cte_ti, cte_name);
			cte_ref->output_names = cte->output_names;
			cte_ref->output_types = cte_types;

			std::map<std::pair<size_t, size_t>, yaap::ColumnBinding> bmap;
			for (size_t k = 0; k < input_refs.size(); ++k)
				bmap[{input_refs[k]->binding.table_index.index, input_refs[k]->binding.column_index.index}] =
					yaap::ColumnBinding{scan_ti, yaap::ProjectionIndex{k}};

			auto agg_s = std::make_unique<yaap::LogicalAggregate>(GenerateTableIndex(), GenerateTableIndex());
			std::vector<ssize_t> group_pos(group_exprs.size(), -1);
			for (size_t g = 0; g < group_exprs.size(); ++g)
			{
				if (gset.find(group_refs[g]) != gset.end())
				{
					group_pos[g] = static_cast<ssize_t>(agg_s->groups.size());
					agg_s->groups.push_back(CloneExprWithBindingMap(group_exprs[g].get(), bmap));
					agg_s->raw_group_keys.push_back(raw_group_keys[g]);
					agg_s->group_names.push_back(group_names[g]);
				}
			}
			for (size_t a = 0; a < agg_exprs.size(); ++a)
			{
				agg_s->expressions.push_back(CloneExprWithBindingMap(agg_exprs[a].get(), bmap));
				agg_s->raw_aggregate_keys.push_back(raw_agg_keys[a]);
				agg_s->aggregate_names.push_back(agg_names[a]);
			}
			agg_s->children.push_back(std::move(cte_ref));

			auto proj_s = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
			for (size_t g = 0; g < group_exprs.size(); ++g)
			{
				if (group_pos[g] >= 0)
				{
					proj_s->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{agg_s->group_index, yaap::ProjectionIndex{static_cast<size_t>(group_pos[g])}},
						"group", group_names[g], group_types[g]));
				}
				else
				{
					proj_s->expressions.push_back(std::make_unique<yaap::BoundConstantExpression>(
						"NULL", true, group_types[g]));
				}
			}
			for (size_t a = 0; a < agg_exprs.size(); ++a)
			{
				proj_s->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{agg_s->aggregate_index, yaap::ProjectionIndex{a}},
					"agg", agg_names[a], agg_exprs[a]->return_type));
			}
			for (size_t f = 0; f < unique_gfuncs.size(); ++f)
			{
				int32_t mask_val = 0;
				for (Index r : unique_gfuncs[f].refs)
					mask_val = (mask_val << 1) | (gset.find(r) != gset.end() ? 0 : 1);
				proj_s->expressions.push_back(MakeTypedInt32Const(mask_val));
			}
			proj_s->output_names = unified_names;
			proj_s->children.push_back(std::move(agg_s));

			if (!union_tree)
			{
				union_tree = std::move(proj_s);
			}
			else
			{
				auto setop = std::make_unique<yaap::LogicalSetOperation>(
					GenerateTableIndex(), yaap::SetOperationType::UNION, true);
				setop->output_names = unified_names;
				setop->children.push_back(std::move(union_tree));
				setop->children.push_back(std::move(proj_s));
				union_tree = std::move(setop);
			}
		}

		if (union_tree->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION)
			static_cast<yaap::LogicalSetOperation *>(union_tree.get())->output_semantic_keys = unified_keys;
		else if (union_tree->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION)
			static_cast<yaap::LogicalProjection *>(union_tree.get())->output_semantic_keys = unified_keys;
		cte->children.push_back(std::move(union_tree));
		return cte;
	}

	auto aggregate = std::make_unique<yaap::LogicalAggregate>(
		GenerateTableIndex(), GenerateTableIndex());

	ListCell *lc;
	foreach(lc, pg_query->groupClause)
	{
		SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
		TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
		if (!tle)
			throw yaap::UnsupportedQueryException("Group reference not found in targetList");
		auto group_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
		const std::string raw_group_key = ExpressionSemanticKey(group_expr.get());
		PromoteScalarSubqueryExpression(group_expr, input, *this);
		aggregate->groups.push_back(std::move(group_expr));
		aggregate->raw_group_keys.push_back(raw_group_key);
		aggregate->group_names.push_back(
			tle->resname ? tle->resname : DerivedColumnName(aggregate->groups.back().get(), aggregate->group_names.size()));
	}

	auto aggrefs = CollectQueryAggregates(pg_query);
	std::set<std::string> aggregate_fingerprints;
	for (auto *aggref : aggrefs)
	{
		auto aggregate_expr = BindExpression(reinterpret_cast<::Node *>(aggref));
		const std::string raw_fp = ExpressionSemanticKey(aggregate_expr.get());
		if (!aggregate_fingerprints.insert(raw_fp).second)
			continue;
		PromoteScalarSubqueryExpression(aggregate_expr, input, *this);
		aggregate->expressions.push_back(std::move(aggregate_expr));
		aggregate->raw_aggregate_keys.push_back(raw_fp);
		aggregate->aggregate_names.push_back(
			DerivedColumnName(aggregate->expressions.back().get(), aggregate->aggregate_names.size()));
	}

	aggregate->children.push_back(std::move(input));
	return aggregate;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindHaving(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->havingQual == nullptr)
		return input;

	auto having_expr = BindFilterExpression(pg_query->havingQual);
	if (!having_expr)
		throw yaap::UnsupportedQueryException("Failed to bind HAVING condition");
	having_expr = RewriteToProducedBinding(input.get(), std::move(having_expr));
	return BindFilterWithSubqueries(*this, std::move(input), std::move(having_expr));
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindWindow(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (!pg_query->hasWindowFuncs)
		return input;

	std::vector<std::pair<::WindowFunc *, std::string>> collected;
	ListCell *lc;
	foreach(lc, pg_query->targetList)
	{
		TargetEntry *te = static_cast<TargetEntry *>(lfirst(lc));
		if (!te || !te->expr)
			continue;
		std::string name = (!te->resjunk && te->resname) ? std::string(te->resname) : std::string{};
		CollectWindowFuncsInNode(reinterpret_cast<::Node *>(te->expr), name, collected);
	}
	if (collected.empty())
		return input;

	std::vector<Index> winref_order;
	for (const auto &item : collected)
	{
		if (std::find(winref_order.begin(), winref_order.end(), item.first->winref) == winref_order.end())
			winref_order.push_back(item.first->winref);
	}

	for (Index winref : winref_order)
	{
		auto *window_clause = FindWindowClause(pg_query, winref);
		if (!window_clause)
			throw yaap::UnsupportedQueryException("Window clause not found");

		auto window = std::make_unique<yaap::LogicalWindow>(GenerateTableIndex());
		window->winref = winref;

		const int fopts = window_clause->frameOptions;
		yaap::WindowFrameMode frame_mode = yaap::WindowFrameMode::RANGE;
		if (fopts & FRAMEOPTION_GROUPS)
			frame_mode = yaap::WindowFrameMode::GROUPS;
		else if (fopts & FRAMEOPTION_ROWS)
			frame_mode = yaap::WindowFrameMode::ROWS;

		yaap::WindowFrameExclude frame_exclude = yaap::WindowFrameExclude::NO_OTHERS;
		if (fopts & FRAMEOPTION_EXCLUDE_CURRENT_ROW)
			frame_exclude = yaap::WindowFrameExclude::CURRENT_ROW;
		else if (fopts & FRAMEOPTION_EXCLUDE_GROUP)
			frame_exclude = yaap::WindowFrameExclude::GROUP;
		else if (fopts & FRAMEOPTION_EXCLUDE_TIES)
			frame_exclude = yaap::WindowFrameExclude::TIES;

		yaap::WindowFrameBound frame_start = yaap::WindowFrameBound::UNBOUNDED_PRECEDING;
		yaap::WindowFrameBound frame_end = yaap::WindowFrameBound::CURRENT_ROW;
		int64_t start_offset = 0;
		int64_t end_offset = 0;
		yaap::WindowRangeOffset start_range_offset{};
		yaap::WindowRangeOffset end_range_offset{};

		if (!(fopts & FRAMEOPTION_NONDEFAULT))
		{
			frame_start = yaap::WindowFrameBound::UNBOUNDED_PRECEDING;
			frame_end = (window_clause->orderClause == nullptr)
				? yaap::WindowFrameBound::UNBOUNDED_FOLLOWING
				: yaap::WindowFrameBound::CURRENT_ROW;
		}
		else
		{
			if (fopts & FRAMEOPTION_START_UNBOUNDED_PRECEDING)
				frame_start = yaap::WindowFrameBound::UNBOUNDED_PRECEDING;
			else if (fopts & FRAMEOPTION_START_OFFSET_PRECEDING)
			{
				frame_start = yaap::WindowFrameBound::OFFSET_PRECEDING;
				if (frame_mode == yaap::WindowFrameMode::RANGE)
				{
					if (!ExtractRangeOffsetConst(window_clause->startOffset, start_range_offset))
						throw yaap::UnsupportedQueryException("Unsupported window RANGE start offset");
					start_offset = start_range_offset.i64_val;
				}
				else if (!ExtractFrameOffsetConst(window_clause->startOffset, start_offset))
					throw yaap::UnsupportedQueryException("Unsupported window frame start offset");
			}
			else if (fopts & FRAMEOPTION_START_CURRENT_ROW)
				frame_start = yaap::WindowFrameBound::CURRENT_ROW;
			else if (fopts & FRAMEOPTION_START_OFFSET_FOLLOWING)
			{
				frame_start = yaap::WindowFrameBound::OFFSET_FOLLOWING;
				if (frame_mode == yaap::WindowFrameMode::RANGE)
				{
					if (!ExtractRangeOffsetConst(window_clause->startOffset, start_range_offset))
						throw yaap::UnsupportedQueryException("Unsupported window RANGE start offset");
					start_offset = start_range_offset.i64_val;
				}
				else if (!ExtractFrameOffsetConst(window_clause->startOffset, start_offset))
					throw yaap::UnsupportedQueryException("Unsupported window frame start offset");
			}

			if (fopts & FRAMEOPTION_END_UNBOUNDED_FOLLOWING)
				frame_end = yaap::WindowFrameBound::UNBOUNDED_FOLLOWING;
			else if (fopts & FRAMEOPTION_END_OFFSET_PRECEDING)
			{
				frame_end = yaap::WindowFrameBound::OFFSET_PRECEDING;
				if (frame_mode == yaap::WindowFrameMode::RANGE)
				{
					if (!ExtractRangeOffsetConst(window_clause->endOffset, end_range_offset))
						throw yaap::UnsupportedQueryException("Unsupported window RANGE end offset");
					end_offset = end_range_offset.i64_val;
				}
				else if (!ExtractFrameOffsetConst(window_clause->endOffset, end_offset))
					throw yaap::UnsupportedQueryException("Unsupported window frame end offset");
			}
			else if (fopts & FRAMEOPTION_END_CURRENT_ROW)
				frame_end = yaap::WindowFrameBound::CURRENT_ROW;
			else if (fopts & FRAMEOPTION_END_OFFSET_FOLLOWING)
			{
				frame_end = yaap::WindowFrameBound::OFFSET_FOLLOWING;
				if (frame_mode == yaap::WindowFrameMode::RANGE)
				{
					if (!ExtractRangeOffsetConst(window_clause->endOffset, end_range_offset))
						throw yaap::UnsupportedQueryException("Unsupported window RANGE end offset");
					end_offset = end_range_offset.i64_val;
				}
				else if (!ExtractFrameOffsetConst(window_clause->endOffset, end_offset))
					throw yaap::UnsupportedQueryException("Unsupported window frame end offset");
			}
		}

		foreach(lc, window_clause->partitionClause)
		{
			auto *sgc = static_cast<SortGroupClause *>(lfirst(lc));
			if (!OidIsValid(sgc->sortop))
				throw yaap::UnsupportedQueryException("Window PARTITION BY column lacks sort operator");
			auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (!tle)
				throw yaap::UnsupportedQueryException("Window partition ref not found in targetList");
			auto pexpr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			if (!pexpr)
				throw yaap::UnsupportedQueryException("Failed to bind window partition expression");
			pexpr = RewriteToProducedBinding(input.get(), std::move(pexpr));
			if (PromoteScalarSubqueryExpression(pexpr, input, *this))
				pexpr = RewriteToProducedBinding(input.get(), std::move(pexpr));
			window->partitions.push_back(std::move(pexpr));
		}

		foreach(lc, window_clause->orderClause)
		{
			auto *sgc = static_cast<SortGroupClause *>(lfirst(lc));
			auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (!tle)
				throw yaap::UnsupportedQueryException("Window order ref not found in targetList");
			yaap::OrderByNode order_node;
			order_node.nulls_first = sgc->nulls_first;
			bool asc = true;
			const Oid tle_type = InvokePgKernelCall([&]() {
				return exprType(reinterpret_cast<const ::Node *>(tle->expr));
			});
			if (!InvokePgKernelCall([&]() { return pg_yaap_compat_is_ordering_op_asc(tle_type, sgc->sortop, &asc); }))
				throw yaap::UnsupportedQueryException("Unsupported window ORDER BY sort operator");
			order_node.ascending = asc;
			order_node.expression = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			if (!order_node.expression)
				throw yaap::UnsupportedQueryException("Failed to bind window order expression");
			order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression));
			if (PromoteScalarSubqueryExpression(order_node.expression, input, *this))
				order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression));
			window->orders.push_back(std::move(order_node));
		}

		for (const auto &item : collected)
		{
			::WindowFunc *window_func = item.first;
			if (window_func->winref != winref)
				continue;
			const std::string function_name = LookupProcNameStr(window_func->winfnoid);
			const yaap::WindowFunctionKind kind = FunctionBinder::ClassifyWindow(function_name);
			if (!IsExecutorSupportedWindowKind(kind))
				throw yaap::UnsupportedQueryException("Unsupported window function: " + function_name);

			yaap::WindowExprNode wnode;
			wnode.function_name = function_name;
			wnode.kind = kind;
			const LogicalType base_ret_lt = TypeBinder::BindType(
				static_cast<uint32_t>(window_func->wintype),
				-1,
				static_cast<uint32_t>(window_func->wincollid),
				type_registry_).logical_type;
			wnode.output_name = !item.second.empty()
				? item.second
				: ("window" + std::to_string(window->output_names.size() + 1));
			wnode.frame_mode = frame_mode;
			wnode.frame_start = frame_start;
			wnode.frame_end = frame_end;
			wnode.frame_exclude = frame_exclude;
			wnode.start_offset = start_offset;
			wnode.end_offset = end_offset;
			wnode.start_range_offset = start_range_offset;
			wnode.end_range_offset = end_range_offset;
			std::unique_ptr<yaap::Expression> win_arg_guard;
			if (window_func->aggfilter != nullptr)
			{
				if (kind != yaap::WindowFunctionKind::SUM &&
					kind != yaap::WindowFunctionKind::COUNT &&
					kind != yaap::WindowFunctionKind::COUNT_STAR &&
					kind != yaap::WindowFunctionKind::AVG &&
					kind != yaap::WindowFunctionKind::MIN &&
					kind != yaap::WindowFunctionKind::MAX)
				{
					throw yaap::UnsupportedQueryException(
						"Unsupported query shape: window function with FILTER clause: " + function_name);
				}
				auto filter_expr = BindExpression(reinterpret_cast<::Node *>(window_func->aggfilter));
				if (!filter_expr)
					throw yaap::UnsupportedQueryException("Failed to bind WindowFunc FILTER clause");
				filter_expr = RewriteToProducedBinding(input.get(), std::move(filter_expr));
				wnode.raw_filter_key = ExpressionSemanticKey(filter_expr.get());
				PromoteScalarSubqueryExpression(filter_expr, input, *this);
				filter_expr = RewriteToProducedBinding(input.get(), std::move(filter_expr));
				auto guard_case = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
				guard_case->case_checks.push_back(
					yaap::CaseCheck{filter_expr->Copy(), MakeTypedBoolConst(true)});
				guard_case->else_expr = MakeTypedBoolConst(false);
				win_arg_guard = std::move(guard_case);
				wnode.filter_expr = std::move(filter_expr);
			}
			std::vector<std::unique_ptr<yaap::Expression>> raw_args;
			ListCell *alc;
			foreach(alc, window_func->args)
			{
				auto arg_expr = BindExpression(static_cast<::Node *>(lfirst(alc)));
				if (!arg_expr)
					throw yaap::UnsupportedQueryException("Failed to bind WindowFunc argument");
				arg_expr = RewriteToProducedBinding(input.get(), std::move(arg_expr));
				raw_args.push_back(std::move(arg_expr));
			}
			CoerceLagLeadArgs(kind, raw_args, type_registry_);
			for (auto &arg_expr : raw_args)
			{
				wnode.raw_arg_keys.push_back(ExpressionSemanticKey(arg_expr.get()));
				PromoteScalarSubqueryExpressionWithGuard(arg_expr, input, *this, win_arg_guard.get());
				arg_expr = RewriteToProducedBinding(input.get(), std::move(arg_expr));
				wnode.args.push_back(std::move(arg_expr));
			}
			CoerceLagLeadArgs(kind, wnode.args, type_registry_);
			wnode.return_type = ComputeWindowReturnType(kind, base_ret_lt, wnode.args);

			bool duplicate = false;
			for (const auto &existing : window->window_exprs)
			{
				if (existing.function_name == wnode.function_name &&
					existing.args.size() == wnode.args.size() &&
					(existing.filter_expr == nullptr) == (wnode.filter_expr == nullptr))
				{
					bool all_same = true;
					for (size_t a = 0; a < existing.args.size(); ++a)
					{
						if (ExpressionSemanticKey(existing.args[a].get()) !=
							ExpressionSemanticKey(wnode.args[a].get()))
						{
							all_same = false;
							break;
						}
					}
					if (all_same && existing.filter_expr != nullptr && wnode.filter_expr != nullptr)
					{
						if (ExpressionSemanticKey(existing.filter_expr.get()) !=
							ExpressionSemanticKey(wnode.filter_expr.get()))
							all_same = false;
					}
					if (all_same) { duplicate = true; break; }
				}
			}
			if (duplicate)
				continue;

			window->function_names.push_back(wnode.function_name);
			window->output_names.push_back(wnode.output_name);
			window->window_exprs.push_back(std::move(wnode));
		}

		window->children.push_back(std::move(input));
		input = std::move(window);
	}
	return input;
}

}  // namespace yaap::postgres
