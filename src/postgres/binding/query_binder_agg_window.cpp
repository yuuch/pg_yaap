#include "postgres/binding/pg_const_fold_probe.hpp"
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
	if (IsA(node, CoalesceExpr))
	{
		auto *ce = reinterpret_cast<CoalesceExpr *>(node);
		ListCell *lc = nullptr;
		foreach(lc, ce->args)
		{
			::Node *arg = static_cast<::Node *>(lfirst(lc));
			if (CollectAggrefNodesWalker(arg, context))
				return true;
			try { if (TryEvalStaticPgNonNullConst(arg)) break; }
			catch (...) { ctx->cpp_exc = std::current_exception(); return true; }
		}
		return false;
	}
	if (IsA(node, CaseExpr))
	{
		auto *ce = reinterpret_cast<CaseExpr *>(node);
		if (ce->arg == nullptr)
		{
			ListCell *lc = nullptr;
			foreach(lc, ce->args)
			{
				auto *cw = static_cast<CaseWhen *>(lfirst(lc));
				if (cw == nullptr)
					continue;
				if (CollectAggrefNodesWalker(reinterpret_cast<::Node *>(cw->expr), context))
					return true;
				bool is_static = false, truth = false;
				try { is_static = TryEvalStaticPgBoolWhen(reinterpret_cast<const ::Node *>(cw->expr), truth); }
				catch (...) { ctx->cpp_exc = std::current_exception(); return true; }
				if (is_static)
				{
					if (!truth)
						continue;
					return CollectAggrefNodesWalker(reinterpret_cast<::Node *>(cw->result), context);
				}
				if (CollectAggrefNodesWalker(reinterpret_cast<::Node *>(cw->result), context))
					return true;
			}
			return ce->defresult != nullptr &&
				   CollectAggrefNodesWalker(reinterpret_cast<::Node *>(ce->defresult), context);
		}
	}
	return expression_tree_walker(node, CollectAggrefNodesWalker, context);
}

struct UngroupedVarWalkContext {
	std::vector<Var *> *vars = nullptr;
	std::exception_ptr cpp_exc;
};

bool
CollectUngroupedVarsWalker(::Node *node, void *context)
{
	if (node == nullptr)
		return false;
	if (IsA(node, Aggref) || IsA(node, GroupingFunc))
		return false;
	if (IsA(node, SubLink))
	{
		auto *sublink = reinterpret_cast<SubLink *>(node);
		return CollectUngroupedVarsWalker(sublink->testexpr, context);
	}
	auto *ctx = static_cast<UngroupedVarWalkContext *>(context);
	if (IsA(node, Var))
	{
		try
		{
			auto *var = reinterpret_cast<Var *>(node);
			if (var->varlevelsup == 0 && var->varattno > 0)
				ctx->vars->push_back(var);
			return false;
		}
		catch (...)
		{
			ctx->cpp_exc = std::current_exception();
			return true;
		}
	}
	return expression_tree_walker(node, CollectUngroupedVarsWalker, context);
}

}  // namespace

namespace binder_detail {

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

}  // namespace binder_detail

namespace {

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
	std::exception_ptr cpp_exc;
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
		try
		{
			ctx->out->emplace_back(reinterpret_cast<::WindowFunc *>(node),
								   ctx->at_top ? ctx->name : std::string{});
		}
		catch (...)
		{
			ctx->cpp_exc = std::current_exception();
			return true;
		}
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
	if (ctx.cpp_exc)
		std::rethrow_exception(ctx.cpp_exc);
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
			if (pg_bound_ret.id == LogicalTypeId::VARNUMERIC ||
				(pg_bound_ret.id == LogicalTypeId::DECIMAL &&
				 !args.empty() && args[0] && args[0]->return_type.id == LogicalTypeId::VARNUMERIC))
				return LogicalType::VarNumeric();
			if (pg_bound_ret.id == LogicalTypeId::DECIMAL)
			{
				const bool is_dec_in =
					(!args.empty() && args[0] && args[0]->return_type.id == LogicalTypeId::DECIMAL);
				const int8_t in_scale = is_dec_in ? args[0]->return_type.scale : int8_t{0};
				const int in_prec = is_dec_in ? static_cast<int>(args[0]->return_type.precision) : 0;
				const int8_t out_scale = yaap::core::ComputeAvgDecimalScale(
					in_prec, static_cast<int>(in_scale), is_dec_in);
				return LogicalType::Decimal(38, out_scale);
			}
			return pg_bound_ret;
		}
		case yaap::WindowFunctionKind::SUM:
		{
			if ((pg_bound_ret.id == LogicalTypeId::DECIMAL ||
				 pg_bound_ret.id == LogicalTypeId::VARNUMERIC) &&
				!args.empty() && args[0])
			{
				const LogicalType &arg_lt = args[0]->return_type;
				if (arg_lt.id == LogicalTypeId::VARNUMERIC)
					return LogicalType::VarNumeric();
				if (arg_lt.id == LogicalTypeId::DECIMAL)
				{
					if (pg_bound_ret.id == LogicalTypeId::VARNUMERIC &&
						(arg_lt.precision == 0 || arg_lt.precision > 18))
						return LogicalType::VarNumeric();
					return LogicalType::Decimal(38, arg_lt.scale);
				}
				if (arg_lt.id == LogicalTypeId::BIGINT)
					return LogicalType::Decimal(38, 0);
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

	if (pg_query->groupingSets != nullptr)
	{
		if (auto gs_plan = BindGroupingSetsAggregate(pg_query, input))
			return gs_plan;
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
		shared_state_->raw_group_keys[aggregate->group_index.index].push_back(raw_group_key);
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
		shared_state_->raw_aggregate_keys[aggregate->aggregate_index.index].push_back(raw_fp);
		aggregate->aggregate_names.push_back(
			DerivedColumnName(aggregate->expressions.back().get(), aggregate->aggregate_names.size()));
	}

	/*
	 * PostgreSQL permits ungrouped base columns that are functionally dependent
	 * on a PRIMARY KEY present in GROUP BY (recorded via Query::constraintDeps).
	 * Because each FD column has a single value per group, appending it to the
	 * group list preserves exact PG semantics (including NULL-extended outer
	 * join rows) and keeps every downstream reference bound to the aggregate.
	 */
	if (pg_query->groupClause != nullptr &&
		pg_query->groupingSets == nullptr &&
		pg_query->constraintDeps != nullptr)
	{
		std::vector<Var *> candidate_vars;
		UngroupedVarWalkContext walk_ctx{&candidate_vars, nullptr};
		auto walk_ungrouped = [&](::Node *n) {
			InvokePgKernelCall([&]() { (void) CollectUngroupedVarsWalker(n, &walk_ctx); });
			if (walk_ctx.cpp_exc)
				std::rethrow_exception(walk_ctx.cpp_exc);
		};
		ListCell *tlc = nullptr;
		foreach(tlc, pg_query->targetList)
		{
			auto *te = static_cast<TargetEntry *>(lfirst(tlc));
			if (te != nullptr && te->expr != nullptr)
				walk_ungrouped(reinterpret_cast<::Node *>(te->expr));
		}
		if (pg_query->havingQual != nullptr)
			walk_ungrouped(pg_query->havingQual);
		if (!candidate_vars.empty())
		{
			auto &agg_raw_groups = shared_state_->raw_group_keys[aggregate->group_index.index];
			std::set<std::string> group_key_set(
				agg_raw_groups.begin(), agg_raw_groups.end());
			const auto produced_outputs = CollectProducedOutputs(input.get(), shared_state_.get());
			for (Var *var : candidate_vars)
			{
				auto var_expr = BindExpression(reinterpret_cast<::Node *>(var));
				if (!var_expr || var_expr->type != yaap::ExpressionType::BOUND_COLUMN_REF)
					continue;
				const std::string raw_key = ExpressionSemanticKey(var_expr.get());
				if (group_key_set.count(raw_key) > 0)
					continue;
				const auto &binding = static_cast<yaap::BoundColumnRefExpression *>(var_expr.get())->binding;
				bool found_in_input = false;
				for (const auto &out : produced_outputs)
				{
					if (SameBinding(out.binding, binding) ||
						(out.has_source_binding && SameBinding(out.source_binding, binding)))
					{
						found_in_input = true;
						break;
					}
				}
				if (!found_in_input)
					continue;
				group_key_set.insert(raw_key);
				aggregate->group_names.push_back(
					DerivedColumnName(var_expr.get(), aggregate->group_names.size()));
				aggregate->groups.push_back(std::move(var_expr));
				agg_raw_groups.push_back(raw_key);
			}
		}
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
	having_expr = RewriteToProducedBinding(input.get(), std::move(having_expr), shared_state_.get());
	return BindFilterWithSubqueries(
		*this, std::move(input), std::move(having_expr), /*allow_onetime_gate=*/true);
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
			auto pexpr = TryBindGroupingSetSortGroupRef(sgc->tleSortGroupRef);
			if (!pexpr)
				pexpr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			if (!pexpr)
				throw yaap::UnsupportedQueryException("Failed to bind window partition expression");
			pexpr = RewriteToProducedBinding(input.get(), std::move(pexpr), shared_state_.get());
			if (PromoteScalarSubqueryExpression(pexpr, input, *this))
				pexpr = RewriteToProducedBinding(input.get(), std::move(pexpr), shared_state_.get());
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
			order_node.expression = TryBindGroupingSetSortGroupRef(sgc->tleSortGroupRef);
			if (!order_node.expression)
				order_node.expression = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			if (!order_node.expression)
				throw yaap::UnsupportedQueryException("Failed to bind window order expression");
			order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression), shared_state_.get());
			if (PromoteScalarSubqueryExpression(order_node.expression, input, *this))
				order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression), shared_state_.get());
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
			WindowSemanticKeys wsem;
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
				filter_expr = RewriteToProducedBinding(input.get(), std::move(filter_expr), shared_state_.get());
				wsem.raw_filter_key = ExpressionSemanticKey(filter_expr.get());
				PromoteScalarSubqueryExpression(filter_expr, input, *this);
				filter_expr = RewriteToProducedBinding(input.get(), std::move(filter_expr), shared_state_.get());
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
				arg_expr = RewriteToProducedBinding(input.get(), std::move(arg_expr), shared_state_.get());
				raw_args.push_back(std::move(arg_expr));
			}
			CoerceLagLeadArgs(kind, raw_args, type_registry_);
			for (auto &arg_expr : raw_args)
			{
				wsem.raw_arg_keys.push_back(ExpressionSemanticKey(arg_expr.get()));
				PromoteScalarSubqueryExpressionWithGuard(arg_expr, input, *this, win_arg_guard.get());
				arg_expr = RewriteToProducedBinding(input.get(), std::move(arg_expr), shared_state_.get());
				wnode.args.push_back(std::move(arg_expr));
			}
			CoerceLagLeadArgs(kind, wnode.args, type_registry_);
			if ((kind == yaap::WindowFunctionKind::SUM ||
				 kind == yaap::WindowFunctionKind::AVG) &&
				(wnode.args.size() != 1 || !wnode.args[0] ||
				 !yaap::IsWindowSumAvgSupportedArgType(wnode.args[0]->return_type)))
			{
				throw yaap::UnsupportedQueryException(
					"Unsupported window function argument type for: " + function_name);
			}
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
			shared_state_->window_semantic_keys[window->table_index.index].push_back(std::move(wsem));
		}

		window->children.push_back(std::move(input));
		input = std::move(window);
	}
	return input;
}

}  // namespace yaap::postgres
