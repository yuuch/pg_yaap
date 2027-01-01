#include "postgres/binding/query_binder_internal.hpp"

namespace yaap::postgres {

using namespace binder_detail;

namespace {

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
	return PG_YAAP_EXPR_TREE_WALKER(node, CollectGroupingFuncNodesWalker, context);
}

std::vector<GroupingFunc *>
CollectQueryGroupingFuncs(const ::Query *pg_query)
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
ExpandQueryGroupingSets(const ::Query *pg_query)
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

}  // namespace

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindGroupingSetsAggregate(const ::Query *pg_query,
									   std::unique_ptr<yaap::LogicalOperator> &input)
{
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
	else if (pg_query->groupingSets == nullptr && !raw_gfuncs.empty())
	{
		std::set<Index> all_refs;
		ListCell *lc;
		foreach(lc, pg_query->groupClause)
			all_refs.insert(static_cast<SortGroupClause *>(lfirst(lc))->tleSortGroupRef);
		gsets.push_back(std::move(all_refs));
		use_grouping_sets_expansion = true;
	}
	if (!use_grouping_sets_expansion)
		return nullptr;

	auto aggregate = std::make_unique<yaap::LogicalAggregate>(
		GenerateTableIndex(), GenerateTableIndex());

	std::vector<Index> group_refs;
	std::unordered_map<Index, size_t> ref_to_group_idx;
	ListCell *lc;
	foreach(lc, pg_query->groupClause)
	{
		SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
		TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
		if (!tle)
			throw yaap::UnsupportedQueryException("Group reference not found in targetList");
		auto group_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
		if (!group_expr)
			throw yaap::UnsupportedQueryException("Failed to bind GROUPING SETS group expression");
		const BinderExprKey raw_group_key = MakeBinderExprKey(group_expr.get());
		const size_t g_idx = aggregate->groups.size();
		ref_to_group_idx[sgc->tleSortGroupRef] = g_idx;
		group_refs.push_back(sgc->tleSortGroupRef);
		std::string gname = tle->resname
			? std::string(tle->resname)
			: DerivedColumnName(group_expr.get(), g_idx);
		const LogicalType gtype = group_expr->return_type;
		shared_state_->raw_group_keys[aggregate->group_index.index].push_back(raw_group_key);
		aggregate->group_names.push_back(gname);
		aggregate->groups.push_back(std::move(group_expr));
		grouping_set_ref_bindings_[sgc->tleSortGroupRef] = GroupingSetRefBinding{
			yaap::ColumnBinding{aggregate->group_index, yaap::ProjectionIndex{g_idx}},
			std::move(gname),
			gtype};
	}

	aggregate->grouping_sets.reserve(gsets.size());
	for (const auto &gs : gsets)
	{
		std::set<size_t> indexed_gs;
		for (Index ref : gs)
		{
			auto it = ref_to_group_idx.find(ref);
			if (it == ref_to_group_idx.end())
				throw yaap::UnsupportedQueryException("GroupingSet sortgroupref missing from groupClause");
			indexed_gs.insert(it->second);
		}
		aggregate->grouping_sets.push_back(std::move(indexed_gs));
	}

	auto aggrefs = CollectQueryAggregates(pg_query);
	BinderExprKeySet aggregate_fingerprints;
	for (auto *aggref : aggrefs)
	{
		auto aggregate_expr = BindExpression(reinterpret_cast<::Node *>(aggref));
		if (!aggregate_expr)
			throw yaap::UnsupportedQueryException("Failed to bind GROUPING SETS aggregate expression");
		const BinderExprKey raw_fp = MakeBinderExprKey(aggregate_expr.get());
		if (!aggregate_fingerprints.insert(raw_fp).second)
			continue;
		aggregate->aggregate_names.push_back(
			DerivedColumnName(aggregate_expr.get(), aggregate->aggregate_names.size()));
		shared_state_->raw_aggregate_keys[aggregate->aggregate_index.index].push_back(raw_fp);
		aggregate->expressions.push_back(std::move(aggregate_expr));
	}

	BinderExprKeySet gfunc_seen;
	if (!raw_gfuncs.empty())
		aggregate->grouping_func_index = GenerateTableIndex();
	for (auto *gf : raw_gfuncs)
	{
		auto gf_expr = BindExpression(reinterpret_cast<::Node *>(gf));
		if (!gf_expr)
			throw yaap::UnsupportedQueryException("Failed to bind GROUPING() expression");
		const BinderExprKey raw_key = MakeBinderExprKey(gf_expr.get());
		if (!gfunc_seen.insert(raw_key).second)
			continue;
		std::vector<size_t> gf_indices;
		ListCell *rlc;
		foreach(rlc, gf->refs)
		{
			const Index ref = static_cast<Index>(lfirst_int(rlc));
			auto it = ref_to_group_idx.find(ref);
			if (it == ref_to_group_idx.end())
				throw yaap::UnsupportedQueryException("GROUPING() reference missing from groupClause");
			gf_indices.push_back(it->second);
		}
		shared_state_->raw_grouping_func_keys[aggregate->grouping_func_index.index].push_back(raw_key);
		aggregate->grouping_functions.push_back(std::move(gf_indices));
	}

	aggregate->children.push_back(std::move(input));
	return aggregate;
}

}  // namespace yaap::postgres
