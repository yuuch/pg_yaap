#include "optimizer/rules/aggregation/scalar_aggregate_fusion.hpp"

#include "optimizer/analysis/expression_identity.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/rules/subtree_rewrite.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {


bool
IsFusionSafeNonThrowingExpr(const Expression *expr) noexcept
{
	return core::IsGuaranteedNonThrowingExpr(
		expr, /*allow_window_ref=*/false, /*allow_single_table_i16_sum_i64=*/false);
}

bool
ExprOnlyReferencesSingleTablePlain(const Expression *expr,
								   size_t allowed_table_idx,
								   size_t max_col_bound) noexcept
{
	if (!expr)
		return true;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *col = static_cast<const BoundColumnRefExpression *>(expr);
			return col->binding.table_index.index == allowed_table_idx &&
				   col->binding.column_index.index < max_col_bound;
		}
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_PARAM:
		case ExpressionType::BOUND_SQL_VALUE:
			return true;
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->winref != 0)
				return false;
			for (const auto &ch : fn->children)
			{
				if (!ExprOnlyReferencesSingleTablePlain(ch.get(), allowed_table_idx, max_col_bound))
					return false;
			}
			return ExprOnlyReferencesSingleTablePlain(
				fn->filter_expr.get(), allowed_table_idx, max_col_bound);
		}
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(expr)->children)
			{
				if (!ExprOnlyReferencesSingleTablePlain(ch.get(), allowed_table_idx, max_col_bound))
					return false;
			}
			return true;
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (!ExprOnlyReferencesSingleTablePlain(
						chk.when_expr.get(), allowed_table_idx, max_col_bound) ||
					!ExprOnlyReferencesSingleTablePlain(
						chk.then_expr.get(), allowed_table_idx, max_col_bound))
				{
					return false;
				}
			}
			return ExprOnlyReferencesSingleTablePlain(
				c->else_expr.get(), allowed_table_idx, max_col_bound);
		}
		case ExpressionType::BOUND_CAST:
			return ExprOnlyReferencesSingleTablePlain(
				static_cast<const BoundCastExpression *>(expr)->child.get(),
				allowed_table_idx,
				max_col_bound);
		default:
			return false;
	}
}

void
FlattenAndConjuncts(std::unique_ptr<Expression> expr,
					std::vector<std::unique_ptr<Expression>> &out)
{
	if (!expr)
		return;
	if (expr->type == ExpressionType::BOUND_CONJUNCTION &&
		static_cast<BoundConjunctionExpression *>(expr.get())->conjunction_kind ==
			ConjunctionKind::AND)
	{
		auto *conj = static_cast<BoundConjunctionExpression *>(expr.get());
		for (auto &ch : conj->children)
			FlattenAndConjuncts(std::move(ch), out);
		return;
	}
	out.push_back(std::move(expr));
}

std::unique_ptr<Expression>
CombineConjunctsAnd(std::vector<std::unique_ptr<Expression>> parts)
{
	if (parts.empty())
		return nullptr;
	if (parts.size() == 1)
		return std::move(parts[0]);
	auto conj = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::AND);
	conj->return_type = core::LogicalType::Boolean();
	conj->children = std::move(parts);
	return conj;
}

struct FuseableScalarAggBranch {
	size_t branch_pos = 0;
	LogicalOperator *root_op = nullptr;
	const LogicalGet *orig_get = nullptr;
	const LogicalAggregate *orig_agg = nullptr;
	std::vector<std::unique_ptr<BoundAggregateExpression>> inlined_aggs;
	std::vector<std::string> agg_names;
	std::vector<std::unique_ptr<Expression>> filter_conjuncts;
	std::map<BindingKey, std::unique_ptr<Expression>> output_binding_exprs;
};

bool
TryExtractFuseableScalarAggBranch(LogicalOperator *branch_root,
								  size_t branch_pos,
								  FuseableScalarAggBranch &out)
{
	if (!branch_root)
		return false;
	std::vector<const LogicalProjection *> top_projs;
	const LogicalOperator *cur = branch_root;
	while (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		   cur->children.size() == 1)
	{
		top_projs.push_back(static_cast<const LogicalProjection *>(cur));
		cur = cur->children[0].get();
	}
	if (!cur || cur->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
		cur->children.size() != 1 || !cur->children[0])
	{
		return false;
	}
	const auto *agg = static_cast<const LogicalAggregate *>(cur);
	if (!agg->groups.empty() || agg->expressions.empty())
		return false;

	std::vector<const LogicalOperator *> below_ops;
	const LogicalOperator *scan_cur = agg->children[0].get();
	while (scan_cur &&
		   (scan_cur->type == LogicalOperatorType::LOGICAL_PROJECTION ||
			scan_cur->type == LogicalOperatorType::LOGICAL_FILTER) &&
		   scan_cur->children.size() == 1 && scan_cur->children[0])
	{
		below_ops.push_back(scan_cur);
		scan_cur = scan_cur->children[0].get();
	}
	if (!scan_cur || scan_cur->type != LogicalOperatorType::LOGICAL_GET)
		return false;
	const auto *get = static_cast<const LogicalGet *>(scan_cur);
	if (get->relid == 0 || get->tablesample.method != TableSampleMethod::NONE ||
		get->output_types.empty())
	{
		return false;
	}

	std::vector<std::unique_ptr<Expression>> working_aggs;
	working_aggs.reserve(agg->expressions.size());
	std::vector<std::string> agg_names;
	agg_names.reserve(agg->expressions.size());
	for (size_t i = 0; i < agg->expressions.size(); ++i)
	{
		if (!agg->expressions[i] || agg->expressions[i]->type != ExpressionType::BOUND_AGGREGATE)
			return false;
		working_aggs.push_back(agg->expressions[i]->Copy());
		agg_names.push_back(i < agg->aggregate_names.size()
								? agg->aggregate_names[i]
								: "agg" + std::to_string(i));
	}

	std::vector<std::unique_ptr<Expression>> raw_filters;
	for (const LogicalOperator *bop : below_ops)
	{
		if (bop->type == LogicalOperatorType::LOGICAL_FILTER)
		{
			const auto *flt = static_cast<const LogicalFilter *>(bop);
			for (const auto &fe : flt->expressions)
			{
				if (!fe)
					return false;
				raw_filters.push_back(fe->Copy());
			}
		}
		else
		{
			const auto *proj = static_cast<const LogicalProjection *>(bop);
			std::map<BindingKey, const Expression *> subst;
			for (size_t c = 0; c < proj->expressions.size(); ++c)
				subst[{proj->table_index.index, c}] = proj->expressions[c].get();
			bool ok = true;
			for (auto &ae : working_aggs)
			{
				ae = SubstituteBindingsWithExprMap(ae.get(), subst, ok);
				if (!ok || !ae)
					return false;
			}
			for (auto &fe : raw_filters)
			{
				fe = SubstituteBindingsWithExprMap(fe.get(), subst, ok);
				if (!ok || !fe)
					return false;
			}
		}
	}
	for (const auto &gf : get->filters)
	{
		if (!gf)
			return false;
		raw_filters.push_back(gf->Copy());
	}

	std::vector<std::unique_ptr<Expression>> conjuncts;
	for (auto &rf : raw_filters)
		FlattenAndConjuncts(std::move(rf), conjuncts);

	const size_t get_tidx = get->table_index.index;
	const size_t get_ncols = get->output_types.size();
	for (const auto &ce : conjuncts)
	{
		if (!ce ||
			!ExprOnlyReferencesSingleTablePlain(ce.get(), get_tidx, get_ncols) ||
			!IsFusionSafeNonThrowingExpr(ce.get()))
		{
			return false;
		}
	}

	std::vector<std::unique_ptr<BoundAggregateExpression>> final_aggs;
	final_aggs.reserve(working_aggs.size());
	for (auto &ae : working_aggs)
	{
		if (!ae || ae->type != ExpressionType::BOUND_AGGREGATE)
			return false;
		auto *ba = static_cast<BoundAggregateExpression *>(ae.get());
		if (!core::IsFusionSafeAggregateExpr(ba))
			return false;
		for (const auto &ch : ba->children)
		{
			if (!ExprOnlyReferencesSingleTablePlain(ch.get(), get_tidx, get_ncols))
				return false;
		}
		if (ba->filter_expr &&
			!ExprOnlyReferencesSingleTablePlain(ba->filter_expr.get(), get_tidx, get_ncols))
		{
			return false;
		}
		ae.release();
		final_aggs.emplace_back(ba);
	}

	std::map<BindingKey, std::unique_ptr<Expression>> output_exprs;
	for (size_t j = 0; j < final_aggs.size(); ++j)
	{
		output_exprs[{agg->aggregate_index.index, j}] = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{agg->aggregate_index, ProjectionIndex{j}},
			"agg",
			agg_names[j],
			final_aggs[j]->return_type);
	}
	for (auto it = top_projs.rbegin(); it != top_projs.rend(); ++it)
	{
		const LogicalProjection *tp = *it;
		std::map<BindingKey, const Expression *> subst;
		for (const auto &kv : output_exprs)
			subst[kv.first] = kv.second.get();
		for (size_t c = 0; c < tp->expressions.size(); ++c)
		{
			if (!tp->expressions[c])
				return false;
			bool ok = true;
			auto folded = SubstituteBindingsWithExprMap(tp->expressions[c].get(), subst, ok);
			if (!ok || !folded ||
				!ExprOnlyReferencesSingleTablePlain(
					folded.get(), agg->aggregate_index.index, final_aggs.size()))
			{
				return false;
			}
			output_exprs[{tp->table_index.index, c}] = std::move(folded);
		}
	}

	out.branch_pos = branch_pos;
	out.root_op = branch_root;
	out.orig_get = get;
	out.orig_agg = agg;
	out.inlined_aggs = std::move(final_aggs);
	out.agg_names = std::move(agg_names);
	out.filter_conjuncts = std::move(conjuncts);
	out.output_binding_exprs = std::move(output_exprs);
	return true;
}

struct FusedRelationKey {
	unsigned int relid = 0;
	bool is_partitioned = false;
	bool empty_partitions = false;
	size_t num_cols = 0;

	bool operator<(const FusedRelationKey &o) const
	{
		if (relid != o.relid)
			return relid < o.relid;
		if (is_partitioned != o.is_partitioned)
			return is_partitioned < o.is_partitioned;
		if (empty_partitions != o.empty_partitions)
			return empty_partitions < o.empty_partitions;
		return num_cols < o.num_cols;
	}
};

FusedRelationKey
MakeFusedRelationKey(const LogicalGet &get)
{
	FusedRelationKey k;
	k.relid = get.relid;
	k.is_partitioned = get.is_partitioned;
	/* Never fuse `ONLY pt` (empty leaf set) with `pt` (non-empty leaf set);
	 * non-empty surviving leaf sets from pruned branches still union safely
	 * because each branch retains its own FILTER (WHERE ...) predicate. */
	k.empty_partitions = (get.is_partitioned && get.partitions.empty());
	k.num_cols = get.output_types.size();
	return k;
}

bool
IsConstOrParamWithoutColumns(const Expression *expr) noexcept
{
	if (!expr)
		return false;
	if (expr->type == ExpressionType::BOUND_CONSTANT ||
		expr->type == ExpressionType::BOUND_PARAM ||
		expr->type == ExpressionType::BOUND_SQL_VALUE)
	{
		return true;
	}
	if (expr->type == ExpressionType::BOUND_CAST)
		return IsConstOrParamWithoutColumns(static_cast<const BoundCastExpression *>(expr)->child.get());
	return false;
}

bool
TryExtractSingleColEqColIdx(const Expression *expr, size_t table_index, size_t &out_col_idx) noexcept
{
	if (!expr || expr->type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
	if (fn->function_name != "=" || fn->winref != 0 || fn->filter_expr != nullptr ||
		fn->children.size() != 2 || !fn->children[0] || !fn->children[1])
	{
		return false;
	}
	auto check_pair = [&](const Expression *lhs, const Expression *rhs) -> bool {
		if (lhs->type != ExpressionType::BOUND_COLUMN_REF || !IsConstOrParamWithoutColumns(rhs))
			return false;
		const auto *col = static_cast<const BoundColumnRefExpression *>(lhs);
		if (col->binding.table_index.index != table_index)
			return false;
		out_col_idx = col->binding.column_index.index;
		return true;
	};
	return check_pair(fn->children[0].get(), fn->children[1].get()) ||
		   check_pair(fn->children[1].get(), fn->children[0].get());
}

std::vector<std::vector<FuseableScalarAggBranch *>>
PartitionScalarAggGroupIntoChunks(const std::vector<FuseableScalarAggBranch *> &group)
{
	if (group.size() <= 2)
		return {group};

	static constexpr size_t kMaxGeneralFusedDisjuncts = 16;
	static constexpr size_t kMaxSameColEqFusedDisjuncts = 64;

	std::vector<std::vector<std::pair<std::string, const Expression *>>> branch_ckeys(group.size());
	for (size_t b = 0; b < group.size(); ++b)
	{
		const auto *br = group[b];
		if (br->filter_conjuncts.empty())
			return {group};
		const size_t tidx = br->orig_get->table_index.index;
		std::set<std::string> seen;
		for (const auto &ce : br->filter_conjuncts)
		{
			bool ok = true;
			std::string ckey = CanonicalSingleGetFilterKey(ce.get(), tidx, ok);
			if (!ok)
				return {group};
			if (seen.insert(ckey).second)
				branch_ckeys[b].push_back({std::move(ckey), ce.get()});
		}
		std::sort(branch_ckeys[b].begin(), branch_ckeys[b].end(),
				  [](const auto &a, const auto &c) { return a.first < c.first; });
	}

	std::set<std::string> common_keys;
	for (const auto &kv : branch_ckeys[0])
	{
		bool in_all = true;
		for (size_t b = 1; b < group.size(); ++b)
		{
			bool found = false;
			for (const auto &okv : branch_ckeys[b])
			{
				if (okv.first == kv.first)
				{
					found = true;
					break;
				}
			}
			if (!found)
			{
				in_all = false;
				break;
			}
		}
		if (in_all)
			common_keys.insert(kv.first);
	}

	bool all_same_col_eq = true;
	bool have_eq_col = false;
	size_t eq_col_idx = 0;
	for (size_t b = 0; b < group.size(); ++b)
	{
		const size_t tidx = group[b]->orig_get->table_index.index;
		const Expression *sole_rem = nullptr;
		size_t rem_cnt = 0;
		for (const auto &kv : branch_ckeys[b])
		{
			if (common_keys.count(kv.first) == 0)
			{
				sole_rem = kv.second;
				++rem_cnt;
			}
		}
		if (rem_cnt == 0)
			return {group};
		size_t cidx = 0;
		if (rem_cnt != 1 || !TryExtractSingleColEqColIdx(sole_rem, tidx, cidx))
			all_same_col_eq = false;
		else if (!have_eq_col)
		{
			have_eq_col = true;
			eq_col_idx = cidx;
		}
		else if (eq_col_idx != cidx)
		{
			all_same_col_eq = false;
		}
	}

	const size_t max_sigs_per_chunk =
		(all_same_col_eq && have_eq_col) ? kMaxSameColEqFusedDisjuncts : kMaxGeneralFusedDisjuncts;

	std::vector<std::vector<FuseableScalarAggBranch *>> buckets;
	std::map<std::string, size_t> sig_to_bucket;
	for (size_t b = 0; b < group.size(); ++b)
	{
		std::string full_sig;
		for (size_t k = 0; k < branch_ckeys[b].size(); ++k)
		{
			if (k > 0)
				full_sig.push_back('&');
			full_sig += branch_ckeys[b][k].first;
		}
		auto it = sig_to_bucket.find(full_sig);
		if (it == sig_to_bucket.end())
		{
			const size_t bidx = buckets.size();
			sig_to_bucket.emplace(std::move(full_sig), bidx);
			buckets.push_back({group[b]});
		}
		else
		{
			buckets[it->second].push_back(group[b]);
		}
	}

	if (buckets.size() <= max_sigs_per_chunk)
		return {group};

	std::vector<std::vector<std::vector<FuseableScalarAggBranch *>>> chunk_buckets;
	for (auto &bkt : buckets)
	{
		if (chunk_buckets.empty() || chunk_buckets.back().size() >= max_sigs_per_chunk)
			chunk_buckets.push_back({});
		chunk_buckets.back().push_back(std::move(bkt));
	}

	if (chunk_buckets.size() >= 2 &&
		chunk_buckets.back().size() == 1 &&
		chunk_buckets.back()[0].size() == 1 &&
		chunk_buckets[chunk_buckets.size() - 2].size() >= 3)
	{
		auto borrowed = std::move(chunk_buckets[chunk_buckets.size() - 2].back());
		chunk_buckets[chunk_buckets.size() - 2].pop_back();
		chunk_buckets.back().insert(chunk_buckets.back().begin(), std::move(borrowed));
	}

	std::vector<std::vector<FuseableScalarAggBranch *>> chunks;
	chunks.reserve(chunk_buckets.size());
	for (auto &cb : chunk_buckets)
	{
		std::vector<FuseableScalarAggBranch *> flat;
		for (auto &bkt : cb)
		{
			for (auto *br : bkt)
				flat.push_back(br);
		}
		chunks.push_back(std::move(flat));
	}
	return chunks;
}

std::unique_ptr<LogicalOperator>
BuildFusedScalarAggBranch(std::vector<FuseableScalarAggBranch *> &group,
						  const std::set<BindingKey> &ext_refs,
						  size_t &next_table_index,
						  std::map<BindingKey, ColumnBinding> &combined_rewrite_map)
{
	if (group.size() < 2)
		return nullptr;

	std::vector<std::pair<FuseableScalarAggBranch *, BindingKey>> needed_outputs;
	for (auto *br : group)
	{
		for (const auto &kv : br->output_binding_exprs)
		{
			if (ext_refs.count(kv.first) > 0)
				needed_outputs.push_back({br, kv.first});
		}
	}
	if (needed_outputs.empty())
		return nullptr;

	const LogicalGet &tmpl = *group[0]->orig_get;
	const TableIndex fused_get_tidx{++next_table_index};
	auto fused_get =
		std::make_unique<LogicalGet>(fused_get_tidx, tmpl.relid, tmpl.table_name);
	fused_get->output_names = tmpl.output_names;
	fused_get->output_types = tmpl.output_types;
	fused_get->is_partitioned = tmpl.is_partitioned;
	fused_get->tablesample = tmpl.tablesample;
	if (tmpl.is_partitioned)
	{
		/*
		 * Static partition pruning may have already narrowed each branch's
		 * LogicalGet::partitions independently. Union the surviving leaf
		 * partitions across all fused branches (deduplicated by relid) so the
		 * fused scan covers exactly the union of surviving partitions.
		 */
		std::set<unsigned int> seen_part_relids;
		size_t total_rows = 0;
		for (auto *br : group)
		{
			for (const auto &p : br->orig_get->partitions)
			{
				if (seen_part_relids.insert(p.relid).second)
				{
					fused_get->partitions.push_back(p);
					total_rows += p.estimated_cardinality;
				}
			}
		}
		fused_get->SetBaseCardinality(
			fused_get->partitions.empty() ? 0 : std::max<size_t>(1, total_rows));
	}
	else
	{
		size_t max_base_card = tmpl.base_cardinality;
		for (auto *br : group)
			max_base_card = std::max(max_base_card, br->orig_get->base_cardinality);
		fused_get->SetBaseCardinality(std::max<size_t>(1, max_base_card));
	}

	std::vector<std::vector<std::pair<std::string, std::unique_ptr<Expression>>>>
		branch_keyed_conjuncts(group.size());
	for (size_t b = 0; b < group.size(); ++b)
	{
		auto *br = group[b];
		std::map<BindingKey, ColumnBinding> get_remap;
		for (size_t col = 0; col < tmpl.output_types.size(); ++col)
		{
			get_remap[{br->orig_get->table_index.index, col}] =
				ColumnBinding{fused_get_tidx, ProjectionIndex{col}};
		}
		for (auto &ce : br->filter_conjuncts)
		{
			RemapExpressionBindings(ce.get(), get_remap);
			bool ok = true;
			std::string ckey = CanonicalSingleGetFilterKey(ce.get(), fused_get_tidx.index, ok);
			if (!ok)
				return nullptr;
			bool dup = false;
			for (const auto &existing : branch_keyed_conjuncts[b])
			{
				if (existing.first == ckey)
				{
					dup = true;
					break;
				}
			}
			if (!dup)
				branch_keyed_conjuncts[b].push_back({std::move(ckey), std::move(ce)});
		}
		for (auto &ae : br->inlined_aggs)
			RemapExpressionBindings(ae.get(), get_remap);
	}

	std::set<std::string> common_keys;
	for (const auto &kv : branch_keyed_conjuncts[0])
	{
		bool in_all = true;
		for (size_t b = 1; b < group.size(); ++b)
		{
			bool found = false;
			for (const auto &okv : branch_keyed_conjuncts[b])
			{
				if (okv.first == kv.first)
				{
					found = true;
					break;
				}
			}
			if (!found)
			{
				in_all = false;
				break;
			}
		}
		if (in_all)
			common_keys.insert(kv.first);
	}
	for (const auto &kv : branch_keyed_conjuncts[0])
	{
		if (common_keys.count(kv.first) > 0)
			fused_get->filters.push_back(kv.second->Copy());
	}

	std::vector<const Expression *> branch_residuals(group.size(), nullptr);
	std::vector<std::pair<std::string, std::unique_ptr<Expression>>> unique_residuals;
	bool all_branches_have_residual = true;
	for (size_t b = 0; b < group.size(); ++b)
	{
		std::vector<std::unique_ptr<Expression>> rem;
		for (auto &kv : branch_keyed_conjuncts[b])
		{
			if (common_keys.count(kv.first) == 0)
				rem.push_back(std::move(kv.second));
		}
		if (rem.empty())
		{
			all_branches_have_residual = false;
			branch_residuals[b] = nullptr;
			continue;
		}
		auto res_expr = CombineConjunctsAnd(std::move(rem));
		bool ok = true;
		std::string rkey = CanonicalSingleGetFilterKey(res_expr.get(), fused_get_tidx.index, ok);
		if (!ok)
			return nullptr;
		const Expression *canon_ptr = nullptr;
		for (const auto &uq : unique_residuals)
		{
			if (uq.first == rkey)
			{
				canon_ptr = uq.second.get();
				break;
			}
		}
		if (canon_ptr == nullptr)
		{
			unique_residuals.push_back({std::move(rkey), std::move(res_expr)});
			canon_ptr = unique_residuals.back().second.get();
		}
		branch_residuals[b] = canon_ptr;
	}

	bool residuals_all_same_col_eq = !unique_residuals.empty();
	size_t shared_eq_col = 0;
	for (size_t u = 0; u < unique_residuals.size() && residuals_all_same_col_eq; ++u)
	{
		size_t col_idx = 0;
		if (!TryExtractSingleColEqColIdx(
				unique_residuals[u].second.get(), fused_get_tidx.index, col_idx))
		{
			residuals_all_same_col_eq = false;
		}
		else if (u == 0)
		{
			shared_eq_col = col_idx;
		}
		else if (col_idx != shared_eq_col)
		{
			residuals_all_same_col_eq = false;
		}
	}
	const size_t max_or_pushdown = residuals_all_same_col_eq ? 64 : 32;
	if (all_branches_have_residual && !unique_residuals.empty() &&
		unique_residuals.size() <= max_or_pushdown)
	{
		if (unique_residuals.size() == 1)
		{
			fused_get->filters.push_back(unique_residuals[0].second->Copy());
			std::fill(branch_residuals.begin(), branch_residuals.end(), nullptr);
		}
		else
		{
			auto disj = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::OR);
			disj->return_type = core::LogicalType::Boolean();
			disj->children.reserve(unique_residuals.size());
			for (const auto &uq : unique_residuals)
				disj->children.push_back(uq.second->Copy());
			fused_get->filters.push_back(std::move(disj));
		}
	}

	const TableIndex fused_grp_tidx{++next_table_index};
	const TableIndex fused_agg_tidx{++next_table_index};
	auto fused_agg = std::make_unique<LogicalAggregate>(fused_grp_tidx, fused_agg_tidx);
	fused_agg->estimated_cardinality = 1;

	const std::map<size_t, size_t> canon_get_map{{fused_get_tidx.index, 0}};
	std::vector<std::pair<std::string, size_t>> seen_agg_sigs;
	std::vector<std::map<BindingKey, ColumnBinding>> per_branch_agg_map(group.size());

	for (size_t b = 0; b < group.size(); ++b)
	{
		auto *br = group[b];
		const Expression *res = branch_residuals[b];
		for (size_t j = 0; j < br->inlined_aggs.size(); ++j)
		{
			auto &cand = br->inlined_aggs[j];
			if (res != nullptr)
			{
				if (cand->filter_expr != nullptr)
				{
					std::vector<std::unique_ptr<Expression>> fparts;
					fparts.push_back(res->Copy());
					fparts.push_back(std::move(cand->filter_expr));
					cand->filter_expr = CombineConjunctsAnd(std::move(fparts));
				}
				else
				{
					cand->filter_expr = res->Copy();
				}
			}
			bool ok = true;
			std::string asig = CanonicalizeExpr(cand.get(), canon_get_map, ok);
			size_t target_idx = SIZE_MAX;
			if (ok)
			{
				for (const auto &s : seen_agg_sigs)
				{
					if (s.first == asig &&
						fused_agg->expressions[s.second]->return_type.ExactEquals(cand->return_type))
					{
						target_idx = s.second;
						break;
					}
				}
			}
			if (target_idx == SIZE_MAX)
			{
				target_idx = fused_agg->expressions.size();
				if (ok)
					seen_agg_sigs.push_back({std::move(asig), target_idx});
				const std::string aname =
					(j < br->agg_names.size() ? br->agg_names[j] : "agg") +
					"_f" + std::to_string(target_idx);
				fused_agg->aggregate_names.push_back(aname);
				fused_agg->expressions.push_back(std::move(cand));
			}
			per_branch_agg_map[b][{br->orig_agg->aggregate_index.index, j}] =
				ColumnBinding{fused_agg_tidx, ProjectionIndex{target_idx}};
		}
	}

	std::set<BindingKey> get_col_refs;
	for (const auto &gf : fused_get->filters)
		CollectExpressionBindings(gf.get(), get_col_refs);
	for (const auto &ae : fused_agg->expressions)
		CollectExpressionBindings(ae.get(), get_col_refs);
	for (const auto &ref : get_col_refs)
	{
		if (ref.first == fused_get_tidx.index && ref.second < fused_get->output_types.size())
			EnsureProjectedColumn(*fused_get, ProjectionIndex{ref.second});
	}
	if (fused_get->projected_columns.empty())
		EnsureProjectedColumn(*fused_get, ProjectionIndex{0});

	fused_agg->children.push_back(std::move(fused_get));

	bool all_passthrough = true;
	for (auto &item : needed_outputs)
	{
		FuseableScalarAggBranch *br = item.first;
		size_t b_idx = 0;
		while (b_idx < group.size() && group[b_idx] != br)
			++b_idx;
		auto &out_expr = br->output_binding_exprs[item.second];
		RemapExpressionBindings(out_expr.get(), per_branch_agg_map[b_idx]);
		if (!out_expr || out_expr->type != ExpressionType::BOUND_COLUMN_REF)
		{
			all_passthrough = false;
			continue;
		}
		const auto *cr = static_cast<const BoundColumnRefExpression *>(out_expr.get());
		if (cr->binding.table_index != fused_agg_tidx ||
			cr->binding.column_index.index >= fused_agg->expressions.size() ||
			!cr->return_type.ExactEquals(
				fused_agg->expressions[cr->binding.column_index.index]->return_type))
		{
			all_passthrough = false;
		}
	}

	if (all_passthrough)
	{
		for (const auto &item : needed_outputs)
		{
			const auto *cr = static_cast<const BoundColumnRefExpression *>(
				item.first->output_binding_exprs[item.second].get());
			combined_rewrite_map[item.second] = cr->binding;
		}
		return fused_agg;
	}

	const TableIndex fused_proj_tidx{++next_table_index};
	auto fused_proj = std::make_unique<LogicalProjection>(fused_proj_tidx);
	fused_proj->estimated_cardinality = 1;
	for (auto &item : needed_outputs)
	{
		auto &out_expr = item.first->output_binding_exprs[item.second];
		size_t existing_pos = SIZE_MAX;
		for (size_t p = 0; p < fused_proj->expressions.size(); ++p)
		{
			if (fused_proj->expressions[p]->Equals(*out_expr) &&
				fused_proj->expressions[p]->return_type.ExactEquals(out_expr->return_type))
			{
				existing_pos = p;
				break;
			}
		}
		if (existing_pos == SIZE_MAX)
		{
			existing_pos = fused_proj->expressions.size();
			fused_proj->output_names.push_back("fused_c" + std::to_string(existing_pos));
			fused_proj->expressions.push_back(std::move(out_expr));
		}
		combined_rewrite_map[item.second] =
			ColumnBinding{fused_proj_tidx, ProjectionIndex{existing_pos}};
	}
	fused_proj->children.push_back(std::move(fused_agg));
	return fused_proj;
}

bool
IsUnconditionalSingleJoin(const LogicalOperator *op) noexcept
{
	if (!op || op->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		op->children.size() != 2 || !op->children[0] || !op->children[1])
	{
		return false;
	}
	const auto *join = static_cast<const LogicalComparisonJoin *>(op);
	return join->join_type == JOIN_SINGLE &&
		   !join->IsCorrelated() &&
		   !join->mark_index.has_value() &&
		   !join->null_keys_match &&
		   join->conditions.empty();
}

}  // namespace

bool
TryFuseUncorrelatedSingleTableScalarAggs(std::unique_ptr<LogicalOperator> &root,
										 std::unique_ptr<LogicalOperator> &node,
										 size_t &next_table_index,
										 bool parent_is_positional)
{
	if (!node)
		return false;

	if (IsUnconditionalSingleJoin(node.get()))
	{
		auto detach_single_spine = [](std::unique_ptr<LogicalOperator> spine_root) {
			std::vector<std::unique_ptr<LogicalOperator>> right_rev;
			std::unique_ptr<LogicalOperator> cur = std::move(spine_root);
			while (IsUnconditionalSingleJoin(cur.get()))
			{
				right_rev.push_back(std::move(cur->children[1]));
				cur = std::move(cur->children[0]);
			}
			std::vector<std::unique_ptr<LogicalOperator>> all;
			all.reserve(1 + right_rev.size());
			all.push_back(std::move(cur));
			for (auto it = right_rev.rbegin(); it != right_rev.rend(); ++it)
				all.push_back(std::move(*it));
			return all;
		};

		auto rebuild_single_spine = [](std::vector<std::unique_ptr<LogicalOperator>> &all) {
			std::unique_ptr<LogicalOperator> acc;
			size_t base_card = 1;
			for (auto &br : all)
			{
				if (!br)
					continue;
				if (!acc)
				{
					base_card = br->estimated_cardinality;
					acc = std::move(br);
				}
				else
				{
					auto j = std::make_unique<LogicalComparisonJoin>(JOIN_SINGLE);
					j->correlation_mode = CorrelationMode::NONE;
					j->estimated_cardinality = base_card;
					j->children.push_back(std::move(acc));
					j->children.push_back(std::move(br));
					acc = std::move(j);
				}
			}
			return acc;
		};

		std::vector<std::unique_ptr<LogicalOperator>> all_branches =
			detach_single_spine(std::move(node));
		node = rebuild_single_spine(all_branches);

		std::vector<std::unique_ptr<LogicalOperator> *> branch_slots_rev;
		std::unique_ptr<LogicalOperator> *base_slot = &node;
		while (IsUnconditionalSingleJoin(base_slot->get()))
		{
			branch_slots_rev.push_back(&(*base_slot)->children[1]);
			base_slot = &(*base_slot)->children[0];
		}
		bool changed = TryFuseUncorrelatedSingleTableScalarAggs(
			root, *base_slot, next_table_index, parent_is_positional);
		for (auto it = branch_slots_rev.rbegin(); it != branch_slots_rev.rend(); ++it)
		{
			if (TryFuseUncorrelatedSingleTableScalarAggs(
					root, **it, next_table_index, parent_is_positional))
			{
				changed = true;
			}
		}

		if (parent_is_positional)
			return changed;

		all_branches = detach_single_spine(std::move(node));

		std::vector<FuseableScalarAggBranch> extracted(all_branches.size());
		std::map<FusedRelationKey, std::vector<FuseableScalarAggBranch *>> groups;
		for (size_t i = 0; i < all_branches.size(); ++i)
		{
			if (TryExtractFuseableScalarAggBranch(all_branches[i].get(), i, extracted[i]))
				groups[MakeFusedRelationKey(*extracted[i].orig_get)].push_back(&extracted[i]);
		}

		bool has_fuseable_group = false;
		for (const auto &kv : groups)
		{
			if (kv.second.size() >= 2)
			{
				has_fuseable_group = true;
				break;
			}
		}
		if (!has_fuseable_group)
		{
			node = rebuild_single_spine(all_branches);
			return changed;
		}

		node = rebuild_single_spine(all_branches);
		std::set<const LogicalOperator *> skip_nodes;
		for (const auto &kv : groups)
		{
			if (kv.second.size() >= 2)
			{
				for (const auto *br : kv.second)
					skip_nodes.insert(br->root_op);
			}
		}
		std::set<BindingKey> ext_refs;
		CollectReferencedBindingsOutside(root.get(), skip_nodes, ext_refs);

		all_branches = detach_single_spine(std::move(node));

		std::map<BindingKey, ColumnBinding> combined_rewrite_map;
		std::vector<bool> consumed(all_branches.size(), false);
		std::vector<std::unique_ptr<LogicalOperator>> new_branches;
		new_branches.reserve(all_branches.size());
		bool fused_any = false;

		for (size_t i = 0; i < all_branches.size(); ++i)
		{
			if (consumed[i])
				continue;
			if (extracted[i].orig_get != nullptr)
			{
				auto git = groups.find(MakeFusedRelationKey(*extracted[i].orig_get));
				if (git != groups.end() && git->second.size() >= 2)
				{
					auto chunks = PartitionScalarAggGroupIntoChunks(git->second);
					for (auto &chunk : chunks)
					{
						if (chunk.size() < 2)
							continue;
						auto fused_op = BuildFusedScalarAggBranch(
							chunk, ext_refs, next_table_index, combined_rewrite_map);
						if (fused_op != nullptr)
						{
							for (const auto *br : chunk)
								consumed[br->branch_pos] = true;
							new_branches.push_back(std::move(fused_op));
							fused_any = true;
						}
					}
					groups.erase(git);
					if (consumed[i])
						continue;
				}
			}
			new_branches.push_back(std::move(all_branches[i]));
		}

		node = rebuild_single_spine(new_branches);
		if (fused_any && !combined_rewrite_map.empty())
			RemapPlanColumnBindings(root.get(), combined_rewrite_map);
		return changed || fused_any;
	}

	if (node->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
		node->children.size() == 2 && node->children[0] && node->children[1])
	{
		std::vector<std::unique_ptr<LogicalOperator>> items;
		std::function<void(std::unique_ptr<LogicalOperator>)> collect_cp =
			[&](std::unique_ptr<LogicalOperator> cur) {
				if (cur && cur->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
					cur->children.size() == 2 && cur->children[0] && cur->children[1])
				{
					collect_cp(std::move(cur->children[0]));
					collect_cp(std::move(cur->children[1]));
					return;
				}
				items.push_back(std::move(cur));
			};
		collect_cp(std::move(node));

		auto rebuild_cp = [&](std::vector<std::unique_ptr<LogicalOperator>> &list) {
			std::unique_ptr<LogicalOperator> acc;
			for (auto &it : list)
			{
				if (!it)
					continue;
				if (!acc)
				{
					acc = std::move(it);
				}
				else
				{
					auto cp = std::make_unique<LogicalCrossProduct>();
					const size_t lc = acc->estimated_cardinality;
					const size_t rc = it->estimated_cardinality;
					cp->estimated_cardinality = (lc == 0 || rc == 0) ? 0 : lc * rc;
					cp->children.push_back(std::move(acc));
					cp->children.push_back(std::move(it));
					acc = std::move(cp);
				}
			}
			return acc;
		};

		node = rebuild_cp(items);

		std::vector<std::unique_ptr<LogicalOperator> *> leaf_slots;
		std::function<void(std::unique_ptr<LogicalOperator> &)> find_cp_leaves =
			[&](std::unique_ptr<LogicalOperator> &cur) {
				if (cur && cur->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
					cur->children.size() == 2 && cur->children[0] && cur->children[1])
				{
					find_cp_leaves(cur->children[0]);
					find_cp_leaves(cur->children[1]);
					return;
				}
				leaf_slots.push_back(&cur);
			};
		find_cp_leaves(node);
		bool changed = false;
		for (auto *slot : leaf_slots)
		{
			if (TryFuseUncorrelatedSingleTableScalarAggs(
					root, *slot, next_table_index, parent_is_positional))
			{
				changed = true;
			}
		}

		if (parent_is_positional)
			return changed;

		items.clear();
		collect_cp(std::move(node));

		std::vector<FuseableScalarAggBranch> extracted(items.size());
		std::map<FusedRelationKey, std::vector<FuseableScalarAggBranch *>> groups;
		for (size_t i = 0; i < items.size(); ++i)
		{
			if (TryExtractFuseableScalarAggBranch(items[i].get(), i, extracted[i]))
				groups[MakeFusedRelationKey(*extracted[i].orig_get)].push_back(&extracted[i]);
		}
		bool has_fuseable_group = false;
		for (const auto &kv : groups)
		{
			if (kv.second.size() >= 2)
			{
				has_fuseable_group = true;
				break;
			}
		}
		if (!has_fuseable_group)
		{
			node = rebuild_cp(items);
			return changed;
		}

		node = rebuild_cp(items);
		std::set<const LogicalOperator *> skip_nodes;
		for (const auto &kv : groups)
		{
			if (kv.second.size() >= 2)
			{
				for (const auto *br : kv.second)
					skip_nodes.insert(br->root_op);
			}
		}
		std::set<BindingKey> ext_refs;
		CollectReferencedBindingsOutside(root.get(), skip_nodes, ext_refs);

		items.clear();
		collect_cp(std::move(node));

		std::map<BindingKey, ColumnBinding> combined_rewrite_map;
		std::vector<bool> consumed(items.size(), false);
		std::vector<std::unique_ptr<LogicalOperator>> new_items;
		new_items.reserve(items.size());
		bool fused_any = false;

		for (size_t i = 0; i < items.size(); ++i)
		{
			if (consumed[i])
				continue;
			if (extracted[i].orig_get != nullptr)
			{
				auto git = groups.find(MakeFusedRelationKey(*extracted[i].orig_get));
				if (git != groups.end() && git->second.size() >= 2)
				{
					auto chunks = PartitionScalarAggGroupIntoChunks(git->second);
					for (auto &chunk : chunks)
					{
						if (chunk.size() < 2)
							continue;
						auto fused_op = BuildFusedScalarAggBranch(
							chunk, ext_refs, next_table_index, combined_rewrite_map);
						if (fused_op != nullptr)
						{
							for (const auto *br : chunk)
								consumed[br->branch_pos] = true;
							new_items.push_back(std::move(fused_op));
							fused_any = true;
						}
					}
					groups.erase(git);
					if (consumed[i])
						continue;
				}
			}
			new_items.push_back(std::move(items[i]));
		}

		node = rebuild_cp(new_items);
		if (fused_any && !combined_rewrite_map.empty())
			RemapPlanColumnBindings(root.get(), combined_rewrite_map);
		return changed || fused_any;
	}

	bool changed = false;
	for (size_t c = 0; c < node->children.size(); ++c)
	{
		bool child_positional = parent_is_positional;
		switch (node->type)
		{
			case LogicalOperatorType::LOGICAL_PROJECTION:
			case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
				child_positional = false;
				break;
			case LogicalOperatorType::LOGICAL_SET_OPERATION:
				child_positional = true;
				break;
			case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
				child_positional = (c == 0) ? false : parent_is_positional;
				break;
			case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
				child_positional = (c < 2) ? false : parent_is_positional;
				break;
			default:
				break;
		}
		if (TryFuseUncorrelatedSingleTableScalarAggs(
				root, node->children[c], next_table_index, child_positional))
		{
			changed = true;
		}
	}
	return changed;
}

OptimizerPass
ScalarAggregateFusion::Pass() const
{
	return OptimizerPass::SCALAR_AGGREGATE_FUSION;
}

std::unique_ptr<LogicalOperator>
ScalarAggregateFusion::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	return RunTableAllocatingSubtreeRewrite(
		std::move(plan),
		shared_next_table_index_,
		[](std::unique_ptr<LogicalOperator> &sub, size_t &next_table_index) {
			(void) TryFuseUncorrelatedSingleTableScalarAggs(sub, sub, next_table_index);
		});
}

}  // namespace yaap
