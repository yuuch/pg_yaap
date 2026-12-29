#include "optimizer/rules/aggregation/correlated_aggregate_reuse.hpp"

#include "optimizer/analysis/expression_identity.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rules/subtree_rewrite.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {


bool
ExtractSimpleEquality(const Expression *expr,
					  const BoundColumnRefExpression *&lhs,
					  const BoundColumnRefExpression *&rhs)
{
	if (!expr || expr->type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
	if (!CanPropagateNativeEquality(fn) ||
		fn->children[0]->type != ExpressionType::BOUND_COLUMN_REF ||
		fn->children[1]->type != ExpressionType::BOUND_COLUMN_REF)
	{
		return false;
	}
	const auto *lref = static_cast<const BoundColumnRefExpression *>(fn->children[0].get());
	const auto *rref = static_cast<const BoundColumnRefExpression *>(fn->children[1].get());
	if (!lref->return_type.IsValid() ||
		!lref->return_type.ExactEquals(rref->return_type) ||
		!lref->return_type.SupportsByteHashEq() ||
		lref->return_type.TrimsTrailingSpaces() ||
		lref->return_type.IsFloatingPoint() ||
		lref->return_type.id == core::LogicalTypeId::VARNUMERIC)
	{
		return false;
	}
	lhs = lref;
	rhs = rref;
	return true;
}

}  // namespace

bool
TryRewriteDelimScaleInvariantAgg(std::unique_ptr<LogicalOperator> &root,
								 std::unique_ptr<LogicalOperator> &node,
								 size_t &next_table_index)
{
	if (!node)
		return false;
	for (auto &child : node->children)
	{
		if (TryRewriteDelimScaleInvariantAgg(root, child, next_table_index))
			return true;
	}

	if (node->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		node->children.size() != 2 || !node->children[0] || !node->children[1])
	{
		return false;
	}

	auto *delim = static_cast<LogicalComparisonJoin *>(node.get());
	if (!delim->IsCorrelated())
		return false;
	if (delim->null_aware_mark || delim->correlated_columns.size() != 1)
		return false;
	if (SubtreeContainsDelimGet(delim->children[0].get()))
		return false;

	LogicalProjection *left_proj = nullptr;
	LogicalOperator *left_body = delim->children[0].get();
	if (left_body->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		left_body->children.size() == 1)
	{
		left_proj = static_cast<LogicalProjection *>(left_body);
		left_body = left_proj->children[0].get();
	}
	if (!left_body || left_body->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		left_body->children.size() != 2)
	{
		return false;
	}
	auto *outer_join = static_cast<LogicalComparisonJoin *>(left_body);
	if (outer_join->IsCorrelated() || outer_join->null_keys_match ||
		outer_join->join_type != JOIN_INNER || outer_join->conditions.size() != 1)
	{
		return false;
	}
	const BoundColumnRefExpression *outer_lhs = nullptr;
	const BoundColumnRefExpression *outer_rhs = nullptr;
	if (!ExtractSimpleEquality(outer_join->conditions[0].get(), outer_lhs, outer_rhs))
		return false;

	ColumnBinding corr_resolved{};
	if (!ResolveThroughProjection(left_proj, delim->correlated_columns[0], corr_resolved))
		return false;

	LogicalGet *outer_get = nullptr;
	ColumnBinding outer_get_key{};
	ColumnBinding other_side_key{};
	auto check_outer_side = [&](LogicalOperator *cand, LogicalOperator *other) -> bool {
		if (!cand || cand->type != LogicalOperatorType::LOGICAL_GET)
			return false;
		auto *get = static_cast<LogicalGet *>(cand);
		std::set<size_t> other_tables;
		CollectOutputTables(other, other_tables);
		if (outer_lhs->binding.table_index.index == get->table_index.index &&
			other_tables.count(outer_rhs->binding.table_index.index) > 0)
		{
			outer_get = get;
			outer_get_key = outer_lhs->binding;
			other_side_key = outer_rhs->binding;
			return true;
		}
		if (outer_rhs->binding.table_index.index == get->table_index.index &&
			other_tables.count(outer_lhs->binding.table_index.index) > 0)
		{
			outer_get = get;
			outer_get_key = outer_rhs->binding;
			other_side_key = outer_lhs->binding;
			return true;
		}
		return false;
	};

	auto matches_corr = [&](const ColumnBinding &k1, const ColumnBinding &k2) {
		return ToBindingKey(corr_resolved) == ToBindingKey(k1) ||
			   ToBindingKey(corr_resolved) == ToBindingKey(k2);
	};

	std::vector<const LogicalProjection *> right_projs;
	std::unique_ptr<LogicalOperator> *right_agg_slot = &delim->children[1];
	while (*right_agg_slot &&
		   (*right_agg_slot)->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		   (*right_agg_slot)->children.size() == 1)
	{
		right_projs.push_back(static_cast<const LogicalProjection *>(right_agg_slot->get()));
		right_agg_slot = &(*right_agg_slot)->children[0];
	}
	if (!*right_agg_slot ||
		(*right_agg_slot)->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
		(*right_agg_slot)->children.size() != 1)
	{
		return false;
	}
	auto *inner_agg = static_cast<LogicalAggregate *>(right_agg_slot->get());
	if (inner_agg->groups.size() != 1 || inner_agg->expressions.empty())
		return false;
	for (const auto &agg_expr : inner_agg->expressions)
	{
		if (!agg_expr || agg_expr->type != ExpressionType::BOUND_AGGREGATE)
			return false;
		const auto *agg_fn = static_cast<const BoundAggregateExpression *>(agg_expr.get());
		if (agg_fn->is_distinct ||
			agg_fn->filter_expr != nullptr ||
			!agg_fn->order_by.empty() ||
			agg_fn->is_ordered_set ||
			!agg_fn->direct_args.empty() ||
			(agg_fn->function_name != "avg" &&
			 agg_fn->function_name != "min" &&
			 agg_fn->function_name != "max"))
		{
			return false;
		}
	}

	std::unique_ptr<LogicalOperator> *inner_join_slot = &inner_agg->children[0];
	LogicalProjection *inner_pre_proj = nullptr;
	if (*inner_join_slot &&
		(*inner_join_slot)->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		(*inner_join_slot)->children.size() == 1)
	{
		inner_pre_proj = static_cast<LogicalProjection *>(inner_join_slot->get());
		inner_join_slot = &inner_pre_proj->children[0];
	}
	if (!*inner_join_slot ||
		(*inner_join_slot)->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		(*inner_join_slot)->children.size() != 2)
	{
		return false;
	}
	auto *inner_join = static_cast<LogicalComparisonJoin *>(inner_join_slot->get());
	if (inner_join->IsCorrelated() || inner_join->null_keys_match ||
		inner_join->join_type != JOIN_INNER || inner_join->conditions.size() != 1)
	{
		return false;
	}

	LogicalGet *inner_get = nullptr;
	LogicalDelimGet *delim_get = nullptr;
	if (inner_join->children[0]->type == LogicalOperatorType::LOGICAL_GET &&
		inner_join->children[1]->type == LogicalOperatorType::LOGICAL_DELIM_GET)
	{
		inner_get = static_cast<LogicalGet *>(inner_join->children[0].get());
		delim_get = static_cast<LogicalDelimGet *>(inner_join->children[1].get());
	}
	else if (inner_join->children[1]->type == LogicalOperatorType::LOGICAL_GET &&
			 inner_join->children[0]->type == LogicalOperatorType::LOGICAL_DELIM_GET)
	{
		inner_get = static_cast<LogicalGet *>(inner_join->children[1].get());
		delim_get = static_cast<LogicalDelimGet *>(inner_join->children[0].get());
	}
	else
	{
		return false;
	}
	if (delim_get->correlated_columns.size() != 1)
		return false;

	bool matched_outer = false;
	if (check_outer_side(outer_join->children[0].get(), outer_join->children[1].get()) &&
		SameLogicalGetFilters(*outer_get, *inner_get) &&
		matches_corr(outer_get_key, other_side_key))
	{
		matched_outer = true;
	}
	else if (check_outer_side(outer_join->children[1].get(), outer_join->children[0].get()) &&
			 SameLogicalGetFilters(*outer_get, *inner_get) &&
			 matches_corr(outer_get_key, other_side_key))
	{
		matched_outer = true;
	}
	if (!matched_outer)
		return false;

	const BoundColumnRefExpression *inner_lhs = nullptr;
	const BoundColumnRefExpression *inner_rhs = nullptr;
	if (!ExtractSimpleEquality(inner_join->conditions[0].get(), inner_lhs, inner_rhs))
		return false;
	bool inner_cond_ok = false;
	if (inner_lhs->binding.table_index.index == inner_get->table_index.index &&
		inner_lhs->binding.column_index.index == outer_get_key.column_index.index &&
		inner_rhs->binding.table_index.index == delim_get->table_index.index &&
		inner_rhs->binding.column_index.index == 0)
	{
		inner_cond_ok = true;
	}
	else if (inner_rhs->binding.table_index.index == inner_get->table_index.index &&
			 inner_rhs->binding.column_index.index == outer_get_key.column_index.index &&
			 inner_lhs->binding.table_index.index == delim_get->table_index.index &&
			 inner_lhs->binding.column_index.index == 0)
	{
		inner_cond_ok = true;
	}
	if (!inner_cond_ok)
		return false;

	const Expression *grp_u = core::UnwrapTransparentCastExpr(inner_agg->groups[0].get());
	if (!grp_u || grp_u->type != ExpressionType::BOUND_COLUMN_REF)
		return false;
	ColumnBinding grp_b = static_cast<const BoundColumnRefExpression *>(grp_u)->binding;
	if (!ResolveThroughProjection(inner_pre_proj, grp_b, grp_b))
		return false;
	const bool grp_is_key =
		(grp_b.table_index.index == inner_get->table_index.index &&
		 grp_b.column_index.index == outer_get_key.column_index.index) ||
		(grp_b.table_index.index == delim_get->table_index.index &&
		 grp_b.column_index.index == 0);
	if (!grp_is_key)
		return false;

	std::set<BindingKey> inner_refs;
	for (const auto &g : inner_agg->groups)
		CollectExpressionBindings(g.get(), inner_refs);
	for (const auto &e : inner_agg->expressions)
		CollectExpressionBindings(e.get(), inner_refs);

	std::set<size_t> needed_inner_get_cols;
	needed_inner_get_cols.insert(outer_get_key.column_index.index);
	for (const auto &ref : inner_refs)
	{
		ColumnBinding b{TableIndex{ref.first}, ProjectionIndex{ref.second}};
		if (!ResolveThroughProjection(inner_pre_proj, b, b))
			return false;
		if (b.table_index.index == inner_get->table_index.index)
			needed_inner_get_cols.insert(b.column_index.index);
		else if (b.table_index.index != delim_get->table_index.index || b.column_index.index != 0)
			return false;
	}

	for (size_t col_idx : needed_inner_get_cols)
		EnsureProjectedColumn(*outer_get, ProjectionIndex{col_idx});

	std::map<size_t, ColumnBinding> inner_col_to_left_binding;
	for (size_t col_idx : needed_inner_get_cols)
	{
		ColumnBinding target{outer_get->table_index, ProjectionIndex{col_idx}};
		if (left_proj != nullptr)
		{
			bool found = false;
			for (size_t i = 0; i < left_proj->expressions.size(); ++i)
			{
				const Expression *e =
					core::UnwrapTransparentCastExpr(left_proj->expressions[i].get());
				if (e && e->type == ExpressionType::BOUND_COLUMN_REF)
				{
					const auto *cr = static_cast<const BoundColumnRefExpression *>(e);
					if (cr->binding.table_index.index == target.table_index.index &&
						cr->binding.column_index.index == target.column_index.index)
					{
						inner_col_to_left_binding[col_idx] =
							ColumnBinding{left_proj->table_index, ProjectionIndex{i}};
						found = true;
						break;
					}
				}
			}
			if (!found)
			{
				const size_t new_pos = left_proj->expressions.size();
				std::string cname = col_idx < outer_get->output_names.size()
					? outer_get->output_names[col_idx]
					: "col" + std::to_string(col_idx + 1);
				const auto ctype = col_idx < outer_get->output_types.size()
					? outer_get->output_types[col_idx].logical_type
					: core::LogicalType::Invalid();
				left_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
					target, outer_get->table_name, cname, ctype));
				left_proj->output_names.push_back(cname);
				inner_col_to_left_binding[col_idx] =
					ColumnBinding{left_proj->table_index, ProjectionIndex{new_pos}};
			}
		}
		else
		{
			inner_col_to_left_binding[col_idx] = target;
		}
	}

	std::set<size_t> left_tables;
	CollectOutputTables(delim->children[0].get(), left_tables);
	std::set<BindingKey> ext_refs;
	CollectReferencedBindingsOutside(root.get(), {delim->children[0].get()}, ext_refs);

	std::vector<ColumnBinding> cte_output_bindings;
	auto add_cte_output = [&](const ColumnBinding &b) -> size_t {
		const BindingKey k = ToBindingKey(b);
		for (size_t i = 0; i < cte_output_bindings.size(); ++i)
		{
			if (ToBindingKey(cte_output_bindings[i]) == k)
				return i;
		}
		const size_t pos = cte_output_bindings.size();
		cte_output_bindings.push_back(b);
		return pos;
	};

	for (const auto &ref : ext_refs)
	{
		if (left_tables.count(ref.first) > 0)
			add_cte_output(ColumnBinding{TableIndex{ref.first}, ProjectionIndex{ref.second}});
	}
	for (const auto &kv : inner_col_to_left_binding)
		add_cte_output(kv.second);
	if (cte_output_bindings.empty())
		return false;

	const TableIndex cte_idx{++next_table_index};
	const TableIndex scan1_idx{++next_table_index};
	const TableIndex scan2_idx{++next_table_index};
	const std::string cte_name = "cte_delim_" + std::to_string(cte_idx.index);

	std::vector<std::string> cte_output_names;
	cte_output_names.reserve(cte_output_bindings.size());
	for (size_t i = 0; i < cte_output_bindings.size(); ++i)
		cte_output_names.push_back("c" + std::to_string(i));

	std::map<BindingKey, ColumnBinding> scan1_map;
	for (size_t i = 0; i < cte_output_bindings.size(); ++i)
		scan1_map[ToBindingKey(cte_output_bindings[i])] = ColumnBinding{scan1_idx, ProjectionIndex{i}};

	std::map<BindingKey, ColumnBinding> scan2_map;
	for (const auto &kv : inner_col_to_left_binding)
	{
		const size_t pos = add_cte_output(kv.second);
		scan2_map[{inner_get->table_index.index, kv.first}] =
			ColumnBinding{scan2_idx, ProjectionIndex{pos}};
	}
	const size_t delim_pos =
		add_cte_output(inner_col_to_left_binding[outer_get_key.column_index.index]);
	scan2_map[{delim_get->table_index.index, 0}] =
		ColumnBinding{scan2_idx, ProjectionIndex{delim_pos}};

	const size_t producer_card = delim->children[0]->estimated_cardinality;

	auto scan1 = std::make_unique<LogicalCTERef>(scan1_idx, cte_idx, cte_name);
	scan1->output_names = cte_output_names;
	scan1->estimated_cardinality = producer_card;

	auto scan2 = std::make_unique<LogicalCTERef>(scan2_idx, cte_idx, cte_name);
	scan2->output_names = cte_output_names;
	scan2->estimated_cardinality = producer_card;

	auto cte = std::make_unique<LogicalMaterializedCTE>(cte_idx, cte_name);
	cte->output_bindings = cte_output_bindings;
	cte->output_names = cte_output_names;
	cte->estimated_cardinality = delim->estimated_cardinality;
	cte->children.push_back(std::move(delim->children[0]));

	*inner_join_slot = std::move(scan2);
	RemapPlanColumnBindings(delim->children[1].get(), scan2_map);

	bool single_is_guaranteed_match = false;
	if (delim->join_type == JOIN_SINGLE && delim->conditions.size() == 1)
	{
		const BoundColumnRefExpression *cond_lhs = nullptr;
		const BoundColumnRefExpression *cond_rhs = nullptr;
		if (ExtractSimpleEquality(delim->conditions[0].get(), cond_lhs, cond_rhs))
		{
			auto resolve_right_binding = [&](ColumnBinding b) -> bool {
				for (const LogicalProjection *p : right_projs)
				{
					ColumnBinding next{};
					if (!ResolveThroughProjection(p, b, next))
						return false;
					b = next;
				}
				return b.table_index.index == inner_agg->group_index.index &&
					   b.column_index.index == 0;
			};
			auto resolve_left_binding = [&](const ColumnBinding &b) -> bool {
				ColumnBinding resolved{};
				if (!ResolveThroughProjection(left_proj, b, resolved))
					return false;
				return ToBindingKey(resolved) == ToBindingKey(outer_get_key) ||
					   ToBindingKey(resolved) == ToBindingKey(other_side_key);
			};
			single_is_guaranteed_match =
				(resolve_left_binding(cond_lhs->binding) &&
				 resolve_right_binding(cond_rhs->binding)) ||
				(resolve_left_binding(cond_rhs->binding) &&
				 resolve_right_binding(cond_lhs->binding));
		}
	}

	const int plain_join_type =
		(delim->join_type == JOIN_SINGLE && single_is_guaranteed_match)
			? JOIN_INNER
			: delim->join_type;
	auto plain_join = std::make_unique<LogicalComparisonJoin>(plain_join_type);
	plain_join->correlation_mode = CorrelationMode::NONE;
	plain_join->mark_index = delim->mark_index;
	plain_join->convert_mark_to_semi = delim->convert_mark_to_semi;
	plain_join->invert_result = delim->invert_result;
	plain_join->null_aware_mark = delim->null_aware_mark;
	plain_join->null_keys_match = delim->null_keys_match;
	plain_join->estimated_cardinality = delim->estimated_cardinality;
	plain_join->conditions = std::move(delim->conditions);
	plain_join->children.push_back(std::move(scan1));
	plain_join->children.push_back(std::move(delim->children[1]));

	LogicalOperator *producer_raw = cte->children[0].get();
	LogicalOperator *cte_raw = cte.get();
	cte->children.push_back(std::move(plain_join));
	node = std::move(cte);

	RemapPlanColumnBindings(root.get(), scan1_map, producer_raw, cte_raw);
	return true;
}

OptimizerPass
CorrelatedAggregateReuse::Pass() const
{
	return OptimizerPass::CORRELATED_AGGREGATE_REUSE;
}

std::unique_ptr<LogicalOperator>
CorrelatedAggregateReuse::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	return RunTableAllocatingSubtreeRewrite(
		std::move(plan),
		shared_next_table_index_,
		[](std::unique_ptr<LogicalOperator> &sub, size_t &next_table_index) {
			for (int round = 0; round < 4; ++round)
			{
				if (!TryRewriteDelimScaleInvariantAgg(sub, sub, next_table_index))
					break;
			}
		});
}

}  // namespace yaap
