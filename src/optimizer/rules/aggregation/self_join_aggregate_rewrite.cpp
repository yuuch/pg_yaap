#include "optimizer/rules/aggregation/self_join_aggregate_rewrite.hpp"

#include "functions/aggregate_function.hpp"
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

bool
ResolveExactThroughProjection(const LogicalProjection *proj,
							  ColumnBinding &binding,
							  const core::LogicalType &expected_type) noexcept
{
	if (proj == nullptr || binding.table_index.index != proj->table_index.index)
		return true;
	if (binding.column_index.index >= proj->expressions.size())
		return false;
	const auto &pe = proj->expressions[binding.column_index.index];
	if (!pe || !pe->return_type.IsValid() || !pe->return_type.ExactEquals(expected_type))
		return false;
	const Expression *u = core::UnwrapTransparentCastExpr(pe.get());
	if (u == nullptr || u->type != ExpressionType::BOUND_COLUMN_REF ||
		!u->return_type.IsValid() || !u->return_type.ExactEquals(expected_type))
		return false;
	binding = static_cast<const BoundColumnRefExpression *>(u)->binding;
	return true;
}

void
CollectTransitiveEqualities(const LogicalOperator *op,
							std::vector<std::pair<BindingKey, BindingKey>> &eqs)
{
	if (!op)
		return;
	if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
	{
		const auto *join = static_cast<const LogicalComparisonJoin *>(op);
		if (join->join_type == JOIN_INNER || join->join_type == JOIN_SEMI)
		{
			for (const auto &cond : join->conditions)
			{
				const BoundColumnRefExpression *l = nullptr;
				const BoundColumnRefExpression *r = nullptr;
				if (ExtractSimpleEquality(cond.get(), l, r))
					eqs.push_back({ToBindingKey(l->binding), ToBindingKey(r->binding)});
			}
		}
	}
	else if (op->type == LogicalOperatorType::LOGICAL_PROJECTION)
	{
		const auto *proj = static_cast<const LogicalProjection *>(op);
		for (size_t i = 0; i < proj->expressions.size(); ++i)
		{
			const auto &pe = proj->expressions[i];
			const Expression *u = core::UnwrapTransparentCastExpr(pe.get());
			if (u && u->type == ExpressionType::BOUND_COLUMN_REF &&
				pe->return_type.IsValid() &&
				pe->return_type.ExactEquals(u->return_type))
			{
				const auto *cr = static_cast<const BoundColumnRefExpression *>(u);
				eqs.push_back({{proj->table_index.index, i}, ToBindingKey(cr->binding)});
			}
		}
	}
	for (const auto &child : op->children)
		CollectTransitiveEqualities(child.get(), eqs);
}

std::set<BindingKey>
ComputeEqualityClass(const BindingKey &seed,
					 const std::vector<std::pair<BindingKey, BindingKey>> &eqs)
{
	std::set<BindingKey> cls{seed};
	bool changed = true;
	while (changed)
	{
		changed = false;
		for (const auto &e : eqs)
		{
			if (cls.count(e.first) > 0 && cls.count(e.second) == 0)
			{
				cls.insert(e.second);
				changed = true;
			}
			else if (cls.count(e.second) > 0 && cls.count(e.first) == 0)
			{
				cls.insert(e.first);
				changed = true;
			}
		}
	}
	return cls;
}

struct SemiAggMatch {
	std::unique_ptr<LogicalOperator> *producer_slot = nullptr;
	LogicalAggregate *inner_agg = nullptr;
	LogicalGet *inner_get = nullptr;
	std::vector<size_t> matched_inner_agg_indices;
	std::vector<size_t> extra_inner_agg_indices;
};

bool
FindMatchingSemiFilteredAgg(std::unique_ptr<LogicalOperator> &node,
							const std::set<BindingKey> &a_key_class,
							const core::LogicalType &b_key_type,
							const LogicalGet &outer_get,
							size_t outer_key_col,
							const std::vector<std::pair<std::string, size_t>> &needed_aggs,
							SemiAggMatch &out)
{
	if (!node)
		return false;
	if (node->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN && node->children.size() == 2)
	{
		auto *join = static_cast<LogicalComparisonJoin *>(node.get());
		if (join->join_type == JOIN_SEMI && join->conditions.size() == 1)
		{
			const BoundColumnRefExpression *lhs = nullptr;
			const BoundColumnRefExpression *rhs = nullptr;
			if (ExtractSimpleEquality(join->conditions[0].get(), lhs, rhs))
			{
				std::set<size_t> left_tables;
				std::set<size_t> right_tables;
				CollectOutputTables(join->children[0].get(), left_tables);
				CollectOutputTables(join->children[1].get(), right_tables);

				const BoundColumnRefExpression *x_ref = nullptr;
				const BoundColumnRefExpression *y_ref = nullptr;
				if (left_tables.count(lhs->binding.table_index.index) > 0 &&
					right_tables.count(rhs->binding.table_index.index) > 0)
				{
					x_ref = lhs;
					y_ref = rhs;
				}
				else if (left_tables.count(rhs->binding.table_index.index) > 0 &&
						 right_tables.count(lhs->binding.table_index.index) > 0)
				{
					x_ref = rhs;
					y_ref = lhs;
				}

				if (x_ref != nullptr && y_ref != nullptr &&
					x_ref->return_type.ExactEquals(b_key_type) &&
					y_ref->return_type.ExactEquals(b_key_type) &&
					a_key_class.count(ToBindingKey(x_ref->binding)) > 0 &&
					!SubtreeContainsDelimGet(join->children[1].get()))
				{
					std::unique_ptr<LogicalOperator> *cursor = &join->children[1];
					ColumnBinding y_binding = y_ref->binding;
					std::vector<const LogicalOperator *> unwrapped_ops;
					bool unwrap_ok = true;
					while (*cursor &&
						   ((*cursor)->type == LogicalOperatorType::LOGICAL_PROJECTION ||
							(*cursor)->type == LogicalOperatorType::LOGICAL_DISTINCT) &&
						   (*cursor)->children.size() == 1)
					{
						unwrapped_ops.push_back(cursor->get());
						if ((*cursor)->type == LogicalOperatorType::LOGICAL_PROJECTION)
						{
							auto *proj = static_cast<LogicalProjection *>(cursor->get());
							if (!ResolveExactThroughProjection(proj, y_binding, b_key_type))
							{
								unwrap_ok = false;
								break;
							}
						}
						cursor = &(*cursor)->children[0];
					}

					if (unwrap_ok && *cursor)
					{
						std::unique_ptr<LogicalOperator> *producer_slot = cursor;
						LogicalOperator *agg_cand = cursor->get();
						if (agg_cand->type == LogicalOperatorType::LOGICAL_FILTER &&
							agg_cand->children.size() == 1)
						{
							agg_cand = agg_cand->children[0].get();
						}
						if (agg_cand &&
							agg_cand->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
							agg_cand->children.size() == 1)
						{
							auto *inner_agg = static_cast<LogicalAggregate *>(agg_cand);
							if (inner_agg->groups.size() == 1 &&
								y_binding.table_index.index == inner_agg->group_index.index &&
								y_binding.column_index.index == 0)
							{
								LogicalProjection *inner_proj = nullptr;
								LogicalOperator *get_cand = inner_agg->children[0].get();
								if (get_cand &&
									get_cand->type == LogicalOperatorType::LOGICAL_PROJECTION &&
									get_cand->children.size() == 1)
								{
									inner_proj = static_cast<LogicalProjection *>(get_cand);
									get_cand = inner_proj->children[0].get();
								}
								if (get_cand && get_cand->type == LogicalOperatorType::LOGICAL_GET)
								{
									auto *inner_get = static_cast<LogicalGet *>(get_cand);
									if (SameLogicalGetFilters(outer_get, *inner_get))
									{
										const Expression *grp_expr = inner_agg->groups[0].get();
										const Expression *grp_u =
											core::UnwrapTransparentCastExpr(grp_expr);
										ColumnBinding grp_b{};
										if (grp_expr &&
											grp_expr->return_type.ExactEquals(b_key_type) &&
											grp_u &&
											grp_u->type == ExpressionType::BOUND_COLUMN_REF &&
											grp_u->return_type.ExactEquals(b_key_type) &&
											[&]() {
												grp_b = static_cast<const BoundColumnRefExpression *>(grp_u)->binding;
												return ResolveExactThroughProjection(inner_proj, grp_b, b_key_type);
											}() &&
											grp_b.table_index.index == inner_get->table_index.index &&
											grp_b.column_index.index == outer_key_col)
										{
											std::vector<size_t> matched_indices;
											bool all_aggs_found = true;
											for (const auto &need : needed_aggs)
											{
												bool found = false;
												for (size_t j = 0; j < inner_agg->expressions.size(); ++j)
												{
													const auto *ae =
														dynamic_cast<const BoundAggregateExpression *>(
															inner_agg->expressions[j].get());
													if (!ae || ae->is_distinct ||
														ae->filter_expr != nullptr ||
														!ae->order_by.empty() ||
														ae->is_ordered_set ||
														!ae->direct_args.empty() ||
														ae->function_name != need.first ||
														ae->children.size() != 1)
													{
														continue;
													}
													const Expression *arg_u =
														core::UnwrapTransparentCastExpr(
															ae->children[0].get());
													if (!arg_u ||
														arg_u->type != ExpressionType::BOUND_COLUMN_REF)
													{
														continue;
													}
													ColumnBinding arg_b{};
													if (!ResolveThroughProjection(
															inner_proj,
															static_cast<const BoundColumnRefExpression *>(
																arg_u)->binding,
															arg_b))
													{
														continue;
													}
													if (arg_b.table_index.index ==
															inner_get->table_index.index &&
														arg_b.column_index.index == need.second)
													{
														matched_indices.push_back(j);
														found = true;
														break;
													}
												}
												if (!found)
												{
													all_aggs_found = false;
													break;
												}
											}
											if (all_aggs_found)
											{
												std::vector<size_t> extra_agg_indices;
												bool unwrapped_refs_ok = true;
												for (const LogicalOperator *uop : unwrapped_ops)
												{
													std::set<BindingKey> urefs;
													if (uop->type == LogicalOperatorType::LOGICAL_PROJECTION)
													{
														const auto *up = static_cast<const LogicalProjection *>(uop);
														for (const auto &e : up->expressions)
															CollectExpressionBindings(e.get(), urefs);
													}
													else if (uop->type == LogicalOperatorType::LOGICAL_DISTINCT)
													{
														const auto *ud = static_cast<const LogicalDistinct *>(uop);
														for (const auto &e : ud->expressions)
															CollectExpressionBindings(e.get(), urefs);
													}
													for (const auto &r : urefs)
													{
														if (r.first == inner_agg->group_index.index && r.second != 0)
														{
															unwrapped_refs_ok = false;
															break;
														}
														if (r.first == inner_agg->aggregate_index.index)
														{
															if (r.second >= inner_agg->expressions.size())
															{
																unwrapped_refs_ok = false;
																break;
															}
															extra_agg_indices.push_back(r.second);
														}
													}
													if (!unwrapped_refs_ok)
														break;
												}
												if (unwrapped_refs_ok)
												{
													out.producer_slot = producer_slot;
													out.inner_agg = inner_agg;
													out.inner_get = inner_get;
													out.matched_inner_agg_indices =
														std::move(matched_indices);
													out.extra_inner_agg_indices =
														std::move(extra_agg_indices);
													return true;
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
	for (auto &child : node->children)
	{
		if (FindMatchingSemiFilteredAgg(
				child, a_key_class, b_key_type, outer_get, outer_key_col, needed_aggs, out))
		{
			return true;
		}
	}
	return false;
}

}  // namespace

bool
TryRewriteSelfJoinFilteredAgg(std::unique_ptr<LogicalOperator> &node, size_t &next_table_index)
{
	if (!node)
		return false;
	for (auto &child : node->children)
	{
		if (TryRewriteSelfJoinFilteredAgg(child, next_table_index))
			return true;
	}

	if (node->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
		node->children.size() != 1 || !node->children[0])
	{
		return false;
	}
	auto *outer_agg = static_cast<LogicalAggregate *>(node.get());
	if (outer_agg->expressions.empty())
		return false;

	LogicalProjection *mid_proj = nullptr;
	LogicalOperator *join_cand = outer_agg->children[0].get();
	if (join_cand->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		join_cand->children.size() == 1)
	{
		mid_proj = static_cast<LogicalProjection *>(join_cand);
		join_cand = mid_proj->children[0].get();
	}
	if (!join_cand || join_cand->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		join_cand->children.size() != 2)
	{
		return false;
	}
	auto *outer_join = static_cast<LogicalComparisonJoin *>(join_cand);
	if (outer_join->join_type != JOIN_INNER || outer_join->conditions.size() != 1)
		return false;
	const BoundColumnRefExpression *jlhs = nullptr;
	const BoundColumnRefExpression *jrhs = nullptr;
	if (!ExtractSimpleEquality(outer_join->conditions[0].get(), jlhs, jrhs))
		return false;

	for (size_t b_side = 0; b_side < 2; ++b_side)
	{
		const size_t a_side = 1 - b_side;
		if (!outer_join->children[b_side] ||
			outer_join->children[b_side]->type != LogicalOperatorType::LOGICAL_GET)
		{
			continue;
		}
		auto *outer_get = static_cast<LogicalGet *>(outer_join->children[b_side].get());
		std::set<size_t> a_tables;
		CollectOutputTables(outer_join->children[a_side].get(), a_tables);

		ColumnBinding a_key{};
		ColumnBinding b_key{};
		core::LogicalType b_key_type = core::LogicalType::Invalid();
		if (a_tables.count(jlhs->binding.table_index.index) > 0 &&
			jrhs->binding.table_index.index == outer_get->table_index.index)
		{
			a_key = jlhs->binding;
			b_key = jrhs->binding;
			b_key_type = jrhs->return_type;
		}
		else if (a_tables.count(jrhs->binding.table_index.index) > 0 &&
				 jlhs->binding.table_index.index == outer_get->table_index.index)
		{
			a_key = jrhs->binding;
			b_key = jlhs->binding;
			b_key_type = jlhs->return_type;
		}
		else
		{
			continue;
		}

		bool groups_ok = true;
		for (const auto &g : outer_agg->groups)
		{
			std::set<BindingKey> grefs;
			CollectExpressionBindings(g.get(), grefs);
			for (const auto &r : grefs)
			{
				ColumnBinding b{TableIndex{r.first}, ProjectionIndex{r.second}};
				if (!ResolveThroughProjection(mid_proj, b, b))
				{
					groups_ok = false;
					break;
				}
				if (b.table_index.index == outer_get->table_index.index &&
					b.column_index.index != b_key.column_index.index)
				{
					groups_ok = false;
					break;
				}
			}
			if (!groups_ok)
				break;
		}
		if (!groups_ok)
			continue;

		std::vector<std::pair<std::string, size_t>> needed_aggs;
		bool aggs_ok = true;
		for (size_t i = 0; i < outer_agg->expressions.size(); ++i)
		{
			const auto *ae =
				dynamic_cast<const BoundAggregateExpression *>(outer_agg->expressions[i].get());
			if (!ae)
			{
				aggs_ok = false;
				break;
			}
			std::set<BindingKey> arefs;
			CollectExpressionBindings(ae, arefs);
			bool touches_b = false;
			for (const auto &r : arefs)
			{
				ColumnBinding b{TableIndex{r.first}, ProjectionIndex{r.second}};
				if (ResolveThroughProjection(mid_proj, b, b) &&
					b.table_index.index == outer_get->table_index.index)
				{
					touches_b = true;
					break;
				}
			}
			if (!touches_b)
			{
				aggs_ok = false;
				break;
			}
			if (ae->is_distinct ||
				ae->bound_agg.is_generic_callback ||
				ae->filter_expr != nullptr ||
				!ae->order_by.empty() ||
				ae->is_ordered_set ||
				!ae->direct_args.empty() ||
				ae->children.size() != 1 ||
				(ae->function_name != "sum" &&
				 ae->function_name != "min" &&
				 ae->function_name != "max"))
			{
				aggs_ok = false;
				break;
			}
			const Expression *arg_u = core::UnwrapTransparentCastExpr(ae->children[0].get());
			if (!arg_u || arg_u->type != ExpressionType::BOUND_COLUMN_REF)
			{
				aggs_ok = false;
				break;
			}
			ColumnBinding arg_b{};
			if (!ResolveThroughProjection(
					mid_proj,
					static_cast<const BoundColumnRefExpression *>(arg_u)->binding,
					arg_b) ||
				arg_b.table_index.index != outer_get->table_index.index)
			{
				aggs_ok = false;
				break;
			}
			needed_aggs.push_back({ae->function_name, arg_b.column_index.index});
		}
		if (!aggs_ok || needed_aggs.empty())
			continue;

		std::vector<std::pair<BindingKey, BindingKey>> a_eqs;
		CollectTransitiveEqualities(outer_join->children[a_side].get(), a_eqs);
		std::set<BindingKey> a_key_class = ComputeEqualityClass(ToBindingKey(a_key), a_eqs);

		SemiAggMatch match;
		if (!FindMatchingSemiFilteredAgg(outer_join->children[a_side],
										 a_key_class,
										 b_key_type,
										 *outer_get,
										 b_key.column_index.index,
										 needed_aggs,
										 match))
		{
			continue;
		}

		/* Validate re-resolved outer aggregate bindings before mutating the plan. */
		std::vector<core::LogicalType> inner_agg_types(needed_aggs.size(), core::LogicalType::Invalid());
		std::vector<core::BoundAggregateFunction> resolved_outer_aggs(needed_aggs.size());
		bool types_ok = true;
		for (size_t i = 0; i < needed_aggs.size(); ++i)
		{
			const size_t inner_idx = match.matched_inner_agg_indices[i];
			if (inner_idx >= match.inner_agg->expressions.size() || !match.inner_agg->expressions[inner_idx])
			{
				types_ok = false;
				break;
			}
			const core::LogicalType inner_lt = match.inner_agg->expressions[inner_idx]->return_type;
			const auto *outer_ae = static_cast<const BoundAggregateExpression *>(outer_agg->expressions[i].get());
			const core::LogicalType outer_ret = outer_ae->return_type.IsValid() ? outer_ae->return_type : inner_lt;
			if (!inner_lt.IsValid() || !outer_ret.IsValid())
			{
				types_ok = false;
				break;
			}
			const core::BoundAggregateFunction re_agg =
				core::AggregateRegistry::Instance().Resolve(outer_ae->function_name, {inner_lt}, false, outer_ret);
			if (!re_agg.IsValid())
			{
				types_ok = false;
				break;
			}
			inner_agg_types[i] = inner_lt;
			resolved_outer_aggs[i] = re_agg;
		}
		if (!types_ok)
			continue;

		const TableIndex cte_idx{++next_table_index};
		const TableIndex scan1_idx{++next_table_index};
		const TableIndex scan2_idx{++next_table_index};
		const std::string cte_name = "cte_agg_reuse_" + std::to_string(cte_idx.index);

		std::vector<ColumnBinding> cte_output_bindings;
		std::vector<std::string> cte_output_names;
		cte_output_bindings.push_back(
			ColumnBinding{match.inner_agg->group_index, ProjectionIndex{0}});
		cte_output_names.push_back(
			!match.inner_agg->group_names.empty() ? match.inner_agg->group_names[0] : "grp0");

		std::map<size_t, size_t> inner_agg_to_cte_pos;
		auto export_inner_agg = [&](size_t idx) {
			if (inner_agg_to_cte_pos.count(idx) == 0)
			{
				const size_t pos = cte_output_bindings.size();
				inner_agg_to_cte_pos[idx] = pos;
				cte_output_bindings.push_back(
					ColumnBinding{match.inner_agg->aggregate_index, ProjectionIndex{idx}});
				cte_output_names.push_back(
					idx < match.inner_agg->aggregate_names.size()
						? match.inner_agg->aggregate_names[idx]
						: "agg" + std::to_string(idx));
			}
		};
		for (size_t idx : match.matched_inner_agg_indices)
			export_inner_agg(idx);
		for (size_t idx : match.extra_inner_agg_indices)
			export_inner_agg(idx);

		const size_t producer_card = (*match.producer_slot)->estimated_cardinality;

		auto scan1 = std::make_unique<LogicalCTERef>(scan1_idx, cte_idx, cte_name);
		scan1->output_names = cte_output_names;
		scan1->estimated_cardinality = producer_card;

		auto scan2 = std::make_unique<LogicalCTERef>(scan2_idx, cte_idx, cte_name);
		scan2->output_names = cte_output_names;
		scan2->estimated_cardinality = producer_card;

		auto cte = std::make_unique<LogicalMaterializedCTE>(cte_idx, cte_name);
		cte->output_bindings = cte_output_bindings;
		cte->output_names = cte_output_names;
		cte->estimated_cardinality = outer_agg->estimated_cardinality;
		cte->children.push_back(std::move(*match.producer_slot));

		*match.producer_slot = std::move(scan1);
		std::map<BindingKey, ColumnBinding> scan1_map;
		for (size_t i = 0; i < cte_output_bindings.size(); ++i)
		{
			scan1_map[ToBindingKey(cte_output_bindings[i])] =
				ColumnBinding{scan1_idx, ProjectionIndex{i}};
		}
		RemapPlanColumnBindings(outer_join->children[a_side].get(), scan1_map);

		std::map<BindingKey, ColumnBinding> key_only_map;
		key_only_map[ToBindingKey(b_key)] = ColumnBinding{scan2_idx, ProjectionIndex{0}};

		outer_join->children[b_side] = std::move(scan2);
		for (auto &cond : outer_join->conditions)
			RemapExpressionBindings(cond.get(), key_only_map);
		for (auto &g : outer_agg->groups)
			RemapExpressionBindings(g.get(), key_only_map);
		if (mid_proj != nullptr)
		{
			/* Remap join-key references, then drop any stale mid_proj entries
			 * that still reference the replaced outer_get (old aggregate args)
			 * so no dangling bindings remain even before column pruning runs. */
			const bool sync_names = (mid_proj->output_names.size() == mid_proj->expressions.size());
			std::vector<std::unique_ptr<Expression>> kept_exprs;
			std::vector<std::string> kept_names;
			std::map<BindingKey, ColumnBinding> mid_remap;
			kept_exprs.reserve(mid_proj->expressions.size());
			if (sync_names)
				kept_names.reserve(mid_proj->output_names.size());
			bool dropped_any = false;
			for (size_t j = 0; j < mid_proj->expressions.size(); ++j)
			{
				auto &expr = mid_proj->expressions[j];
				RemapExpressionBindings(expr.get(), key_only_map);
				std::set<BindingKey> refs;
				CollectExpressionBindings(expr.get(), refs);
				bool refs_old_outer = false;
				for (const auto &r : refs)
				{
					if (r.first == outer_get->table_index.index)
					{
						refs_old_outer = true;
						break;
					}
				}
				if (refs_old_outer)
				{
					dropped_any = true;
					continue;
				}
				const size_t new_idx = kept_exprs.size();
				if (new_idx != j)
				{
					mid_remap[{mid_proj->table_index.index, j}] =
						ColumnBinding{mid_proj->table_index, ProjectionIndex{new_idx}};
				}
				kept_exprs.push_back(std::move(expr));
				if (sync_names)
					kept_names.push_back(std::move(mid_proj->output_names[j]));
			}
			if (dropped_any)
			{
				mid_proj->expressions = std::move(kept_exprs);
				if (sync_names)
					mid_proj->output_names = std::move(kept_names);
				mid_proj->output_semantic_keys.clear();
				if (!mid_remap.empty())
				{
					for (auto &g : outer_agg->groups)
						RemapExpressionBindings(g.get(), mid_remap);
				}
			}
		}

		std::map<size_t, ColumnBinding> cte_pos_to_mid_binding;
		for (size_t i = 0; i < needed_aggs.size(); ++i)
		{
			const size_t cte_pos = inner_agg_to_cte_pos[match.matched_inner_agg_indices[i]];
			const core::LogicalType &inner_lt = inner_agg_types[i];
			const std::string &col_name = cte_output_names[cte_pos];
			ColumnBinding agg_arg_binding{scan2_idx, ProjectionIndex{cte_pos}};
			if (mid_proj != nullptr)
			{
				auto it = cte_pos_to_mid_binding.find(cte_pos);
				if (it != cte_pos_to_mid_binding.end())
				{
					agg_arg_binding = it->second;
				}
				else
				{
					const size_t mid_idx = mid_proj->expressions.size();
					mid_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
						agg_arg_binding, cte_name, col_name, inner_lt));
					mid_proj->output_names.push_back(col_name);
					if (!mid_proj->output_semantic_keys.empty())
						mid_proj->output_semantic_keys.clear();
					agg_arg_binding = ColumnBinding{mid_proj->table_index, ProjectionIndex{mid_idx}};
					cte_pos_to_mid_binding[cte_pos] = agg_arg_binding;
				}
			}
			auto *outer_ae = static_cast<BoundAggregateExpression *>(outer_agg->expressions[i].get());
			outer_ae->bound_agg = resolved_outer_aggs[i];
			outer_ae->children[0] = std::make_unique<BoundColumnRefExpression>(
				agg_arg_binding,
				mid_proj != nullptr ? "proj" : cte_name,
				col_name,
				inner_lt);
		}

		const size_t new_card = std::min(outer_join->estimated_cardinality,
										 std::max<size_t>(1, producer_card));
		outer_join->estimated_cardinality = new_card;
		if (mid_proj != nullptr)
			mid_proj->estimated_cardinality = new_card;
		outer_agg->estimated_cardinality = std::min(outer_agg->estimated_cardinality, new_card);

		cte->children.push_back(std::move(node));
		node = std::move(cte);
		return true;
	}

	return false;
}

OptimizerPass
SelfJoinAggregateRewrite::Pass() const
{
	return OptimizerPass::SELF_JOIN_AGGREGATE_REWRITE;
}

std::unique_ptr<LogicalOperator>
SelfJoinAggregateRewrite::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	return RunTableAllocatingSubtreeRewrite(
		std::move(plan),
		shared_next_table_index_,
		[](std::unique_ptr<LogicalOperator> &sub, size_t &next_table_index) {
			for (int round = 0; round < 4; ++round)
			{
				if (!TryRewriteSelfJoinFilteredAgg(sub, next_table_index))
					break;
			}
		});
}

}  // namespace yaap
