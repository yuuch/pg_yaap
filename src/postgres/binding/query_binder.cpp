#include "postgres/binding/query_binder_internal.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "postgres/catalog/pg_stats_provider.hpp"

namespace yaap::postgres {

using namespace binder_detail;

namespace {

std::vector<TargetEntry *>
CollectExtraProjJunkTargetEntries(const ::Query *pg_query)
{
	std::vector<TargetEntry *> junk;
	if (pg_query == nullptr || pg_query->targetList == nullptr)
		return junk;
	if (!pg_query->hasDistinctOn &&
		!(pg_query->sortClause != nullptr && pg_query->distinctClause == nullptr))
		return junk;

	auto append_junk_from = [&](List *clauses) {
		ListCell *lc = nullptr;
		foreach(lc, clauses)
		{
			auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(lc));
			auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (tle == nullptr || !tle->resjunk)
				continue;
			bool dup = false;
			for (TargetEntry *prev : junk)
			{
				if (prev == tle) { dup = true; break; }
			}
			if (!dup)
				junk.push_back(tle);
		}
	};

	if (pg_query->hasDistinctOn && pg_query->distinctClause != nullptr)
		append_junk_from(pg_query->distinctClause);
	if (pg_query->sortClause != nullptr)
		append_junk_from(pg_query->sortClause);
	return junk;
}

bool
TryResolveTargetListBinding(const ::Query *pg_query,
							TargetEntry *target_entry,
							yaap::LogicalOperator *input,
							std::unique_ptr<yaap::Expression> &out_expression)
{
	if (pg_query == nullptr || target_entry == nullptr || input == nullptr)
		return false;

	auto *producer = SkipTransparentOperators(input);
	if (producer == nullptr || producer->type != yaap::LogicalOperatorType::LOGICAL_PROJECTION)
		return false;

	auto *projection = static_cast<yaap::LogicalProjection *>(producer);
	size_t projected_idx = 0;
	ListCell *lc = nullptr;
	foreach(lc, pg_query->targetList)
	{
		auto *candidate = reinterpret_cast<TargetEntry *>(lfirst(lc));
		if (candidate == nullptr || candidate->resjunk)
			continue;
		if (candidate == target_entry)
		{
			if (projected_idx >= projection->output_names.size() ||
				projected_idx >= projection->expressions.size())
				return false;
			out_expression = std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{projection->table_index, yaap::ProjectionIndex{projected_idx}},
				"proj",
				projection->output_names[projected_idx],
				projection->expressions[projected_idx]->return_type);
			return true;
		}
		++projected_idx;
	}
	if (target_entry->resjunk)
	{
		const auto extra_junk = CollectExtraProjJunkTargetEntries(pg_query);
		for (size_t j = 0; j < extra_junk.size(); ++j)
		{
			if (extra_junk[j] == target_entry)
			{
				const size_t idx = projected_idx + j;
				if (idx < projection->output_names.size() &&
					idx < projection->expressions.size())
				{
					out_expression = std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{projection->table_index, yaap::ProjectionIndex{idx}},
						"proj",
						projection->output_names[idx],
						projection->expressions[idx]->return_type);
					return true;
				}
				return false;
			}
		}
	}
	return false;
}

bool
PlanContainsUnloweredSubquery(const yaap::LogicalOperator *op)
{
	if (!op)
		return false;
	auto any_in_list = [](const std::vector<std::unique_ptr<yaap::Expression>> &list) {
		for (const auto &e : list)
		{
			if (ExpressionContainsSubquery(e.get()))
				return true;
		}
		return false;
	};
	switch (op->type)
	{
		case yaap::LogicalOperatorType::LOGICAL_GET:
			if (any_in_list(static_cast<const yaap::LogicalGet *>(op)->filters))
				return true;
			break;
		case yaap::LogicalOperatorType::LOGICAL_FILTER:
			if (any_in_list(static_cast<const yaap::LogicalFilter *>(op)->expressions))
				return true;
			break;
		case yaap::LogicalOperatorType::LOGICAL_PROJECTION:
			if (any_in_list(static_cast<const yaap::LogicalProjection *>(op)->expressions))
				return true;
			break;
		case yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		{
			const auto *agg = static_cast<const yaap::LogicalAggregate *>(op);
			if (any_in_list(agg->groups) || any_in_list(agg->expressions))
				return true;
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_DISTINCT:
			if (any_in_list(static_cast<const yaap::LogicalDistinct *>(op)->expressions))
				return true;
			break;
		case yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
			if (any_in_list(static_cast<const yaap::LogicalComparisonJoin *>(op)->conditions))
				return true;
			break;
		case yaap::LogicalOperatorType::LOGICAL_ORDER:
			for (const auto &ord : static_cast<const yaap::LogicalOrder *>(op)->orders)
				if (ExpressionContainsSubquery(ord.expression.get()))
					return true;
			break;
		case yaap::LogicalOperatorType::LOGICAL_WINDOW:
		{
			const auto *win = static_cast<const yaap::LogicalWindow *>(op);
			if (any_in_list(win->partitions))
				return true;
			for (const auto &ord : win->orders)
				if (ExpressionContainsSubquery(ord.expression.get()))
					return true;
			for (const auto &we : win->window_exprs)
			{
				if (any_in_list(we.args) || ExpressionContainsSubquery(we.filter_expr.get()))
					return true;
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_LIMIT:
		{
			const auto *lim = static_cast<const yaap::LogicalLimit *>(op);
			if (ExpressionContainsSubquery(lim->limit_count.get()) ||
				ExpressionContainsSubquery(lim->limit_offset.get()))
				return true;
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			if (ExpressionContainsSubquery(static_cast<const yaap::LogicalExpandRows *>(op)->repeat_count.get()))
				return true;
			break;
		case yaap::LogicalOperatorType::LOGICAL_VALUES:
			for (const auto &row : static_cast<const yaap::LogicalValues *>(op)->rows)
				if (any_in_list(row))
					return true;
			break;
		default:
			break;
	}
	for (const auto &ch : op->children)
	{
		if (PlanContainsUnloweredSubquery(ch.get()))
			return true;
	}
	return false;
}

}  // namespace

QueryBinder::QueryBinder(TypeRegistry &type_registry,
						 QueryBinder *parent,
						 ::ParamListInfoData *bound_params)
	: type_registry_(type_registry),
	  parent_(parent),
	  bound_params_(parent != nullptr ? parent->bound_params_ : bound_params),
	  shared_state_(parent != nullptr ? parent->shared_state_ : std::make_shared<BinderSharedState>())
{
	if (parent_ != nullptr)
		active_recursive_ctes_ = parent_->active_recursive_ctes_;
}

void
QueryBinder::CollectOuterScopeTables(std::set<size_t> &out) const
{
	for (const QueryBinder *cur = parent_; cur != nullptr; cur = cur->parent_)
	{
		for (const auto &entry : cur->pg_bindings_)
			out.insert(entry.binding.table_index.index);
	}
}

QueryBinder
QueryBinder::MakeUncorrelatedSubBinder()
{
	QueryBinder sub(type_registry_, nullptr, bound_params_);
	sub.shared_state_ = shared_state_;
	sub.cte_scopes_ = cte_scopes_;
	sub.active_recursive_ctes_ = active_recursive_ctes_;
	return sub;
}

void
QueryBinder::ValidateRtable(::List *rtable)
{
	ListCell *rte_check_lc = nullptr;
	foreach(rte_check_lc, rtable)
	{
		auto *rte = static_cast<RangeTblEntry *>(lfirst(rte_check_lc));
		if (!rte)
			continue;
		if (rte->securityQuals != NIL)
			throw yaap::UnsupportedQueryException("Unsupported query shape: RTE securityQuals present");
		if (rte->security_barrier)
			throw yaap::UnsupportedQueryException("Unsupported query shape: security_barrier view");
		if (rte->tablesample != nullptr && rte->rtekind != RTE_RELATION)
			throw yaap::UnsupportedQueryException("Unsupported query shape: TABLESAMPLE on non-relation RTE");
		if (rte->lateral && rte->rtekind != RTE_SUBQUERY)
			throw yaap::UnsupportedQueryException("Unsupported query shape: LATERAL RTE");
		if (rte->rtekind == RTE_RELATION && OidIsValid(rte->relid))
			RecordReferencedRelid(static_cast<uint32_t>(rte->relid));
	}
}

void
QueryBinder::RecordReferencedRelid(uint32_t relid)
{
	if (relid == 0)
		return;
	auto &relids = shared_state_->referenced_relids;
	if (std::find(relids.begin(), relids.end(), relid) == relids.end())
		relids.push_back(relid);
}

::RangeTblEntry *
QueryBinder::GetRte(int rtindex)
{
	if (rtindex <= 0 || rtable_ == nullptr || rtindex > list_length(rtable_))
		throw yaap::UnsupportedQueryException("Var references invalid range table index");
	return static_cast<::RangeTblEntry *>(list_nth(rtable_, rtindex - 1));
}

::RangeTblEntry *
QueryBinder::GetRte(::Var *var)
{
	if (!var)
		throw yaap::UnsupportedQueryException("Null Var in GetRte");
	if (var->varlevelsup == 0)
		return GetRte(var->varno);
	if (!parent_)
		throw yaap::UnsupportedQueryException("Outer query reference without parent QueryBinder");
	Var outer = *var;
	outer.varlevelsup -= 1;
	return parent_->GetRte(&outer);
}

std::string
QueryBinder::GetRteName(int rtindex)
{
	RangeTblEntry *rte = GetRte(rtindex);
	if (rte->eref && rte->eref->aliasname)
		return rte->eref->aliasname;
	return "rt" + std::to_string(rtindex);
}

std::string
QueryBinder::GetRteName(::Var *var)
{
	RangeTblEntry *rte = GetRte(var);
	if (rte->eref && rte->eref->aliasname)
		return rte->eref->aliasname;
	return "rt" + std::to_string(var->varno);
}

std::string
QueryBinder::GetColumnName(::Var *var)
{
	if (var->varattno <= 0)
		throw yaap::UnsupportedQueryException("Unsupported system or whole-row column reference");
	RangeTblEntry *rte = GetRte(var);
	if (rte->eref && rte->eref->colnames && var->varattno <= list_length(rte->eref->colnames))
	{
		Node *col_name = static_cast<Node *>(list_nth(rte->eref->colnames, var->varattno - 1));
		if (col_name != nullptr)
			return strVal(col_name);
	}
	return "col" + std::to_string(var->varattno);
}

yaap::TableIndex
QueryBinder::GenerateTableIndex()
{
	return yaap::TableIndex{shared_state_->next_table_index++};
}

yaap::ColumnBinding
QueryBinder::BindBaseColumn(::Var *var)
{
	PgBindingKey key{static_cast<int>(var->varlevelsup), var->varno, var->varattno};
	for (const auto &entry : pg_bindings_)
	{
		if (entry.key.varlevelsup == key.varlevelsup &&
			entry.key.varno == key.varno &&
			entry.key.varattno == key.varattno)
			return entry.binding;
	}
	if (var->varlevelsup > 0 && parent_)
	{
		Var outer = *var;
		outer.varlevelsup -= 1;
		return parent_->BindBaseColumn(&outer);
	}
	throw yaap::UnsupportedQueryException("Var references range table entry before it is bound");
}

yaap::ColumnBinding
QueryBinder::GetBaseColumnBinding(::Var *var)
{
	return BindBaseColumn(var);
}

bool
QueryBinder::TryLookupRegisteredColumnType(::Var *var, yaap::core::LogicalType &out_lt)
{
	PgBindingKey key{static_cast<int>(var->varlevelsup), var->varno, var->varattno};
	for (const auto &entry : pg_bindings_)
	{
		if (entry.key.varlevelsup == key.varlevelsup &&
			entry.key.varno == key.varno &&
			entry.key.varattno == key.varattno)
		{
			out_lt = entry.logical_type;
			return out_lt.IsValid();
		}
	}
	if (var->varlevelsup > 0 && parent_)
	{
		Var outer = *var;
		outer.varlevelsup -= 1;
		return parent_->TryLookupRegisteredColumnType(&outer, out_lt);
	}
	return false;
}

size_t
QueryBinder::EstimateBaseCardinality(::RangeTblEntry *rte)
{
	if (rte->rtekind != RTE_RELATION || !OidIsValid(rte->relid))
		return 0;
	return PgStatsProvider::EstimateBaseRelationCardinality(static_cast<uint32_t>(rte->relid), 0);
}

void
QueryBinder::RegisterOutputBindings(int rtindex, ::RangeTblEntry *rte, yaap::LogicalOperator *plan)
{
	if (!rte || !plan)
		return;
	auto outputs = CollectProducedOutputs(plan, shared_state_.get());
	if (!outputs.empty())
	{
		for (size_t idx = 0; idx < outputs.size(); ++idx)
			pg_bindings_.push_back(PgBoundColumnEntry{
				PgBindingKey{0, rtindex, static_cast<int>(idx + 1)},
				outputs[idx].binding,
				outputs[idx].logical_type});
		return;
	}
	if (rte->eref && rte->eref->colnames)
	{
		yaap::LogicalOperator *producer = SkipTransparentOperators(plan);
		if (producer && producer->type == yaap::LogicalOperatorType::LOGICAL_GET)
		{
			auto *get = static_cast<yaap::LogicalGet *>(producer);
			const size_t column_count = list_length(rte->eref->colnames);
			for (size_t idx = 0; idx < column_count; ++idx)
			{
				const LogicalType lt = idx < get->output_types.size()
					? get->output_types[idx].logical_type
					: LogicalType::Invalid();
				pg_bindings_.push_back(PgBoundColumnEntry{
					PgBindingKey{0, rtindex, static_cast<int>(idx + 1)},
					yaap::ColumnBinding{get->table_index, yaap::ProjectionIndex{idx}},
					lt});
			}
		}
	}
}



std::unique_ptr<yaap::Expression>
QueryBinder::TryBindGroupingSetSortGroupRef(uint32_t sortgroupref) const
{
	if (sortgroupref == 0 || grouping_set_ref_bindings_.empty())
		return nullptr;
	auto gsit = grouping_set_ref_bindings_.find(static_cast<Index>(sortgroupref));
	if (gsit == grouping_set_ref_bindings_.end())
		return nullptr;
	const auto &gsb = gsit->second;
	return std::make_unique<yaap::BoundColumnRefExpression>(
		gsb.binding, "setop", gsb.name, gsb.type);
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindProjection(const ::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	auto projection = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
	projection->guards.preserve_throwing_expressions =
		preserve_targetlist_throwing_exprs_ && pg_query->setOperations == nullptr;
	ListCell *lc;
	foreach(lc, pg_query->targetList)
	{
		TargetEntry *te = static_cast<TargetEntry *>(lfirst(lc));
		if (te->resjunk)
			continue;

		auto proj_expr = TryBindGroupingSetSortGroupRef(te->ressortgroupref);
		if (!proj_expr)
			proj_expr = BindExpression(reinterpret_cast<::Node *>(te->expr));
		if (!proj_expr)
			throw yaap::UnsupportedQueryException("Failed to bind projection expression");
		proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr), shared_state_.get());
		const yaap::LogicalOperator *prev_input = input.get();
		if (PromoteScalarSubqueryExpression(proj_expr, input, *this))
			proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr), shared_state_.get());
		if (projection->guards.preserve_throwing_expressions && input.get() != prev_input)
		{
			bool pin_promoted = false;
			for (const yaap::LogicalOperator *cur = input.get();
				 cur != nullptr && cur != prev_input;
				 cur = !cur->children.empty() ? cur->children[0].get() : nullptr)
			{
				if (cur->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
				{
					const auto *j = static_cast<const yaap::LogicalComparisonJoin *>(cur);
					const yaap::LogicalOperator *rhs =
						j->children.size() > 1 ? j->children[1].get() : nullptr;
					if (j->join_type == yaap::JOIN_SINGLE)
					{
						if (!yaap::IsSubplanProvablyAtMostOneRow(rhs) ||
							!IsGuaranteedNonThrowingSubplan(rhs))
						{
							pin_promoted = true;
							break;
						}
					}
					else if (j->join_type == yaap::JOIN_MARK)
					{
						bool conds_safe = true;
						for (const auto &cond : j->conditions)
						{
							if (!yaap::core::IsGuaranteedNonThrowingExpr(
									cond.get(),
									/*allow_window_ref=*/true,
									/*allow_single_table_i16_sum_i64=*/false))
							{
								conds_safe = false;
								break;
							}
						}
						if (!conds_safe || !IsGuaranteedNonThrowingSubplan(rhs))
						{
							pin_promoted = true;
							break;
						}
					}
				}
			}
			if (pin_promoted)
				projection->guards.pinned_expression_indices.insert(projection->expressions.size());
		}
		projection->expressions.push_back(std::move(proj_expr));
		projection->output_names.push_back(
			te->resname ? te->resname : DerivedColumnName(projection->expressions.back().get(), projection->output_names.size()));
	}

	const auto extra_junk = CollectExtraProjJunkTargetEntries(pg_query);
	for (TargetEntry *tle : extra_junk)
	{
		auto proj_expr = TryBindGroupingSetSortGroupRef(tle->ressortgroupref);
		if (!proj_expr)
			proj_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
		if (!proj_expr)
			throw yaap::UnsupportedQueryException("Failed to bind sort-junk projection expression");
		proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr), shared_state_.get());
		if (PromoteScalarSubqueryExpression(proj_expr, input, *this))
			proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr), shared_state_.get());
		projection->expressions.push_back(std::move(proj_expr));
		projection->output_names.push_back(
			tle->resname ? tle->resname : DerivedColumnName(projection->expressions.back().get(), projection->output_names.size()));
	}

	if (projection->expressions.empty())
	{
		if (pg_query->setOperations != nullptr)
			throw yaap::UnsupportedQueryException("Unsupported zero-column set operation");
		projection->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Boolean(true)));
		projection->output_names.push_back("__yaap_zero_col");
	}

	projection->children.push_back(std::move(input));
	return projection;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindDistinct(const ::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->distinctClause == nullptr)
		return input;
	if (pg_query->hasDistinctOn)
	{
		auto inner_outputs = CollectProducedOutputs(input.get(), shared_state_.get());
		if (inner_outputs.empty())
			throw yaap::UnsupportedQueryException("DISTINCT ON requires non-empty input columns");

		auto window = std::make_unique<yaap::LogicalWindow>(GenerateTableIndex());
		window->rank_limit = 1;
		std::set<Index> distinct_refs;
		ListCell *lc = nullptr;
		foreach(lc, pg_query->distinctClause)
		{
			SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
			if (!distinct_refs.insert(sgc->tleSortGroupRef).second)
				continue;
			TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (!tle)
				throw yaap::UnsupportedQueryException("DISTINCT ON reference not found in targetList");

			std::unique_ptr<yaap::Expression> part_expr;
			if (!TryResolveTargetListBinding(pg_query, tle, input.get(), part_expr))
			{
				part_expr = TryBindGroupingSetSortGroupRef(sgc->tleSortGroupRef);
				if (!part_expr)
					part_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
				if (!part_expr)
					throw yaap::UnsupportedQueryException("Failed to bind DISTINCT ON partition expression");
				part_expr = RewriteToProducedBinding(input.get(), std::move(part_expr), shared_state_.get());
				if (PromoteScalarSubqueryExpression(part_expr, input, *this))
					part_expr = RewriteToProducedBinding(input.get(), std::move(part_expr), shared_state_.get());
			}
			window->partitions.push_back(std::move(part_expr));
		}
		if (window->partitions.empty())
			throw yaap::UnsupportedQueryException("DISTINCT ON has no partition keys");

		if (pg_query->sortClause != nullptr)
		{
			foreach(lc, pg_query->sortClause)
			{
				SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
				if (distinct_refs.count(sgc->tleSortGroupRef) != 0)
					continue;
				TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
				if (!tle)
					throw yaap::UnsupportedQueryException("DISTINCT ON sort reference not found in targetList");
				bool asc = true;
				const Oid tle_type = InvokePgKernelCall([&]() {
					return exprType(reinterpret_cast<const ::Node *>(tle->expr));
				});
				if (!InvokePgKernelCall([&]() { return pg_yaap_compat_is_ordering_op_asc(tle_type, sgc->sortop, &asc); }))
					throw yaap::UnsupportedQueryException("Unsupported DISTINCT ON ORDER BY operator");
				yaap::OrderByNode order_node;
				order_node.ascending = asc;
				order_node.nulls_first = sgc->nulls_first;
				if (!TryResolveTargetListBinding(pg_query, tle, input.get(), order_node.expression))
				{
					order_node.expression = TryBindGroupingSetSortGroupRef(sgc->tleSortGroupRef);
					if (!order_node.expression)
						order_node.expression = BindExpression(reinterpret_cast<::Node *>(tle->expr));
					if (!order_node.expression)
						throw yaap::UnsupportedQueryException("Failed to bind DISTINCT ON order expression");
					order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression), shared_state_.get());
					if (PromoteScalarSubqueryExpression(order_node.expression, input, *this))
						order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression), shared_state_.get());
				}
				window->orders.push_back(std::move(order_node));
			}
		}

		yaap::WindowExprNode wnode;
		wnode.function_name = "row_number";
		wnode.output_name = "row_number";
		wnode.kind = yaap::WindowFunctionKind::ROW_NUMBER;
		wnode.return_type = LogicalType::Bigint();
		wnode.frame_mode = yaap::WindowFrameMode::RANGE;
		wnode.frame_start = yaap::WindowFrameBound::UNBOUNDED_PRECEDING;
		wnode.frame_end = yaap::WindowFrameBound::CURRENT_ROW;
		window->window_exprs.push_back(std::move(wnode));
		window->function_names.push_back("row_number");
		window->output_names.push_back("row_number");

		window->children.push_back(std::move(input));

		const yaap::TableIndex win_table = window->table_index;
		auto rn_ref = std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{win_table, yaap::ProjectionIndex{0}},
			"win", "row_number", LogicalType::Bigint());
		auto one_const = std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Bigint(1));
		auto filter_op = std::make_unique<yaap::LogicalFilter>();
		filter_op->expressions.push_back(
			yaap::MakeBoundComparison("=", std::move(rn_ref), std::move(one_const)));
		filter_op->children.push_back(std::move(window));

		auto post_proj = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
		post_proj->expressions.reserve(inner_outputs.size());
		post_proj->output_names.reserve(inner_outputs.size());
		auto &post_keys = shared_state_->output_semantic_keys[post_proj->table_index.index];
		post_keys.reserve(inner_outputs.size());
		for (const auto &out_col : inner_outputs)
		{
			post_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				out_col.binding, out_col.table_name, out_col.name, out_col.logical_type));
			post_proj->output_names.push_back(out_col.name);
			post_keys.push_back(
				!out_col.raw_semantic_key.empty() ? out_col.raw_semantic_key : out_col.semantic_key);
		}
		post_proj->children.push_back(std::move(filter_op));

		auto post_outputs = CollectProducedOutputs(post_proj.get(), shared_state_.get());
		for (auto &entry : pg_bindings_)
		{
			if (entry.key.varlevelsup != 0)
				continue;
			for (size_t idx = 0; idx < inner_outputs.size() && idx < post_outputs.size(); ++idx)
			{
				if (SameBinding(entry.binding, inner_outputs[idx].binding))
				{
					entry.binding = post_outputs[idx].binding;
					break;
				}
			}
		}
		return post_proj;
	}

	auto distinct = std::make_unique<yaap::LogicalDistinct>();
	ListCell *lc;
	foreach(lc, pg_query->distinctClause)
	{
		SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
		TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
		if (!tle)
			throw yaap::UnsupportedQueryException("Distinct reference not found in targetList");
		const bool indeterminate_dist_coll = InvokePgKernelCall([&]() {
			const Oid t = exprType(reinterpret_cast<const ::Node *>(tle->expr));
			return type_is_collatable(t) &&
				   !OidIsValid(exprCollation(reinterpret_cast<const ::Node *>(tle->expr)));
		});
		if (indeterminate_dist_coll)
		{
			throw yaap::UnsupportedQueryException(
				"Unsupported indeterminate collation in DISTINCT");
		}

		std::unique_ptr<yaap::Expression> distinct_expr;
		if (!TryResolveTargetListBinding(pg_query, tle, input.get(), distinct_expr))
		{
			distinct_expr = TryBindGroupingSetSortGroupRef(sgc->tleSortGroupRef);
			if (!distinct_expr)
				distinct_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			if (!distinct_expr)
				throw yaap::UnsupportedQueryException("Failed to bind DISTINCT expression");
			distinct_expr = RewriteToProducedBinding(input.get(), std::move(distinct_expr), shared_state_.get());
			if (PromoteScalarSubqueryExpression(distinct_expr, input, *this))
				distinct_expr = RewriteToProducedBinding(input.get(), std::move(distinct_expr), shared_state_.get());
		}
		distinct->expressions.push_back(std::move(distinct_expr));
	}

	distinct->children.push_back(std::move(input));
	return distinct;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindOrder(const ::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->sortClause == nullptr)
		return input;

	auto order_op = std::make_unique<yaap::LogicalOrder>();
	ListCell *lc;
	foreach(lc, pg_query->sortClause)
	{
		SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
		TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
		if (!tle)
			throw yaap::UnsupportedQueryException("Sort reference not found in targetList");

		yaap::OrderByNode order_node;
		order_node.nulls_first = sgc->nulls_first;
		bool asc = true;
		const Oid tle_type = InvokePgKernelCall([&]() {
			return exprType(reinterpret_cast<const ::Node *>(tle->expr));
		});
		const bool indeterminate_order_coll = InvokePgKernelCall([&]() {
			return type_is_collatable(tle_type) &&
				   !OidIsValid(exprCollation(reinterpret_cast<const ::Node *>(tle->expr)));
		});
		if (indeterminate_order_coll)
		{
			throw yaap::UnsupportedQueryException(
				"Unsupported indeterminate collation in ORDER BY");
		}
		if (!InvokePgKernelCall([&]() { return pg_yaap_compat_is_ordering_op_asc(tle_type, sgc->sortop, &asc); }))
			throw yaap::UnsupportedQueryException("Unsupported ORDER BY sort operator");
		order_node.ascending = asc;
		if (!TryResolveTargetListBinding(pg_query, tle, input.get(), order_node.expression))
		{
			order_node.expression = TryBindGroupingSetSortGroupRef(sgc->tleSortGroupRef);
			if (!order_node.expression)
				order_node.expression = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			if (!order_node.expression)
				throw yaap::UnsupportedQueryException("Failed to bind order by expression");
			order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression), shared_state_.get());
			if (PromoteScalarSubqueryExpression(order_node.expression, input, *this))
				order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression), shared_state_.get());
		}
		order_op->orders.push_back(std::move(order_node));
	}

	order_op->children.push_back(std::move(input));
	return order_op;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindLimit(const ::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->limitCount == nullptr && pg_query->limitOffset == nullptr)
		return input;

	auto limit = std::make_unique<yaap::LogicalLimit>();
	/* LIMITOPTION_WITH_TIES is only accepted by the parser together with an
	 * ORDER BY clause; the final ordered emission extends the window by all
	 * peers of the last row. */
	limit->limit_with_ties = (pg_query->limitOption == LIMIT_OPTION_WITH_TIES);
	if (pg_query->limitCount != nullptr)
	{
		limit->limit_count = BindExpression(pg_query->limitCount);
		if (!limit->limit_count)
			throw yaap::UnsupportedQueryException("Failed to bind LIMIT count");
	}
	if (pg_query->limitOffset != nullptr)
	{
		limit->limit_offset = BindExpression(pg_query->limitOffset);
		if (!limit->limit_offset)
			throw yaap::UnsupportedQueryException("Failed to bind LIMIT offset");
	}

	limit->children.push_back(std::move(input));
	return limit;
}


std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindQuery(const ::Query *pg_query, BindQueryMode mode)
{
	struct QueryDepthGuard {
		int &depth;
		explicit QueryDepthGuard(int &d) : depth(d) { ++depth; }
		~QueryDepthGuard() { --depth; }
	} query_depth_guard(shared_state_->query_depth);
	if (shared_state_->query_depth > 48)
		throw yaap::UnsupportedQueryException("Query nesting depth exceeds YAAP binder limit");

	struct PreserveTargetlistGuard {
		bool &preserve_flag;
		bool &setop_leaf_flag;
		bool prev_preserve;
		bool prev_setop_leaf;
		PreserveTargetlistGuard(bool &pf, bool &sf, bool next_p)
			: preserve_flag(pf), setop_leaf_flag(sf), prev_preserve(pf), prev_setop_leaf(sf)
		{
			preserve_flag = next_p;
			setop_leaf_flag = false;
		}
		~PreserveTargetlistGuard()
		{
			preserve_flag = prev_preserve;
			setop_leaf_flag = prev_setop_leaf;
		}
	} preserve_guard(
		preserve_targetlist_throwing_exprs_,
		binding_setop_leaf_,
		mode == BindQueryMode::PRESERVE_THROWING_TLIST);

	if (!pg_query)
		throw yaap::UnsupportedQueryException("Null Query node");
	if (pg_query->commandType != CMD_SELECT)
		throw yaap::UnsupportedQueryException("Only SELECT is supported");
	if (pg_query->hasRowSecurity)
		throw yaap::UnsupportedQueryException("Unsupported query shape: row-level security enabled");
	if (pg_query->rowMarks != NIL)
		throw yaap::UnsupportedQueryException("Unsupported query shape: FOR UPDATE/SHARE row locking");
	if (pg_query->hasTargetSRFs)
		throw yaap::UnsupportedQueryException("Unsupported query shape: target-list set-returning function");
	if (!pg_query->jointree)
		throw yaap::UnsupportedQueryException("Query missing jointree");

	ValidateRtable(pg_query->rtable);

	rtable_ = pg_query->rtable;
	rteperminfos_ = pg_yaap_compat_query_rteperminfos(pg_query);
	nullable_rtis_.clear();
	pulled_up_rte_consts_.clear();
	has_grouping_sets_ = (pg_query->groupingSets != NIL || pg_query->setOperations != nullptr);
	grouping_set_ref_bindings_.clear();
	std::vector<::CommonTableExpr *> current_cte_scope;
	ListCell *cte_lc;
	foreach(cte_lc, pg_query->cteList)
		current_cte_scope.push_back(static_cast<CommonTableExpr *>(lfirst(cte_lc)));
	cte_scopes_.push_back(std::move(current_cte_scope));

	std::vector<std::unique_ptr<yaap::LogicalOperator>> local_ctes;
	const size_t saved_active_cte_count = active_recursive_ctes_.size();
	struct ActiveCteScopeGuard {
		std::vector<ActiveRecursiveCteEntry> &vec;
		size_t saved;
		~ActiveCteScopeGuard() { vec.resize(saved); }
	} active_cte_guard{active_recursive_ctes_, saved_active_cte_count};
	foreach(cte_lc, pg_query->cteList)
	{
		auto *cte = static_cast<CommonTableExpr *>(lfirst(cte_lc));
		if (cte == nullptr || cte->cterefcount == 0)
			continue;
		if (cte->cterecursive)
		{
			local_ctes.push_back(BindRecursiveCte(cte));
		}
		else if (cte->ctematerialized == CTEMaterializeAlways &&
				 cte->ctequery != nullptr &&
				 IsA(cte->ctequery, Query))
		{
			if (parent_ != nullptr)
				throw yaap::UnsupportedQueryException("Unsupported query shape: nested MATERIALIZED CTE");
			QueryBinder cte_binder = MakeUncorrelatedSubBinder();
			auto cte_body = cte_binder.BindQuery(reinterpret_cast<::Query *>(cte->ctequery));
			if (!cte_body)
				throw yaap::UnsupportedQueryException("Failed to bind MATERIALIZED CTE");
			const auto outputs = CollectProducedOutputs(cte_body.get(), shared_state_.get());
			const yaap::TableIndex cte_idx = GenerateTableIndex();
			const std::string cte_name = cte->ctename ? std::string(cte->ctename) : "cte";
			auto mat_cte = std::make_unique<yaap::LogicalMaterializedCTE>(cte_idx, cte_name);
			mat_cte->estimated_cardinality = cte_body->estimated_cardinality;
			ActiveRecursiveCteEntry entry;
			entry.cte = cte;
			entry.final_cte_index = cte_idx;
			entry.working_cte_index = cte_idx;
			entry.cte_name = cte_name;
			entry.is_self_scope = false;
			for (const auto &oc : outputs)
			{
				mat_cte->output_bindings.push_back(oc.binding);
				mat_cte->output_names.push_back(oc.name);
				entry.output_names.push_back(oc.name);
				entry.output_types.push_back(oc.logical_type);
			}
			mat_cte->children.push_back(std::move(cte_body));
			active_recursive_ctes_.push_back(std::move(entry));
			local_ctes.push_back(std::move(mat_cte));
		}
	}

	std::unique_ptr<yaap::LogicalOperator> plan;
	if (pg_query->setOperations != nullptr)
	{
		plan = BindSetOperation(pg_query, pg_query->setOperations);
	}
	else if (pg_query->jointree->fromlist == nullptr ||
			 list_length(pg_query->jointree->fromlist) == 0)
	{
		plan = std::make_unique<yaap::LogicalDummyScan>(GenerateTableIndex());
	}
	else
	{
		plan = BindFromExprList(pg_query->jointree->fromlist);
		if (!plan)
			throw yaap::UnsupportedQueryException("Failed to bind FROM list");
	}

	if (pg_query->jointree->quals != nullptr)
	{
		auto filter_expr = BindFilterExpression(pg_query->jointree->quals);
		if (!filter_expr)
			throw yaap::UnsupportedQueryException("Failed to bind WHERE condition");
		plan = BindFilterWithSubqueries(
			*this, std::move(plan), std::move(filter_expr), /*allow_onetime_gate=*/true);
	}

	if (mode == BindQueryMode::SIMPLIFIED_EXISTS)
	{
		auto projection = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
		projection->expressions.push_back(MakeTypedInt32Const(1));
		projection->output_names.push_back("?column?");
		projection->children.push_back(std::move(plan));
		plan = std::move(projection);
	}
	else
	{
		plan = BindAggregate(pg_query, std::move(plan));
		plan = BindHaving(pg_query, std::move(plan));
		plan = BindWindow(pg_query, std::move(plan));
		plan = BindProjection(pg_query, std::move(plan));
		plan = BindDistinct(pg_query, std::move(plan));

		yaap::LogicalProjection *inner_proj =
			(plan != nullptr && plan->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION)
				? static_cast<yaap::LogicalProjection *>(plan.get())
				: nullptr;
		size_t visible_proj_count = 0;
		if (pg_query->targetList != nullptr)
		{
			ListCell *vlc = nullptr;
			foreach(vlc, pg_query->targetList)
			{
				auto *te = reinterpret_cast<TargetEntry *>(lfirst(vlc));
				if (te != nullptr && !te->resjunk)
					++visible_proj_count;
			}
		}
		const bool need_strip_sort_junk =
			inner_proj != nullptr &&
			visible_proj_count > 0 &&
			inner_proj->expressions.size() > visible_proj_count;
		const yaap::TableIndex inner_proj_table =
			inner_proj != nullptr ? inner_proj->table_index : yaap::TableIndex{0};
		std::vector<std::string> visible_names;
		std::vector<LogicalType> visible_types;
		if (need_strip_sort_junk)
		{
			visible_names.assign(
				inner_proj->output_names.begin(),
				inner_proj->output_names.begin() + static_cast<ptrdiff_t>(visible_proj_count));
			for (size_t i = 0; i < visible_proj_count; ++i)
				visible_types.push_back(inner_proj->expressions[i]->return_type);
		}

		plan = BindOrder(pg_query, std::move(plan));
		plan = BindLimit(pg_query, std::move(plan));

		if (need_strip_sort_junk)
		{
			auto outer_proj = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
			for (size_t i = 0; i < visible_proj_count; ++i)
			{
				outer_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{inner_proj_table, yaap::ProjectionIndex{i}},
					"proj", visible_names[i], visible_types[i]));
				outer_proj->output_names.push_back(visible_names[i]);
			}
			outer_proj->children.push_back(std::move(plan));
			plan = std::move(outer_proj);
		}
	}

	for (auto it = local_ctes.rbegin(); it != local_ctes.rend(); ++it)
	{
		(*it)->children.push_back(std::move(plan));
		plan = std::move(*it);
	}

	if (parent_ == nullptr && PlanContainsUnloweredSubquery(plan.get()))
		throw yaap::UnsupportedQueryException("Unsupported unlowered subquery expression in bound plan");

	return plan;
}

}  // namespace yaap::postgres
