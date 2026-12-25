#include "postgres/binding/query_binder_internal.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "postgres/catalog/pg_stats_provider.hpp"

extern "C" bool contain_agg_clause(::Node *clause);

namespace yaap::postgres {

using namespace binder_detail;

namespace {

bool
SubtreeContainsVarsAboveLevel(::Node *node, int sublevels_up)
{
	if (node == nullptr)
		return false;
	if (IsA(node, Var))
		return static_cast<int>(reinterpret_cast<const ::Var *>(node)->varlevelsup) > sublevels_up;
	if (IsA(node, Query))
	{
		int next_level = sublevels_up + 1;
		return query_tree_walker(
			reinterpret_cast<::Query *>(node),
			+[](::Node *n, void *ctx) -> bool {
				return SubtreeContainsVarsAboveLevel(n, *static_cast<const int *>(ctx));
			},
			&next_level,
			0);
	}
	return expression_tree_walker(
		node,
		+[](::Node *n, void *ctx) -> bool {
			return SubtreeContainsVarsAboveLevel(n, *static_cast<const int *>(ctx));
		},
		&sublevels_up);
}

bool
HavingClauseBlocksWhereTransfer(::Node *node, ::Query *query)
{
	if (node == nullptr)
		return false;
	if (IsA(node, WindowFunc))
		return true;
	if (IsA(node, Var) && query != nullptr)
	{
		const auto *var = reinterpret_cast<const ::Var *>(node);
		if (var->varlevelsup == 0 && var->varno > 0 &&
			var->varno <= list_length(query->rtable))
		{
			auto *rte = static_cast<::RangeTblEntry *>(list_nth(query->rtable, var->varno - 1));
			if (::Node *gexpr = pg_yaap_compat_rte_group_expr(rte, var->varattno))
			{
				const bool has_agg_or_volatile = InvokePgKernelCall([gexpr]() {
					return contain_agg_clause(gexpr) || contain_volatile_functions(gexpr);
				});
				if (has_agg_or_volatile ||
					HavingClauseBlocksWhereTransfer(gexpr, query))
					return true;
			}
		}
	}
	if (IsA(node, SubLink))
	{
		auto *sl = reinterpret_cast<::SubLink *>(node);
		/* Mirror PostgreSQL planner.c: only uncorrelated EXPR/MULTIEXPR/ARRAY/EXISTS
		 * SubLinks become InitPlan Params (where contain_subplans() is false and
		 * HAVING clauses move to WHERE); correlated SubLinks and ANY/ALL/ROWCOMPARE
		 * remain SubPlans in HAVING. */
		if (sl->subLinkType != EXPR_SUBLINK &&
			sl->subLinkType != MULTIEXPR_SUBLINK &&
			sl->subLinkType != ARRAY_SUBLINK &&
			sl->subLinkType != EXISTS_SUBLINK)
			return true;
		if (sl->subselect == nullptr || SubtreeContainsVarsAboveLevel(sl->subselect, -1))
			return true;
		return HavingClauseBlocksWhereTransfer(sl->testexpr, query);
	}
	return expression_tree_walker(
		node,
		+[](::Node *n, void *ctx) -> bool {
			return HavingClauseBlocksWhereTransfer(n, static_cast<::Query *>(ctx));
		},
		query);
}

void
FlattenPgAndConjuncts(::Node *qual, std::vector<::Node *> &out)
{
	if (qual == nullptr)
		return;
	if (IsA(qual, List))
	{
		ListCell *lc = nullptr;
		foreach(lc, reinterpret_cast<::List *>(qual))
			FlattenPgAndConjuncts(static_cast<::Node *>(lfirst(lc)), out);
		return;
	}
	if (IsA(qual, BoolExpr))
	{
		auto *b = reinterpret_cast<::BoolExpr *>(qual);
		if (b->boolop == AND_EXPR)
		{
			ListCell *lc = nullptr;
			foreach(lc, b->args)
				FlattenPgAndConjuncts(static_cast<::Node *>(lfirst(lc)), out);
			return;
		}
	}
	out.push_back(qual);
}

std::vector<TargetEntry *>
CollectExtraProjJunkTargetEntries(::Query *pg_query)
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
TryResolveTargetListBinding(::Query *pg_query,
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

}  // namespace

QueryBinder::QueryBinder(TypeRegistry &type_registry,
						 QueryBinder *parent,
						 ::ParamListInfoData *bound_params)
	: type_registry_(type_registry),
	  parent_(parent),
	  bound_params_(parent != nullptr ? parent->bound_params_ : bound_params),
	  referenced_relids_(parent != nullptr ? parent->referenced_relids_ : &owned_referenced_relids_),
	  extra_func_acls_(parent != nullptr ? parent->extra_func_acls_ : &owned_extra_func_acls_),
	  uses_temp_table_(parent != nullptr ? parent->uses_temp_table_ : &owned_uses_temp_table_),
	  saw_host_adapter_(parent != nullptr ? parent->saw_host_adapter_ : &owned_saw_host_adapter_)
{
	if (parent_ != nullptr)
		active_recursive_ctes_ = parent_->active_recursive_ctes_;
}

QueryBinder
QueryBinder::MakeUncorrelatedSubBinder()
{
	QueryBinder sub(type_registry_, nullptr, bound_params_);
	sub.referenced_relids_ = referenced_relids_;
	sub.extra_func_acls_ = extra_func_acls_;
	sub.uses_temp_table_ = uses_temp_table_;
	sub.saw_host_adapter_ = saw_host_adapter_;
	sub.next_table_index_ = next_table_index_;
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
	if (relid == 0 || referenced_relids_ == nullptr)
		return;
	if (std::find(referenced_relids_->begin(), referenced_relids_->end(), relid) == referenced_relids_->end())
		referenced_relids_->push_back(relid);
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
	return yaap::TableIndex{next_table_index_++};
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
	auto outputs = CollectProducedOutputs(plan);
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



std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindProjection(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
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

		auto proj_expr = BindExpression(reinterpret_cast<::Node *>(te->expr));
		if (!proj_expr)
			throw yaap::UnsupportedQueryException("Failed to bind projection expression");
		proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr));
		const yaap::LogicalOperator *prev_input = input.get();
		if (PromoteScalarSubqueryExpression(proj_expr, input, *this))
			proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr));
		if (projection->guards.preserve_throwing_expressions && input.get() != prev_input)
		{
			bool pin_promoted = false;
			for (const yaap::LogicalOperator *cur = input.get();
				 cur != nullptr && cur != prev_input;
				 cur = !cur->children.empty() ? cur->children[0].get() : nullptr)
			{
				if (cur->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
					cur->type == yaap::LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
					cur->type == yaap::LogicalOperatorType::LOGICAL_DELIM_JOIN)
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
		auto proj_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
		if (!proj_expr)
			throw yaap::UnsupportedQueryException("Failed to bind sort-junk projection expression");
		proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr));
		if (PromoteScalarSubqueryExpression(proj_expr, input, *this))
			proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr));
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
QueryBinder::BindDistinct(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->distinctClause == nullptr)
		return input;
	if (pg_query->hasDistinctOn)
	{
		auto inner_outputs = CollectProducedOutputs(input.get());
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
				part_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
				if (!part_expr)
					throw yaap::UnsupportedQueryException("Failed to bind DISTINCT ON partition expression");
				part_expr = RewriteToProducedBinding(input.get(), std::move(part_expr));
				if (PromoteScalarSubqueryExpression(part_expr, input, *this))
					part_expr = RewriteToProducedBinding(input.get(), std::move(part_expr));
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
					order_node.expression = BindExpression(reinterpret_cast<::Node *>(tle->expr));
					if (!order_node.expression)
						throw yaap::UnsupportedQueryException("Failed to bind DISTINCT ON order expression");
					order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression));
					if (PromoteScalarSubqueryExpression(order_node.expression, input, *this))
						order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression));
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
		post_proj->output_semantic_keys.reserve(inner_outputs.size());
		for (const auto &out_col : inner_outputs)
		{
			post_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				out_col.binding, out_col.table_name, out_col.name, out_col.logical_type));
			post_proj->output_names.push_back(out_col.name);
			post_proj->output_semantic_keys.push_back(
				!out_col.raw_semantic_key.empty() ? out_col.raw_semantic_key : out_col.semantic_key);
		}
		post_proj->children.push_back(std::move(filter_op));

		auto post_outputs = CollectProducedOutputs(post_proj.get());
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

		std::unique_ptr<yaap::Expression> distinct_expr;
		if (!TryResolveTargetListBinding(pg_query, tle, input.get(), distinct_expr))
		{
			distinct_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			if (!distinct_expr)
				throw yaap::UnsupportedQueryException("Failed to bind DISTINCT expression");
			distinct_expr = RewriteToProducedBinding(input.get(), std::move(distinct_expr));
			if (PromoteScalarSubqueryExpression(distinct_expr, input, *this))
				distinct_expr = RewriteToProducedBinding(input.get(), std::move(distinct_expr));
		}
		distinct->expressions.push_back(std::move(distinct_expr));
	}

	distinct->children.push_back(std::move(input));
	return distinct;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindOrder(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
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
		if (!InvokePgKernelCall([&]() { return pg_yaap_compat_is_ordering_op_asc(tle_type, sgc->sortop, &asc); }))
			throw yaap::UnsupportedQueryException("Unsupported ORDER BY sort operator");
		order_node.ascending = asc;
		if (!TryResolveTargetListBinding(pg_query, tle, input.get(), order_node.expression))
		{
			order_node.expression = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			if (!order_node.expression)
				throw yaap::UnsupportedQueryException("Failed to bind order by expression");
			order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression));
			if (PromoteScalarSubqueryExpression(order_node.expression, input, *this))
				order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression));
		}
		order_op->orders.push_back(std::move(order_node));
	}

	order_op->children.push_back(std::move(input));
	return order_op;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindLimit(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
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
QueryBinder::BindQuery(::Query *pg_query, bool preserve_targetlist_throwing_exprs)
{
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
	} preserve_guard(preserve_targetlist_throwing_exprs_, binding_setop_leaf_, preserve_targetlist_throwing_exprs);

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
	rteperminfos_ = pg_query->rteperminfos;
	nullable_rtis_.clear();
	pulled_up_rte_consts_.clear();
	has_grouping_sets_ = (pg_query->groupingSets != NIL || pg_query->setOperations != nullptr);
	std::vector<::CommonTableExpr *> current_cte_scope;
	ListCell *cte_lc;
	foreach(cte_lc, pg_query->cteList)
		current_cte_scope.push_back(static_cast<CommonTableExpr *>(lfirst(cte_lc)));
	cte_scopes_.push_back(std::move(current_cte_scope));

	std::vector<std::unique_ptr<yaap::LogicalRecursiveCTE>> local_recursive_ctes;
	foreach(cte_lc, pg_query->cteList)
	{
		auto *cte = static_cast<CommonTableExpr *>(lfirst(cte_lc));
		if (cte != nullptr && cte->cterecursive)
		{
			if (cte->cterefcount == 0)
				continue;
			local_recursive_ctes.push_back(BindRecursiveCte(cte));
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

	std::vector<::Node *> having_where_nodes;
	std::vector<::Node *> having_keep_nodes;
	bool split_having = false;
	if (pg_query->havingQual != nullptr && pg_query->setOperations == nullptr)
	{
		split_having = true;
		std::vector<::Node *> raw_having;
		FlattenPgAndConjuncts(pg_query->havingQual, raw_having);
		const bool move_without_keep =
			(pg_query->groupClause != NIL && pg_query->groupingSets == NIL);
		for (::Node *hc : raw_having)
		{
			if (hc == nullptr)
				continue;
			const bool transferable = InvokePgKernelCall([&]() {
				if (contain_agg_clause(hc) ||
					contain_volatile_functions(hc) ||
					HavingClauseBlocksWhereTransfer(hc, pg_query))
					return false;
				if (pg_query->groupClause != NIL && pg_query->groupingSets != NIL &&
					contain_var_clause(hc))
					return false;
				return true;
			});
			if (!transferable)
			{
				having_keep_nodes.push_back(hc);
			}
			else if (move_without_keep)
			{
				having_where_nodes.push_back(hc);
			}
			else
			{
				having_where_nodes.push_back(hc);
				having_keep_nodes.push_back(hc);
			}
		}
	}

	if (pg_query->jointree->quals != nullptr || !having_where_nodes.empty())
	{
		std::vector<std::unique_ptr<yaap::Expression>> where_parts;
		if (pg_query->jointree->quals != nullptr)
		{
			auto filter_expr = BindFilterExpression(pg_query->jointree->quals);
			if (!filter_expr)
				throw yaap::UnsupportedQueryException("Failed to bind WHERE condition");
			where_parts.push_back(std::move(filter_expr));
		}
		for (::Node *hw : having_where_nodes)
		{
			auto hw_expr = BindFilterExpression(hw);
			if (!hw_expr)
				throw yaap::UnsupportedQueryException("Failed to bind transferred HAVING condition");
			where_parts.push_back(std::move(hw_expr));
		}
		std::unique_ptr<yaap::Expression> combined_where;
		if (where_parts.size() == 1)
		{
			combined_where = std::move(where_parts[0]);
		}
		else
		{
			auto conj = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::AND);
			conj->return_type = LogicalType::Boolean();
			conj->children = std::move(where_parts);
			combined_where = std::move(conj);
		}
		plan = BindFilterWithSubqueries(*this, std::move(plan), std::move(combined_where), /*allow_onetime_gate=*/true);
	}

	plan = BindAggregate(pg_query, std::move(plan));
	if (!split_having)
	{
		plan = BindHaving(pg_query, std::move(plan));
	}
	else if (!having_keep_nodes.empty())
	{
		std::unique_ptr<yaap::Expression> rem_having;
		if (having_keep_nodes.size() == 1)
		{
			rem_having = BindFilterExpression(having_keep_nodes[0]);
			if (!rem_having)
				throw yaap::UnsupportedQueryException("Failed to bind HAVING condition");
		}
		else
		{
			auto conj = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::AND);
			conj->return_type = LogicalType::Boolean();
			for (::Node *hk : having_keep_nodes)
			{
				auto hk_expr = BindFilterExpression(hk);
				if (!hk_expr)
					throw yaap::UnsupportedQueryException("Failed to bind HAVING condition");
				conj->children.push_back(std::move(hk_expr));
			}
			rem_having = std::move(conj);
		}
		rem_having = RewriteToProducedBinding(plan.get(), std::move(rem_having));
		plan = BindFilterWithSubqueries(*this, std::move(plan), std::move(rem_having));
	}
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

	for (auto it = local_recursive_ctes.rbegin(); it != local_recursive_ctes.rend(); ++it)
	{
		(*it)->children.push_back(std::move(plan));
		plan = std::move(*it);
	}

	return plan;
}

}  // namespace yaap::postgres
