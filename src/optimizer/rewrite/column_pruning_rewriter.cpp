#include "optimizer/rewrite/column_pruning_rewriter.hpp"

#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

template <class T>
void
CollectExpressionListBindings(const std::vector<std::unique_ptr<T>> &expressions,
							  std::set<BindingKey> &out)
{
	for (const auto &expression : expressions)
		CollectExpressionBindings(expression.get(), out);
}

void
CollectOrderBindings(const std::vector<OrderByNode> &orders, std::set<BindingKey> &out)
{
	for (const auto &order : orders)
		CollectExpressionBindings(order.expression.get(), out);
}

bool
ContainsBinding(const std::set<BindingKey> &required, const ColumnBinding &binding)
{
	return required.find(ToBindingKey(binding)) != required.end();
}

std::set<size_t>
OutputTablesOf(const LogicalOperator *op)
{
	std::set<size_t> tables;
	CollectOutputTables(op, tables);
	return tables;
}

void
AddBindingsForTables(const std::set<BindingKey> &required,
					 const std::set<size_t> &tables,
					 std::set<BindingKey> &out)
{
	for (const auto &entry : required)
	{
		if (tables.find(entry.first) != tables.end())
			out.insert(entry);
	}
}

bool
SubtreeHasExternalDelimGet(const LogicalOperator *op, const std::set<size_t> &local_left_tables)
{
	if (!op)
		return false;
	if (op->type == LogicalOperatorType::LOGICAL_DELIM_GET)
	{
		const auto *dg = static_cast<const LogicalDelimGet *>(op);
		if (dg->outer_bindings.empty())
			return true;
		for (const auto &b : dg->outer_bindings)
		{
			if (local_left_tables.find(b.table_index.index) == local_left_tables.end())
				return true;
		}
		return false;
	}
	for (const auto &ch : op->children)
	{
		if (SubtreeHasExternalDelimGet(ch.get(), local_left_tables))
			return true;
	}
	return false;
}

bool
ExprMayFoldToConstFalse(const Expression *e)
{
	if (!e)
		return false;
	if (IsConstFalseOrNullFilterExpr(e) || IsExpressionStaticallyFalse(e))
		return true;
	if (e->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(e);
		if (conj->conjunction_kind == ConjunctionKind::AND)
		{
			for (const auto &ch : conj->children)
			{
				if (ExprMayFoldToConstFalse(ch.get()))
					return true;
			}
		}
		else if (conj->conjunction_kind == ConjunctionKind::OR && !conj->children.empty())
		{
			for (const auto &ch : conj->children)
			{
				if (!ExprMayFoldToConstFalse(ch.get()))
					return false;
			}
			return true;
		}
		return false;
	}
	if (e->type == ExpressionType::BOUND_FUNCTION)
	{
		const auto *fn = static_cast<const BoundFunctionExpression *>(e);
		if (fn->children.size() == 2 && fn->children[0] && fn->children[1] &&
			fn->children[0]->type == ExpressionType::BOUND_CONSTANT &&
			fn->children[1]->type == ExpressionType::BOUND_CONSTANT)
		{
			return true;
		}
	}
	return false;
}

bool
ChildNeedsWindowPullupBarrier(const LogicalOperator *sub)
{
	if (!sub)
		return false;
	switch (sub->type)
	{
		case LogicalOperatorType::LOGICAL_DUMMY:
			return false;
		case LogicalOperatorType::LOGICAL_VALUES:
			return static_cast<const LogicalValues *>(sub)->rows.empty();
		case LogicalOperatorType::LOGICAL_LIMIT:
		case LogicalOperatorType::LOGICAL_WINDOW:
		case LogicalOperatorType::LOGICAL_DISTINCT:
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
			return false;
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_GET: {
			const auto &exprs = (sub->type == LogicalOperatorType::LOGICAL_FILTER)
									? static_cast<const LogicalFilter *>(sub)->expressions
									: static_cast<const LogicalGet *>(sub)->filters;
			if (HasContradictoryConjuncts(exprs))
				return true;
			for (const auto &e : exprs)
			{
				if (ExprMayFoldToConstFalse(e.get()))
					return true;
			}
			if (sub->type == LogicalOperatorType::LOGICAL_GET)
				return false;
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto *j = static_cast<const LogicalComparisonJoin *>(sub);
			if (j->children.size() != 2)
				return false;
			if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
				j->join_type == JOIN_MARK || j->join_type == JOIN_SINGLE)
			{
				return ChildNeedsWindowPullupBarrier(j->children[0].get());
			}
			if (j->join_type == JOIN_RIGHT)
				return ChildNeedsWindowPullupBarrier(j->children[1].get());
			if (j->join_type == JOIN_FULL)
			{
				return ChildNeedsWindowPullupBarrier(j->children[0].get()) &&
					   ChildNeedsWindowPullupBarrier(j->children[1].get());
			}
			break;
		}
		default:
			break;
	}
	for (const auto &ch : sub->children)
	{
		if (ChildNeedsWindowPullupBarrier(ch.get()))
			return true;
	}
	return false;
}

bool
SubtreeHasBaseRelationForDummyPullup(const LogicalOperator *sub)
{
	if (!sub)
		return false;
	switch (sub->type)
	{
		case LogicalOperatorType::LOGICAL_GET:
		case LogicalOperatorType::LOGICAL_CTE_REF:
		case LogicalOperatorType::LOGICAL_DELIM_GET:
			return true;
		case LogicalOperatorType::LOGICAL_DUMMY:
			return false;
		case LogicalOperatorType::LOGICAL_VALUES:
			/* PostgreSQL pull_up_subqueries pulls up 1-row VALUES into an empty
			 * jointree (Result without IS_DUMMY_REL), whereas >= 2-row VALUES
			 * remains an RTE_VALUES base relation in query_planner. */
			return static_cast<const LogicalValues *>(sub)->rows.size() >= 2;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			if (static_cast<const LogicalProjection *>(sub)->is_onetime_gate)
				return false;
			return !sub->children.empty() &&
				   SubtreeHasBaseRelationForDummyPullup(sub->children[0].get());
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			return !sub->children.empty() &&
				   SubtreeHasBaseRelationForDummyPullup(sub->children[0].get());
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			return sub->children.size() == 2 &&
				   (SubtreeHasBaseRelationForDummyPullup(sub->children[0].get()) ||
					SubtreeHasBaseRelationForDummyPullup(sub->children[1].get()));
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto *j = static_cast<const LogicalComparisonJoin *>(sub);
			if (j->children.size() != 2)
				return false;
			if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
				j->join_type == JOIN_MARK || j->join_type == JOIN_SINGLE)
			{
				return SubtreeHasBaseRelationForDummyPullup(j->children[0].get());
			}
			if (j->join_type == JOIN_RIGHT)
				return SubtreeHasBaseRelationForDummyPullup(j->children[1].get());
			return SubtreeHasBaseRelationForDummyPullup(j->children[0].get()) ||
				   SubtreeHasBaseRelationForDummyPullup(j->children[1].get());
		}
		default:
			return false;
	}
}

void
PruneRequiredColumns(std::unique_ptr<LogicalOperator> &op_ptr,
					 const std::set<BindingKey> &required,
					 bool all_outputs_required,
					 bool allow_unsafe_single_prune,
					 bool under_local_order = false)
{
	if (!op_ptr)
		return;
	LogicalOperator &op = *op_ptr;
	switch (op.type)
	{
		case LogicalOperatorType::LOGICAL_GET: {
			auto &get = static_cast<LogicalGet &>(op);
			if (all_outputs_required)
			{
				const size_t ncols = std::max(get.output_types.size(), get.output_names.size());
				get.projected_columns.clear();
				get.projected_columns.reserve(ncols);
				for (size_t column_idx = 0; column_idx < ncols; ++column_idx)
					get.projected_columns.push_back(ProjectionIndex{column_idx});
				return;
			}

			std::set<size_t> selected;
			for (const auto &entry : required)
			{
				if (entry.first == get.table_index.index)
					selected.insert(entry.second);
			}
			for (const auto &filter : get.filters)
			{
				std::set<BindingKey> filter_refs;
				CollectExpressionBindings(filter.get(), filter_refs);
				for (const auto &entry : filter_refs)
				{
					if (entry.first == get.table_index.index)
						selected.insert(entry.second);
				}
			}

			if (selected.empty())
				selected.insert(0);

			get.projected_columns.clear();
			get.projected_columns.reserve(selected.size());
			for (size_t column_idx : selected)
				get.projected_columns.push_back(ProjectionIndex{column_idx});
			return;
		}
		case LogicalOperatorType::LOGICAL_DUMMY:
			return;
		case LogicalOperatorType::LOGICAL_VALUES: {
			auto &values = static_cast<LogicalValues &>(op);
			if (all_outputs_required || values.output_types.empty())
			{
				values.projected_columns.clear();
				return;
			}
			std::set<size_t> selected;
			for (const auto &entry : required)
			{
				if (entry.first == values.table_index.index &&
					entry.second < values.output_types.size())
				{
					selected.insert(entry.second);
				}
			}
			if (selected.empty())
				selected.insert(0);
			values.projected_columns.clear();
			values.projected_columns.reserve(selected.size());
			for (size_t column_idx : selected)
				values.projected_columns.push_back(ProjectionIndex{column_idx});
			return;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			if (op.children.empty())
				return;
			std::set<BindingKey> child_required = required;
			CollectExpressionListBindings(
				static_cast<LogicalFilter &>(op).expressions, child_required);
			PruneRequiredColumns(op.children[0],
								 child_required,
								 all_outputs_required,
								 allow_unsafe_single_prune,
								 under_local_order);
			return;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			if (op.children.empty())
				return;
			auto &projection = static_cast<LogicalProjection &>(op);
			std::set<BindingKey> child_required;
			const std::set<size_t> child_tables = OutputTablesOf(op.children[0].get());
			AddBindingsForTables(required, child_tables, child_required);
			for (size_t idx = 0; idx < projection.expressions.size(); ++idx)
			{
				ColumnBinding output_binding{projection.table_index, ProjectionIndex{idx}};
				if (all_outputs_required || ContainsBinding(required, output_binding))
				{
					CollectExpressionBindings(projection.expressions[idx].get(), child_required);
				}
				else if (projection.expressions[idx] &&
						 projection.expressions[idx]->type != ExpressionType::BOUND_CONSTANT &&
						 projection.expressions[idx]->return_type.IsValid())
				{
					if (projection.preserve_throwing_expressions &&
						(projection.pinned_expression_indices.count(idx) > 0 ||
						 !IsGuaranteedNonThrowingOptimizerExpr(projection.expressions[idx].get()) ||
						 ProjectionExprRefsThrowingWindow(
							 projection.expressions[idx].get(), projection.children[0].get())))
					{
						CollectExpressionBindings(projection.expressions[idx].get(), child_required);
					}
					else
					{
						projection.expressions[idx] = std::make_unique<BoundConstantExpression>(
							core::Value::Null(projection.expressions[idx]->return_type));
					}
				}
			}
			PruneRequiredColumns(
				op.children[0], child_required, false, allow_unsafe_single_prune, under_local_order);
			return;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			if (op.children.empty())
				return;
			auto &aggregate = static_cast<LogicalAggregate &>(op);
			std::set<BindingKey> child_required;
			CollectExpressionListBindings(aggregate.groups, child_required);
			CollectExpressionListBindings(aggregate.expressions, child_required);
			PruneRequiredColumns(
				op.children[0], child_required, false, allow_unsafe_single_prune);
			return;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN:
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
			if (op.children.size() != 2)
				return;

			std::set<BindingKey> left_required;
			std::set<BindingKey> right_required;
			const std::set<size_t> left_tables = OutputTablesOf(op.children[0].get());
			const std::set<size_t> right_tables = OutputTablesOf(op.children[1].get());

			if (all_outputs_required)
			{
				PruneRequiredColumns(
					op.children[0], left_required, true, allow_unsafe_single_prune);
				PruneRequiredColumns(
					op.children[1], right_required, true, allow_unsafe_single_prune);
				return;
			}

			AddBindingsForTables(required, left_tables, left_required);
			bool right_outputs_exposed = true;
			if (op.type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
			{
				const auto &join_meta = static_cast<const LogicalComparisonJoin &>(op);
				if (join_meta.join_type == JOIN_SEMI ||
					join_meta.join_type == JOIN_ANTI ||
					join_meta.join_type == JOIN_MARK)
				{
					right_outputs_exposed = false;
				}
			}
			if (right_outputs_exposed)
				AddBindingsForTables(required, right_tables, right_required);

			if (op.type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
			{
				auto &join = static_cast<LogicalComparisonJoin &>(op);
				if (join.join_type == JOIN_SINGLE && !join.has_mark_index && right_required.empty())
				{
					const bool is_delim = (op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN);
					const std::set<size_t> owned_outer =
						is_delim ? left_tables : std::set<size_t>{};
					if (!SubtreeHasExternalDelimGet(op.children[1].get(), owned_outer) &&
						(allow_unsafe_single_prune ||
						 (IsSubplanProvablyAtMostOneRow(op.children[1].get()) &&
						  IsSubplanGuaranteedNonThrowing(op.children[1].get(),
														 /*allow_single_join_if_at_most_one=*/false,
														 /*allow_setop_and_cte=*/true))))
					{
						auto kept_left = std::move(op.children[0]);
						op_ptr = std::move(kept_left);
						PruneRequiredColumns(op_ptr,
											 left_required,
											 false,
											 allow_unsafe_single_prune,
											 under_local_order);
						return;
					}
					/*
					 * Surviving unreferenced JOIN_SINGLE must retain its scalar output
					 * expression so any side-effect/error inside the scalar subquery's
					 * SELECT list still executes.
					 */
					for (LogicalOperator *cur = op.children[1].get(); cur != nullptr;)
					{
						if (cur->type == LogicalOperatorType::LOGICAL_PROJECTION)
						{
							static_cast<LogicalProjection *>(cur)->preserve_throwing_expressions =
								true;
							break;
						}
						if ((cur->type == LogicalOperatorType::LOGICAL_LIMIT ||
							 cur->type == LogicalOperatorType::LOGICAL_ORDER ||
							 cur->type == LogicalOperatorType::LOGICAL_FILTER) &&
							cur->children.size() == 1)
						{
							cur = cur->children[0].get();
							continue;
						}
						break;
					}
				}
			}

			if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
				op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
				op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
			{
				auto &join = static_cast<LogicalComparisonJoin &>(op);
				std::set<BindingKey> cond_bindings;
				CollectExpressionListBindings(join.conditions, cond_bindings);
				AddBindingsForTables(cond_bindings, left_tables, left_required);
				AddBindingsForTables(cond_bindings, right_tables, right_required);
				if ((op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
					 op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
					!join.dependent)
				{
					auto &dependent = static_cast<LogicalDependentJoin &>(op);
					for (const auto &binding : dependent.correlated_columns)
						left_required.insert(ToBindingKey(binding));
				}
			}

			const bool is_single_join =
				(op.type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
				 static_cast<const LogicalComparisonJoin &>(op).join_type == JOIN_SINGLE);
			const bool preserve_single_rhs_outputs = is_single_join && right_required.empty();
			PruneRequiredColumns(op.children[1],
								 right_required,
								 preserve_single_rhs_outputs,
								 allow_unsafe_single_prune,
								 false);
			{
				std::set<BindingKey> surviving_right_refs;
				CollectSubtreeBindings(op.children[1].get(), surviving_right_refs);
				AddBindingsForTables(surviving_right_refs, left_tables, left_required);
				if (op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
					static_cast<LogicalComparisonJoin &>(op).dependent)
				{
					auto &dependent = static_cast<LogicalDependentJoin &>(op);
					dependent.correlated_columns.erase(
						std::remove_if(dependent.correlated_columns.begin(),
									   dependent.correlated_columns.end(),
									   [&](const ColumnBinding &b) {
										   return left_tables.count(b.table_index.index) > 0 &&
												  !ContainsBinding(surviving_right_refs, b);
									   }),
						dependent.correlated_columns.end());
				}
			}
			PruneRequiredColumns(op.children[0],
								 left_required,
								 false,
								 allow_unsafe_single_prune,
								 is_single_join ? under_local_order : false);
			return;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			if (op.children.empty())
				return;
			std::set<BindingKey> child_required = required;
			CollectOrderBindings(static_cast<LogicalOrder &>(op).orders, child_required);
			PruneRequiredColumns(op.children[0],
								 child_required,
								 all_outputs_required,
								 allow_unsafe_single_prune,
								 true);
			return;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			if (op.children.empty())
				return;
			std::set<BindingKey> child_required = required;
			auto &distinct = static_cast<LogicalDistinct &>(op);
			CollectExpressionListBindings(distinct.expressions, child_required);
			PruneRequiredColumns(op.children[0],
								 child_required,
								 all_outputs_required || distinct.expressions.empty(),
								 allow_unsafe_single_prune,
								 false);
			return;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			if (op.children.empty())
				return;
			auto &window = static_cast<LogicalWindow &>(op);
			if (!all_outputs_required && op.children[0])
			{
				bool any_win_output_used = false;
				for (size_t i = 0; i < window.window_exprs.size(); ++i)
				{
					if (ContainsBinding(required,
										ColumnBinding{window.table_index, ProjectionIndex{i}}))
					{
						any_win_output_used = true;
						break;
					}
				}
				const bool can_bypass_pullup_barrier =
					allow_unsafe_single_prune &&
					!under_local_order &&
					SubtreeHasBaseRelationForDummyPullup(op.children[0].get());
				if (!any_win_output_used &&
					(can_bypass_pullup_barrier ||
					 !ChildNeedsWindowPullupBarrier(op.children[0].get())))
				{
					bool safe_to_drop = !WindowClausesMayThrow(window);
					for (const auto &we : window.window_exprs)
					{
						if (!safe_to_drop)
							break;
						if (WindowExprMayThrow(we))
						{
							safe_to_drop = false;
							break;
						}
					}
					if (safe_to_drop || allow_unsafe_single_prune)
					{
						auto kept_child = std::move(op.children[0]);
						op_ptr = std::move(kept_child);
						PruneRequiredColumns(op_ptr,
											 required,
											 false,
											 allow_unsafe_single_prune,
											 under_local_order);
						return;
					}
				}
			}
			std::set<BindingKey> child_required;
			const std::set<size_t> child_tables = OutputTablesOf(op.children[0].get());
			AddBindingsForTables(required, child_tables, child_required);
			CollectExpressionListBindings(window.partitions, child_required);
			CollectOrderBindings(window.orders, child_required);
			for (const auto &wexpr : window.window_exprs)
			{
				CollectExpressionListBindings(wexpr.args, child_required);
				CollectExpressionBindings(wexpr.filter_expr.get(), child_required);
			}
			PruneRequiredColumns(op.children[0],
								 child_required,
								 all_outputs_required,
								 allow_unsafe_single_prune,
								 false);
			return;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			if (op.children.empty())
				return;
			std::set<BindingKey> child_required = required;
			auto &limit = static_cast<LogicalLimit &>(op);
			CollectExpressionBindings(limit.limit_count.get(), child_required);
			CollectExpressionBindings(limit.limit_offset.get(), child_required);
			PruneRequiredColumns(op.children[0],
								 child_required,
								 all_outputs_required,
								 allow_unsafe_single_prune,
								 under_local_order);
			return;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
			if (op.children.empty())
				return;
			std::set<BindingKey> child_required = required;
			CollectExpressionBindings(
				static_cast<LogicalExpandRows &>(op).repeat_count.get(), child_required);
			PruneRequiredColumns(op.children[0],
								 child_required,
								 all_outputs_required,
								 allow_unsafe_single_prune,
								 under_local_order);
			return;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
			auto &cte = static_cast<LogicalMaterializedCTE &>(op);
			if (op.children.size() != 2 || !op.children[0] || !op.children[1])
				return;
			std::set<BindingKey> producer_required;
			for (const auto &b : cte.output_bindings)
				producer_required.insert(ToBindingKey(b));
			PruneRequiredColumns(op.children[0],
								 producer_required,
								 producer_required.empty(),
								 allow_unsafe_single_prune,
								 false);
			PruneRequiredColumns(op.children[1],
								 required,
								 all_outputs_required,
								 allow_unsafe_single_prune,
								 under_local_order);
			return;
		}
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
			auto &rec = static_cast<LogicalRecursiveCTE &>(op);
			if (op.children.size() != 3 || !op.children[0] || !op.children[1] || !op.children[2])
				return;
			std::set<BindingKey> base_required;
			for (const auto &b : rec.output_bindings)
				base_required.insert(ToBindingKey(b));
			std::set<BindingKey> rec_required;
			for (const auto &b : rec.recursive_output_bindings)
				rec_required.insert(ToBindingKey(b));
			PruneRequiredColumns(op.children[0],
								 base_required,
								 base_required.empty(),
								 allow_unsafe_single_prune,
								 false);
			PruneRequiredColumns(op.children[1],
								 rec_required,
								 rec_required.empty(),
								 allow_unsafe_single_prune,
								 false);
			PruneRequiredColumns(op.children[2],
								 required,
								 all_outputs_required,
								 allow_unsafe_single_prune,
								 under_local_order);
			return;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
			for (auto &child : op.children)
			{
				if (child)
					PruneRequiredColumns(child, {}, true, allow_unsafe_single_prune);
			}
			return;
		case LogicalOperatorType::LOGICAL_DELIM_GET:
			return;
		default:
			for (auto &child : op.children)
			{
				if (child)
					PruneRequiredColumns(child, {}, true, allow_unsafe_single_prune);
			}
			return;
	}
}

void
CompactDeadProjectionColumns(LogicalOperator *op,
							 bool positional_outputs,
							 const std::set<BindingKey> &all_refs,
							 std::map<BindingKey, ColumnBinding> &remapped)
{
	if (!op)
		return;
	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			auto *proj = static_cast<LogicalProjection *>(op);
			if (!positional_outputs && proj->expressions.size() > 1)
			{
				const size_t n = proj->expressions.size();
				std::vector<size_t> kept_indices;
				kept_indices.reserve(n);
				for (size_t idx = 0; idx < n; ++idx)
				{
					const bool is_ref = all_refs.count({proj->table_index.index, idx}) > 0;
					const bool must_preserve =
						proj->preserve_throwing_expressions &&
						(proj->pinned_expression_indices.count(idx) > 0 ||
						 !IsGuaranteedNonThrowingOptimizerExpr(proj->expressions[idx].get()) ||
						 ProjectionExprRefsThrowingWindow(
							 proj->expressions[idx].get(),
							 proj->children.empty() ? nullptr : proj->children[0].get()));
					if (is_ref || must_preserve)
						kept_indices.push_back(idx);
				}
				if (kept_indices.empty())
				{
					kept_indices.push_back(0);
					proj->expressions[0] = std::make_unique<BoundConstantExpression>(
						core::Value::Null(core::LogicalType::Integer()));
					if (!proj->output_semantic_keys.empty())
						proj->output_semantic_keys[0].clear();
				}
				if (kept_indices.size() < n)
				{
					const bool sync_names = (proj->output_names.size() == n);
					const bool sync_keys = (proj->output_semantic_keys.size() == n);
					std::vector<std::unique_ptr<Expression>> new_exprs;
					std::vector<std::string> new_names;
					std::vector<std::string> new_keys;
					std::set<size_t> new_pinned;
					new_exprs.reserve(kept_indices.size());
					if (sync_names)
						new_names.reserve(kept_indices.size());
					if (sync_keys)
						new_keys.reserve(kept_indices.size());

					for (size_t new_idx = 0; new_idx < kept_indices.size(); ++new_idx)
					{
						const size_t old_idx = kept_indices[new_idx];
						new_exprs.push_back(std::move(proj->expressions[old_idx]));
						if (sync_names)
							new_names.push_back(std::move(proj->output_names[old_idx]));
						if (sync_keys)
							new_keys.push_back(std::move(proj->output_semantic_keys[old_idx]));
						if (proj->pinned_expression_indices.count(old_idx) > 0)
							new_pinned.insert(new_idx);
						if (new_idx != old_idx)
						{
							remapped[{proj->table_index.index, old_idx}] =
								ColumnBinding{proj->table_index, ProjectionIndex{new_idx}};
						}
					}
					proj->expressions = std::move(new_exprs);
					if (sync_names)
						proj->output_names = std::move(new_names);
					if (sync_keys)
						proj->output_semantic_keys = std::move(new_keys);
					proj->pinned_expression_indices = std::move(new_pinned);
				}
			}
			for (auto &ch : op->children)
				CompactDeadProjectionColumns(ch.get(), false, all_refs, remapped);
			return;
		}
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_LIMIT:
		case LogicalOperatorType::LOGICAL_WINDOW:
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			for (auto &ch : op->children)
				CompactDeadProjectionColumns(ch.get(), positional_outputs, all_refs, remapped);
			return;
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			const bool child_pos =
				positional_outputs ||
				static_cast<const LogicalDistinct *>(op)->expressions.empty();
			for (auto &ch : op->children)
				CompactDeadProjectionColumns(ch.get(), child_pos, all_refs, remapped);
			return;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
			for (auto &ch : op->children)
				CompactDeadProjectionColumns(ch.get(), false, all_refs, remapped);
			return;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto *j = static_cast<const LogicalComparisonJoin *>(op);
			const bool right_hidden =
				(j->join_type == JOIN_SEMI || j->join_type == JOIN_ANTI || j->join_type == JOIN_MARK);
			for (size_t c = 0; c < op->children.size(); ++c)
			{
				const bool child_pos = (c == 1 && right_hidden) ? false : positional_outputs;
				CompactDeadProjectionColumns(op->children[c].get(), child_pos, all_refs, remapped);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			for (size_t c = 0; c < op->children.size(); ++c)
			{
				const bool child_pos = (c == 0) ? false : positional_outputs;
				CompactDeadProjectionColumns(op->children[c].get(), child_pos, all_refs, remapped);
			}
			return;
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			for (size_t c = 0; c < op->children.size(); ++c)
			{
				const bool child_pos = (c < 2) ? true : positional_outputs;
				CompactDeadProjectionColumns(op->children[c].get(), child_pos, all_refs, remapped);
			}
			return;
		default:
			for (auto &ch : op->children)
				CompactDeadProjectionColumns(ch.get(), true, all_refs, remapped);
			return;
	}
}

}  // namespace

std::unique_ptr<LogicalOperator>
PruneUnusedColumnsInPlan(std::unique_ptr<LogicalOperator> plan, bool allow_unsafe_single_prune)
{
	if (!plan)
		return nullptr;
	PruneRequiredColumns(plan, {}, true, allow_unsafe_single_prune);
	std::set<BindingKey> all_refs;
	CollectSubtreeBindings(plan.get(), all_refs);
	std::map<BindingKey, ColumnBinding> remapped;
	CompactDeadProjectionColumns(plan.get(), /*positional_outputs=*/true, all_refs, remapped);
	if (!remapped.empty())
		RemapPlanColumnBindings(plan.get(), remapped);
	return plan;
}

}  // namespace yaap
