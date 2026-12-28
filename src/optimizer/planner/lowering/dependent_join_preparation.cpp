#include "optimizer/planner/lowering/dependent_join_preparation.hpp"

#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/planner/decorrelation/decorrelate_internal.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/rewrite/semi_join_simplification.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace yaap {

namespace {

void
HoistOuterOnlyFiltersFromSpine(LogicalOperator *op,
							   const std::set<size_t> &exposed_left_tables,
							   std::vector<std::unique_ptr<Expression>> &hoisted,
							   bool allow_top_throwing = false,
							   bool saw_throwing_above = false)
{
	if (!op || exposed_left_tables.empty()) {
		return;
	}
	if (allow_top_throwing && IsSubtreeStaticallyEmpty(op)) {
		allow_top_throwing = false;
	}
	auto extract_from_list = [&](std::vector<std::unique_ptr<Expression>> &exprs,
								 bool allow_throwing_here) {
		SplitConjunctionList(exprs);
		std::vector<std::unique_ptr<Expression>> kept;
		kept.reserve(exprs.size());
		for (auto &e : exprs) {
			if (e &&
				ExpressionReferencesAnyAllowedTable(e.get(), exposed_left_tables) &&
				ExpressionReferencesOnlyAllowedTables(e.get(), exposed_left_tables) &&
				(allow_throwing_here || IsGuaranteedNonThrowingOptimizerExpr(e.get()))) {
				hoisted.push_back(std::move(e));
			} else {
				kept.push_back(std::move(e));
			}
		}
		if (kept.empty() && op->type == LogicalOperatorType::LOGICAL_FILTER) {
			kept.push_back(std::make_unique<BoundConstantExpression>(core::Value::Boolean(true)));
		}
		exprs = std::move(kept);
	};

	switch (op->type) {
		case LogicalOperatorType::LOGICAL_FILTER: {
			auto &exprs = static_cast<LogicalFilter *>(op)->expressions;
			std::vector<std::unique_ptr<Expression>> local_hoisted;
			SplitConjunctionList(exprs);
			if (allow_top_throwing && op->children.size() == 1 && op->children[0] &&
				(op->children[0]->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
				 op->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
				 op->children[0]->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)) {
				const auto *mj = static_cast<const LogicalComparisonJoin *>(op->children[0].get());
				if (mj->join_type == JOIN_MARK && mj->mark_index.has_value() && !mj->invert_result &&
					mj->children.size() == 2 &&
					IsSubtreeStaticallyEmpty(mj->children[1].get(), false)) {
					for (const auto &e : exprs) {
						if (e && e->type == ExpressionType::BOUND_COLUMN_REF &&
							static_cast<const BoundColumnRefExpression *>(e.get())
									->binding.table_index.index == mj->mark_index->index) {
							allow_top_throwing = false;
							break;
						}
					}
				}
			}
			std::vector<std::unique_ptr<Expression>> kept;
			kept.reserve(exprs.size());
			for (auto &e : exprs) {
				if (e &&
					ExpressionReferencesAnyAllowedTable(e.get(), exposed_left_tables) &&
					ExpressionReferencesOnlyAllowedTables(e.get(), exposed_left_tables) &&
					(allow_top_throwing || IsGuaranteedNonThrowingOptimizerExpr(e.get()))) {
					local_hoisted.push_back(std::move(e));
				} else {
					kept.push_back(std::move(e));
				}
			}
			if (kept.empty()) {
				kept.push_back(
					std::make_unique<BoundConstantExpression>(core::Value::Boolean(true)));
			}
			exprs = std::move(kept);

			bool local_has_throwing = false;
			for (const auto &lh : local_hoisted) {
				if (lh && !IsGuaranteedNonThrowingOptimizerExpr(lh.get())) {
					local_has_throwing = true;
					break;
				}
			}
			bool has_remaining_filter = false;
			bool has_remaining_throwing = false;
			for (const auto &rem : exprs) {
				if (!rem || rem->type != ExpressionType::BOUND_CONSTANT) {
					has_remaining_filter = true;
				}
				if (rem && !IsGuaranteedNonThrowingOptimizerExpr(rem.get())) {
					has_remaining_throwing = true;
				}
			}
			if (!has_remaining_throwing && op->children.size() == 1) {
				HoistOuterOnlyFiltersFromSpine(op->children[0].get(),
											   exposed_left_tables,
											   hoisted,
											   allow_top_throwing && !has_remaining_filter,
											   saw_throwing_above || local_has_throwing);
			}
			for (auto &lh : local_hoisted) {
				hoisted.push_back(std::move(lh));
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_GET:
			extract_from_list(static_cast<LogicalGet *>(op)->filters, false);
			return;
		case LogicalOperatorType::LOGICAL_PROJECTION:
		case LogicalOperatorType::LOGICAL_ORDER:
			if (op->children.size() == 1) {
				HoistOuterOnlyFiltersFromSpine(op->children[0].get(),
											   exposed_left_tables,
											   hoisted,
											   allow_top_throwing,
											   saw_throwing_above);
			}
			return;
		case LogicalOperatorType::LOGICAL_DISTINCT:
			if (!saw_throwing_above && op->children.size() == 1) {
				HoistOuterOnlyFiltersFromSpine(op->children[0].get(),
											   exposed_left_tables,
											   hoisted,
											   allow_top_throwing,
											   saw_throwing_above);
			}
			return;
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(op);
			/*
			 * Do not hoist inner filters across a LIMIT pull-up barrier when a
			 * potentially-throwing filter already sits above this LIMIT,
			 * otherwise predicate ordering can reorder the inner filter ahead of
			 * the outer throwing expression.
			 */
			if (!saw_throwing_above && !lim->limit_with_ties && op->children.size() == 1) {
				const bool is_limit_all =
					!lim->limit_count ||
					(lim->limit_count->type == ExpressionType::BOUND_CONSTANT &&
					 static_cast<const BoundConstantExpression *>(lim->limit_count.get())->IsNull());
				int64_t cnt = -1;
				const bool is_pos_limit =
					is_limit_all ||
					(TryExtractConstNonNegInt64(lim->limit_count.get(), cnt) && cnt >= 1);
				const bool keep_top_throwing =
					allow_top_throwing &&
					IsZeroOrNullOffsetExpr(lim->limit_offset.get()) &&
					is_pos_limit &&
					!IsSubtreeStaticallyEmpty(op->children[0].get());
				HoistOuterOnlyFiltersFromSpine(op->children[0].get(),
											   exposed_left_tables,
											   hoisted,
											   keep_top_throwing,
											   saw_throwing_above);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			if (op->children.size() == 2) {
				HoistOuterOnlyFiltersFromSpine(
					op->children[0].get(), exposed_left_tables, hoisted, false, saw_throwing_above);
				HoistOuterOnlyFiltersFromSpine(
					op->children[1].get(), exposed_left_tables, hoisted, false, saw_throwing_above);
			}
			return;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			auto *j = static_cast<LogicalComparisonJoin *>(op);
			if (j->join_type == JOIN_INNER && !j->null_aware_mark && !j->null_keys_match &&
				op->children.size() == 2) {
				extract_from_list(j->conditions, false);
				bool cond_may_throw = false;
				for (const auto &c : j->conditions) {
					if (c && !IsGuaranteedNonThrowingOptimizerExpr(c.get())) {
						cond_may_throw = true;
						break;
					}
				}
				if (!cond_may_throw) {
					HoistOuterOnlyFiltersFromSpine(op->children[0].get(),
												   exposed_left_tables,
												   hoisted,
												   false,
												   saw_throwing_above);
					HoistOuterOnlyFiltersFromSpine(op->children[1].get(),
												   exposed_left_tables,
												   hoisted,
												   false,
												   saw_throwing_above);
				}
			} else if ((j->join_type == JOIN_LEFT || j->join_type == JOIN_SEMI ||
						j->join_type == JOIN_ANTI || j->join_type == JOIN_SINGLE ||
						j->join_type == JOIN_MARK) &&
					   op->children.size() == 2) {
				bool cond_may_throw = false;
				for (const auto &c : j->conditions) {
					if (c && !IsGuaranteedNonThrowingOptimizerExpr(c.get())) {
						cond_may_throw = true;
						break;
					}
				}
				const bool single_rhs_safe =
					j->join_type != JOIN_SINGLE ||
					(!j->dependent &&
					 IsSubplanProvablyAtMostOneRow(op->children[1].get()) &&
					 IsSubplanGuaranteedNonThrowing(op->children[1].get(), true));
				if (!cond_may_throw && single_rhs_safe) {
					const bool pass_top =
						allow_top_throwing &&
						j->join_type == JOIN_SINGLE &&
						j->conditions.empty();
					HoistOuterOnlyFiltersFromSpine(op->children[0].get(),
												   exposed_left_tables,
												   hoisted,
												   pass_top,
												   saw_throwing_above);
				}
			}
			return;
		}
		default:
			return;
	}
}

bool
SubtreeNonProjectionReferencesAnyTable(const LogicalOperator *op,
									   const std::set<size_t> &target_tables)
{
	if (!op || target_tables.empty())
		return false;
	auto check_list = [&](const std::vector<std::unique_ptr<Expression>> &exprs) {
		for (const auto &e : exprs) {
			if (ExpressionReferencesAnyAllowedTable(e.get(), target_tables))
				return true;
		}
		return false;
	};
	switch (op->type) {
		case LogicalOperatorType::LOGICAL_GET:
			if (check_list(static_cast<const LogicalGet *>(op)->filters))
				return true;
			break;
		case LogicalOperatorType::LOGICAL_FILTER:
			if (check_list(static_cast<const LogicalFilter *>(op)->expressions))
				return true;
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *agg = static_cast<const LogicalAggregate *>(op);
			if (check_list(agg->groups) || check_list(agg->expressions))
				return true;
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN:
			if (check_list(static_cast<const LogicalComparisonJoin *>(op)->conditions))
				return true;
			break;
		case LogicalOperatorType::LOGICAL_ORDER:
			for (const auto &o : static_cast<const LogicalOrder *>(op)->orders) {
				if (ExpressionReferencesAnyAllowedTable(o.expression.get(), target_tables))
					return true;
			}
			break;
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(op);
			if (ExpressionReferencesAnyAllowedTable(lim->limit_count.get(), target_tables) ||
				ExpressionReferencesAnyAllowedTable(lim->limit_offset.get(), target_tables)) {
				return true;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT:
			if (check_list(static_cast<const LogicalDistinct *>(op)->expressions))
				return true;
			break;
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto *win = static_cast<const LogicalWindow *>(op);
			if (check_list(win->partitions))
				return true;
			for (const auto &o : win->orders) {
				if (ExpressionReferencesAnyAllowedTable(o.expression.get(), target_tables))
					return true;
			}
			for (const auto &we : win->window_exprs) {
				if (check_list(we.args) ||
					ExpressionReferencesAnyAllowedTable(we.filter_expr.get(), target_tables)) {
					return true;
				}
			}
			break;
		}
		default:
			break;
	}
	for (const auto &ch : op->children) {
		if (SubtreeNonProjectionReferencesAnyTable(ch.get(), target_tables))
			return true;
	}
	return false;
}

bool
SubtreeAnyExpressionReferencesTables(const LogicalOperator *op,
									 const std::set<size_t> &target_tables)
{
	if (!op || target_tables.empty())
		return false;
	if (op->type == LogicalOperatorType::LOGICAL_PROJECTION) {
		for (const auto &e : static_cast<const LogicalProjection *>(op)->expressions) {
			if (ExpressionReferencesAnyAllowedTable(e.get(), target_tables))
				return true;
		}
	}
	return SubtreeNonProjectionReferencesAnyTable(op, target_tables);
}

bool
AllSingleTableRefsHoistableFromSpine(const LogicalOperator *op,
									 const std::set<size_t> &single_tables,
									 const std::set<size_t> &outer_tables,
									 bool allow_projections,
									 bool allow_top_throwing = true,
									 bool saw_throwing_above = false)
{
	if (!op || single_tables.empty())
		return true;
	if (!SubtreeAnyExpressionReferencesTables(op, single_tables))
		return true;
	if (IsSubtreeStaticallyEmpty(op))
		return false;

	std::set<size_t> allowed = outer_tables;
	allowed.insert(single_tables.begin(), single_tables.end());

	switch (op->type) {
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			if (!allow_projections) {
				for (const auto &e : static_cast<const LogicalProjection *>(op)->expressions) {
					if (ExpressionReferencesAnyAllowedTable(e.get(), single_tables))
						return false;
				}
			}
			return op->children.size() == 1 &&
				   AllSingleTableRefsHoistableFromSpine(op->children[0].get(),
														single_tables,
														outer_tables,
														allow_projections,
														allow_top_throwing,
														saw_throwing_above);
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			for (const auto &o : static_cast<const LogicalOrder *>(op)->orders) {
				if (ExpressionReferencesAnyAllowedTable(o.expression.get(), single_tables))
					return false;
			}
			return op->children.size() == 1 &&
				   AllSingleTableRefsHoistableFromSpine(op->children[0].get(),
														single_tables,
														outer_tables,
														allow_projections,
														allow_top_throwing,
														saw_throwing_above);
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			if (saw_throwing_above)
				return false;
			for (const auto &e : static_cast<const LogicalDistinct *>(op)->expressions) {
				if (ExpressionReferencesAnyAllowedTable(e.get(), single_tables))
					return false;
			}
			return op->children.size() == 1 &&
				   AllSingleTableRefsHoistableFromSpine(op->children[0].get(),
														single_tables,
														outer_tables,
														allow_projections,
														allow_top_throwing,
														saw_throwing_above);
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(op);
			if (saw_throwing_above || lim->limit_with_ties || op->children.size() != 1 ||
				ExpressionReferencesAnyAllowedTable(lim->limit_count.get(), single_tables) ||
				ExpressionReferencesAnyAllowedTable(lim->limit_offset.get(), single_tables)) {
				return false;
			}
			const bool is_limit_all =
				!lim->limit_count ||
				(lim->limit_count->type == ExpressionType::BOUND_CONSTANT &&
				 static_cast<const BoundConstantExpression *>(lim->limit_count.get())->IsNull());
			int64_t cnt = -1;
			const bool is_pos_limit =
				is_limit_all ||
				(TryExtractConstNonNegInt64(lim->limit_count.get(), cnt) && cnt >= 1);
			const bool keep_top_throwing =
				allow_top_throwing &&
				IsZeroOrNullOffsetExpr(lim->limit_offset.get()) &&
				is_pos_limit &&
				!IsSubtreeStaticallyEmpty(op->children[0].get());
			return AllSingleTableRefsHoistableFromSpine(op->children[0].get(),
														single_tables,
														outer_tables,
														allow_projections,
														keep_top_throwing,
														saw_throwing_above);
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			const auto *flt = static_cast<const LogicalFilter *>(op);
			bool has_rem_filter = false;
			bool has_rem_throwing = false;
			bool local_has_throwing = false;
			auto check_conj = [&](auto &&self, Expression *e) -> bool {
				if (!e)
					return true;
				if (e->type == ExpressionType::BOUND_CONJUNCTION &&
					static_cast<const BoundConjunctionExpression *>(e)->conjunction_kind ==
						ConjunctionKind::AND) {
					for (const auto &ch :
						 static_cast<const BoundConjunctionExpression *>(e)->children) {
						if (!self(self, ch.get()))
							return false;
					}
					return true;
				}
				const bool touches_single = ExpressionReferencesAnyAllowedTable(e, single_tables);
				const bool expr_non_throwing = IsGuaranteedNonThrowingOptimizerExpr(e);
				const bool can_hoist =
					ExpressionReferencesAnyAllowedTable(e, allowed) &&
					ExpressionReferencesOnlyAllowedTables(e, allowed) &&
					(allow_top_throwing || expr_non_throwing);
				if (touches_single && !can_hoist)
					return false;
				if (can_hoist && !expr_non_throwing)
					local_has_throwing = true;
				if (!can_hoist) {
					if (e->type != ExpressionType::BOUND_CONSTANT)
						has_rem_filter = true;
					if (!expr_non_throwing)
						has_rem_throwing = true;
				}
				return true;
			};
			for (const auto &e : flt->expressions) {
				if (!check_conj(check_conj, e.get()))
					return false;
			}
			if (op->children.size() != 1)
				return false;
			if (has_rem_throwing) {
				return !SubtreeAnyExpressionReferencesTables(op->children[0].get(), single_tables);
			}
			return AllSingleTableRefsHoistableFromSpine(op->children[0].get(),
														single_tables,
														outer_tables,
														allow_projections,
														allow_top_throwing && !has_rem_filter,
														saw_throwing_above || local_has_throwing);
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto *j = static_cast<const LogicalComparisonJoin *>(op);
			if (op->children.size() != 2)
				return false;
			for (const auto &c : j->conditions) {
				if (ExpressionReferencesAnyAllowedTable(c.get(), single_tables))
					return false;
			}
			if (j->join_type == JOIN_SINGLE &&
				!j->dependent &&
				j->conditions.empty() &&
				IsSubplanProvablyAtMostOneRow(op->children[1].get()) &&
				IsSubplanGuaranteedNonThrowing(op->children[1].get(), true) &&
				!SubtreeAnyExpressionReferencesTables(op->children[1].get(), single_tables)) {
				return AllSingleTableRefsHoistableFromSpine(op->children[0].get(),
															single_tables,
															outer_tables,
															allow_projections,
															allow_top_throwing,
															saw_throwing_above);
			}
			return false;
		}
		default:
			return false;
	}
}

void
HoistUncorrelatedSingleJoinsFromSpine(std::unique_ptr<LogicalOperator> &node,
									  const LogicalOperator *spine_root,
									  const std::set<size_t> &outer_tables,
									  bool allow_projections,
									  bool outer_or_anc_has_throwing,
									  std::vector<std::unique_ptr<LogicalOperator>> &hoisted_singles)
{
	if (!node) return;
	switch (node->type) {
		case LogicalOperatorType::LOGICAL_PROJECTION:
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_DISTINCT:
			if (node->children.size() == 1) {
				HoistUncorrelatedSingleJoinsFromSpine(node->children[0],
													  spine_root,
													  outer_tables,
													  allow_projections,
													  outer_or_anc_has_throwing,
													  hoisted_singles);
			}
			return;
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(node.get());
			if (!lim->limit_with_ties && node->children.size() == 1) {
				HoistUncorrelatedSingleJoinsFromSpine(node->children[0],
													  spine_root,
													  outer_tables,
													  allow_projections,
													  outer_or_anc_has_throwing,
													  hoisted_singles);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			auto *j = static_cast<LogicalComparisonJoin *>(node.get());
			if (node->children.size() != 2 || !node->children[0] || !node->children[1]) {
				return;
			}
			if (j->join_type == JOIN_SINGLE && !j->dependent && !j->mark_index.has_value() && j->conditions.empty()) {
				HoistUncorrelatedSingleJoinsFromSpine(node->children[0],
													  spine_root,
													  outer_tables,
													  allow_projections,
													  outer_or_anc_has_throwing,
													  hoisted_singles);
				std::set<size_t> forbidden = outer_tables;
				CollectExposedOutputTables(node->children[0].get(), forbidden);
				std::set<size_t> single_tables;
				CollectExposedOutputTables(node->children[1].get(), single_tables);
				const bool refs_ok =
					(allow_projections &&
					 !SubtreeNonProjectionReferencesAnyTable(spine_root, single_tables)) ||
					AllSingleTableRefsHoistableFromSpine(spine_root,
														 single_tables,
														 outer_tables,
														 allow_projections,
														 /*allow_top_throwing=*/!outer_or_anc_has_throwing,
														 /*saw_throwing_above=*/outer_or_anc_has_throwing);
				if (!SubtreeReferencesAnyTable(node->children[1].get(), forbidden) &&
					refs_ok &&
					IsSubplanProvablyAtMostOneRow(node->children[1].get()) &&
					IsSubplanGuaranteedNonThrowing(node->children[1].get(), true)) {
					auto left_child = std::move(node->children[0]);
					auto single_shell = std::move(node);
					node = std::move(left_child);
					hoisted_singles.push_back(std::move(single_shell));
				}
				return;
			}
			if (j->join_type == JOIN_INNER && !j->dependent && !j->null_aware_mark) {
				HoistUncorrelatedSingleJoinsFromSpine(node->children[0],
													  spine_root,
													  outer_tables,
													  allow_projections,
													  outer_or_anc_has_throwing,
													  hoisted_singles);
				HoistUncorrelatedSingleJoinsFromSpine(node->children[1],
													  spine_root,
													  outer_tables,
													  allow_projections,
													  outer_or_anc_has_throwing,
													  hoisted_singles);
			}
			return;
		}
		default:
			return;
	}
}

void
CollectThrowingPredicateBindings(const LogicalOperator *op, std::set<BindingKey> &out)
{
	if (!op)
		return;
	auto scan_pred = [&](auto &&self, const Expression *e) -> void {
		if (!e)
			return;
		if (e->type == ExpressionType::BOUND_CONJUNCTION &&
			static_cast<const BoundConjunctionExpression *>(e)->conjunction_kind ==
				ConjunctionKind::AND) {
			for (const auto &ch :
				 static_cast<const BoundConjunctionExpression *>(e)->children) {
				self(self, ch.get());
			}
			return;
		}
		if (!IsGuaranteedNonThrowingOptimizerExpr(e)) {
			CollectExpressionBindings(e, out);
		}
	};
	switch (op->type) {
		case LogicalOperatorType::LOGICAL_GET:
			for (const auto &e : static_cast<const LogicalGet *>(op)->filters)
				scan_pred(scan_pred, e.get());
			break;
		case LogicalOperatorType::LOGICAL_FILTER:
			for (const auto &e : static_cast<const LogicalFilter *>(op)->expressions)
				scan_pred(scan_pred, e.get());
			break;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN:
			for (const auto &e : static_cast<const LogicalComparisonJoin *>(op)->conditions)
				scan_pred(scan_pred, e.get());
			break;
		default:
			break;
	}
	for (const auto &ch : op->children) {
		CollectThrowingPredicateBindings(ch.get(), out);
	}
}

void
LiftOuterPassThroughProjectionsFromSpine(LogicalOperator *op,
										 const std::set<size_t> &exposed_left_tables,
										 const std::set<BindingKey> &pinned_above,
										 const std::set<BindingKey> &throwing_pred_bindings,
										 std::map<BindingKey, ColumnBinding> &global_replacements,
										 std::map<BindingKey, ColumnBinding> &local_replacements,
										 bool &changed,
										 bool crossed_pullup_barrier = false)
{
	if (!op || exposed_left_tables.empty()) return;
	switch (op->type) {
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			auto *proj = static_cast<LogicalProjection *>(op);
			for (size_t p = 0; p < proj->expressions.size(); ++p) {
				const BindingKey pkey{proj->table_index.index, p};
				if (pinned_above.count(pkey) > 0 || !proj->expressions[p] ||
					proj->expressions[p]->type != ExpressionType::BOUND_COLUMN_REF) {
					continue;
				}
				if (crossed_pullup_barrier && throwing_pred_bindings.count(pkey) > 0) {
					continue;
				}
				const auto *cr = static_cast<const BoundColumnRefExpression *>(proj->expressions[p].get());
				ColumnBinding target = cr->binding;
				auto rit = global_replacements.find(ToBindingKey(target));
				while (rit != global_replacements.end()) {
					target = rit->second;
					rit = global_replacements.find(ToBindingKey(target));
				}
				if (exposed_left_tables.count(target.table_index.index) == 0) {
					continue;
				}
				global_replacements[pkey] = target;
				local_replacements[pkey] = target;
				proj->expressions[p] = std::make_unique<BoundConstantExpression>(
					core::Value::Null(cr->return_type));
				if (p < proj->output_semantic_keys.size()) {
					proj->output_semantic_keys[p].clear();
				}
				changed = true;
			}
			if (op->children.size() == 1) {
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, pinned_above,
					throwing_pred_bindings, global_replacements, local_replacements,
					changed, crossed_pullup_barrier);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_FILTER:
			if (op->children.size() == 1) {
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, pinned_above,
					throwing_pred_bindings, global_replacements, local_replacements,
					changed, crossed_pullup_barrier);
			}
			return;
		case LogicalOperatorType::LOGICAL_ORDER:
			if (op->children.size() == 1) {
				std::set<BindingKey> child_pinned = pinned_above;
				for (const auto &o : static_cast<const LogicalOrder *>(op)->orders) {
					CollectExpressionBindings(o.expression.get(), child_pinned);
				}
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, child_pinned,
					throwing_pred_bindings, global_replacements, local_replacements,
					changed, crossed_pullup_barrier);
			}
			return;
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(op);
			if (!lim->limit_with_ties && op->children.size() == 1) {
				std::set<BindingKey> child_pinned = pinned_above;
				CollectExpressionBindings(lim->limit_count.get(), child_pinned);
				CollectExpressionBindings(lim->limit_offset.get(), child_pinned);
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, child_pinned,
					throwing_pred_bindings, global_replacements, local_replacements,
					changed, /*crossed_pullup_barrier=*/true);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			if (op->children.size() == 2) {
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, pinned_above,
					throwing_pred_bindings, global_replacements, local_replacements,
					changed, crossed_pullup_barrier);
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[1].get(), exposed_left_tables, pinned_above,
					throwing_pred_bindings, global_replacements, local_replacements,
					changed, crossed_pullup_barrier);
			}
			return;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			auto *j = static_cast<LogicalComparisonJoin *>(op);
			if (j->dependent || op->children.size() != 2) return;
			if (j->join_type == JOIN_INNER && !j->null_aware_mark) {
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, pinned_above,
					throwing_pred_bindings, global_replacements, local_replacements,
					changed, crossed_pullup_barrier);
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[1].get(), exposed_left_tables, pinned_above,
					throwing_pred_bindings, global_replacements, local_replacements,
					changed, crossed_pullup_barrier);
			} else if (j->join_type == JOIN_LEFT || j->join_type == JOIN_SEMI ||
					   j->join_type == JOIN_ANTI || j->join_type == JOIN_SINGLE ||
					   j->join_type == JOIN_MARK) {
				std::set<BindingKey> child_pinned = pinned_above;
				for (const auto &cond : j->conditions) {
					CollectExpressionBindings(cond.get(), child_pinned);
				}
				CollectSubtreeBindings(op->children[1].get(), child_pinned);
				LiftOuterPassThroughProjectionsFromSpine(
					op->children[0].get(), exposed_left_tables, child_pinned,
					throwing_pred_bindings, global_replacements, local_replacements,
					changed, crossed_pullup_barrier);
			}
			return;
		}
		default:
			return;
	}
}

void
PrepareDependentJoinsForDecorrelationImpl(std::unique_ptr<LogicalOperator> &plan,
										  const std::set<size_t> &ancestor_outer_tables,
										  const std::set<BindingKey> &throwing_pred_bindings,
										  std::map<BindingKey, ColumnBinding> &replacements,
										  bool &changed,
										  bool ancestor_has_throwing = false)
{
	if (!plan) {
		return;
	}
	const bool base_anc_throwing =
		ancestor_has_throwing || OperatorLocalConditionMayThrow(plan.get());

	if ((plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		 plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		 plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
		plan->children.size() == 2 && plan->children[0] && plan->children[1]) {
		const auto *j = static_cast<const LogicalComparisonJoin *>(plan.get());
		PrepareDependentJoinsForDecorrelationImpl(
			plan->children[0], ancestor_outer_tables, throwing_pred_bindings, replacements, changed,
			ChildAncestorMayThrow(plan.get(), 0, base_anc_throwing));
		std::set<size_t> child_outer_tables = ancestor_outer_tables;
		if (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
			plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
			j->dependent) {
			CollectExposedOutputTables(plan->children[0].get(), child_outer_tables);
		}
		PrepareDependentJoinsForDecorrelationImpl(
			plan->children[1], child_outer_tables, throwing_pred_bindings, replacements, changed,
			ChildAncestorMayThrow(plan.get(), 1, base_anc_throwing));
	} else if (plan->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
			   plan->children.size() == 2 && plan->children[0] && plan->children[1]) {
		PrepareDependentJoinsForDecorrelationImpl(
			plan->children[0], ancestor_outer_tables, throwing_pred_bindings, replacements, changed,
			ChildAncestorMayThrow(plan.get(), 0, base_anc_throwing));
		PrepareDependentJoinsForDecorrelationImpl(
			plan->children[1], ancestor_outer_tables, throwing_pred_bindings, replacements, changed,
			ChildAncestorMayThrow(plan.get(), 1, base_anc_throwing));
	} else {
		for (auto &ch : plan->children) {
			PrepareDependentJoinsForDecorrelationImpl(
				ch, ancestor_outer_tables, throwing_pred_bindings, replacements, changed,
				base_anc_throwing);
		}
	}

	if (plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		plan->children.size() != 2 || !plan->children[0] || !plan->children[1]) {
		return;
	}

	auto *join = static_cast<LogicalComparisonJoin *>(plan.get());
	if (!join->dependent) {
		return;
	}

	if (SimplifySemiAntiMarkJoinNode(plan)) {
		changed = true;
		if (!plan || plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN) {
			return;
		}
		join = static_cast<LogicalComparisonJoin *>(plan.get());
		if (!join->dependent) {
			return;
		}
	}

	auto *dependent_join = static_cast<LogicalDependentJoin *>(plan.get());
	std::set<size_t> exposed_left_tables;
	CollectExposedOutputTables(plan->children[0].get(), exposed_left_tables);
	std::set<size_t> hoistable_outer_tables = ancestor_outer_tables;
	hoistable_outer_tables.insert(exposed_left_tables.begin(), exposed_left_tables.end());
	if (hoistable_outer_tables.empty()) {
		return;
	}

	const bool has_top_ungrouped_agg =
		(decorrelate_detail::FindTopUngroupedAggregate(plan->children[1].get(), nullptr) != nullptr);

	auto refresh_branch_guard = [&]() {
		if (!dependent_join->has_branch_guard) {
			return;
		}
		for (const auto &c : join->conditions) {
			if (!IsGuaranteedNonThrowingOptimizerExpr(c.get())) {
				return;
			}
		}
		if ((join->join_type != JOIN_SINGLE ||
			 IsSubplanProvablyAtMostOneRow(plan->children[1].get())) &&
			IsSubplanGuaranteedNonThrowing(plan->children[1].get(), true)) {
			dependent_join->has_branch_guard = false;
			changed = true;
		}
	};
	refresh_branch_guard();

	const bool outer_or_anc_has_throwing =
		base_anc_throwing || !IsSubplanGuaranteedNonThrowing(plan->children[0].get(), true);

	/*
	 * Hoist uncorrelated scalar JOIN_SINGLE subqueries out of JOIN_INNER /
	 * JOIN_SEMI dependent subtrees onto children[0] FIRST, so One-Time Filters
	 * referencing (scalar subquery, outer_cols) can be hoisted together in
	 * their original evaluation order.
	 */
	if (!has_top_ungrouped_agg && !join->null_aware_mark &&
		(join->join_type == JOIN_INNER || join->join_type == JOIN_SEMI)) {
		const bool allow_proj_refs = (join->join_type == JOIN_INNER);
		std::vector<std::unique_ptr<LogicalOperator>> hoisted_singles;
		HoistUncorrelatedSingleJoinsFromSpine(plan->children[1],
											  plan->children[1].get(),
											  hoistable_outer_tables,
											  allow_proj_refs,
											  outer_or_anc_has_throwing,
											  hoisted_singles);
		if (!hoisted_singles.empty()) {
			for (auto &single_op : hoisted_singles) {
				CollectExposedOutputTables(single_op->children[1].get(), exposed_left_tables);
				CollectExposedOutputTables(single_op->children[1].get(), hoistable_outer_tables);
				single_op->estimated_cardinality = plan->children[0]->estimated_cardinality;
				single_op->children[0] = std::move(plan->children[0]);
				plan->children[0] = std::move(single_op);
			}
			changed = true;
			refresh_branch_guard();
		}
	}

	/*
	 * Hoist outer-only filter conjuncts out of JOIN_INNER / JOIN_SEMI dependent
	 * subtrees so inner LIMIT/JOIN blocks can become uncorrelated. Preserve
	 * outer-only branch guards inside children[1] when has_branch_guard remains
	 * active so FlattenDependentJoinWithDelimGet gates throwing leaves.
	 */
	if (!has_top_ungrouped_agg && !join->null_aware_mark &&
		!dependent_join->has_branch_guard &&
		(join->join_type == JOIN_INNER || join->join_type == JOIN_SEMI)) {
		std::vector<std::unique_ptr<Expression>> hoisted;
		const bool eff_outer_or_anc_throwing =
			base_anc_throwing || !IsSubplanGuaranteedNonThrowing(plan->children[0].get(), true);
		HoistOuterOnlyFiltersFromSpine(plan->children[1].get(),
									   hoistable_outer_tables,
									   hoisted,
									   /*allow_top_throwing=*/!eff_outer_or_anc_throwing,
									   eff_outer_or_anc_throwing);
		if (!hoisted.empty()) {
			auto left_flt = std::make_unique<LogicalFilter>();
			left_flt->estimated_cardinality = plan->children[0]->estimated_cardinality;
			left_flt->expressions = std::move(hoisted);
			left_flt->children.push_back(std::move(plan->children[0]));
			plan->children[0] = std::move(left_flt);
			changed = true;
		}
	}

	if (!has_top_ungrouped_agg && !join->null_aware_mark &&
		(join->join_type == JOIN_INNER || join->join_type == JOIN_SEMI ||
		 join->join_type == JOIN_ANTI || join->join_type == JOIN_MARK)) {
		std::set<BindingKey> pinned_above;
		std::map<BindingKey, ColumnBinding> local_replacements;
		const std::set<size_t> &lift_tables =
			(join->join_type == JOIN_INNER) ? exposed_left_tables : hoistable_outer_tables;
		LiftOuterPassThroughProjectionsFromSpine(
			plan->children[1].get(), lift_tables, pinned_above,
			throwing_pred_bindings, replacements, local_replacements, changed);
		if (!local_replacements.empty()) {
			RemapPlanColumnBindings(plan->children[1].get(), local_replacements);
		}
	}

	if (!replacements.empty()) {
		for (auto &cond : join->conditions) {
			RemapExpressionBindings(cond.get(), replacements);
		}
		RemapPlanColumnBindings(plan->children[0].get(), replacements);
		RemapPlanColumnBindings(plan->children[1].get(), replacements);
	}

	BoundSemiAntiMarkUnusedBranchesOnNode(plan, hoistable_outer_tables, changed);

	if (!dependent_join->has_branch_guard &&
		join->join_type != JOIN_MARK &&
		!SubtreeReferencesAnyTable(plan->children[1].get(), exposed_left_tables)) {
		join->dependent = false;
		dependent_join->correlated_columns.clear();
		if (join->join_type == JOIN_INNER && join->conditions.empty()) {
			auto cp = std::make_unique<LogicalCrossProduct>();
			cp->estimated_cardinality = SaturatingCardinalityMul(
				std::max<size_t>(1, plan->children[0]->estimated_cardinality),
				std::max<size_t>(1, plan->children[1]->estimated_cardinality));
			cp->children.push_back(std::move(plan->children[0]));
			cp->children.push_back(std::move(plan->children[1]));
			plan = std::move(cp);
		} else {
			plan->type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
		}
		changed = true;
	}
}

}  // namespace

void
PrepareDependentJoinsForDecorrelation(std::unique_ptr<LogicalOperator> &plan,
									  const std::set<size_t> &ancestor_outer_tables,
									  std::map<BindingKey, ColumnBinding> &replacements,
									  bool &changed)
{
	if (!plan) {
		return;
	}
	std::set<BindingKey> throwing_pred_bindings;
	CollectThrowingPredicateBindings(plan.get(), throwing_pred_bindings);
	PrepareDependentJoinsForDecorrelationImpl(
		plan, ancestor_outer_tables, throwing_pred_bindings, replacements, changed);
}

}  // namespace yaap
