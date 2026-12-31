#include "optimizer/physical/physical_plan_validator.hpp"

#include "optimizer/analysis/binding_analysis.hpp"

#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

bool
ExpressionContainsBoundAggregate(const Expression *expression, bool allow_root_aggregate = false)
{
	if (expression == nullptr) {
		return false;
	}
	if (expression->type == ExpressionType::BOUND_AGGREGATE) {
		const auto *aggregate = static_cast<const BoundAggregateExpression *>(expression);
		for (const auto &child : aggregate->children) {
			if (ExpressionContainsBoundAggregate(child.get(), false)) {
				return true;
			}
		}
		if (aggregate->filter_expr && ExpressionContainsBoundAggregate(aggregate->filter_expr.get(), false)) {
			return true;
		}
		for (const auto &ok : aggregate->order_by) {
			if (ExpressionContainsBoundAggregate(ok.expr.get(), false)) {
				return true;
			}
		}
		for (const auto &da : aggregate->direct_args) {
			if (ExpressionContainsBoundAggregate(da.get(), false)) {
				return true;
			}
		}
		return !allow_root_aggregate;
	}
	if (expression->type == ExpressionType::BOUND_FUNCTION) {
		const auto *function = static_cast<const BoundFunctionExpression *>(expression);
		for (const auto &child : function->children) {
			if (ExpressionContainsBoundAggregate(child.get(), false)) {
				return true;
			}
		}
		if (function->filter_expr && ExpressionContainsBoundAggregate(function->filter_expr.get(), false)) {
			return true;
		}
		return false;
	}
	if (expression->type == ExpressionType::BOUND_CONJUNCTION) {
		const auto *conjunction = static_cast<const BoundConjunctionExpression *>(expression);
		for (const auto &child : conjunction->children) {
			if (ExpressionContainsBoundAggregate(child.get(), false)) {
				return true;
			}
		}
		return false;
	}
	if (expression->type == ExpressionType::BOUND_CASE) {
		const auto *c = static_cast<const BoundCaseExpression *>(expression);
		for (const auto &chk : c->case_checks) {
			if (ExpressionContainsBoundAggregate(chk.when_expr.get(), false) ||
				ExpressionContainsBoundAggregate(chk.then_expr.get(), false)) {
				return true;
			}
		}
		return c->else_expr && ExpressionContainsBoundAggregate(c->else_expr.get(), false);
	}
	if (expression->type == ExpressionType::BOUND_CAST) {
		return ExpressionContainsBoundAggregate(
			static_cast<const BoundCastExpression *>(expression)->child.get(), false);
	}
	if (expression->type == ExpressionType::BOUND_SUBQUERY) {
		const auto *subquery = static_cast<const BoundSubqueryExpression *>(expression);
		for (const auto &child : subquery->children) {
			if (ExpressionContainsBoundAggregate(child.get(), false)) {
				return true;
			}
		}
	}
	return false;
}

bool
ExpressionContainsUnloweredNode(const Expression *expression)
{
	if (expression == nullptr) {
		return false;
	}
	if (expression->type == ExpressionType::BOUND_SUBQUERY) {
		return true;
	}
	if (expression->type == ExpressionType::BOUND_PARAM) {
		return static_cast<const BoundParamExpression *>(expression)->IsSublink();
	}
	if (expression->type == ExpressionType::BOUND_AGGREGATE) {
		const auto *aggregate = static_cast<const BoundAggregateExpression *>(expression);
		for (const auto &child : aggregate->children) {
			if (ExpressionContainsUnloweredNode(child.get())) {
				return true;
			}
		}
		if (aggregate->filter_expr &&
			ExpressionContainsUnloweredNode(aggregate->filter_expr.get())) {
			return true;
		}
		for (const auto &ok : aggregate->order_by) {
			if (ExpressionContainsUnloweredNode(ok.expr.get())) {
				return true;
			}
		}
		for (const auto &da : aggregate->direct_args) {
			if (ExpressionContainsUnloweredNode(da.get())) {
				return true;
			}
		}
		return false;
	}
	if (expression->type == ExpressionType::BOUND_FUNCTION) {
		const auto *function = static_cast<const BoundFunctionExpression *>(expression);
		if (function->winref != 0 || function->function_name.rfind("__deferred_", 0) == 0) {
			return true;
		}
		for (const auto &child : function->children) {
			if (ExpressionContainsUnloweredNode(child.get())) {
				return true;
			}
		}
		return function->filter_expr &&
			   ExpressionContainsUnloweredNode(function->filter_expr.get());
	}
	if (expression->type == ExpressionType::BOUND_CONJUNCTION) {
		const auto *conjunction = static_cast<const BoundConjunctionExpression *>(expression);
		for (const auto &child : conjunction->children) {
			if (ExpressionContainsUnloweredNode(child.get())) {
				return true;
			}
		}
		return false;
	}
	if (expression->type == ExpressionType::BOUND_CASE) {
		const auto *c = static_cast<const BoundCaseExpression *>(expression);
		for (const auto &chk : c->case_checks) {
			if (ExpressionContainsUnloweredNode(chk.when_expr.get()) ||
				ExpressionContainsUnloweredNode(chk.then_expr.get())) {
				return true;
			}
		}
		return c->else_expr && ExpressionContainsUnloweredNode(c->else_expr.get());
	}
	if (expression->type == ExpressionType::BOUND_CAST) {
		return ExpressionContainsUnloweredNode(
			static_cast<const BoundCastExpression *>(expression)->child.get());
	}
	return false;
}

void
VerifyNoUnloweredExpressions(const std::vector<Expression *> &expressions,
							 const char *context,
							 bool allow_root_aggregate = false)
{
	for (const Expression *expression : expressions) {
		if (ExpressionContainsUnloweredNode(expression)) {
			throw UnsupportedQueryException(
				std::string("Unsupported query shape: unlowered expression remains in ") + context);
		}
		if (ExpressionContainsBoundAggregate(expression, allow_root_aggregate)) {
			throw UnsupportedQueryException(
				std::string("Unsupported query shape: uncanonicalized aggregate expression remains in ") + context);
		}
	}
}

}  // namespace

bool
IsPhysicalExplicitOnetimeGate(const PhysicalOperator &op) noexcept
{
	return op.type == PhysicalOperatorType::PROJECTION &&
		   static_cast<const PhysicalProjection &>(op).guards.is_onetime_gate;
}

bool
IsPhysicalDummyGateSubtree(const PhysicalOperator *op) noexcept
{
	const PhysicalOperator *cur = op;
	while (cur != nullptr)
	{
		switch (cur->type)
		{
			case PhysicalOperatorType::DUMMY_SCAN:
				return true;
			case PhysicalOperatorType::PROJECTION:
				if (static_cast<const PhysicalProjection *>(cur)->guards.is_onetime_gate)
					return true;
				if (cur->children.size() != 1 || cur->children[0] == nullptr)
					return false;
				cur = cur->children[0].get();
				continue;
			case PhysicalOperatorType::FILTER:
			case PhysicalOperatorType::LIMIT:
				if (cur->children.size() != 1 || cur->children[0] == nullptr)
					return false;
				cur = cur->children[0].get();
				continue;
			case PhysicalOperatorType::CROSS_PRODUCT:
			case PhysicalOperatorType::RANGE_JOIN:
				return cur->children.size() == 2 &&
					   cur->children[0] != nullptr &&
					   cur->children[1] != nullptr &&
					   IsPhysicalDummyGateSubtree(cur->children[0].get()) &&
					   IsPhysicalDummyGateSubtree(cur->children[1].get());
			case PhysicalOperatorType::HASH_JOIN:
			{
				const auto *hj = static_cast<const PhysicalHashJoin *>(cur);
				if (cur->children.size() != 2 || cur->children[0] == nullptr)
					return false;
				if (hj->join_type == JoinType::INNER)
				{
					return cur->children[1] != nullptr &&
						   IsPhysicalDummyGateSubtree(cur->children[0].get()) &&
						   IsPhysicalDummyGateSubtree(cur->children[1].get());
				}
				if (hj->join_type == JoinType::SEMI ||
					hj->join_type == JoinType::ANTI ||
					hj->join_type == JoinType::MARK ||
					hj->join_type == JoinType::SINGLE)
				{
					cur = cur->children[0].get();
					continue;
				}
				return false;
			}
			default:
				return false;
		}
	}
	return false;
}

void
ValidatePhysicalPlan(const PhysicalOperator &op)
{
	switch (op.type) {
		case PhysicalOperatorType::TABLE_SCAN: {
			const auto &scan = static_cast<const PhysicalTableScan &>(op);
			VerifyNoUnloweredExpressions(scan.filters, "PhysicalTableScan.filters");
			break;
		}
		case PhysicalOperatorType::HEAP_FETCH:
		case PhysicalOperatorType::DUMMY_SCAN:
			break;
		case PhysicalOperatorType::VALUES_SCAN: {
			const auto &values = static_cast<const PhysicalValuesScan &>(op);
			for (const auto &row : values.rows) {
				VerifyNoUnloweredExpressions(row, "PhysicalValuesScan.rows");
			}
			break;
		}
		case PhysicalOperatorType::PROJECTION: {
			const auto &projection = static_cast<const PhysicalProjection &>(op);
			VerifyNoUnloweredExpressions(projection.select_list, "PhysicalProjection.select_list");
			break;
		}
		case PhysicalOperatorType::FILTER: {
			const auto &filter = static_cast<const PhysicalFilter &>(op);
			VerifyNoUnloweredExpressions(filter.expressions, "PhysicalFilter.expressions");
			break;
		}
		case PhysicalOperatorType::DISTINCT: {
			const auto &distinct = static_cast<const PhysicalDistinct &>(op);
			VerifyNoUnloweredExpressions(distinct.expressions, "PhysicalDistinct.expressions");
			break;
		}
		case PhysicalOperatorType::LIMIT: {
			const auto &limit = static_cast<const PhysicalLimit &>(op);
			std::vector<Expression *> limit_exprs;
			if (limit.limit_count != nullptr) {
				limit_exprs.push_back(limit.limit_count);
			}
			if (limit.limit_offset != nullptr) {
				limit_exprs.push_back(limit.limit_offset);
			}
			VerifyNoUnloweredExpressions(limit_exprs, "PhysicalLimit");
			break;
		}
		case PhysicalOperatorType::TOP_N: {
			const auto &topn = static_cast<const PhysicalTopN &>(op);
			for (const auto &pp : topn.pre_projections) {
				if (pp.expr != nullptr) {
					VerifyNoUnloweredExpressions({pp.expr}, "PhysicalTopN.pre_projections");
				}
			}
			VerifyNoUnloweredExpressions(topn.orders, "PhysicalTopN.orders");
			break;
		}
		case PhysicalOperatorType::EXPAND_ROWS: {
			const auto &expand = static_cast<const PhysicalExpandRows &>(op);
			if (expand.repeat_count != nullptr) {
				VerifyNoUnloweredExpressions({expand.repeat_count}, "PhysicalExpandRows.repeat_count");
			}
			break;
		}
		case PhysicalOperatorType::WINDOW: {
			const auto &window = static_cast<const PhysicalWindow &>(op);
			VerifyNoUnloweredExpressions(window.partitions, "PhysicalWindow.partitions");
			VerifyNoUnloweredExpressions(window.orders, "PhysicalWindow.orders");
			for (const auto &pw : window.window_exprs) {
				VerifyNoUnloweredExpressions(pw.args, "PhysicalWindow.window_exprs.args");
				if (pw.filter_expr != nullptr) {
					VerifyNoUnloweredExpressions(
						std::vector<Expression *>{pw.filter_expr},
						"PhysicalWindow.window_exprs.filter_expr");
				}
			}
			break;
		}
		case PhysicalOperatorType::HASH_JOIN: {
			const auto &join = static_cast<const PhysicalHashJoin &>(op);
			if (join.dependent) {
				throw UnsupportedQueryException(
					"Unsupported query shape: un-decorrelated dependent join");
			}
			VerifyNoUnloweredExpressions(join.conditions, "PhysicalHashJoin.conditions");
			break;
		}
		case PhysicalOperatorType::RANGE_JOIN: {
			const auto &rj = static_cast<const PhysicalRangeJoin &>(op);
			for (const auto &rp : rj.range_preds) {
				if (rp.probe_expr != nullptr) {
					VerifyNoUnloweredExpressions({rp.probe_expr}, "PhysicalRangeJoin.probe_expr");
				}
				if (rp.build_expr != nullptr) {
					VerifyNoUnloweredExpressions({rp.build_expr}, "PhysicalRangeJoin.build_expr");
				}
			}
			VerifyNoUnloweredExpressions(rj.residual_filters, "PhysicalRangeJoin.residual_filters");
			break;
		}
		case PhysicalOperatorType::HASH_GROUP_BY: {
			const auto &aggregate = static_cast<const PhysicalHashAggregate &>(op);
			VerifyNoUnloweredExpressions(aggregate.groups, "PhysicalHashAggregate.groups");
			VerifyNoUnloweredExpressions(aggregate.expressions, "PhysicalHashAggregate.expressions", true);
			break;
		}
		case PhysicalOperatorType::ORDER_BY: {
			const auto &order = static_cast<const PhysicalOrderBy &>(op);
			VerifyNoUnloweredExpressions(order.orders, "PhysicalOrderBy.orders");
			std::vector<Expression *> limit_exprs;
			if (order.limit_count != nullptr) {
				limit_exprs.push_back(order.limit_count);
			}
			if (order.limit_offset != nullptr) {
				limit_exprs.push_back(order.limit_offset);
			}
			if (!limit_exprs.empty()) {
				VerifyNoUnloweredExpressions(limit_exprs, "PhysicalOrderBy.limit");
			}
			break;
		}
		case PhysicalOperatorType::SET_OPERATION:
		case PhysicalOperatorType::DELIM_SCAN:
		case PhysicalOperatorType::MATERIALIZED_CTE:
		case PhysicalOperatorType::RECURSIVE_CTE:
		case PhysicalOperatorType::CTE_SCAN:
		case PhysicalOperatorType::CROSS_PRODUCT:
			break;
	}

	for (const auto &child : op.children) {
		if (child != nullptr) {
			ValidatePhysicalPlan(*child);
		}
	}
}

namespace {

using BindingSet = std::set<BindingKey>;

BindingSet
CollectOutputBindings(const PhysicalOperator &op)
{
	BindingSet out;
	for (const auto &col : op.outputs) {
		out.insert(ToBindingKey(col.binding));
	}
	return out;
}

void
VerifyExpressionBindings(const Expression *expr,
						 const BindingSet &avail,
						 const char *context)
{
	if (expr == nullptr) {
		return;
	}
	std::set<BindingKey> refs;
	CollectExpressionBindings(expr, refs);
	for (const auto &key : refs) {
		if (avail.count(key) == 0) {
			throw InternalPlanInvariantException(
				std::string("unresolved column binding (table=") +
				std::to_string(key.first) + ", col=" + std::to_string(key.second) +
				") in " + context);
		}
	}
}

void
VerifyExpressionListBindings(const std::vector<Expression *> &exprs,
							 const BindingSet &avail,
							 const char *context)
{
	for (const Expression *expr : exprs) {
		VerifyExpressionBindings(expr, avail, context);
	}
}

void
ValidatePhysicalPlanBindingsImpl(const PhysicalOperator &op,
								 std::map<size_t, size_t> &active_cte_widths,
								 std::map<size_t, BindingSet> &active_delim_outers);

struct ScopedCteWidthEntry {
	std::map<size_t, size_t> &map;
	size_t key;
	std::optional<size_t> prev;

	ScopedCteWidthEntry(std::map<size_t, size_t> &m, size_t k, size_t width)
		: map(m), key(k)
	{
		auto it = map.find(key);
		if (it != map.end()) {
			prev = it->second;
		}
		map[key] = width;
	}

	~ScopedCteWidthEntry()
	{
		if (prev.has_value()) {
			map[key] = *prev;
		} else {
			map.erase(key);
		}
	}
};

struct ScopedDelimOuterEntry {
	std::map<size_t, BindingSet> &map;
	size_t key;
	std::optional<BindingSet> prev;

	ScopedDelimOuterEntry(std::map<size_t, BindingSet> &m, size_t k, BindingSet outer_avail)
		: map(m), key(k)
	{
		auto it = map.find(key);
		if (it != map.end()) {
			prev = std::move(it->second);
		}
		map[key] = std::move(outer_avail);
	}

	~ScopedDelimOuterEntry()
	{
		if (prev.has_value()) {
			map[key] = std::move(*prev);
		} else {
			map.erase(key);
		}
	}
};

}  // namespace

void
ValidatePhysicalPlanBindings(const PhysicalOperator &op)
{
	std::map<size_t, size_t> active_cte_widths;
	std::map<size_t, BindingSet> active_delim_outers;
	ValidatePhysicalPlanBindingsImpl(op, active_cte_widths, active_delim_outers);
}

namespace {

void
ValidatePhysicalPlanBindingsImpl(const PhysicalOperator &op,
								 std::map<size_t, size_t> &active_cte_widths,
								 std::map<size_t, BindingSet> &active_delim_outers)
{
	const bool scoped_children =
		op.type == PhysicalOperatorType::MATERIALIZED_CTE ||
		op.type == PhysicalOperatorType::RECURSIVE_CTE ||
		op.type == PhysicalOperatorType::HASH_JOIN ||
		op.type == PhysicalOperatorType::RANGE_JOIN;
	if (!scoped_children) {
		for (const auto &child : op.children) {
			if (child != nullptr) {
				ValidatePhysicalPlanBindingsImpl(*child, active_cte_widths, active_delim_outers);
			}
		}
	}

	switch (op.type) {
		case PhysicalOperatorType::TABLE_SCAN: {
			const auto &scan = static_cast<const PhysicalTableScan &>(op);
			BindingSet avail = CollectOutputBindings(scan);
			for (size_t i = 0; i < scan.column_types.size(); ++i) {
				avail.insert({scan.table_index.index, i});
			}
			VerifyExpressionListBindings(scan.filters, avail, "PhysicalTableScan.filters");
			return;
		}
		case PhysicalOperatorType::HEAP_FETCH: {
			const auto &hf = static_cast<const PhysicalHeapFetch &>(op);
			BindingSet child_avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			if (child_avail.count(ToBindingKey(hf.rowref_binding)) == 0) {
				throw InternalPlanInvariantException(
					"unresolved rowref binding in PhysicalHeapFetch");
			}
			return;
		}
		case PhysicalOperatorType::DUMMY_SCAN:
			return;
		case PhysicalOperatorType::VALUES_SCAN: {
			const auto &values = static_cast<const PhysicalValuesScan &>(op);
			BindingSet avail;
			for (const auto &row : values.rows) {
				VerifyExpressionListBindings(row, avail, "PhysicalValuesScan.rows");
			}
			return;
		}
		case PhysicalOperatorType::PROJECTION: {
			const auto &projection = static_cast<const PhysicalProjection &>(op);
			BindingSet avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			VerifyExpressionListBindings(projection.select_list, avail, "PhysicalProjection.select_list");
			return;
		}
		case PhysicalOperatorType::FILTER: {
			const auto &filter = static_cast<const PhysicalFilter &>(op);
			BindingSet avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			VerifyExpressionListBindings(filter.expressions, avail, "PhysicalFilter.expressions");
			return;
		}
		case PhysicalOperatorType::DISTINCT: {
			const auto &distinct = static_cast<const PhysicalDistinct &>(op);
			BindingSet avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			VerifyExpressionListBindings(distinct.expressions, avail, "PhysicalDistinct.expressions");
			return;
		}
		case PhysicalOperatorType::LIMIT: {
			const auto &limit = static_cast<const PhysicalLimit &>(op);
			BindingSet avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			VerifyExpressionBindings(limit.limit_count, avail, "PhysicalLimit.limit_count");
			VerifyExpressionBindings(limit.limit_offset, avail, "PhysicalLimit.limit_offset");
			return;
		}
		case PhysicalOperatorType::TOP_N: {
			const auto &topn = static_cast<const PhysicalTopN &>(op);
			BindingSet child_avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			BindingSet avail = child_avail;
			for (const auto &pp : topn.pre_projections) {
				VerifyExpressionBindings(pp.expr, child_avail, "PhysicalTopN.pre_projections");
				avail.insert(ToBindingKey(pp.binding));
			}
			VerifyExpressionListBindings(topn.orders, avail, "PhysicalTopN.orders");
			return;
		}
		case PhysicalOperatorType::EXPAND_ROWS: {
			const auto &expand = static_cast<const PhysicalExpandRows &>(op);
			BindingSet avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			VerifyExpressionBindings(expand.repeat_count, avail, "PhysicalExpandRows.repeat_count");
			return;
		}
		case PhysicalOperatorType::WINDOW: {
			const auto &window = static_cast<const PhysicalWindow &>(op);
			BindingSet child_avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			BindingSet avail = child_avail;
			for (const auto &pp : window.pre_projections) {
				VerifyExpressionBindings(pp.expr, child_avail, "PhysicalWindow.pre_projections");
				avail.insert(ToBindingKey(pp.binding));
			}
			VerifyExpressionListBindings(window.partitions, avail, "PhysicalWindow.partitions");
			VerifyExpressionListBindings(window.orders, avail, "PhysicalWindow.orders");
			for (const auto &pw : window.window_exprs) {
				VerifyExpressionListBindings(pw.args, avail, "PhysicalWindow.window_exprs.args");
				VerifyExpressionBindings(pw.filter_expr, avail, "PhysicalWindow.window_exprs.filter_expr");
			}
			return;
		}
		case PhysicalOperatorType::HASH_JOIN: {
			const auto &join = static_cast<const PhysicalHashJoin &>(op);
			if (op.children.size() > 0 && op.children[0] != nullptr) {
				ValidatePhysicalPlanBindingsImpl(*op.children[0], active_cte_widths, active_delim_outers);
			}
			BindingSet left_avail = (op.children.size() > 0 && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			if (op.children.size() > 1 && op.children[1] != nullptr) {
				if (join.delim_join && join.delim_index.has_value()) {
					ScopedDelimOuterEntry delim_scope(
						active_delim_outers, join.delim_index->index, left_avail);
					ValidatePhysicalPlanBindingsImpl(*op.children[1], active_cte_widths, active_delim_outers);
				} else {
					ValidatePhysicalPlanBindingsImpl(*op.children[1], active_cte_widths, active_delim_outers);
				}
			}
			BindingSet right_avail = (op.children.size() > 1 && op.children[1] != nullptr)
				? CollectOutputBindings(*op.children[1])
				: BindingSet{};
			BindingSet avail = left_avail;
			avail.insert(right_avail.begin(), right_avail.end());
			for (const auto &pp : join.left_key_projections) {
				VerifyExpressionBindings(pp.expr, left_avail, "PhysicalHashJoin.left_key_projections");
				avail.insert(ToBindingKey(pp.binding));
			}
			for (const auto &pp : join.right_key_projections) {
				VerifyExpressionBindings(pp.expr, right_avail, "PhysicalHashJoin.right_key_projections");
				avail.insert(ToBindingKey(pp.binding));
			}
			VerifyExpressionListBindings(join.conditions, avail, "PhysicalHashJoin.conditions");
			return;
		}
		case PhysicalOperatorType::RANGE_JOIN: {
			const auto &rj = static_cast<const PhysicalRangeJoin &>(op);
			if (op.children.size() > 0 && op.children[0] != nullptr) {
				ValidatePhysicalPlanBindingsImpl(*op.children[0], active_cte_widths, active_delim_outers);
			}
			BindingSet left_avail = (op.children.size() > 0 && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			if (op.children.size() > 1 && op.children[1] != nullptr) {
				if (rj.delim_join && rj.delim_index.has_value()) {
					ScopedDelimOuterEntry delim_scope(
						active_delim_outers, rj.delim_index->index, left_avail);
					ValidatePhysicalPlanBindingsImpl(*op.children[1], active_cte_widths, active_delim_outers);
				} else {
					ValidatePhysicalPlanBindingsImpl(*op.children[1], active_cte_widths, active_delim_outers);
				}
			}
			BindingSet right_avail = (op.children.size() > 1 && op.children[1] != nullptr)
				? CollectOutputBindings(*op.children[1])
				: BindingSet{};
			const BindingSet &probe_avail = rj.build_left ? right_avail : left_avail;
			const BindingSet &build_avail = rj.build_left ? left_avail : right_avail;
			for (const auto &rp : rj.range_preds) {
				VerifyExpressionBindings(rp.probe_expr, probe_avail, "PhysicalRangeJoin.probe_expr");
				VerifyExpressionBindings(rp.build_expr, build_avail, "PhysicalRangeJoin.build_expr");
			}
			BindingSet avail = left_avail;
			avail.insert(right_avail.begin(), right_avail.end());
			VerifyExpressionListBindings(rj.residual_filters, avail, "PhysicalRangeJoin.residual_filters");
			return;
		}
		case PhysicalOperatorType::HASH_GROUP_BY: {
			const auto &aggregate = static_cast<const PhysicalHashAggregate &>(op);
			BindingSet child_avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			BindingSet avail = child_avail;
			for (const auto &pp : aggregate.pre_projections) {
				VerifyExpressionBindings(pp.expr, child_avail, "PhysicalHashAggregate.pre_projections");
				avail.insert(ToBindingKey(pp.binding));
			}
			VerifyExpressionListBindings(aggregate.groups, avail, "PhysicalHashAggregate.groups");
			VerifyExpressionListBindings(aggregate.expressions, avail, "PhysicalHashAggregate.expressions");
			return;
		}
		case PhysicalOperatorType::ORDER_BY: {
			const auto &order = static_cast<const PhysicalOrderBy &>(op);
			BindingSet avail = (!op.children.empty() && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
			VerifyExpressionListBindings(order.orders, avail, "PhysicalOrderBy.orders");
			VerifyExpressionBindings(order.limit_count, avail, "PhysicalOrderBy.limit_count");
			VerifyExpressionBindings(order.limit_offset, avail, "PhysicalOrderBy.limit_offset");
			return;
		}
		case PhysicalOperatorType::SET_OPERATION: {
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr) {
				throw InternalPlanInvariantException(
					"PhysicalSetOperation expects two non-null children");
			}
			if (op.outputs.empty() ||
				op.children[0]->outputs.size() != op.outputs.size() ||
				op.children[1]->outputs.size() != op.outputs.size()) {
				throw InternalPlanInvariantException(
					"PhysicalSetOperation child output width mismatch");
			}
			for (size_t i = 0; i < op.outputs.size(); ++i) {
				if (!op.outputs[i].logical_type.IsValid() ||
					!op.children[0]->outputs[i].logical_type.IsValid() ||
					!op.children[1]->outputs[i].logical_type.IsValid()) {
					throw InternalPlanInvariantException(
						"unresolved output column type in PhysicalSetOperation");
				}
			}
			return;
		}
		case PhysicalOperatorType::DELIM_SCAN: {
			const auto &ds = static_cast<const PhysicalDelimScan &>(op);
			if (!op.children.empty() || ds.correlated_columns.empty() ||
				op.outputs.size() != ds.correlated_columns.size()) {
				throw InternalPlanInvariantException(
					"invalid correlated column width in PhysicalDelimScan");
			}
			if (!ds.delim_index.has_value()) {
				throw InternalPlanInvariantException(
					"unbound delim_index in PhysicalDelimScan");
			}
			auto delim_it = active_delim_outers.find(ds.delim_index->index);
			if (delim_it == active_delim_outers.end()) {
				throw InternalPlanInvariantException(
					"out-of-scope delim_index in PhysicalDelimScan");
			}
			const BindingSet &outer_avail = delim_it->second;
			const auto &outer_refs =
				(ds.delim_outer_bindings.size() == ds.correlated_columns.size())
					? ds.delim_outer_bindings
					: ds.correlated_columns;
			for (const auto &b : outer_refs) {
				if (outer_avail.count(ToBindingKey(b)) == 0) {
					throw InternalPlanInvariantException(
						"unresolved delim_outer_binding in PhysicalDelimScan");
				}
			}
			for (const auto &col : op.outputs) {
				if (!col.logical_type.IsValid()) {
					throw InternalPlanInvariantException(
						"unresolved output column type in PhysicalDelimScan");
				}
			}
			return;
		}
		case PhysicalOperatorType::MATERIALIZED_CTE: {
			const auto &cte = static_cast<const PhysicalMaterializedCTE &>(op);
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr) {
				throw InternalPlanInvariantException(
					"PhysicalMaterializedCTE expects two non-null children");
			}
			if (cte.output_bindings.empty()) {
				throw InternalPlanInvariantException(
					"PhysicalMaterializedCTE has empty output_bindings");
			}
			ValidatePhysicalPlanBindingsImpl(*op.children[0], active_cte_widths, active_delim_outers);
			BindingSet prod_avail = CollectOutputBindings(*op.children[0]);
			for (const auto &b : cte.output_bindings) {
				if (prod_avail.count(ToBindingKey(b)) == 0) {
					throw InternalPlanInvariantException(
						"unresolved output_binding in PhysicalMaterializedCTE");
				}
			}
			ScopedCteWidthEntry cte_scope(
				active_cte_widths, cte.table_index.index, cte.output_bindings.size());
			ValidatePhysicalPlanBindingsImpl(*op.children[1], active_cte_widths, active_delim_outers);
			return;
		}
		case PhysicalOperatorType::RECURSIVE_CTE: {
			const auto &rec = static_cast<const PhysicalRecursiveCTE &>(op);
			if (op.children.size() != 3 || op.children[0] == nullptr ||
				op.children[1] == nullptr || op.children[2] == nullptr) {
				throw InternalPlanInvariantException(
					"PhysicalRecursiveCTE expects three non-null children");
			}
			if (rec.output_bindings.empty() ||
				rec.output_bindings.size() != rec.recursive_output_bindings.size() ||
				(!rec.output_types.empty() &&
				 rec.output_types.size() != rec.output_bindings.size())) {
				throw InternalPlanInvariantException(
					"PhysicalRecursiveCTE branch output binding count mismatch");
			}
			for (const auto &lt : rec.output_types) {
				if (!lt.IsValid()) {
					throw InternalPlanInvariantException(
						"unresolved output_type in PhysicalRecursiveCTE");
				}
			}
			ValidatePhysicalPlanBindingsImpl(*op.children[0], active_cte_widths, active_delim_outers);
			BindingSet nr_avail = CollectOutputBindings(*op.children[0]);
			for (const auto &b : rec.output_bindings) {
				if (nr_avail.count(ToBindingKey(b)) == 0) {
					throw InternalPlanInvariantException(
						"unresolved non-recursive output_binding in PhysicalRecursiveCTE");
					}
			}
			{
				ScopedCteWidthEntry working_scope(
					active_cte_widths, rec.working_table_index.index, rec.output_bindings.size());
				ValidatePhysicalPlanBindingsImpl(*op.children[1], active_cte_widths, active_delim_outers);
				BindingSet rec_avail = CollectOutputBindings(*op.children[1]);
				for (const auto &b : rec.recursive_output_bindings) {
					if (rec_avail.count(ToBindingKey(b)) == 0) {
						throw InternalPlanInvariantException(
							"unresolved recursive_output_binding in PhysicalRecursiveCTE");
					}
				}
			}
			ScopedCteWidthEntry final_scope(
				active_cte_widths, rec.table_index.index, rec.output_bindings.size());
			ValidatePhysicalPlanBindingsImpl(*op.children[2], active_cte_widths, active_delim_outers);
			return;
		}
		case PhysicalOperatorType::CTE_SCAN: {
			const auto &scan = static_cast<const PhysicalCTEScan &>(op);
			if (!op.children.empty()) {
				throw InternalPlanInvariantException(
					"PhysicalCTEScan must be a leaf operator");
			}
			auto it = active_cte_widths.find(scan.cte_index.index);
			if (it == active_cte_widths.end()) {
				throw InternalPlanInvariantException(
					"out-of-scope cte_index in PhysicalCTEScan");
			}
			if (op.outputs.size() != it->second) {
				throw InternalPlanInvariantException(
					"PhysicalCTEScan output width does not match producer CTE");
			}
			for (const auto &col : op.outputs) {
				if (!col.logical_type.IsValid()) {
					throw InternalPlanInvariantException(
						"unresolved output column type in PhysicalCTEScan");
				}
			}
			return;
		}
		case PhysicalOperatorType::CROSS_PRODUCT: {
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr) {
				throw InternalPlanInvariantException(
					"PhysicalCrossProduct expects two non-null children");
			}
			BindingSet avail = CollectOutputBindings(*op.children[0]);
			BindingSet right_avail = CollectOutputBindings(*op.children[1]);
			avail.insert(right_avail.begin(), right_avail.end());
			for (const auto &col : op.outputs) {
				if (avail.count(ToBindingKey(col.binding)) == 0) {
					throw InternalPlanInvariantException(
						"unresolved output binding in PhysicalCrossProduct");
				}
			}
			return;
		}
	}
}

bool
PhysicalRootTypesCompatible(const core::LogicalType &expected,
							const core::LogicalType &actual) noexcept
{
	if (!expected.IsValid()) {
		return true;
	}
	if (!actual.IsValid()) {
		return false;
	}
	if (!expected.SameLogicalKind(actual)) {
		return false;
	}
	if (expected.StoragePhysicalType() != actual.StoragePhysicalType()) {
		return false;
	}
	if (expected.id == core::LogicalTypeId::DECIMAL) {
		return expected.precision == actual.precision && expected.scale == actual.scale;
	}
	if (expected.id == core::LogicalTypeId::BPCHAR &&
		expected.fixed_byte_len != actual.fixed_byte_len) {
		return false;
	}
	if (expected.IsStringLike() && expected.collation_tag != actual.collation_tag) {
		return false;
	}
	return true;
}

}  // namespace

void
CheckPhysicalPlanInvariants(const PhysicalOperator &root,
							InvariantLevel level,
							const char *stage_name)
{
	try {
		ValidatePhysicalPlan(root);
		if (level == InvariantLevel::Executable) {
			ValidatePhysicalPlanBindings(root);
			for (size_t i = 0; i < root.outputs.size(); ++i) {
				if (!root.outputs[i].logical_type.IsValid()) {
					throw InternalPlanInvariantException(
						"executable physical root output column " + std::to_string(i) +
						" has invalid LogicalType");
				}
			}
		}
	} catch (const InternalPlanInvariantException &ex) {
		if (stage_name != nullptr && stage_name[0] != '\0') {
			throw InternalPlanInvariantException(
				std::string("PhysicalPlanVerifier [") + stage_name + "]: " + ex.what());
		}
		throw;
	}
}

std::vector<core::LogicalType>
CapturePhysicalRootSchema(const PhysicalOperator &root)
{
	std::vector<core::LogicalType> types;
	types.reserve(root.outputs.size());
	for (const auto &col : root.outputs) {
		types.push_back(col.logical_type);
	}
	return types;
}

void
AssertPhysicalRootSchemaCompatible(const std::vector<core::LogicalType> &expected,
								   const std::vector<core::LogicalType> &actual,
								   const char *stage_name)
{
	if (expected.empty()) {
		return;
	}
	const std::string prefix = (stage_name != nullptr && stage_name[0] != '\0')
		? (std::string("PhysicalPlanVerifier [") + stage_name + "]: ")
		: std::string("PhysicalPlanVerifier: ");
	if (actual.empty()) {
		throw InternalPlanInvariantException(
			prefix + "root output schema became empty (expected " +
			std::to_string(expected.size()) + " columns)");
	}
	if (expected.size() != actual.size()) {
		throw InternalPlanInvariantException(
			prefix + "root output column count changed from " +
			std::to_string(expected.size()) + " to " + std::to_string(actual.size()));
	}
	for (size_t i = 0; i < expected.size(); ++i) {
		if (!PhysicalRootTypesCompatible(expected[i], actual[i])) {
			throw InternalPlanInvariantException(
				prefix + "root output column " + std::to_string(i) + " type changed from " +
				expected[i].ExactToString() + " to " + actual[i].ExactToString());
		}
	}
}

}  // namespace yaap
