#include "optimizer/physical/physical_plan_validator.hpp"

#include "optimizer/analysis/binding_analysis.hpp"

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
	if (expression->type == ExpressionType::BOUND_SUBQUERY ||
		expression->type == ExpressionType::OPAQUE) {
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
		   static_cast<const PhysicalProjection &>(op).is_onetime_gate;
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
				if (static_cast<const PhysicalProjection *>(cur)->is_onetime_gate)
					return true;
				if (cur->children.size() != 1 || cur->children[0] == nullptr)
					return false;
				cur = cur->children[0].get();
				continue;
			case PhysicalOperatorType::FILTER:
				if (cur->children.size() != 1 || cur->children[0] == nullptr)
					return false;
				cur = cur->children[0].get();
				continue;
			case PhysicalOperatorType::CROSS_PRODUCT:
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
				if (hj->join_type == JOIN_INNER)
				{
					return cur->children[1] != nullptr &&
						   IsPhysicalDummyGateSubtree(cur->children[0].get()) &&
						   IsPhysicalDummyGateSubtree(cur->children[1].get());
				}
				if (hj->join_type == JOIN_SEMI ||
					hj->join_type == JOIN_ANTI ||
					hj->join_type == JOIN_MARK ||
					hj->join_type == JOIN_SINGLE)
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

bool
PhysicalExprListHasPlanTimeFalseOrNull(const std::vector<Expression *> &exprs) noexcept
{
	for (const Expression *e : exprs)
	{
		if (e == nullptr || e->type != ExpressionType::BOUND_CONSTANT)
			continue;
		const auto *c = static_cast<const BoundConstantExpression *>(e);
		if (c->IsFromRuntimeContradiction() || (c->IsRuntimeDerived() && !c->IsFromNotNullTest()))
			continue;
		if (c->IsNull())
			return true;
		if (c->return_type.id == core::LogicalTypeId::BOOLEAN &&
			((c->val.HasInt64() && c->val.GetInt64() == 0) ||
			 c->Text() == "false" || c->Text() == "FALSE" || c->Text() == "f" || c->Text() == "0"))
		{
			return true;
		}
	}
	return false;
}

bool
IsPhysicalPlanTimePullUpEmpty(const PhysicalOperator &op) noexcept
{
	switch (op.type)
	{
		case PhysicalOperatorType::LIMIT:
		case PhysicalOperatorType::WINDOW:
		case PhysicalOperatorType::DISTINCT:
		case PhysicalOperatorType::HASH_GROUP_BY:
		case PhysicalOperatorType::SET_OPERATION:
		case PhysicalOperatorType::MATERIALIZED_CTE:
		case PhysicalOperatorType::RECURSIVE_CTE:
			return false;
		case PhysicalOperatorType::VALUES_SCAN:
			return static_cast<const PhysicalValuesScan &>(op).rows.empty();
		case PhysicalOperatorType::TABLE_SCAN:
			return PhysicalExprListHasPlanTimeFalseOrNull(
				static_cast<const PhysicalTableScan &>(op).filters);
		case PhysicalOperatorType::FILTER:
		{
			const auto &flt = static_cast<const PhysicalFilter &>(op);
			if (PhysicalExprListHasPlanTimeFalseOrNull(flt.expressions))
				return true;
			return flt.children.size() == 1 && flt.children[0] != nullptr &&
				   IsPhysicalPlanTimePullUpEmpty(*flt.children[0]);
		}
		case PhysicalOperatorType::PROJECTION:
		case PhysicalOperatorType::ORDER_BY:
		case PhysicalOperatorType::EXPAND_ROWS:
			return op.children.size() == 1 && op.children[0] != nullptr &&
				   IsPhysicalPlanTimePullUpEmpty(*op.children[0]);
		case PhysicalOperatorType::CROSS_PRODUCT:
			return op.children.size() == 2 && op.children[0] != nullptr && op.children[1] != nullptr &&
				   (IsPhysicalPlanTimePullUpEmpty(*op.children[0]) ||
					IsPhysicalPlanTimePullUpEmpty(*op.children[1]));
		case PhysicalOperatorType::HASH_JOIN:
		{
			const auto &hj = static_cast<const PhysicalHashJoin &>(op);
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr)
				return false;
			if (hj.join_type == JOIN_INNER &&
				PhysicalExprListHasPlanTimeFalseOrNull(hj.conditions))
				return true;
			const bool l_empty = IsPhysicalPlanTimePullUpEmpty(*op.children[0]);
			const bool r_empty = IsPhysicalPlanTimePullUpEmpty(*op.children[1]);
			if (hj.join_type == JOIN_INNER || hj.join_type == JOIN_SEMI)
				return l_empty || r_empty;
			if (hj.join_type == JOIN_LEFT || hj.join_type == JOIN_ANTI ||
				hj.join_type == JOIN_MARK || hj.join_type == JOIN_SINGLE)
				return l_empty;
			if (hj.join_type == JOIN_RIGHT)
				return r_empty;
			if (hj.join_type == JOIN_FULL)
				return l_empty && r_empty;
			return false;
		}
		default:
			return false;
	}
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
		case PhysicalOperatorType::HASH_GROUP_BY: {
			const auto &aggregate = static_cast<const PhysicalHashAggregate &>(op);
			VerifyNoUnloweredExpressions(aggregate.groups, "PhysicalHashAggregate.groups");
			VerifyNoUnloweredExpressions(aggregate.expressions, "PhysicalHashAggregate.expressions", true);
			break;
		}
		case PhysicalOperatorType::ORDER_BY: {
			const auto &order = static_cast<const PhysicalOrderBy &>(op);
			VerifyNoUnloweredExpressions(order.orders, "PhysicalOrderBy.orders");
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

}  // namespace

void
ValidatePhysicalPlanBindings(const PhysicalOperator &op)
{
	for (const auto &child : op.children) {
		if (child != nullptr) {
			ValidatePhysicalPlanBindings(*child);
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
			BindingSet left_avail = (op.children.size() > 0 && op.children[0] != nullptr)
				? CollectOutputBindings(*op.children[0])
				: BindingSet{};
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
			return;
		}
		case PhysicalOperatorType::SET_OPERATION:
		case PhysicalOperatorType::DELIM_SCAN:
		case PhysicalOperatorType::MATERIALIZED_CTE:
		case PhysicalOperatorType::RECURSIVE_CTE:
		case PhysicalOperatorType::CTE_SCAN:
		case PhysicalOperatorType::CROSS_PRODUCT:
			return;
	}
}

}  // namespace yaap
