#include "compiler/runtime_param_binding.hpp"

#include "expression/expression.hpp"

namespace pg_yaap::compiler_detail {

namespace {

using yaap::Expression;
using yaap::PhysicalFilter;
using yaap::PhysicalHashAggregate;
using yaap::PhysicalHashJoin;
using yaap::PhysicalLimit;
using yaap::PhysicalOperatorType;
using yaap::PhysicalOrderBy;
using yaap::PhysicalProjection;
using yaap::PhysicalRangeJoin;
using yaap::PhysicalTableScan;
using yaap::PhysicalTopN;
using yaap::PhysicalValuesScan;
using yaap::PhysicalWindow;

void
CollectParamsFromExpr(const yaap::Expression *expr, RuntimeParamCollector &collector)
{
	if (expr == nullptr)
		return;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_PARAM:
		case yaap::ExpressionType::BOUND_SQL_VALUE:
		{
			uint32_t slot = 0;
			yaap::core::LogicalType lt{};
			(void) collector.Bind(*expr, slot, lt);
			break;
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			for (const auto &ch : fn.children)
				CollectParamsFromExpr(ch.get(), collector);
			CollectParamsFromExpr(fn.filter_expr.get(), collector);
			break;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			const auto &conj = static_cast<const yaap::BoundConjunctionExpression &>(*expr);
			for (const auto &ch : conj.children)
				CollectParamsFromExpr(ch.get(), collector);
			break;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &cs = static_cast<const yaap::BoundCaseExpression &>(*expr);
			for (const auto &chk : cs.case_checks)
			{
				CollectParamsFromExpr(chk.when_expr.get(), collector);
				CollectParamsFromExpr(chk.then_expr.get(), collector);
			}
			CollectParamsFromExpr(cs.else_expr.get(), collector);
			break;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			const auto &cast = static_cast<const yaap::BoundCastExpression &>(*expr);
			CollectParamsFromExpr(cast.child.get(), collector);
			break;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto &agg = static_cast<const yaap::BoundAggregateExpression &>(*expr);
			for (const auto &ch : agg.children)
				CollectParamsFromExpr(ch.get(), collector);
			CollectParamsFromExpr(agg.filter_expr.get(), collector);
			for (const auto &ok : agg.order_by)
				CollectParamsFromExpr(ok.expr.get(), collector);
			for (const auto &da : agg.direct_args)
				CollectParamsFromExpr(da.get(), collector);
			break;
		}
		default:
			break;
	}
}

bool
ExprContainsRuntimeParam(const yaap::Expression *expr)
{
	if (expr == nullptr)
		return false;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_PARAM:
		case yaap::ExpressionType::BOUND_SQL_VALUE:
			return true;
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			for (const auto &ch : fn.children)
				if (ExprContainsRuntimeParam(ch.get()))
					return true;
			return ExprContainsRuntimeParam(fn.filter_expr.get());
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			const auto &conj = static_cast<const yaap::BoundConjunctionExpression &>(*expr);
			for (const auto &ch : conj.children)
				if (ExprContainsRuntimeParam(ch.get()))
					return true;
			return false;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &cs = static_cast<const yaap::BoundCaseExpression &>(*expr);
			for (const auto &chk : cs.case_checks)
			{
				if (ExprContainsRuntimeParam(chk.when_expr.get()) ||
				    ExprContainsRuntimeParam(chk.then_expr.get()))
					return true;
			}
			return ExprContainsRuntimeParam(cs.else_expr.get());
		}
		case yaap::ExpressionType::BOUND_CAST:
			return ExprContainsRuntimeParam(
				static_cast<const yaap::BoundCastExpression &>(*expr).child.get());
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto &agg = static_cast<const yaap::BoundAggregateExpression &>(*expr);
			for (const auto &ch : agg.children)
				if (ExprContainsRuntimeParam(ch.get()))
					return true;
			if (ExprContainsRuntimeParam(agg.filter_expr.get()))
				return true;
			for (const auto &ok : agg.order_by)
				if (ExprContainsRuntimeParam(ok.expr.get()))
					return true;
			for (const auto &da : agg.direct_args)
				if (ExprContainsRuntimeParam(da.get()))
					return true;
			return false;
		}
		default:
			return false;
	}
}

}  // namespace

void
CollectParamsFromPlan(const yaap::PhysicalOperator *op, RuntimeParamCollector &collector)
{
	if (op == nullptr)
		return;
	switch (op->type)
	{
		case PhysicalOperatorType::TABLE_SCAN:
		{
			const auto &scan = static_cast<const PhysicalTableScan &>(*op);
			for (const Expression *e : scan.filters)
				CollectParamsFromExpr(e, collector);
			if (scan.access_path.IsIndexOrBitmap())
			{
				for (const auto &kb : scan.access_path.index_keys)
					for (const Expression *arg : kb.args)
						CollectParamsFromExpr(arg, collector);
				for (const auto &bn : scan.access_path.bitmap_nodes)
					for (const auto &kb : bn.keys)
						for (const Expression *arg : kb.args)
							CollectParamsFromExpr(arg, collector);
			}
			break;
		}
		case PhysicalOperatorType::PROJECTION:
		{
			const auto &proj = static_cast<const PhysicalProjection &>(*op);
			for (const Expression *e : proj.select_list)
				CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::FILTER:
		{
			const auto &flt = static_cast<const PhysicalFilter &>(*op);
			for (const Expression *e : flt.expressions)
				CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::HASH_JOIN:
		{
			const auto &join = static_cast<const PhysicalHashJoin &>(*op);
			for (const Expression *e : join.conditions)
				CollectParamsFromExpr(e, collector);
			for (const auto &kp : join.left_key_projections)
				CollectParamsFromExpr(kp.expr, collector);
			for (const auto &kp : join.right_key_projections)
				CollectParamsFromExpr(kp.expr, collector);
			break;
		}
		case PhysicalOperatorType::RANGE_JOIN:
		{
			const auto &rj = static_cast<const PhysicalRangeJoin &>(*op);
			for (const Expression *e : rj.residual_filters)
				CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::HASH_GROUP_BY:
		{
			const auto &agg = static_cast<const PhysicalHashAggregate &>(*op);
			for (const auto &pp : agg.pre_projections)
				CollectParamsFromExpr(pp.expr, collector);
			for (const Expression *e : agg.groups)
				CollectParamsFromExpr(e, collector);
			for (const Expression *e : agg.expressions)
				CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::WINDOW:
		{
			const auto &win = static_cast<const PhysicalWindow &>(*op);
			for (const auto &pp : win.pre_projections)
				CollectParamsFromExpr(pp.expr, collector);
			for (const Expression *e : win.partitions)
				CollectParamsFromExpr(e, collector);
			for (const Expression *e : win.orders)
				CollectParamsFromExpr(e, collector);
			for (const auto &we : win.window_exprs)
			{
				for (const Expression *e : we.args)
					CollectParamsFromExpr(e, collector);
				CollectParamsFromExpr(we.filter_expr, collector);
			}
			break;
		}
		case PhysicalOperatorType::VALUES_SCAN:
		{
			const auto &vals = static_cast<const PhysicalValuesScan &>(*op);
			for (const auto &row : vals.rows)
				for (const Expression *e : row)
					CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::LIMIT:
		{
			const auto &lim = static_cast<const PhysicalLimit &>(*op);
			CollectParamsFromExpr(yaap::core::UnwrapLimitCoercionExpr(lim.limit_count), collector);
			CollectParamsFromExpr(yaap::core::UnwrapLimitCoercionExpr(lim.limit_offset), collector);
			break;
		}
		case PhysicalOperatorType::TOP_N:
		{
			const auto &tn = static_cast<const PhysicalTopN &>(*op);
			for (const auto &pp : tn.pre_projections)
				CollectParamsFromExpr(pp.expr, collector);
			for (const Expression *e : tn.orders)
				CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::ORDER_BY:
		{
			const auto &ord = static_cast<const PhysicalOrderBy &>(*op);
			for (const Expression *e : ord.orders)
				CollectParamsFromExpr(e, collector);
			CollectParamsFromExpr(yaap::core::UnwrapLimitCoercionExpr(ord.limit_count), collector);
			CollectParamsFromExpr(yaap::core::UnwrapLimitCoercionExpr(ord.limit_offset), collector);
			break;
		}
		default:
			break;
	}
	for (const auto &ch : op->children)
		CollectParamsFromPlan(ch.get(), collector);
}

bool
PlanRequiresRuntimeCompile(const yaap::PhysicalOperator *op)
{
	if (op == nullptr)
		return false;
	if (op->type == PhysicalOperatorType::RECURSIVE_CTE)
		return true;
	if (op->type == PhysicalOperatorType::TABLE_SCAN)
	{
		const auto &scan = static_cast<const PhysicalTableScan &>(*op);
		if (scan.is_partitioned)
		{
			for (const Expression *f : scan.filters)
				if (ExprContainsRuntimeParam(f))
					return true;
		}
	}
	for (const auto &ch : op->children)
		if (PlanRequiresRuntimeCompile(ch.get()))
			return true;
	return false;
}

bool
RuntimeParamCollector::Bind(const yaap::Expression &expr,
                            uint32_t &out_slot_idx,
                            yaap::core::LogicalType &out_type)
{
	yaap::core::RuntimeParamSpec spec{};
	if (expr.type == yaap::ExpressionType::BOUND_PARAM)
	{
		const auto *p = static_cast<const yaap::BoundParamExpression *>(&expr);
		if (!p->IsExtern())
			return false;
		spec.kind = yaap::core::RuntimeParamSourceKind::PARAM_EXTERN;
		spec.param_id_or_op = p->param_id;
		spec.host_type_tag = p->type_tag;
		spec.typmod = p->typmod;
		spec.collation_tag = p->collation_tag;
		spec.target_type = p->return_type;
	}
	else if (expr.type == yaap::ExpressionType::BOUND_SQL_VALUE)
	{
		const auto *sv = static_cast<const yaap::BoundSqlValueExpression *>(&expr);
		spec.kind = yaap::core::RuntimeParamSourceKind::SQL_VALUE_FUNC;
		spec.param_id_or_op = sv->op_tag;
		spec.host_type_tag = sv->type_tag;
		spec.typmod = sv->typmod;
		spec.collation_tag = 0;
		spec.target_type = sv->return_type;
	}
	else
	{
		return false;
	}

	if (!spec.target_type.IsValid())
		return false;
	/* Normalize BPCHAR runtime parameters to STRING bank so multi-byte UTF-8
	 * values never truncate into single-byte INT8 bank. */
	if (spec.target_type.id == yaap::core::LogicalTypeId::BPCHAR &&
	    spec.target_type.IsSingleByteChar())
		spec.target_type.flags &= ~yaap::core::kFlagBpcharSingleByte;

	for (const auto &existing : specs)
	{
		if (existing.kind == spec.kind &&
		    existing.param_id_or_op == spec.param_id_or_op &&
		    existing.host_type_tag == spec.host_type_tag &&
		    existing.typmod == spec.typmod &&
		    existing.collation_tag == spec.collation_tag &&
		    existing.target_type.ExactEquals(spec.target_type))
		{
			out_slot_idx = existing.slot_idx;
			out_type = existing.target_type;
			return true;
		}
	}

	if (specs.size() >= UINT16_MAX)
		return false;
	spec.slot_idx = static_cast<uint16_t>(specs.size());
	specs.push_back(spec);
	out_slot_idx = spec.slot_idx;
	out_type = spec.target_type;
	return true;
}

}  // namespace pg_yaap::compiler_detail
