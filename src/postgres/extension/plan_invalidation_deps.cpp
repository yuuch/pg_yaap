#include "plan_invalidation_deps.hpp"

#include <algorithm>
#include <cstring>

#include "expression/expression.hpp"
#include "optimizer_registry.hpp"
#include "physical/physical_plan.hpp"
#include "postgres/catalog/pg_access_path.hpp"
#include "postgres/functions/function_binder.hpp"

namespace pg_yaap {

namespace {

struct PlanDepCollector {
	const yaap::core::TypeRegistry &type_registry;
	PgPlanHostMetadata &host_meta;
	bool requires_leader_only = false;
};

void
CollectLogicalTypeDeps(const yaap::core::LogicalType &lt, PlanDepCollector &ctx)
{
	if (!lt.IsValid())
		return;
	if (lt.collation_tag != 0)
		AppendUniquePlanOid(ctx.host_meta.inval_collation_oids, lt.collation_tag);
	if (lt.id == yaap::core::LogicalTypeId::EXTERNAL && lt.ext_handle != yaap::core::kInvalidTypeHandle)
	{
		const auto *ext = ctx.type_registry.Find(lt.ext_handle);
		if (ext != nullptr && ext->host_type_tag != 0)
			AppendUniquePlanOid(ctx.host_meta.inval_type_oids, ext->host_type_tag);
	}
}

void
CollectExprPlanDeps(const yaap::Expression *expr, PlanDepCollector &ctx)
{
	if (expr == nullptr)
		return;
	CollectLogicalTypeDeps(expr->return_type, ctx);
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			if (fn.bound_fn.properties.placement == yaap::core::ExecutionPlacement::LEADER_ONLY)
				ctx.requires_leader_only = true;
			if (fn.bound_fn.provider == yaap::core::FunctionProviderKind::HOST_ADAPTER)
			{
				const auto *data = fn.bound_fn.host_payload.data();
				const size_t len = fn.bound_fn.host_payload.size();
				if (yaap::postgres::IsPgScalarFuncPayload(data, len))
				{
					yaap::postgres::PgFuncBindingPayload payload{};
					std::memcpy(&payload, data, sizeof(payload));
					AppendUniquePlanOid(ctx.host_meta.inval_func_oids, payload.func_oid);
					if (payload.skip_acl_check == 0)
						AppendUniquePlanOid(ctx.host_meta.acl_check_func_oids, payload.func_oid);
				}
				else if (yaap::postgres::IsPgScalarArrayOpPayload(data, len))
				{
					yaap::postgres::PgScalarArrayOpPayload payload{};
					std::memcpy(&payload, data, sizeof(payload));
					AppendUniquePlanOid(ctx.host_meta.inval_func_oids, payload.op_func_oid);
					if (payload.skip_acl_check == 0)
						AppendUniquePlanOid(ctx.host_meta.acl_check_func_oids, payload.op_func_oid);
				}
			}
			for (const auto &ch : fn.children)
				CollectExprPlanDeps(ch.get(), ctx);
			break;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto &agg = static_cast<const yaap::BoundAggregateExpression &>(*expr);
			for (const auto &ch : agg.children)
				CollectExprPlanDeps(ch.get(), ctx);
			if (agg.filter_expr)
				CollectExprPlanDeps(agg.filter_expr.get(), ctx);
			for (const auto &ok : agg.order_by)
			{
				if (ok.collation_tag != 0)
					AppendUniquePlanOid(ctx.host_meta.inval_collation_oids, ok.collation_tag);
				CollectExprPlanDeps(ok.expr.get(), ctx);
			}
			for (const auto &da : agg.direct_args)
				CollectExprPlanDeps(da.get(), ctx);
			break;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			const auto &conj = static_cast<const yaap::BoundConjunctionExpression &>(*expr);
			for (const auto &ch : conj.children)
				CollectExprPlanDeps(ch.get(), ctx);
			break;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &c = static_cast<const yaap::BoundCaseExpression &>(*expr);
			for (const auto &chk : c.case_checks)
			{
				CollectExprPlanDeps(chk.when_expr.get(), ctx);
				CollectExprPlanDeps(chk.then_expr.get(), ctx);
			}
			CollectExprPlanDeps(c.else_expr.get(), ctx);
			break;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			const auto &cast = static_cast<const yaap::BoundCastExpression &>(*expr);
			if (cast.bound_fn.properties.placement == yaap::core::ExecutionPlacement::LEADER_ONLY)
				ctx.requires_leader_only = true;
			if (cast.bound_fn.provider == yaap::core::FunctionProviderKind::HOST_ADAPTER &&
				yaap::postgres::IsPgScalarFuncPayload(
					cast.bound_fn.host_payload.data(), cast.bound_fn.host_payload.size()))
			{
				yaap::postgres::PgFuncBindingPayload payload{};
				std::memcpy(&payload, cast.bound_fn.host_payload.data(), sizeof(payload));
				AppendUniquePlanOid(ctx.host_meta.inval_func_oids, payload.func_oid);
				if (payload.skip_acl_check == 0)
					AppendUniquePlanOid(ctx.host_meta.acl_check_func_oids, payload.func_oid);
			}
			CollectExprPlanDeps(cast.child.get(), ctx);
			break;
		}
		case yaap::ExpressionType::BOUND_PARAM:
		{
			const auto &p = static_cast<const yaap::BoundParamExpression &>(*expr);
			AppendUniquePlanOid(ctx.host_meta.inval_type_oids, p.type_tag);
			AppendUniquePlanOid(ctx.host_meta.inval_collation_oids, p.collation_tag);
			break;
		}
		case yaap::ExpressionType::BOUND_SQL_VALUE:
		{
			const auto &sv = static_cast<const yaap::BoundSqlValueExpression &>(*expr);
			AppendUniquePlanOid(ctx.host_meta.inval_type_oids, sv.type_tag);
			break;
		}
		default:
			break;
	}
}

void
CollectOptimizerPlanDepsImpl(const yaap::PhysicalOperator *op, PlanDepCollector &ctx)
{
	if (op == nullptr)
		return;
	switch (op->type)
	{
		case yaap::PhysicalOperatorType::TABLE_SCAN:
		{
			const auto &scan = static_cast<const yaap::PhysicalTableScan &>(*op);
			AppendUniquePlanOid(ctx.host_meta.relation_oids, static_cast<uint32_t>(scan.relid));
			for (const auto &leaf : scan.partitions)
				AppendUniquePlanOid(ctx.host_meta.relation_oids, static_cast<uint32_t>(leaf.relid));
			for (const auto &ct : scan.column_types)
				CollectLogicalTypeDeps(ct.logical_type, ctx);
			for (const yaap::Expression *e : scan.filters)
				CollectExprPlanDeps(e, ctx);
			if (scan.access_path.IsIndexOrBitmap())
			{
				auto collect_key_deps = [&](const yaap::IndexScanKeyBound &kb) {
					if (const auto *hkb = yaap::postgres::ExtractPgIndexKeyBinding(kb); hkb != nullptr)
					{
						AppendUniquePlanOid(ctx.host_meta.inval_func_oids, hkb->op_func_oid);
						AppendUniquePlanOid(ctx.host_meta.acl_check_func_oids, hkb->op_func_oid);
						AppendUniquePlanOid(ctx.host_meta.inval_type_oids, hkb->rhs_type_oid);
						AppendUniquePlanOid(ctx.host_meta.inval_type_oids, hkb->array_type_oid);
						AppendUniquePlanOid(ctx.host_meta.inval_type_oids, hkb->subtype_oid);
						AppendUniquePlanOid(ctx.host_meta.inval_collation_oids, hkb->collation_oid);
					}
					for (const yaap::Expression *arg : kb.args)
						CollectExprPlanDeps(arg, ctx);
				};
				AppendUniquePlanOid(ctx.host_meta.relation_oids, scan.access_path.index_id);
				for (uint32_t pid : scan.access_path.partition_index_ids)
					AppendUniquePlanOid(ctx.host_meta.relation_oids, pid);
				for (const auto &kb : scan.access_path.index_keys)
					collect_key_deps(kb);
				for (const auto &bn : scan.access_path.bitmap_nodes)
				{
					AppendUniquePlanOid(ctx.host_meta.relation_oids, bn.index_id);
					for (uint32_t pid : bn.partition_index_ids)
						AppendUniquePlanOid(ctx.host_meta.relation_oids, pid);
					for (const auto &kb : bn.keys)
						collect_key_deps(kb);
				}
			}
			break;
		}
		case yaap::PhysicalOperatorType::HEAP_FETCH:
		{
			const auto &hf = static_cast<const yaap::PhysicalHeapFetch &>(*op);
			AppendUniquePlanOid(ctx.host_meta.relation_oids, static_cast<uint32_t>(hf.relid));
			for (const auto &leaf : hf.partitions)
				AppendUniquePlanOid(ctx.host_meta.relation_oids, static_cast<uint32_t>(leaf.relid));
			for (const auto &ct : hf.column_types)
				CollectLogicalTypeDeps(ct.logical_type, ctx);
			break;
		}
		case yaap::PhysicalOperatorType::DUMMY_SCAN:
			break;
		case yaap::PhysicalOperatorType::VALUES_SCAN:
		{
			const auto &values = static_cast<const yaap::PhysicalValuesScan &>(*op);
			for (const auto &row : values.rows)
			{
				for (const yaap::Expression *e : row)
					CollectExprPlanDeps(e, ctx);
			}
			break;
		}
		case yaap::PhysicalOperatorType::PROJECTION:
		{
			const auto &proj = static_cast<const yaap::PhysicalProjection &>(*op);
			for (const yaap::Expression *e : proj.select_list)
				CollectExprPlanDeps(e, ctx);
			break;
		}
		case yaap::PhysicalOperatorType::FILTER:
		{
			const auto &filter = static_cast<const yaap::PhysicalFilter &>(*op);
			for (const yaap::Expression *e : filter.expressions)
				CollectExprPlanDeps(e, ctx);
			break;
		}
		case yaap::PhysicalOperatorType::DISTINCT:
		{
			const auto &distinct = static_cast<const yaap::PhysicalDistinct &>(*op);
			for (const yaap::Expression *e : distinct.expressions)
				CollectExprPlanDeps(e, ctx);
			break;
		}
		case yaap::PhysicalOperatorType::LIMIT:
		{
			const auto &limit = static_cast<const yaap::PhysicalLimit &>(*op);
			CollectExprPlanDeps(limit.limit_count, ctx);
			CollectExprPlanDeps(limit.limit_offset, ctx);
			break;
		}
		case yaap::PhysicalOperatorType::TOP_N:
		{
			const auto &topn = static_cast<const yaap::PhysicalTopN &>(*op);
			for (const auto &pp : topn.pre_projections)
			{
				CollectLogicalTypeDeps(pp.logical_type, ctx);
				CollectExprPlanDeps(pp.expr, ctx);
			}
			for (const yaap::Expression *e : topn.orders)
				CollectExprPlanDeps(e, ctx);
			break;
		}
		case yaap::PhysicalOperatorType::EXPAND_ROWS:
		{
			const auto &expand = static_cast<const yaap::PhysicalExpandRows &>(*op);
			CollectExprPlanDeps(expand.repeat_count, ctx);
			break;
		}
		case yaap::PhysicalOperatorType::WINDOW:
		{
			const auto &win = static_cast<const yaap::PhysicalWindow &>(*op);
			for (const auto &pp : win.pre_projections)
			{
				CollectLogicalTypeDeps(pp.logical_type, ctx);
				CollectExprPlanDeps(pp.expr, ctx);
			}
			for (const auto &we : win.window_exprs)
			{
				for (const yaap::Expression *e : we.args)
					CollectExprPlanDeps(e, ctx);
				if (we.filter_expr != nullptr)
					CollectExprPlanDeps(we.filter_expr, ctx);
			}
			for (const yaap::Expression *e : win.partitions)
				CollectExprPlanDeps(e, ctx);
			for (const yaap::Expression *e : win.orders)
				CollectExprPlanDeps(e, ctx);
			break;
		}
		case yaap::PhysicalOperatorType::CROSS_PRODUCT:
			break;
		case yaap::PhysicalOperatorType::HASH_JOIN:
		{
			const auto &join = static_cast<const yaap::PhysicalHashJoin &>(*op);
			for (const auto &kp : join.left_key_projections)
			{
				CollectLogicalTypeDeps(kp.logical_type, ctx);
				CollectExprPlanDeps(kp.expr, ctx);
			}
			for (const auto &kp : join.right_key_projections)
			{
				CollectLogicalTypeDeps(kp.logical_type, ctx);
				CollectExprPlanDeps(kp.expr, ctx);
			}
			for (const yaap::Expression *e : join.conditions)
				CollectExprPlanDeps(e, ctx);
			break;
		}
		case yaap::PhysicalOperatorType::RANGE_JOIN:
		{
			const auto &rj = static_cast<const yaap::PhysicalRangeJoin &>(*op);
			for (const auto &rp : rj.range_preds)
			{
				if (rp.collation_tag != 0)
					AppendUniquePlanOid(ctx.host_meta.inval_collation_oids, rp.collation_tag);
				CollectExprPlanDeps(rp.probe_expr, ctx);
				CollectExprPlanDeps(rp.build_expr, ctx);
			}
			for (const yaap::Expression *e : rj.residual_filters)
				CollectExprPlanDeps(e, ctx);
			break;
		}
		case yaap::PhysicalOperatorType::HASH_GROUP_BY:
		{
			const auto &agg = static_cast<const yaap::PhysicalHashAggregate &>(*op);
			for (const auto &pp : agg.pre_projections)
			{
				CollectLogicalTypeDeps(pp.logical_type, ctx);
				CollectExprPlanDeps(pp.expr, ctx);
			}
			for (const yaap::Expression *e : agg.groups)
				CollectExprPlanDeps(e, ctx);
			for (const yaap::Expression *e : agg.expressions)
				CollectExprPlanDeps(e, ctx);
			break;
		}
		case yaap::PhysicalOperatorType::ORDER_BY:
		{
			const auto &ord = static_cast<const yaap::PhysicalOrderBy &>(*op);
			for (const yaap::Expression *e : ord.orders)
				CollectExprPlanDeps(e, ctx);
			CollectExprPlanDeps(ord.limit_count, ctx);
			CollectExprPlanDeps(ord.limit_offset, ctx);
			break;
		}
		default:
			break;
	}
	for (const auto &child : op->children)
		CollectOptimizerPlanDepsImpl(child.get(), ctx);
}

}  // namespace

void
AppendUniquePlanOid(std::vector<uint32_t> &dst, uint32_t oid)
{
	if (oid == 0)
		return;
	if (std::find(dst.begin(), dst.end(), oid) == dst.end())
		dst.push_back(oid);
}

bool
CollectOptimizerPlanDeps(const yaap::PhysicalPlan &plan,
                         PgPlanHostMetadata &host_meta)
{
	PlanDepCollector ctx{plan.type_registry, host_meta, false};
	CollectOptimizerPlanDepsImpl(plan.root.get(), ctx);
	return ctx.requires_leader_only;
}

}  // namespace pg_yaap
