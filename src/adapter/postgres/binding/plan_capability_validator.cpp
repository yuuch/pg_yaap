#include "adapter/postgres/binding/plan_capability_validator.hpp"
#include "adapter/postgres/types/pg_edge_codec.hpp"
#include "types/external_type.hpp"

#include <string>

namespace yaap::adapter::postgres {

using yaap::core::LogicalType;
using yaap::core::LogicalTypeId;
using yaap::core::PhysicalType;
using yaap::core::TypeRegistry;

namespace {

constexpr size_t kMaxDistinctAggsPerGroupBy = 8;

inline CapabilityValidationResult
Reject(std::string msg)
{
	return CapabilityValidationResult{false, std::move(msg)};
}

inline bool
IsStructuralControlFunction(const yaap::BoundFunctionExpression &fn) noexcept
{
	return fn.function_name == "coalesce";
}

CapabilityValidationResult
ValidateExpression(const yaap::Expression *expr)
{
	if (expr == nullptr)
		return Reject("null expression node");
	if (expr->type == yaap::ExpressionType::OPAQUE ||
		expr->type == yaap::ExpressionType::BOUND_SUBQUERY)
		return Reject("unsupported expression type (OPAQUE or BOUND_SUBQUERY)");
	if (!expr->return_type.IsValid())
		return Reject("expression missing bound LogicalType");

	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		case yaap::ExpressionType::BOUND_CONSTANT:
			return {true, ""};
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			if (!IsStructuralControlFunction(fn) && !fn.bound_fn.IsValid())
				return Reject("unbound scalar function: " + fn.function_name);
			for (const auto &ch : fn.children)
			{
				auto r = ValidateExpression(ch.get());
				if (!r.supported)
					return r;
			}
			return {true, ""};
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto &agg = static_cast<const yaap::BoundAggregateExpression &>(*expr);
			if (!agg.bound_agg.IsValid())
				return Reject("unsupported aggregate kind: " + agg.function_name);
			for (const auto &ch : agg.children)
			{
				auto r = ValidateExpression(ch.get());
				if (!r.supported)
					return r;
			}
			return {true, ""};
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			const auto &conj = static_cast<const yaap::BoundConjunctionExpression &>(*expr);
			for (const auto &ch : conj.children)
			{
				auto r = ValidateExpression(ch.get());
				if (!r.supported)
					return r;
			}
			return {true, ""};
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &c = static_cast<const yaap::BoundCaseExpression &>(*expr);
			if (c.case_checks.empty())
				return Reject("empty CASE expression");
			for (const auto &chk : c.case_checks)
			{
				auto rw = ValidateExpression(chk.when_expr.get());
				if (!rw.supported)
					return rw;
				auto rt = ValidateExpression(chk.then_expr.get());
				if (!rt.supported)
					return rt;
			}
			if (c.else_expr)
			{
				auto re = ValidateExpression(c.else_expr.get());
				if (!re.supported)
					return re;
			}
			return {true, ""};
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			const auto &cast = static_cast<const yaap::BoundCastExpression &>(*expr);
			if (!cast.bound_fn.IsValid())
				return Reject("unbound cast expression");
			return ValidateExpression(cast.child.get());
		}
		default:
			return Reject("unrecognized expression variant");
	}
}

inline bool
IsHashJoinKeySupportedType(const LogicalType &t) noexcept
{
	return t.IsValid() &&
		   (t.SupportsByteHashEq() || t.IsNumericOrInt() || t.IsFloatingPoint() || t.IsStringLike());
}

inline bool
IsOrderableOutputType(const LogicalType &t) noexcept
{
	if (!t.IsValid())
		return false;
	if (t.SupportsByteOrder())
		return true;
	/* Non-C deterministic locale strings sort via PG varstr_cmp / tuplesort */
	if (t.id == LogicalTypeId::VARCHAR || t.id == LogicalTypeId::BPCHAR)
		return t.SupportsByteHashEq();
	return t.id == LogicalTypeId::DECIMAL || t.IsFloatingPoint();
}

inline bool
IsIntOrDecimalAggInput(const LogicalType &t) noexcept
{
	return t.IsValid() && (t.IsIntegral() || t.id == LogicalTypeId::DECIMAL);
}

inline bool
IsMinMaxSupportedType(const LogicalType &t) noexcept
{
	if (!t.IsValid())
		return false;
	if (t.id == LogicalTypeId::VARCHAR || t.id == LogicalTypeId::BPCHAR)
	{
		/* Executor MIN_STRING/MAX_STRING compares via PgEdgeCodec::CompareTextDefaultCollation (varstr_cmp). */
		return t.SupportsByteOrder() ||
			   (t.SupportsByteHashEq() &&
				(t.collation_tag == 0 ||
				 t.collation_tag == static_cast<uint32_t>(PgEdgeCodec::PgDefaultCollationOid())));
	}
	return t.IsIntegral() ||
		   t.id == LogicalTypeId::UINTEGER ||
		   t.id == LogicalTypeId::DECIMAL ||
		   t.id == LogicalTypeId::DATE ||
		   t.id == LogicalTypeId::TIME ||
		   t.id == LogicalTypeId::TIMESTAMP ||
		   t.id == LogicalTypeId::TIMESTAMPTZ;
}

CapabilityValidationResult
ValidateTableScan(const yaap::PhysicalTableScan &scan)
{
	if (scan.relid == 0)
		return Reject("table scan relid is invalid");

	for (const yaap::ProjectionIndex &proj : scan.projected_columns)
	{
		if (proj.index >= scan.column_types.size())
			return Reject("projected column index out of range");
		const LogicalType &lt = scan.column_types[proj.index].logical_type;
		if (!lt.IsValid() || !lt.IsPassThroughSafe())
			return Reject("table scan projects unsupported column type");
	}
	for (const yaap::Expression *f : scan.filters)
	{
		auto r = ValidateExpression(f);
		if (!r.supported)
			return r;
	}
	return {true, ""};
}

CapabilityValidationResult
ValidateHashAggregate(const yaap::PhysicalHashAggregate &agg)
{
	for (const yaap::Expression *g : agg.groups)
	{
		auto r = ValidateExpression(g);
		if (!r.supported)
			return r;
		if (!g->return_type.SupportsByteHashEq())
			return Reject("GROUP BY key type lacks deterministic hash equality: " +
						  g->return_type.ToString());
	}

	size_t distinct_count = 0;
	for (const yaap::Expression *e : agg.expressions)
	{
		auto r = ValidateExpression(e);
		if (!r.supported)
			return r;
		if (e->type != yaap::ExpressionType::BOUND_AGGREGATE)
			return Reject("aggregate node contains non-aggregate expression");
		const auto &ba = static_cast<const yaap::BoundAggregateExpression &>(*e);
		if (ba.is_distinct)
		{
			if (!ba.bound_agg.IsCount() || ba.children.size() != 1)
				return Reject("unsupported DISTINCT aggregate: " + ba.function_name);
			if (!ba.children[0]->return_type.SupportsByteHashEq())
				return Reject("COUNT(DISTINCT) input lacks deterministic hash equality");
			if (++distinct_count > kMaxDistinctAggsPerGroupBy)
				return Reject("too many COUNT(DISTINCT) aggregates in one GROUP BY");
			continue;
		}
		if (ba.bound_agg.is_generic_callback)
		{
			if (ba.children.size() != 1 ||
				yaap::core::AggregateRegistry::Instance().ResolveByHash(ba.bound_agg.agg_hash) == nullptr)
				return Reject("unsupported generic aggregate: " + ba.function_name);
			continue;
		}
		if (ba.bound_agg.IsCountStar())
		{
			continue;
		}
		if (ba.bound_agg.IsCount())
		{
			if (ba.children.size() != 1 || !ba.children[0]->return_type.IsPassThroughSafe())
				return Reject("unsupported COUNT input type");
			continue;
		}
		if (ba.bound_agg.IsSum() || ba.bound_agg.IsAvg() || ba.bound_agg.IsStddevSamp())
		{
			if (ba.children.size() != 1 || !IsIntOrDecimalAggInput(ba.children[0]->return_type))
				return Reject("aggregate '" + ba.function_name +
							  "' unsupported on type " +
							  (ba.children.empty() ? std::string("none")
												   : ba.children[0]->return_type.ToString()));
			continue;
		}
		if (ba.bound_agg.IsMin() || ba.bound_agg.IsMax())
		{
			if (ba.children.size() != 1 || !IsMinMaxSupportedType(ba.children[0]->return_type))
				return Reject("aggregate '" + ba.function_name +
							  "' unsupported on type " +
							  (ba.children.empty() ? std::string("none")
												   : ba.children[0]->return_type.ToString()));
			continue;
		}
		return Reject("unsupported aggregate kind: " + ba.function_name);
	}
	return {true, ""};
}

CapabilityValidationResult
ValidateNode(const yaap::PhysicalOperator &op)
{
	switch (op.type)
	{
		case yaap::PhysicalOperatorType::TABLE_SCAN:
			return ValidateTableScan(static_cast<const yaap::PhysicalTableScan &>(op));

		case yaap::PhysicalOperatorType::FILTER:
		{
			const auto &f = static_cast<const yaap::PhysicalFilter &>(op);
			for (const yaap::Expression *e : f.expressions)
			{
				auto r = ValidateExpression(e);
				if (!r.supported) return r;
			}
			break;
		}

		case yaap::PhysicalOperatorType::PROJECTION:
		{
			const auto &p = static_cast<const yaap::PhysicalProjection &>(op);
			for (const yaap::Expression *e : p.select_list)
			{
				auto r = ValidateExpression(e);
				if (!r.supported) return r;
			}
			break;
		}

		case yaap::PhysicalOperatorType::DISTINCT:
		{
			const auto &d = static_cast<const yaap::PhysicalDistinct &>(op);
			for (const yaap::Expression *e : d.expressions)
			{
				auto r = ValidateExpression(e);
				if (!r.supported) return r;
				if (!e->return_type.SupportsByteHashEq())
					return Reject("DISTINCT expression lacks deterministic hash equality: " +
								  e->return_type.ToString());
			}
			break;
		}

		case yaap::PhysicalOperatorType::HASH_JOIN:
		{
			const auto &j = static_cast<const yaap::PhysicalHashJoin &>(op);
			for (const yaap::Expression *e : j.conditions)
			{
				auto r = ValidateExpression(e);
				if (!r.supported) return r;
				if (e->type == yaap::ExpressionType::BOUND_FUNCTION)
				{
					const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*e);
					if (fn.function_name == "=" && fn.children.size() == 2)
					{
						if (!IsHashJoinKeySupportedType(fn.children[0]->return_type) ||
							!IsHashJoinKeySupportedType(fn.children[1]->return_type))
							return Reject("hash join key type does not support hash equality");
					}
				}
			}
			break;
		}

		case yaap::PhysicalOperatorType::HASH_GROUP_BY:
		{
			auto r = ValidateHashAggregate(static_cast<const yaap::PhysicalHashAggregate &>(op));
			if (!r.supported) return r;
			break;
		}

		case yaap::PhysicalOperatorType::ORDER_BY:
		{
			const auto &o = static_cast<const yaap::PhysicalOrderBy &>(op);
			for (const yaap::Expression *e : o.orders)
			{
				auto r = ValidateExpression(e);
				if (!r.supported) return r;
				if (!IsOrderableOutputType(e->return_type))
					return Reject("ORDER BY expression type is not orderable in engine: " +
								  e->return_type.ToString());
			}
			break;
		}

		case yaap::PhysicalOperatorType::WINDOW:
		{
			const auto &w = static_cast<const yaap::PhysicalWindow &>(op);
			for (const yaap::Expression *p : w.partitions)
			{
				auto r = ValidateExpression(p);
				if (!r.supported) return r;
				if (!p->return_type.SupportsByteHashEq())
					return Reject("WINDOW partition key lacks deterministic hash equality");
			}
			for (const yaap::Expression *o : w.orders)
			{
				auto r = ValidateExpression(o);
				if (!r.supported) return r;
				if (!IsOrderableOutputType(o->return_type))
					return Reject("WINDOW order key is not orderable in engine: " +
								  o->return_type.ToString());
			}
			for (const auto &we : w.window_exprs)
			{
				if (we.kind == yaap::WindowFunctionKind::UNKNOWN)
					return Reject("unsupported window function: " + we.function_name);
				if (!we.return_type.IsValid())
					return Reject("window expression missing bound return_type");
				for (const yaap::Expression *a : we.args)
				{
					auto r = ValidateExpression(a);
					if (!r.supported) return r;
				}
			}
			break;
		}

		case yaap::PhysicalOperatorType::LIMIT:
		{
			const auto &lim = static_cast<const yaap::PhysicalLimit &>(op);
			if (lim.limit_count != nullptr)
			{
				auto r = ValidateExpression(lim.limit_count);
				if (!r.supported) return r;
			}
			if (lim.limit_offset != nullptr)
			{
				auto r = ValidateExpression(lim.limit_offset);
				if (!r.supported) return r;
			}
			break;
		}

		case yaap::PhysicalOperatorType::SET_OPERATION:
		case yaap::PhysicalOperatorType::CROSS_PRODUCT:
		case yaap::PhysicalOperatorType::DELIM_SCAN:
		case yaap::PhysicalOperatorType::MATERIALIZED_CTE:
		case yaap::PhysicalOperatorType::CTE_SCAN:
			break;
	}

	for (const auto &ch : op.children)
	{
		if (!ch)
			return Reject("physical operator has null child");
		auto r = ValidateNode(*ch);
		if (!r.supported)
			return r;
	}
	return {true, ""};
}

}  // namespace

CapabilityValidationResult
PlanCapabilityValidator::Validate(const yaap::PhysicalOperator &root, const TypeRegistry &reg)
{
	(void) reg;
	return ValidateNode(root);
}

}  // namespace yaap::adapter::postgres
