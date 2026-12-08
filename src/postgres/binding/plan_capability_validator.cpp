extern "C" {
#include "access/htup_details.h"
#include "access/relation.h"
#include "postgres/compat/pg_compat.h"
#include "catalog/pg_index.h"
#include "utils/rel.h"
#include "utils/syscache.h"
}

#include "postgres/binding/plan_capability_validator.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "types/external_type.hpp"
#include "core/vector/data_chunk.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <set>
#include <string>
#include <utility>

namespace yaap::postgres {

using yaap::core::LogicalType;
using yaap::core::LogicalTypeId;
using yaap::core::PhysicalType;
using yaap::core::TypeRegistry;

namespace {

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

void
CollectOutputTableIndexes(const yaap::PhysicalOperator *op, std::set<size_t> &tables)
{
	if (op == nullptr)
		return;
	for (const auto &out : op->outputs)
		tables.insert(out.binding.table_index.index);
	for (const auto &ch : op->children)
		CollectOutputTableIndexes(ch.get(), tables);
}

void
CollectExprReferencedTables(const yaap::Expression *expr, std::set<size_t> &tables)
{
	if (expr == nullptr)
		return;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
			tables.insert(static_cast<const yaap::BoundColumnRefExpression &>(*expr).binding.table_index.index);
			return;
		case yaap::ExpressionType::BOUND_FUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundFunctionExpression &>(*expr).children)
				CollectExprReferencedTables(ch.get(), tables);
			return;
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression &>(*expr).children)
				CollectExprReferencedTables(ch.get(), tables);
			return;
		case yaap::ExpressionType::BOUND_CAST:
			CollectExprReferencedTables(static_cast<const yaap::BoundCastExpression &>(*expr).child.get(), tables);
			return;
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &c = static_cast<const yaap::BoundCaseExpression &>(*expr);
			for (const auto &chk : c.case_checks)
			{
				CollectExprReferencedTables(chk.when_expr.get(), tables);
				CollectExprReferencedTables(chk.then_expr.get(), tables);
			}
			CollectExprReferencedTables(c.else_expr.get(), tables);
			return;
		}
		default:
			return;
	}
}

bool
IsSubsetTables(const std::set<size_t> &sub, const std::set<size_t> &sup)
{
	if (sub.empty())
		return false;
	for (size_t v : sub)
		if (sup.find(v) == sup.end())
			return false;
	return true;
}

bool
ConditionSeparatesSides(const yaap::Expression *expr,
						const std::set<size_t> &left_tables,
						const std::set<size_t> &right_tables,
						const yaap::Expression **out_right_side = nullptr)
{
	if (expr == nullptr || expr->type != yaap::ExpressionType::BOUND_FUNCTION)
		return false;
	const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
	if (fn.function_name != "=" || fn.children.size() != 2)
		return false;
	std::set<size_t> lt;
	std::set<size_t> rt;
	CollectExprReferencedTables(fn.children[0].get(), lt);
	CollectExprReferencedTables(fn.children[1].get(), rt);
	if (IsSubsetTables(lt, left_tables) && IsSubsetTables(rt, right_tables))
	{
		if (out_right_side)
			*out_right_side = fn.children[1].get();
		return true;
	}
	if (IsSubsetTables(lt, right_tables) && IsSubsetTables(rt, left_tables))
	{
		if (out_right_side)
			*out_right_side = fn.children[0].get();
		return true;
	}
	return false;
}

bool
TryGetNonNegativeIntConstant(const yaap::Expression *expr, int64_t &out_val)
{
	if (expr == nullptr || expr->type != yaap::ExpressionType::BOUND_CONSTANT)
		return false;
	const auto &v = static_cast<const yaap::BoundConstantExpression &>(*expr).val;
	if (v.IsNull() || !v.HasInt64())
		return false;
	switch (v.type().id)
	{
		case LogicalTypeId::TINYINT:
		case LogicalTypeId::SMALLINT:
		case LogicalTypeId::INTEGER:
		case LogicalTypeId::BIGINT:
			out_val = v.GetInt64();
			return out_val >= 0;
		default:
			return false;
	}
}

bool
TryParseLimitUInt64Text(const std::string &text, uint64_t &out) noexcept
{
	const char *ptr = text.c_str();
	while (*ptr != '\0' && std::isspace(static_cast<unsigned char>(*ptr)))
		++ptr;
	if (*ptr == '\0' || *ptr == '-')
		return false;
	char *end = nullptr;
	errno = 0;
	unsigned long long value = std::strtoull(ptr, &end, 10);
	if (errno != 0 || end == ptr)
		return false;
	while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
		++end;
	if (*end != '\0')
		return false;
	out = static_cast<uint64_t>(value);
	return true;
}

bool
IsLimitCoercionFunctionName(const std::string &name) noexcept
{
	return name == "int8" || name == "int4" || name == "int2" ||
		   name == "numeric" || name == "float8" || name == "float4";
}

bool
TryParseLimitValue(const yaap::Expression *expr, uint64_t &out)
{
	if (expr == nullptr)
		return false;
	if (expr->type == yaap::ExpressionType::BOUND_CONSTANT)
	{
		const auto &c = static_cast<const yaap::BoundConstantExpression &>(*expr);
		if (c.IsNull())
			return false;
		if (c.val.HasInt64())
		{
			const int64_t val = c.val.GetInt64();
			if (val < 0)
				return false;
			out = static_cast<uint64_t>(val);
			return true;
		}
		return TryParseLimitUInt64Text(c.Text(), out);
	}
	if (expr->type == yaap::ExpressionType::BOUND_CAST)
	{
		const auto &cast = static_cast<const yaap::BoundCastExpression &>(*expr);
		if (cast.child != nullptr &&
			(cast.return_type.IsNumericOrInt() || cast.return_type.IsFloatingPoint()))
			return TryParseLimitValue(cast.child.get(), out);
		return false;
	}
	if (expr->type == yaap::ExpressionType::BOUND_FUNCTION)
	{
		const auto &func = static_cast<const yaap::BoundFunctionExpression &>(*expr);
		if (func.children.size() == 1 &&
			(IsLimitCoercionFunctionName(func.function_name) ||
			 (func.function_name == "cast" &&
			  (func.return_type.IsNumericOrInt() || func.return_type.IsFloatingPoint()))))
			return TryParseLimitValue(func.children[0].get(), out);
	}
	return false;
}

bool
IsNullLimitConstant(const yaap::Expression *expr)
{
	if (expr == nullptr)
		return true;
	if (expr->type == yaap::ExpressionType::BOUND_CONSTANT)
		return static_cast<const yaap::BoundConstantExpression &>(*expr).IsNull();
	if (expr->type == yaap::ExpressionType::BOUND_CAST)
	{
		const auto &cast = static_cast<const yaap::BoundCastExpression &>(*expr);
		if (cast.child != nullptr &&
			(cast.return_type.IsNumericOrInt() || cast.return_type.IsFloatingPoint()))
			return IsNullLimitConstant(cast.child.get());
		return false;
	}
	if (expr->type == yaap::ExpressionType::BOUND_FUNCTION)
	{
		const auto &func = static_cast<const yaap::BoundFunctionExpression &>(*expr);
		if (func.children.size() == 1 &&
			(IsLimitCoercionFunctionName(func.function_name) ||
			 (func.function_name == "cast" &&
			  (func.return_type.IsNumericOrInt() || func.return_type.IsFloatingPoint()))))
			return IsNullLimitConstant(func.children[0].get());
	}
	return false;
}

bool
IsLimitRuntimeParam(const yaap::Expression *expr)
{
	if (expr == nullptr)
		return false;
	if (expr->type == yaap::ExpressionType::BOUND_PARAM)
		return expr->return_type.IsNumericOrInt() || expr->return_type.IsFloatingPoint();
	if (expr->type == yaap::ExpressionType::BOUND_CAST)
	{
		const auto &cast = static_cast<const yaap::BoundCastExpression &>(*expr);
		if (cast.child != nullptr &&
			(cast.return_type.IsNumericOrInt() || cast.return_type.IsFloatingPoint()))
			return IsLimitRuntimeParam(cast.child.get());
		return false;
	}
	if (expr->type == yaap::ExpressionType::BOUND_FUNCTION)
	{
		const auto &func = static_cast<const yaap::BoundFunctionExpression &>(*expr);
		if (func.children.size() == 1 &&
			(IsLimitCoercionFunctionName(func.function_name) ||
			 (func.function_name == "cast" &&
			  (func.return_type.IsNumericOrInt() || func.return_type.IsFloatingPoint()))))
			return IsLimitRuntimeParam(func.children[0].get());
	}
	return false;
}

bool
TryParseLimitCountSpec(const yaap::Expression *expr, bool &out_has_limit, uint64_t &out)
{
	if (IsNullLimitConstant(expr))
	{
		out_has_limit = false;
		out = 0;
		return true;
	}
	if (IsLimitRuntimeParam(expr))
	{
		out_has_limit = true;
		out = 0;
		return true;
	}
	if (!TryParseLimitValue(expr, out))
		return false;
	out_has_limit = true;
	return true;
}

bool
TryParseLimitOffsetSpec(const yaap::Expression *expr, uint64_t &out)
{
	if (IsNullLimitConstant(expr))
	{
		out = 0;
		return true;
	}
	if (IsLimitRuntimeParam(expr))
	{
		out = 0;
		return true;
	}
	return TryParseLimitValue(expr, out);
}

CapabilityValidationResult
ValidateExpression(const yaap::Expression *expr, bool allow_root_aggregate = false)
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
		case yaap::ExpressionType::BOUND_SQL_VALUE:
		case yaap::ExpressionType::BOUND_PARAM:
		{
			if (!expr->return_type.IsPassThroughSafe())
				return Reject("unsupported runtime parameter or SQLValueFunction return type");
			return {true, ""};
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			if (fn.winref != 0)
				return Reject("unresolved window function expression: " + fn.function_name);
			if (fn.function_name.rfind("__deferred_", 0) == 0)
				return Reject("un-expanded deferred expression: " + fn.function_name);
			if (!IsStructuralControlFunction(fn) && !fn.bound_fn.IsValid())
				return Reject("unbound scalar function: " + fn.function_name);
			for (const auto &ch : fn.children)
			{
				auto r = ValidateExpression(ch.get(), false);
				if (!r.supported)
					return r;
			}
			return {true, ""};
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			if (!allow_root_aggregate)
				return Reject("unexpected BOUND_AGGREGATE outside aggregate operator");
			const auto &agg = static_cast<const yaap::BoundAggregateExpression &>(*expr);
			if (!agg.bound_agg.IsValid())
				return Reject("unsupported aggregate kind: " + agg.function_name);
			for (const auto &ch : agg.children)
			{
				auto r = ValidateExpression(ch.get(), false);
				if (!r.supported)
					return r;
			}
			if (agg.filter_expr)
			{
				auto r = ValidateExpression(agg.filter_expr.get(), false);
				if (!r.supported)
					return r;
				if (agg.filter_expr->return_type.id != LogicalTypeId::BOOLEAN)
					return Reject("aggregate FILTER expression must be boolean");
			}
			for (const auto &ok : agg.order_by)
			{
				auto r = ValidateExpression(ok.expr.get(), false);
				if (!r.supported)
					return r;
			}
			for (const auto &da : agg.direct_args)
			{
				auto r = ValidateExpression(da.get(), false);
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
				auto r = ValidateExpression(ch.get(), false);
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
				auto rw = ValidateExpression(chk.when_expr.get(), false);
				if (!rw.supported)
					return rw;
				auto rt = ValidateExpression(chk.then_expr.get(), false);
				if (!rt.supported)
					return rt;
			}
			if (c.else_expr)
			{
				auto re = ValidateExpression(c.else_expr.get(), false);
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
			return ValidateExpression(cast.child.get(), false);
		}
		default:
			return Reject("unrecognized expression variant");
	}
}

inline bool
IsHashJoinKeySupportedType(const LogicalType &t) noexcept
{
	return t.IsValid() &&
		   (t.SupportsHashEq() || t.IsNumericOrInt() || t.IsFloatingPoint());
}

inline bool
IsOrderableOutputType(const LogicalType &t) noexcept
{
	if (!t.IsValid())
		return false;
	if (t.SupportsOrder())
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
		return t.SupportsByteHashEq();
	return t.IsIntegral() ||
		   t.IsFloatingPoint() ||
		   t.id == LogicalTypeId::UINTEGER ||
		   t.id == LogicalTypeId::DECIMAL ||
		   t.id == LogicalTypeId::DATE ||
		   t.id == LogicalTypeId::TIME ||
		   t.id == LogicalTypeId::TIMETZ ||
		   t.id == LogicalTypeId::INTERVAL ||
		   t.id == LogicalTypeId::TIMESTAMP ||
		   t.id == LogicalTypeId::TIMESTAMPTZ;
}

CapabilityValidationResult
ValidateScanFilterColRefs(const yaap::Expression *expr, const yaap::PhysicalTableScan &scan)
{
	if (expr == nullptr)
		return {true, ""};
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		{
			const auto &col = static_cast<const yaap::BoundColumnRefExpression &>(*expr);
			if (col.binding.table_index.index == scan.table_index.index)
			{
				const size_t idx = col.binding.column_index.index;
				if (idx >= scan.column_types.size())
					return Reject("table scan filter references out-of-range column index");
				const LogicalType &lt = scan.column_types[idx].logical_type;
				if (!lt.IsValid() || !lt.IsPassThroughSafe())
					return Reject("table scan filter references unsupported column type");
			}
			return {true, ""};
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundFunctionExpression &>(*expr).children)
			{
				auto r = ValidateScanFilterColRefs(ch.get(), scan);
				if (!r.supported) return r;
			}
			return {true, ""};
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression &>(*expr).children)
			{
				auto r = ValidateScanFilterColRefs(ch.get(), scan);
				if (!r.supported) return r;
			}
			return {true, ""};
		case yaap::ExpressionType::BOUND_CAST:
			return ValidateScanFilterColRefs(
				static_cast<const yaap::BoundCastExpression &>(*expr).child.get(), scan);
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &c = static_cast<const yaap::BoundCaseExpression &>(*expr);
			for (const auto &chk : c.case_checks)
			{
				auto rw = ValidateScanFilterColRefs(chk.when_expr.get(), scan);
				if (!rw.supported) return rw;
				auto rt = ValidateScanFilterColRefs(chk.then_expr.get(), scan);
				if (!rt.supported) return rt;
			}
			return ValidateScanFilterColRefs(c.else_expr.get(), scan);
		}
		default:
			return {true, ""};
	}
}

CapabilityValidationResult
ValidateTableScan(const yaap::PhysicalTableScan &scan)
{
	if (!scan.children.empty())
		return Reject("TABLE_SCAN should not have children");
	if (scan.relid == 0)
		return Reject("table scan relid is invalid");

	Relation rel = relation_open(scan.relid, AccessShareLock);
	if (rel == nullptr)
		return Reject("table scan relation_open failed");
	TupleDesc tupdesc = RelationGetDescr(rel);

	if (scan.projected_columns.empty())
	{
		size_t non_dropped = 0;
		for (int attidx = 0; attidx < tupdesc->natts; ++attidx)
		{
			Form_pg_attribute attr = TupleDescAttr(tupdesc, attidx);
			if (attr->attisdropped || attr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL)
				continue;
			++non_dropped;
			if (static_cast<size_t>(attidx) >= scan.column_types.size())
			{
				relation_close(rel, AccessShareLock);
				return Reject("table scan column index out of range");
			}
			const LogicalType &lt = scan.column_types[attidx].logical_type;
			if (!lt.IsValid() || !lt.IsPassThroughSafe())
			{
				relation_close(rel, AccessShareLock);
				return Reject("table scan projects unsupported column type");
			}
		}
		if (non_dropped == 0)
		{
			relation_close(rel, AccessShareLock);
			return Reject("table scan relation has no non-dropped columns");
		}
	}
	else
	{
		for (const yaap::ProjectionIndex &proj : scan.projected_columns)
		{
			if (proj.index >= static_cast<size_t>(tupdesc->natts))
			{
				relation_close(rel, AccessShareLock);
				return Reject("table scan projected column index out of range");
			}
			Form_pg_attribute attr = TupleDescAttr(tupdesc, static_cast<int>(proj.index));
			if (attr->attisdropped || attr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL)
			{
				relation_close(rel, AccessShareLock);
				return Reject("table scan projected column index dropped or virtual generated");
			}
			if (proj.index >= scan.column_types.size())
			{
				relation_close(rel, AccessShareLock);
				return Reject("projected column index out of range");
			}
			const LogicalType &lt = scan.column_types[proj.index].logical_type;
			if (!lt.IsValid() || !lt.IsPassThroughSafe())
			{
				relation_close(rel, AccessShareLock);
				return Reject("table scan projects unsupported column type");
			}
		}
	}
	if (scan.is_partitioned)
	{
		for (const auto &leaf : scan.partitions)
		{
			if (leaf.relid == 0)
			{
				relation_close(rel, AccessShareLock);
				return Reject("partitioned scan leaf relid is invalid");
			}
			if (scan.projected_columns.empty())
			{
				for (int attidx = 0; attidx < tupdesc->natts; ++attidx)
				{
					Form_pg_attribute attr = TupleDescAttr(tupdesc, attidx);
					if (attr->attisdropped || attr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL)
						continue;
					if (static_cast<size_t>(attidx) >= leaf.parent_to_leaf_attno.size() ||
						leaf.parent_to_leaf_attno[attidx] <= 0)
					{
						relation_close(rel, AccessShareLock);
						return Reject("partition leaf missing parent column attno mapping");
					}
				}
			}
			else
			{
				for (const yaap::ProjectionIndex &proj : scan.projected_columns)
				{
					if (proj.index >= leaf.parent_to_leaf_attno.size() ||
						leaf.parent_to_leaf_attno[proj.index] <= 0)
					{
						relation_close(rel, AccessShareLock);
						return Reject("partition leaf missing projected column attno mapping");
					}
				}
			}
		}
	}
	if (scan.tablesample.method != yaap::TableSampleMethod::NONE)
	{
		if (scan.tablesample.method != yaap::TableSampleMethod::SYSTEM &&
			scan.tablesample.method != yaap::TableSampleMethod::BERNOULLI)
		{
			relation_close(rel, AccessShareLock);
			return Reject("unsupported TABLESAMPLE method");
		}
		if (std::isnan(scan.tablesample.sample_percent) ||
			scan.tablesample.sample_percent < 0.0 ||
			scan.tablesample.sample_percent > 100.0)
		{
			relation_close(rel, AccessShareLock);
			return Reject("TABLESAMPLE percentage out of range");
		}
	}
	relation_close(rel, AccessShareLock);

	for (const yaap::Expression *f : scan.filters)
	{
		auto r = ValidateExpression(f);
		if (!r.supported)
			return r;
		auto cr = ValidateScanFilterColRefs(f, scan);
		if (!cr.supported)
			return cr;
	}
	return {true, ""};
}

CapabilityValidationResult
ValidateHashAggregate(const yaap::PhysicalHashAggregate &agg, const TypeRegistry &reg)
{
	auto resolve_pg_oid = [&](const LogicalType &lt) -> Oid {
		if (lt.ext_handle != yaap::core::kInvalidTypeHandle && !lt.IsNested())
		{
			if (const auto *ext = reg.Find(lt.ext_handle))
			{
				if (ext->host_type_tag != 0)
					return static_cast<Oid>(ext->host_type_tag);
			}
		}
		return PgEdgeCodec::PgTypeOidForLogicalType(lt);
	};

	for (const yaap::Expression *g : agg.groups)
	{
		auto r = ValidateExpression(g);
		if (!r.supported)
			return r;
		if (!g->return_type.SupportsHashEq())
			return Reject("GROUP BY key type lacks deterministic hash equality: " +
						  g->return_type.ToString());
	}

	size_t total_order_keys = 0;
	size_t total_distinct_cols = 0;
	for (const yaap::Expression *e : agg.expressions)
	{
		auto r = ValidateExpression(e, /*allow_root_aggregate=*/true);
		if (!r.supported)
			return r;
		if (e->type != yaap::ExpressionType::BOUND_AGGREGATE)
			return Reject("aggregate node contains non-aggregate expression");
		const auto &ba = static_cast<const yaap::BoundAggregateExpression &>(*e);
		if (ba.is_distinct && ba.is_ordered_set)
			return Reject("ordered-set aggregate cannot use DISTINCT: " + ba.function_name);
		if (!ba.is_ordered_set && !ba.direct_args.empty())
			return Reject("non-ordered-set aggregate has direct arguments: " + ba.function_name);

		if (ba.is_distinct)
		{
			if (ba.children.empty())
				return Reject("DISTINCT aggregate has no arguments: " + ba.function_name);
			if (ba.bound_agg.IsCountStar())
				return Reject("COUNT(*) cannot use DISTINCT");
			if (agg.groups.size() + ba.children.size() > 192)
				return Reject("DISTINCT aggregate key columns exceed TDC column limit");
			total_distinct_cols += ba.children.size();
			if (total_distinct_cols > 64)
				return Reject("too many DISTINCT aggregate input columns in one GROUP BY");
			for (const auto &ch : ba.children)
			{
				if (!ch || !ch->return_type.SupportsHashEq())
					return Reject("DISTINCT aggregate input lacks deterministic hash equality");
			}
		}

		if (!ba.order_by.empty())
		{
			const bool order_supported =
				ba.bound_agg.IsStringAgg() ||
				ba.bound_agg.IsArrayAgg() ||
				ba.bound_agg.IsPercentileCont() ||
				ba.bound_agg.IsPercentileDisc() ||
				ba.bound_agg.IsMode();
			if (!order_supported)
				return Reject("aggregate ORDER BY not supported on: " + ba.function_name);
			total_order_keys += ba.order_by.size();
			if (total_order_keys > 64)
				return Reject("too many aggregate ORDER BY keys in one GROUP BY");
			for (const auto &ok : ba.order_by)
			{
				if (!ok.expr || !IsOrderableOutputType(ok.expr->return_type))
					return Reject("aggregate ORDER BY key is not orderable in engine");
			}
		}

		if (ba.bound_agg.is_generic_callback)
		{
			if (ba.children.size() != ba.bound_agg.num_args ||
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
			if (ba.is_distinct && ba.distinct_keep_nulls)
			{
				if (ba.children.empty())
					return Reject("unsupported COUNT(DISTINCT ROW) with zero fields");
				for (const auto &ch : ba.children)
				{
					if (!ch || !ch->return_type.IsPassThroughSafe())
						return Reject("unsupported COUNT(DISTINCT ROW) input type");
				}
			}
			else if (ba.children.size() != 1 || !ba.children[0]->return_type.IsPassThroughSafe())
			{
				return Reject("unsupported COUNT input type");
			}
			continue;
		}
		if (ba.bound_agg.IsSum() ||
			ba.bound_agg.IsAvg() ||
			ba.bound_agg.IsStddevSamp() ||
			ba.bound_agg.IsStddevPop() ||
			ba.bound_agg.IsVarSamp() ||
			ba.bound_agg.IsVarPop())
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
			if (ba.children.size() != 1 ||
				!IsMinMaxSupportedType(ba.children[0]->return_type) ||
				!IsMinMaxSupportedType(ba.return_type))
				return Reject("aggregate '" + ba.function_name +
							  "' unsupported on type " +
							  (ba.children.empty() ? std::string("none")
												   : ba.children[0]->return_type.ToString()));
			continue;
		}
		if (ba.bound_agg.IsStringAgg())
		{
			if (ba.children.size() != 2 || !ba.children[0] || !ba.children[1])
				return Reject("STRING_AGG requires 2 arguments");
			const auto id0 = ba.children[0]->return_type.id;
			const auto id1 = ba.children[1]->return_type.id;
			const auto idr = ba.return_type.id;
			const bool ok_str = (id0 == LogicalTypeId::VARCHAR && id1 == LogicalTypeId::VARCHAR && idr == LogicalTypeId::VARCHAR) ||
								(id0 == LogicalTypeId::VARBINARY && id1 == LogicalTypeId::VARBINARY && idr == LogicalTypeId::VARBINARY);
			if (!ok_str)
				return Reject("STRING_AGG unsupported on types " +
							  ba.children[0]->return_type.ToString() + ", " +
							  ba.children[1]->return_type.ToString());
			continue;
		}
		if (ba.bound_agg.IsArrayAgg())
		{
			if (ba.children.size() != 1 || !ba.children[0] || !ba.children[0]->return_type.IsPassThroughSafe())
				return Reject("unsupported ARRAY_AGG input type");
			const LogicalType &elem_lt = ba.children[0]->return_type;
			const Oid in_oid = resolve_pg_oid(elem_lt);
			if (elem_lt.physical_type == yaap::core::PhysicalType::VAR_BYTES &&
				OidIsValid(in_oid) &&
				OidIsValid(PgEdgeCodec::PgElementOidForArrayOid(in_oid)))
				return Reject("nested ARRAY_AGG (2D array) is not supported");
			const Oid ret_oid = resolve_pg_oid(ba.return_type);
			if (!OidIsValid(ret_oid) || !OidIsValid(PgEdgeCodec::PgElementOidForArrayOid(ret_oid)))
				return Reject("unsupported ARRAY_AGG return array type");
			continue;
		}
		if (ba.bound_agg.IsPercentileCont())
		{
			if (!ba.is_ordered_set || ba.children.size() != 1 ||
				ba.order_by.size() != 1 || ba.direct_args.size() != 1 ||
				!ba.children[0] || !ba.direct_args[0] ||
				ba.direct_args[0]->return_type.id != LogicalTypeId::DOUBLE)
				return Reject("unsupported PERCENTILE_CONT signature");
			const auto tid = ba.children[0]->return_type.id;
			if ((tid != LogicalTypeId::DOUBLE && tid != LogicalTypeId::INTERVAL) ||
				ba.return_type.id != tid)
				return Reject("PERCENTILE_CONT unsupported on type " + ba.children[0]->return_type.ToString());
			continue;
		}
		if (ba.bound_agg.IsPercentileDisc())
		{
			if (!ba.is_ordered_set || ba.children.size() != 1 ||
				ba.order_by.size() != 1 || ba.direct_args.size() != 1 ||
				!ba.children[0] || !ba.direct_args[0] ||
				ba.direct_args[0]->return_type.id != LogicalTypeId::DOUBLE ||
				!IsOrderableOutputType(ba.children[0]->return_type))
				return Reject("unsupported PERCENTILE_DISC signature");
			continue;
		}
		if (ba.bound_agg.IsMode())
		{
			if (!ba.is_ordered_set || ba.children.size() != 1 ||
				ba.order_by.size() != 1 || !ba.direct_args.empty() ||
				!ba.children[0] || !IsOrderableOutputType(ba.children[0]->return_type))
				return Reject("unsupported MODE signature");
			continue;
		}
		return Reject("unsupported aggregate kind: " + ba.function_name);
	}
	return {true, ""};
}

CapabilityValidationResult
ValidateNode(const yaap::PhysicalOperator &op, const TypeRegistry &reg)
{
	switch (op.type)
	{
		case yaap::PhysicalOperatorType::TABLE_SCAN:
			return ValidateTableScan(static_cast<const yaap::PhysicalTableScan &>(op));

		case yaap::PhysicalOperatorType::FILTER:
		{
			if (op.children.size() != 1 || !op.children[0])
				return Reject("FILTER requires one non-null child");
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
			if (op.children.size() != 1 || !op.children[0])
				return Reject("PROJECTION requires one non-null child");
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
			if (op.children.size() != 1 || !op.children[0])
				return Reject("DISTINCT requires one non-null child");
			const auto &d = static_cast<const yaap::PhysicalDistinct &>(op);
			for (const yaap::Expression *e : d.expressions)
			{
				auto r = ValidateExpression(e);
				if (!r.supported) return r;
				if (!e->return_type.SupportsHashEq())
					return Reject("DISTINCT expression lacks deterministic hash equality: " +
								  e->return_type.ToString());
			}
			break;
		}

		case yaap::PhysicalOperatorType::HASH_JOIN:
		{
			const auto &j = static_cast<const yaap::PhysicalHashJoin &>(op);
			if (j.dependent)
				return Reject("un-decorrelated dependent join is not supported");
			if (j.children.size() != 2 || !j.children[0] || !j.children[1])
				return Reject("hash join requires two non-null children");

			std::set<size_t> left_tables;
			std::set<size_t> right_tables;
			CollectOutputTableIndexes(j.children[0].get(), left_tables);
			CollectOutputTableIndexes(j.children[1].get(), right_tables);

			bool has_equi_key = false;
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
						if (ConditionSeparatesSides(e, left_tables, right_tables))
							has_equi_key = true;
					}
				}
			}

			if (j.join_type == yaap::JOIN_MARK)
			{
				if (j.null_aware_mark)
				{
					if (j.conditions.size() != 1 || !has_equi_key)
						return Reject("null-aware MARK hash join requires exactly one equality key and no residuals");
				}
				else if (!has_equi_key)
				{
					return Reject("MARK hash join requires at least one equi-join key");
				}
			}
			else if (j.join_type == yaap::JOIN_LEFT ||
					 j.join_type == yaap::JOIN_RIGHT ||
					 j.join_type == yaap::JOIN_FULL)
			{
				if (!has_equi_key)
					return Reject("outer hash join requires at least one equi-join key");
			}
			break;
		}

		case yaap::PhysicalOperatorType::HASH_GROUP_BY:
		{
			if (op.children.size() != 1 || !op.children[0])
				return Reject("HASH_GROUP_BY requires one non-null child");
			auto r = ValidateHashAggregate(static_cast<const yaap::PhysicalHashAggregate &>(op), reg);
			if (!r.supported) return r;
			break;
		}

		case yaap::PhysicalOperatorType::ORDER_BY:
		{
			if (op.children.size() != 1 || !op.children[0])
				return Reject("ORDER_BY requires one non-null child");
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
			if (op.children.size() != 1 || !op.children[0])
				return Reject("WINDOW requires one non-null child");
			const auto &w = static_cast<const yaap::PhysicalWindow &>(op);
			if (w.window_exprs.empty() && w.function_names.empty())
				return Reject("WINDOW has no window functions");
			for (const yaap::Expression *p : w.partitions)
			{
				auto r = ValidateExpression(p);
				if (!r.supported) return r;
				if (!p->return_type.SupportsHashEq())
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
				if ((we.kind == yaap::WindowFunctionKind::MIN ||
					 we.kind == yaap::WindowFunctionKind::MAX) &&
					!we.args.empty() && we.args[0] != nullptr &&
					!IsOrderableOutputType(we.args[0]->return_type))
					return Reject("WINDOW MIN/MAX argument type is not orderable in engine: " +
								  we.args[0]->return_type.ToString());
				if ((we.kind == yaap::WindowFunctionKind::LAG ||
					 we.kind == yaap::WindowFunctionKind::LEAD) &&
					we.args.size() >= 2)
				{
					int64_t off = 0;
					if (!TryGetNonNegativeIntConstant(we.args[1], off))
						return Reject("LAG/LEAD window offset must be a non-negative integer constant");
					if (we.args.size() >= 3 && we.args[0] && we.args[2])
					{
						const auto &a0 = we.args[0]->return_type;
						const auto &a2 = we.args[2]->return_type;
						if (a0.id != a2.id ||
							a0.StoragePhysicalType() != a2.StoragePhysicalType() ||
							(a0.id == LogicalTypeId::DECIMAL && a0.scale != a2.scale))
							return Reject("LAG/LEAD default expression type/scale must match value expression");
					}
				}
				if ((we.kind == yaap::WindowFunctionKind::FIRST_VALUE ||
					 we.kind == yaap::WindowFunctionKind::LAST_VALUE) &&
					(we.args.size() != 1 || we.args[0] == nullptr))
					return Reject("FIRST_VALUE/LAST_VALUE requires one non-null argument");
				if (we.kind == yaap::WindowFunctionKind::NTH_VALUE &&
					(we.args.size() != 2 || we.args[0] == nullptr || we.args[1] == nullptr ||
					 !we.args[1]->return_type.IsIntegral()))
					return Reject("NTH_VALUE requires (expr, integral_expr) arguments");
				if (we.kind == yaap::WindowFunctionKind::NTILE &&
					(we.args.size() != 1 || we.args[0] == nullptr ||
					 !we.args[0]->return_type.IsIntegral()))
					return Reject("NTILE requires one integral argument");
				if ((we.kind == yaap::WindowFunctionKind::PERCENT_RANK ||
					 we.kind == yaap::WindowFunctionKind::CUME_DIST) &&
					!we.args.empty())
					return Reject("PERCENT_RANK/CUME_DIST takes zero arguments");
				if (we.frame_mode == yaap::WindowFrameMode::GROUPS)
				{
					if (w.orders.empty())
						return Reject("GROUPS window frame requires ORDER BY");
					if ((we.frame_start == yaap::WindowFrameBound::OFFSET_PRECEDING ||
						 we.frame_start == yaap::WindowFrameBound::OFFSET_FOLLOWING) &&
						we.start_offset < 0)
						return Reject("GROUPS start offset cannot be negative");
					if ((we.frame_end == yaap::WindowFrameBound::OFFSET_PRECEDING ||
						 we.frame_end == yaap::WindowFrameBound::OFFSET_FOLLOWING) &&
						we.end_offset < 0)
						return Reject("GROUPS end offset cannot be negative");
				}
				if (we.frame_mode == yaap::WindowFrameMode::ROWS)
				{
					if ((we.frame_start == yaap::WindowFrameBound::OFFSET_PRECEDING ||
						 we.frame_start == yaap::WindowFrameBound::OFFSET_FOLLOWING) &&
						we.start_offset < 0)
						return Reject("ROWS start offset cannot be negative");
					if ((we.frame_end == yaap::WindowFrameBound::OFFSET_PRECEDING ||
						 we.frame_end == yaap::WindowFrameBound::OFFSET_FOLLOWING) &&
						we.end_offset < 0)
						return Reject("ROWS end offset cannot be negative");
				}
				if (we.frame_mode == yaap::WindowFrameMode::RANGE &&
					(we.kind == yaap::WindowFunctionKind::SUM ||
					 we.kind == yaap::WindowFunctionKind::COUNT ||
					 we.kind == yaap::WindowFunctionKind::COUNT_STAR ||
					 we.kind == yaap::WindowFunctionKind::AVG ||
					 we.kind == yaap::WindowFunctionKind::MIN ||
					 we.kind == yaap::WindowFunctionKind::MAX ||
					 we.kind == yaap::WindowFunctionKind::FIRST_VALUE ||
					 we.kind == yaap::WindowFunctionKind::LAST_VALUE ||
					 we.kind == yaap::WindowFunctionKind::NTH_VALUE))
				{
					const bool has_start_off =
						we.frame_start == yaap::WindowFrameBound::OFFSET_PRECEDING ||
						we.frame_start == yaap::WindowFrameBound::OFFSET_FOLLOWING;
					const bool has_end_off =
						we.frame_end == yaap::WindowFrameBound::OFFSET_PRECEDING ||
						we.frame_end == yaap::WindowFrameBound::OFFSET_FOLLOWING;
					if (has_start_off || has_end_off)
					{
						if (w.orders.size() != 1 || w.orders[0] == nullptr)
							return Reject("RANGE frame with offset requires single ORDER BY expression");
						const LogicalTypeId kid = w.orders[0]->return_type.id;
						auto valid_range_offset = [&](const yaap::WindowRangeOffset &off) -> bool {
							if (off.is_null || off.is_negative || off.is_nan)
								return false;
							switch (kid)
							{
								case LogicalTypeId::SMALLINT:
								case LogicalTypeId::INTEGER:
								case LogicalTypeId::BIGINT:
									return off.kind == yaap::WindowRangeOffsetKind::INT64;
								case LogicalTypeId::DECIMAL:
									return off.kind == yaap::WindowRangeOffsetKind::DECIMAL_WIDE ||
										   off.kind == yaap::WindowRangeOffsetKind::INT64;
								case LogicalTypeId::REAL:
								case LogicalTypeId::DOUBLE:
									return off.kind == yaap::WindowRangeOffsetKind::FLOAT64;
								case LogicalTypeId::DATE:
								case LogicalTypeId::TIMESTAMP:
								case LogicalTypeId::TIMESTAMPTZ:
								case LogicalTypeId::TIME:
									return off.kind == yaap::WindowRangeOffsetKind::INTERVAL;
								default:
									return false;
							}
						};
						if ((has_start_off && !valid_range_offset(we.start_range_offset)) ||
							(has_end_off && !valid_range_offset(we.end_range_offset)))
							return Reject("unsupported RANGE window offset type or value");
					}
				}
				for (const yaap::Expression *a : we.args)
				{
					auto r = ValidateExpression(a);
					if (!r.supported) return r;
				}
				if (we.filter_expr != nullptr)
				{
					if (we.kind != yaap::WindowFunctionKind::SUM &&
						we.kind != yaap::WindowFunctionKind::COUNT &&
						we.kind != yaap::WindowFunctionKind::COUNT_STAR &&
						we.kind != yaap::WindowFunctionKind::AVG &&
						we.kind != yaap::WindowFunctionKind::MIN &&
						we.kind != yaap::WindowFunctionKind::MAX)
					{
						return Reject("FILTER clause is only supported on aggregate window functions");
					}
					if (we.filter_expr->return_type.id != LogicalTypeId::BOOLEAN)
						return Reject("window FILTER expression must be boolean");
					auto r = ValidateExpression(we.filter_expr);
					if (!r.supported) return r;
				}
			}
			break;
		}

		case yaap::PhysicalOperatorType::LIMIT:
		{
			if (op.children.size() != 1 || !op.children[0])
				return Reject("LIMIT requires one non-null child");
			const auto &lim = static_cast<const yaap::PhysicalLimit &>(op);
			if (lim.limit_count != nullptr)
			{
				auto r = ValidateExpression(lim.limit_count);
				if (!r.supported) return r;
			}
			bool has_limit = false;
			uint64_t cnt = 0;
			if (!TryParseLimitCountSpec(lim.limit_count, has_limit, cnt))
				return Reject("LIMIT count is not a non-negative or NULL constant");
			if (lim.limit_offset != nullptr)
			{
				auto ro = ValidateExpression(lim.limit_offset);
				if (!ro.supported) return ro;
				uint64_t off = 0;
				if (!TryParseLimitOffsetSpec(lim.limit_offset, off))
					return Reject("LIMIT offset is not a non-negative or NULL constant");
			}
			break;
		}

		case yaap::PhysicalOperatorType::EXPAND_ROWS:
		{
			if (op.children.size() != 1 || !op.children[0])
				return Reject("EXPAND_ROWS requires one non-null child");
			const auto &expand = static_cast<const yaap::PhysicalExpandRows &>(op);
			if (expand.repeat_count == nullptr ||
				expand.repeat_count->type != yaap::ExpressionType::BOUND_COLUMN_REF)
				return Reject("EXPAND_ROWS repeat_count must be a bound column ref");
			auto r = ValidateExpression(expand.repeat_count);
			if (!r.supported) return r;
			if (expand.repeat_count->return_type.id != LogicalTypeId::BIGINT)
				return Reject("EXPAND_ROWS repeat_count must be BIGINT");
			break;
		}

		case yaap::PhysicalOperatorType::SET_OPERATION:
		{
			if (op.children.size() != 2 || !op.children[0] || !op.children[1])
				return Reject("SET_OPERATION requires two non-null children");
			const auto &setop = static_cast<const yaap::PhysicalSetOperation &>(op);
			if (setop.setop_type != yaap::SetOperationType::UNION || !setop.all)
				return Reject("only UNION ALL physical set operations are supported");
			if (setop.outputs.empty())
				return Reject("SET_OPERATION missing output bindings");
			break;
		}

		case yaap::PhysicalOperatorType::CROSS_PRODUCT:
			if (op.children.size() != 2 || !op.children[0] || !op.children[1])
				return Reject("CROSS_PRODUCT expects two non-null children");
			break;

		case yaap::PhysicalOperatorType::DELIM_SCAN:
		{
			if (!op.children.empty())
				return Reject("DELIM_SCAN should not have children");
			const auto &scan = static_cast<const yaap::PhysicalDelimScan &>(op);
			if (scan.correlated_columns.empty())
				return Reject("DELIM_SCAN missing correlated columns");
			if (scan.delim_outer_child == nullptr)
				return Reject("DELIM_SCAN missing bound outer input");
			if (scan.delim_outer_bindings.size() != scan.correlated_columns.size())
				return Reject("DELIM_SCAN outer binding count mismatch");
			std::set<std::pair<size_t, size_t>> outer_cols;
			for (const auto &oc : scan.delim_outer_child->outputs)
				outer_cols.insert({oc.binding.table_index.index, oc.binding.column_index.index});
			for (const auto &cb : scan.delim_outer_bindings)
			{
				if (outer_cols.find({cb.table_index.index, cb.column_index.index}) == outer_cols.end())
					return Reject("DELIM_SCAN correlated column not exposed by outer input");
			}
			break;
		}

		case yaap::PhysicalOperatorType::MATERIALIZED_CTE:
		{
			if (op.children.size() != 2 || !op.children[0] || !op.children[1])
				return Reject("MATERIALIZED_CTE expects two non-null children");
			const auto &cte = static_cast<const yaap::PhysicalMaterializedCTE &>(op);
			if (cte.output_bindings.empty())
				return Reject("MATERIALIZED_CTE missing output bindings");
			break;
		}

		case yaap::PhysicalOperatorType::RECURSIVE_CTE:
		{
			if (op.children.size() != 3 || !op.children[0] || !op.children[1] || !op.children[2])
				return Reject("RECURSIVE_CTE expects three non-null children");
			const auto &rec = static_cast<const yaap::PhysicalRecursiveCTE &>(op);
			if (rec.output_bindings.empty() ||
				rec.output_bindings.size() != rec.recursive_output_bindings.size() ||
				rec.output_bindings.size() != rec.output_types.size())
				return Reject("RECURSIVE_CTE column metadata mismatch");
			if (rec.output_types.size() > yaap::core::kDataChunkMaxSlots)
				return Reject("RECURSIVE_CTE exceeds maximum DataChunk column capacity");
			for (const auto &lt : rec.output_types)
			{
				if (!lt.IsValid() || !lt.IsPassThroughSafe())
					return Reject("RECURSIVE_CTE unsupported column type: " + lt.ToString());
				if (!rec.union_all && !lt.SupportsHashEq())
					return Reject("RECURSIVE_CTE UNION requires hash/equality-capable column types");
			}
			std::function<bool(const yaap::PhysicalOperator *)> has_delim_scan =
				[&](const yaap::PhysicalOperator *node) -> bool {
					if (!node)
						return false;
					if (node->type == yaap::PhysicalOperatorType::DELIM_SCAN)
						return true;
					for (const auto &ch : node->children)
					{
						if (has_delim_scan(ch.get()))
							return true;
					}
					return false;
				};
			if (has_delim_scan(rec.children[0].get()) || has_delim_scan(rec.children[1].get()))
				return Reject("RECURSIVE_CTE does not support outer DELIM_SCAN correlation");
			break;
		}

		case yaap::PhysicalOperatorType::CTE_SCAN:
		{
			if (!op.children.empty())
				return Reject("CTE_SCAN should not have children");
			const auto &scan = static_cast<const yaap::PhysicalCTEScan &>(op);
			if (scan.outputs.empty())
				return Reject("CTE_SCAN missing outputs");
			break;
		}

		case yaap::PhysicalOperatorType::DUMMY_SCAN:
		{
			if (!op.children.empty())
				return Reject("DUMMY_SCAN should not have children");
			break;
		}

		case yaap::PhysicalOperatorType::VALUES_SCAN:
		{
			if (!op.children.empty())
				return Reject("VALUES_SCAN should not have children");
			const auto &v = static_cast<const yaap::PhysicalValuesScan &>(op);
			if (v.column_types.empty())
				return Reject("VALUES_SCAN requires at least one column");
			if (v.column_types.size() > yaap::core::kDataChunkMaxSlots)
				return Reject("VALUES_SCAN exceeds maximum DataChunk column capacity");
			for (const auto &ct : v.column_types)
			{
				if (!ct.logical_type.IsValid() || !ct.logical_type.IsPassThroughSafe())
					return Reject("VALUES_SCAN unsupported column type: " + ct.logical_type.ToString());
			}
			for (const auto &row : v.rows)
			{
				if (row.size() != v.column_types.size())
					return Reject("VALUES_SCAN row width mismatch");
				for (const yaap::Expression *e : row)
				{
					auto r = ValidateExpression(e);
					if (!r.supported)
						return r;
				}
			}
			break;
		}
	}

	for (const auto &ch : op.children)
	{
		if (!ch)
			return Reject("physical operator has null child");
		auto r = ValidateNode(*ch, reg);
		if (!r.supported)
			return r;
	}
	return {true, ""};
}

/* `FETCH FIRST n ROWS WITH TIES` is evaluated by `PhysicalOrder` directly
 * above the `ORDER BY`, so it works both at top level and inside subqueries.
 * Top-N cannot be used because a fixed-size heap cannot hold an unbounded
 * number of peers. */
CapabilityValidationResult
ValidateWithTiesLimits(const yaap::PhysicalOperator &op)
{
	if (op.type == yaap::PhysicalOperatorType::LIMIT)
	{
		const auto &lim = static_cast<const yaap::PhysicalLimit &>(op);
		if (lim.with_ties)
		{
			if (op.children.size() != 1 || !op.children[0] ||
				op.children[0]->type != yaap::PhysicalOperatorType::ORDER_BY)
				return Reject("WITH TIES limit requires the ORDER BY directly below it");
		}
	}
	for (const auto &ch : op.children)
	{
		if (!ch)
			return Reject("physical operator has null child");
		auto r = ValidateWithTiesLimits(*ch);
		if (!r.supported)
			return r;
	}
	return {true, ""};
}

}  // namespace

CapabilityValidationResult
PlanCapabilityValidator::Validate(const yaap::PhysicalOperator &root, const TypeRegistry &reg)
{
	auto ties = ValidateWithTiesLimits(root);
	if (!ties.supported)
		return ties;
	return ValidateNode(root, reg);
}

}  // namespace yaap::postgres
