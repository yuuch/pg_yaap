extern "C" {
#include "postgres/compat/pg_compat.h"
#include "access/relation.h"
#include "catalog/pg_type_d.h"
#include "utils/lsyscache.h"
#include "utils/rel.h"
}

#include "postgres/binding/plan_capability_validator.hpp"
#include "optimizer/physical/physical_capability_validator.hpp"
#include "postgres/catalog/pg_access_path.hpp"
#include "postgres/catalog/pg_stats_provider.hpp"
#include "postgres/compat/pg_catalog_raii.hpp"
#include "postgres/functions/function_binder.hpp"
#include "postgres/functions/prosupport_validator.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "types/external_type.hpp"

#include <string>
#include <utility>
#include <vector>

namespace yaap::postgres {

using yaap::core::LogicalType;
using yaap::core::TypeRegistry;

namespace {

inline CapabilityValidationResult
Reject(std::string msg)
{
	return CapabilityValidationResult{false, std::move(msg)};
}

bool
TableScanColExceedsCapHost(const yaap::PhysicalTableScan &scan,
                           size_t col_idx,
                           int64_t cap,
                           void *ctx)
{
	bool &used_live_sample = *static_cast<bool *>(ctx);
	if (!scan.is_partitioned)
	{
		const Oid relid = static_cast<Oid>(scan.relid);
		const AttrNumber attno = static_cast<AttrNumber>(col_idx + 1);
		if (!OidIsValid(relid))
			return true;
		bool found_stats = false;
		if (PgStatsProvider::RelAttrBigintExceedsCap(
				static_cast<uint32_t>(relid), attno, false, cap, found_stats))
			return true;
		if (!found_stats)
		{
			const bool exceeds = PgStatsProvider::UnanalyzedRelAttrBigintExceedsCap(
				static_cast<uint32_t>(relid), attno, cap);
			if (!exceeds)
				used_live_sample = true;
			return exceeds;
		}
		return false;
	}

	if (scan.partitions.empty())
		return false;

	bool found_parent_stats = false;
	const Oid parent_oid = static_cast<Oid>(scan.relid);
	if (OidIsValid(parent_oid))
	{
		if (PgStatsProvider::RelAttrBigintExceedsCap(
				static_cast<uint32_t>(parent_oid), static_cast<int16_t>(col_idx + 1), true, cap, found_parent_stats))
			return true;
	}
	for (const auto &leaf : scan.partitions)
	{
		const Oid leaf_oid = static_cast<Oid>(leaf.relid);
		if (!OidIsValid(leaf_oid) ||
		    col_idx >= leaf.parent_to_leaf_attno.size() ||
		    leaf.parent_to_leaf_attno[col_idx] <= 0)
		{
			return true;
		}
		const AttrNumber leaf_att = static_cast<AttrNumber>(leaf.parent_to_leaf_attno[col_idx]);
		bool found_leaf_stats = false;
		if (PgStatsProvider::RelAttrBigintExceedsCap(
				static_cast<uint32_t>(leaf_oid), leaf_att, false, cap, found_leaf_stats))
			return true;
		if (!found_leaf_stats && !found_parent_stats)
		{
			if (PgStatsProvider::UnanalyzedRelAttrBigintExceedsCap(
					static_cast<uint32_t>(leaf_oid), leaf_att, cap))
				return true;
			used_live_sample = true;
		}
	}
	return false;
}

CapabilityValidationResult
ValidateExprPgProsupport(const yaap::Expression *expr)
{
	if (expr == nullptr)
		return {true, ""};
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			if (!VerifyBoundFuncProsupportSimplify(fn))
				return Reject("PostgreSQL prosupport rejected constant arguments for: " + fn.function_name);
			for (const auto &ch : fn.children)
			{
				auto r = ValidateExprPgProsupport(ch.get());
				if (!r.supported)
					return r;
			}
			return ValidateExprPgProsupport(fn.filter_expr.get());
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto &agg = static_cast<const yaap::BoundAggregateExpression &>(*expr);
			for (const auto &ch : agg.children)
			{
				auto r = ValidateExprPgProsupport(ch.get());
				if (!r.supported)
					return r;
			}
			auto rf = ValidateExprPgProsupport(agg.filter_expr.get());
			if (!rf.supported)
				return rf;
			for (const auto &ok : agg.order_by)
			{
				auto ro = ValidateExprPgProsupport(ok.expr.get());
				if (!ro.supported)
					return ro;
			}
			for (const auto &da : agg.direct_args)
			{
				auto rd = ValidateExprPgProsupport(da.get());
				if (!rd.supported)
					return rd;
			}
			return {true, ""};
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression &>(*expr).children)
			{
				auto r = ValidateExprPgProsupport(ch.get());
				if (!r.supported)
					return r;
			}
			return {true, ""};
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &c = static_cast<const yaap::BoundCaseExpression &>(*expr);
			for (const auto &chk : c.case_checks)
			{
				auto rw = ValidateExprPgProsupport(chk.when_expr.get());
				if (!rw.supported)
					return rw;
				auto rt = ValidateExprPgProsupport(chk.then_expr.get());
				if (!rt.supported)
					return rt;
			}
			return ValidateExprPgProsupport(c.else_expr.get());
		}
		case yaap::ExpressionType::BOUND_CAST:
			return ValidateExprPgProsupport(
				static_cast<const yaap::BoundCastExpression &>(*expr).child.get());
		default:
			return {true, ""};
	}
}

CapabilityValidationResult
ValidatePgTableScanCatalog(const yaap::PhysicalTableScan &scan)
{
	ScopedRelation rel = ScopedRelation::Open(scan.relid, AccessShareLock);
	if (!rel)
		return Reject("table scan relation_open failed");
	TupleDesc tupdesc = RelationGetDescr(rel.get());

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
				return Reject("table scan column index out of range");
			const LogicalType &lt = scan.column_types[attidx].logical_type;
			if (!lt.IsValid() || !lt.IsPassThroughSafe())
				return Reject("table scan projects unsupported column type");
			if (scan.is_partitioned)
			{
				for (const auto &leaf : scan.partitions)
				{
					if (static_cast<size_t>(attidx) >= leaf.parent_to_leaf_attno.size() ||
					    leaf.parent_to_leaf_attno[attidx] <= 0)
						return Reject("partition leaf missing parent column attno mapping");
				}
			}
		}
		if (non_dropped == 0)
			return Reject("table scan relation has no non-dropped columns");
	}
	else
	{
		for (const yaap::ProjectionIndex &proj : scan.projected_columns)
		{
			if (proj.index >= static_cast<size_t>(tupdesc->natts))
				return Reject("table scan projected column index out of range");
			Form_pg_attribute attr = TupleDescAttr(tupdesc, static_cast<int>(proj.index));
			if (attr->attisdropped || attr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL)
				return Reject("table scan projected column index dropped or virtual generated");
		}
	}
	rel.Close();

	if (scan.access_path.IsIndexOrBitmap())
	{
		auto check_pg_keys = [](const std::vector<yaap::IndexScanKeyBound> &keys)
			-> CapabilityValidationResult {
			for (const auto &kb : keys)
			{
				if (kb.kind == yaap::IndexKeyBoundKind::SCALAR_CMP ||
				    kb.kind == yaap::IndexKeyBoundKind::IN_LIST)
				{
					const auto *hkb = ExtractPgIndexKeyBinding(kb);
					if (hkb == nullptr ||
					    !OidIsValid(static_cast<Oid>(hkb->op_func_oid)) ||
					    !OidIsValid(static_cast<Oid>(hkb->rhs_type_oid)))
						return Reject("index scan key bound missing operator proc or RHS type OID");
					if (kb.kind == yaap::IndexKeyBoundKind::IN_LIST &&
					    !OidIsValid(static_cast<Oid>(hkb->array_type_oid)))
						return Reject("index IN_LIST key bound missing array type OID");
					for (const yaap::Expression *arg : kb.args)
					{
						auto ar = ValidateExprPgProsupport(arg);
						if (!ar.supported)
							return ar;
					}
				}
			}
			return {true, ""};
		};

		if (scan.access_path.method == yaap::TableAccessMethod::BITMAP_HEAP_SCAN)
		{
			for (const auto &bn : scan.access_path.bitmap_nodes)
			{
				if (bn.kind == yaap::BitmapNodeKind::INDEX_LEAF)
				{
					auto kr = check_pg_keys(bn.keys);
					if (!kr.supported)
						return kr;
				}
			}
		}
		else
		{
			auto kr = check_pg_keys(scan.access_path.index_keys);
			if (!kr.supported)
				return kr;
		}
	}
	return {true, ""};
}

CapabilityValidationResult
ValidatePgHostBindingsNode(const yaap::PhysicalOperator &op, const TypeRegistry &reg)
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

	for (const auto &owned_expr : op.expression_storage)
	{
		auto er = ValidateExprPgProsupport(owned_expr.get());
		if (!er.supported)
			return er;
	}

	if (op.type == yaap::PhysicalOperatorType::TABLE_SCAN)
	{
		auto sr = ValidatePgTableScanCatalog(static_cast<const yaap::PhysicalTableScan &>(op));
		if (!sr.supported)
			return sr;
	}
	else if (op.type == yaap::PhysicalOperatorType::HASH_GROUP_BY)
	{
		const auto &agg = static_cast<const yaap::PhysicalHashAggregate &>(op);
		for (const yaap::Expression *e : agg.expressions)
		{
			if (e == nullptr || e->type != yaap::ExpressionType::BOUND_AGGREGATE)
				continue;
			const auto &ba = static_cast<const yaap::BoundAggregateExpression &>(*e);
			if (ba.bound_agg.IsArrayAgg() && ba.children.size() == 1 && ba.children[0])
			{
				const LogicalType &elem_lt = ba.children[0]->return_type;
				const Oid in_oid = resolve_pg_oid(elem_lt);
				if (elem_lt.physical_type == yaap::core::PhysicalType::VAR_BYTES &&
				    OidIsValid(in_oid) &&
				    OidIsValid(PgEdgeCodec::PgElementOidForArrayOid(in_oid)))
					return Reject("nested ARRAY_AGG (2D array) is not supported");
			}
		}
	}

	for (const auto &ch : op.children)
	{
		if (ch != nullptr)
		{
			auto cr = ValidatePgHostBindingsNode(*ch, reg);
			if (!cr.supported)
				return cr;
		}
	}
	return {true, ""};
}

}  // namespace

CapabilityValidationResult
PlanCapabilityValidator::Validate(const yaap::PhysicalPlan &plan)
{
	bool used_live_sample = false;
	const auto phys_cap = yaap::PhysicalCapabilityValidator::Validate(
		plan, &TableScanColExceedsCapHost, &used_live_sample);
	if (!phys_cap.supported)
		return CapabilityValidationResult{false, phys_cap.reason, false};

	auto host_cap = ValidatePgHostBindingsNode(*plan.root, plan.type_registry);
	if (!host_cap.supported)
		return host_cap;
	host_cap.used_live_heap_sample = used_live_sample;
	return host_cap;
}

}  // namespace yaap::postgres
