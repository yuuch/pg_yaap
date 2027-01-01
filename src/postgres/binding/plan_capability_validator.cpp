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
			if (attr->attisdropped || pg_yaap_compat_att_is_generated_virtual(attr))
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
			if (attr->attisdropped || pg_yaap_compat_att_is_generated_virtual(attr))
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
	const auto phys_cap = yaap::PhysicalCapabilityValidator::Validate(plan);
	if (!phys_cap.supported)
		return CapabilityValidationResult{false, phys_cap.reason};

	return ValidatePgHostBindingsNode(*plan.root, plan.type_registry);
}

}  // namespace yaap::postgres
