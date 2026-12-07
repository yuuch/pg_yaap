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

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <set>
#include <string>
#include <utility>

namespace yaap::postgres {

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
TryParseLimitCountSpec(const yaap::Expression *expr, bool &out_has_limit, uint64_t &out)
{
	if (IsNullLimitConstant(expr))
	{
		out_has_limit = false;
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
	return TryParseLimitValue(expr, out);
}

bool
ResolveSourceColumnBinding(const yaap::PhysicalOperator *op,
						   yaap::ColumnBinding binding,
						   yaap::ColumnBinding &out_binding)
{
	while (op != nullptr)
	{
		if (op->type == yaap::PhysicalOperatorType::PROJECTION)
		{
			const auto *proj = static_cast<const yaap::PhysicalProjection *>(op);
			if (binding.table_index.index == proj->table_index.index &&
				binding.column_index.index < proj->select_list.size())
			{
				const auto *sel = proj->select_list[binding.column_index.index];
				if (sel != nullptr && sel->type == yaap::ExpressionType::BOUND_COLUMN_REF)
				{
					binding = static_cast<const yaap::BoundColumnRefExpression *>(sel)->binding;
					op = proj->children.empty() ? nullptr : proj->children[0].get();
					continue;
				}
				return false;
			}
			op = proj->children.empty() ? nullptr : proj->children[0].get();
			continue;
		}
		if (op->type == yaap::PhysicalOperatorType::FILTER ||
			op->type == yaap::PhysicalOperatorType::ORDER_BY ||
			op->type == yaap::PhysicalOperatorType::LIMIT)
		{
			op = op->children.empty() ? nullptr : op->children[0].get();
			continue;
		}
		out_binding = binding;
		return true;
	}
	out_binding = binding;
	return true;
}

const yaap::BoundColumnRefExpression *
ExtractColumnRefAllowWideningCast(const yaap::Expression *expr)
{
	while (expr != nullptr && expr->type == yaap::ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const yaap::BoundCastExpression *>(expr);
		const auto &src = cast->child ? cast->child->return_type : LogicalType::Invalid();
		const auto &dst = cast->return_type;
		const bool safe_injective =
			src.IsValid() && dst.IsValid() &&
			((src.id == dst.id) ||
			 (src.IsSignedIntegral() && dst.IsSignedIntegral() &&
			  yaap::core::PhysicalTypeByteWidth(dst.physical_type) >=
			  yaap::core::PhysicalTypeByteWidth(src.physical_type)) ||
			 (src.id == LogicalTypeId::UINTEGER && dst.IsSignedIntegral() &&
			  yaap::core::PhysicalTypeByteWidth(dst.physical_type) > 4) ||
			 (src.IsStringLike() && dst.IsStringLike() &&
			  src.id != LogicalTypeId::BPCHAR && dst.id != LogicalTypeId::BPCHAR));
		if (!safe_injective)
			return nullptr;
		expr = cast->child.get();
	}
	if (expr != nullptr && expr->type == yaap::ExpressionType::BOUND_COLUMN_REF)
		return static_cast<const yaap::BoundColumnRefExpression *>(expr);
	return nullptr;
}

bool
TableScanHasUniqueIndexCoveringCols(unsigned int relid,
									const yaap::PhysicalTableScan &scan,
									const std::set<size_t> &equated_col_indices)
{
	if (relid == InvalidOid || equated_col_indices.empty())
		return false;

	/* Convert ProjectionIndex (0-based descriptor attidx, excluding dropped columns) to 1-based attnum. */
	std::set<AttrNumber> equated_attnums;
	for (size_t col_idx : equated_col_indices)
		equated_attnums.insert(static_cast<AttrNumber>(col_idx + 1));

	Relation rel = relation_open(relid, AccessShareLock);
	if (rel == nullptr)
		return false;
	List *idx_list = RelationGetIndexList(rel);
	bool found_unique = false;
	ListCell *lc;
	foreach (lc, idx_list)
	{
		Oid idx_oid = lfirst_oid(lc);
		HeapTuple idx_tup = SearchSysCache1(INDEXRELID, ObjectIdGetDatum(idx_oid));
		if (!HeapTupleIsValid(idx_tup))
			continue;
		Form_pg_index idx = (Form_pg_index) GETSTRUCT(idx_tup);
		const bool eligible =
			idx->indisunique &&
			idx->indisvalid &&
			idx->indisready &&
			idx->indimmediate &&
			idx->indnkeyatts > 0 &&
			heap_attisnull(idx_tup, Anum_pg_index_indexprs, NULL) &&
			heap_attisnull(idx_tup, Anum_pg_index_indpred, NULL);
		bool covers_all_keys = eligible;
		if (covers_all_keys)
		{
			for (int k = 0; k < idx->indnkeyatts; ++k)
			{
				const AttrNumber attno = idx->indkey.values[k];
				if (attno <= 0 || equated_attnums.find(attno) == equated_attnums.end())
				{
					covers_all_keys = false;
					break;
				}
			}
		}
		ReleaseSysCache(idx_tup);
		if (covers_all_keys)
		{
			found_unique = true;
			break;
		}
	}
	list_free(idx_list);
	relation_close(rel, AccessShareLock);
	(void) scan;
	return found_unique;
}

bool
SubtreeAtMostOneRow(const yaap::PhysicalOperator *op,
					const std::set<std::pair<size_t, size_t>> &equated_bindings)
{
	while (op != nullptr)
	{
		if (op->type == yaap::PhysicalOperatorType::PROJECTION ||
			op->type == yaap::PhysicalOperatorType::FILTER ||
			op->type == yaap::PhysicalOperatorType::ORDER_BY)
		{
			op = op->children.empty() ? nullptr : op->children[0].get();
			continue;
		}
		if (op->type == yaap::PhysicalOperatorType::MATERIALIZED_CTE)
		{
			op = op->children.size() == 2 ? op->children[1].get() : nullptr;
			continue;
		}
		if (op->type == yaap::PhysicalOperatorType::LIMIT)
		{
			const auto *lim = static_cast<const yaap::PhysicalLimit *>(op);
			int64_t cnt = -1;
			if (TryGetNonNegativeIntConstant(lim->limit_count, cnt) && cnt <= 1)
				return true;
			op = op->children.empty() ? nullptr : op->children[0].get();
			continue;
		}
		if (op->type == yaap::PhysicalOperatorType::HASH_GROUP_BY)
		{
			const auto *agg = static_cast<const yaap::PhysicalHashAggregate *>(op);
			if (agg->groups.empty())
				return true;
			for (size_t g = 0; g < agg->groups.size(); ++g)
			{
				const bool direct_group =
					equated_bindings.count({agg->group_index.index, g}) > 0;
				bool underlying_col = false;
				if (!direct_group && agg->groups[g] != nullptr)
				{
					if (const auto *gr = ExtractColumnRefAllowWideningCast(agg->groups[g]))
						underlying_col = equated_bindings.count(
							{gr->binding.table_index.index, gr->binding.column_index.index}) > 0;
				}
				if (!direct_group && !underlying_col)
					return false;
			}
			return true;
		}
		if (op->type == yaap::PhysicalOperatorType::TABLE_SCAN)
		{
			const auto *scan = static_cast<const yaap::PhysicalTableScan *>(op);
			std::set<size_t> scan_equated_cols;
			for (const auto &b : equated_bindings)
			{
				if (b.first == scan->table_index.index)
					scan_equated_cols.insert(b.second);
			}
			return TableScanHasUniqueIndexCoveringCols(scan->relid, *scan, scan_equated_cols);
		}
		if (op->type == yaap::PhysicalOperatorType::CROSS_PRODUCT)
		{
			return op->children.size() == 2 &&
				   SubtreeAtMostOneRow(op->children[0].get(), equated_bindings) &&
				   SubtreeAtMostOneRow(op->children[1].get(), equated_bindings);
		}
		if (op->type == yaap::PhysicalOperatorType::HASH_JOIN)
		{
			const auto *ij = static_cast<const yaap::PhysicalHashJoin *>(op);
			if (ij->join_type != yaap::JOIN_INNER ||
				ij->children.size() != 2 || !ij->children[0] || !ij->children[1])
				return false;
			std::set<size_t> ltables;
			std::set<size_t> rtables;
			CollectOutputTableIndexes(ij->children[0].get(), ltables);
			CollectOutputTableIndexes(ij->children[1].get(), rtables);

			std::set<std::pair<size_t, size_t>> eq_with_left = equated_bindings;
			std::set<std::pair<size_t, size_t>> eq_with_right = equated_bindings;
			auto add_resolved_pair = [&](const yaap::Expression *side_expr,
										 std::set<std::pair<size_t, size_t>> &target_set,
										 const yaap::PhysicalOperator *subtree) {
				if (const auto *cr = ExtractColumnRefAllowWideningCast(side_expr))
				{
					yaap::ColumnBinding resolved;
					if (ResolveSourceColumnBinding(subtree, cr->binding, resolved))
						target_set.emplace(resolved.table_index.index, resolved.column_index.index);
				}
			};
			for (const yaap::Expression *cond : ij->conditions)
			{
				const yaap::Expression *rside = nullptr;
				if (ConditionSeparatesSides(cond, ltables, rtables, &rside))
				{
					const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*cond);
					const yaap::Expression *lside = (fn.children[1].get() == rside)
						? fn.children[0].get() : fn.children[1].get();
					add_resolved_pair(lside, eq_with_left, ij->children[0].get());
					add_resolved_pair(rside, eq_with_right, ij->children[1].get());
				}
			}
			const bool left_alone_unique = SubtreeAtMostOneRow(ij->children[0].get(), equated_bindings);
			const bool right_alone_unique = SubtreeAtMostOneRow(ij->children[1].get(), equated_bindings);
			if (left_alone_unique && right_alone_unique)
				return true;
			if (left_alone_unique && SubtreeAtMostOneRow(ij->children[1].get(), eq_with_right))
				return true;
			if (right_alone_unique && SubtreeAtMostOneRow(ij->children[0].get(), eq_with_left))
				return true;
			return false;
		}
		return false;
	}
	return false;
}

bool
IsSingleJoinBuildUnique(const yaap::PhysicalHashJoin &j,
						const std::set<size_t> &left_tables,
						const std::set<size_t> &right_tables)
{
	std::set<std::pair<size_t, size_t>> equated_rhs_bindings;
	for (const yaap::Expression *cond : j.conditions)
	{
		const yaap::Expression *rside = nullptr;
		if (!ConditionSeparatesSides(cond, left_tables, right_tables, &rside) || rside == nullptr)
			continue;
		if (const auto *cr = ExtractColumnRefAllowWideningCast(rside))
		{
			yaap::ColumnBinding resolved;
			if (ResolveSourceColumnBinding(j.children[1].get(), cr->binding, resolved))
				equated_rhs_bindings.emplace(resolved.table_index.index, resolved.column_index.index);
		}
	}
	return SubtreeAtMostOneRow(j.children[1].get(), equated_rhs_bindings);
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
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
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
		   (t.SupportsByteHashEq() || t.IsNumericOrInt() || t.IsFloatingPoint());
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
		/*
		 * Executor MIN_STRING/MAX_STRING compares via
		 * PgEdgeCodec::CompareTextDefaultCollation (varstr_cmp with the default
		 * collation), which is the column's order only when the column uses the
		 * default collation.  A column with an explicit C collation (C, POSIX,
		 * pg_c_utf8) sorts by bytes: the same order only inside a database whose
		 * default collation sorts by bytes too.  Elsewhere it has to stay on
		 * PostgreSQL, otherwise min()/max() answered with the default locale's
		 * order (in an en_US.UTF-8 database min('ab', 'AbC', 'Za') came back as
		 * 'Za').
		 */
		const bool default_collation =
			(t.collation_tag == 0 ||
			 t.collation_tag == static_cast<uint32_t>(PgEdgeCodec::PgDefaultCollationOid()));
		if (!t.SupportsByteHashEq())
			return false;
		if (default_collation)
			return true;
		return t.SupportsByteOrder() &&
			   pg_yaap_compat_collation_is_c(static_cast<Oid>(PgEdgeCodec::PgDefaultCollationOid()));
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
			if (attr->attisdropped)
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
			if (proj.index >= static_cast<size_t>(tupdesc->natts) ||
				TupleDescAttr(tupdesc, static_cast<int>(proj.index))->attisdropped)
			{
				relation_close(rel, AccessShareLock);
				return Reject("table scan projected column index invalid or dropped");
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
		auto r = ValidateExpression(e, /*allow_root_aggregate=*/true);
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
				if (!e->return_type.SupportsByteHashEq())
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
				if (j.conditions.size() != 1 || !has_equi_key)
					return Reject("MARK hash join requires exactly one equality key and no residuals");
			}
			else if (j.join_type == yaap::JOIN_LEFT ||
					 j.join_type == yaap::JOIN_RIGHT ||
					 j.join_type == yaap::JOIN_FULL)
			{
				if (!has_equi_key)
					return Reject("outer hash join requires at least one equi-join key");
			}
			else if (j.join_type == yaap::JOIN_SINGLE)
			{
				if (!IsSingleJoinBuildUnique(j, left_tables, right_tables))
					return Reject("scalar subquery join without guaranteed single-row build cardinality is not supported");
			}
			break;
		}

		case yaap::PhysicalOperatorType::HASH_GROUP_BY:
		{
			if (op.children.size() != 1 || !op.children[0])
				return Reject("HASH_GROUP_BY requires one non-null child");
			auto r = ValidateHashAggregate(static_cast<const yaap::PhysicalHashAggregate &>(op));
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
				if (we.frame_mode == yaap::WindowFrameMode::RANGE &&
					(we.kind == yaap::WindowFunctionKind::SUM ||
					 we.kind == yaap::WindowFunctionKind::COUNT ||
					 we.kind == yaap::WindowFunctionKind::AVG ||
					 we.kind == yaap::WindowFunctionKind::MIN ||
					 we.kind == yaap::WindowFunctionKind::MAX))
				{
					const bool supported_range =
						(we.frame_start == yaap::WindowFrameBound::UNBOUNDED_PRECEDING &&
						 (we.frame_end == yaap::WindowFrameBound::UNBOUNDED_FOLLOWING ||
						  we.frame_end == yaap::WindowFrameBound::CURRENT_ROW)) ||
						(w.orders.empty() &&
						 we.frame_start == yaap::WindowFrameBound::CURRENT_ROW &&
						 we.frame_end == yaap::WindowFrameBound::UNBOUNDED_FOLLOWING);
					if (!supported_range)
						return Reject("RANGE window frame bounds other than UNBOUNDED PRECEDING .. CURRENT ROW/UNBOUNDED FOLLOWING are not supported");
				}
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

		case yaap::PhysicalOperatorType::CTE_SCAN:
		{
			if (!op.children.empty())
				return Reject("CTE_SCAN should not have children");
			const auto &scan = static_cast<const yaap::PhysicalCTEScan &>(op);
			if (scan.outputs.empty())
				return Reject("CTE_SCAN missing outputs");
			break;
		}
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
	(void) reg;
	auto ties = ValidateWithTiesLimits(root);
	if (!ties.supported)
		return ties;
	return ValidateNode(root);
}

}  // namespace yaap::postgres
