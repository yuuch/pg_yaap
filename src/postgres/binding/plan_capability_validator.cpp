extern "C" {
#include "postgres/compat/pg_compat.h"
#include "access/relation.h"
#include "catalog/pg_type_d.h"
#include "utils/lsyscache.h"
#include "utils/rel.h"
}

#include "postgres/binding/plan_capability_validator.hpp"
#include "postgres/catalog/pg_stats_provider.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/functions/function_binder.hpp"
#include "postgres/functions/prosupport_validator.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "types/external_type.hpp"
#include "core/vector/data_chunk.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <set>
#include <vector>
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
TryParseLimitCountSpec(const yaap::Expression *expr, bool &out_has_limit, uint64_t &out)
{
	if (yaap::core::IsNullLimitConstantExpr(expr))
	{
		out_has_limit = false;
		out = 0;
		return true;
	}
	if (yaap::core::IsLimitRuntimeParamExpr(expr))
	{
		out_has_limit = true;
		out = 0;
		return true;
	}
	if (!yaap::core::TryParseLimitConstantUInt64(expr, out))
		return false;
	out_has_limit = true;
	return true;
}

bool
TryParseLimitOffsetSpec(const yaap::Expression *expr, uint64_t &out)
{
	if (yaap::core::IsNullLimitConstantExpr(expr))
	{
		out = 0;
		return true;
	}
	if (yaap::core::IsLimitRuntimeParamExpr(expr))
	{
		out = 0;
		return true;
	}
	return yaap::core::TryParseLimitConstantUInt64(expr, out);
}

constexpr int64_t kVarianceSafeBigintCap = INT64CONST(70000000000);
constexpr int64_t kStddevSafeBigintCap = (INT64CONST(1) << 53);

using ColBindingKey = std::pair<size_t, size_t>;

struct BigintLineageNode {
	enum class Kind {
		TABLE_SCAN_COL,
		EXPR,
		MULTI_EXPR,
		FORWARD_BINDINGS
	};
	Kind kind = Kind::EXPR;
	const yaap::PhysicalTableScan *scan = nullptr;
	size_t col_idx = 0;
	const yaap::Expression *expr = nullptr;
	std::vector<const yaap::Expression *> exprs;
	std::vector<ColBindingKey> sources;
};

using BigintLineageMap = std::map<ColBindingKey, BigintLineageNode>;

void
CollectBigintColumnLineage(const yaap::PhysicalOperator &op, BigintLineageMap &lineage)
{
	auto register_pre_projs = [&](const std::vector<yaap::PhysicalPreProjection> &pps) {
		for (const auto &pp : pps)
		{
			if (pp.expr != nullptr && pp.logical_type.id == LogicalTypeId::BIGINT)
			{
				BigintLineageNode node;
				node.kind = BigintLineageNode::Kind::EXPR;
				node.expr = pp.expr;
				lineage[{pp.binding.table_index.index, pp.binding.column_index.index}] = std::move(node);
			}
		}
	};

	if (op.type == yaap::PhysicalOperatorType::MATERIALIZED_CTE &&
		op.children.size() == 2 && op.children[0] && op.children[1])
	{
		CollectBigintColumnLineage(*op.children[0], lineage);
		const auto &cte = static_cast<const yaap::PhysicalMaterializedCTE &>(op);
		for (size_t idx = 0; idx < cte.output_bindings.size(); ++idx)
		{
			BigintLineageNode node;
			node.kind = BigintLineageNode::Kind::FORWARD_BINDINGS;
			node.sources.push_back({cte.output_bindings[idx].table_index.index,
									cte.output_bindings[idx].column_index.index});
			lineage[{cte.table_index.index, idx}] = std::move(node);
		}
		CollectBigintColumnLineage(*op.children[1], lineage);
		return;
	}
	for (const auto &ch : op.children)
	{
		if (ch)
			CollectBigintColumnLineage(*ch, lineage);
	}
	switch (op.type)
	{
		case yaap::PhysicalOperatorType::TABLE_SCAN:
		{
			const auto &scan = static_cast<const yaap::PhysicalTableScan &>(op);
			for (size_t idx = 0; idx < scan.column_types.size(); ++idx)
			{
				if (scan.column_types[idx].logical_type.id != LogicalTypeId::BIGINT)
					continue;
				BigintLineageNode node;
				node.kind = BigintLineageNode::Kind::TABLE_SCAN_COL;
				node.scan = &scan;
				node.col_idx = idx;
				lineage[{scan.table_index.index, idx}] = std::move(node);
			}
			break;
		}
		case yaap::PhysicalOperatorType::VALUES_SCAN:
		{
			const auto &v = static_cast<const yaap::PhysicalValuesScan &>(op);
			for (size_t idx = 0; idx < v.column_types.size(); ++idx)
			{
				if (v.column_types[idx].logical_type.id != LogicalTypeId::BIGINT)
					continue;
				BigintLineageNode node;
				node.kind = BigintLineageNode::Kind::MULTI_EXPR;
				node.exprs.reserve(v.rows.size());
				for (const auto &row : v.rows)
				{
					if (idx < row.size() && row[idx] != nullptr)
						node.exprs.push_back(row[idx]);
				}
				lineage[{v.table_index.index, idx}] = std::move(node);
			}
			break;
		}
		case yaap::PhysicalOperatorType::CTE_SCAN:
		{
			const auto &scan = static_cast<const yaap::PhysicalCTEScan &>(op);
			for (size_t idx = 0; idx < scan.outputs.size(); ++idx)
			{
				if (scan.outputs[idx].logical_type.id != LogicalTypeId::BIGINT)
					continue;
				BigintLineageNode node;
				node.kind = BigintLineageNode::Kind::FORWARD_BINDINGS;
				node.sources.push_back({scan.cte_index.index, idx});
				lineage[{scan.table_index.index, idx}] = std::move(node);
			}
			break;
		}
		case yaap::PhysicalOperatorType::DELIM_SCAN:
		{
			const auto &scan = static_cast<const yaap::PhysicalDelimScan &>(op);
			const auto &src_bindings =
				(scan.delim_outer_bindings.size() == scan.correlated_columns.size())
					? scan.delim_outer_bindings
					: scan.correlated_columns;
			for (size_t idx = 0; idx < src_bindings.size(); ++idx)
			{
				BigintLineageNode node;
				node.kind = BigintLineageNode::Kind::FORWARD_BINDINGS;
				node.sources.push_back({src_bindings[idx].table_index.index,
										src_bindings[idx].column_index.index});
				lineage[{scan.table_index.index, idx}] = std::move(node);
			}
			break;
		}
		case yaap::PhysicalOperatorType::SET_OPERATION:
		{
			const auto &setop = static_cast<const yaap::PhysicalSetOperation &>(op);
			if (setop.children.size() == 2 && setop.children[0] && setop.children[1])
			{
				const auto &l_outs = setop.children[0]->outputs;
				const auto &r_outs = setop.children[1]->outputs;
				for (size_t idx = 0; idx < setop.outputs.size(); ++idx)
				{
					if (setop.outputs[idx].logical_type.id != LogicalTypeId::BIGINT)
						continue;
					if (idx >= l_outs.size() || idx >= r_outs.size())
						continue;
					BigintLineageNode node;
					node.kind = BigintLineageNode::Kind::FORWARD_BINDINGS;
					node.sources.push_back({l_outs[idx].binding.table_index.index,
											l_outs[idx].binding.column_index.index});
					node.sources.push_back({r_outs[idx].binding.table_index.index,
											r_outs[idx].binding.column_index.index});
					lineage[{setop.table_index.index, idx}] = std::move(node);
				}
			}
			break;
		}
		case yaap::PhysicalOperatorType::PROJECTION:
		{
			const auto &proj = static_cast<const yaap::PhysicalProjection &>(op);
			for (size_t idx = 0; idx < proj.select_list.size(); ++idx)
			{
				const yaap::Expression *e = proj.select_list[idx];
				if (e != nullptr && e->return_type.id == LogicalTypeId::BIGINT)
				{
					BigintLineageNode node;
					node.kind = BigintLineageNode::Kind::EXPR;
					node.expr = e;
					lineage[{proj.table_index.index, idx}] = std::move(node);
				}
			}
			break;
		}
		case yaap::PhysicalOperatorType::HASH_GROUP_BY:
		{
			const auto &agg = static_cast<const yaap::PhysicalHashAggregate &>(op);
			register_pre_projs(agg.pre_projections);
			for (size_t idx = 0; idx < agg.groups.size(); ++idx)
			{
				const yaap::Expression *g = agg.groups[idx];
				if (g != nullptr && g->return_type.id == LogicalTypeId::BIGINT)
				{
					BigintLineageNode node;
					node.kind = BigintLineageNode::Kind::EXPR;
					node.expr = g;
					lineage[{agg.group_index.index, idx}] = std::move(node);
				}
			}
			for (size_t idx = 0; idx < agg.expressions.size(); ++idx)
			{
				const yaap::Expression *e = agg.expressions[idx];
				if (e == nullptr || e->type != yaap::ExpressionType::BOUND_AGGREGATE ||
					e->return_type.id != LogicalTypeId::BIGINT)
					continue;
				const auto &ba = static_cast<const yaap::BoundAggregateExpression &>(*e);
				if ((ba.bound_agg.IsMin() || ba.bound_agg.IsMax()) &&
					ba.children.size() == 1 && ba.children[0] != nullptr)
				{
					BigintLineageNode node;
					node.kind = BigintLineageNode::Kind::EXPR;
					node.expr = ba.children[0].get();
					lineage[{agg.aggregate_index.index, idx}] = std::move(node);
				}
			}
			break;
		}
		case yaap::PhysicalOperatorType::WINDOW:
		{
			const auto &w = static_cast<const yaap::PhysicalWindow &>(op);
			register_pre_projs(w.pre_projections);
			for (size_t idx = 0; idx < w.window_exprs.size(); ++idx)
			{
				const auto &we = w.window_exprs[idx];
				if (we.return_type.id != LogicalTypeId::BIGINT)
					continue;
				if ((we.kind == yaap::WindowFunctionKind::MIN ||
					 we.kind == yaap::WindowFunctionKind::MAX ||
					 we.kind == yaap::WindowFunctionKind::FIRST_VALUE ||
					 we.kind == yaap::WindowFunctionKind::LAST_VALUE ||
					 we.kind == yaap::WindowFunctionKind::NTH_VALUE) &&
					!we.args.empty() && we.args[0] != nullptr)
				{
					BigintLineageNode node;
					node.kind = BigintLineageNode::Kind::EXPR;
					node.expr = we.args[0];
					lineage[{w.table_index.index, idx}] = std::move(node);
				}
				else if ((we.kind == yaap::WindowFunctionKind::LAG ||
						  we.kind == yaap::WindowFunctionKind::LEAD) &&
						 !we.args.empty() && we.args[0] != nullptr)
				{
					BigintLineageNode node;
					node.kind = BigintLineageNode::Kind::MULTI_EXPR;
					node.exprs.push_back(we.args[0]);
					if (we.args.size() >= 3 && we.args[2] != nullptr)
						node.exprs.push_back(we.args[2]);
					lineage[{w.table_index.index, idx}] = std::move(node);
				}
			}
			break;
		}
		case yaap::PhysicalOperatorType::HASH_JOIN:
		{
			const auto &j = static_cast<const yaap::PhysicalHashJoin &>(op);
			register_pre_projs(j.left_key_projections);
			register_pre_projs(j.right_key_projections);
			break;
		}
		default:
			break;
	}
}

bool
TableScanColExceedsCap(const yaap::PhysicalTableScan &scan,
					   size_t col_idx,
					   int64_t cap,
					   bool &used_live_sample)
{
	if (!scan.is_partitioned)
	{
		const Oid relid = static_cast<Oid>(scan.relid);
		const AttrNumber attno = static_cast<AttrNumber>(col_idx + 1);
		if (!OidIsValid(relid))
			return true;
		bool found_stats = false;
		if (PgStatsProvider::RelAttrBigintExceedsCap(static_cast<uint32_t>(relid), attno, false, cap, found_stats))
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
		if (PgStatsProvider::RelAttrBigintExceedsCap(static_cast<uint32_t>(leaf_oid), leaf_att, false, cap, found_leaf_stats))
			return true;
		if (!found_leaf_stats && !found_parent_stats)
		{
			if (PgStatsProvider::UnanalyzedRelAttrBigintExceedsCap(static_cast<uint32_t>(leaf_oid), leaf_att, cap))
				return true;
			used_live_sample = true;
		}
	}
	return false;
}

bool
ExprBigintExceedsCapImpl(const yaap::Expression *expr,
						 int64_t cap,
						 const BigintLineageMap &lineage,
						 std::map<ColBindingKey, bool> &memo,
						 std::set<ColBindingKey> &visiting,
						 bool &used_live_sample);

bool
ColBindingBigintExceedsCap(const ColBindingKey &key,
						   int64_t cap,
						   const BigintLineageMap &lineage,
						   std::map<ColBindingKey, bool> &memo,
						   std::set<ColBindingKey> &visiting,
						   bool &used_live_sample)
{
	auto mit = memo.find(key);
	if (mit != memo.end())
		return mit->second;
	auto it = lineage.find(key);
	if (it == lineage.end())
		return true;
	if (!visiting.insert(key).second)
		return true;

	bool exceeds = false;
	const auto &node = it->second;
	switch (node.kind)
	{
		case BigintLineageNode::Kind::TABLE_SCAN_COL:
			exceeds = (node.scan == nullptr) ||
					  TableScanColExceedsCap(*node.scan, node.col_idx, cap, used_live_sample);
			break;
		case BigintLineageNode::Kind::EXPR:
			exceeds = ExprBigintExceedsCapImpl(node.expr, cap, lineage, memo, visiting, used_live_sample);
			break;
		case BigintLineageNode::Kind::MULTI_EXPR:
			for (const yaap::Expression *e : node.exprs)
			{
				if (ExprBigintExceedsCapImpl(e, cap, lineage, memo, visiting, used_live_sample))
				{
					exceeds = true;
					break;
				}
			}
			break;
		case BigintLineageNode::Kind::FORWARD_BINDINGS:
			if (node.sources.empty())
			{
				exceeds = true;
			}
			else
			{
				for (const auto &src : node.sources)
				{
					if (ColBindingBigintExceedsCap(src, cap, lineage, memo, visiting, used_live_sample))
					{
						exceeds = true;
						break;
					}
				}
			}
			break;
	}
	visiting.erase(key);
	memo[key] = exceeds;
	return exceeds;
}

bool
ExprBigintExceedsCapImpl(const yaap::Expression *expr,
						 int64_t cap,
						 const BigintLineageMap &lineage,
						 std::map<ColBindingKey, bool> &memo,
						 std::set<ColBindingKey> &visiting,
						 bool &used_live_sample)
{
	if (!expr)
		return false;
	switch (expr->return_type.id)
	{
		case LogicalTypeId::BOOLEAN:
		case LogicalTypeId::TINYINT:
		case LogicalTypeId::SMALLINT:
		case LogicalTypeId::INTEGER:
		case LogicalTypeId::UINTEGER:
			return false;
		default:
			break;
	}
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		{
			if (expr->return_type.id != LogicalTypeId::BIGINT)
				return false;
			const auto &cr = static_cast<const yaap::BoundColumnRefExpression &>(*expr);
			return ColBindingBigintExceedsCap(
				{cr.binding.table_index.index, cr.binding.column_index.index},
				cap, lineage, memo, visiting, used_live_sample);
		}
		case yaap::ExpressionType::BOUND_CONSTANT:
		{
			if (expr->return_type.id != LogicalTypeId::BIGINT)
				return false;
			const auto &c = static_cast<const yaap::BoundConstantExpression &>(*expr);
			if (!c.IsNull() && c.val.HasInt64())
			{
				const int64_t v = c.val.GetInt64();
				return v <= -cap || v >= cap;
			}
			return false;
		}
		case yaap::ExpressionType::BOUND_PARAM:
			return expr->return_type.id == LogicalTypeId::BIGINT;
		case yaap::ExpressionType::BOUND_CAST:
		{
			const auto *ch = static_cast<const yaap::BoundCastExpression &>(*expr).child.get();
			if (!ch)
				return false;
			switch (ch->return_type.id)
			{
				case LogicalTypeId::BOOLEAN:
				case LogicalTypeId::TINYINT:
				case LogicalTypeId::SMALLINT:
				case LogicalTypeId::INTEGER:
				case LogicalTypeId::UINTEGER:
					return false;
				case LogicalTypeId::BIGINT:
					return ExprBigintExceedsCapImpl(ch, cap, lineage, memo, visiting, used_live_sample);
				default:
					return expr->return_type.id == LogicalTypeId::BIGINT;
			}
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			const bool range_preserving =
				fn.function_name == "coalesce" ||
				fn.function_name == "least" ||
				fn.function_name == "greatest";
			if (!range_preserving)
				return expr->return_type.id == LogicalTypeId::BIGINT;
			for (const auto &ch : fn.children)
			{
				if (ExprBigintExceedsCapImpl(ch.get(), cap, lineage, memo, visiting, used_live_sample))
					return true;
			}
			return false;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &ce = static_cast<const yaap::BoundCaseExpression &>(*expr);
			for (const auto &chk : ce.case_checks)
			{
				if (ExprBigintExceedsCapImpl(chk.then_expr.get(), cap, lineage, memo, visiting, used_live_sample))
					return true;
			}
			return ExprBigintExceedsCapImpl(ce.else_expr.get(), cap, lineage, memo, visiting, used_live_sample);
		}
		default:
			return expr->return_type.id == LogicalTypeId::BIGINT;
	}
}

thread_local bool tls_bigint_used_live_sample = false;

bool
ExprBigintExceedsCap(const yaap::Expression *expr,
					 int64_t cap,
					 const BigintLineageMap &lineage)
{
	std::map<ColBindingKey, bool> memo;
	std::set<ColBindingKey> visiting;
	bool used_live_sample = false;
	const bool exceeds = ExprBigintExceedsCapImpl(expr, cap, lineage, memo, visiting, used_live_sample);
	if (!exceeds && used_live_sample)
		tls_bigint_used_live_sample = true;
	return exceeds;
}

bool
InferTightDecimalBounds(const yaap::Expression *expr, int &out_int_digits, int &out_scale, int depth = 0) noexcept
{
	if (expr == nullptr || !expr->return_type.IsValid() || depth > 32)
		return false;
	const LogicalType &t = expr->return_type;

	auto integral_digits = [](LogicalTypeId id) noexcept -> int {
		switch (id)
		{
			case LogicalTypeId::BOOLEAN:  return 1;
			case LogicalTypeId::TINYINT:
			case LogicalTypeId::SMALLINT: return 5;
			case LogicalTypeId::INTEGER:
			case LogicalTypeId::UINTEGER: return 10;
			case LogicalTypeId::BIGINT:   return 19;
			default:                      return -1;
		}
	};

	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		case yaap::ExpressionType::BOUND_PARAM:
		case yaap::ExpressionType::BOUND_SQL_VALUE:
		{
			if (t.id == LogicalTypeId::DECIMAL && !t.IsUnconstrainedDecimal())
			{
				out_scale = std::max<int>(0, t.scale);
				out_int_digits = std::max(0, static_cast<int>(t.precision) - out_scale);
				return true;
			}
			const int idig = integral_digits(t.id);
			if (idig >= 0)
			{
				out_int_digits = idig;
				out_scale = 0;
				return true;
			}
			return false;
		}
		case yaap::ExpressionType::BOUND_CONSTANT:
		{
			const auto &c = static_cast<const yaap::BoundConstantExpression &>(*expr);
			if (c.IsNull())
			{
				out_int_digits = 0;
				out_scale = (t.id == LogicalTypeId::DECIMAL) ? std::max<int>(0, t.scale) : 0;
				return true;
			}
			if (t.id == LogicalTypeId::DECIMAL)
			{
				out_scale = std::max<int>(0, t.scale);
				const yaap::core::NumericWideInt w = c.val.HasInt128()
					? c.val.GetInt128()
					: yaap::core::WideIntFromInt64(c.val.HasInt64() ? c.val.GetInt64() : 0);
				if (yaap::core::IsDecimalSpecial(w))
				{
					out_int_digits = 0;
					return true;
				}
				unsigned __int128 u = (w < 0)
					? (static_cast<unsigned __int128>(-(w + 1)) + 1u)
					: static_cast<unsigned __int128>(w);
				int digits = 0;
				while (u > 0)
				{
					u /= 10u;
					++digits;
				}
				out_int_digits = std::max(0, digits - out_scale);
				return true;
			}
			if (t.IsIntegral() && c.val.HasInt64())
			{
				const int64_t v = c.val.GetInt64();
				uint64_t u = (v < 0) ? (static_cast<uint64_t>(-(v + 1)) + 1ULL) : static_cast<uint64_t>(v);
				int digits = 0;
				while (u > 0)
				{
					u /= 10ULL;
					++digits;
				}
				out_int_digits = digits;
				out_scale = 0;
				return true;
			}
			return false;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			const auto &cast = static_cast<const yaap::BoundCastExpression &>(*expr);
			int ci = 0, cs = 0;
			const bool child_ok = InferTightDecimalBounds(cast.child.get(), ci, cs, depth + 1);
			if (t.id == LogicalTypeId::DECIMAL)
			{
				out_scale = std::max<int>(0, t.scale);
				if (!t.IsUnconstrainedDecimal())
				{
					const int target_int = std::max(0, static_cast<int>(t.precision) - out_scale);
					const bool has_explicit_typmod =
						cast.bound_fn.IsNative() &&
						cast.bound_fn.bind_data.AsNumericTypmodPrecision() >= 1;
					if (has_explicit_typmod)
					{
						out_int_digits = child_ok
							? std::min(target_int, ci + ((out_scale < cs) ? 1 : 0))
							: target_int;
						return true;
					}
					if (child_ok)
					{
						out_int_digits = ci + ((out_scale < cs) ? 1 : 0);
						return true;
					}
					out_int_digits = target_int;
					return true;
				}
				if (child_ok)
				{
					out_int_digits = ci + ((out_scale < cs) ? 1 : 0);
					return true;
				}
				return false;
			}
			const int idig = integral_digits(t.id);
			if (idig >= 0)
			{
				out_int_digits = child_ok ? std::min(idig, ci + 1) : idig;
				out_scale = 0;
				return true;
			}
			return false;
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			if (IsStructuralControlFunction(fn))
			{
				int max_i = 0, max_s = (t.id == LogicalTypeId::DECIMAL) ? std::max<int>(0, t.scale) : 0;
				bool any = false;
				for (const auto &ch : fn.children)
				{
					int ci = 0, cs = 0;
					if (!InferTightDecimalBounds(ch.get(), ci, cs, depth + 1))
						return false;
					max_i = any ? std::max(max_i, ci) : ci;
					max_s = std::max(max_s, cs);
					any = true;
				}
				if (!any)
					return false;
				out_int_digits = max_i;
				out_scale = max_s;
				return true;
			}
			if (!fn.bound_fn.IsNative())
			{
				if (t.id == LogicalTypeId::DECIMAL && !t.IsUnconstrainedDecimal())
				{
					out_scale = std::max<int>(0, t.scale);
					out_int_digits = std::max(0, static_cast<int>(t.precision) - out_scale);
					return true;
				}
				return false;
			}
			const auto kid = fn.bound_fn.native_kernel_id;
			if ((kid == yaap::core::NativeKernelId::kAddDec ||
				 kid == yaap::core::NativeKernelId::kSubDec ||
				 kid == yaap::core::NativeKernelId::kMulDec ||
				 kid == yaap::core::NativeKernelId::kModDec) &&
				fn.children.size() == 2)
			{
				int li = 0, ls = 0, ri = 0, rs = 0;
				if (!InferTightDecimalBounds(fn.children[0].get(), li, ls, depth + 1) ||
					!InferTightDecimalBounds(fn.children[1].get(), ri, rs, depth + 1))
					return false;
				if (kid == yaap::core::NativeKernelId::kMulDec)
				{
					out_int_digits = li + ri;
					out_scale = ls + rs;
				}
				else if (kid == yaap::core::NativeKernelId::kModDec)
				{
					out_int_digits = std::min(li, ri);
					out_scale = std::max(ls, rs);
				}
				else
				{
					out_int_digits = std::max(li, ri) + 1;
					out_scale = std::max(ls, rs);
				}
				return true;
			}
			if ((kid == yaap::core::NativeKernelId::kNegDec ||
				 kid == yaap::core::NativeKernelId::kAbsDec ||
				 kid == yaap::core::NativeKernelId::kRoundDec ||
				 kid == yaap::core::NativeKernelId::kFloorDec ||
				 kid == yaap::core::NativeKernelId::kCeilDec ||
				 kid == yaap::core::NativeKernelId::kRescaleDec) &&
				!fn.children.empty())
			{
				int ci = 0, cs = 0;
				if (!InferTightDecimalBounds(fn.children[0].get(), ci, cs, depth + 1))
					return false;
				out_scale = std::max<int>(0, t.scale);
				const bool rounds_int =
					(kid == yaap::core::NativeKernelId::kRoundDec ||
					 kid == yaap::core::NativeKernelId::kFloorDec ||
					 kid == yaap::core::NativeKernelId::kCeilDec ||
					 (kid == yaap::core::NativeKernelId::kRescaleDec && out_scale < cs));
				out_int_digits = ci + (rounds_int ? 1 : 0);
				return true;
			}
			const int idig = integral_digits(t.id);
			if (idig >= 0)
			{
				out_int_digits = idig;
				out_scale = 0;
				return true;
			}
			return false;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &c = static_cast<const yaap::BoundCaseExpression &>(*expr);
			int max_i = 0, max_s = (t.id == LogicalTypeId::DECIMAL) ? std::max<int>(0, t.scale) : 0;
			bool any = false;
			for (const auto &chk : c.case_checks)
			{
				int ci = 0, cs = 0;
				if (!InferTightDecimalBounds(chk.then_expr.get(), ci, cs, depth + 1))
					return false;
				max_i = any ? std::max(max_i, ci) : ci;
				max_s = std::max(max_s, cs);
				any = true;
			}
			if (c.else_expr)
			{
				int ci = 0, cs = 0;
				if (!InferTightDecimalBounds(c.else_expr.get(), ci, cs, depth + 1))
					return false;
				max_i = any ? std::max(max_i, ci) : ci;
				max_s = std::max(max_s, cs);
				any = true;
			}
			if (!any)
				return false;
			out_int_digits = max_i;
			out_scale = max_s;
			return true;
		}
		default:
			return false;
	}
}

CapabilityValidationResult
ValidateExpression(const yaap::Expression *expr, bool allow_root_aggregate = false)
{
	if (expr == nullptr)
		return Reject("null expression node");
	if (expr->type == yaap::ExpressionType::BOUND_SUBQUERY)
		return Reject("unsupported expression type (BOUND_SUBQUERY)");
	if (!expr->return_type.IsValid())
		return Reject("expression missing bound LogicalType");

	const bool strict_numeric = (pg_yaap_numeric_mode == YAAP_NUMERIC_STRICT);

	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
			if (strict_numeric && expr->return_type.IsUnconstrainedDecimal())
				return Reject("unconstrained NUMERIC column requires pg_yaap.numeric_mode = 'bounded' or explicit NUMERIC(p, s)");
			return {true, ""};
		case yaap::ExpressionType::BOUND_CONSTANT:
			return {true, ""};
		case yaap::ExpressionType::BOUND_PARAM:
		{
			if (static_cast<const yaap::BoundParamExpression &>(*expr).IsSublink())
				return Reject("unrewritten sublink parameter");
			if (!expr->return_type.IsPassThroughSafe())
				return Reject("runtime value/param has unsupported pass-through type");
			return {true, ""};
		}
		case yaap::ExpressionType::BOUND_SQL_VALUE:
		{
			if (!expr->return_type.IsPassThroughSafe())
				return Reject("unsupported runtime parameter or SQLValueFunction return type");
			if (strict_numeric && expr->return_type.IsUnconstrainedDecimal())
				return Reject("unconstrained NUMERIC parameter requires pg_yaap.numeric_mode = 'bounded' or explicit NUMERIC(p, s)");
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
			if (!VerifyBoundFuncProsupportSimplify(fn))
				return Reject("PostgreSQL prosupport rejected constant arguments for: " + fn.function_name);
			if (strict_numeric && !IsStructuralControlFunction(fn) &&
				fn.bound_fn.provider == yaap::core::FunctionProviderKind::HOST_ADAPTER &&
				expr->return_type.IsUnconstrainedDecimal())
				return Reject("host function returning unconstrained NUMERIC requires pg_yaap.numeric_mode = 'bounded'");
			if (strict_numeric && !IsStructuralControlFunction(fn) && fn.bound_fn.IsNative())
			{
				const auto kid = fn.bound_fn.native_kernel_id;
				if (kid == yaap::core::NativeKernelId::kDivDec)
					return Reject("NUMERIC division requires arbitrary-precision PostgreSQL scale under pg_yaap.numeric_mode = 'strict'");
				if ((kid == yaap::core::NativeKernelId::kMulDec ||
					 kid == yaap::core::NativeKernelId::kAddDec ||
					 kid == yaap::core::NativeKernelId::kSubDec) &&
					fn.children.size() == 2 && fn.children[0] && fn.children[1])
				{
					int li = 0, ls = 0, ri = 0, rs = 0;
					if (!InferTightDecimalBounds(fn.children[0].get(), li, ls))
					{
						const auto &lt = fn.children[0]->return_type;
						ls = std::max<int>(0, lt.scale);
						li = std::max(0, static_cast<int>(lt.precision) - ls);
					}
					if (!InferTightDecimalBounds(fn.children[1].get(), ri, rs))
					{
						const auto &rt = fn.children[1]->return_type;
						rs = std::max<int>(0, rt.scale);
						ri = std::max(0, static_cast<int>(rt.precision) - rs);
					}
					if (kid == yaap::core::NativeKernelId::kMulDec)
					{
						const int exact_scale = ls + rs;
						if (exact_scale > 18 || (li + ri + exact_scale) > 38)
							return Reject("NUMERIC multiplication exceeds 128-bit exact scale/precision bounds under pg_yaap.numeric_mode = 'strict'");
					}
					else
					{
						const int exact_scale = std::max(ls, rs);
						if ((std::max(li, ri) + 1 + exact_scale) > 38)
							return Reject("NUMERIC addition/subtraction may exceed 38-digit 128-bit bounds under pg_yaap.numeric_mode = 'strict'");
					}
				}
			}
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
			if (strict_numeric && expr->return_type.IsUnconstrainedDecimal())
			{
				const bool exact_int_to_dec =
					cast.bound_fn.IsNative() &&
					(cast.bound_fn.native_kernel_id == yaap::core::NativeKernelId::kCastIntToDec ||
					 cast.bound_fn.native_kernel_id == yaap::core::NativeKernelId::kCastReinterpret) &&
					expr->return_type.scale == 0;
				if (!exact_int_to_dec)
					return Reject("unconstrained NUMERIC cast requires pg_yaap.numeric_mode = 'bounded' or explicit NUMERIC(p, s)");
			}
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
			if (pg_yaap_numeric_mode == YAAP_NUMERIC_STRICT && lt.IsUnconstrainedDecimal())
				return Reject("table scan projects unconstrained NUMERIC column under pg_yaap.numeric_mode = 'strict'");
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
			if (proj.index >= scan.column_types.size())
				return Reject("projected column index out of range");
			const LogicalType &lt = scan.column_types[proj.index].logical_type;
			if (!lt.IsValid() || !lt.IsPassThroughSafe())
				return Reject("table scan projects unsupported column type");
			if (pg_yaap_numeric_mode == YAAP_NUMERIC_STRICT && lt.IsUnconstrainedDecimal())
				return Reject("table scan projects unconstrained NUMERIC column under pg_yaap.numeric_mode = 'strict'");
		}
	}
	if (scan.is_partitioned)
	{
		for (const auto &leaf : scan.partitions)
		{
			if (leaf.relid == 0)
				return Reject("partitioned scan leaf relid is invalid");
			if (scan.projected_columns.empty())
			{
				for (int attidx = 0; attidx < tupdesc->natts; ++attidx)
				{
					Form_pg_attribute attr = TupleDescAttr(tupdesc, attidx);
					if (attr->attisdropped || attr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL)
						continue;
					if (static_cast<size_t>(attidx) >= leaf.parent_to_leaf_attno.size() ||
						leaf.parent_to_leaf_attno[attidx] <= 0)
						return Reject("partition leaf missing parent column attno mapping");
				}
			}
			else
			{
				for (const yaap::ProjectionIndex &proj : scan.projected_columns)
				{
					if (proj.index >= leaf.parent_to_leaf_attno.size() ||
						leaf.parent_to_leaf_attno[proj.index] <= 0)
						return Reject("partition leaf missing projected column attno mapping");
				}
			}
		}
	}
	if (scan.tablesample.method != yaap::TableSampleMethod::NONE)
	{
		if (scan.tablesample.method != yaap::TableSampleMethod::SYSTEM &&
			scan.tablesample.method != yaap::TableSampleMethod::BERNOULLI)
			return Reject("unsupported TABLESAMPLE method");
		if (std::isnan(scan.tablesample.sample_percent) ||
			scan.tablesample.sample_percent < 0.0 ||
			scan.tablesample.sample_percent > 100.0)
			return Reject("TABLESAMPLE percentage out of range");
	}
	rel.Close();

	for (const yaap::Expression *f : scan.filters)
	{
		auto r = ValidateExpression(f);
		if (!r.supported)
			return r;
		auto cr = ValidateScanFilterColRefs(f, scan);
		if (!cr.supported)
			return cr;
	}

	if (scan.access_path.IsIndexOrBitmap())
	{
		if (scan.tablesample.method != yaap::TableSampleMethod::NONE)
			return Reject("TABLESAMPLE cannot be combined with index or bitmap access path");

		auto validate_key_bounds = [&](const std::vector<yaap::IndexScanKeyBound> &keys)
			-> CapabilityValidationResult {
			for (const auto &kb : keys)
			{
				if (kb.index_attno == 0)
					return Reject("index scan key bound has invalid index_attno");
				if (kb.table_col_idx >= scan.column_types.size())
					return Reject("index scan key bound column index out of range");
				const LogicalType &klt = scan.column_types[kb.table_col_idx].logical_type;
				if (!klt.IsValid() || !klt.IsPassThroughSafe())
					return Reject("index scan key bound references unsupported column type");
				if (kb.kind == yaap::IndexKeyBoundKind::SCALAR_CMP ||
					kb.kind == yaap::IndexKeyBoundKind::IN_LIST)
				{
					if (kb.args.empty() ||
						!OidIsValid(static_cast<Oid>(kb.op_func_id)) ||
						!OidIsValid(static_cast<Oid>(kb.rhs_type_tag)))
						return Reject("index scan key bound missing operator proc, RHS type, or arguments");
					if (kb.kind == yaap::IndexKeyBoundKind::IN_LIST &&
						!OidIsValid(static_cast<Oid>(kb.array_type_tag)))
						return Reject("index IN_LIST key bound missing array type OID");
					for (const yaap::Expression *arg : kb.args)
					{
						auto ar = ValidateExpression(arg);
						if (!ar.supported)
							return ar;
						if (arg->type != yaap::ExpressionType::BOUND_CONSTANT &&
							arg->type != yaap::ExpressionType::BOUND_PARAM &&
							arg->type != yaap::ExpressionType::BOUND_SQL_VALUE)
							return Reject("index scan key argument must be constant, param, or SQLValueFunction");
					}
				}
			}
			return {true, ""};
		};

		for (const yaap::Expression *rf : scan.access_path.residual_filters)
		{
			auto r = ValidateExpression(rf);
			if (!r.supported)
				return r;
			auto cr = ValidateScanFilterColRefs(rf, scan);
			if (!cr.supported)
				return cr;
		}

		if (scan.access_path.method == yaap::TableAccessMethod::BITMAP_HEAP_SCAN)
		{
			const auto &nodes = scan.access_path.bitmap_nodes;
			if (nodes.empty() || scan.access_path.bitmap_root >= nodes.size())
				return Reject("BITMAP_HEAP_SCAN has invalid bitmap node root");
			std::vector<uint8_t> visit_state(nodes.size(), 0);
			std::function<CapabilityValidationResult(uint32_t)> check_bnode =
				[&](uint32_t idx) -> CapabilityValidationResult {
					if (idx >= nodes.size())
						return Reject("BITMAP_HEAP_SCAN child index out of range");
					if (visit_state[idx] == 1)
						return Reject("BITMAP_HEAP_SCAN node graph contains a cycle");
					if (visit_state[idx] == 2)
						return {true, ""};
					visit_state[idx] = 1;
					const auto &bn = nodes[idx];
					if (bn.kind == yaap::BitmapNodeKind::INDEX_LEAF)
					{
						if (scan.is_partitioned)
						{
							if (bn.partition_index_ids.size() != scan.partitions.size())
								return Reject("partitioned BITMAP_HEAP_SCAN leaf index OID count mismatch");
							for (uint32_t pid : bn.partition_index_ids)
							{
								if (!OidIsValid(static_cast<Oid>(pid)))
									return Reject("partitioned BITMAP_HEAP_SCAN leaf missing partition index OID");
							}
						}
						else if (!OidIsValid(static_cast<Oid>(bn.index_id)))
						{
							return Reject("BITMAP_HEAP_SCAN leaf missing valid index OID");
						}
						auto kr = validate_key_bounds(bn.keys);
						if (!kr.supported)
							return kr;
					}
					else
					{
						if (bn.children.empty())
							return Reject("BITMAP_AND/BITMAP_OR node has no children");
						for (uint32_t cidx : bn.children)
						{
							auto cr = check_bnode(cidx);
							if (!cr.supported)
								return cr;
						}
					}
					visit_state[idx] = 2;
					return {true, ""};
				};
			auto br = check_bnode(scan.access_path.bitmap_root);
			if (!br.supported)
				return br;
		}
		else
		{
			if (scan.is_partitioned)
			{
				if (scan.access_path.preserves_order && scan.partitions.size() > 1)
					return Reject("order-preserving index scan does not support multiple partitions");
				if (scan.access_path.partition_index_ids.size() != scan.partitions.size())
					return Reject("partitioned index scan partition_index_ids count mismatch");
				for (uint32_t pid : scan.access_path.partition_index_ids)
				{
					if (!OidIsValid(static_cast<Oid>(pid)))
						return Reject("partitioned index scan missing partition index OID");
				}
			}
			else if (!OidIsValid(static_cast<Oid>(scan.access_path.index_id)))
			{
				return Reject("index scan missing valid index OID");
			}
			auto kr = validate_key_bounds(scan.access_path.index_keys);
			if (!kr.supported)
				return kr;
			if (scan.access_path.method == yaap::TableAccessMethod::INDEX_ONLY_SCAN)
			{
				for (const auto &kv : scan.access_path.index_only_col_map)
				{
					if (kv.first >= scan.column_types.size() || kv.second == 0)
						return Reject("INDEX_ONLY_SCAN column map out of range");
				}
			}
		}
	}
	return {true, ""};
}

CapabilityValidationResult
ValidateHashAggregate(const yaap::PhysicalHashAggregate &agg,
					  const TypeRegistry &reg,
					  const BigintLineageMap &bigint_lineage)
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

	for (const auto &pp : agg.pre_projections)
	{
		if (!pp.logical_type.IsValid())
			return Reject("HASH_GROUP_BY pre-projection missing valid LogicalType");
		auto r = ValidateExpression(pp.expr);
		if (!r.supported)
			return r;
	}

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
			if (pg_yaap_numeric_mode == YAAP_NUMERIC_STRICT && !ba.bound_agg.IsSum())
				return Reject("NUMERIC/integer statistical aggregate '" + ba.function_name +
							  "' requires arbitrary-precision PostgreSQL scale under pg_yaap.numeric_mode = 'strict'");
			if ((ba.bound_agg.IsVarPop() || ba.bound_agg.IsVarSamp() ||
				 ba.bound_agg.IsStddevPop() || ba.bound_agg.IsStddevSamp()) &&
				ba.return_type.id == LogicalTypeId::DECIMAL &&
				ba.children[0]->return_type.id == LogicalTypeId::BIGINT)
			{
				const bool is_variance = (ba.bound_agg.IsVarPop() || ba.bound_agg.IsVarSamp());
				const int64_t safe_cap = is_variance ? kVarianceSafeBigintCap : kStddevSafeBigintCap;
				if (ExprBigintExceedsCap(ba.children[0].get(), safe_cap, bigint_lineage))
				{
					return Reject(is_variance
									  ? ("BIGINT variance aggregate '" + ba.function_name +
										 "' magnitude can exceed 128-bit fixed-point capacity")
									  : ("BIGINT stddev aggregate '" + ba.function_name +
										 "' magnitude can exceed 53-bit float64 precision bound"));
				}
			}
			if ((ba.bound_agg.IsVarPop() || ba.bound_agg.IsVarSamp() ||
				 ba.bound_agg.IsStddevPop() || ba.bound_agg.IsStddevSamp()) &&
				ba.return_type.id == LogicalTypeId::DECIMAL &&
				ba.children[0]->return_type.id == LogicalTypeId::DECIMAL)
			{
				const auto &in_lt = ba.children[0]->return_type;
				int in_int_digits = 0;
				int in_scale = 0;
				if (!InferTightDecimalBounds(ba.children[0].get(), in_int_digits, in_scale))
				{
					in_int_digits = std::max(
						0,
						static_cast<int>(in_lt.precision) - std::max<int>(0, in_lt.scale));
				}
				const bool is_variance = (ba.bound_agg.IsVarPop() || ba.bound_agg.IsVarSamp());
				const int in_prec = static_cast<int>(in_lt.precision);
				const int eff_in_scale = std::max<int>(0, in_lt.scale);
				const int computed_scale = is_variance
					? static_cast<int>(yaap::core::ComputeVarianceDecimalScale(in_prec, eff_in_scale, true))
					: static_cast<int>(yaap::core::ComputeAvgDecimalScale(in_prec, eff_in_scale, true));
				const int out_scale = std::max<int>(std::max<int>(0, ba.return_type.scale), computed_scale);
				const int factor = is_variance ? 2 : 1;
				const int max_total_digits = is_variance ? 37 : 38;
				if (factor * in_int_digits + out_scale > max_total_digits)
					return Reject("DECIMAL variance/stddev aggregate '" + ba.function_name +
								  "' magnitude can exceed 128-bit fixed-point capacity");
			}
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
ValidateNode(const yaap::PhysicalOperator &op, const TypeRegistry &reg, const BigintLineageMap &bigint_lineage)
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
			for (const auto &kp : j.left_key_projections)
			{
				auto r = ValidateExpression(kp.expr);
				if (!r.supported) return r;
				left_tables.insert(kp.binding.table_index.index);
			}
			for (const auto &kp : j.right_key_projections)
			{
				auto r = ValidateExpression(kp.expr);
				if (!r.supported) return r;
				right_tables.insert(kp.binding.table_index.index);
			}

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
			auto r = ValidateHashAggregate(
				static_cast<const yaap::PhysicalHashAggregate &>(op), reg, bigint_lineage);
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
			for (const auto &pp : w.pre_projections)
			{
				if (!pp.logical_type.IsValid())
					return Reject("WINDOW pre-projection missing valid LogicalType");
				auto r = ValidateExpression(pp.expr);
				if (!r.supported)
					return r;
			}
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
				if (we.kind == yaap::WindowFunctionKind::SUM ||
					we.kind == yaap::WindowFunctionKind::AVG)
				{
					if (we.args.size() != 1 || we.args[0] == nullptr ||
						(!IsIntOrDecimalAggInput(we.args[0]->return_type) &&
						 !we.args[0]->return_type.IsFloatingPoint()))
						return Reject("WINDOW SUM/AVG unsupported on type: " +
									  (we.args.empty() || we.args[0] == nullptr
										   ? std::string("none")
										   : we.args[0]->return_type.ToString()));
					if (pg_yaap_numeric_mode == YAAP_NUMERIC_STRICT &&
						we.kind == yaap::WindowFunctionKind::AVG &&
						!we.args[0]->return_type.IsFloatingPoint())
						return Reject("WINDOW AVG over integer/NUMERIC requires arbitrary-precision PostgreSQL scale under pg_yaap.numeric_mode = 'strict'");
				}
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
			{
				/* YAAP eagerly materializes the full fixpoint before evaluating the
				 * consumer query (which may contain an outer LIMIT).  Fall back to
				 * PostgreSQL's lazy RecursiveUnion when the recursive term has no
				 * bounding operator (FILTER, HASH_JOIN, TABLE_SCAN, LIMIT, DISTINCT,
				 * or HASH_GROUP_BY) and either UNION ALL is used or the consumer
				 * relies on an outer LIMIT to terminate recursion. */
				std::function<bool(const yaap::PhysicalOperator *)> has_bounding_op =
					[&](const yaap::PhysicalOperator *node) -> bool {
						if (!node)
							return false;
						switch (node->type)
						{
							case yaap::PhysicalOperatorType::FILTER:
							case yaap::PhysicalOperatorType::HASH_JOIN:
							case yaap::PhysicalOperatorType::TABLE_SCAN:
							case yaap::PhysicalOperatorType::LIMIT:
							case yaap::PhysicalOperatorType::DISTINCT:
							case yaap::PhysicalOperatorType::HASH_GROUP_BY:
								return true;
							default:
								break;
						}
						for (const auto &ch : node->children)
						{
							if (has_bounding_op(ch.get()))
								return true;
						}
						return false;
					};
				std::function<bool(const yaap::PhysicalOperator *)> has_limit_op =
					[&](const yaap::PhysicalOperator *node) -> bool {
						if (!node)
							return false;
						if (node->type == yaap::PhysicalOperatorType::LIMIT)
							return true;
						for (const auto &ch : node->children)
						{
							if (has_limit_op(ch.get()))
								return true;
						}
						return false;
					};
				if (!has_bounding_op(rec.children[1].get()) &&
					(rec.union_all || has_limit_op(rec.children[2].get())))
					return Reject("RECURSIVE_CTE recursive term has no bounding operator");
			}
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
		auto r = ValidateNode(*ch, reg, bigint_lineage);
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
	tls_bigint_used_live_sample = false;
	BigintLineageMap bigint_lineage;
	CollectBigintColumnLineage(root, bigint_lineage);
	auto res = ValidateNode(root, reg, bigint_lineage);
	if (res.supported)
		res.used_live_heap_sample = tls_bigint_used_live_sample;
	tls_bigint_used_live_sample = false;
	return res;
}

}  // namespace yaap::postgres
