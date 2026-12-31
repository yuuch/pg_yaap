#include "optimizer/physical/physical_capability_validator.hpp"
#include "optimizer/analysis/expression_properties.hpp"

#include "optimizer/analysis/decimal_bounds_analysis.hpp"
#include "optimizer/physical/physical_bigint_lineage.hpp"
#include "types/decimal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

using core::LogicalType;
using core::LogicalTypeId;

namespace {

inline PhysicalCapabilityResult
Reject(std::string msg)
{
	return PhysicalCapabilityResult{false, std::move(msg)};
}

inline bool
IsStructuralControlFunction(const BoundFunctionExpression &fn) noexcept
{
	return fn.function_name == "coalesce";
}

void
CollectOutputTableIndexes(const PhysicalOperator *op, std::set<size_t> &tables)
{
	if (op == nullptr) {
		return;
	}
	for (const auto &out : op->outputs) {
		tables.insert(out.binding.table_index.index);
	}
	for (const auto &ch : op->children) {
		CollectOutputTableIndexes(ch.get(), tables);
	}
}

void
CollectExprReferencedTables(const Expression *expr, std::set<size_t> &tables)
{
	if (expr == nullptr) {
		return;
	}
	switch (expr->type) {
		case ExpressionType::BOUND_COLUMN_REF:
			tables.insert(static_cast<const BoundColumnRefExpression &>(*expr).binding.table_index.index);
			return;
		case ExpressionType::BOUND_FUNCTION:
			for (const auto &ch : static_cast<const BoundFunctionExpression &>(*expr).children) {
				CollectExprReferencedTables(ch.get(), tables);
			}
			return;
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression &>(*expr).children) {
				CollectExprReferencedTables(ch.get(), tables);
			}
			return;
		case ExpressionType::BOUND_CAST:
			CollectExprReferencedTables(static_cast<const BoundCastExpression &>(*expr).child.get(), tables);
			return;
		case ExpressionType::BOUND_CASE: {
			const auto &c = static_cast<const BoundCaseExpression &>(*expr);
			for (const auto &chk : c.case_checks) {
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
	if (sub.empty()) {
		return false;
	}
	for (size_t v : sub) {
		if (sup.find(v) == sup.end()) {
			return false;
		}
	}
	return true;
}

bool
ConditionSeparatesSides(const Expression *expr,
                        const std::set<size_t> &left_tables,
                        const std::set<size_t> &right_tables)
{
	if (expr == nullptr || expr->type != ExpressionType::BOUND_FUNCTION) {
		return false;
	}
	const auto &fn = static_cast<const BoundFunctionExpression &>(*expr);
	if (fn.function_name != "=" || fn.children.size() != 2 ||
	    (fn.bound_fn.IsValid() && !fn.bound_fn.IsNative())) {
		return false;
	}
	std::set<size_t> lt;
	std::set<size_t> rt;
	CollectExprReferencedTables(fn.children[0].get(), lt);
	CollectExprReferencedTables(fn.children[1].get(), rt);
	return (IsSubsetTables(lt, left_tables) && IsSubsetTables(rt, right_tables)) ||
	       (IsSubsetTables(lt, right_tables) && IsSubsetTables(rt, left_tables));
}

constexpr int64_t kVarianceSafeBigintCap = INT64_C(70000000000);
constexpr int64_t kStddevSafeBigintCap = (INT64_C(1) << 53);

PhysicalCapabilityResult
ValidateExpression(const Expression *expr, bool allow_root_aggregate = false)
{
	if (expr == nullptr) {
		return Reject("null expression node");
	}
	if (expr->type == ExpressionType::BOUND_SUBQUERY) {
		return Reject("unsupported expression type (BOUND_SUBQUERY)");
	}
	if (!expr->return_type.IsValid()) {
		return Reject("expression missing bound LogicalType");
	}

	switch (expr->type) {
		case ExpressionType::BOUND_COLUMN_REF:
		case ExpressionType::BOUND_CONSTANT:
			return {true, ""};
		case ExpressionType::BOUND_PARAM: {
			if (static_cast<const BoundParamExpression &>(*expr).IsSublink()) {
				return Reject("unrewritten sublink parameter");
			}
			if (!expr->return_type.IsPassThroughSafe()) {
				return Reject("runtime value/param has unsupported pass-through type");
			}
			return {true, ""};
		}
		case ExpressionType::BOUND_SQL_VALUE: {
			if (!expr->return_type.IsPassThroughSafe()) {
				return Reject("unsupported runtime parameter or SQLValueFunction return type");
			}
			return {true, ""};
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto &fn = static_cast<const BoundFunctionExpression &>(*expr);
			if (fn.winref != 0) {
				return Reject("unresolved window function expression: " + fn.function_name);
			}
			if (fn.function_name.rfind("__deferred_", 0) == 0) {
				return Reject("un-expanded deferred expression: " + fn.function_name);
			}
			if (!IsStructuralControlFunction(fn) && !fn.bound_fn.IsValid()) {
				return Reject("unbound scalar function: " + fn.function_name);
			}
			if (ConstantDecimalExprOverflows128Bit(fn)) {
				return Reject("constant DECIMAL expression exceeds 128-bit fixed-point capacity");
			}
			for (const auto &ch : fn.children) {
				auto r = ValidateExpression(ch.get(), false);
				if (!r.supported) {
					return r;
				}
			}
			return {true, ""};
		}
		case ExpressionType::BOUND_AGGREGATE: {
			if (!allow_root_aggregate) {
				return Reject("unexpected BOUND_AGGREGATE outside aggregate operator");
			}
			const auto &agg = static_cast<const BoundAggregateExpression &>(*expr);
			if (!agg.bound_agg.IsValid()) {
				return Reject("unsupported aggregate kind: " + agg.function_name);
			}
			for (const auto &ch : agg.children) {
				auto r = ValidateExpression(ch.get(), false);
				if (!r.supported) {
					return r;
				}
			}
			if (agg.filter_expr) {
				auto r = ValidateExpression(agg.filter_expr.get(), false);
				if (!r.supported) {
					return r;
				}
				if (agg.filter_expr->return_type.id != LogicalTypeId::BOOLEAN) {
					return Reject("aggregate FILTER expression must be boolean");
				}
			}
			for (const auto &ok : agg.order_by) {
				auto r = ValidateExpression(ok.expr.get(), false);
				if (!r.supported) {
					return r;
				}
			}
			for (const auto &da : agg.direct_args) {
				auto r = ValidateExpression(da.get(), false);
				if (!r.supported) {
					return r;
				}
			}
			return {true, ""};
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto &conj = static_cast<const BoundConjunctionExpression &>(*expr);
			for (const auto &ch : conj.children) {
				auto r = ValidateExpression(ch.get(), false);
				if (!r.supported) {
					return r;
				}
			}
			return {true, ""};
		}
		case ExpressionType::BOUND_CASE: {
			const auto &c = static_cast<const BoundCaseExpression &>(*expr);
			if (c.case_checks.empty()) {
				return Reject("empty CASE expression");
			}
			for (const auto &chk : c.case_checks) {
				auto rw = ValidateExpression(chk.when_expr.get(), false);
				if (!rw.supported) {
					return rw;
				}
				auto rt = ValidateExpression(chk.then_expr.get(), false);
				if (!rt.supported) {
					return rt;
				}
			}
			if (c.else_expr) {
				auto re = ValidateExpression(c.else_expr.get(), false);
				if (!re.supported) {
					return re;
				}
			}
			return {true, ""};
		}
		case ExpressionType::BOUND_CAST: {
			const auto &cast = static_cast<const BoundCastExpression &>(*expr);
			if (!cast.bound_fn.IsValid()) {
				return Reject("unbound cast expression");
			}
			if (ConstantDecimalExprOverflows128Bit(cast)) {
				return Reject("constant DECIMAL cast exceeds 128-bit fixed-point capacity");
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
	if (!t.IsValid()) {
		return false;
	}
	if (t.SupportsOrder()) {
		return true;
	}
	/* Non-C deterministic locale strings sort via host collation comparator. */
	if (t.id == LogicalTypeId::VARCHAR || t.id == LogicalTypeId::BPCHAR) {
		return t.SupportsByteHashEq();
	}
	return t.id == LogicalTypeId::DECIMAL || t.IsFloatingPoint();
}

inline bool
IsIntOrDecimalAggInput(const LogicalType &t) noexcept
{
	return t.IsValid() &&
	       (t.IsIntegral() || t.id == LogicalTypeId::DECIMAL || t.id == LogicalTypeId::VARNUMERIC);
}

inline bool
IsMinMaxSupportedType(const LogicalType &t) noexcept
{
	if (!t.IsValid()) {
		return false;
	}
	if (t.id == LogicalTypeId::VARCHAR || t.id == LogicalTypeId::BPCHAR) {
		return t.SupportsByteHashEq();
	}
	return t.IsIntegral() ||
	       t.IsFloatingPoint() ||
	       t.id == LogicalTypeId::UINTEGER ||
	       t.id == LogicalTypeId::DECIMAL ||
	       t.id == LogicalTypeId::VARNUMERIC ||
	       t.id == LogicalTypeId::DATE ||
	       t.id == LogicalTypeId::TIME ||
	       t.id == LogicalTypeId::TIMETZ ||
	       t.id == LogicalTypeId::INTERVAL ||
	       t.id == LogicalTypeId::TIMESTAMP ||
	       t.id == LogicalTypeId::TIMESTAMPTZ;
}

PhysicalCapabilityResult
ValidateScanFilterColRefs(const Expression *expr, const PhysicalTableScan &scan)
{
	if (expr == nullptr) {
		return {true, ""};
	}
	switch (expr->type) {
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto &col = static_cast<const BoundColumnRefExpression &>(*expr);
			if (col.binding.table_index.index == scan.table_index.index) {
				const size_t idx = col.binding.column_index.index;
				if (idx >= scan.column_types.size()) {
					return Reject("table scan filter references out-of-range column index");
				}
				const LogicalType &lt = scan.column_types[idx].logical_type;
				if (!lt.IsValid() || !lt.IsPassThroughSafe()) {
					return Reject("table scan filter references unsupported column type");
				}
			}
			return {true, ""};
		}
		case ExpressionType::BOUND_FUNCTION:
			for (const auto &ch : static_cast<const BoundFunctionExpression &>(*expr).children) {
				auto r = ValidateScanFilterColRefs(ch.get(), scan);
				if (!r.supported) {
					return r;
				}
			}
			return {true, ""};
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression &>(*expr).children) {
				auto r = ValidateScanFilterColRefs(ch.get(), scan);
				if (!r.supported) {
					return r;
				}
			}
			return {true, ""};
		case ExpressionType::BOUND_CAST:
			return ValidateScanFilterColRefs(
				static_cast<const BoundCastExpression &>(*expr).child.get(), scan);
		case ExpressionType::BOUND_CASE: {
			const auto &c = static_cast<const BoundCaseExpression &>(*expr);
			for (const auto &chk : c.case_checks) {
				auto rw = ValidateScanFilterColRefs(chk.when_expr.get(), scan);
				if (!rw.supported) {
					return rw;
				}
				auto rt = ValidateScanFilterColRefs(chk.then_expr.get(), scan);
				if (!rt.supported) {
					return rt;
				}
			}
			return ValidateScanFilterColRefs(c.else_expr.get(), scan);
		}
		default:
			return {true, ""};
	}
}

PhysicalCapabilityResult
ValidatePhysicalTableScan(const PhysicalTableScan &scan)
{
	if (!scan.children.empty()) {
		return Reject("TABLE_SCAN should not have children");
	}
	if (scan.relid == 0) {
		return Reject("table scan relid is invalid");
	}
	for (const ProjectionIndex &proj : scan.projected_columns) {
		if (proj.index >= scan.column_types.size()) {
			return Reject("projected column index out of range");
		}
		const LogicalType &lt = scan.column_types[proj.index].logical_type;
		if (!lt.IsValid() || !lt.IsPassThroughSafe()) {
			return Reject("table scan projects unsupported column type");
		}
	}
	if (scan.is_partitioned) {
		for (const auto &leaf : scan.partitions) {
			if (leaf.relid == 0) {
				return Reject("partitioned scan leaf relid is invalid");
			}
			for (const ProjectionIndex &proj : scan.projected_columns) {
				if (proj.index >= leaf.parent_to_leaf_attno.size() ||
				    leaf.parent_to_leaf_attno[proj.index] <= 0) {
					return Reject("partition leaf missing projected column attno mapping");
				}
			}
		}
	}
	if (scan.tablesample.method != TableSampleMethod::NONE) {
		if (scan.tablesample.method != TableSampleMethod::SYSTEM &&
		    scan.tablesample.method != TableSampleMethod::BERNOULLI) {
			return Reject("unsupported TABLESAMPLE method");
		}
		if (std::isnan(scan.tablesample.sample_percent) ||
		    scan.tablesample.sample_percent < 0.0 ||
		    scan.tablesample.sample_percent > 100.0) {
			return Reject("TABLESAMPLE percentage out of range");
		}
	}

	for (const Expression *f : scan.filters) {
		auto r = ValidateExpression(f);
		if (!r.supported) {
			return r;
		}
		auto cr = ValidateScanFilterColRefs(f, scan);
		if (!cr.supported) {
			return cr;
		}
	}

	if (scan.access_path.IsIndexOrBitmap()) {
		if (scan.tablesample.method != TableSampleMethod::NONE) {
			return Reject("TABLESAMPLE cannot be combined with index or bitmap access path");
		}

		auto validate_key_bounds = [&](const std::vector<IndexScanKeyBound> &keys)
			-> PhysicalCapabilityResult {
			for (const auto &kb : keys) {
				if (kb.index_attno == 0) {
					return Reject("index scan key bound has invalid index_attno");
				}
				if (kb.table_col_idx >= scan.column_types.size()) {
					return Reject("index scan key bound column index out of range");
				}
				const LogicalType &klt = scan.column_types[kb.table_col_idx].logical_type;
				if (!klt.IsValid() || !klt.IsPassThroughSafe()) {
					return Reject("index scan key bound references unsupported column type");
				}
				if (kb.kind == IndexKeyBoundKind::SCALAR_CMP ||
				    kb.kind == IndexKeyBoundKind::IN_LIST) {
					if (kb.args.empty() || kb.host_key_binding == nullptr) {
						return Reject("index scan key bound missing host key binding or arguments");
					}
					for (const Expression *arg : kb.args) {
						auto ar = ValidateExpression(arg);
						if (!ar.supported) {
							return ar;
						}
						if (arg->type != ExpressionType::BOUND_CONSTANT &&
						    arg->type != ExpressionType::BOUND_PARAM &&
						    arg->type != ExpressionType::BOUND_SQL_VALUE) {
							return Reject("index scan key argument must be constant, param, or SQLValueFunction");
						}
					}
				}
			}
			return {true, ""};
		};

		for (const Expression *rf : scan.access_path.residual_filters) {
			auto r = ValidateExpression(rf);
			if (!r.supported) {
				return r;
			}
			auto cr = ValidateScanFilterColRefs(rf, scan);
			if (!cr.supported) {
				return cr;
			}
		}

		if (scan.access_path.method == TableAccessMethod::BITMAP_HEAP_SCAN) {
			const auto &nodes = scan.access_path.bitmap_nodes;
			if (nodes.empty() || scan.access_path.bitmap_root >= nodes.size()) {
				return Reject("BITMAP_HEAP_SCAN has invalid bitmap node root");
			}
			std::vector<uint8_t> visit_state(nodes.size(), 0);
			std::function<PhysicalCapabilityResult(uint32_t)> check_bnode =
				[&](uint32_t idx) -> PhysicalCapabilityResult {
					if (idx >= nodes.size()) {
						return Reject("BITMAP_HEAP_SCAN child index out of range");
					}
					if (visit_state[idx] == 1) {
						return Reject("BITMAP_HEAP_SCAN node graph contains a cycle");
					}
					if (visit_state[idx] == 2) {
						return {true, ""};
					}
					visit_state[idx] = 1;
					const auto &bn = nodes[idx];
					if (bn.kind == BitmapNodeKind::INDEX_LEAF) {
						if (scan.is_partitioned) {
							if (bn.partition_index_ids.size() != scan.partitions.size()) {
								return Reject("partitioned BITMAP_HEAP_SCAN leaf index ID count mismatch");
							}
							for (uint32_t pid : bn.partition_index_ids) {
								if (pid == 0) {
									return Reject("partitioned BITMAP_HEAP_SCAN leaf missing partition index ID");
								}
							}
						} else if (bn.index_id == 0) {
							return Reject("BITMAP_HEAP_SCAN leaf missing valid index ID");
						}
						auto kr = validate_key_bounds(bn.keys);
						if (!kr.supported) {
							return kr;
						}
					} else {
						if (bn.children.empty()) {
							return Reject("BITMAP_AND/BITMAP_OR node has no children");
						}
						for (uint32_t cidx : bn.children) {
							auto cr = check_bnode(cidx);
							if (!cr.supported) {
								return cr;
							}
						}
					}
					visit_state[idx] = 2;
					return {true, ""};
				};
			auto br = check_bnode(scan.access_path.bitmap_root);
			if (!br.supported) {
				return br;
			}
		} else {
			if (scan.is_partitioned) {
				if (scan.access_path.preserves_order && scan.partitions.size() > 1) {
					return Reject("order-preserving index scan does not support multiple partitions");
				}
				if (scan.access_path.partition_index_ids.size() != scan.partitions.size()) {
					return Reject("partitioned index scan partition_index_ids count mismatch");
				}
				for (uint32_t pid : scan.access_path.partition_index_ids) {
					if (pid == 0) {
						return Reject("partitioned index scan missing partition index ID");
					}
				}
			} else if (scan.access_path.index_id == 0) {
				return Reject("index scan missing valid index ID");
			}
			auto kr = validate_key_bounds(scan.access_path.index_keys);
			if (!kr.supported) {
				return kr;
			}
			if (scan.access_path.method == TableAccessMethod::INDEX_ONLY_SCAN) {
				for (const auto &kv : scan.access_path.index_only_col_map) {
					if (kv.first >= scan.column_types.size() || kv.second == 0) {
						return Reject("INDEX_ONLY_SCAN column map out of range");
					}
				}
			}
		}
	}
	return {true, ""};
}

PhysicalCapabilityResult
ValidateHashAggregate(const PhysicalHashAggregate &agg,
                      const PhysicalBigintLineageMap &bigint_lineage,
                      TableScanBigintCapCheckFn scan_col_exceeds_cap,
                      void *cap_ctx)
{
	for (const auto &pp : agg.pre_projections) {
		if (!pp.logical_type.IsValid()) {
			return Reject("HASH_GROUP_BY pre-projection missing valid LogicalType");
		}
		auto r = ValidateExpression(pp.expr);
		if (!r.supported) {
			return r;
		}
	}

	for (const Expression *g : agg.groups) {
		auto r = ValidateExpression(g);
		if (!r.supported) {
			return r;
		}
		if (!g->return_type.SupportsHashEq()) {
			return Reject("GROUP BY key type lacks deterministic hash equality: " +
			              g->return_type.ToString());
		}
	}

	size_t total_order_keys = 0;
	size_t total_distinct_cols = 0;
	for (const Expression *e : agg.expressions) {
		auto r = ValidateExpression(e, /*allow_root_aggregate=*/true);
		if (!r.supported) {
			return r;
		}
		if (e->type != ExpressionType::BOUND_AGGREGATE) {
			return Reject("aggregate node contains non-aggregate expression");
		}
		const auto &ba = static_cast<const BoundAggregateExpression &>(*e);
		if (ba.is_distinct && ba.is_ordered_set) {
			return Reject("ordered-set aggregate cannot use DISTINCT: " + ba.function_name);
		}
		if (!ba.is_ordered_set && !ba.direct_args.empty()) {
			return Reject("non-ordered-set aggregate has direct arguments: " + ba.function_name);
		}

		if (ba.is_distinct) {
			if (ba.children.empty()) {
				return Reject("DISTINCT aggregate has no arguments: " + ba.function_name);
			}
			if (ba.bound_agg.IsCountStar()) {
				return Reject("COUNT(*) cannot use DISTINCT");
			}
			if (agg.groups.size() + ba.children.size() > 192) {
				return Reject("DISTINCT aggregate key columns exceed TDC column limit");
			}
			total_distinct_cols += ba.children.size();
			if (total_distinct_cols > 64) {
				return Reject("too many DISTINCT aggregate input columns in one GROUP BY");
			}
			for (const auto &ch : ba.children) {
				if (!ch || !ch->return_type.SupportsHashEq()) {
					return Reject("DISTINCT aggregate input lacks deterministic hash equality");
				}
			}
		}

		if (!ba.order_by.empty()) {
			const bool order_supported =
				ba.bound_agg.IsStringAgg() ||
				ba.bound_agg.IsArrayAgg() ||
				ba.bound_agg.IsPercentileCont() ||
				ba.bound_agg.IsPercentileDisc() ||
				ba.bound_agg.IsMode();
			if (!order_supported) {
				return Reject("aggregate ORDER BY not supported on: " + ba.function_name);
			}
			total_order_keys += ba.order_by.size();
			if (total_order_keys > 64) {
				return Reject("too many aggregate ORDER BY keys in one GROUP BY");
			}
			for (const auto &ok : ba.order_by) {
				if (!ok.expr || !IsOrderableOutputType(ok.expr->return_type)) {
					return Reject("aggregate ORDER BY key is not orderable in engine");
				}
			}
		}

		if (ba.bound_agg.IsCount()) {
			for (const auto &ch : ba.children) {
				if (!ch || !ch->return_type.IsPassThroughSafe()) {
					return Reject("unsupported COUNT input type");
				}
			}
			continue;
		}
		if (ba.bound_agg.IsSum() ||
		    ba.bound_agg.IsAvg() ||
		    ba.bound_agg.IsStddevSamp() ||
		    ba.bound_agg.IsStddevPop() ||
		    ba.bound_agg.IsVarSamp() ||
		    ba.bound_agg.IsVarPop()) {
			if (ba.children.size() != 1 || !IsIntOrDecimalAggInput(ba.children[0]->return_type)) {
				return Reject("aggregate '" + ba.function_name +
				              "' unsupported on type " +
				              (ba.children.empty() ? std::string("none")
				                                   : ba.children[0]->return_type.ToString()));
			}
			if ((ba.bound_agg.IsVarPop() || ba.bound_agg.IsVarSamp() ||
			     ba.bound_agg.IsStddevPop() || ba.bound_agg.IsStddevSamp()) &&
			    ba.return_type.id == LogicalTypeId::DECIMAL &&
			    ba.children[0]->return_type.id == LogicalTypeId::BIGINT) {
				const bool is_variance = (ba.bound_agg.IsVarPop() || ba.bound_agg.IsVarSamp());
				const int64_t safe_cap = is_variance ? kVarianceSafeBigintCap : kStddevSafeBigintCap;
				if (PhysicalExprBigintExceedsCap(
						ba.children[0].get(), safe_cap, bigint_lineage, scan_col_exceeds_cap, cap_ctx)) {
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
			    ba.children[0]->return_type.id == LogicalTypeId::DECIMAL) {
				const auto &in_lt = ba.children[0]->return_type;
				int in_int_digits = 0;
				int in_scale = 0;
				if (!InferTightDecimalBounds(ba.children[0].get(), in_int_digits, in_scale)) {
					in_int_digits = std::max(
						0,
						static_cast<int>(in_lt.precision) - std::max<int>(0, in_lt.scale));
				}
				const bool is_variance = (ba.bound_agg.IsVarPop() || ba.bound_agg.IsVarSamp());
				const int in_prec = static_cast<int>(in_lt.precision);
				const int eff_in_scale = std::max<int>(0, in_lt.scale);
				const int computed_scale = is_variance
					? static_cast<int>(core::ComputeVarianceDecimalScale(in_prec, eff_in_scale, true))
					: static_cast<int>(core::ComputeAvgDecimalScale(in_prec, eff_in_scale, true));
				const int out_scale = std::max<int>(std::max<int>(0, ba.return_type.scale), computed_scale);
				const int factor = is_variance ? 2 : 1;
				const int max_total_digits = is_variance ? 37 : 38;
				if (factor * in_int_digits + out_scale > max_total_digits) {
					return Reject("DECIMAL variance/stddev aggregate '" + ba.function_name +
					              "' magnitude can exceed 128-bit fixed-point capacity");
				}
			}
			continue;
		}
		if (ba.bound_agg.IsMin() || ba.bound_agg.IsMax()) {
			if (ba.children.size() != 1 ||
			    !IsMinMaxSupportedType(ba.children[0]->return_type) ||
			    !IsMinMaxSupportedType(ba.return_type)) {
				return Reject("aggregate '" + ba.function_name +
				              "' unsupported on type " +
				              (ba.children.empty() ? std::string("none")
				                                   : ba.children[0]->return_type.ToString()));
			}
			continue;
		}
		if (ba.bound_agg.IsStringAgg()) {
			if (ba.children.size() == 2 && ba.children[0] && ba.children[1]) {
				const auto id0 = ba.children[0]->return_type.id;
				const auto id1 = ba.children[1]->return_type.id;
				const auto idr = ba.return_type.id;
				const bool ok_str =
					(id0 == LogicalTypeId::VARCHAR && id1 == LogicalTypeId::VARCHAR && idr == LogicalTypeId::VARCHAR) ||
					(id0 == LogicalTypeId::VARBINARY && id1 == LogicalTypeId::VARBINARY && idr == LogicalTypeId::VARBINARY);
				if (!ok_str) {
					return Reject("STRING_AGG unsupported on types " +
					              ba.children[0]->return_type.ToString() + ", " +
					              ba.children[1]->return_type.ToString());
				}
			}
			continue;
		}
		if (ba.bound_agg.IsArrayAgg()) {
			if (ba.children.size() != 1 || !ba.children[0] || !ba.children[0]->return_type.IsPassThroughSafe()) {
				return Reject("unsupported ARRAY_AGG input type");
			}
			continue;
		}
		if (ba.bound_agg.IsPercentileCont()) {
			if (ba.children.size() == 1 && ba.children[0]) {
				const auto tid = ba.children[0]->return_type.id;
				if ((tid != LogicalTypeId::DOUBLE && tid != LogicalTypeId::INTERVAL) ||
				    ba.return_type.id != tid) {
					return Reject("PERCENTILE_CONT unsupported on type " + ba.children[0]->return_type.ToString());
				}
			}
			continue;
		}
		if (ba.bound_agg.IsPercentileDisc() || ba.bound_agg.IsMode()) {
			if (ba.children.size() == 1 && ba.children[0] &&
			    !IsOrderableOutputType(ba.children[0]->return_type)) {
				return Reject("ordered-set aggregate argument is not orderable in engine");
			}
			continue;
		}
	}
	return {true, ""};
}

PhysicalCapabilityResult
ValidateNode(const PhysicalOperator &op,
             const PhysicalBigintLineageMap &bigint_lineage,
             TableScanBigintCapCheckFn scan_col_exceeds_cap,
             void *cap_ctx)
{
	switch (op.type) {
		case PhysicalOperatorType::TABLE_SCAN:
			return ValidatePhysicalTableScan(static_cast<const PhysicalTableScan &>(op));

		case PhysicalOperatorType::FILTER: {
			if (op.children.size() != 1 || !op.children[0]) {
				return Reject("FILTER requires one non-null child");
			}
			const auto &f = static_cast<const PhysicalFilter &>(op);
			for (const Expression *e : f.expressions) {
				auto r = ValidateExpression(e);
				if (!r.supported) {
					return r;
				}
			}
			break;
		}

		case PhysicalOperatorType::PROJECTION: {
			if (op.children.size() != 1 || !op.children[0]) {
				return Reject("PROJECTION requires one non-null child");
			}
			const auto &p = static_cast<const PhysicalProjection &>(op);
			for (const Expression *e : p.select_list) {
				auto r = ValidateExpression(e);
				if (!r.supported) {
					return r;
				}
			}
			break;
		}

		case PhysicalOperatorType::DISTINCT: {
			if (op.children.size() != 1 || !op.children[0]) {
				return Reject("DISTINCT requires one non-null child");
			}
			const auto &d = static_cast<const PhysicalDistinct &>(op);
			for (const Expression *e : d.expressions) {
				auto r = ValidateExpression(e);
				if (!r.supported) {
					return r;
				}
				if (!e->return_type.SupportsHashEq()) {
					return Reject("DISTINCT expression lacks deterministic hash equality: " +
					              e->return_type.ToString());
				}
			}
			break;
		}

		case PhysicalOperatorType::HASH_JOIN: {
			const auto &j = static_cast<const PhysicalHashJoin &>(op);
			if (j.dependent) {
				return Reject("un-decorrelated dependent join is not supported");
			}
			if (j.children.size() != 2 || !j.children[0] || !j.children[1]) {
				return Reject("hash join requires two non-null children");
			}

			std::set<size_t> left_tables;
			std::set<size_t> right_tables;
			CollectOutputTableIndexes(j.children[0].get(), left_tables);
			CollectOutputTableIndexes(j.children[1].get(), right_tables);
			for (const auto &kp : j.left_key_projections) {
				auto r = ValidateExpression(kp.expr);
				if (!r.supported) {
					return r;
				}
				left_tables.insert(kp.binding.table_index.index);
			}
			for (const auto &kp : j.right_key_projections) {
				auto r = ValidateExpression(kp.expr);
				if (!r.supported) {
					return r;
				}
				right_tables.insert(kp.binding.table_index.index);
			}

			bool has_equi_key = false;
			for (const Expression *e : j.conditions) {
				auto r = ValidateExpression(e);
				if (!r.supported) {
					return r;
				}
				if (e->type == ExpressionType::BOUND_FUNCTION) {
					const auto &fn = static_cast<const BoundFunctionExpression &>(*e);
					if (fn.function_name == "=" && fn.children.size() == 2) {
						if (!IsHashJoinKeySupportedType(fn.children[0]->return_type) ||
						    !IsHashJoinKeySupportedType(fn.children[1]->return_type)) {
							return Reject("hash join key type does not support hash equality");
						}
						if ((!fn.bound_fn.IsValid() || fn.bound_fn.IsNative()) &&
						    ConditionSeparatesSides(e, left_tables, right_tables)) {
							has_equi_key = true;
						}
					}
				}
			}

			if (j.join_type == JoinType::MARK) {
				if (j.null_aware_mark) {
					if (j.conditions.size() != 1 || !has_equi_key) {
						return Reject("null-aware MARK hash join requires exactly one equality key and no residuals");
					}
				} else if (!has_equi_key) {
					return Reject("MARK hash join requires at least one equi-join key");
				}
			} else if (j.join_type == JoinType::LEFT ||
			           j.join_type == JoinType::RIGHT ||
			           j.join_type == JoinType::FULL) {
				if (!has_equi_key) {
					return Reject("outer hash join requires at least one equi-join key");
				}
			}
			break;
		}

		case PhysicalOperatorType::HASH_GROUP_BY: {
			if (op.children.size() != 1 || !op.children[0]) {
				return Reject("HASH_GROUP_BY requires one non-null child");
			}
			auto r = ValidateHashAggregate(
				static_cast<const PhysicalHashAggregate &>(op),
				bigint_lineage,
				scan_col_exceeds_cap,
				cap_ctx);
			if (!r.supported) {
				return r;
			}
			break;
		}

		case PhysicalOperatorType::HEAP_FETCH: {
			if (op.children.size() != 1 || !op.children[0]) {
				return Reject("HEAP_FETCH requires one non-null child");
			}
			const auto &hf = static_cast<const PhysicalHeapFetch &>(op);
			for (const auto &fc : hf.fetch_columns) {
				if (fc.index >= hf.column_types.size() ||
				    !hf.column_types[fc.index].logical_type.IsValid() ||
				    !hf.column_types[fc.index].logical_type.IsPassThroughSafe()) {
					return Reject("HEAP_FETCH unsupported deferred column type");
				}
			}
			break;
		}

		case PhysicalOperatorType::TOP_N: {
			if (op.children.size() != 1 || !op.children[0]) {
				return Reject("TOP_N requires one non-null child");
			}
			const auto &tn = static_cast<const PhysicalTopN &>(op);
			for (const auto &pp : tn.pre_projections) {
				auto r = ValidateExpression(pp.expr);
				if (!r.supported) {
					return r;
				}
			}
			for (const Expression *e : tn.orders) {
				auto r = ValidateExpression(e);
				if (!r.supported) {
					return r;
				}
				if (!IsOrderableOutputType(e->return_type)) {
					return Reject("TOP_N expression type is not orderable in engine: " +
					              e->return_type.ToString());
				}
			}
			break;
		}

		case PhysicalOperatorType::RANGE_JOIN: {
			if (op.children.size() != 2 || !op.children[0] || !op.children[1]) {
				return Reject("RANGE_JOIN requires two non-null children");
			}
			const auto &rj = static_cast<const PhysicalRangeJoin &>(op);
			if (rj.range_preds.empty()) {
				return Reject("RANGE_JOIN requires at least one range predicate");
			}
			for (const auto &rp : rj.range_preds) {
				auto r1 = ValidateExpression(rp.probe_expr);
				if (!r1.supported) {
					return r1;
				}
				auto r2 = ValidateExpression(rp.build_expr);
				if (!r2.supported) {
					return r2;
				}
			}
			for (const Expression *e : rj.residual_filters) {
				auto r = ValidateExpression(e);
				if (!r.supported) {
					return r;
				}
			}
			break;
		}

		case PhysicalOperatorType::ORDER_BY: {
			if (op.children.size() != 1 || !op.children[0]) {
				return Reject("ORDER_BY requires one non-null child");
			}
			const auto &o = static_cast<const PhysicalOrderBy &>(op);
			for (const Expression *e : o.orders) {
				auto r = ValidateExpression(e);
				if (!r.supported) {
					return r;
				}
				if (!IsOrderableOutputType(e->return_type)) {
					return Reject("ORDER BY expression type is not orderable in engine: " +
					              e->return_type.ToString());
				}
			}
			if (o.limit_count != nullptr) {
				auto r = ValidateExpression(o.limit_count);
				if (!r.supported) {
					return r;
				}
			}
			if (o.limit_offset != nullptr) {
				auto ro = ValidateExpression(o.limit_offset);
				if (!ro.supported) {
					return ro;
				}
			}
			break;
		}

		case PhysicalOperatorType::WINDOW: {
			const auto &w = static_cast<const PhysicalWindow &>(op);
			for (const auto &pp : w.pre_projections) {
				if (!pp.logical_type.IsValid()) {
					return Reject("WINDOW pre-projection missing valid LogicalType");
				}
				auto r = ValidateExpression(pp.expr);
				if (!r.supported) {
					return r;
				}
			}
			for (const Expression *p : w.partitions) {
				auto r = ValidateExpression(p);
				if (!r.supported) {
					return r;
				}
				if (!p->return_type.SupportsHashEq()) {
					return Reject("WINDOW partition key lacks deterministic hash equality");
				}
			}
			for (const Expression *o : w.orders) {
				auto r = ValidateExpression(o);
				if (!r.supported) {
					return r;
				}
				if (!IsOrderableOutputType(o->return_type)) {
					return Reject("WINDOW order key is not orderable in engine: " +
					              o->return_type.ToString());
				}
			}
			for (const auto &we : w.window_exprs) {
				if ((we.kind == WindowFunctionKind::SUM ||
				     we.kind == WindowFunctionKind::AVG) &&
				    (we.args.size() != 1 || we.args[0] == nullptr ||
				     !IsWindowSumAvgSupportedArgType(we.args[0]->return_type))) {
					return Reject("WINDOW SUM/AVG argument type is not supported in engine");
				}
				if ((we.kind == WindowFunctionKind::MIN ||
				     we.kind == WindowFunctionKind::MAX) &&
				    !we.args.empty() && we.args[0] != nullptr &&
				    !IsOrderableOutputType(we.args[0]->return_type)) {
					return Reject("WINDOW MIN/MAX argument type is not orderable in engine: " +
					              we.args[0]->return_type.ToString());
				}
				for (const Expression *a : we.args) {
					auto r = ValidateExpression(a);
					if (!r.supported) {
						return r;
					}
				}
				if (we.filter_expr != nullptr) {
					auto r = ValidateExpression(we.filter_expr);
					if (!r.supported) {
						return r;
					}
				}
			}
			break;
		}

		case PhysicalOperatorType::LIMIT: {
			const auto &lim = static_cast<const PhysicalLimit &>(op);
			if (lim.limit_count != nullptr) {
				auto r = ValidateExpression(lim.limit_count);
				if (!r.supported) {
					return r;
				}
			}
			if (lim.limit_offset != nullptr) {
				auto ro = ValidateExpression(lim.limit_offset);
				if (!ro.supported) {
					return ro;
				}
			}
			break;
		}

		case PhysicalOperatorType::EXPAND_ROWS: {
			const auto &expand = static_cast<const PhysicalExpandRows &>(op);
			if (expand.repeat_count != nullptr) {
				auto r = ValidateExpression(expand.repeat_count);
				if (!r.supported) {
					return r;
				}
			}
			break;
		}

		case PhysicalOperatorType::SET_OPERATION:
		case PhysicalOperatorType::CROSS_PRODUCT:
		case PhysicalOperatorType::DELIM_SCAN:
		case PhysicalOperatorType::MATERIALIZED_CTE:
		case PhysicalOperatorType::CTE_SCAN:
		case PhysicalOperatorType::DUMMY_SCAN:
			break;

		case PhysicalOperatorType::RECURSIVE_CTE: {
			if (op.children.size() != 3 || !op.children[0] || !op.children[1] || !op.children[2]) {
				return Reject("RECURSIVE_CTE expects three non-null children");
			}
			const auto &rec = static_cast<const PhysicalRecursiveCTE &>(op);
			for (const auto &lt : rec.output_types) {
				if (!lt.IsValid() || !lt.IsPassThroughSafe()) {
					return Reject("RECURSIVE_CTE unsupported column type: " + lt.ToString());
				}
				if (!rec.union_all && !lt.SupportsHashEq()) {
					return Reject("RECURSIVE_CTE UNION requires hash/equality-capable column types");
				}
			}
			std::function<bool(const PhysicalOperator *)> has_delim_scan =
				[&](const PhysicalOperator *node) -> bool {
					if (!node) {
						return false;
					}
					if (node->type == PhysicalOperatorType::DELIM_SCAN) {
						return true;
					}
					for (const auto &ch : node->children) {
						if (has_delim_scan(ch.get())) {
							return true;
						}
					}
					return false;
				};
			if (has_delim_scan(rec.children[0].get()) || has_delim_scan(rec.children[1].get())) {
				return Reject("RECURSIVE_CTE does not support outer DELIM_SCAN correlation");
			}
			std::function<bool(const PhysicalOperator *)> has_bounding_op =
				[&](const PhysicalOperator *node) -> bool {
					if (!node) {
						return false;
					}
					switch (node->type) {
						case PhysicalOperatorType::FILTER:
						case PhysicalOperatorType::HASH_JOIN:
						case PhysicalOperatorType::RANGE_JOIN:
						case PhysicalOperatorType::TABLE_SCAN:
						case PhysicalOperatorType::LIMIT:
						case PhysicalOperatorType::TOP_N:
						case PhysicalOperatorType::DISTINCT:
						case PhysicalOperatorType::HASH_GROUP_BY:
							return true;
						default:
							break;
					}
					for (const auto &ch : node->children) {
						if (has_bounding_op(ch.get())) {
							return true;
						}
					}
					return false;
				};
			std::function<bool(const PhysicalOperator *)> has_limit_op =
				[&](const PhysicalOperator *node) -> bool {
					if (!node) {
						return false;
					}
					if (node->type == PhysicalOperatorType::LIMIT ||
					    node->type == PhysicalOperatorType::TOP_N ||
					    (node->type == PhysicalOperatorType::ORDER_BY &&
					     static_cast<const PhysicalOrderBy *>(node)->HasLimitClause())) {
						return true;
					}
					for (const auto &ch : node->children) {
						if (has_limit_op(ch.get())) {
							return true;
						}
					}
					return false;
				};
			if (!has_bounding_op(rec.children[1].get()) &&
			    (rec.union_all || has_limit_op(rec.children[2].get()))) {
				return Reject("RECURSIVE_CTE recursive term has no bounding operator");
			}
			break;
		}

		case PhysicalOperatorType::VALUES_SCAN: {
			const auto &v = static_cast<const PhysicalValuesScan &>(op);
			for (const auto &ct : v.column_types) {
				if (!ct.logical_type.IsValid() || !ct.logical_type.IsPassThroughSafe()) {
					return Reject("VALUES_SCAN unsupported column type: " + ct.logical_type.ToString());
				}
			}
			for (const auto &row : v.rows) {
				for (const Expression *e : row) {
					auto r = ValidateExpression(e);
					if (!r.supported) {
						return r;
					}
				}
			}
			break;
		}
	}

	for (const auto &ch : op.children) {
		if (!ch) {
			return Reject("physical operator has null child");
		}
		auto r = ValidateNode(*ch, bigint_lineage, scan_col_exceeds_cap, cap_ctx);
		if (!r.supported) {
			return r;
		}
	}
	return {true, ""};
}

PhysicalCapabilityResult
ValidateWithTiesLimits(const PhysicalOperator &op)
{
	if (op.type == PhysicalOperatorType::LIMIT) {
		const auto &lim = static_cast<const PhysicalLimit &>(op);
		if (lim.with_ties) {
			if (op.children.size() != 1 || !op.children[0] ||
			    op.children[0]->type != PhysicalOperatorType::ORDER_BY) {
				return Reject("WITH TIES limit requires the ORDER BY directly below it");
			}
		}
	}
	for (const auto &ch : op.children) {
		if (!ch) {
			return Reject("physical operator has null child");
		}
		auto r = ValidateWithTiesLimits(*ch);
		if (!r.supported) {
			return r;
		}
	}
	return {true, ""};
}

}  // namespace

PhysicalCapabilityResult
PhysicalCapabilityValidator::Validate(const PhysicalPlan &plan,
                                      TableScanBigintCapCheckFn scan_col_exceeds_cap,
                                      void *cap_ctx)
{
	if (plan.Empty()) {
		return Reject("null physical plan");
	}
	const PhysicalOperator &root = *plan.root;
	auto ties = ValidateWithTiesLimits(root);
	if (!ties.supported) {
		return ties;
	}
	PhysicalBigintLineageMap bigint_lineage;
	CollectPhysicalBigintColumnLineage(root, bigint_lineage);
	return ValidateNode(root, bigint_lineage, scan_col_exceeds_cap, cap_ctx);
}

}  // namespace yaap
