#include "optimizer/physical/physical_operator_selection.hpp"

#include "functions/aggregate_function.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/physical/physical_plan_utils.hpp"
#include "optimizer/physical/physical_plan_validator.hpp"
#include "vector/data_chunk.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

namespace yaap {

namespace {

using OutputColumn = PhysicalOperator::OutputColumn;

uint32_t
NormalizePhysicalSortCollation(const core::LogicalType &expr_lt,
                               const core::LogicalType &col_lt) noexcept
{
	if (expr_lt.IsStringLike()) {
		if (expr_lt.SupportsByteOrder()) {
			return 0u;
		}
		if (expr_lt.collation_tag != 0) {
			return expr_lt.collation_tag;
		}
	}
	if (col_lt.IsStringLike()) {
		if (col_lt.SupportsByteOrder()) {
			return 0u;
		}
		if (col_lt.collation_tag != 0) {
			return col_lt.collation_tag;
		}
	}
	return 0u;
}

void
CollectMaxPhysicalTableIndex(const PhysicalOperator &op, size_t &max_idx)
{
	auto bump = [&](TableIndex ti) {
		if (ti.index != static_cast<size_t>(-1) && ti.index > max_idx) {
			max_idx = ti.index;
		}
	};
	for (const auto &oc : op.outputs) {
		bump(oc.binding.table_index);
	}
	switch (op.type) {
		case PhysicalOperatorType::TABLE_SCAN: {
			const auto &scan = static_cast<const PhysicalTableScan &>(op);
			bump(scan.table_index);
			if (scan.emit_rowref) {
				bump(scan.rowref_binding.table_index);
			}
			break;
		}
		case PhysicalOperatorType::HEAP_FETCH: {
			const auto &hf = static_cast<const PhysicalHeapFetch &>(op);
			bump(hf.table_index);
			bump(hf.rowref_binding.table_index);
			break;
		}
		case PhysicalOperatorType::DUMMY_SCAN:
			bump(static_cast<const PhysicalDummyScan &>(op).table_index);
			break;
		case PhysicalOperatorType::VALUES_SCAN:
			bump(static_cast<const PhysicalValuesScan &>(op).table_index);
			break;
		case PhysicalOperatorType::PROJECTION:
			bump(static_cast<const PhysicalProjection &>(op).table_index);
			break;
		case PhysicalOperatorType::SET_OPERATION:
			bump(static_cast<const PhysicalSetOperation &>(op).table_index);
			break;
		case PhysicalOperatorType::TOP_N: {
			const auto &tn = static_cast<const PhysicalTopN &>(op);
			for (const auto &pp : tn.pre_projections) {
				bump(pp.binding.table_index);
			}
			break;
		}
		case PhysicalOperatorType::WINDOW: {
			const auto &win = static_cast<const PhysicalWindow &>(op);
			bump(win.table_index);
			for (const auto &pp : win.pre_projections) {
				bump(pp.binding.table_index);
			}
			break;
		}
		case PhysicalOperatorType::HASH_JOIN: {
			const auto &hj = static_cast<const PhysicalHashJoin &>(op);
			if (hj.mark_index.has_value()) {
				bump(*hj.mark_index);
			}
			for (const auto &kp : hj.left_key_projections) {
				bump(kp.binding.table_index);
			}
			for (const auto &kp : hj.right_key_projections) {
				bump(kp.binding.table_index);
			}
			break;
		}
		case PhysicalOperatorType::DELIM_SCAN:
			bump(static_cast<const PhysicalDelimScan &>(op).table_index);
			break;
		case PhysicalOperatorType::MATERIALIZED_CTE:
			bump(static_cast<const PhysicalMaterializedCTE &>(op).table_index);
			break;
		case PhysicalOperatorType::RECURSIVE_CTE: {
			const auto &rc = static_cast<const PhysicalRecursiveCTE &>(op);
			bump(rc.table_index);
			bump(rc.working_table_index);
			break;
		}
		case PhysicalOperatorType::CTE_SCAN:
			bump(static_cast<const PhysicalCTEScan &>(op).table_index);
			break;
		case PhysicalOperatorType::HASH_GROUP_BY: {
			const auto &agg = static_cast<const PhysicalHashAggregate &>(op);
			bump(agg.group_index);
			bump(agg.aggregate_index);
			for (const auto &pp : agg.pre_projections) {
				bump(pp.binding.table_index);
			}
			break;
		}
		default:
			break;
	}
	for (const auto &ch : op.children) {
		if (ch != nullptr) {
			CollectMaxPhysicalTableIndex(*ch, max_idx);
		}
	}
}

bool
ResolveBindingLogicalType(const ColumnBinding &binding,
                          const std::vector<OutputColumn> &outputs,
                          const std::vector<PhysicalPreProjection> &pre_projs,
                          core::LogicalType &out_lt) noexcept
{
	for (const auto &oc : outputs) {
		if (PhysicalBindingEquals(oc.binding, binding) && oc.logical_type.IsValid()) {
			out_lt = oc.logical_type;
			return true;
		}
	}
	for (const auto &pp : pre_projs) {
		if (PhysicalBindingEquals(pp.binding, binding) && pp.logical_type.IsValid()) {
			out_lt = pp.logical_type;
			return true;
		}
	}
	return false;
}

bool
ExtractWindowIntConstantOpt(const Expression *expr, int64_t &out_val) noexcept
{
	if (expr == nullptr) {
		return false;
	}
	if (expr->type == ExpressionType::BOUND_CONSTANT) {
		const auto *c = static_cast<const BoundConstantExpression *>(expr);
		if (c->IsNull()) {
			return false;
		}
		if (c->val.HasInt64()) {
			out_val = c->val.GetInt64();
			return true;
		}
		char *endptr = nullptr;
		const long long v = std::strtoll(c->Text().c_str(), &endptr, 10);
		if (endptr == c->Text().c_str() || *endptr != '\0') {
			return false;
		}
		out_val = static_cast<int64_t>(v);
		return true;
	}
	if (expr->type == ExpressionType::BOUND_CAST) {
		const auto *cast = static_cast<const BoundCastExpression *>(expr);
		if (cast->child != nullptr && cast->return_type.IsIntegral()) {
			return ExtractWindowIntConstantOpt(cast->child.get(), out_val);
		}
	}
	if (expr->type == ExpressionType::BOUND_FUNCTION) {
		const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
		if (core::IsBoundCastLikeFunction(fn) && fn->return_type.IsIntegral()) {
			return ExtractWindowIntConstantOpt(fn->children[0].get(), out_val);
		}
	}
	return false;
}

WindowFunctionKind
ResolveCanonicalWindowKind(WindowFunctionKind kind, const std::string &name) noexcept
{
	if (kind != WindowFunctionKind::UNKNOWN) {
		return kind;
	}
	if (name == "row_number") return WindowFunctionKind::ROW_NUMBER;
	if (name == "rank") return WindowFunctionKind::RANK;
	if (name == "dense_rank") return WindowFunctionKind::DENSE_RANK;
	if (name == "lag") return WindowFunctionKind::LAG;
	if (name == "lead") return WindowFunctionKind::LEAD;
	if (name == "sum") return WindowFunctionKind::SUM;
	if (name == "count") return WindowFunctionKind::COUNT;
	if (name == "avg") return WindowFunctionKind::AVG;
	if (name == "min") return WindowFunctionKind::MIN;
	if (name == "max") return WindowFunctionKind::MAX;
	if (name == "first_value") return WindowFunctionKind::FIRST_VALUE;
	if (name == "last_value") return WindowFunctionKind::LAST_VALUE;
	if (name == "nth_value") return WindowFunctionKind::NTH_VALUE;
	if (name == "ntile") return WindowFunctionKind::NTILE;
	if (name == "percent_rank") return WindowFunctionKind::PERCENT_RANK;
	if (name == "cume_dist") return WindowFunctionKind::CUME_DIST;
	return WindowFunctionKind::UNKNOWN;
}

PhysicalWindowExecMode
ChoosePhysicalWindowExecMode(const PhysicalWindow &window) noexcept
{
	if (window.orders.empty() || window.rank_limit > 0 ||
	    window.children.size() != 1 || window.children[0] == nullptr) {
		return PhysicalWindowExecMode::PARTITIONED;
	}
	const size_t n_wfuncs = !window.window_exprs.empty()
		? window.window_exprs.size()
		: window.function_names.size();
	if (n_wfuncs == 0) {
		return PhysicalWindowExecMode::PARTITIONED;
	}

	const auto &child_outputs = window.children[0]->outputs;

	auto arg_matches_order_key = [&](const Expression *arg_expr) -> bool {
		const auto *arg_cr = dynamic_cast<const BoundColumnRefExpression *>(arg_expr);
		if (arg_cr == nullptr) {
			return false;
		}
		core::LogicalType arg_col_lt = core::LogicalType::Invalid();
		(void) ResolveBindingLogicalType(
			arg_cr->binding, child_outputs, window.pre_projections, arg_col_lt);
		const core::LogicalType eff_arg_lt = arg_col_lt.IsValid() ? arg_col_lt : arg_cr->return_type;
		const bool is_str =
			(core::CanonicalBankType(eff_arg_lt.StoragePhysicalType()) == core::PhysicalType::STRING);
		const uint32_t arg_coll = NormalizePhysicalSortCollation(arg_cr->return_type, arg_col_lt);

		for (const Expression *ord_expr : window.orders) {
			const auto *ord_cr = dynamic_cast<const BoundColumnRefExpression *>(ord_expr);
			if (ord_cr == nullptr || !PhysicalBindingEquals(ord_cr->binding, arg_cr->binding)) {
				continue;
			}
			if (!is_str) {
				return true;
			}
			core::LogicalType ord_col_lt = core::LogicalType::Invalid();
			(void) ResolveBindingLogicalType(
				ord_cr->binding, child_outputs, window.pre_projections, ord_col_lt);
			const uint32_t ord_coll = NormalizePhysicalSortCollation(ord_cr->return_type, ord_col_lt);
			if (ord_coll == arg_coll) {
				return true;
			}
		}
		return false;
	};

	for (size_t w = 0; w < n_wfuncs; ++w) {
		if (w >= window.window_exprs.size()) {
			const WindowFunctionKind k = ResolveCanonicalWindowKind(
				WindowFunctionKind::UNKNOWN, window.function_names[w]);
			if (k != WindowFunctionKind::ROW_NUMBER &&
			    k != WindowFunctionKind::RANK &&
			    k != WindowFunctionKind::DENSE_RANK) {
				return PhysicalWindowExecMode::PARTITIONED;
			}
			continue;
		}
		const PhysicalWindowExpr &we = window.window_exprs[w];
		if (we.frame_exclude != WindowFrameExclude::NO_OTHERS) {
			return PhysicalWindowExecMode::PARTITIONED;
		}
		const WindowFunctionKind k = ResolveCanonicalWindowKind(we.kind, we.function_name);
		switch (k) {
			case WindowFunctionKind::ROW_NUMBER:
			case WindowFunctionKind::RANK:
			case WindowFunctionKind::DENSE_RANK:
				if (we.filter_expr != nullptr) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				break;
			case WindowFunctionKind::FIRST_VALUE:
				if (we.filter_expr != nullptr) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				if (we.frame_start != WindowFrameBound::UNBOUNDED_PRECEDING) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				if (we.frame_end != WindowFrameBound::CURRENT_ROW &&
				    we.frame_end != WindowFrameBound::OFFSET_FOLLOWING &&
				    we.frame_end != WindowFrameBound::UNBOUNDED_FOLLOWING) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				if (we.frame_end == WindowFrameBound::OFFSET_FOLLOWING &&
				    (we.end_offset < 0 || we.end_offset > (std::numeric_limits<int64_t>::max() / 2))) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				break;
			case WindowFunctionKind::LAG: {
				if (we.filter_expr != nullptr || we.args.empty() || we.args[0] == nullptr) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				if (we.args.size() >= 2) {
					int64_t lag_off = 1;
					if (!ExtractWindowIntConstantOpt(we.args[1], lag_off) ||
					    lag_off < 0 || lag_off > 1024) {
						return PhysicalWindowExecMode::PARTITIONED;
					}
				}
				break;
			}
			case WindowFunctionKind::MIN:
			case WindowFunctionKind::MAX:
				if (we.args.size() != 1 || we.args[0] == nullptr ||
				    we.frame_start != WindowFrameBound::UNBOUNDED_PRECEDING ||
				    we.frame_end != WindowFrameBound::CURRENT_ROW) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				if (we.frame_mode != WindowFrameMode::ROWS &&
				    !(we.frame_mode == WindowFrameMode::RANGE && arg_matches_order_key(we.args[0]))) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				break;
			case WindowFunctionKind::SUM:
			case WindowFunctionKind::AVG: {
				if (we.args.size() != 1 || we.args[0] == nullptr) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				core::LogicalType arg_lt = we.args[0]->return_type;
				if (const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(we.args[0])) {
					core::LogicalType col_lt = core::LogicalType::Invalid();
					if (ResolveBindingLogicalType(cr->binding, child_outputs, window.pre_projections, col_lt)) {
						arg_lt = col_lt;
					}
				}
				if (we.return_type.id == core::LogicalTypeId::VARNUMERIC ||
				    arg_lt.id == core::LogicalTypeId::VARNUMERIC ||
				    core::CanonicalBankType(we.return_type.StoragePhysicalType()) == core::PhysicalType::STRING) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				if (we.frame_mode != WindowFrameMode::ROWS ||
				    we.frame_start != WindowFrameBound::UNBOUNDED_PRECEDING ||
				    we.frame_end != WindowFrameBound::CURRENT_ROW) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				break;
			}
			case WindowFunctionKind::COUNT:
			case WindowFunctionKind::COUNT_STAR:
				if (we.frame_mode != WindowFrameMode::ROWS ||
				    we.frame_start != WindowFrameBound::UNBOUNDED_PRECEDING ||
				    we.frame_end != WindowFrameBound::CURRENT_ROW) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				break;
			default:
				return PhysicalWindowExecMode::PARTITIONED;
		}
	}
	return PhysicalWindowExecMode::STREAMING;
}

void
SelectHashAggregateStrategy(PhysicalHashAggregate &agg) noexcept
{
	agg.exec_strategy = PhysicalHashAggStrategy::RADIX_HASH;
	agg.perfect_hash_capacity = 0;

	if (agg.groups.empty() || agg.children.size() != 1 || agg.children[0] == nullptr) {
		return;
	}

	constexpr uint32_t kPerfectHashRadix = 257u;
	constexpr uint32_t kPerfectHashMaxCapacity = kPerfectHashRadix * kPerfectHashRadix;
	const auto &child_outputs = agg.children[0]->outputs;

	uint32_t capacity = 1u;
	for (const Expression *g : agg.groups) {
		const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(g);
		if (cr == nullptr || capacity > kPerfectHashMaxCapacity / kPerfectHashRadix) {
			return;
		}
		core::LogicalType lt = core::LogicalType::Invalid();
		if (!ResolveBindingLogicalType(cr->binding, child_outputs, agg.pre_projections, lt)) {
			lt = cr->return_type;
		}
		if (!lt.IsValid() ||
		    lt.StoragePhysicalType() != core::PhysicalType::INT8 ||
		    !lt.IsSingleByteChar()) {
			return;
		}
		capacity *= kPerfectHashRadix;
	}

	for (const Expression *expr : agg.expressions) {
		const auto *ba = dynamic_cast<const BoundAggregateExpression *>(expr);
		if (ba == nullptr) {
			return;
		}
		if (ba->is_distinct ||
		    ba->filter_expr != nullptr ||
		    !ba->order_by.empty() ||
		    !ba->direct_args.empty()) {
			return;
		}
		if (ba->bound_agg.IsStringAgg() ||
		    ba->bound_agg.IsArrayAgg() ||
		    ba->bound_agg.IsPercentileCont() ||
		    ba->bound_agg.IsPercentileDisc() ||
		    ba->bound_agg.IsMode() ||
		    ba->bound_agg.IsStddevPop() ||
		    ba->bound_agg.IsVarSamp() ||
		    ba->bound_agg.IsVarPop()) {
			return;
		}
		if ((ba->bound_agg.IsMin() || ba->bound_agg.IsMax()) &&
		    !ba->children.empty() && ba->children[0] != nullptr) {
			core::LogicalType in_lt = ba->children[0]->return_type;
			if (const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(ba->children[0].get())) {
				core::LogicalType col_lt = core::LogicalType::Invalid();
				if (ResolveBindingLogicalType(cr->binding, child_outputs, agg.pre_projections, col_lt)) {
					in_lt = col_lt;
				}
			}
			if (core::CanonicalBankType(in_lt.StoragePhysicalType()) == core::PhysicalType::STRING &&
			    !in_lt.IsSingleByteChar()) {
				return;
			}
		}
	}

	if (capacity > 0 && capacity <= kPerfectHashMaxCapacity) {
		agg.exec_strategy = PhysicalHashAggStrategy::PERFECT_HASH;
		agg.perfect_hash_capacity = capacity;
	}
}

bool
IsRangeJoinSupportedBank(core::PhysicalType phys) noexcept
{
	switch (core::CanonicalBankType(phys)) {
		case core::PhysicalType::INT8:
		case core::PhysicalType::INT16:
		case core::PhysicalType::INT32:
		case core::PhysicalType::UINT32:
		case core::PhysicalType::INT64:
		case core::PhysicalType::INT128:
		case core::PhysicalType::FLOAT32:
		case core::PhysicalType::FLOAT64:
		case core::PhysicalType::STRING:
			return true;
		default:
			return false;
	}
}

bool
ParseRangeJoinCmpOpOpt(const std::string &fn, PhysicalRangeCmpOp &out_op) noexcept
{
	if (fn == "<") {
		out_op = PhysicalRangeCmpOp::LT;
		return true;
	}
	if (fn == "<=") {
		out_op = PhysicalRangeCmpOp::LE;
		return true;
	}
	if (fn == ">") {
		out_op = PhysicalRangeCmpOp::GT;
		return true;
	}
	if (fn == ">=") {
		out_op = PhysicalRangeCmpOp::GE;
		return true;
	}
	return false;
}

PhysicalRangeCmpOp
FlipRangeJoinCmpOpOpt(PhysicalRangeCmpOp op) noexcept
{
	switch (op) {
		case PhysicalRangeCmpOp::LT: return PhysicalRangeCmpOp::GT;
		case PhysicalRangeCmpOp::LE: return PhysicalRangeCmpOp::GE;
		case PhysicalRangeCmpOp::GT: return PhysicalRangeCmpOp::LT;
		case PhysicalRangeCmpOp::GE: return PhysicalRangeCmpOp::LE;
	}
	return op;
}

std::unique_ptr<PhysicalOperator>
TryConvertHashJoinToRangeJoin(std::unique_ptr<PhysicalOperator> join_node)
{
	auto &join = static_cast<PhysicalHashJoin &>(*join_node);
	if (join.join_type != JOIN_INNER ||
	    join.dependent ||
	    join.children.size() != 2 ||
	    join.children[0] == nullptr ||
	    join.children[1] == nullptr ||
	    join.outputs.empty() ||
	    !join.left_key_projections.empty() ||
	    !join.right_key_projections.empty() ||
	    join.conditions.empty()) {
		return join_node;
	}

	std::vector<Expression *> flat_conds;
	auto flatten = [&](auto &self, Expression *e) -> void {
		if (e == nullptr) {
			return;
		}
		if (e->type == ExpressionType::BOUND_CONJUNCTION) {
			auto *conj = static_cast<BoundConjunctionExpression *>(e);
			if (conj->conjunction_kind == ConjunctionKind::AND) {
				for (auto &ch : conj->children) {
					self(self, ch.get());
				}
				return;
			}
		}
		flat_conds.push_back(e);
	};
	for (Expression *e : join.conditions) {
		flatten(flatten, e);
	}
	if (flat_conds.empty()) {
		return join_node;
	}

	const bool swap_sides = join.build_left;
	const auto &probe_outputs = swap_sides ? join.children[1]->outputs : join.children[0]->outputs;
	const auto &build_outputs = swap_sides ? join.children[0]->outputs : join.children[1]->outputs;

	auto lookup_side = [&](const BoundColumnRefExpression *cr,
	                       bool &out_is_probe,
	                       core::LogicalType &out_col_lt) -> bool {
		if (cr == nullptr) {
			return false;
		}
		for (const auto &oc : probe_outputs) {
			if (PhysicalBindingEquals(oc.binding, cr->binding) && oc.logical_type.IsValid()) {
				out_is_probe = true;
				out_col_lt = oc.logical_type;
				return true;
			}
		}
		for (const auto &oc : build_outputs) {
			if (PhysicalBindingEquals(oc.binding, cr->binding) && oc.logical_type.IsValid()) {
				out_is_probe = false;
				out_col_lt = oc.logical_type;
				return true;
			}
		}
		return false;
	};

	auto same_equi_storage = [](const core::LogicalType &a, const core::LogicalType &b) noexcept {
		const bool a_dec = (a.id == core::LogicalTypeId::DECIMAL);
		const bool b_dec = (b.id == core::LogicalTypeId::DECIMAL);
		const bool a_varnum = (a.id == core::LogicalTypeId::VARNUMERIC);
		const bool b_varnum = (b.id == core::LogicalTypeId::VARNUMERIC);
		if (a.StoragePhysicalType() != b.StoragePhysicalType() ||
		    a_dec != b_dec ||
		    a_varnum != b_varnum ||
		    a.IsSingleByteChar() != b.IsSingleByteChar()) {
			return false;
		}
		if (a_dec) {
			return a.scale == b.scale;
		}
		return true;
	};

	/* Do not convert to RANGE_JOIN if any usable equi-join key exists. */
	for (Expression *e : flat_conds) {
		if (e == nullptr || e->type != ExpressionType::BOUND_FUNCTION) {
			continue;
		}
		const auto *fn = static_cast<const BoundFunctionExpression *>(e);
		if (fn->function_name != "=" || fn->children.size() != 2) {
			continue;
		}
		const auto *lhs = dynamic_cast<const BoundColumnRefExpression *>(fn->children[0].get());
		const auto *rhs = dynamic_cast<const BoundColumnRefExpression *>(fn->children[1].get());
		if (lhs == nullptr || rhs == nullptr) {
			continue;
		}
		bool l_probe = false;
		bool r_probe = false;
		core::LogicalType l_lt{};
		core::LogicalType r_lt{};
		if (lookup_side(lhs, l_probe, l_lt) &&
		    lookup_side(rhs, r_probe, r_lt) &&
		    l_probe != r_probe &&
		    same_equi_storage(l_lt, r_lt)) {
			return join_node;
		}
	}

	std::vector<PhysicalRangeJoinPred> range_preds;
	std::vector<Expression *> residuals;
	for (Expression *e : flat_conds) {
		bool matched = false;
		if (range_preds.size() < 2 && e != nullptr && e->type == ExpressionType::BOUND_FUNCTION) {
			const auto *fn = static_cast<const BoundFunctionExpression *>(e);
			PhysicalRangeCmpOp cmp_op = PhysicalRangeCmpOp::LT;
			if (fn->children.size() == 2 &&
			    fn->children[0] != nullptr && fn->children[1] != nullptr &&
			    fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF &&
			    fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF &&
			    ParseRangeJoinCmpOpOpt(fn->function_name, cmp_op)) {
				auto *lhs_ref = static_cast<BoundColumnRefExpression *>(fn->children[0].get());
				auto *rhs_ref = static_cast<BoundColumnRefExpression *>(fn->children[1].get());
				bool lhs_is_probe = false;
				bool rhs_is_probe = false;
				core::LogicalType lhs_lt{};
				core::LogicalType rhs_lt{};
				if (lookup_side(lhs_ref, lhs_is_probe, lhs_lt) &&
				    lookup_side(rhs_ref, rhs_is_probe, rhs_lt) &&
				    lhs_is_probe != rhs_is_probe) {
					BoundColumnRefExpression *probe_bref = lhs_is_probe ? lhs_ref : rhs_ref;
					BoundColumnRefExpression *build_bref = lhs_is_probe ? rhs_ref : lhs_ref;
					const core::LogicalType &probe_lt = lhs_is_probe ? lhs_lt : rhs_lt;
					const core::LogicalType &build_lt = lhs_is_probe ? rhs_lt : lhs_lt;
					if (!lhs_is_probe) {
						cmp_op = FlipRangeJoinCmpOpOpt(cmp_op);
					}
					bool compatible =
						IsRangeJoinSupportedBank(probe_lt.StoragePhysicalType()) &&
						probe_lt.StoragePhysicalType() == build_lt.StoragePhysicalType() &&
						probe_lt.id == build_lt.id &&
						probe_lt.IsSingleByteChar() == build_lt.IsSingleByteChar() &&
						(probe_lt.id != core::LogicalTypeId::DECIMAL || probe_lt.scale == build_lt.scale);
					uint32_t coll = 0;
					if (compatible) {
						const uint32_t p_coll = NormalizePhysicalSortCollation(probe_bref->return_type, probe_lt);
						const uint32_t b_coll = NormalizePhysicalSortCollation(build_bref->return_type, build_lt);
						if (p_coll == b_coll) {
							coll = p_coll;
						} else {
							compatible = false;
						}
					}
					if (compatible) {
						PhysicalRangeJoinPred pred{};
						pred.probe_expr = probe_bref;
						pred.build_expr = build_bref;
						pred.cmp_op = cmp_op;
						pred.collation_tag = coll;
						range_preds.push_back(pred);
						matched = true;
					}
				}
			}
		}
		if (!matched) {
			residuals.push_back(e);
		}
	}

	if (range_preds.empty()) {
		return join_node;
	}

	auto rj = std::make_unique<PhysicalRangeJoin>(
		join.build_left,
		std::move(range_preds),
		std::move(residuals),
		join.estimated_cardinality);
	rj->delim_join = join.delim_join;
	rj->correlated_columns = std::move(join.correlated_columns);
	rj->outputs = std::move(join.outputs);
	rj->children = std::move(join.children);
	rj->expression_storage = std::move(join.expression_storage);
	return rj;
}

uint32_t
EstimateTdcColumnByteWidth(const core::LogicalType &lt) noexcept
{
	if (lt.id == core::LogicalTypeId::DECIMAL &&
	    (lt.precision > 18 || lt.StoragePhysicalType() == core::PhysicalType::INT128)) {
		return 16u;
	}
	switch (core::CanonicalBankType(lt.StoragePhysicalType())) {
		case core::PhysicalType::INT8:    return 1u;
		case core::PhysicalType::INT16:   return 2u;
		case core::PhysicalType::INT32:
		case core::PhysicalType::UINT32:
		case core::PhysicalType::FLOAT32: return 4u;
		case core::PhysicalType::INT64:
		case core::PhysicalType::FLOAT64: return 8u;
		case core::PhysicalType::INT128:
		case core::PhysicalType::STRING:  return 16u;
		default:                          return 8u;
	}
}

uint32_t
EstimateTdcRowWidth(const std::vector<core::LogicalType> &col_types) noexcept
{
	uint32_t data_bytes = 0;
	for (const auto &lt : col_types) {
		const uint32_t w = EstimateTdcColumnByteWidth(lt);
		const uint32_t align = std::min<uint32_t>(8u, w);
		if (align > 1u) {
			data_bytes = (data_bytes + align - 1u) & ~(align - 1u);
		}
		data_bytes += w;
	}
	data_bytes = (data_bytes + 7u) & ~7u;
	const uint32_t validity_bytes =
		static_cast<uint32_t>(((col_types.size() + 63u) / 64u) * 8u);
	return std::max<uint32_t>(8u, data_bytes + validity_bytes);
}

bool
ExprIsDeterministicForLateFetch(const Expression *root) noexcept
{
	if (root == nullptr) {
		return false;
	}
	switch (root->type) {
		case ExpressionType::BOUND_COLUMN_REF:
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return true;
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(root);
			if (fn->winref != 0 || fn->filter_expr != nullptr ||
			    !fn->bound_fn.properties.deterministic) {
				return false;
			}
			for (const auto &ch : fn->children) {
				if (!ExprIsDeterministicForLateFetch(ch.get())) {
					return false;
				}
			}
			return true;
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cs = static_cast<const BoundCastExpression *>(root);
			if (!cs->bound_fn.properties.deterministic) {
				return false;
			}
			return ExprIsDeterministicForLateFetch(cs->child.get());
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *cj = static_cast<const BoundConjunctionExpression *>(root);
			for (const auto &ch : cj->children) {
				if (!ExprIsDeterministicForLateFetch(ch.get())) {
					return false;
				}
			}
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *ce = static_cast<const BoundCaseExpression *>(root);
			for (const auto &ck : ce->case_checks) {
				if (!ExprIsDeterministicForLateFetch(ck.when_expr.get()) ||
				    !ExprIsDeterministicForLateFetch(ck.then_expr.get())) {
					return false;
				}
			}
			return ce->else_expr == nullptr || ExprIsDeterministicForLateFetch(ce->else_expr.get());
		}
		default:
			return false;
	}
}

std::unique_ptr<PhysicalOperator>
TryApplyLateMaterializationToTopN(std::unique_ptr<PhysicalTopN> topn, size_t &next_synth_ti)
{
	const uint64_t keep_rows_u64 = topn->limit_count + topn->limit_offset;
	if (topn->orders.empty() || keep_rows_u64 == 0 || keep_rows_u64 > 4096 ||
	    topn->children.size() != 1 || topn->children[0] == nullptr) {
		return topn;
	}

	PhysicalProjection *opt_proj = nullptr;
	if (topn->children[0]->type == PhysicalOperatorType::PROJECTION) {
		auto *cand_proj = static_cast<PhysicalProjection *>(topn->children[0].get());
		if (!cand_proj->guards.is_onetime_gate &&
		    cand_proj->children.size() == 1 &&
		    cand_proj->children[0] != nullptr &&
		    !cand_proj->select_list.empty() &&
		    cand_proj->select_list.size() == cand_proj->outputs.size()) {
			bool all_det = true;
			for (const Expression *pe : cand_proj->select_list) {
				if (!ExprIsDeterministicForLateFetch(pe)) {
					all_det = false;
					break;
				}
			}
			if (all_det) {
				opt_proj = cand_proj;
			}
		}
	}

	std::vector<PhysicalFilter *> filter_chain;
	PhysicalOperator *cur = opt_proj != nullptr
		? opt_proj->children[0].get()
		: topn->children[0].get();
	while (cur != nullptr &&
	       cur->type == PhysicalOperatorType::FILTER &&
	       cur->children.size() == 1 &&
	       cur->children[0] != nullptr) {
		filter_chain.push_back(static_cast<PhysicalFilter *>(cur));
		cur = cur->children[0].get();
	}
	if (cur == nullptr || cur->type != PhysicalOperatorType::TABLE_SCAN) {
		return topn;
	}
	auto *scan = static_cast<PhysicalTableScan *>(cur);
	if (scan->emit_rowref ||
	    scan->access_path.IsIndexOrBitmap() ||
	    (scan->is_partitioned && scan->partitions.size() > 65534u)) {
		return topn;
	}

	/* Enumerate the scan's active projected columns (1:1 with scan->outputs). */
	std::vector<ProjectionIndex> scan_proj_cols = scan->projected_columns;
	if (scan_proj_cols.empty()) {
		for (size_t i = 0; i < scan->column_types.size(); ++i) {
			if (scan->column_types[i].logical_type.IsValid()) {
				scan_proj_cols.push_back(ProjectionIndex{i});
			}
		}
	}
	if (scan_proj_cols.empty() || scan_proj_cols.size() != scan->outputs.size()) {
		return topn;
	}

	auto find_scan_proj_pos = [&](const ColumnBinding &b) -> int32_t {
		if (b.table_index != scan->table_index) {
			return -1;
		}
		for (size_t i = 0; i < scan_proj_cols.size(); ++i) {
			if (scan_proj_cols[i].index == b.column_index.index) {
				return static_cast<int32_t>(i);
			}
		}
		return -1;
	};

	std::vector<uint8_t> col_needed_early(scan_proj_cols.size(), 0);
	std::vector<uint8_t> col_needed_by_output(scan_proj_cols.size(), opt_proj != nullptr ? 0 : 1);

	/* Mark columns referenced by intervening PhysicalFilter nodes as needed early. */
	for (const PhysicalFilter *flt : filter_chain) {
		std::vector<ColumnBinding> f_refs;
		for (const Expression *fe : flt->expressions) {
			CollectUniqueExpressionColumnRefs(fe, f_refs);
		}
		for (const auto &b : f_refs) {
			const int32_t pos = find_scan_proj_pos(b);
			if (pos < 0) {
				return topn;
			}
			col_needed_early[static_cast<size_t>(pos)] = 1;
		}
	}

	/* Note: scan->filters columns are deformed inside SEQ_SCAN regardless of
	 * output_schema, matching topn_pipeline_opt's slot_needed_early which only
	 * pinned columns referenced by mid-pipeline FILTER stages or sort keys. */

	if (opt_proj != nullptr) {
		for (const Expression *pe : opt_proj->select_list) {
			std::vector<ColumnBinding> p_refs;
			CollectUniqueExpressionColumnRefs(pe, p_refs);
			for (const auto &b : p_refs) {
				const int32_t pos = find_scan_proj_pos(b);
				if (pos < 0) {
					return topn;
				}
				col_needed_by_output[static_cast<size_t>(pos)] = 1;
			}
		}
	}

	struct PlannedOrderSpec {
		bool is_direct = false;
		ColumnBinding direct_binding{};
		core::LogicalType order_return_type = core::LogicalType::Invalid();
		const Expression *computed_expr = nullptr;
	};
	std::vector<PlannedOrderSpec> planned_orders;
	planned_orders.reserve(topn->orders.size());
	size_t n_computed_orders = 0;

	for (Expression *ord_expr : topn->orders) {
		const auto *ord_ref = dynamic_cast<const BoundColumnRefExpression *>(ord_expr);
		if (ord_ref == nullptr) {
			return topn;
		}
		if (opt_proj == nullptr) {
			const int32_t pos = find_scan_proj_pos(ord_ref->binding);
			if (pos < 0) {
				return topn;
			}
			col_needed_early[static_cast<size_t>(pos)] = 1;
			planned_orders.push_back(PlannedOrderSpec{
				true, ord_ref->binding, ord_ref->return_type, nullptr});
		} else {
			const Expression *src_expr = nullptr;
			for (size_t pi = 0; pi < opt_proj->outputs.size(); ++pi) {
				if (PhysicalBindingEquals(opt_proj->outputs[pi].binding, ord_ref->binding)) {
					src_expr = opt_proj->select_list[pi];
					break;
				}
			}
			const auto *direct_cr = (src_expr == nullptr)
				? ord_ref
				: dynamic_cast<const BoundColumnRefExpression *>(src_expr);
			if (direct_cr != nullptr) {
				const int32_t pos = find_scan_proj_pos(direct_cr->binding);
				if (pos < 0) {
					return topn;
				}
				col_needed_early[static_cast<size_t>(pos)] = 1;
				core::LogicalType eff_ord_lt = ord_ref->return_type;
				if (eff_ord_lt.collation_tag == 0 && direct_cr->return_type.collation_tag != 0) {
					eff_ord_lt.collation_tag = direct_cr->return_type.collation_tag;
				}
				planned_orders.push_back(PlannedOrderSpec{
					true, direct_cr->binding, eff_ord_lt, nullptr});
			} else {
				std::vector<ColumnBinding> s_refs;
				CollectUniqueExpressionColumnRefs(src_expr, s_refs);
				for (const auto &b : s_refs) {
					const int32_t pos = find_scan_proj_pos(b);
					if (pos < 0) {
						return topn;
					}
					col_needed_early[static_cast<size_t>(pos)] = 1;
				}
				planned_orders.push_back(PlannedOrderSpec{
					false, ColumnBinding{}, ord_ref->return_type, src_expr});
				++n_computed_orders;
			}
		}
	}

	std::vector<ProjectionIndex> eager_proj;
	std::vector<OutputColumn> eager_outputs;
	std::vector<ProjectionIndex> deferred_proj;
	std::vector<OutputColumn> deferred_outputs;
	uint32_t deferred_bytes = 0;
	bool has_deferred_varlena = false;

	for (size_t i = 0; i < scan_proj_cols.size(); ++i) {
		const size_t col_idx = scan_proj_cols[i].index;
		if (col_idx >= scan->column_types.size()) {
			return topn;
		}
		const core::LogicalType &lt = scan->column_types[col_idx].logical_type;
		if (col_needed_early[i] != 0) {
			eager_proj.push_back(scan_proj_cols[i]);
			eager_outputs.push_back(scan->outputs[i]);
		} else if (col_needed_by_output[i] != 0) {
			deferred_proj.push_back(scan_proj_cols[i]);
			deferred_outputs.push_back(scan->outputs[i]);
			if (lt.StoragePhysicalType() == core::PhysicalType::STRING ||
			    lt.id == core::LogicalTypeId::DECIMAL) {
				has_deferred_varlena = true;
				deferred_bytes += 24u;
			} else {
				deferred_bytes += EstimateTdcColumnByteWidth(lt);
			}
		}
	}

	if (deferred_proj.empty() || (!has_deferred_varlena && deferred_bytes < 16u)) {
		return topn;
	}

	/* Ensure DataChunk slot budget holds eager + scan filter extras + pre-sort + rowref + deferred. */
	std::vector<ColumnBinding> scan_filter_refs;
	for (const Expression *sf : scan->filters) {
		CollectUniqueExpressionColumnRefs(sf, scan_filter_refs);
	}
	size_t extra_scan_filter_cols = 0;
	for (const auto &b : scan_filter_refs) {
		if (b.table_index == scan->table_index) {
			bool in_eager = false;
			for (const auto &ep : eager_proj) {
				if (ep.index == b.column_index.index) {
					in_eager = true;
					break;
				}
			}
			if (!in_eager) {
				++extra_scan_filter_cols;
			}
		}
	}
	const size_t total_slots_needed =
		eager_proj.size() + extra_scan_filter_cols + n_computed_orders + 1u + deferred_proj.size() +
		(opt_proj != nullptr ? opt_proj->select_list.size() : 0u);
	if (total_slots_needed > core::kDataChunkMaxSlots) {
		return topn;
	}

	/* Check TopN fixed-buffer 8 MiB threshold on the narrowed TopN row layout. */
	std::vector<core::LogicalType> topn_col_types;
	topn_col_types.reserve(eager_outputs.size() + n_computed_orders + 1u);
	for (const auto &eo : eager_outputs) {
		topn_col_types.push_back(eo.logical_type);
	}
	for (const auto &po : planned_orders) {
		if (!po.is_direct && po.computed_expr != nullptr) {
			topn_col_types.push_back(po.computed_expr->return_type);
		}
	}
	topn_col_types.push_back(core::LogicalType::Bigint());
	const uint64_t narrowed_fixed_bytes =
		keep_rows_u64 * static_cast<uint64_t>(EstimateTdcRowWidth(topn_col_types));
	if (narrowed_fixed_bytes > (8ULL * 1024ULL * 1024ULL)) {
		return topn;
	}

	/* Commit transformation:
	 *   [PROJECTION ->] HEAP_FETCH -> TOP_N -> [FILTER* ->] TABLE_SCAN(emit_rowref=true) */
	const std::vector<OutputColumn> orig_topn_outputs = topn->outputs;
	const TableIndex rowref_ti{next_synth_ti++};
	const ColumnBinding rowref_binding{rowref_ti, ProjectionIndex{0}};

	scan->projected_columns = eager_proj;
	scan->outputs = eager_outputs;
	scan->emit_rowref = true;
	scan->rowref_binding = rowref_binding;
	scan->outputs.push_back(OutputColumn{
		rowref_binding, scan->table_name, "__yaap_rowref", core::LogicalType::Bigint()});

	for (auto it = filter_chain.rbegin(); it != filter_chain.rend(); ++it) {
		CopyPhysicalOutputs(**it, *(*it)->children[0]);
	}

	std::unique_ptr<PhysicalProjection> peeled_proj;
	if (opt_proj != nullptr) {
		std::unique_ptr<PhysicalOperator> below_proj = std::move(opt_proj->children[0]);
		peeled_proj.reset(static_cast<PhysicalProjection *>(topn->children[0].release()));
		topn->children[0] = std::move(below_proj);

		TableIndex pre_ti{0};
		bool has_pre_ti = false;
		topn->orders.clear();
		for (const auto &po : planned_orders) {
			if (po.is_direct) {
				topn->orders.push_back(topn->OwnExpression(
					std::make_unique<BoundColumnRefExpression>(
						po.direct_binding, scan->table_name, "ord", po.order_return_type)));
			} else {
				if (!has_pre_ti) {
					pre_ti = TableIndex{next_synth_ti++};
					has_pre_ti = true;
				}
				const ColumnBinding pre_b{pre_ti, ProjectionIndex{topn->pre_projections.size()}};
				Expression *owned_pre = topn->OwnExpression(po.computed_expr->Copy());
				topn->pre_projections.push_back(PhysicalPreProjection{
					pre_b, owned_pre, owned_pre->return_type});
				topn->orders.push_back(topn->OwnExpression(
					std::make_unique<BoundColumnRefExpression>(
						pre_b, "topn_pre", "ord", po.order_return_type)));
			}
		}
	}

	CopyPhysicalOutputs(*topn, *topn->children[0]);

	const size_t topn_est = topn->estimated_cardinality;
	auto heap_fetch = std::make_unique<PhysicalHeapFetch>(
		scan->table_index,
		scan->relid,
		scan->table_name,
		rowref_binding,
		scan->column_types,
		std::move(deferred_proj),
		topn_est);
	heap_fetch->is_partitioned = scan->is_partitioned;
	heap_fetch->partitions = scan->partitions;
	if (peeled_proj != nullptr) {
		heap_fetch->outputs = eager_outputs;
		heap_fetch->outputs.insert(
			heap_fetch->outputs.end(), deferred_outputs.begin(), deferred_outputs.end());
	} else {
		heap_fetch->outputs = orig_topn_outputs;
	}
	heap_fetch->children.push_back(std::move(topn));

	if (peeled_proj != nullptr) {
		peeled_proj->estimated_cardinality = topn_est;
		peeled_proj->children.clear();
		peeled_proj->children.push_back(std::move(heap_fetch));
		return peeled_proj;
	}
	return heap_fetch;
}

std::unique_ptr<PhysicalOperator>
TrySelectLimitOrderPhysicalOp(std::unique_ptr<PhysicalOperator> limit_node, size_t &next_synth_ti)
{
	auto &limit = static_cast<PhysicalLimit &>(*limit_node);
	if (limit.children.size() != 1 ||
	    limit.children[0] == nullptr ||
	    limit.children[0]->type != PhysicalOperatorType::ORDER_BY) {
		return limit_node;
	}

	auto &order = static_cast<PhysicalOrderBy &>(*limit.children[0]);
	if (order.children.size() != 1 || order.children[0] == nullptr || order.has_limit_clause) {
		return limit_node;
	}

	const bool has_param =
		core::IsLimitRuntimeParamExpr(limit.limit_count) ||
		core::IsLimitRuntimeParamExpr(limit.limit_offset);

	bool static_count_known = false;
	bool static_has_limit = false;
	uint64_t static_count = 0;
	if (!has_param) {
		if (core::IsNullLimitConstantExpr(limit.limit_count)) {
			static_count_known = true;
			static_has_limit = false;
		} else if (core::TryParseLimitConstantUInt64(limit.limit_count, static_count)) {
			static_count_known = true;
			static_has_limit = true;
		}
	}

	bool static_offset_known = false;
	uint64_t static_offset = 0;
	if (!has_param) {
		if (core::IsNullLimitConstantExpr(limit.limit_offset)) {
			static_offset_known = true;
			static_offset = 0;
		} else if (core::TryParseLimitConstantUInt64(limit.limit_offset, static_offset)) {
			static_offset_known = true;
		}
	}

	/* Static LIMIT 0: elide ORDER_BY completely and keep streaming LIMIT 0.
	 * Clear with_ties because 0 rows cannot have ties once ORDER_BY is elided. */
	if (static_count_known && static_offset_known && static_has_limit && static_count == 0) {
		limit.with_ties = false;
		limit.children[0] = std::move(order.children[0]);
		return limit_node;
	}

	if (static_count_known && static_offset_known && static_has_limit && static_count > 0) {
		const uint64_t keep_rows_u64 = (static_offset <= UINT64_MAX - static_count)
			? (static_count + static_offset)
			: UINT64_MAX;
		if (keep_rows_u64 <= 65536u) {
			std::vector<core::LogicalType> child_col_types;
			child_col_types.reserve(order.children[0]->outputs.size());
			for (const auto &oc : order.children[0]->outputs) {
				child_col_types.push_back(oc.logical_type);
			}
			const uint64_t full_fixed_bytes =
				keep_rows_u64 * static_cast<uint64_t>(EstimateTdcRowWidth(child_col_types));

			/* Even if the wide pre-late-fetch row exceeds 8 MiB, late materialization
			 * (keep_rows <= 4096) may narrow TopN below 8 MiB. Try TopN + late fetch
			 * whenever keep_rows <= 4096 or full_fixed_bytes <= 8 MiB. */
			if (full_fixed_bytes <= (8ULL * 1024ULL * 1024ULL) || keep_rows_u64 <= 4096u) {
				auto topn = std::make_unique<PhysicalTopN>(
					static_count,
					static_offset,
					limit.with_ties,
					order.orders,
					order.ascending,
					order.nulls_first,
					limit.estimated_cardinality);
				topn->outputs = order.outputs;
				topn->expression_storage = std::move(order.expression_storage);
				topn->children.push_back(std::move(order.children[0]));

				std::unique_ptr<PhysicalOperator> result =
					TryApplyLateMaterializationToTopN(std::move(topn), next_synth_ti);
				if (result->type != PhysicalOperatorType::TOP_N ||
				    full_fixed_bytes <= (8ULL * 1024ULL * 1024ULL)) {
					return result;
				}
				/* Wide non-late-materialized row exceeded 8 MiB: restore ORDER_BY below. */
				auto *unwrapped_topn = static_cast<PhysicalTopN *>(result.get());
				order.orders = std::move(unwrapped_topn->orders);
				order.ascending = std::move(unwrapped_topn->ascending);
				order.nulls_first = std::move(unwrapped_topn->nulls_first);
				order.outputs = std::move(unwrapped_topn->outputs);
				order.expression_storage = std::move(unwrapped_topn->expression_storage);
				order.children.clear();
				order.children.push_back(std::move(unwrapped_topn->children[0]));
			}
		}
	}

	/* Bounded / parameterized / >64K-row ORDER_BY: fold limit spec onto PhysicalOrderBy. */
	std::unique_ptr<PhysicalOperator> order_ptr = std::move(limit.children[0]);
	auto *ord = static_cast<PhysicalOrderBy *>(order_ptr.get());
	ord->has_limit_clause = true;
	ord->limit_count = limit.limit_count;
	ord->limit_offset = limit.limit_offset;
	ord->with_ties = limit.with_ties;
	ord->estimated_cardinality = limit.estimated_cardinality;
	for (auto &owned : limit.expression_storage) {
		ord->expression_storage.push_back(std::move(owned));
	}
	return order_ptr;
}

void
SelectPhysicalOperatorsNode(std::unique_ptr<PhysicalOperator> &node, size_t &next_synth_ti)
{
	if (node == nullptr) {
		return;
	}
	for (auto &ch : node->children) {
		SelectPhysicalOperatorsNode(ch, next_synth_ti);
	}

	switch (node->type) {
		case PhysicalOperatorType::CROSS_PRODUCT: {
			auto &cp = static_cast<PhysicalCrossProduct &>(*node);
			if (cp.children.size() == 2 && cp.children[0] != nullptr && cp.children[1] != nullptr) {
				cp.build_left = ChooseCrossProductBuildLeft(*cp.children[0], *cp.children[1]);
			}
			break;
		}
		case PhysicalOperatorType::WINDOW: {
			auto &win = static_cast<PhysicalWindow &>(*node);
			win.exec_mode = ChoosePhysicalWindowExecMode(win);
			break;
		}
		case PhysicalOperatorType::HASH_GROUP_BY: {
			auto &agg = static_cast<PhysicalHashAggregate &>(*node);
			SelectHashAggregateStrategy(agg);
			break;
		}
		case PhysicalOperatorType::HASH_JOIN: {
			node = TryConvertHashJoinToRangeJoin(std::move(node));
			break;
		}
		case PhysicalOperatorType::LIMIT: {
			node = TrySelectLimitOrderPhysicalOp(std::move(node), next_synth_ti);
			break;
		}
		default:
			break;
	}
}

}  // namespace

static bool
PhysicalSubtreeContainsDelimScan(const PhysicalOperator *op) noexcept
{
	if (op == nullptr) {
		return false;
	}
	if (op->type == PhysicalOperatorType::DELIM_SCAN) {
		return true;
	}
	for (const auto &ch : op->children) {
		if (PhysicalSubtreeContainsDelimScan(ch.get())) {
			return true;
		}
	}
	return false;
}

bool
ChooseCrossProductBuildLeft(const PhysicalOperator &left, const PhysicalOperator &right) noexcept
{
	const bool left_is_gate =
		IsPhysicalExplicitOnetimeGate(left) || IsPhysicalDummyGateSubtree(&left) ||
		(left.estimated_cardinality <= 1 &&
		 PhysicalSubtreeContainsDelimScan(&left) &&
		 !PhysicalSubtreeContainsDelimScan(&right));
	const bool right_is_gate =
		IsPhysicalExplicitOnetimeGate(right) || IsPhysicalDummyGateSubtree(&right) ||
		(right.estimated_cardinality <= 1 &&
		 PhysicalSubtreeContainsDelimScan(&right) &&
		 !PhysicalSubtreeContainsDelimScan(&left));
	if (right_is_gate && !left_is_gate) {
		return false;
	}
	if (left_is_gate && !right_is_gate) {
		return true;
	}
	return left.estimated_cardinality <= right.estimated_cardinality;
}

void
SelectPhysicalOperators(std::unique_ptr<PhysicalOperator> &root)
{
	if (root == nullptr) {
		return;
	}
	size_t max_ti = 0;
	CollectMaxPhysicalTableIndex(*root, max_ti);
	size_t next_synth_ti = max_ti + 1000u;
	SelectPhysicalOperatorsNode(root, next_synth_ti);
}

}  // namespace yaap
