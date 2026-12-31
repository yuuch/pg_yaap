#include "optimizer/physical/physical_operator_selection.hpp"

#include "expression/expr_compiler.hpp"
#include "functions/aggregate_function.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/physical/physical_plan_normalizer.hpp"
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

constexpr size_t kMaxPlannedJoinRuntimeFilters = 4;
constexpr size_t kMaxPlannedScanRuntimeFilters = 4;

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

bool
SameEquiJoinKeyStorage(const core::LogicalType &a, const core::LogicalType &b) noexcept
{
	if (!a.IsValid() || !b.IsValid()) {
		return false;
	}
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
}

bool
OutputBindingsExactMatch(const std::vector<OutputColumn> &lhs,
                         const std::vector<OutputColumn> &rhs) noexcept
{
	if (lhs.size() != rhs.size()) {
		return false;
	}
	for (size_t i = 0; i < lhs.size(); ++i) {
		if (!PhysicalBindingEquals(lhs[i].binding, rhs[i].binding)) {
			return false;
		}
	}
	return true;
}

struct PhysicalEquiJoinKeyPair {
	ColumnBinding left_binding{};
	core::LogicalType left_type = core::LogicalType::Invalid();
	ColumnBinding right_binding{};
	core::LogicalType right_type = core::LogicalType::Invalid();
};

void
ExtractPhysicalHashJoinEquiKeys(const PhysicalHashJoin &join,
                                std::vector<PhysicalEquiJoinKeyPair> &out_pairs)
{
	out_pairs.clear();
	if (join.children.size() != 2 || join.children[0] == nullptr || join.children[1] == nullptr) {
		return;
	}

	auto resolve_side_col = [](const BoundColumnRefExpression *cr,
	                           const std::vector<OutputColumn> &outputs,
	                           const std::vector<PhysicalPreProjection> &key_projs,
	                           core::LogicalType &out_lt) -> bool {
		if (cr == nullptr) {
			return false;
		}
		for (const auto &oc : outputs) {
			if (PhysicalBindingEquals(oc.binding, cr->binding)) {
				out_lt = oc.logical_type.IsValid() ? oc.logical_type : cr->return_type;
				return out_lt.IsValid();
			}
		}
		for (const auto &kp : key_projs) {
			if (PhysicalBindingEquals(kp.binding, cr->binding)) {
				out_lt = kp.logical_type.IsValid()
					? kp.logical_type
					: (kp.expr != nullptr && kp.expr->return_type.IsValid()
						? kp.expr->return_type
						: cr->return_type);
				return out_lt.IsValid();
			}
		}
		return false;
	};

	auto append_unique_pair = [&](const ColumnBinding &lb,
	                              const core::LogicalType &lt,
	                              const ColumnBinding &rb,
	                              const core::LogicalType &rt) {
		for (const auto &existing : out_pairs) {
			if (PhysicalBindingEquals(existing.left_binding, lb) &&
			    PhysicalBindingEquals(existing.right_binding, rb)) {
				return;
			}
		}
		out_pairs.push_back(PhysicalEquiJoinKeyPair{lb, lt, rb, rt});
	};

	auto visit = [&](auto &self, const Expression *expr) -> void {
		if (expr == nullptr) {
			return;
		}
		if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			if (conj->conjunction_kind == ConjunctionKind::AND) {
				for (const auto &ch : conj->children) {
					self(self, ch.get());
				}
			}
			return;
		}
		if (expr->type != ExpressionType::BOUND_FUNCTION) {
			return;
		}
		const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
		if (fn->function_name != "=" || fn->children.size() != 2 ||
			(fn->bound_fn.IsValid() && !fn->bound_fn.IsNative())) {
			return;
		}
		const auto *lhs = dynamic_cast<const BoundColumnRefExpression *>(fn->children[0].get());
		const auto *rhs = dynamic_cast<const BoundColumnRefExpression *>(fn->children[1].get());
		if (lhs == nullptr || rhs == nullptr) {
			return;
		}

		core::LogicalType lhs_l_lt{};
		core::LogicalType lhs_r_lt{};
		core::LogicalType rhs_l_lt{};
		core::LogicalType rhs_r_lt{};
		const bool lhs_in_l = resolve_side_col(
			lhs, join.children[0]->outputs, join.left_key_projections, lhs_l_lt);
		const bool lhs_in_r = resolve_side_col(
			lhs, join.children[1]->outputs, join.right_key_projections, lhs_r_lt);
		const bool rhs_in_l = resolve_side_col(
			rhs, join.children[0]->outputs, join.left_key_projections, rhs_l_lt);
		const bool rhs_in_r = resolve_side_col(
			rhs, join.children[1]->outputs, join.right_key_projections, rhs_r_lt);

		if (lhs_in_l && rhs_in_r && SameEquiJoinKeyStorage(lhs_l_lt, rhs_r_lt)) {
			append_unique_pair(lhs->binding, lhs_l_lt, rhs->binding, rhs_r_lt);
		} else if (lhs_in_r && rhs_in_l && SameEquiJoinKeyStorage(rhs_l_lt, lhs_r_lt)) {
			append_unique_pair(rhs->binding, rhs_l_lt, lhs->binding, lhs_r_lt);
		}
	};

	for (const Expression *cond : join.conditions) {
		visit(visit, cond);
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

	/* Keep in sync with ExecStreamingWindow::ComputeNeedsPeerBuffer() in
	 * src/executor/operators/sort_window/exec_streaming_window.cpp: any RANGE
	 * running agg that needs peer-group buffering cannot be mixed with
	 * row-specific streaming functions (LAG / ROWS-mode aggs) in one operator. */
	bool has_range_peer_agg = false;
	bool has_row_specific_func = false;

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
				has_row_specific_func = true;
				break;
			}
			case WindowFunctionKind::MIN:
			case WindowFunctionKind::MAX: {
				if (we.args.size() != 1 || we.args[0] == nullptr ||
				    we.frame_start != WindowFrameBound::UNBOUNDED_PRECEDING ||
				    we.frame_end != WindowFrameBound::CURRENT_ROW) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				core::LogicalType eff_arg_lt = we.args[0]->return_type;
				if (const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(we.args[0])) {
					core::LogicalType col_lt = core::LogicalType::Invalid();
					if (ResolveBindingLogicalType(cr->binding, child_outputs, window.pre_projections, col_lt)) {
						eff_arg_lt = col_lt;
					}
				}
				if (we.frame_mode == WindowFrameMode::ROWS) {
					has_row_specific_func = true;
				} else if (we.frame_mode == WindowFrameMode::RANGE) {
					if (eff_arg_lt.IsFloatingPoint() ||
					    we.filter_expr != nullptr ||
					    !arg_matches_order_key(we.args[0])) {
						has_range_peer_agg = true;
					}
				} else {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				break;
			}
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
				if (we.frame_start != WindowFrameBound::UNBOUNDED_PRECEDING ||
				    we.frame_end != WindowFrameBound::CURRENT_ROW) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				if (we.frame_mode == WindowFrameMode::ROWS) {
					has_row_specific_func = true;
				} else if (we.frame_mode == WindowFrameMode::RANGE) {
					has_range_peer_agg = true;
				} else {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				break;
			}
			case WindowFunctionKind::COUNT:
			case WindowFunctionKind::COUNT_STAR:
				if (we.frame_start != WindowFrameBound::UNBOUNDED_PRECEDING ||
				    we.frame_end != WindowFrameBound::CURRENT_ROW) {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				if (we.frame_mode == WindowFrameMode::ROWS) {
					has_row_specific_func = true;
				} else if (we.frame_mode == WindowFrameMode::RANGE) {
					has_range_peer_agg = true;
				} else {
					return PhysicalWindowExecMode::PARTITIONED;
				}
				break;
			default:
				return PhysicalWindowExecMode::PARTITIONED;
		}
	}
	if (has_range_peer_agg && has_row_specific_func) {
		return PhysicalWindowExecMode::PARTITIONED;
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
	if (join.join_type != JoinType::INNER ||
	    join.dependent ||
	    join.null_keys_match ||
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

	const bool swap_sides = join.BuildLeft();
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

	/* Do not convert to RANGE_JOIN if any usable equi-join key exists. */
	for (Expression *e : flat_conds) {
		if (e == nullptr || e->type != ExpressionType::BOUND_FUNCTION) {
			continue;
		}
		const auto *fn = static_cast<const BoundFunctionExpression *>(e);
		if (fn->function_name != "=" || fn->children.size() != 2 ||
		    (fn->bound_fn.IsValid() && !fn->bound_fn.IsNative())) {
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
		    SameEquiJoinKeyStorage(l_lt, r_lt)) {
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
			    (!fn->bound_fn.IsValid() || fn->bound_fn.IsStandardOrderComparison()) &&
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
		swap_sides,
		std::move(range_preds),
		std::move(residuals),
		join.estimated_cardinality);
	rj->delim_join = join.delim_join;
	rj->delim_index = join.delim_index;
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
	if (order.children.size() != 1 || order.children[0] == nullptr || order.HasLimitClause()) {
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
	ord->limit_mode = limit.with_ties
		? PhysicalOrderLimitMode::WITH_TIES
		: PhysicalOrderLimitMode::EXACT;
	ord->limit_count = limit.limit_count;
	ord->limit_offset = limit.limit_offset;
	ord->estimated_cardinality = limit.estimated_cardinality;
	for (auto &owned : limit.expression_storage) {
		ord->expression_storage.push_back(std::move(owned));
	}
	return order_ptr;
}

void
ResetPhysicalDynamicFilters(PhysicalOperator &op) noexcept
{
	switch (op.type) {
		case PhysicalOperatorType::TABLE_SCAN: {
			auto &scan = static_cast<PhysicalTableScan &>(op);
			scan.runtime_filters.clear();
			scan.has_topn_dynamic_filter = false;
			break;
		}
		case PhysicalOperatorType::HASH_JOIN:
			static_cast<PhysicalHashJoin &>(op).runtime_filters.clear();
			break;
		case PhysicalOperatorType::TOP_N:
			static_cast<PhysicalTopN &>(op).dynamic_filter = PhysicalTopNDynamicFilterSpec{};
			break;
		case PhysicalOperatorType::HASH_GROUP_BY:
			static_cast<PhysicalHashAggregate &>(op).has_topn_prefix_pruning = false;
			break;
		default:
			break;
	}
	for (auto &ch : op.children) {
		if (ch != nullptr) {
			ResetPhysicalDynamicFilters(*ch);
		}
	}
}

bool
IsRuntimeFilterSupportedKeyType(const core::LogicalType &lt) noexcept
{
	if (!lt.IsValid() ||
	    lt.id == core::LogicalTypeId::DECIMAL ||
	    lt.id == core::LogicalTypeId::VARNUMERIC ||
	    lt.IsSingleByteChar()) {
		return false;
	}
	const core::PhysicalType phys = lt.StoragePhysicalType();
	return phys == core::PhysicalType::INT8 ||
	       phys == core::PhysicalType::INT16 ||
	       phys == core::PhysicalType::INT32 ||
	       phys == core::PhysicalType::UINT32 ||
	       phys == core::PhysicalType::INT64;
}

bool
IsTopNDynamicFilterSupportedType(const core::LogicalType &lt,
                                 core::PhysicalType &out_bank) noexcept
{
	if (!lt.IsValid() ||
	    lt.id == core::LogicalTypeId::DECIMAL ||
	    lt.id == core::LogicalTypeId::VARNUMERIC ||
	    lt.IsSingleByteChar()) {
		return false;
	}
	out_bank = core::CanonicalBankType(lt.StoragePhysicalType());
	return out_bank == core::PhysicalType::INT8 ||
	       out_bank == core::PhysicalType::INT16 ||
	       out_bank == core::PhysicalType::INT32 ||
	       out_bank == core::PhysicalType::UINT32 ||
	       out_bank == core::PhysicalType::INT64 ||
	       out_bank == core::PhysicalType::FLOAT32 ||
	       out_bank == core::PhysicalType::FLOAT64;
}

PhysicalTableScan *
TraceBindingAlongProbeSpineToScan(PhysicalOperator *root,
                                  ColumnBinding key_ref,
                                  bool require_non_throwing_path,
                                  bool require_seq_scan_only,
                                  uint16_t &out_column_idx) noexcept
{
	PhysicalOperator *cur = root;
	while (cur != nullptr) {
		if (cur->type == PhysicalOperatorType::TABLE_SCAN) {
			auto *scan = static_cast<PhysicalTableScan *>(cur);
			if (require_seq_scan_only) {
				if (scan->access_path.method != TableAccessMethod::SEQ_SCAN) {
					return nullptr;
				}
			} else if (scan->access_path.method == TableAccessMethod::INDEX_ONLY_SCAN) {
				return nullptr;
			}
			if (require_non_throwing_path) {
				for (const Expression *fe : scan->filters) {
					if (!core::IsGuaranteedNonThrowingExpr(fe, true, false)) {
						return nullptr;
					}
				}
			}
			if (key_ref.table_index == scan->table_index && key_ref.IsValid() &&
			    key_ref.column_index.index < scan->column_types.size()) {
				out_column_idx = static_cast<uint16_t>(key_ref.column_index.index);
				return scan;
			}
			return nullptr;
		}
		if (cur->type == PhysicalOperatorType::FILTER && cur->children.size() == 1) {
			if (require_non_throwing_path) {
				for (const Expression *fe : static_cast<PhysicalFilter *>(cur)->expressions) {
					if (!core::IsGuaranteedNonThrowingExpr(fe, true, false)) {
						return nullptr;
					}
				}
			}
			cur = cur->children[0].get();
			continue;
		}
		if (cur->type == PhysicalOperatorType::PROJECTION && cur->children.size() == 1) {
			auto *proj = static_cast<PhysicalProjection *>(cur);
			if (require_non_throwing_path) {
				for (const Expression *pe : proj->select_list) {
					if (!core::IsGuaranteedNonThrowingExpr(pe, true, false)) {
						return nullptr;
					}
				}
			}
			bool remapped = false;
			for (size_t pi = 0; pi < proj->outputs.size() && pi < proj->select_list.size(); ++pi) {
				if (PhysicalBindingEquals(proj->outputs[pi].binding, key_ref)) {
					const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(proj->select_list[pi]);
					if (cr == nullptr) {
						return nullptr;
					}
					key_ref = cr->binding;
					remapped = true;
					break;
				}
			}
			if (key_ref.table_index == proj->table_index && !remapped) {
				return nullptr;
			}
			cur = proj->children[0].get();
			continue;
		}
		if (cur->type == PhysicalOperatorType::HASH_JOIN && cur->children.size() == 2) {
			auto *hj = static_cast<PhysicalHashJoin *>(cur);
			if (hj->exec_mode != PhysicalHashJoinExecMode::INNER &&
			    hj->exec_mode != PhysicalHashJoinExecMode::SEMI) {
				return nullptr;
			}
			if (require_non_throwing_path) {
				for (const Expression *ce : hj->conditions) {
					if (!core::IsGuaranteedNonThrowingExpr(ce, true, false)) {
						return nullptr;
					}
				}
				for (const auto &kp : hj->left_key_projections) {
					if (!core::IsGuaranteedNonThrowingExpr(kp.expr, true, false)) {
						return nullptr;
					}
				}
				for (const auto &kp : hj->right_key_projections) {
					if (!core::IsGuaranteedNonThrowingExpr(kp.expr, true, false)) {
						return nullptr;
					}
				}
			}
			cur = hj->BuildLeft() ? hj->children[1].get() : hj->children[0].get();
			continue;
		}
		if (cur->type == PhysicalOperatorType::RANGE_JOIN && cur->children.size() == 2) {
			if (require_non_throwing_path) {
				/* Runtime filter pushdown only traverses probe mid-ops allowed on the
				 * same probe pipeline (FILTER, PROJECTION, CROSS_PRODUCT, INNER/SEMI HASH_JOIN). */
				return nullptr;
			}
			auto *rj = static_cast<PhysicalRangeJoin *>(cur);
			cur = rj->build_left ? rj->children[1].get() : rj->children[0].get();
			continue;
		}
		if (cur->type == PhysicalOperatorType::CROSS_PRODUCT && cur->children.size() == 2) {
			auto *cp = static_cast<PhysicalCrossProduct *>(cur);
			cur = cp->build_left ? cp->children[1].get() : cp->children[0].get();
			continue;
		}
		return nullptr;
	}
	return nullptr;
}

void
PlanHashJoinRuntimeFilters(PhysicalHashJoin &join, uint16_t &next_rf_id)
{
	join.runtime_filters.clear();
	if (join.children.size() != 2 || join.children[0] == nullptr || join.children[1] == nullptr) {
		return;
	}
	const bool rf_safe_mode =
		!join.null_keys_match &&
		(join.exec_mode == PhysicalHashJoinExecMode::INNER ||
		 join.exec_mode == PhysicalHashJoinExecMode::RIGHT ||
		 join.exec_mode == PhysicalHashJoinExecMode::SEMI ||
		 join.exec_mode == PhysicalHashJoinExecMode::BUILD_SEMI ||
		 join.exec_mode == PhysicalHashJoinExecMode::BUILD_ANTI);
	if (!rf_safe_mode) {
		return;
	}

	std::vector<PhysicalEquiJoinKeyPair> equi_pairs;
	ExtractPhysicalHashJoinEquiKeys(join, equi_pairs);
	if (equi_pairs.empty()) {
		return;
	}

	const bool swap_sides = join.BuildLeft();
	PhysicalOperator *probe_root = swap_sides ? join.children[1].get() : join.children[0].get();
	const uint64_t build_est_rows = static_cast<uint64_t>(
		swap_sides ? join.children[0]->estimated_cardinality : join.children[1]->estimated_cardinality);

	for (const auto &pair : equi_pairs) {
		if (join.runtime_filters.size() >= kMaxPlannedJoinRuntimeFilters) {
			break;
		}
		const ColumnBinding &probe_key = swap_sides ? pair.right_binding : pair.left_binding;
		const core::LogicalType &probe_lt = swap_sides ? pair.right_type : pair.left_type;
		const ColumnBinding &build_key = swap_sides ? pair.left_binding : pair.right_binding;
		const core::LogicalType &build_lt = swap_sides ? pair.left_type : pair.right_type;
		if (!IsRuntimeFilterSupportedKeyType(probe_lt) ||
		    !IsRuntimeFilterSupportedKeyType(build_lt) ||
		    probe_lt.StoragePhysicalType() != build_lt.StoragePhysicalType()) {
			continue;
		}

		uint16_t col_idx = 0;
		PhysicalTableScan *target_scan = TraceBindingAlongProbeSpineToScan(
			probe_root,
			probe_key,
			/*require_non_throwing_path=*/true,
			/*require_seq_scan_only=*/false,
			col_idx);
		if (target_scan == nullptr ||
		    target_scan->runtime_filters.size() >= kMaxPlannedScanRuntimeFilters) {
			continue;
		}

		const uint16_t rf_plan_id = next_rf_id++;
		const core::PhysicalType phys = probe_lt.StoragePhysicalType();
		target_scan->runtime_filters.push_back(PhysicalScanRuntimeFilter{
			rf_plan_id,
			col_idx,
			phys});
		join.runtime_filters.push_back(PhysicalJoinRuntimeFilter{
			rf_plan_id,
			probe_key,
			build_key,
			target_scan->relid,
			static_cast<uint16_t>(col_idx + 1u),
			phys,
			build_est_rows});
	}
}

void
PlanTopNDynamicFilter(PhysicalTopN &topn)
{
	topn.dynamic_filter = PhysicalTopNDynamicFilterSpec{};
	if (topn.children.size() != 1 || topn.children[0] == nullptr || topn.orders.empty()) {
		return;
	}
	const auto *lead_ref = dynamic_cast<const BoundColumnRefExpression *>(topn.orders[0]);
	if (lead_ref == nullptr) {
		return;
	}
	for (const auto &pp : topn.pre_projections) {
		if (PhysicalBindingEquals(pp.binding, lead_ref->binding)) {
			return;
		}
	}
	core::LogicalType lead_lt = core::LogicalType::Invalid();
	if (!ResolveBindingLogicalType(
			lead_ref->binding, topn.children[0]->outputs, topn.pre_projections, lead_lt)) {
		lead_lt = lead_ref->return_type;
	}
	core::PhysicalType lead_bank = core::PhysicalType::INVALID;
	if (!IsTopNDynamicFilterSupportedType(lead_lt, lead_bank)) {
		return;
	}

	/* 1. Same-pipeline TopN -> SEQ_SCAN dynamic bound pushdown. */
	uint16_t scan_col_idx = 0;
	if (PhysicalTableScan *scan = TraceBindingAlongProbeSpineToScan(
			topn.children[0].get(),
			lead_ref->binding,
			/*require_non_throwing_path=*/true,
			/*require_seq_scan_only=*/true,
			scan_col_idx)) {
		topn.dynamic_filter.kind = PhysicalTopNDynamicFilterKind::SCAN_BOUND;
		topn.dynamic_filter.target_scan_relid = scan->relid;
		topn.dynamic_filter.target_scan_attno = static_cast<uint16_t>(scan_col_idx + 1u);
		topn.dynamic_filter.lead_bank = lead_bank;
		scan->has_topn_dynamic_filter = true;
		return;
	}

	/* 2. TopN -> [PROJECTION*] -> HASH_GROUP_BY prefix pruning (+ optional SEQ_SCAN bound). */
	if (topn.with_ties ||
	    topn.limit_offset > UINT64_MAX - topn.limit_count ||
	    (topn.limit_count + topn.limit_offset) > 4096u) {
		return;
	}

	PhysicalOperator *cur = topn.children[0].get();
	ColumnBinding key_ref = lead_ref->binding;
	while (cur != nullptr &&
	       cur->type == PhysicalOperatorType::PROJECTION &&
	       cur->children.size() == 1) {
		auto *proj = static_cast<PhysicalProjection *>(cur);
		for (const Expression *pe : proj->select_list) {
			if (!core::IsGuaranteedNonThrowingExpr(pe, true, false)) {
				return;
			}
		}
		bool remapped = false;
		for (size_t pi = 0; pi < proj->outputs.size() && pi < proj->select_list.size(); ++pi) {
			if (PhysicalBindingEquals(proj->outputs[pi].binding, key_ref)) {
				const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(proj->select_list[pi]);
				if (cr == nullptr) {
					return;
				}
				key_ref = cr->binding;
				remapped = true;
				break;
			}
		}
		if (key_ref.table_index == proj->table_index && !remapped) {
			return;
		}
		cur = proj->children[0].get();
	}
	if (cur == nullptr || cur->type != PhysicalOperatorType::HASH_GROUP_BY) {
		return;
	}
	auto *agg = static_cast<PhysicalHashAggregate *>(cur);
	if (agg->exec_strategy == PhysicalHashAggStrategy::PERFECT_HASH ||
	    key_ref.table_index != agg->group_index ||
	    key_ref.column_index.index >= agg->groups.size()) {
		return;
	}
	for (const Expression *ge : agg->groups) {
		if (!core::IsGuaranteedNonThrowingExpr(ge, true, false)) {
			return;
		}
	}
	for (const auto &pp : agg->pre_projections) {
		if (!core::IsGuaranteedNonThrowingExpr(pp.expr, true, false)) {
			return;
		}
	}
	for (const Expression *ae : agg->expressions) {
		if (!core::IsGuaranteedNonThrowingExpr(ae, true, false)) {
			return;
		}
		const auto *ba = dynamic_cast<const BoundAggregateExpression *>(ae);
		if (ba != nullptr && ba->is_distinct) {
			return;
		}
	}

	const uint16_t group_col_idx = static_cast<uint16_t>(key_ref.column_index.index);
	topn.dynamic_filter.kind = PhysicalTopNDynamicFilterKind::HASH_AGG_PREFIX;
	topn.dynamic_filter.target_group_col_idx = group_col_idx;
	topn.dynamic_filter.lead_bank = lead_bank;
	agg->has_topn_prefix_pruning = true;

	const auto *grp_cr = dynamic_cast<const BoundColumnRefExpression *>(agg->groups[group_col_idx]);
	if (grp_cr != nullptr && agg->pre_projections.empty() &&
	    agg->children.size() == 1 && agg->children[0] != nullptr) {
		uint16_t agg_scan_col_idx = 0;
		PhysicalTableScan *agg_scan = TraceBindingAlongProbeSpineToScan(
			agg->children[0].get(),
			grp_cr->binding,
			/*require_non_throwing_path=*/true,
			/*require_seq_scan_only=*/true,
			agg_scan_col_idx);
		if (agg_scan != nullptr && !agg_scan->has_topn_dynamic_filter) {
			topn.dynamic_filter.has_scan_pushdown = true;
			topn.dynamic_filter.target_scan_relid = agg_scan->relid;
			topn.dynamic_filter.target_scan_attno = static_cast<uint16_t>(agg_scan_col_idx + 1u);
			agg_scan->has_topn_dynamic_filter = true;
		}
	}
}

void
PlanPhysicalDynamicFiltersNode(PhysicalOperator &op, uint16_t &next_rf_id)
{
	for (auto &ch : op.children) {
		if (ch != nullptr) {
			PlanPhysicalDynamicFiltersNode(*ch, next_rf_id);
		}
	}
	if (op.type == PhysicalOperatorType::HASH_JOIN) {
		PlanHashJoinRuntimeFilters(static_cast<PhysicalHashJoin &>(op), next_rf_id);
	} else if (op.type == PhysicalOperatorType::TOP_N) {
		PlanTopNDynamicFilter(static_cast<PhysicalTopN &>(op));
	}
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
			if (node != nullptr && node->type == PhysicalOperatorType::HASH_JOIN) {
				FinalizePhysicalHashJoinExecMode(static_cast<PhysicalHashJoin &>(*node));
			}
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

void
FinalizePhysicalHashJoinExecMode(PhysicalHashJoin &join,
                                 bool has_right_output_hint,
                                 bool right_output_hint) noexcept
{
	if (join.join_type == JoinType::SINGLE || join.join_type == JoinType::MARK) {
		join.build_side = PhysicalJoinBuildSide::BUILD_RIGHT;
	}

	switch (join.join_type) {
		case JoinType::INNER:
			join.exec_mode = PhysicalHashJoinExecMode::INNER;
			return;

		case JoinType::LEFT:
			join.exec_mode = join.BuildLeft()
				? PhysicalHashJoinExecMode::RIGHT
				: PhysicalHashJoinExecMode::LEFT;
			return;

		case JoinType::RIGHT:
			join.exec_mode = join.BuildLeft()
				? PhysicalHashJoinExecMode::LEFT
				: PhysicalHashJoinExecMode::RIGHT;
			return;

		case JoinType::FULL:
			join.exec_mode = PhysicalHashJoinExecMode::FULL;
			return;

		case JoinType::SINGLE:
			join.exec_mode = PhysicalHashJoinExecMode::SINGLE;
			return;

		case JoinType::MARK: {
			bool mark_output_requested = false;
			if (join.mark_index.has_value()) {
				const ColumnBinding mark_ref{*join.mark_index, ProjectionIndex{0}};
				for (const auto &oc : join.outputs) {
					if (PhysicalBindingEquals(oc.binding, mark_ref)) {
						mark_output_requested = true;
						break;
					}
				}
			}
			join.exec_mode = (join.mark_inverted && !mark_output_requested)
				? PhysicalHashJoinExecMode::MARK_FILTER_NOT
				: PhysicalHashJoinExecMode::MARK;
			return;
		}

		case JoinType::SEMI:
		case JoinType::ANTI: {
			bool right_output = false;
			if (has_right_output_hint) {
				right_output = right_output_hint;
			} else {
				const bool prev_semi_mode =
					join.exec_mode == PhysicalHashJoinExecMode::SEMI ||
					join.exec_mode == PhysicalHashJoinExecMode::ANTI ||
					join.exec_mode == PhysicalHashJoinExecMode::BUILD_SEMI ||
					join.exec_mode == PhysicalHashJoinExecMode::BUILD_ANTI;
				if (prev_semi_mode) {
					right_output = (join.BuildLeft() != join.BuildOutput());
				}
				if (join.children.size() == 2 &&
				    join.children[0] != nullptr &&
				    join.children[1] != nullptr &&
				    !join.outputs.empty()) {
					const bool match_l = OutputBindingsExactMatch(join.outputs, join.children[0]->outputs);
					const bool match_r = OutputBindingsExactMatch(join.outputs, join.children[1]->outputs);
					if (!match_l && match_r) {
						right_output = true;
					} else if (match_l && !match_r) {
						right_output = false;
					}
				}
			}

			std::vector<PhysicalEquiJoinKeyPair> equi_keys;
			ExtractPhysicalHashJoinEquiKeys(join, equi_keys);
			if (equi_keys.empty()) {
				/* Zero-key semi/anti joins must emit from the probe side. */
				join.build_side = right_output
					? PhysicalJoinBuildSide::BUILD_LEFT
					: PhysicalJoinBuildSide::BUILD_RIGHT;
			}
			const bool output_on_build = (join.BuildLeft() != right_output);
			if (join.join_type == JoinType::SEMI) {
				join.exec_mode = output_on_build
					? PhysicalHashJoinExecMode::BUILD_SEMI
					: PhysicalHashJoinExecMode::SEMI;
			} else {
				join.exec_mode = output_on_build
					? PhysicalHashJoinExecMode::BUILD_ANTI
					: PhysicalHashJoinExecMode::ANTI;
			}
			return;
		}
	}
}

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

static bool
IsPhysicalProvablyAtMostOneRow(const PhysicalOperator *op) noexcept
{
	const PhysicalOperator *cur = op;
	while (cur != nullptr) {
		switch (cur->type) {
			case PhysicalOperatorType::DUMMY_SCAN:
				return true;
			case PhysicalOperatorType::HASH_GROUP_BY:
				return static_cast<const PhysicalHashAggregate *>(cur)->groups.empty();
			case PhysicalOperatorType::LIMIT: {
				const auto *lim = static_cast<const PhysicalLimit *>(cur);
				uint64_t cnt = 0;
				if (!lim->with_ties && core::TryParseLimitConstantUInt64(lim->limit_count, cnt) && cnt <= 1) {
					return true;
				}
				if (cur->children.size() != 1) {
					return false;
				}
				cur = cur->children[0].get();
				continue;
			}
			case PhysicalOperatorType::TOP_N: {
				const auto *topn = static_cast<const PhysicalTopN *>(cur);
				if (!topn->with_ties && topn->limit_count <= 1) {
					return true;
				}
				if (cur->children.size() != 1) {
					return false;
				}
				cur = cur->children[0].get();
				continue;
			}
			case PhysicalOperatorType::FILTER:
			case PhysicalOperatorType::PROJECTION:
			case PhysicalOperatorType::ORDER_BY:
				if (cur->children.size() != 1) {
					return false;
				}
				cur = cur->children[0].get();
				continue;
			case PhysicalOperatorType::HASH_JOIN: {
				const auto *hj = static_cast<const PhysicalHashJoin *>(cur);
				if ((hj->join_type == JoinType::SEMI ||
				     hj->join_type == JoinType::ANTI ||
				     hj->join_type == JoinType::MARK ||
				     hj->join_type == JoinType::SINGLE) &&
				    cur->children.size() >= 1) {
					cur = cur->children[0].get();
					continue;
				}
				return false;
			}
			default:
				return false;
		}
	}
	return false;
}

bool
PhysicalSubtreeMayThrow(const PhysicalOperator *op) noexcept
{
	if (op == nullptr) {
		return false;
	}
	switch (op->type) {
		case PhysicalOperatorType::TABLE_SCAN: {
			const auto *scan = static_cast<const PhysicalTableScan *>(op);
			for (const Expression *e : scan->filters) {
				if (!core::IsGuaranteedNonThrowingExpr(e, true, false)) {
					return true;
				}
			}
			for (const Expression *e : scan->access_path.residual_filters) {
				if (!core::IsGuaranteedNonThrowingExpr(e, true, false)) {
					return true;
				}
			}
			break;
		}
		case PhysicalOperatorType::FILTER: {
			for (const Expression *e : static_cast<const PhysicalFilter *>(op)->expressions) {
				if (!core::IsGuaranteedNonThrowingExpr(e, true, false)) {
					return true;
				}
			}
			break;
		}
		case PhysicalOperatorType::PROJECTION: {
			for (const Expression *e : static_cast<const PhysicalProjection *>(op)->select_list) {
				if (!core::IsGuaranteedNonThrowingExpr(e, true, false)) {
					return true;
				}
			}
			break;
		}
		case PhysicalOperatorType::VALUES_SCAN: {
			const auto *vals = static_cast<const PhysicalValuesScan *>(op);
			for (const auto &row : vals->rows) {
				for (const Expression *e : row) {
					if (!core::IsGuaranteedNonThrowingExpr(e, true, false)) {
						return true;
					}
				}
			}
			break;
		}
		case PhysicalOperatorType::HASH_JOIN: {
			const auto *hj = static_cast<const PhysicalHashJoin *>(op);
			if (hj->join_type == JoinType::SINGLE &&
			    (hj->children.size() < 2 || !IsPhysicalProvablyAtMostOneRow(hj->children[1].get()))) {
				return true;
			}
			for (const Expression *e : hj->conditions) {
				if (!core::IsGuaranteedNonThrowingExpr(e, true, false)) {
					return true;
				}
			}
			for (const auto &kp : hj->left_key_projections) {
				if (!core::IsGuaranteedNonThrowingExpr(kp.expr, true, false)) {
					return true;
				}
			}
			for (const auto &kp : hj->right_key_projections) {
				if (!core::IsGuaranteedNonThrowingExpr(kp.expr, true, false)) {
					return true;
				}
			}
			break;
		}
		case PhysicalOperatorType::RANGE_JOIN: {
			const auto *rj = static_cast<const PhysicalRangeJoin *>(op);
			for (const Expression *e : rj->residual_filters) {
				if (!core::IsGuaranteedNonThrowingExpr(e, true, false)) {
					return true;
				}
			}
			break;
		}
		case PhysicalOperatorType::HASH_GROUP_BY: {
			const auto *agg = static_cast<const PhysicalHashAggregate *>(op);
			for (const Expression *e : agg->groups) {
				if (!core::IsGuaranteedNonThrowingExpr(e, true, false)) {
					return true;
				}
			}
			for (const Expression *e : agg->expressions) {
				if (!core::IsGuaranteedNonThrowingExpr(e, true, false)) {
					return true;
				}
			}
			for (const auto &pp : agg->pre_projections) {
				if (!core::IsGuaranteedNonThrowingExpr(pp.expr, true, false)) {
					return true;
				}
			}
			break;
		}
		case PhysicalOperatorType::WINDOW: {
			const auto *win = static_cast<const PhysicalWindow *>(op);
			for (const Expression *e : win->partitions) {
				if (!core::IsGuaranteedNonThrowingExpr(e, true, false)) {
					return true;
				}
			}
			for (const Expression *e : win->orders) {
				if (!core::IsGuaranteedNonThrowingExpr(e, true, false)) {
					return true;
				}
			}
			for (const auto &pp : win->pre_projections) {
				if (!core::IsGuaranteedNonThrowingExpr(pp.expr, true, false)) {
					return true;
				}
			}
			for (const auto &we : win->window_exprs) {
				for (const Expression *a : we.args) {
					if (!core::IsGuaranteedNonThrowingExpr(a, true, false)) {
						return true;
					}
				}
				if (we.filter_expr != nullptr &&
				    !core::IsGuaranteedNonThrowingExpr(we.filter_expr, true, false)) {
					return true;
				}
			}
			break;
		}
		case PhysicalOperatorType::LIMIT: {
			const auto *lim = static_cast<const PhysicalLimit *>(op);
			if ((lim->limit_count != nullptr &&
			     !core::IsGuaranteedNonThrowingExpr(lim->limit_count, true, false)) ||
			    (lim->limit_offset != nullptr &&
			     !core::IsGuaranteedNonThrowingExpr(lim->limit_offset, true, false))) {
				return true;
			}
			break;
		}
		case PhysicalOperatorType::ORDER_BY: {
			const auto *ord = static_cast<const PhysicalOrderBy *>(op);
			for (const Expression *e : ord->orders) {
				if (!core::IsGuaranteedNonThrowingExpr(e, true, false)) {
					return true;
				}
			}
			if ((ord->limit_count != nullptr &&
			     !core::IsGuaranteedNonThrowingExpr(ord->limit_count, true, false)) ||
			    (ord->limit_offset != nullptr &&
			     !core::IsGuaranteedNonThrowingExpr(ord->limit_offset, true, false))) {
				return true;
			}
			break;
		}
		case PhysicalOperatorType::TOP_N: {
			for (const Expression *e : static_cast<const PhysicalTopN *>(op)->orders) {
				if (!core::IsGuaranteedNonThrowingExpr(e, true, false)) {
					return true;
				}
			}
			break;
		}
		default:
			break;
	}
	for (const auto &ch : op->children) {
		if (PhysicalSubtreeMayThrow(ch.get())) {
			return true;
		}
	}
	return false;
}

static bool
IsPhysicalDelimGateSubtree(const PhysicalOperator *op) noexcept
{
	const PhysicalOperator *cur = op;
	while (cur != nullptr) {
		switch (cur->type) {
			case PhysicalOperatorType::DELIM_SCAN:
				return true;
			case PhysicalOperatorType::FILTER:
			case PhysicalOperatorType::LIMIT:
			case PhysicalOperatorType::PROJECTION:
				if (cur->children.size() != 1 || cur->children[0] == nullptr) {
					return false;
				}
				cur = cur->children[0].get();
				continue;
			default:
				return false;
		}
	}
	return false;
}

bool
ChooseCrossProductBuildLeft(const PhysicalOperator &left, const PhysicalOperator &right) noexcept
{
	const bool left_has_delim = PhysicalSubtreeContainsDelimScan(&left);
	const bool right_has_delim = PhysicalSubtreeContainsDelimScan(&right);
	const bool left_delim_gate =
		IsPhysicalDelimGateSubtree(&left) || (left_has_delim && !right_has_delim);
	const bool right_delim_gate =
		IsPhysicalDelimGateSubtree(&right) || (right_has_delim && !left_has_delim);
	const bool left_is_gate =
		IsPhysicalExplicitOnetimeGate(left) || IsPhysicalDummyGateSubtree(&left) ||
		(left_delim_gate && !right_delim_gate &&
		 (left.estimated_cardinality <= 1 ||
		  (!PhysicalSubtreeMayThrow(&left) && PhysicalSubtreeMayThrow(&right))));
	const bool right_is_gate =
		IsPhysicalExplicitOnetimeGate(right) || IsPhysicalDummyGateSubtree(&right) ||
		(right_delim_gate && !left_delim_gate &&
		 (right.estimated_cardinality <= 1 ||
		  (!PhysicalSubtreeMayThrow(&right) && PhysicalSubtreeMayThrow(&left))));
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
	ResetPhysicalDynamicFilters(*root);
	size_t max_ti = 0;
	CollectMaxPhysicalTableIndex(*root, max_ti);
	size_t next_synth_ti = max_ti + 1000u;
	SelectPhysicalOperatorsNode(root, next_synth_ti);
	if (root != nullptr) {
		uint16_t next_rf_id = 0;
		PlanPhysicalDynamicFiltersNode(*root, next_rf_id);
	}
}

}  // namespace yaap
