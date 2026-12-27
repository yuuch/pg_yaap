#include "optimizer/physical/physical_bigint_lineage.hpp"

#include "functions/aggregate_function.hpp"

#include <set>
#include <utility>

namespace yaap {

using core::LogicalTypeId;

namespace {

bool ExprBigintExceedsCapImpl(const Expression *expr,
                              int64_t cap,
                              const PhysicalBigintLineageMap &lineage,
                              TableScanBigintCapCheckFn scan_col_exceeds_cap,
                              void *cap_ctx,
                              std::map<PhysicalColBindingKey, bool> &memo,
                              std::set<PhysicalColBindingKey> &visiting);

bool
ColBindingBigintExceedsCap(const PhysicalColBindingKey &key,
                           int64_t cap,
                           const PhysicalBigintLineageMap &lineage,
                           TableScanBigintCapCheckFn scan_col_exceeds_cap,
                           void *cap_ctx,
                           std::map<PhysicalColBindingKey, bool> &memo,
                           std::set<PhysicalColBindingKey> &visiting)
{
	auto mit = memo.find(key);
	if (mit != memo.end()) {
		return mit->second;
	}
	auto it = lineage.find(key);
	if (it == lineage.end()) {
		return true;
	}
	if (!visiting.insert(key).second) {
		return true;
	}

	bool exceeds = false;
	const auto &node = it->second;
	switch (node.kind) {
		case PhysicalBigintLineageNode::Kind::TABLE_SCAN_COL:
			exceeds = (node.scan == nullptr || scan_col_exceeds_cap == nullptr) ||
			          scan_col_exceeds_cap(*node.scan, node.col_idx, cap, cap_ctx);
			break;
		case PhysicalBigintLineageNode::Kind::EXPR:
			exceeds = ExprBigintExceedsCapImpl(
				node.expr, cap, lineage, scan_col_exceeds_cap, cap_ctx, memo, visiting);
			break;
		case PhysicalBigintLineageNode::Kind::MULTI_EXPR:
			for (const Expression *e : node.exprs) {
				if (ExprBigintExceedsCapImpl(
						e, cap, lineage, scan_col_exceeds_cap, cap_ctx, memo, visiting)) {
					exceeds = true;
					break;
				}
			}
			break;
		case PhysicalBigintLineageNode::Kind::FORWARD_BINDINGS:
			if (node.sources.empty()) {
				exceeds = true;
			} else {
				for (const auto &src : node.sources) {
					if (ColBindingBigintExceedsCap(
							src, cap, lineage, scan_col_exceeds_cap, cap_ctx, memo, visiting)) {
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
ExprBigintExceedsCapImpl(const Expression *expr,
                         int64_t cap,
                         const PhysicalBigintLineageMap &lineage,
                         TableScanBigintCapCheckFn scan_col_exceeds_cap,
                         void *cap_ctx,
                         std::map<PhysicalColBindingKey, bool> &memo,
                         std::set<PhysicalColBindingKey> &visiting)
{
	if (!expr) {
		return false;
	}
	switch (expr->return_type.id) {
		case LogicalTypeId::BOOLEAN:
		case LogicalTypeId::CHAR1:
		case LogicalTypeId::TINYINT:
		case LogicalTypeId::SMALLINT:
		case LogicalTypeId::INTEGER:
		case LogicalTypeId::UINTEGER:
			return false;
		default:
			break;
	}
	switch (expr->type) {
		case ExpressionType::BOUND_COLUMN_REF: {
			if (expr->return_type.id != LogicalTypeId::BIGINT) {
				return false;
			}
			const auto &cr = static_cast<const BoundColumnRefExpression &>(*expr);
			return ColBindingBigintExceedsCap(
				{cr.binding.table_index.index, cr.binding.column_index.index},
				cap, lineage, scan_col_exceeds_cap, cap_ctx, memo, visiting);
		}
		case ExpressionType::BOUND_CONSTANT: {
			if (expr->return_type.id != LogicalTypeId::BIGINT) {
				return false;
			}
			const auto &c = static_cast<const BoundConstantExpression &>(*expr);
			if (!c.IsNull() && c.val.HasInt64()) {
				const int64_t v = c.val.GetInt64();
				return v <= -cap || v >= cap;
			}
			return false;
		}
		case ExpressionType::BOUND_PARAM:
			return expr->return_type.id == LogicalTypeId::BIGINT;
		case ExpressionType::BOUND_CAST: {
			const auto *ch = static_cast<const BoundCastExpression &>(*expr).child.get();
			if (!ch) {
				return false;
			}
			switch (ch->return_type.id) {
				case LogicalTypeId::BOOLEAN:
				case LogicalTypeId::CHAR1:
				case LogicalTypeId::TINYINT:
				case LogicalTypeId::SMALLINT:
				case LogicalTypeId::INTEGER:
				case LogicalTypeId::UINTEGER:
					return false;
				case LogicalTypeId::BIGINT:
					return ExprBigintExceedsCapImpl(
						ch, cap, lineage, scan_col_exceeds_cap, cap_ctx, memo, visiting);
				default:
					return expr->return_type.id == LogicalTypeId::BIGINT;
			}
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto &fn = static_cast<const BoundFunctionExpression &>(*expr);
			const bool range_preserving =
				fn.function_name == "coalesce" ||
				fn.function_name == "least" ||
				fn.function_name == "greatest";
			if (!range_preserving) {
				return expr->return_type.id == LogicalTypeId::BIGINT;
			}
			for (const auto &ch : fn.children) {
				if (ExprBigintExceedsCapImpl(
						ch.get(), cap, lineage, scan_col_exceeds_cap, cap_ctx, memo, visiting)) {
					return true;
				}
			}
			return false;
		}
		case ExpressionType::BOUND_CASE: {
			const auto &ce = static_cast<const BoundCaseExpression &>(*expr);
			for (const auto &chk : ce.case_checks) {
				if (ExprBigintExceedsCapImpl(
						chk.then_expr.get(), cap, lineage, scan_col_exceeds_cap, cap_ctx, memo, visiting)) {
					return true;
				}
			}
			return ExprBigintExceedsCapImpl(
				ce.else_expr.get(), cap, lineage, scan_col_exceeds_cap, cap_ctx, memo, visiting);
		}
		default:
			return expr->return_type.id == LogicalTypeId::BIGINT;
	}
}

}  // namespace

void
CollectPhysicalBigintColumnLineage(const PhysicalOperator &op,
                                   PhysicalBigintLineageMap &lineage)
{
	auto register_pre_projs = [&](const std::vector<PhysicalPreProjection> &pps) {
		for (const auto &pp : pps) {
			if (pp.expr != nullptr && pp.logical_type.id == LogicalTypeId::BIGINT) {
				PhysicalBigintLineageNode node;
				node.kind = PhysicalBigintLineageNode::Kind::EXPR;
				node.expr = pp.expr;
				lineage[{pp.binding.table_index.index, pp.binding.column_index.index}] = std::move(node);
			}
		}
	};

	if (op.type == PhysicalOperatorType::MATERIALIZED_CTE &&
	    op.children.size() == 2 && op.children[0] && op.children[1]) {
		CollectPhysicalBigintColumnLineage(*op.children[0], lineage);
		const auto &cte = static_cast<const PhysicalMaterializedCTE &>(op);
		for (size_t idx = 0; idx < cte.output_bindings.size(); ++idx) {
			PhysicalBigintLineageNode node;
			node.kind = PhysicalBigintLineageNode::Kind::FORWARD_BINDINGS;
			node.sources.push_back({cte.output_bindings[idx].table_index.index,
			                        cte.output_bindings[idx].column_index.index});
			lineage[{cte.table_index.index, idx}] = std::move(node);
		}
		CollectPhysicalBigintColumnLineage(*op.children[1], lineage);
		return;
	}
	for (const auto &ch : op.children) {
		if (ch) {
			CollectPhysicalBigintColumnLineage(*ch, lineage);
		}
	}
	switch (op.type) {
		case PhysicalOperatorType::TABLE_SCAN: {
			const auto &scan = static_cast<const PhysicalTableScan &>(op);
			for (size_t idx = 0; idx < scan.column_types.size(); ++idx) {
				if (scan.column_types[idx].logical_type.id != LogicalTypeId::BIGINT) {
					continue;
				}
				PhysicalBigintLineageNode node;
				node.kind = PhysicalBigintLineageNode::Kind::TABLE_SCAN_COL;
				node.scan = &scan;
				node.col_idx = idx;
				lineage[{scan.table_index.index, idx}] = std::move(node);
			}
			break;
		}
		case PhysicalOperatorType::VALUES_SCAN: {
			const auto &v = static_cast<const PhysicalValuesScan &>(op);
			for (size_t idx = 0; idx < v.column_types.size(); ++idx) {
				if (v.column_types[idx].logical_type.id != LogicalTypeId::BIGINT) {
					continue;
				}
				PhysicalBigintLineageNode node;
				node.kind = PhysicalBigintLineageNode::Kind::MULTI_EXPR;
				node.exprs.reserve(v.rows.size());
				for (const auto &row : v.rows) {
					if (idx < row.size() && row[idx] != nullptr) {
						node.exprs.push_back(row[idx]);
					}
				}
				lineage[{v.table_index.index, idx}] = std::move(node);
			}
			break;
		}
		case PhysicalOperatorType::CTE_SCAN: {
			const auto &scan = static_cast<const PhysicalCTEScan &>(op);
			for (size_t idx = 0; idx < scan.outputs.size(); ++idx) {
				if (scan.outputs[idx].logical_type.id != LogicalTypeId::BIGINT) {
					continue;
				}
				PhysicalBigintLineageNode node;
				node.kind = PhysicalBigintLineageNode::Kind::FORWARD_BINDINGS;
				node.sources.push_back({scan.cte_index.index, idx});
				lineage[{scan.table_index.index, idx}] = std::move(node);
			}
			break;
		}
		case PhysicalOperatorType::DELIM_SCAN: {
			const auto &scan = static_cast<const PhysicalDelimScan &>(op);
			const auto &src_bindings =
				(scan.delim_outer_bindings.size() == scan.correlated_columns.size())
					? scan.delim_outer_bindings
					: scan.correlated_columns;
			for (size_t idx = 0; idx < src_bindings.size(); ++idx) {
				PhysicalBigintLineageNode node;
				node.kind = PhysicalBigintLineageNode::Kind::FORWARD_BINDINGS;
				node.sources.push_back({src_bindings[idx].table_index.index,
				                        src_bindings[idx].column_index.index});
				lineage[{scan.table_index.index, idx}] = std::move(node);
			}
			break;
		}
		case PhysicalOperatorType::SET_OPERATION: {
			const auto &setop = static_cast<const PhysicalSetOperation &>(op);
			if (setop.children.size() == 2 && setop.children[0] && setop.children[1]) {
				const auto &l_outs = setop.children[0]->outputs;
				const auto &r_outs = setop.children[1]->outputs;
				for (size_t idx = 0; idx < setop.outputs.size(); ++idx) {
					if (setop.outputs[idx].logical_type.id != LogicalTypeId::BIGINT) {
						continue;
					}
					if (idx >= l_outs.size() || idx >= r_outs.size()) {
						continue;
					}
					PhysicalBigintLineageNode node;
					node.kind = PhysicalBigintLineageNode::Kind::FORWARD_BINDINGS;
					node.sources.push_back({l_outs[idx].binding.table_index.index,
					                        l_outs[idx].binding.column_index.index});
					node.sources.push_back({r_outs[idx].binding.table_index.index,
					                        r_outs[idx].binding.column_index.index});
					lineage[{setop.table_index.index, idx}] = std::move(node);
				}
			}
			break;
		}
		case PhysicalOperatorType::PROJECTION: {
			const auto &proj = static_cast<const PhysicalProjection &>(op);
			for (size_t idx = 0; idx < proj.select_list.size(); ++idx) {
				const Expression *e = proj.select_list[idx];
				if (e != nullptr && e->return_type.id == LogicalTypeId::BIGINT) {
					PhysicalBigintLineageNode node;
					node.kind = PhysicalBigintLineageNode::Kind::EXPR;
					node.expr = e;
					lineage[{proj.table_index.index, idx}] = std::move(node);
				}
			}
			break;
		}
		case PhysicalOperatorType::HASH_GROUP_BY: {
			const auto &agg = static_cast<const PhysicalHashAggregate &>(op);
			register_pre_projs(agg.pre_projections);
			for (size_t idx = 0; idx < agg.groups.size(); ++idx) {
				const Expression *g = agg.groups[idx];
				if (g != nullptr && g->return_type.id == LogicalTypeId::BIGINT) {
					PhysicalBigintLineageNode node;
					node.kind = PhysicalBigintLineageNode::Kind::EXPR;
					node.expr = g;
					lineage[{agg.group_index.index, idx}] = std::move(node);
				}
			}
			for (size_t idx = 0; idx < agg.expressions.size(); ++idx) {
				const Expression *e = agg.expressions[idx];
				if (e == nullptr || e->type != ExpressionType::BOUND_AGGREGATE ||
				    e->return_type.id != LogicalTypeId::BIGINT) {
					continue;
				}
				const auto &ba = static_cast<const BoundAggregateExpression &>(*e);
				if ((ba.bound_agg.IsMin() || ba.bound_agg.IsMax()) &&
				    ba.children.size() == 1 && ba.children[0] != nullptr) {
					PhysicalBigintLineageNode node;
					node.kind = PhysicalBigintLineageNode::Kind::EXPR;
					node.expr = ba.children[0].get();
					lineage[{agg.aggregate_index.index, idx}] = std::move(node);
				}
			}
			break;
		}
		case PhysicalOperatorType::WINDOW: {
			const auto &w = static_cast<const PhysicalWindow &>(op);
			register_pre_projs(w.pre_projections);
			for (size_t idx = 0; idx < w.window_exprs.size(); ++idx) {
				const auto &we = w.window_exprs[idx];
				if (we.return_type.id != LogicalTypeId::BIGINT) {
					continue;
				}
				if ((we.kind == WindowFunctionKind::MIN ||
				     we.kind == WindowFunctionKind::MAX ||
				     we.kind == WindowFunctionKind::FIRST_VALUE ||
				     we.kind == WindowFunctionKind::LAST_VALUE ||
				     we.kind == WindowFunctionKind::NTH_VALUE) &&
				    !we.args.empty() && we.args[0] != nullptr) {
					PhysicalBigintLineageNode node;
					node.kind = PhysicalBigintLineageNode::Kind::EXPR;
					node.expr = we.args[0];
					lineage[{w.table_index.index, idx}] = std::move(node);
				} else if ((we.kind == WindowFunctionKind::LAG ||
				            we.kind == WindowFunctionKind::LEAD) &&
				           !we.args.empty() && we.args[0] != nullptr) {
					PhysicalBigintLineageNode node;
					node.kind = PhysicalBigintLineageNode::Kind::MULTI_EXPR;
					node.exprs.push_back(we.args[0]);
					if (we.args.size() >= 3 && we.args[2] != nullptr) {
						node.exprs.push_back(we.args[2]);
					}
					lineage[{w.table_index.index, idx}] = std::move(node);
				}
			}
			break;
		}
		case PhysicalOperatorType::TOP_N: {
			const auto &tn = static_cast<const PhysicalTopN &>(op);
			register_pre_projs(tn.pre_projections);
			break;
		}
		case PhysicalOperatorType::HASH_JOIN: {
			const auto &j = static_cast<const PhysicalHashJoin &>(op);
			register_pre_projs(j.left_key_projections);
			register_pre_projs(j.right_key_projections);
			break;
		}
		default:
			break;
	}
}

bool
PhysicalExprBigintExceedsCap(const Expression *expr,
                             int64_t cap,
                             const PhysicalBigintLineageMap &lineage,
                             TableScanBigintCapCheckFn scan_col_exceeds_cap,
                             void *cap_ctx)
{
	std::map<PhysicalColBindingKey, bool> memo;
	std::set<PhysicalColBindingKey> visiting;
	return ExprBigintExceedsCapImpl(
		expr, cap, lineage, scan_col_exceeds_cap, cap_ctx, memo, visiting);
}

}  // namespace yaap
