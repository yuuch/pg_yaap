#include "optimizer/physical/physical_plan_generator.hpp"

#include "functions/aggregate_function.hpp"
#include "optimizer/physical/physical_plan_normalizer.hpp"
#include "optimizer/physical/physical_plan_utils.hpp"
#include "optimizer/physical/physical_plan_validator.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

using OutputColumn = PhysicalOperator::OutputColumn;

std::string ExprTableName(Expression *expr, const std::string &fallback) {
	auto *col = dynamic_cast<BoundColumnRefExpression *>(expr);
	return (col != nullptr && !col->table_name.empty()) ? col->table_name : fallback;
}

std::string ExprColumnName(Expression *expr, const std::string &fallback) {
	auto *col = dynamic_cast<BoundColumnRefExpression *>(expr);
	return (col != nullptr && !col->column_name.empty()) ? col->column_name : fallback;
}

bool IsPhysicalDummyGateSubtree(const PhysicalOperator *op) noexcept {
	const PhysicalOperator *cur = op;
	while (cur != nullptr) {
		switch (cur->type) {
			case PhysicalOperatorType::DUMMY_SCAN:
				return true;
			case PhysicalOperatorType::PROJECTION:
				if (static_cast<const PhysicalProjection *>(cur)->is_onetime_gate)
					return true;
				if (cur->children.size() != 1 || cur->children[0] == nullptr)
					return false;
				cur = cur->children[0].get();
				continue;
			case PhysicalOperatorType::FILTER:
				if (cur->children.size() != 1 || cur->children[0] == nullptr)
					return false;
				cur = cur->children[0].get();
				continue;
			case PhysicalOperatorType::CROSS_PRODUCT:
				return cur->children.size() == 2 &&
					   cur->children[0] != nullptr &&
					   cur->children[1] != nullptr &&
					   IsPhysicalDummyGateSubtree(cur->children[0].get()) &&
					   IsPhysicalDummyGateSubtree(cur->children[1].get());
			case PhysicalOperatorType::HASH_JOIN: {
				const auto *hj = static_cast<const PhysicalHashJoin *>(cur);
				if (cur->children.size() != 2 || cur->children[0] == nullptr)
					return false;
				if (hj->join_type == JOIN_INNER) {
					return cur->children[1] != nullptr &&
						   IsPhysicalDummyGateSubtree(cur->children[0].get()) &&
						   IsPhysicalDummyGateSubtree(cur->children[1].get());
				}
				if (hj->join_type == JOIN_SEMI ||
					hj->join_type == JOIN_ANTI ||
					hj->join_type == JOIN_MARK ||
					hj->join_type == JOIN_SINGLE) {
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

bool ChooseHashJoinBuildLeft(const PhysicalOperator &left, const PhysicalOperator &right) {
	const bool left_gate = IsPhysicalDummyGateSubtree(&left);
	const bool right_gate = IsPhysicalDummyGateSubtree(&right);
	if (left_gate != right_gate)
		return left_gate;
	if (left.estimated_cardinality != right.estimated_cardinality)
		return left.estimated_cardinality < right.estimated_cardinality;
	return left.outputs.size() < right.outputs.size();
}

void BindDelimScansToOuter(PhysicalOperator *op,
						   const PhysicalOperator *outer_child,
						   const std::vector<ColumnBinding> &outer_bindings) {
	if (op == nullptr || outer_child == nullptr) {
		return;
	}
	if (op->type == PhysicalOperatorType::DELIM_SCAN) {
		auto *scan = static_cast<PhysicalDelimScan *>(op);
		if (scan->delim_outer_child == nullptr) {
			if (!scan->delim_outer_bindings.empty()) {
				std::set<std::pair<size_t, size_t>> exposed;
				for (const auto &oc : outer_child->outputs) {
					exposed.insert({oc.binding.table_index.index, oc.binding.column_index.index});
				}
				bool all_present = true;
				for (const auto &b : scan->delim_outer_bindings) {
					if (exposed.find({b.table_index.index, b.column_index.index}) == exposed.end()) {
						all_present = false;
						break;
					}
				}
				if (all_present) {
					scan->delim_outer_child = outer_child;
				}
			} else {
				scan->delim_outer_child = outer_child;
				scan->delim_outer_bindings = outer_bindings;
			}
			if (scan->delim_outer_child == outer_child) {
				for (size_t i = 0; i < scan->outputs.size() && i < scan->delim_outer_bindings.size(); ++i) {
					if (scan->outputs[i].logical_type.IsValid()) {
						continue;
					}
					for (const auto &oc : outer_child->outputs) {
						if (PhysicalBindingEquals(oc.binding, scan->delim_outer_bindings[i])) {
							scan->outputs[i].logical_type = oc.logical_type;
							break;
						}
					}
				}
			}
		}
	}
	for (auto &child : op->children) {
		BindDelimScansToOuter(child.get(), outer_child, outer_bindings);
	}
}

std::unique_ptr<PhysicalHashJoin> MakeScalarBroadcastInnerJoin(
	std::unique_ptr<PhysicalOperator> left,
	std::unique_ptr<PhysicalOperator> right,
	size_t estimated_cardinality) {
	auto join = std::make_unique<PhysicalHashJoin>(
		JOIN_INNER,
		std::vector<Expression *>{},
		estimated_cardinality);
	join->children.push_back(std::move(left));
	join->children.push_back(std::move(right));
	AppendPhysicalOutputs(*join, *join->children[0]);
	AppendPhysicalOutputs(*join, *join->children[1]);
	join->build_left = ChooseHashJoinBuildLeft(*join->children[0], *join->children[1]);
	return join;
}

core::LogicalType UnifySetOpOutputType(const core::LogicalType &l,
									   const core::LogicalType &r) {
	if (!l.IsValid() || l.id == core::LogicalTypeId::UNTYPED_NULL) {
		return r;
	}
	if (!r.IsValid() || r.id == core::LogicalTypeId::UNTYPED_NULL) {
		return l;
	}
	if (l.id == core::LogicalTypeId::DECIMAL && r.id == core::LogicalTypeId::DECIMAL) {
		const int8_t ms = std::max(l.scale, r.scale);
		const int l_prec = l.precision > 0
			? static_cast<int>(l.precision)
			: (l.StoragePhysicalType() == core::PhysicalType::INT128 ? 38 : 18);
		const int r_prec = r.precision > 0
			? static_cast<int>(r.precision)
			: (r.StoragePhysicalType() == core::PhysicalType::INT128 ? 38 : 18);
		const int needed_prec =
			std::max(std::max(0, l_prec - static_cast<int>(l.scale)),
					 std::max(0, r_prec - static_cast<int>(r.scale))) +
			static_cast<int>(ms);
		const bool wide = (l.precision > 18 || r.precision > 18 ||
						   l.StoragePhysicalType() == core::PhysicalType::INT128 ||
						   r.StoragePhysicalType() == core::PhysicalType::INT128 ||
						   needed_prec > 18 ||
						   ms > 6);
		return core::LogicalType::Decimal(wide ? 38 : 18, ms);
	}
	const bool l_str_like =
		l.StoragePhysicalType() == core::PhysicalType::STRING || l.IsSingleByteChar();
	const bool r_str_like =
		r.StoragePhysicalType() == core::PhysicalType::STRING || r.IsSingleByteChar();
	if (l_str_like && r_str_like && l.IsSingleByteChar() != r.IsSingleByteChar()) {
		return (l.StoragePhysicalType() == core::PhysicalType::STRING) ? l : r;
	}
	return l;
}

}  // namespace

std::unique_ptr<PhysicalOperator>
PhysicalPlanGenerator::Plan(std::unique_ptr<LogicalOperator> op)
{
	if (!op) {
		return nullptr;
	}
	auto plan = CreatePlan(*op);
	if (plan != nullptr) {
		ValidatePhysicalPlan(*plan);
		NormalizePhysicalPlan(*plan);
		ValidatePhysicalPlanBindings(*plan);
	}
	return plan;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalOperator &op) {
	switch (op.type) {
		case LogicalOperatorType::LOGICAL_GET:
			return CreatePlan(static_cast<LogicalGet &>(op));
		case LogicalOperatorType::LOGICAL_DUMMY:
			return CreatePlan(static_cast<LogicalDummyScan &>(op));
		case LogicalOperatorType::LOGICAL_VALUES:
			return CreatePlan(static_cast<LogicalValues &>(op));
		case LogicalOperatorType::LOGICAL_FILTER:
			return CreatePlan(static_cast<LogicalFilter &>(op));
		case LogicalOperatorType::LOGICAL_LIMIT:
			return CreatePlan(static_cast<LogicalLimit &>(op));
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			return CreatePlan(static_cast<LogicalExpandRows &>(op));
		case LogicalOperatorType::LOGICAL_WINDOW:
			return CreatePlan(static_cast<LogicalWindow &>(op));
		case LogicalOperatorType::LOGICAL_PROJECTION:
			return CreatePlan(static_cast<LogicalProjection &>(op));
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
			return CreatePlan(static_cast<LogicalAggregate &>(op));
		case LogicalOperatorType::LOGICAL_DISTINCT:
			return CreatePlan(static_cast<LogicalDistinct &>(op));
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
			return CreatePlan(static_cast<LogicalSetOperation &>(op));
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
			return CreatePlan(static_cast<LogicalComparisonJoin &>(op));
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
			return CreatePlan(static_cast<LogicalDependentJoin &>(op));
		case LogicalOperatorType::LOGICAL_DELIM_JOIN:
			return CreatePlan(static_cast<LogicalDependentJoin &>(op));
		case LogicalOperatorType::LOGICAL_DELIM_GET:
			return CreatePlan(static_cast<LogicalDelimGet &>(op));
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			return CreatePlan(static_cast<LogicalMaterializedCTE &>(op));
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			return CreatePlan(static_cast<LogicalRecursiveCTE &>(op));
		case LogicalOperatorType::LOGICAL_CTE_REF:
			return CreatePlan(static_cast<LogicalCTERef &>(op));
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			return CreatePlan(static_cast<LogicalCrossProduct &>(op));
		case LogicalOperatorType::LOGICAL_ORDER:
			return CreatePlan(static_cast<LogicalOrder &>(op));
		default:
			throw UnsupportedQueryException("Unsupported logical operator for physical planning");
	}
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalDummyScan &op) {
	return std::make_unique<PhysicalDummyScan>(op.table_index, std::max<size_t>(1, op.estimated_cardinality));
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalValues &op) {
	auto scan = std::make_unique<PhysicalValuesScan>(
		op.table_index,
		op.output_names,
		op.output_types,
		op.projected_columns,
		std::vector<std::vector<Expression *>>{},
		op.rows.size());
	scan->rows.reserve(op.rows.size());
	for (auto &row : op.rows) {
		scan->rows.push_back(scan->OwnExpressions(row));
	}
	if (op.projected_columns.empty()) {
		for (size_t idx = 0; idx < op.output_types.size(); ++idx) {
			std::string cname = idx < op.output_names.size() ? op.output_names[idx] : ("column" + std::to_string(idx + 1));
			scan->outputs.push_back(OutputColumn{
				ColumnBinding{op.table_index, ProjectionIndex{idx}},
				"values",
				std::move(cname),
				op.output_types[idx].logical_type});
		}
	} else {
		for (auto proj_idx : op.projected_columns) {
			std::string cname = proj_idx.index < op.output_names.size()
				? op.output_names[proj_idx.index]
				: ("column" + std::to_string(proj_idx.index + 1));
			core::LogicalType lt = proj_idx.index < op.output_types.size()
				? op.output_types[proj_idx.index].logical_type
				: core::LogicalType::Invalid();
			scan->outputs.push_back(OutputColumn{
				ColumnBinding{op.table_index, proj_idx},
				"values",
				std::move(cname),
				lt});
		}
	}
	return scan;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalGet &op) {
	auto scan = std::make_unique<PhysicalTableScan>(
		op.table_index,
		op.host_rtindex,
		op.relid,
		op.table_name,
		op.output_types,
		op.projected_columns,
		std::vector<Expression *>{},
		op.estimated_cardinality);
	scan->filters = scan->OwnExpressions(op.filters);
	scan->is_partitioned = op.is_partitioned;
	scan->partitions = op.partitions;
	scan->tablesample = op.tablesample;
	if (op.projected_columns.empty()) {
		const size_t ncols = std::max(op.output_names.size(), op.output_types.size());
		for (size_t idx = 0; idx < ncols; ++idx) {
			std::string column_name =
				idx < op.output_names.size() ? op.output_names[idx] : "col" + std::to_string(idx + 1);
			scan->outputs.push_back(OutputColumn{
				ColumnBinding{op.table_index, ProjectionIndex{idx}},
				op.table_name,
				std::move(column_name),
				idx < op.output_types.size() ? op.output_types[idx].logical_type
											 : core::LogicalType::Invalid()});
		}
	} else {
		for (auto proj_idx : op.projected_columns) {
			std::string column_name =
				proj_idx.index < op.output_names.size() ? op.output_names[proj_idx.index]
														: "col" + std::to_string(proj_idx.index + 1);
			scan->outputs.push_back(OutputColumn{
				ColumnBinding{op.table_index, proj_idx},
				op.table_name,
				std::move(column_name),
				proj_idx.index < op.output_types.size() ? op.output_types[proj_idx.index].logical_type
														: core::LogicalType::Invalid()});
		}
	}
	return scan;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalProjection &op) {
	if (op.children.size() != 1) {
		throw std::runtime_error("LogicalProjection expects one child");
	}
	auto child = CreatePlan(*op.children[0]);
	auto projection = std::make_unique<PhysicalProjection>(
		op.table_index,
		std::vector<Expression *>{},
		op.output_names,
		op.estimated_cardinality);
	projection->preserve_throwing_expressions = op.preserve_throwing_expressions;
	projection->is_onetime_gate = op.is_onetime_gate;
	projection->pinned_expression_indices = op.pinned_expression_indices;
	projection->select_list = projection->OwnExpressions(op.expressions);
	projection->outputs.reserve(projection->select_list.size());
	for (size_t idx = 0; idx < projection->select_list.size(); ++idx) {
		Expression *sel_expr = projection->select_list[idx];
		std::string column_name =
			idx < op.output_names.size() ? op.output_names[idx]
										 : ExprColumnName(sel_expr, "col" + std::to_string(idx + 1));
		projection->outputs.push_back(OutputColumn{
			ColumnBinding{op.table_index, ProjectionIndex{idx}},
			ExprTableName(sel_expr, "proj"),
			std::move(column_name),
			sel_expr ? sel_expr->return_type : core::LogicalType::Invalid()});
	}
	projection->children.push_back(std::move(child));
	return projection;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalFilter &op) {
	if (op.children.size() != 1) {
		throw std::runtime_error("LogicalFilter expects one child");
	}
	auto child = CreatePlan(*op.children[0]);
	auto filter = std::make_unique<PhysicalFilter>(std::vector<Expression *>{}, op.estimated_cardinality);
	filter->expressions = filter->OwnExpressions(op.expressions);
	filter->children.push_back(std::move(child));
	CopyPhysicalOutputs(*filter, *filter->children[0]);
	return filter;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalDistinct &op) {
	if (op.children.size() != 1) {
		throw std::runtime_error("LogicalDistinct expects one child");
	}
	auto child = CreatePlan(*op.children[0]);
	auto distinct = std::make_unique<PhysicalDistinct>(std::vector<Expression *>{}, op.estimated_cardinality);
	distinct->expressions = distinct->OwnExpressions(op.expressions);
	distinct->children.push_back(std::move(child));
	CopyPhysicalOutputs(*distinct, *distinct->children[0]);
	return distinct;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalSetOperation &op) {
	if (op.children.size() != 2) {
		throw std::runtime_error("LogicalSetOperation expects two children");
	}
	auto left = CreatePlan(*op.children[0]);
	auto right = CreatePlan(*op.children[1]);
	auto setop = std::make_unique<PhysicalSetOperation>(
		op.table_index,
		op.setop_type,
		op.all,
		op.output_names,
		op.estimated_cardinality);
	setop->outputs.reserve(op.output_names.size());
	for (size_t idx = 0; idx < op.output_names.size(); ++idx) {
		const core::LogicalType left_lt =
			(left != nullptr && idx < left->outputs.size())
				? left->outputs[idx].logical_type
				: core::LogicalType::Invalid();
		const core::LogicalType right_lt =
			(right != nullptr && idx < right->outputs.size())
				? right->outputs[idx].logical_type
				: core::LogicalType::Invalid();
		core::LogicalType out_t =
			(idx < op.output_types.size() && op.output_types[idx].IsValid())
				? op.output_types[idx]
				: UnifySetOpOutputType(left_lt, right_lt);
		if (out_t.id == core::LogicalTypeId::DECIMAL) {
			out_t = UnifySetOpOutputType(out_t, UnifySetOpOutputType(left_lt, right_lt));
		}
		setop->outputs.push_back(OutputColumn{
			ColumnBinding{op.table_index, ProjectionIndex{idx}},
			"setop",
			op.output_names[idx],
			out_t});
	}
	setop->children.push_back(std::move(left));
	setop->children.push_back(std::move(right));
	return setop;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalLimit &op) {
	if (op.children.size() != 1) {
		throw std::runtime_error("LogicalLimit expects one child");
	}
	auto child = CreatePlan(*op.children[0]);
	auto limit = std::make_unique<PhysicalLimit>(nullptr, nullptr, op.estimated_cardinality);
	limit->limit_count = limit->OwnExpression(std::move(op.limit_count));
	limit->limit_offset = limit->OwnExpression(std::move(op.limit_offset));
	limit->with_ties = op.limit_with_ties;
	limit->children.push_back(std::move(child));
	CopyPhysicalOutputs(*limit, *limit->children[0]);
	return limit;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalExpandRows &op) {
	if (op.children.size() != 1) {
		throw std::runtime_error("LogicalExpandRows expects one child");
	}
	auto child = CreatePlan(*op.children[0]);
	auto expand = std::make_unique<PhysicalExpandRows>(nullptr, op.estimated_cardinality);
	expand->repeat_count = expand->OwnExpression(std::move(op.repeat_count));
	expand->children.push_back(std::move(child));
	CopyPhysicalOutputs(*expand, *expand->children[0]);
	return expand;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalWindow &op) {
	if (op.children.size() != 1) {
		throw std::runtime_error("LogicalWindow expects one child");
	}
	auto child = CreatePlan(*op.children[0]);
	auto window = std::make_unique<PhysicalWindow>(
		op.table_index,
		op.function_names,
		op.output_names,
		std::vector<PhysicalWindowExpr>{},
		std::vector<Expression *>{},
		std::vector<Expression *>{},
		std::vector<bool>{},
		std::vector<bool>{},
		op.estimated_cardinality);
	window->partitions = window->OwnExpressions(op.partitions);
	window->orders.reserve(op.orders.size());
	window->order_ascending.reserve(op.orders.size());
	window->order_nulls_first.reserve(op.orders.size());
	for (auto &order : op.orders) {
		window->orders.push_back(window->OwnExpression(std::move(order.expression)));
		window->order_ascending.push_back(order.ascending);
		window->order_nulls_first.push_back(order.nulls_first);
	}
	window->window_exprs.reserve(op.window_exprs.size());
	for (auto &wexpr : op.window_exprs) {
		PhysicalWindowExpr pw;
		pw.function_name = wexpr.function_name;
		pw.kind = wexpr.kind;
		pw.return_type = wexpr.return_type;
		pw.output_name = wexpr.output_name;
		pw.args = window->OwnExpressions(wexpr.args);
		pw.filter_expr = window->OwnExpression(std::move(wexpr.filter_expr));
		pw.frame_mode = wexpr.frame_mode;
		pw.frame_start = wexpr.frame_start;
		pw.frame_end = wexpr.frame_end;
		pw.frame_exclude = wexpr.frame_exclude;
		pw.start_offset = wexpr.start_offset;
		pw.end_offset = wexpr.end_offset;
		pw.start_range_offset = wexpr.start_range_offset;
		pw.end_range_offset = wexpr.end_range_offset;
		window->window_exprs.push_back(std::move(pw));
	}
	window->rank_limit = op.rank_limit;
	if (child) {
		CopyPhysicalOutputs(*window, *child);
	}
	for (size_t idx = 0; idx < op.function_names.size(); ++idx) {
		std::string column_name =
			idx < op.output_names.size() ? op.output_names[idx] : "window" + std::to_string(idx + 1);
		const core::LogicalType ret_type =
			idx < window->window_exprs.size() ? window->window_exprs[idx].return_type : core::LogicalType::Invalid();
		window->outputs.push_back(OutputColumn{
			ColumnBinding{op.table_index, ProjectionIndex{idx}},
			"window",
			std::move(column_name),
			ret_type});
	}
	window->children.push_back(std::move(child));
	return window;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalComparisonJoin &op) {
	if (op.children.size() != 2) {
		throw std::runtime_error("LogicalComparisonJoin expects two children");
	}
	auto left = CreatePlan(*op.children[0]);
	auto right = CreatePlan(*op.children[1]);
	auto hash_join = std::make_unique<PhysicalHashJoin>(
		op.join_type,
		std::vector<Expression *>{},
		op.estimated_cardinality);
	hash_join->conditions = hash_join->OwnExpressions(op.conditions);
	hash_join->dependent = op.dependent;
	hash_join->mark_index = op.mark_index;
	hash_join->has_mark_index = op.has_mark_index;
	hash_join->invert_result = op.invert_result;
	hash_join->null_keys_match = op.null_keys_match;
	hash_join->null_aware_mark = op.null_aware_mark;
	hash_join->children.push_back(std::move(left));
	hash_join->children.push_back(std::move(right));
	const bool semi_or_anti = op.join_type == JOIN_SEMI || op.join_type == JOIN_ANTI;
	const bool mark_join = op.join_type == JOIN_MARK;
	AppendPhysicalOutputs(*hash_join, *hash_join->children[0]);
	if (!semi_or_anti && !mark_join) {
		AppendPhysicalOutputs(*hash_join, *hash_join->children[1]);
	}
	hash_join->build_left = mark_join ? false : ChooseHashJoinBuildLeft(*hash_join->children[0], *hash_join->children[1]);
	hash_join->build_output = semi_or_anti && hash_join->build_left;
	if (op.has_mark_index) {
		hash_join->outputs.push_back(OutputColumn{
			ColumnBinding{op.mark_index, ProjectionIndex{0}},
			"mark",
			"mark",
			core::LogicalType::Boolean()});
	}
	return hash_join;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalDependentJoin &op) {
	auto physical = CreatePlan(static_cast<LogicalComparisonJoin &>(op));
	auto *hash_join = static_cast<PhysicalHashJoin *>(physical.get());
	hash_join->correlated_columns = op.correlated_columns;
	hash_join->delim_join =
		(op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) ||
		(op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
		 (op.join_type == JOIN_SEMI || op.join_type == JOIN_ANTI || op.join_type == JOIN_SINGLE));
	hash_join->mark_index = op.mark_index;
	hash_join->has_mark_index = op.has_mark_index;
	hash_join->invert_result = op.invert_result;
	if (hash_join->delim_join &&
		hash_join->children.size() == 2 &&
		hash_join->children[0] != nullptr &&
		hash_join->children[1] != nullptr &&
		!hash_join->correlated_columns.empty()) {
		BindDelimScansToOuter(hash_join->children[1].get(),
							  hash_join->children[0].get(),
							  hash_join->correlated_columns);
	}
	return physical;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalDelimGet &op) {
	auto physical = std::make_unique<PhysicalDelimScan>(op.table_index, op.estimated_cardinality);
	physical->correlated_columns = op.correlated_columns;
	physical->delim_outer_bindings = op.outer_bindings;
	physical->output_names = op.output_names;
	physical->outputs.reserve(op.correlated_columns.size());
	for (size_t idx = 0; idx < op.correlated_columns.size(); ++idx) {
		std::string column_name =
			idx < op.output_names.size() ? op.output_names[idx] : "delim" + std::to_string(idx + 1);
		const core::LogicalType out_type =
			idx < op.output_types.size() ? op.output_types[idx] : core::LogicalType::Invalid();
		physical->outputs.push_back(OutputColumn{
			ColumnBinding{op.table_index, ProjectionIndex{idx}},
			"delim",
			std::move(column_name),
			out_type});
	}
	return physical;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalMaterializedCTE &op) {
	if (op.children.size() != 2 || !op.children[0] || !op.children[1]) {
		throw std::runtime_error("LogicalMaterializedCTE expects two children");
	}
	auto producer = CreatePlan(*op.children[0]);
	std::vector<OutputColumn> resolved_outputs;
	resolved_outputs.reserve(op.output_bindings.size());
	for (size_t idx = 0; idx < op.output_bindings.size(); ++idx) {
		const auto &target_binding = op.output_bindings[idx];
		OutputColumn col{};
		col.binding = target_binding;
		col.table_name = op.cte_name.empty() ? "cte" : op.cte_name;
		col.column_name = idx < op.output_names.size() ? op.output_names[idx] : "c" + std::to_string(idx);
		for (const auto &prod_out : producer->outputs) {
			if (PhysicalBindingEquals(prod_out.binding, target_binding)) {
				col.table_name = prod_out.table_name;
				col.column_name = prod_out.column_name;
				col.logical_type = prod_out.logical_type;
				break;
			}
		}
		resolved_outputs.push_back(std::move(col));
	}
	cte_outputs_[op.table_index.index] = std::move(resolved_outputs);
	auto consumer = CreatePlan(*op.children[1]);
	cte_outputs_.erase(op.table_index.index);

	auto physical = std::make_unique<PhysicalMaterializedCTE>(
		op.table_index, op.cte_name, op.output_bindings, op.estimated_cardinality);
	CopyPhysicalOutputs(*physical, *consumer);
	physical->children.push_back(std::move(producer));
	physical->children.push_back(std::move(consumer));
	return physical;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalRecursiveCTE &op) {
	if (op.children.size() != 3 || !op.children[0] || !op.children[1] || !op.children[2]) {
		throw std::runtime_error("LogicalRecursiveCTE expects three children");
	}
	auto non_rec = CreatePlan(*op.children[0]);
	std::vector<OutputColumn> resolved_outputs;
	resolved_outputs.reserve(op.output_bindings.size());
	for (size_t idx = 0; idx < op.output_bindings.size(); ++idx) {
		const auto &target_binding = op.output_bindings[idx];
		OutputColumn col{};
		col.binding = target_binding;
		col.table_name = op.cte_name.empty() ? "cte" : op.cte_name;
		col.column_name = idx < op.output_names.size() ? op.output_names[idx] : "c" + std::to_string(idx);
		if (idx < op.output_types.size() && op.output_types[idx].IsValid()) {
			col.logical_type = op.output_types[idx];
		}
		for (const auto &prod_out : non_rec->outputs) {
			if (PhysicalBindingEquals(prod_out.binding, target_binding)) {
				col.table_name = prod_out.table_name;
				col.column_name = prod_out.column_name;
				if (!col.logical_type.IsValid()) {
					col.logical_type = prod_out.logical_type;
				}
				break;
			}
		}
		resolved_outputs.push_back(std::move(col));
	}

	cte_outputs_[op.working_table_index.index] = resolved_outputs;
	auto rec = CreatePlan(*op.children[1]);
	cte_outputs_.erase(op.working_table_index.index);

	cte_outputs_[op.table_index.index] = resolved_outputs;
	auto consumer = CreatePlan(*op.children[2]);
	cte_outputs_.erase(op.table_index.index);

	auto physical = std::make_unique<PhysicalRecursiveCTE>(
		op.table_index,
		op.working_table_index,
		op.cte_name,
		op.union_all,
		op.output_bindings,
		op.recursive_output_bindings,
		op.output_names,
		op.output_types,
		op.estimated_cardinality);
	CopyPhysicalOutputs(*physical, *consumer);
	physical->children.push_back(std::move(non_rec));
	physical->children.push_back(std::move(rec));
	physical->children.push_back(std::move(consumer));
	return physical;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalCTERef &op) {
	auto physical = std::make_unique<PhysicalCTEScan>(
		op.table_index, op.cte_index, op.cte_name, op.estimated_cardinality);
	physical->output_names = op.output_names;
	auto it = cte_outputs_.find(op.cte_index.index);
	if (it != cte_outputs_.end()) {
		physical->outputs.reserve(it->second.size());
		for (size_t idx = 0; idx < it->second.size(); ++idx) {
			OutputColumn col = it->second[idx];
			col.binding = ColumnBinding{op.table_index, ProjectionIndex{idx}};
			physical->outputs.push_back(std::move(col));
		}
	} else {
		physical->outputs.reserve(op.output_names.size());
		for (size_t idx = 0; idx < op.output_names.size(); ++idx) {
			physical->outputs.push_back(OutputColumn{
				ColumnBinding{op.table_index, ProjectionIndex{idx}},
				op.cte_name.empty() ? "cte" : op.cte_name,
				op.output_names[idx]});
		}
	}
	return physical;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalCrossProduct &op) {
	if (op.children.size() != 2) {
		throw std::runtime_error("LogicalCrossProduct expects two children");
	}
	auto left = CreatePlan(*op.children[0]);
	auto right = CreatePlan(*op.children[1]);
	if (!IsPhysicalDummyGateSubtree(left.get()) && !IsPhysicalDummyGateSubtree(right.get()) &&
		(IsScalarPhysicalNode(left.get()) || IsScalarPhysicalNode(right.get()))) {
		return MakeScalarBroadcastInnerJoin(std::move(left), std::move(right), op.estimated_cardinality);
	}
	auto cross_product = std::make_unique<PhysicalCrossProduct>(op.estimated_cardinality);
	cross_product->children.push_back(std::move(left));
	cross_product->children.push_back(std::move(right));
	AppendPhysicalOutputs(*cross_product, *cross_product->children[0]);
	AppendPhysicalOutputs(*cross_product, *cross_product->children[1]);
	return cross_product;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalAggregate &op) {
	if (op.children.size() != 1) {
		throw std::runtime_error("LogicalAggregate expects one child");
	}
	auto child = CreatePlan(*op.children[0]);
	auto hash_aggregate = std::make_unique<PhysicalHashAggregate>(
		op.group_index,
		op.aggregate_index,
		std::vector<Expression *>{},
		std::vector<Expression *>{},
		op.group_names,
		op.aggregate_names,
		op.estimated_cardinality);
	hash_aggregate->groups = hash_aggregate->OwnExpressions(op.groups);
	hash_aggregate->expressions = hash_aggregate->OwnExpressions(op.expressions);
	/*
	 * SQL: an aggregate without GROUP BY always produces exactly one row, even
	 * when the query has no aggregate function at all (e.g. `SELECT 1 FROM t
	 * HAVING <const>`). The pipeline hash aggregate carries that row in an
	 * aggregate state and cannot build a zero-width row, so synthesize an
	 * internal count(*) directly on the physical node without mutating the
	 * LogicalAggregate IR.
	 */
	if (hash_aggregate->groups.empty() && hash_aggregate->expressions.empty()) {
		bool found = false;
		auto count_star = core::AggregateRegistry::Instance().Resolve(
			"count", {}, true, core::LogicalType::Bigint(), &found);
		if (!found) {
			throw std::runtime_error("count(*) aggregate is not registered");
		}
		hash_aggregate->expressions.push_back(hash_aggregate->OwnExpression(
			std::make_unique<BoundAggregateExpression>(
				"count", std::move(count_star), false, core::LogicalType::Bigint())));
		hash_aggregate->aggregate_names.push_back("count_star_internal");
	}
	hash_aggregate->outputs.reserve(hash_aggregate->groups.size() + hash_aggregate->expressions.size());
	for (size_t idx = 0; idx < hash_aggregate->groups.size(); ++idx) {
		Expression *grp_expr = hash_aggregate->groups[idx];
		std::string column_name =
			idx < hash_aggregate->group_names.size()
				? hash_aggregate->group_names[idx]
				: ExprColumnName(grp_expr, "group" + std::to_string(idx + 1));
		hash_aggregate->outputs.push_back(OutputColumn{
			ColumnBinding{op.group_index, ProjectionIndex{idx}},
			ExprTableName(grp_expr, "group"),
			std::move(column_name),
			grp_expr ? grp_expr->return_type : core::LogicalType::Invalid()});
	}
	for (size_t idx = 0; idx < hash_aggregate->expressions.size(); ++idx) {
		Expression *agg_expr = hash_aggregate->expressions[idx];
		std::string column_name =
			idx < hash_aggregate->aggregate_names.size()
				? hash_aggregate->aggregate_names[idx]
				: "agg" + std::to_string(idx + 1);
		hash_aggregate->outputs.push_back(OutputColumn{
			ColumnBinding{op.aggregate_index, ProjectionIndex{idx}},
			"agg",
			std::move(column_name),
			agg_expr ? agg_expr->return_type : core::LogicalType::Invalid()});
	}
	hash_aggregate->children.push_back(std::move(child));
	return hash_aggregate;
}

std::unique_ptr<PhysicalOperator> PhysicalPlanGenerator::CreatePlan(LogicalOrder &op) {
	if (op.children.size() != 1) {
		throw std::runtime_error("LogicalOrder expects one child");
	}
	auto child = CreatePlan(*op.children[0]);
	auto physical_order = std::make_unique<PhysicalOrderBy>(
		std::vector<Expression *>{}, op.estimated_cardinality);
	physical_order->orders.reserve(op.orders.size());
	physical_order->ascending.reserve(op.orders.size());
	physical_order->nulls_first.reserve(op.orders.size());
	for (auto &order : op.orders) {
		physical_order->orders.push_back(physical_order->OwnExpression(std::move(order.expression)));
		physical_order->ascending.push_back(order.ascending);
		physical_order->nulls_first.push_back(order.nulls_first);
	}
	physical_order->children.push_back(std::move(child));
	CopyPhysicalOutputs(*physical_order, *physical_order->children[0]);
	return physical_order;
}

}  // namespace yaap
