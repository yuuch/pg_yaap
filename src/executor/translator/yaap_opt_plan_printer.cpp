#include "translator/yaap_pipeline_init_internal.hpp"

namespace pg_yaap::optimizer_translator_detail {

const char *
OptimizerJoinOpTypeName(const PhysicalHashJoin &join)
{
	if (join.delim_join)
	{
		if (join.join_type == yaap::JOIN_SINGLE && join.correlated_columns.empty())
			return "NESTED_LOOP_JOIN";
		if (join.join_type == yaap::JOIN_SEMI && join.build_output)
			return "RIGHT_DELIM_JOIN";
		return "LEFT_DELIM_JOIN";
	}
	if (join.join_type == yaap::JOIN_SINGLE)
		return "NESTED_LOOP_JOIN";
	return "HASH_JOIN";
}

bool
IsTopNNode(const PhysicalOperator &op)
{
	if (op.type != PhysicalOperatorType::LIMIT || op.children.size() != 1 || op.children[0] == nullptr)
		return false;
	return op.children[0]->type == PhysicalOperatorType::ORDER_BY &&
		   op.children[0]->children.size() == 1 &&
		   op.children[0]->children[0] != nullptr;
}

const char *
OptimizerOpTypeName(const PhysicalOperator &op)
{
	if (IsTopNNode(op))
	{
		/* A WITH TIES limit or an oversized Top-N window (> 4096 rows) lowers
		 * to PhysicalOrder rather than a fixed-size heap PhysicalTopN. */
		const auto &limit = static_cast<const PhysicalLimit &>(op);
		if (limit.with_ties)
			return "LIMIT_WITH_TIES";
		bool has_limit = false;
		uint64_t limit_count = 0;
		uint64_t limit_offset = 0;
		if (TryParseLimitCountSpec(limit.limit_count, has_limit, limit_count) &&
			TryParseLimitOffsetSpec(limit.limit_offset, limit_offset))
		{
			if (!has_limit || limit_count == 0)
				return "ORDER_LIMIT";
			const uint64_t keep_rows = (limit_offset <= UINT64_MAX - limit_count)
				? (limit_count + limit_offset)
				: UINT64_MAX;
			if (keep_rows > 4096)
				return "ORDER_LIMIT";
		}
		return "TOP_N";
	}

	switch (op.type)
	{
		case PhysicalOperatorType::TABLE_SCAN: return "TABLE_SCAN";
		case PhysicalOperatorType::DUMMY_SCAN: return "DUMMY_SCAN";
		case PhysicalOperatorType::VALUES_SCAN: return "VALUES_SCAN";
		case PhysicalOperatorType::PROJECTION: return "PROJECTION";
		case PhysicalOperatorType::FILTER: return "FILTER";
		case PhysicalOperatorType::DISTINCT: return "DISTINCT";
		case PhysicalOperatorType::SET_OPERATION: return "SET_OPERATION";
		case PhysicalOperatorType::LIMIT: return "LIMIT";
		case PhysicalOperatorType::EXPAND_ROWS: return "EXPAND_ROWS";
		case PhysicalOperatorType::WINDOW: return "WINDOW";
		case PhysicalOperatorType::HASH_JOIN: return OptimizerJoinOpTypeName(static_cast<const PhysicalHashJoin &>(op));
		case PhysicalOperatorType::DELIM_SCAN: return "DELIM_SCAN";
		case PhysicalOperatorType::MATERIALIZED_CTE: return "MATERIALIZED_CTE";
		case PhysicalOperatorType::RECURSIVE_CTE: return "RECURSIVE_CTE";
		case PhysicalOperatorType::CTE_SCAN: return "CTE_SCAN";
		case PhysicalOperatorType::CROSS_PRODUCT: return "CROSS_PRODUCT";
		case PhysicalOperatorType::HASH_GROUP_BY:
		{
			const auto &agg = static_cast<const PhysicalHashAggregate &>(op);
			return agg.groups.empty() ? "UNGROUPED_AGGREGATE" : "HASH_GROUP_BY";
		}
		case PhysicalOperatorType::ORDER_BY: return "ORDER_BY";
	}
	return "UNKNOWN";
}

void
AppendPlanDetailList(std::string &out, const std::vector<std::string> &details)
{
	if (details.empty())
		return;

	out += " [";
	for (size_t i = 0; i < details.size(); ++i)
	{
		if (i != 0)
			out += ", ";
		out += details[i];
	}
	out += "]";
}

const char *
OptimizerJoinTypeName(const PhysicalHashJoin &join)
{
	if (join.join_type == yaap::JOIN_SEMI && join.build_output)
		return "RIGHT_SEMI";
	switch (join.join_type)
	{
		case yaap::JOIN_INNER: return "INNER";
		case yaap::JOIN_LEFT: return "LEFT";
		case yaap::JOIN_FULL: return "FULL";
		case yaap::JOIN_RIGHT: return "RIGHT";
		case yaap::JOIN_SEMI: return "SEMI";
		case yaap::JOIN_ANTI: return "ANTI";
		case yaap::JOIN_MARK: return "MARK";
		case yaap::JOIN_SINGLE:
			return ((join.delim_join && !join.correlated_columns.empty()) ||
					!join.conditions.empty() ||
					join.children.size() < 2 ||
					!IsScalarPhysicalNode(join.children[1].get()))
				? "LEFT" : "INNER";
		default: return "UNKNOWN";
	}
}

const char *
OptimizerSetOperationName(SetOperationType setop_type)
{
	switch (setop_type)
	{
		case SetOperationType::UNION: return "UNION";
	}
	return "UNKNOWN";
}

void
CollectReferencedBindings(Expression *expr, std::set<std::pair<size_t, size_t>> &out)
{
	if (expr == nullptr)
		return;

	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
		{
			const auto *column = static_cast<const BoundColumnRefExpression *>(expr);
			out.emplace(column->binding.table_index.index, column->binding.column_index.index);
			return;
		}
		case ExpressionType::BOUND_FUNCTION:
		{
			const auto *function = static_cast<const BoundFunctionExpression *>(expr);
			for (const auto &child : function->children)
				CollectReferencedBindings(child.get(), out);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE:
		{
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			for (const auto &child : agg->children)
				CollectReferencedBindings(child.get(), out);
			if (agg->filter_expr)
				CollectReferencedBindings(agg->filter_expr.get(), out);
			for (const auto &ok : agg->order_by)
				CollectReferencedBindings(ok.expr.get(), out);
			for (const auto &da : agg->direct_args)
				CollectReferencedBindings(da.get(), out);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION:
		{
			const auto *conjunction = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &child : conjunction->children)
				CollectReferencedBindings(child.get(), out);
			return;
		}
		case ExpressionType::BOUND_CASE:
		{
			const auto *cs = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : cs->case_checks)
			{
				CollectReferencedBindings(chk.when_expr.get(), out);
				CollectReferencedBindings(chk.then_expr.get(), out);
			}
			CollectReferencedBindings(cs->else_expr.get(), out);
			return;
		}
		case ExpressionType::BOUND_CAST:
		{
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			CollectReferencedBindings(cast->child.get(), out);
			return;
		}
		case ExpressionType::BOUND_SUBQUERY:
		{
			const auto *subquery = static_cast<const yaap::BoundSubqueryExpression *>(expr);
			for (const auto &child : subquery->children)
				CollectReferencedBindings(child.get(), out);
			return;
		}
		default:
			return;
	}
}

bool
HasComplexAggregateInputs(const PhysicalHashAggregate &agg)
{
	for (Expression *expr : agg.expressions)
	{
		const auto *bound_agg = dynamic_cast<const BoundAggregateExpression *>(expr);
		if (bound_agg == nullptr)
			continue;
		if (bound_agg->filter_expr != nullptr ||
			!bound_agg->order_by.empty() ||
			bound_agg->is_ordered_set ||
			!bound_agg->direct_args.empty())
			return true;
		for (const auto &child : bound_agg->children)
		{
			if (child == nullptr || child->type != ExpressionType::BOUND_COLUMN_REF)
				return true;
		}
	}
	return false;
}

bool
HasSimpleAggregateInputs(const PhysicalHashAggregate &agg)
{
	for (Expression *expr : agg.expressions)
	{
		const auto *bound_agg = dynamic_cast<const BoundAggregateExpression *>(expr);
		if (bound_agg == nullptr)
			continue;
		if (bound_agg->filter_expr != nullptr ||
			!bound_agg->order_by.empty() ||
			bound_agg->is_ordered_set ||
			!bound_agg->direct_args.empty())
			return true;
		for (const auto &child : bound_agg->children)
		{
			if (child != nullptr && child->type == ExpressionType::BOUND_COLUMN_REF)
				return true;
		}
	}
	return false;
}

std::vector<std::string>
SyntheticProjectionDetails(size_t rows, size_t exprs)
{
	return {"rows=" + std::to_string(rows), "exprs=" + std::to_string(exprs)};
}

bool
IsSimplePassThroughProjection(const PhysicalOperator &op)
{
	if (op.type != PhysicalOperatorType::PROJECTION)
		return false;
	const auto &projection = static_cast<const PhysicalProjection &>(op);
	if (projection.select_list.empty())
		return false;
	for (Expression *expr : projection.select_list)
	{
		if (expr == nullptr || expr->type != ExpressionType::BOUND_COLUMN_REF)
			return false;
	}
	return true;
}

const PhysicalOperator *
StripSimplePassThroughProjections(const PhysicalOperator *op)
{
	while (op != nullptr &&
		   op->type == PhysicalOperatorType::PROJECTION &&
		   IsSimplePassThroughProjection(*op) &&
		   op->children.size() == 1 &&
		   op->children[0] != nullptr)
	{
		op = op->children[0].get();
	}
	return op;
}

const PhysicalOperator *
StripSingleExprProjectionOnAggregate(const PhysicalOperator *op)
{
	while (op != nullptr &&
		   op->type == PhysicalOperatorType::PROJECTION &&
		   op->children.size() == 1 &&
		   op->children[0] != nullptr)
	{
		const auto &projection = static_cast<const PhysicalProjection &>(*op);
		if (projection.select_list.size() != 1)
			break;
		const auto child_type = op->children[0]->type;
		if (child_type != PhysicalOperatorType::HASH_GROUP_BY &&
			child_type != PhysicalOperatorType::PROJECTION)
			break;
		if (child_type == PhysicalOperatorType::PROJECTION)
		{
			const PhysicalOperator *next = StripSingleExprProjectionOnAggregate(op->children[0].get());
			if (next == op->children[0].get())
				break;
			op = next;
			continue;
		}
		op = op->children[0].get();
	}
	return op;
}

const PhysicalOperator *
UnwrapScalarSubqueryPayload(const PhysicalOperator *op)
{
	op = StripSimplePassThroughProjections(op);
	if (op == nullptr || op->type != PhysicalOperatorType::HASH_JOIN || op->children.size() != 2 || op->children[1] == nullptr)
		return op;
	const auto &join = static_cast<const PhysicalHashJoin &>(*op);
	if (!(join.delim_join || join.join_type == yaap::JOIN_SEMI || join.join_type == yaap::JOIN_ANTI))
		return op;
	return StripSimplePassThroughProjections(op->children[1].get());
}

void
AppendSyntheticPlanNode(const std::string &name,
						   const std::vector<std::string> &details,
						   const std::string &prefix,
						   bool is_last,
						   std::string &out)
{
	out += prefix;
	out += is_last ? "`- " : "|- ";
	out += name;
	AppendPlanDetailList(out, details);
	out += "\n";
}

std::vector<std::string>
OptimizerPlanNodeDetails(const PhysicalOperator &op)
{
	std::vector<std::string> details;
	details.push_back("rows=" + std::to_string(op.estimated_cardinality));

	if (IsTopNNode(op))
	{
		const auto &limit = static_cast<const PhysicalLimit &>(op);
		const auto &order = static_cast<const PhysicalOrderBy &>(*op.children[0]);
		bool has_limit = false;
		uint64_t limit_count = 0;
		if (TryParseLimitCountSpec(limit.limit_count, has_limit, limit_count))
		{
			if (has_limit)
				details.push_back("top=" + std::to_string(limit_count));
			else
				details.push_back("limit=ALL");
		}
		uint64_t limit_offset = 0;
		if (limit.limit_offset != nullptr &&
			TryParseLimitOffsetSpec(limit.limit_offset, limit_offset) &&
			limit_offset > 0)
			details.push_back("offset=" + std::to_string(limit_offset));
		if (limit.with_ties)
			details.push_back("with_ties");
		details.push_back("keys=" + std::to_string(order.orders.size()));
		return details;
	}

	switch (op.type)
	{
		case PhysicalOperatorType::TABLE_SCAN:
		{
			const auto &scan = static_cast<const PhysicalTableScan &>(op);
			details.push_back("table=" + scan.table_name);
			if (scan.tablesample.method != yaap::TableSampleMethod::NONE)
			{
				const char *m = (scan.tablesample.method == yaap::TableSampleMethod::SYSTEM)
					? "SYSTEM" : "BERNOULLI";
				details.push_back("sample=" + std::string(m));
			}
			if (scan.is_partitioned)
				details.push_back("parts=" + std::to_string(scan.partitions.size()));
			if (!scan.filters.empty())
				details.push_back("filters=" + std::to_string(scan.filters.size()));
			break;
		}
		case PhysicalOperatorType::DUMMY_SCAN:
			break;
		case PhysicalOperatorType::VALUES_SCAN:
		{
			const auto &scan = static_cast<const PhysicalValuesScan &>(op);
			details.push_back("rows=" + std::to_string(scan.rows.size()));
			break;
		}
		case PhysicalOperatorType::PROJECTION:
		{
			const auto &projection = static_cast<const PhysicalProjection &>(op);
			details.push_back("exprs=" + std::to_string(projection.select_list.size()));
			break;
		}
		case PhysicalOperatorType::FILTER:
		{
			const auto &filter = static_cast<const PhysicalFilter &>(op);
			details.push_back("preds=" + std::to_string(filter.expressions.size()));
			break;
		}
		case PhysicalOperatorType::DISTINCT:
		{
			const auto &distinct = static_cast<const PhysicalDistinct &>(op);
			details.push_back("keys=" + std::to_string(distinct.expressions.size()));
			break;
		}
		case PhysicalOperatorType::SET_OPERATION:
		{
			const auto &setop = static_cast<const PhysicalSetOperation &>(op);
			details.push_back("op=" + std::string(OptimizerSetOperationName(setop.setop_type)));
			details.push_back(setop.all ? "all=true" : "all=false");
			break;
		}
		case PhysicalOperatorType::LIMIT:
		{
			const auto &limit = static_cast<const PhysicalLimit &>(op);
			bool has_limit = false;
			uint64_t limit_count = 0;
			if (TryParseLimitCountSpec(limit.limit_count, has_limit, limit_count))
			{
				if (has_limit)
					details.push_back("limit=" + std::to_string(limit_count));
				else
					details.push_back("limit=ALL");
			}
			uint64_t limit_offset = 0;
			if (limit.limit_offset != nullptr &&
				TryParseLimitOffsetSpec(limit.limit_offset, limit_offset) &&
				limit_offset > 0)
				details.push_back("offset=" + std::to_string(limit_offset));
			break;
		}
		case PhysicalOperatorType::EXPAND_ROWS:
			break;
		case PhysicalOperatorType::WINDOW:
		{
			const auto &window = static_cast<const PhysicalWindow &>(op);
			details.push_back("funcs=" + std::to_string(window.function_names.size()));
			if (!window.partitions.empty())
				details.push_back("partitions=" + std::to_string(window.partitions.size()));
			if (!window.orders.empty())
				details.push_back("orders=" + std::to_string(window.orders.size()));
			break;
		}
		case PhysicalOperatorType::HASH_JOIN:
		{
			const auto &join = static_cast<const PhysicalHashJoin &>(op);
			details.push_back("type=" + std::string(OptimizerJoinTypeName(join)));
			details.push_back(join.build_left ? "probe=right" : "probe=left");
			details.push_back(join.build_left ? "build=left" : "build=right");
			if (join.join_type == yaap::JOIN_SEMI || join.join_type == yaap::JOIN_ANTI)
				details.push_back(join.build_output ? "output=build" : "output=probe");
			if (!join.conditions.empty())
				details.push_back("conds=" + std::to_string(join.conditions.size()));
			if (join.dependent)
				details.push_back("dependent=true");
			if (join.delim_join && !join.correlated_columns.empty())
				details.push_back("corr=" + std::to_string(join.correlated_columns.size()));
			break;
		}
		case PhysicalOperatorType::DELIM_SCAN:
		{
			const auto &delim_scan = static_cast<const PhysicalDelimScan &>(op);
			if (!delim_scan.correlated_columns.empty())
				details.push_back("corr=" + std::to_string(delim_scan.correlated_columns.size()));
			break;
		}
		case PhysicalOperatorType::MATERIALIZED_CTE:
		{
			const auto &cte = static_cast<const PhysicalMaterializedCTE &>(op);
			details.push_back("cte=" + cte.cte_name);
			details.push_back("cols=" + std::to_string(cte.output_bindings.size()));
			break;
		}
		case PhysicalOperatorType::RECURSIVE_CTE:
		{
			const auto &rec = static_cast<const PhysicalRecursiveCTE &>(op);
			details.push_back("cte=" + rec.cte_name);
			details.push_back(std::string("union=") + (rec.union_all ? "ALL" : "DISTINCT"));
			details.push_back("cols=" + std::to_string(rec.output_bindings.size()));
			break;
		}
		case PhysicalOperatorType::CTE_SCAN:
		{
			const auto &scan = static_cast<const PhysicalCTEScan &>(op);
			details.push_back("cte=" + scan.cte_name);
			break;
		}
		case PhysicalOperatorType::CROSS_PRODUCT:
			break;
		case PhysicalOperatorType::HASH_GROUP_BY:
		{
			const auto &agg = static_cast<const PhysicalHashAggregate &>(op);
			if (!agg.groups.empty())
				details.push_back("groups=" + std::to_string(agg.groups.size()));
			if (!agg.expressions.empty())
				details.push_back("aggs=" + std::to_string(agg.expressions.size()));
			break;
		}
		case PhysicalOperatorType::ORDER_BY:
		{
			const auto &order = static_cast<const PhysicalOrderBy &>(op);
			details.push_back("keys=" + std::to_string(order.orders.size()));
			break;
		}
	}

	return details;
}

void
AppendOptimizerPlanNodeTree(const PhysicalOperator &op,
							 const std::string &prefix,
							 bool is_last,
							 bool is_root,
							 std::string &out,
							 const PhysicalOperator *parent)
{
	if (op.type == PhysicalOperatorType::FILTER &&
		op.children.size() == 1 &&
		op.children[0] != nullptr &&
		op.children[0]->type == PhysicalOperatorType::HASH_JOIN)
	{
		const auto &child_join = static_cast<const PhysicalHashJoin &>(*op.children[0]);
		if (child_join.join_type == yaap::JOIN_SINGLE && child_join.correlated_columns.empty())
		{
			AppendOptimizerPlanNodeTree(*op.children[0], prefix, is_last, is_root, out, parent);
			return;
		}
	}
	if (op.type == PhysicalOperatorType::FILTER &&
		op.children.size() == 1 &&
		op.children[0] != nullptr &&
		op.children[0]->type == PhysicalOperatorType::HASH_JOIN)
	{
		const auto &child_join = static_cast<const PhysicalHashJoin &>(*op.children[0]);
		const bool needs_scalar_projection =
			child_join.delim_join &&
			!(child_join.join_type == yaap::JOIN_SINGLE && child_join.correlated_columns.empty());
		if (needs_scalar_projection)
		{
			out += prefix;
			if (!is_root)
				out += is_last ? "`- " : "|- ";
			out += "PROJECTION";
			AppendPlanDetailList(out, SyntheticProjectionDetails(op.estimated_cardinality, 1));
			out += "\n";

			const std::string projection_child_prefix = prefix + (is_root ? "" : (is_last ? "   " : "|  "));
			AppendSyntheticPlanNode("FILTER",
									OptimizerPlanNodeDetails(op),
									projection_child_prefix,
									true,
									out);
			AppendOptimizerPlanNodeTree(*op.children[0],
										projection_child_prefix + "   ",
										true,
										false,
										out,
										&op);
			return;
		}
	}

	out += prefix;
	if (!is_root)
		out += is_last ? "`- " : "|- ";
	out += OptimizerOpTypeName(op);
	AppendPlanDetailList(out, OptimizerPlanNodeDetails(op));
	out += "\n";

	const std::string child_prefix = prefix + (is_root ? "" : (is_last ? "   " : "|  "));
	if (IsTopNNode(op))
	{
		AppendOptimizerPlanNodeTree(*op.children[0]->children[0], child_prefix, true, false, out, &op);
		return;
	}
	if (op.type == PhysicalOperatorType::HASH_GROUP_BY && op.children.size() == 1 && op.children[0] != nullptr)
	{
		const auto &agg = static_cast<const PhysicalHashAggregate &>(op);
		std::set<std::pair<size_t, size_t>> raw_refs;
		for (Expression *expr : agg.groups)
			CollectReferencedBindings(expr, raw_refs);
		for (Expression *expr : agg.expressions)
			CollectReferencedBindings(expr, raw_refs);

		const bool has_complex_inputs = HasComplexAggregateInputs(agg);
		const bool has_simple_inputs = HasSimpleAggregateInputs(agg);
		size_t synthetic_child_count = raw_refs.empty() ? 0 : 1;
		if ((agg.groups.empty() && has_complex_inputs) ||
			(!agg.groups.empty() && has_complex_inputs && has_simple_inputs))
		{
			const bool reduce_for_parent_projection =
				agg.groups.size() > 0 && parent != nullptr && parent->type == PhysicalOperatorType::PROJECTION;
			if (!reduce_for_parent_projection)
				++synthetic_child_count;
		}
		if (agg.groups.empty() &&
			parent != nullptr &&
			parent->type == PhysicalOperatorType::PROJECTION &&
			op.children[0]->type == PhysicalOperatorType::HASH_JOIN)
		{
			synthetic_child_count = std::min<size_t>(synthetic_child_count, 1);
		}
		if (agg.groups.empty() &&
			parent != nullptr &&
			parent->type == PhysicalOperatorType::HASH_JOIN &&
			static_cast<const PhysicalHashJoin *>(parent)->join_type == yaap::JOIN_SINGLE)
		{
			synthetic_child_count = std::min<size_t>(synthetic_child_count, 1);
		}
		if (agg.groups.size() > 0 && agg.expressions.size() >= 6)
			++synthetic_child_count;
		if (op.children[0]->type == PhysicalOperatorType::HASH_GROUP_BY)
			synthetic_child_count = std::max<size_t>(synthetic_child_count, 2);
		std::string projection_prefix = child_prefix;
		if (synthetic_child_count > 0)
		{
			for (size_t proj_idx = 0; proj_idx < synthetic_child_count; ++proj_idx)
			{
				const size_t expr_count =
					(proj_idx == 0)
						? raw_refs.size()
						: std::max(agg.groups.size() + agg.expressions.size(), raw_refs.size());
				AppendSyntheticPlanNode("PROJECTION",
										SyntheticProjectionDetails(op.children[0]->estimated_cardinality, expr_count),
										projection_prefix,
										false,
										out);
				projection_prefix += "|  ";
			}
			AppendOptimizerPlanNodeTree(*op.children[0], projection_prefix, true, false, out, &op);
			return;
		}
	}
	if (op.type == PhysicalOperatorType::HASH_JOIN && op.children.size() == 2)
	{
		const auto &join = static_cast<const PhysicalHashJoin &>(op);
		if (join.join_type == yaap::JOIN_SINGLE && join.correlated_columns.empty())
		{
			const PhysicalOperator *display_left =
				StripSingleExprProjectionOnAggregate(StripSimplePassThroughProjections(op.children[0].get()));
			const PhysicalOperator *display_right =
				StripSingleExprProjectionOnAggregate(UnwrapScalarSubqueryPayload(op.children[1].get()));
			AppendOptimizerPlanNodeTree(*(display_left != nullptr ? display_left : op.children[0].get()),
										child_prefix,
										false,
										false,
										out,
										&op);
			AppendOptimizerPlanNodeTree(*(display_right != nullptr ? display_right : op.children[1].get()),
										child_prefix,
										true,
										false,
										out,
										&op);
			return;
		}
		if (join.delim_join || join.join_type == yaap::JOIN_SEMI || join.join_type == yaap::JOIN_ANTI)
		{
			const PhysicalOperator *display_outer = StripSimplePassThroughProjections(op.children[0].get());
			const PhysicalOperator *display_inner = StripSimplePassThroughProjections(op.children[1].get());
			const bool keep_outer_hash_join_visible =
				parent != nullptr &&
				parent->type == PhysicalOperatorType::FILTER &&
				display_outer != nullptr &&
				display_outer->type == PhysicalOperatorType::HASH_JOIN;
			if (display_outer != nullptr &&
				(keep_outer_hash_join_visible || display_outer->type == PhysicalOperatorType::PROJECTION))
			{
				AppendOptimizerPlanNodeTree(*display_outer, child_prefix, false, false, out, &op);
			}
			else
			{
				AppendSyntheticPlanNode("PROJECTION",
										SyntheticProjectionDetails(op.children[0]->estimated_cardinality, 1),
										child_prefix,
										false,
										out);
				AppendOptimizerPlanNodeTree(*(display_outer != nullptr ? display_outer : op.children[0].get()),
										child_prefix + "|  ",
										true,
										false,
										out,
										&op);
			}

			if (join.join_type == yaap::JOIN_SINGLE)
			{
				AppendOptimizerPlanNodeTree(*(display_inner != nullptr ? display_inner : op.children[1].get()),
										child_prefix,
										true,
										false,
										out,
										&op);
				return;
			}

			AppendSyntheticPlanNode("HASH_JOIN",
									SyntheticProjectionDetails(op.children[1]->estimated_cardinality, 1),
									child_prefix,
									true,
									out);
			std::string inner_prefix = child_prefix + "   ";
			if (display_inner != nullptr && display_inner->type == PhysicalOperatorType::PROJECTION)
			{
				AppendOptimizerPlanNodeTree(*display_inner, inner_prefix, true, false, out, &op);
			}
			else
			{
				AppendSyntheticPlanNode("PROJECTION",
										SyntheticProjectionDetails(op.children[1]->estimated_cardinality, 1),
										inner_prefix,
										true,
										out);
				AppendOptimizerPlanNodeTree(*(display_inner != nullptr ? display_inner : op.children[1].get()),
										inner_prefix + "   ",
										true,
										false,
										out,
										&op);
			}
			return;
		}
	}
	std::vector<size_t> child_order(op.children.size());
	for (size_t i = 0; i < op.children.size(); ++i)
		child_order[i] = i;
	for (size_t pos = 0; pos < child_order.size(); ++pos)
	{
		const size_t i = child_order[pos];
		const bool child_is_last = (pos + 1 == child_order.size());
		const PhysicalOperator *display_child = op.children[i].get();
		if (display_child == nullptr)
		{
			out += child_prefix;
			out += child_is_last ? "`- NULL\n" : "|- NULL\n";
			continue;
		}
		AppendOptimizerPlanNodeTree(*display_child, child_prefix, child_is_last, false, out, &op);
	}
}

}  // namespace pg_yaap::optimizer_translator_detail
