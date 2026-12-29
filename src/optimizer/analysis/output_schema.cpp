#include "optimizer/analysis/output_schema.hpp"

#include <algorithm>
#include <utility>

namespace yaap {

void
CollectOutputTables(const LogicalOperator *op, std::set<size_t> &table_indexes)
{
	if (op == nullptr)
		return;

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_GET:
			table_indexes.insert(static_cast<const LogicalGet *>(op)->table_index.index);
			return;
		case LogicalOperatorType::LOGICAL_DUMMY:
			table_indexes.insert(static_cast<const LogicalDummyScan *>(op)->table_index.index);
			return;
		case LogicalOperatorType::LOGICAL_VALUES:
			table_indexes.insert(static_cast<const LogicalValues *>(op)->table_index.index);
			return;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			table_indexes.insert(static_cast<const LogicalProjection *>(op)->table_index.index);
			for (const auto &child : op->children)
				CollectOutputTables(child.get(), table_indexes);
			return;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *agg = static_cast<const LogicalAggregate *>(op);
			table_indexes.insert(agg->group_index.index);
			table_indexes.insert(agg->aggregate_index.index);
			for (const auto &child : op->children)
				CollectOutputTables(child.get(), table_indexes);
			return;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
			table_indexes.insert(static_cast<const LogicalSetOperation *>(op)->table_index.index);
			for (const auto &child : op->children)
				CollectOutputTables(child.get(), table_indexes);
			return;
		case LogicalOperatorType::LOGICAL_DISTINCT:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_WINDOW:
		case LogicalOperatorType::LOGICAL_LIMIT:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			for (const auto &child : op->children)
				CollectOutputTables(child.get(), table_indexes);
			if (op->type == LogicalOperatorType::LOGICAL_WINDOW)
				table_indexes.insert(static_cast<const LogicalWindow *>(op)->table_index.index);
			return;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			const auto *join = static_cast<const LogicalComparisonJoin *>(op);
			if (join->mark_index.has_value())
				table_indexes.insert(join->mark_index->index);
			for (const auto &child : op->children)
				CollectOutputTables(child.get(), table_indexes);
			return;
		}
		case LogicalOperatorType::LOGICAL_DELIM_GET:
			table_indexes.insert(static_cast<const LogicalDelimGet *>(op)->table_index.index);
			return;
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			if (op->children.size() == 2)
				CollectOutputTables(op->children[1].get(), table_indexes);
			return;
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			if (op->children.size() == 3)
				CollectOutputTables(op->children[2].get(), table_indexes);
			return;
		case LogicalOperatorType::LOGICAL_CTE_REF:
			table_indexes.insert(static_cast<const LogicalCTERef *>(op)->table_index.index);
			return;
		default:
			for (const auto &child : op->children)
				CollectOutputTables(child.get(), table_indexes);
			return;
	}
}

void
CollectExposedOutputTables(const LogicalOperator *op, std::set<size_t> &out)
{
	if (op == nullptr)
		return;

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_GET:
			out.insert(static_cast<const LogicalGet *>(op)->table_index.index);
			return;
		case LogicalOperatorType::LOGICAL_DUMMY:
			out.insert(static_cast<const LogicalDummyScan *>(op)->table_index.index);
			return;
		case LogicalOperatorType::LOGICAL_VALUES:
			out.insert(static_cast<const LogicalValues *>(op)->table_index.index);
			return;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			out.insert(static_cast<const LogicalProjection *>(op)->table_index.index);
			return;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *agg = static_cast<const LogicalAggregate *>(op);
			out.insert(agg->group_index.index);
			out.insert(agg->aggregate_index.index);
			return;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
			out.insert(static_cast<const LogicalSetOperation *>(op)->table_index.index);
			return;
		case LogicalOperatorType::LOGICAL_DELIM_GET:
			out.insert(static_cast<const LogicalDelimGet *>(op)->table_index.index);
			return;
		case LogicalOperatorType::LOGICAL_CTE_REF:
			out.insert(static_cast<const LogicalCTERef *>(op)->table_index.index);
			return;
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			if (op->children.size() == 2 && op->children[1])
				CollectExposedOutputTables(op->children[1].get(), out);
			return;
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			if (op->children.size() == 3 && op->children[2])
				CollectExposedOutputTables(op->children[2].get(), out);
			return;
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto *win = static_cast<const LogicalWindow *>(op);
			if (!win->children.empty() && win->children[0])
				CollectExposedOutputTables(win->children[0].get(), out);
			out.insert(win->table_index.index);
			return;
		}
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_DISTINCT:
		case LogicalOperatorType::LOGICAL_LIMIT:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			if (!op->children.empty() && op->children[0])
				CollectExposedOutputTables(op->children[0].get(), out);
			return;
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			for (const auto &ch : op->children)
				CollectExposedOutputTables(ch.get(), out);
			return;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			const auto *join = static_cast<const LogicalComparisonJoin *>(op);
			if (!join->children.empty() && join->children[0])
				CollectExposedOutputTables(join->children[0].get(), out);
			if (join->mark_index.has_value())
				out.insert(join->mark_index->index);
			if (join->join_type != JOIN_SEMI &&
				join->join_type != JOIN_ANTI &&
				join->join_type != JOIN_MARK &&
				join->children.size() >= 2 &&
				join->children[1])
			{
				CollectExposedOutputTables(join->children[1].get(), out);
			}
			return;
		}
		default:
			for (const auto &ch : op->children)
				CollectExposedOutputTables(ch.get(), out);
			return;
	}
}

bool
TryCollectLogicalOutputs(const LogicalOperator *op,
						 std::vector<LogicalOutputColumn> &out,
						 bool respect_projected_columns)
{
	out.clear();
	if (op == nullptr)
		return false;

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			const auto *proj = static_cast<const LogicalProjection *>(op);
			out.reserve(proj->expressions.size());
			for (size_t i = 0; i < proj->expressions.size(); ++i)
			{
				LogicalOutputColumn d;
				d.binding = ColumnBinding{proj->table_index, ProjectionIndex{i}};
				d.name = i < proj->output_names.size()
					? proj->output_names[i]
					: (respect_projected_columns ? std::string{} : ("col" + std::to_string(i + 1)));
				d.type = proj->expressions[i]
					? proj->expressions[i]->return_type
					: core::LogicalType::Invalid();
				out.push_back(std::move(d));
			}
			return respect_projected_columns || !out.empty();
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *agg = static_cast<const LogicalAggregate *>(op);
			out.reserve(agg->groups.size() + agg->expressions.size());
			for (size_t i = 0; i < agg->groups.size(); ++i)
			{
				LogicalOutputColumn d;
				d.binding = ColumnBinding{agg->group_index, ProjectionIndex{i}};
				d.name = i < agg->group_names.size()
					? agg->group_names[i]
					: ("grp" + std::to_string(i + 1));
				d.type = agg->groups[i]
					? agg->groups[i]->return_type
					: core::LogicalType::Invalid();
				out.push_back(std::move(d));
			}
			for (size_t i = 0; i < agg->expressions.size(); ++i)
			{
				LogicalOutputColumn d;
				d.binding = ColumnBinding{agg->aggregate_index, ProjectionIndex{i}};
				d.name = i < agg->aggregate_names.size()
					? agg->aggregate_names[i]
					: ("agg" + std::to_string(i + 1));
				d.type = agg->expressions[i]
					? agg->expressions[i]->return_type
					: core::LogicalType::Invalid();
				out.push_back(std::move(d));
			}
			return !out.empty();
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION: {
			const auto *setop = static_cast<const LogicalSetOperation *>(op);
			out.reserve(setop->output_names.size());
			for (size_t i = 0; i < setop->output_names.size(); ++i)
			{
				LogicalOutputColumn d;
				d.binding = ColumnBinding{setop->table_index, ProjectionIndex{i}};
				d.name = setop->output_names[i];
				d.type = i < setop->output_types.size()
					? setop->output_types[i]
					: core::LogicalType::Invalid();
				out.push_back(std::move(d));
			}
			return !out.empty();
		}
		case LogicalOperatorType::LOGICAL_GET: {
			const auto *get = static_cast<const LogicalGet *>(op);
			if (respect_projected_columns && !get->projected_columns.empty())
			{
				out.reserve(get->projected_columns.size());
				for (const auto &pc : get->projected_columns)
				{
					LogicalOutputColumn d;
					d.binding = ColumnBinding{get->table_index, pc};
					d.name = pc.index < get->output_names.size()
						? get->output_names[pc.index]
						: std::string{};
					d.type = pc.index < get->output_types.size()
						? get->output_types[pc.index].logical_type
						: core::LogicalType::Invalid();
					out.push_back(std::move(d));
				}
				return true;
			}
			const size_t ncols = respect_projected_columns
				? std::max(get->output_names.size(), get->output_types.size())
				: get->output_names.size();
			out.reserve(ncols);
			for (size_t i = 0; i < ncols; ++i)
			{
				LogicalOutputColumn d;
				d.binding = ColumnBinding{get->table_index, ProjectionIndex{i}};
				d.name = i < get->output_names.size() ? get->output_names[i] : std::string{};
				d.type = i < get->output_types.size()
					? get->output_types[i].logical_type
					: core::LogicalType::Invalid();
				out.push_back(std::move(d));
			}
			return respect_projected_columns || !out.empty();
		}
		case LogicalOperatorType::LOGICAL_VALUES: {
			const auto *vals = static_cast<const LogicalValues *>(op);
			if (respect_projected_columns && !vals->projected_columns.empty())
			{
				out.reserve(vals->projected_columns.size());
				for (const auto &pc : vals->projected_columns)
				{
					LogicalOutputColumn d;
					d.binding = ColumnBinding{vals->table_index, pc};
					d.name = pc.index < vals->output_names.size()
						? vals->output_names[pc.index]
						: std::string{};
					d.type = pc.index < vals->output_types.size()
						? vals->output_types[pc.index].logical_type
						: core::LogicalType::Invalid();
					out.push_back(std::move(d));
				}
				return true;
			}
			const size_t ncols = respect_projected_columns
				? std::max(vals->output_names.size(), vals->output_types.size())
				: vals->output_types.size();
			out.reserve(ncols);
			for (size_t i = 0; i < ncols; ++i)
			{
				LogicalOutputColumn d;
				d.binding = ColumnBinding{vals->table_index, ProjectionIndex{i}};
				d.name = i < vals->output_names.size()
					? vals->output_names[i]
					: (respect_projected_columns ? std::string{} : ("column" + std::to_string(i + 1)));
				d.type = i < vals->output_types.size()
					? vals->output_types[i].logical_type
					: core::LogicalType::Invalid();
				out.push_back(std::move(d));
			}
			return respect_projected_columns || !out.empty();
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto *win = static_cast<const LogicalWindow *>(op);
			if (win->children.size() != 1 ||
				!TryCollectLogicalOutputs(win->children[0].get(), out, respect_projected_columns))
			{
				return false;
			}
			const size_t wcols = respect_projected_columns
				? std::max(win->function_names.size(), win->window_exprs.size())
				: win->function_names.size();
			for (size_t i = 0; i < wcols; ++i)
			{
				LogicalOutputColumn d;
				d.binding = ColumnBinding{win->table_index, ProjectionIndex{i}};
				d.name = i < win->output_names.size()
					? win->output_names[i]
					: (respect_projected_columns ? std::string{} : ("window" + std::to_string(i + 1)));
				d.type = i < win->window_exprs.size()
					? win->window_exprs[i].return_type
					: core::LogicalType::Invalid();
				out.push_back(std::move(d));
			}
			return respect_projected_columns || !out.empty();
		}
		case LogicalOperatorType::LOGICAL_CTE_REF: {
			const auto *cte = static_cast<const LogicalCTERef *>(op);
			out.reserve(cte->output_names.size());
			for (size_t i = 0; i < cte->output_names.size(); ++i)
			{
				LogicalOutputColumn d;
				d.binding = ColumnBinding{cte->table_index, ProjectionIndex{i}};
				d.name = cte->output_names[i];
				d.type = i < cte->output_types.size()
					? cte->output_types[i].logical_type
					: core::LogicalType::Invalid();
				out.push_back(std::move(d));
			}
			return !out.empty();
		}
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_DISTINCT:
		case LogicalOperatorType::LOGICAL_LIMIT:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			return op->children.size() == 1 &&
				   TryCollectLogicalOutputs(op->children[0].get(), out, respect_projected_columns);
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			return op->children.size() == 2 &&
				   TryCollectLogicalOutputs(op->children[1].get(), out, respect_projected_columns);
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			return op->children.size() == 3 &&
				   TryCollectLogicalOutputs(op->children[2].get(), out, respect_projected_columns);
		default:
			return false;
	}
}

bool
TryExtractBranchOutputs(const LogicalOperator *branch,
						size_t expected_cols,
						std::vector<ColumnBinding> &out_bindings,
						std::vector<std::string> &out_names,
						std::vector<core::LogicalType> *out_types)
{
	out_bindings.clear();
	out_names.clear();
	if (out_types != nullptr)
		out_types->clear();

	while (branch != nullptr)
	{
		switch (branch->type)
		{
			case LogicalOperatorType::LOGICAL_FILTER:
			case LogicalOperatorType::LOGICAL_ORDER:
			case LogicalOperatorType::LOGICAL_DISTINCT:
			case LogicalOperatorType::LOGICAL_LIMIT:
			case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
				if (branch->children.size() != 1)
					return false;
				branch = branch->children[0].get();
				continue;
			case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
				if (branch->children.size() != 2)
					return false;
				branch = branch->children[1].get();
				continue;
			case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
				if (branch->children.size() != 3)
					return false;
				branch = branch->children[2].get();
				continue;
			case LogicalOperatorType::LOGICAL_PROJECTION: {
				const auto *proj = static_cast<const LogicalProjection *>(branch);
				if (proj->expressions.size() != expected_cols)
					return false;
				out_bindings.reserve(expected_cols);
				out_names.reserve(expected_cols);
				if (out_types != nullptr)
					out_types->reserve(expected_cols);
				for (size_t i = 0; i < expected_cols; ++i)
				{
					out_bindings.push_back(ColumnBinding{proj->table_index, ProjectionIndex{i}});
					out_names.push_back(i < proj->output_names.size()
											? proj->output_names[i]
											: "col" + std::to_string(i + 1));
					if (out_types != nullptr)
					{
						out_types->push_back(proj->expressions[i]
												 ? proj->expressions[i]->return_type
												 : core::LogicalType::Invalid());
					}
				}
				return true;
			}
			case LogicalOperatorType::LOGICAL_SET_OPERATION: {
				const auto *sub = static_cast<const LogicalSetOperation *>(branch);
				if (sub->output_names.size() != expected_cols)
					return false;
				if (out_types != nullptr)
				{
					if (!sub->children.empty() && sub->children[0] != nullptr)
					{
						std::vector<ColumnBinding> sub_bindings;
						std::vector<std::string> sub_names;
						if (!TryExtractBranchOutputs(
								sub->children[0].get(), expected_cols, sub_bindings, sub_names, out_types) ||
							out_types->size() != expected_cols)
						{
							out_types->assign(expected_cols, core::LogicalType::Invalid());
						}
					}
					else
					{
						out_types->assign(expected_cols, core::LogicalType::Invalid());
					}
				}
				out_bindings.reserve(expected_cols);
				out_names.reserve(expected_cols);
				for (size_t i = 0; i < expected_cols; ++i)
				{
					out_bindings.push_back(ColumnBinding{sub->table_index, ProjectionIndex{i}});
					out_names.push_back(sub->output_names[i]);
				}
				return true;
			}
			case LogicalOperatorType::LOGICAL_CTE_REF: {
				const auto *cte_ref = static_cast<const LogicalCTERef *>(branch);
				if (cte_ref->output_names.size() != expected_cols)
					return false;
				out_bindings.reserve(expected_cols);
				out_names.reserve(expected_cols);
				if (out_types != nullptr)
					out_types->reserve(expected_cols);
				for (size_t i = 0; i < expected_cols; ++i)
				{
					out_bindings.push_back(ColumnBinding{cte_ref->table_index, ProjectionIndex{i}});
					out_names.push_back(cte_ref->output_names[i]);
					if (out_types != nullptr)
					{
						out_types->push_back(i < cte_ref->output_types.size()
												 ? cte_ref->output_types[i].logical_type
												 : core::LogicalType::Invalid());
					}
				}
				return true;
			}
			case LogicalOperatorType::LOGICAL_GET: {
				const auto *get = static_cast<const LogicalGet *>(branch);
				if (get->projected_columns.size() != expected_cols)
					return false;
				out_bindings.reserve(expected_cols);
				out_names.reserve(expected_cols);
				if (out_types != nullptr)
					out_types->reserve(expected_cols);
				for (size_t i = 0; i < expected_cols; ++i)
				{
					auto proj_idx = get->projected_columns[i];
					out_bindings.push_back(ColumnBinding{get->table_index, proj_idx});
					out_names.push_back(proj_idx.index < get->output_names.size()
											? get->output_names[proj_idx.index]
											: "col" + std::to_string(i + 1));
					if (out_types != nullptr)
					{
						out_types->push_back(proj_idx.index < get->output_types.size()
												 ? get->output_types[proj_idx.index].logical_type
												 : core::LogicalType::Invalid());
					}
				}
				return true;
			}
			case LogicalOperatorType::LOGICAL_VALUES: {
				const auto *values = static_cast<const LogicalValues *>(branch);
				const size_t n_cols = values->projected_columns.empty()
					? values->output_types.size()
					: values->projected_columns.size();
				if (n_cols != expected_cols)
					return false;
				out_bindings.reserve(expected_cols);
				out_names.reserve(expected_cols);
				if (out_types != nullptr)
					out_types->reserve(expected_cols);
				for (size_t i = 0; i < expected_cols; ++i)
				{
					auto proj_idx = values->projected_columns.empty()
						? ProjectionIndex{i}
						: values->projected_columns[i];
					out_bindings.push_back(ColumnBinding{values->table_index, proj_idx});
					out_names.push_back(proj_idx.index < values->output_names.size()
											? values->output_names[proj_idx.index]
											: "column" + std::to_string(i + 1));
					if (out_types != nullptr)
					{
						out_types->push_back(proj_idx.index < values->output_types.size()
												 ? values->output_types[proj_idx.index].logical_type
												 : core::LogicalType::Invalid());
					}
				}
				return true;
			}
			default:
				return false;
		}
	}
	return false;
}

size_t
FindMaxTableIndex(const LogicalOperator *op) noexcept
{
	if (op == nullptr)
		return 0;

	size_t max_idx = 0;
	auto bump = [&](TableIndex tidx) {
		if (tidx.index > max_idx)
			max_idx = tidx.index;
	};

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_GET:
			bump(static_cast<const LogicalGet *>(op)->table_index);
			break;
		case LogicalOperatorType::LOGICAL_DUMMY:
			bump(static_cast<const LogicalDummyScan *>(op)->table_index);
			break;
		case LogicalOperatorType::LOGICAL_VALUES:
			bump(static_cast<const LogicalValues *>(op)->table_index);
			break;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			bump(static_cast<const LogicalProjection *>(op)->table_index);
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *agg = static_cast<const LogicalAggregate *>(op);
			bump(agg->group_index);
			bump(agg->aggregate_index);
			break;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
			bump(static_cast<const LogicalSetOperation *>(op)->table_index);
			break;
		case LogicalOperatorType::LOGICAL_WINDOW:
			bump(static_cast<const LogicalWindow *>(op)->table_index);
			break;
		case LogicalOperatorType::LOGICAL_DELIM_GET:
			bump(static_cast<const LogicalDelimGet *>(op)->table_index);
			break;
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			bump(static_cast<const LogicalMaterializedCTE *>(op)->table_index);
			break;
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
			const auto *rec = static_cast<const LogicalRecursiveCTE *>(op);
			bump(rec->table_index);
			bump(rec->working_table_index);
			break;
		}
		case LogicalOperatorType::LOGICAL_CTE_REF: {
			const auto *ref = static_cast<const LogicalCTERef *>(op);
			bump(ref->table_index);
			bump(ref->cte_index);
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			const auto *join = static_cast<const LogicalComparisonJoin *>(op);
			if (join->mark_index.has_value())
				bump(*join->mark_index);
			break;
		}
		default:
			break;
	}

	for (const auto &child : op->children)
		max_idx = std::max(max_idx, FindMaxTableIndex(child.get()));
	return max_idx;
}

bool
ResolveThroughProjection(const LogicalProjection *proj,
						 const ColumnBinding &binding,
						 ColumnBinding &resolved) noexcept
{
	if (proj == nullptr || binding.table_index.index != proj->table_index.index)
	{
		resolved = binding;
		return true;
	}
	if (binding.column_index.index >= proj->expressions.size())
		return false;
	const Expression *expr =
		core::UnwrapTransparentCastExpr(proj->expressions[binding.column_index.index].get());
	if (expr == nullptr || expr->type != ExpressionType::BOUND_COLUMN_REF)
		return false;
	resolved = static_cast<const BoundColumnRefExpression *>(expr)->binding;
	return true;
}

}  // namespace yaap
