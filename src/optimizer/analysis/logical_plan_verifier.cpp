#include "optimizer/analysis/logical_plan_verifier.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/output_schema.hpp"

#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

using BindingTypeMap = std::map<BindingKey, core::LogicalType>;

[[noreturn]] void
ThrowInvariant(const char *stage_name, const std::string &msg)
{
	std::string full = "LogicalPlanVerifier";
	if (stage_name != nullptr && stage_name[0] != '\0')
	{
		full += " [";
		full += stage_name;
		full += "]";
	}
	full += ": ";
	full += msg;
	throw InternalPlanInvariantException(full);
}

std::string
FormatBinding(const BindingKey &bk)
{
	return "(" + std::to_string(bk.first) + ", " + std::to_string(bk.second) + ")";
}

bool
TypesCompatibleForBinding(const core::LogicalType &ref_type,
						  const core::LogicalType &prod_type) noexcept
{
	if (!ref_type.IsValid() || !prod_type.IsValid())
		return true;
	if (!ref_type.SameLogicalKind(prod_type))
		return false;
	if (ref_type.id == core::LogicalTypeId::DECIMAL)
		return ref_type.precision == prod_type.precision && ref_type.scale == prod_type.scale;
	return true;
}

bool
RootTypesCompatible(const core::LogicalType &expected,
					const core::LogicalType &actual) noexcept
{
	if (!expected.IsValid())
		return true;
	if (!actual.IsValid())
		return false;
	if (!TypesCompatibleForBinding(expected, actual))
		return false;
	if (expected.id == core::LogicalTypeId::BPCHAR &&
		expected.fixed_byte_len != actual.fixed_byte_len)
	{
		return false;
	}
	if (expected.IsStringLike() && expected.collation_tag != actual.collation_tag)
		return false;
	return true;
}

struct ScopedCteSchemaEntry {
	std::map<size_t, std::vector<core::LogicalType>> &map;
	size_t key;
	std::optional<std::vector<core::LogicalType>> prev;

	ScopedCteSchemaEntry(std::map<size_t, std::vector<core::LogicalType>> &m,
						 size_t k,
						 std::vector<core::LogicalType> schema)
		: map(m), key(k)
	{
		auto it = map.find(key);
		if (it != map.end())
			prev = std::move(it->second);
		map[key] = std::move(schema);
	}

	~ScopedCteSchemaEntry()
	{
		if (prev.has_value())
			map[key] = std::move(*prev);
		else
			map.erase(key);
	}
};

struct DelimScopeFrame {
	BindingTypeMap left_avail;
	size_t corr_width = 0;
	bool is_dependent_join = false;
};

struct VerifyContext {
	const char *stage_name = "";
	LogicalPlanVerifyOptions opts{};
	std::set<size_t> defined_table_indexes;
	std::map<size_t, std::vector<core::LogicalType>> active_cte_schemas;
	std::vector<DelimScopeFrame> delim_scopes;
};

struct ScopedDelimFrame {
	std::vector<DelimScopeFrame> &stack;

	ScopedDelimFrame(std::vector<DelimScopeFrame> &s, DelimScopeFrame frame)
		: stack(s)
	{
		stack.push_back(std::move(frame));
	}

	~ScopedDelimFrame()
	{
		stack.pop_back();
	}
};

void
RegisterUniqueTableIndex(VerifyContext &ctx, size_t table_index, const char *op_label)
{
	if (!ctx.defined_table_indexes.insert(table_index).second)
	{
		ThrowInvariant(ctx.stage_name,
					   std::string("duplicate TableIndex ") + std::to_string(table_index) +
						   " defined by " + op_label);
	}
}

BindingTypeMap VerifyNode(const LogicalOperator &op,
						  VerifyContext &ctx,
						  const BindingTypeMap &outer_avail);

void
VerifyExpression(const Expression *expr,
				 const BindingTypeMap &local_avail,
				 const BindingTypeMap &outer_avail,
				 VerifyContext &ctx,
				 const char *op_label)
{
	if (expr == nullptr)
		return;

	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *col = static_cast<const BoundColumnRefExpression *>(expr);
			const BindingKey bk = ToBindingKey(col->binding);
			const core::LogicalType *resolved_type = nullptr;
			auto local_it = local_avail.find(bk);
			if (local_it != local_avail.end())
			{
				resolved_type = &local_it->second;
			}
			else
			{
				auto outer_it = outer_avail.find(bk);
				if (outer_it == outer_avail.end())
				{
					ThrowInvariant(ctx.stage_name,
								   std::string("unresolved column binding ") + FormatBinding(bk) +
									   " in " + op_label);
				}
				resolved_type = &outer_it->second;
			}
			if (ctx.opts.check_types &&
				!TypesCompatibleForBinding(col->return_type, *resolved_type))
			{
				ThrowInvariant(ctx.stage_name,
							   std::string("column binding type mismatch for ") +
								   FormatBinding(bk) + " in " + op_label);
			}
			return;
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			for (const auto &ch : fn->children)
				VerifyExpression(ch.get(), local_avail, outer_avail, ctx, op_label);
			VerifyExpression(fn->filter_expr.get(), local_avail, outer_avail, ctx, op_label);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			for (const auto &ch : agg->children)
				VerifyExpression(ch.get(), local_avail, outer_avail, ctx, op_label);
			VerifyExpression(agg->filter_expr.get(), local_avail, outer_avail, ctx, op_label);
			for (const auto &ok : agg->order_by)
				VerifyExpression(ok.expr.get(), local_avail, outer_avail, ctx, op_label);
			for (const auto &da : agg->direct_args)
				VerifyExpression(da.get(), local_avail, outer_avail, ctx, op_label);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &ch : conj->children)
				VerifyExpression(ch.get(), local_avail, outer_avail, ctx, op_label);
			return;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				VerifyExpression(chk.when_expr.get(), local_avail, outer_avail, ctx, op_label);
				VerifyExpression(chk.then_expr.get(), local_avail, outer_avail, ctx, op_label);
			}
			VerifyExpression(c->else_expr.get(), local_avail, outer_avail, ctx, op_label);
			return;
		}
		case ExpressionType::BOUND_CAST:
			VerifyExpression(static_cast<const BoundCastExpression *>(expr)->child.get(),
							 local_avail, outer_avail, ctx, op_label);
			return;
		case ExpressionType::BOUND_SUBQUERY: {
			const auto *subq = static_cast<const BoundSubqueryExpression *>(expr);
			for (const auto &ch : subq->children)
				VerifyExpression(ch.get(), local_avail, outer_avail, ctx, op_label);
			if (subq->subquery_plan != nullptr)
			{
				BindingTypeMap merged_outer = outer_avail;
				for (const auto &kv : local_avail)
					merged_outer[kv.first] = kv.second;
				(void) VerifyNode(*subq->subquery_plan, ctx, merged_outer);
			}
			return;
		}
		default:
			return;
	}
}

void
VerifyExpressionList(const std::vector<std::unique_ptr<Expression>> &exprs,
					 const BindingTypeMap &local_avail,
					 const BindingTypeMap &outer_avail,
					 VerifyContext &ctx,
					 const char *op_label)
{
	for (const auto &e : exprs)
		VerifyExpression(e.get(), local_avail, outer_avail, ctx, op_label);
}

static size_t
ComputeLogicalPositionalWidth(const LogicalOperator &op) noexcept
{
	switch (op.type)
	{
		case LogicalOperatorType::LOGICAL_GET: {
			const auto &get = static_cast<const LogicalGet &>(op);
			return !get.projected_columns.empty()
				? get.projected_columns.size()
				: std::max(get.output_names.size(), get.output_types.size());
		}
		case LogicalOperatorType::LOGICAL_VALUES: {
			const auto &vals = static_cast<const LogicalValues &>(op);
			return !vals.projected_columns.empty()
				? vals.projected_columns.size()
				: std::max(vals.output_names.size(), vals.output_types.size());
		}
		case LogicalOperatorType::LOGICAL_DUMMY:
			return 1;
		case LogicalOperatorType::LOGICAL_DELIM_GET:
			return static_cast<const LogicalDelimGet &>(op).correlated_columns.size();
		case LogicalOperatorType::LOGICAL_CTE_REF: {
			const auto &ref = static_cast<const LogicalCTERef &>(op);
			return std::max(ref.output_names.size(), ref.output_types.size());
		}
		case LogicalOperatorType::LOGICAL_PROJECTION:
			return static_cast<const LogicalProjection &>(op).expressions.size();
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto &agg = static_cast<const LogicalAggregate &>(op);
			return agg.groups.size() + agg.expressions.size();
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION: {
			const auto &setop = static_cast<const LogicalSetOperation &>(op);
			return std::max(setop.output_names.size(), setop.output_types.size());
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto &win = static_cast<const LogicalWindow &>(op);
			const size_t child_w =
				(!op.children.empty() && op.children[0]) ? ComputeLogicalPositionalWidth(*op.children[0]) : 0;
			return child_w + std::max(win.function_names.size(), win.window_exprs.size());
		}
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_DISTINCT:
		case LogicalOperatorType::LOGICAL_LIMIT:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			return (!op.children.empty() && op.children[0]) ? ComputeLogicalPositionalWidth(*op.children[0]) : 0;
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			return (op.children.size() == 2 && op.children[1]) ? ComputeLogicalPositionalWidth(*op.children[1]) : 0;
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			return (op.children.size() == 3 && op.children[2]) ? ComputeLogicalPositionalWidth(*op.children[2]) : 0;
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			return (op.children.size() == 2 && op.children[0] && op.children[1])
				? (ComputeLogicalPositionalWidth(*op.children[0]) +
				   ComputeLogicalPositionalWidth(*op.children[1]))
				: 0;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto &join = static_cast<const LogicalComparisonJoin &>(op);
			if (op.children.size() != 2 || !op.children[0] || !op.children[1])
				return 0;
			size_t w = ComputeLogicalPositionalWidth(*op.children[0]);
			if (join.join_type != JOIN_SEMI &&
				join.join_type != JOIN_ANTI &&
				join.join_type != JOIN_MARK)
			{
				w += ComputeLogicalPositionalWidth(*op.children[1]);
			}
			if (join.mark_index.has_value())
				++w;
			return w;
		}
	}
	return 0;
}

BindingTypeMap
VerifyNode(const LogicalOperator &op,
		   VerifyContext &ctx,
		   const BindingTypeMap &outer_avail)
{
	switch (op.type)
	{
		case LogicalOperatorType::LOGICAL_GET: {
			const auto &get = static_cast<const LogicalGet &>(op);
			if (!op.children.empty())
				ThrowInvariant(ctx.stage_name, "LogicalGet must be a leaf operator");
			RegisterUniqueTableIndex(ctx, get.table_index.index, "LogicalGet");
			BindingTypeMap out;
			const size_t col_count = std::max(get.output_names.size(), get.output_types.size());
			for (size_t i = 0; i < col_count; ++i)
			{
				const core::LogicalType lt = (i < get.output_types.size())
					? get.output_types[i].logical_type
					: core::LogicalType::Invalid();
				out[BindingKey{get.table_index.index, i}] = lt;
			}
			VerifyExpressionList(get.filters, out, outer_avail, ctx, "LogicalGet");
			return out;
		}
		case LogicalOperatorType::LOGICAL_DUMMY: {
			const auto &dummy = static_cast<const LogicalDummyScan &>(op);
			if (!op.children.empty())
				ThrowInvariant(ctx.stage_name, "LogicalDummyScan must be a leaf operator");
			RegisterUniqueTableIndex(ctx, dummy.table_index.index, "LogicalDummyScan");
			BindingTypeMap out;
			out[BindingKey{dummy.table_index.index, 0}] = core::LogicalType::Invalid();
			return out;
		}
		case LogicalOperatorType::LOGICAL_VALUES: {
			const auto &vals = static_cast<const LogicalValues &>(op);
			if (!op.children.empty())
				ThrowInvariant(ctx.stage_name, "LogicalValues must be a leaf operator");
			RegisterUniqueTableIndex(ctx, vals.table_index.index, "LogicalValues");
			BindingTypeMap empty_local;
			for (const auto &row : vals.rows)
				VerifyExpressionList(row, empty_local, outer_avail, ctx, "LogicalValues");
			BindingTypeMap out;
			const size_t col_count = std::max(vals.output_names.size(), vals.output_types.size());
			for (size_t i = 0; i < col_count; ++i)
			{
				const core::LogicalType lt = (i < vals.output_types.size())
					? vals.output_types[i].logical_type
					: core::LogicalType::Invalid();
				out[BindingKey{vals.table_index.index, i}] = lt;
			}
			return out;
		}
		case LogicalOperatorType::LOGICAL_DELIM_GET: {
			const auto &dg = static_cast<const LogicalDelimGet &>(op);
			if (!op.children.empty())
				ThrowInvariant(ctx.stage_name, "LogicalDelimGet must be a leaf operator");
			if (ctx.delim_scopes.empty())
				ThrowInvariant(ctx.stage_name, "LogicalDelimGet outside LogicalDelimJoin RHS scope");
			if (dg.correlated_columns.empty())
				ThrowInvariant(ctx.stage_name, "LogicalDelimGet has empty correlated_columns");
			if (!dg.outer_bindings.empty() &&
				dg.outer_bindings.size() != dg.correlated_columns.size())
			{
				ThrowInvariant(ctx.stage_name,
							   "LogicalDelimGet outer_bindings width mismatches correlated_columns");
			}
			const DelimScopeFrame *matched_frame = nullptr;
			if (!dg.outer_bindings.empty())
			{
				for (auto it = ctx.delim_scopes.rbegin(); it != ctx.delim_scopes.rend(); ++it)
				{
					bool all_present = true;
					for (const auto &ob : dg.outer_bindings)
					{
						if (it->left_avail.count(ToBindingKey(ob)) == 0)
						{
							all_present = false;
							break;
						}
					}
					if (all_present)
					{
						matched_frame = &(*it);
						break;
					}
				}
				if (matched_frame == nullptr)
				{
					ThrowInvariant(ctx.stage_name,
								   "unresolved outer_bindings in LogicalDelimGet (not exposed by any enclosing DelimJoin LHS)");
				}
			}
			else
			{
				for (auto it = ctx.delim_scopes.rbegin(); it != ctx.delim_scopes.rend(); ++it)
				{
					if (it->is_dependent_join || it->corr_width == dg.correlated_columns.size())
					{
						matched_frame = &(*it);
						break;
					}
				}
				if (matched_frame == nullptr)
				{
					ThrowInvariant(ctx.stage_name,
								   "LogicalDelimGet correlated_columns width mismatches enclosing DelimJoin");
				}
			}
			RegisterUniqueTableIndex(ctx, dg.table_index.index, "LogicalDelimGet");
			BindingTypeMap out;
			for (size_t i = 0; i < dg.correlated_columns.size(); ++i)
			{
				core::LogicalType lt = (i < dg.output_types.size())
					? dg.output_types[i]
					: core::LogicalType::Invalid();
				if (matched_frame != nullptr && i < dg.outer_bindings.size())
				{
					auto oit = matched_frame->left_avail.find(ToBindingKey(dg.outer_bindings[i]));
					if (oit != matched_frame->left_avail.end())
					{
						if (ctx.opts.check_types && !TypesCompatibleForBinding(lt, oit->second))
						{
							ThrowInvariant(ctx.stage_name,
										   "LogicalDelimGet output_type mismatches outer_binding type at column " +
											   std::to_string(i));
						}
						if (!lt.IsValid())
							lt = oit->second;
					}
				}
				out[BindingKey{dg.table_index.index, i}] = lt;
			}
			return out;
		}
		case LogicalOperatorType::LOGICAL_CTE_REF: {
			const auto &ref = static_cast<const LogicalCTERef &>(op);
			if (!op.children.empty())
				ThrowInvariant(ctx.stage_name, "LogicalCTERef must be a leaf operator");
			RegisterUniqueTableIndex(ctx, ref.table_index.index, "LogicalCTERef");
			auto it = ctx.active_cte_schemas.find(ref.cte_index.index);
			if (it == ctx.active_cte_schemas.end())
			{
				ThrowInvariant(ctx.stage_name,
							   "out-of-scope cte_index " + std::to_string(ref.cte_index.index) +
								   " in LogicalCTERef");
			}
			const auto &cte_types = it->second;
			const size_t ref_cols = std::max(ref.output_names.size(), ref.output_types.size());
			if (ref_cols != cte_types.size())
			{
				ThrowInvariant(ctx.stage_name,
							   "LogicalCTERef output width (" + std::to_string(ref_cols) +
								   ") does not match CTE producer width (" +
								   std::to_string(cte_types.size()) + ")");
			}
			BindingTypeMap out;
			for (size_t i = 0; i < ref_cols; ++i)
			{
				core::LogicalType lt = (i < ref.output_types.size())
					? ref.output_types[i].logical_type
					: core::LogicalType::Invalid();
				if (ctx.opts.check_types && !TypesCompatibleForBinding(lt, cte_types[i]))
				{
					ThrowInvariant(ctx.stage_name,
								   "LogicalCTERef column " + std::to_string(i) +
									   " type mismatches CTE producer type");
				}
				if (!lt.IsValid())
					lt = cte_types[i];
				out[BindingKey{ref.table_index.index, i}] = lt;
			}
			return out;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			const auto &proj = static_cast<const LogicalProjection &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalProjection expects one non-null child");
			RegisterUniqueTableIndex(ctx, proj.table_index.index, "LogicalProjection");
			BindingTypeMap child_avail = VerifyNode(*op.children[0], ctx, outer_avail);
			VerifyExpressionList(proj.expressions, child_avail, outer_avail, ctx, "LogicalProjection");
			BindingTypeMap out;
			for (size_t i = 0; i < proj.expressions.size(); ++i)
			{
				const core::LogicalType lt = proj.expressions[i]
					? proj.expressions[i]->return_type
					: core::LogicalType::Invalid();
				out[BindingKey{proj.table_index.index, i}] = lt;
			}
			return out;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto &agg = static_cast<const LogicalAggregate &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalAggregate expects one non-null child");
			if (agg.group_index.index == agg.aggregate_index.index)
			{
				if (!agg.groups.empty() && !agg.expressions.empty())
				{
					ThrowInvariant(ctx.stage_name,
								   "LogicalAggregate group_index collides with aggregate_index");
				}
				RegisterUniqueTableIndex(ctx, agg.group_index.index, "LogicalAggregate");
			}
			else
			{
				RegisterUniqueTableIndex(ctx, agg.group_index.index, "LogicalAggregate(group)");
				RegisterUniqueTableIndex(ctx, agg.aggregate_index.index, "LogicalAggregate(agg)");
			}
			BindingTypeMap child_avail = VerifyNode(*op.children[0], ctx, outer_avail);
			VerifyExpressionList(agg.groups, child_avail, outer_avail, ctx, "LogicalAggregate(groups)");
			VerifyExpressionList(agg.expressions, child_avail, outer_avail, ctx, "LogicalAggregate(aggs)");
			BindingTypeMap out;
			for (size_t i = 0; i < agg.groups.size(); ++i)
			{
				const core::LogicalType lt = agg.groups[i]
					? agg.groups[i]->return_type
					: core::LogicalType::Invalid();
				out[BindingKey{agg.group_index.index, i}] = lt;
			}
			for (size_t i = 0; i < agg.expressions.size(); ++i)
			{
				const core::LogicalType lt = agg.expressions[i]
					? agg.expressions[i]->return_type
					: core::LogicalType::Invalid();
				out[BindingKey{agg.aggregate_index.index, i}] = lt;
			}
			return out;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION: {
			const auto &setop = static_cast<const LogicalSetOperation &>(op);
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalSetOperation expects two non-null children");
			RegisterUniqueTableIndex(ctx, setop.table_index.index, "LogicalSetOperation");
			(void) VerifyNode(*op.children[0], ctx, outer_avail);
			(void) VerifyNode(*op.children[1], ctx, outer_avail);
			const size_t col_count = std::max(setop.output_names.size(), setop.output_types.size());
			if (col_count == 0)
				ThrowInvariant(ctx.stage_name, "LogicalSetOperation has empty output schema");
			const size_t left_w = ComputeLogicalPositionalWidth(*op.children[0]);
			const size_t right_w = ComputeLogicalPositionalWidth(*op.children[1]);
			if (left_w != col_count || right_w != col_count)
			{
				ThrowInvariant(ctx.stage_name,
							   "LogicalSetOperation branch width mismatch (expected " +
								   std::to_string(col_count) + ", got left=" +
								   std::to_string(left_w) + ", right=" +
								   std::to_string(right_w) + ")");
			}
			BindingTypeMap out;
			for (size_t i = 0; i < col_count; ++i)
			{
				const core::LogicalType lt = (i < setop.output_types.size())
					? setop.output_types[i]
					: core::LogicalType::Invalid();
				out[BindingKey{setop.table_index.index, i}] = lt;
			}
			return out;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto &win = static_cast<const LogicalWindow &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalWindow expects one non-null child");
			RegisterUniqueTableIndex(ctx, win.table_index.index, "LogicalWindow");
			BindingTypeMap child_avail = VerifyNode(*op.children[0], ctx, outer_avail);
			VerifyExpressionList(win.partitions, child_avail, outer_avail, ctx, "LogicalWindow(partition)");
			for (const auto &ord : win.orders)
				VerifyExpression(ord.expression.get(), child_avail, outer_avail, ctx, "LogicalWindow(order)");
			for (const auto &we : win.window_exprs)
			{
				VerifyExpressionList(we.args, child_avail, outer_avail, ctx, "LogicalWindow(arg)");
				VerifyExpression(we.filter_expr.get(), child_avail, outer_avail, ctx, "LogicalWindow(filter)");
			}
			const size_t win_cols = std::max(win.function_names.size(), win.window_exprs.size());
			for (size_t i = 0; i < win_cols; ++i)
			{
				const core::LogicalType lt = (i < win.window_exprs.size())
					? win.window_exprs[i].return_type
					: core::LogicalType::Invalid();
				child_avail[BindingKey{win.table_index.index, i}] = lt;
			}
			return child_avail;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			const auto &flt = static_cast<const LogicalFilter &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalFilter expects one non-null child");
			BindingTypeMap child_avail = VerifyNode(*op.children[0], ctx, outer_avail);
			VerifyExpressionList(flt.expressions, child_avail, outer_avail, ctx, "LogicalFilter");
			return child_avail;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			const auto &ord = static_cast<const LogicalOrder &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalOrder expects one non-null child");
			BindingTypeMap child_avail = VerifyNode(*op.children[0], ctx, outer_avail);
			for (const auto &node : ord.orders)
				VerifyExpression(node.expression.get(), child_avail, outer_avail, ctx, "LogicalOrder");
			return child_avail;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			const auto &dist = static_cast<const LogicalDistinct &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalDistinct expects one non-null child");
			BindingTypeMap child_avail = VerifyNode(*op.children[0], ctx, outer_avail);
			VerifyExpressionList(dist.expressions, child_avail, outer_avail, ctx, "LogicalDistinct");
			return child_avail;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto &lim = static_cast<const LogicalLimit &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalLimit expects one non-null child");
			BindingTypeMap child_avail = VerifyNode(*op.children[0], ctx, outer_avail);
			VerifyExpression(lim.limit_count.get(), child_avail, outer_avail, ctx, "LogicalLimit");
			VerifyExpression(lim.limit_offset.get(), child_avail, outer_avail, ctx, "LogicalLimit");
			return child_avail;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
			const auto &exp = static_cast<const LogicalExpandRows &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalExpandRows expects one non-null child");
			BindingTypeMap child_avail = VerifyNode(*op.children[0], ctx, outer_avail);
			VerifyExpression(exp.repeat_count.get(), child_avail, outer_avail, ctx, "LogicalExpandRows");
			return child_avail;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalCrossProduct expects two non-null children");
			BindingTypeMap out = VerifyNode(*op.children[0], ctx, outer_avail);
			BindingTypeMap right_avail = VerifyNode(*op.children[1], ctx, outer_avail);
			for (const auto &kv : right_avail)
				out[kv.first] = kv.second;
			return out;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto &join = static_cast<const LogicalComparisonJoin &>(op);
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalJoin expects two non-null children");
			const bool allow_dep =
				ctx.opts.allow_dependent_joins || ctx.opts.level == InvariantLevel::Always;
			if ((op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN || join.dependent) &&
				!allow_dep)
			{
				ThrowInvariant(ctx.stage_name,
							   "unresolved dependent join survived past logical normalization");
			}
			if (join.mark_index.has_value())
				RegisterUniqueTableIndex(ctx, join.mark_index->index, "LogicalJoin(mark)");

			BindingTypeMap left_avail = VerifyNode(*op.children[0], ctx, outer_avail);
			BindingTypeMap right_avail;
			if (op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN)
			{
				const auto &dep_join = static_cast<const LogicalDependentJoin &>(op);
				BindingTypeMap dep_outer = outer_avail;
				for (const auto &kv : left_avail)
					dep_outer[kv.first] = kv.second;
				DelimScopeFrame frame;
				frame.left_avail = left_avail;
				frame.corr_width = dep_join.correlated_columns.size();
				frame.is_dependent_join = true;
				ScopedDelimFrame delim_guard(ctx.delim_scopes, std::move(frame));
				right_avail = VerifyNode(*op.children[1], ctx, dep_outer);
			}
			else if (op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
			{
				const auto &delim_join = static_cast<const LogicalDependentJoin &>(op);
				for (const auto &cb : delim_join.correlated_columns)
				{
					const BindingKey bk = ToBindingKey(cb);
					if (left_avail.count(bk) == 0 &&
						!(allow_dep && outer_avail.count(bk) > 0))
					{
						ThrowInvariant(ctx.stage_name,
									   "unresolved correlated_column " + FormatBinding(bk) +
										   " in LogicalDelimJoin");
					}
				}
				DelimScopeFrame frame;
				frame.left_avail = left_avail;
				frame.corr_width = delim_join.correlated_columns.size();
				frame.is_dependent_join = false;
				ScopedDelimFrame delim_guard(ctx.delim_scopes, std::move(frame));
				right_avail = VerifyNode(*op.children[1], ctx, outer_avail);
			}
			else
			{
				right_avail = VerifyNode(*op.children[1], ctx, outer_avail);
			}

			BindingTypeMap join_avail = left_avail;
			for (const auto &kv : right_avail)
				join_avail[kv.first] = kv.second;
			VerifyExpressionList(join.conditions, join_avail, outer_avail, ctx, "LogicalJoin");

			BindingTypeMap out = std::move(left_avail);
			if (join.mark_index.has_value())
				out[BindingKey{join.mark_index->index, 0}] = core::LogicalType::Boolean();
			if (join.join_type != JOIN_SEMI &&
				join.join_type != JOIN_ANTI &&
				join.join_type != JOIN_MARK)
			{
				for (const auto &kv : right_avail)
					out[kv.first] = kv.second;
			}
			return out;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
			const auto &cte = static_cast<const LogicalMaterializedCTE &>(op);
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalMaterializedCTE expects two non-null children");
			if (cte.output_bindings.empty())
				ThrowInvariant(ctx.stage_name, "LogicalMaterializedCTE has empty output_bindings");
			RegisterUniqueTableIndex(ctx, cte.table_index.index, "LogicalMaterializedCTE");
			BindingTypeMap prod_avail = VerifyNode(*op.children[0], ctx, outer_avail);
			std::vector<core::LogicalType> cte_schema;
			cte_schema.reserve(cte.output_bindings.size());
			for (const auto &b : cte.output_bindings)
			{
				const BindingKey bk = ToBindingKey(b);
				auto pit = prod_avail.find(bk);
				if (pit == prod_avail.end())
				{
					ThrowInvariant(ctx.stage_name,
								   "unresolved output_binding " + FormatBinding(bk) +
									   " in LogicalMaterializedCTE");
				}
				cte_schema.push_back(pit->second);
			}
			ScopedCteSchemaEntry scope(
				ctx.active_cte_schemas, cte.table_index.index, std::move(cte_schema));
			return VerifyNode(*op.children[1], ctx, outer_avail);
		}
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
			const auto &rec = static_cast<const LogicalRecursiveCTE &>(op);
			if (op.children.size() != 3 ||
				op.children[0] == nullptr || op.children[1] == nullptr || op.children[2] == nullptr)
			{
				ThrowInvariant(ctx.stage_name, "LogicalRecursiveCTE expects three non-null children");
			}
			if (rec.output_bindings.empty() ||
				rec.output_bindings.size() != rec.recursive_output_bindings.size())
			{
				ThrowInvariant(ctx.stage_name,
							   "LogicalRecursiveCTE branch output_bindings width mismatch");
			}
			if (rec.table_index.index == rec.working_table_index.index)
			{
				ThrowInvariant(ctx.stage_name,
							   "LogicalRecursiveCTE table_index collides with working_table_index");
			}
			RegisterUniqueTableIndex(ctx, rec.table_index.index, "LogicalRecursiveCTE(final)");
			RegisterUniqueTableIndex(ctx, rec.working_table_index.index, "LogicalRecursiveCTE(working)");

			BindingTypeMap nr_avail = VerifyNode(*op.children[0], ctx, outer_avail);
			std::vector<core::LogicalType> cte_schema;
			cte_schema.reserve(rec.output_bindings.size());
			for (size_t i = 0; i < rec.output_bindings.size(); ++i)
			{
				const BindingKey bk = ToBindingKey(rec.output_bindings[i]);
				auto nrit = nr_avail.find(bk);
				if (nrit == nr_avail.end())
				{
					ThrowInvariant(ctx.stage_name,
								   "unresolved non-recursive output_binding " + FormatBinding(bk) +
									   " in LogicalRecursiveCTE");
				}
				core::LogicalType col_lt =
					(i < rec.output_types.size() && rec.output_types[i].IsValid())
						? rec.output_types[i]
						: nrit->second;
				if (ctx.opts.check_types && !TypesCompatibleForBinding(col_lt, nrit->second))
				{
					ThrowInvariant(ctx.stage_name,
								   "LogicalRecursiveCTE non-recursive column " + std::to_string(i) +
									   " type mismatches output_types");
				}
				cte_schema.push_back(col_lt);
			}
			{
				ScopedCteSchemaEntry working_scope(
					ctx.active_cte_schemas, rec.working_table_index.index, cte_schema);
				BindingTypeMap rec_avail = VerifyNode(*op.children[1], ctx, outer_avail);
				for (size_t i = 0; i < rec.recursive_output_bindings.size(); ++i)
				{
					const BindingKey bk = ToBindingKey(rec.recursive_output_bindings[i]);
					auto rcit = rec_avail.find(bk);
					if (rcit == rec_avail.end())
					{
						ThrowInvariant(ctx.stage_name,
									   "unresolved recursive_output_binding " + FormatBinding(bk) +
										   " in LogicalRecursiveCTE");
					}
					if (ctx.opts.check_types && !TypesCompatibleForBinding(cte_schema[i], rcit->second))
					{
						ThrowInvariant(ctx.stage_name,
									   "LogicalRecursiveCTE recursive column " + std::to_string(i) +
										   " type mismatches non-recursive/CTE type");
					}
				}
			}
			ScopedCteSchemaEntry final_scope(
				ctx.active_cte_schemas, rec.table_index.index, std::move(cte_schema));
			return VerifyNode(*op.children[2], ctx, outer_avail);
		}
	}
	return {};
}

}  // namespace

void
VerifyLogicalPlan(const LogicalOperator &root,
				  const char *stage_name,
				  const LogicalPlanVerifyOptions &opts)
{
	VerifyContext ctx;
	ctx.stage_name = stage_name != nullptr ? stage_name : "";
	ctx.opts = opts;
	BindingTypeMap empty_outer;
	(void) VerifyNode(root, ctx, empty_outer);
}

namespace {

bool
TryCollectRootOutputs(const LogicalOperator *op,
					  std::vector<core::LogicalType> &out_types,
					  std::vector<std::string> &out_names)
{
	if (op == nullptr)
		return false;

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			const auto *proj = static_cast<const LogicalProjection *>(op);
			out_types.reserve(out_types.size() + proj->expressions.size());
			out_names.reserve(out_names.size() + proj->expressions.size());
			for (size_t i = 0; i < proj->expressions.size(); ++i)
			{
				out_types.push_back(proj->expressions[i]
										? proj->expressions[i]->return_type
										: core::LogicalType::Invalid());
				out_names.push_back(i < proj->output_names.size() ? proj->output_names[i] : std::string{});
			}
			return true;
		}
		case LogicalOperatorType::LOGICAL_GET: {
			const auto *get = static_cast<const LogicalGet *>(op);
			if (!get->projected_columns.empty())
			{
				out_types.reserve(out_types.size() + get->projected_columns.size());
				out_names.reserve(out_names.size() + get->projected_columns.size());
				for (const auto &pc : get->projected_columns)
				{
					out_types.push_back(pc.index < get->output_types.size()
											? get->output_types[pc.index].logical_type
											: core::LogicalType::Invalid());
					out_names.push_back(pc.index < get->output_names.size()
											? get->output_names[pc.index]
											: std::string{});
				}
				return true;
			}
			const size_t ncols = std::max(get->output_names.size(), get->output_types.size());
			out_types.reserve(out_types.size() + ncols);
			out_names.reserve(out_names.size() + ncols);
			for (size_t i = 0; i < ncols; ++i)
			{
				out_types.push_back(i < get->output_types.size()
										? get->output_types[i].logical_type
										: core::LogicalType::Invalid());
				out_names.push_back(i < get->output_names.size() ? get->output_names[i] : std::string{});
			}
			return true;
		}
		case LogicalOperatorType::LOGICAL_VALUES: {
			const auto *vals = static_cast<const LogicalValues *>(op);
			if (!vals->projected_columns.empty())
			{
				out_types.reserve(out_types.size() + vals->projected_columns.size());
				out_names.reserve(out_names.size() + vals->projected_columns.size());
				for (const auto &pc : vals->projected_columns)
				{
					out_types.push_back(pc.index < vals->output_types.size()
											? vals->output_types[pc.index].logical_type
											: core::LogicalType::Invalid());
					out_names.push_back(pc.index < vals->output_names.size()
											? vals->output_names[pc.index]
											: std::string{});
				}
				return true;
			}
			const size_t ncols = std::max(vals->output_names.size(), vals->output_types.size());
			out_types.reserve(out_types.size() + ncols);
			out_names.reserve(out_names.size() + ncols);
			for (size_t i = 0; i < ncols; ++i)
			{
				out_types.push_back(i < vals->output_types.size()
										? vals->output_types[i].logical_type
										: core::LogicalType::Invalid());
				out_names.push_back(i < vals->output_names.size() ? vals->output_names[i] : std::string{});
			}
			return true;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto *win = static_cast<const LogicalWindow *>(op);
			if (win->children.size() != 1 ||
				!TryCollectRootOutputs(win->children[0].get(), out_types, out_names))
			{
				return false;
			}
			const size_t wcols = std::max(win->function_names.size(), win->window_exprs.size());
			for (size_t i = 0; i < wcols; ++i)
			{
				out_types.push_back(i < win->window_exprs.size()
										? win->window_exprs[i].return_type
										: core::LogicalType::Invalid());
				out_names.push_back(i < win->output_names.size() ? win->output_names[i] : std::string{});
			}
			return true;
		}
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_DISTINCT:
		case LogicalOperatorType::LOGICAL_LIMIT:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			return op->children.size() == 1 &&
				   TryCollectRootOutputs(op->children[0].get(), out_types, out_names);
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			return op->children.size() == 2 &&
				   TryCollectRootOutputs(op->children[1].get(), out_types, out_names);
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			return op->children.size() == 3 &&
				   TryCollectRootOutputs(op->children[2].get(), out_types, out_names);
		default: {
			std::vector<LogicalOutputColumn> cols;
			if (!TryCollectLogicalOutputs(op, cols))
				return false;
			out_types.reserve(out_types.size() + cols.size());
			out_names.reserve(out_names.size() + cols.size());
			for (const auto &c : cols)
			{
				out_types.push_back(c.type);
				out_names.push_back(c.name);
			}
			return true;
		}
	}
}

}  // namespace

LogicalRootSchema
CaptureLogicalRootSchema(const LogicalOperator &root)
{
	LogicalRootSchema schema;
	if (!TryCollectRootOutputs(&root, schema.types, schema.names))
	{
		schema.types.clear();
		schema.names.clear();
		schema.status = SchemaCaptureStatus::Unsupported;
		return schema;
	}
	schema.status = schema.types.empty()
		? SchemaCaptureStatus::KnownEmpty
		: SchemaCaptureStatus::Known;
	return schema;
}

void
AssertLogicalRootSchemaCompatible(const LogicalRootSchema &expected,
								  const LogicalRootSchema &actual,
								  const char *stage_name)
{
	if (!expected.IsKnown())
		return;
	if (!actual.IsKnown())
	{
		ThrowInvariant(stage_name,
					   "root plan lost positional output schema (expected " +
						   std::to_string(expected.types.size()) + " columns)");
	}
	if (expected.types.size() != actual.types.size())
	{
		ThrowInvariant(stage_name,
					   "root output column count changed from " +
						   std::to_string(expected.types.size()) + " to " +
						   std::to_string(actual.types.size()));
	}
	for (size_t i = 0; i < expected.types.size(); ++i)
	{
		if (!RootTypesCompatible(expected.types[i], actual.types[i]))
		{
			ThrowInvariant(stage_name,
						   "root output column " + std::to_string(i) + " type changed from " +
							   expected.types[i].ExactToString() + " to " +
							   actual.types[i].ExactToString());
		}
		if (i < expected.names.size() && i < actual.names.size() &&
			!expected.names[i].empty() && !actual.names[i].empty() &&
			expected.names[i] != actual.names[i])
		{
			ThrowInvariant(stage_name,
						   "root output column " + std::to_string(i) + " name changed from '" +
							   expected.names[i] + "' to '" + actual.names[i] + "'");
		}
	}
}

namespace {

inline void
HashMixU64(uint64_t &h, uint64_t v) noexcept
{
	h ^= v;
	h *= 1099511628211ULL;
}

inline void
HashBinding(const ColumnBinding &b, uint64_t &h) noexcept
{
	HashMixU64(h, b.table_index.index);
	HashMixU64(h, b.column_index.index);
}

inline void
HashExpression(const Expression *expr, uint64_t &h) noexcept
{
	if (expr == nullptr)
	{
		HashMixU64(h, 0xdeadbeefULL);
		return;
	}
	HashMixU64(h, static_cast<uint64_t>(expr->type));
	HashMixU64(h, static_cast<uint64_t>(expr->Hash()));
}

void
HashLogicalOperator(const LogicalOperator &op, LogicalPlanSignature &sig) noexcept
{
	++sig.node_count;
	uint64_t &h = sig.plan_hash;
	HashMixU64(h, static_cast<uint64_t>(op.type));
	HashMixU64(h, op.children.size());

	switch (op.type)
	{
		case LogicalOperatorType::LOGICAL_GET: {
			const auto &g = static_cast<const LogicalGet &>(op);
			HashMixU64(h, g.table_index.index);
			HashMixU64(h, g.relid);
			HashMixU64(h, g.projected_columns.size());
			for (const auto &pc : g.projected_columns)
				HashMixU64(h, pc.index);
			HashMixU64(h, g.filters.size());
			for (const auto &f : g.filters)
				HashExpression(f.get(), h);
			break;
		}
		case LogicalOperatorType::LOGICAL_DUMMY: {
			const auto &d = static_cast<const LogicalDummyScan &>(op);
			HashMixU64(h, d.table_index.index);
			break;
		}
		case LogicalOperatorType::LOGICAL_VALUES: {
			const auto &v = static_cast<const LogicalValues &>(op);
			HashMixU64(h, v.table_index.index);
			HashMixU64(h, v.projected_columns.size());
			for (const auto &pc : v.projected_columns)
				HashMixU64(h, pc.index);
			HashMixU64(h, v.rows.size());
			for (const auto &row : v.rows)
			{
				HashMixU64(h, row.size());
				for (const auto &e : row)
					HashExpression(e.get(), h);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			const auto &p = static_cast<const LogicalProjection &>(op);
			HashMixU64(h, p.table_index.index);
			HashMixU64(h, p.guards.is_onetime_gate ? 1ULL : 0ULL);
			HashMixU64(h, p.expressions.size());
			for (const auto &e : p.expressions)
				HashExpression(e.get(), h);
			break;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			const auto &f = static_cast<const LogicalFilter &>(op);
			HashMixU64(h, f.expressions.size());
			for (const auto &e : f.expressions)
				HashExpression(e.get(), h);
			break;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			const auto &d = static_cast<const LogicalDistinct &>(op);
			HashMixU64(h, d.expressions.size());
			for (const auto &e : d.expressions)
				HashExpression(e.get(), h);
			break;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
			const auto &er = static_cast<const LogicalExpandRows &>(op);
			HashExpression(er.repeat_count.get(), h);
			break;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto &w = static_cast<const LogicalWindow &>(op);
			HashMixU64(h, w.table_index.index);
			HashMixU64(h, w.rank_limit);
			HashMixU64(h, w.partitions.size());
			for (const auto &p : w.partitions)
				HashExpression(p.get(), h);
			HashMixU64(h, w.orders.size());
			for (const auto &ord : w.orders)
			{
				HashMixU64(h, ord.ascending ? 1ULL : 0ULL);
				HashMixU64(h, ord.nulls_first ? 1ULL : 0ULL);
				HashExpression(ord.expression.get(), h);
			}
			HashMixU64(h, w.window_exprs.size());
			for (const auto &we : w.window_exprs)
			{
				HashMixU64(h, static_cast<uint64_t>(we.kind));
				HashMixU64(h, static_cast<uint64_t>(we.frame_mode));
				HashMixU64(h, static_cast<uint64_t>(we.frame_start));
				HashMixU64(h, static_cast<uint64_t>(we.frame_end));
				HashMixU64(h, static_cast<uint64_t>(we.frame_exclude));
				HashMixU64(h, static_cast<uint64_t>(we.start_offset));
				HashMixU64(h, static_cast<uint64_t>(we.end_offset));
				HashMixU64(h, we.args.size());
				for (const auto &a : we.args)
					HashExpression(a.get(), h);
				HashExpression(we.filter_expr.get(), h);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto &j = static_cast<const LogicalComparisonJoin &>(op);
			HashMixU64(h, static_cast<uint64_t>(j.join_type));
			HashMixU64(h, j.dependent ? 1ULL : 0ULL);
			HashMixU64(h, j.invert_result ? 1ULL : 0ULL);
			HashMixU64(h, j.null_keys_match ? 1ULL : 0ULL);
			HashMixU64(h, j.null_aware_mark ? 1ULL : 0ULL);
			HashMixU64(h, j.mark_index.has_value() ? j.mark_index->index : 0xffffffffULL);
			HashMixU64(h, j.conditions.size());
			for (const auto &c : j.conditions)
				HashExpression(c.get(), h);
			if (op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
				op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
			{
				const auto &dj = static_cast<const LogicalDependentJoin &>(op);
				HashMixU64(h, dj.correlated_columns.size());
				for (const auto &cb : dj.correlated_columns)
					HashBinding(cb, h);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto &a = static_cast<const LogicalAggregate &>(op);
			HashMixU64(h, a.group_index.index);
			HashMixU64(h, a.aggregate_index.index);
			HashMixU64(h, a.groups.size());
			for (const auto &g : a.groups)
				HashExpression(g.get(), h);
			HashMixU64(h, a.expressions.size());
			for (const auto &e : a.expressions)
				HashExpression(e.get(), h);
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			const auto &o = static_cast<const LogicalOrder &>(op);
			HashMixU64(h, o.orders.size());
			for (const auto &ord : o.orders)
			{
				HashMixU64(h, ord.ascending ? 1ULL : 0ULL);
				HashMixU64(h, ord.nulls_first ? 1ULL : 0ULL);
				HashExpression(ord.expression.get(), h);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto &l = static_cast<const LogicalLimit &>(op);
			HashMixU64(h, l.limit_with_ties ? 1ULL : 0ULL);
			HashExpression(l.limit_count.get(), h);
			HashExpression(l.limit_offset.get(), h);
			break;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION: {
			const auto &s = static_cast<const LogicalSetOperation &>(op);
			HashMixU64(h, s.table_index.index);
			HashMixU64(h, static_cast<uint64_t>(s.setop_type));
			HashMixU64(h, s.all ? 1ULL : 0ULL);
			break;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
			const auto &m = static_cast<const LogicalMaterializedCTE &>(op);
			HashMixU64(h, m.table_index.index);
			HashMixU64(h, m.output_bindings.size());
			for (const auto &b : m.output_bindings)
				HashBinding(b, h);
			break;
		}
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
			const auto &rc = static_cast<const LogicalRecursiveCTE &>(op);
			HashMixU64(h, rc.table_index.index);
			HashMixU64(h, rc.working_table_index.index);
			HashMixU64(h, rc.union_all ? 1ULL : 0ULL);
			HashMixU64(h, rc.output_bindings.size());
			for (const auto &b : rc.output_bindings)
				HashBinding(b, h);
			HashMixU64(h, rc.recursive_output_bindings.size());
			for (const auto &b : rc.recursive_output_bindings)
				HashBinding(b, h);
			break;
		}
		case LogicalOperatorType::LOGICAL_CTE_REF: {
			const auto &r = static_cast<const LogicalCTERef &>(op);
			HashMixU64(h, r.table_index.index);
			HashMixU64(h, r.cte_index.index);
			break;
		}
		case LogicalOperatorType::LOGICAL_DELIM_GET: {
			const auto &d = static_cast<const LogicalDelimGet &>(op);
			HashMixU64(h, d.table_index.index);
			HashMixU64(h, d.correlated_columns.size());
			for (const auto &cb : d.correlated_columns)
				HashBinding(cb, h);
			HashMixU64(h, d.outer_bindings.size());
			for (const auto &ob : d.outer_bindings)
				HashBinding(ob, h);
			break;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			break;
	}

	for (const auto &ch : op.children)
	{
		if (ch)
			HashLogicalOperator(*ch, sig);
		else
			HashMixU64(h, 0xbad00000ULL);
	}
}

}  // namespace

LogicalPlanSignature
ComputeLogicalPlanSignature(const LogicalOperator &root) noexcept
{
	LogicalPlanSignature sig;
	sig.node_count = 0;
	sig.plan_hash = 14695981039346656037ULL;  // FNV-1a 64-bit offset basis
	HashLogicalOperator(root, sig);
	return sig;
}

}  // namespace yaap
