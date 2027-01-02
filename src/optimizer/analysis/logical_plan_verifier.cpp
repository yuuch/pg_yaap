#include "optimizer/analysis/logical_plan_verifier.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/output_schema.hpp"

#include <cstring>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace yaap {

namespace {

struct BindingKeyHash {
	size_t operator()(const BindingKey &k) const noexcept
	{
		return (k.first * size_t{11400714819323198485ULL}) ^
			   (k.second + size_t{0x9e3779b97f4a7c15ULL} + (k.first << 6) + (k.first >> 2));
	}
};

using BindingTypeMap = std::unordered_map<BindingKey, core::LogicalType, BindingKeyHash>;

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
	if (ref_type.StoragePhysicalType() != prod_type.StoragePhysicalType())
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
	std::unordered_map<size_t, std::vector<core::LogicalType>> &map;
	size_t key;
	std::optional<std::vector<core::LogicalType>> prev;

	ScopedCteSchemaEntry(std::unordered_map<size_t, std::vector<core::LogicalType>> &m,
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
	const BindingTypeMap *left_avail = nullptr;
	size_t corr_width = 0;
	bool is_dependent_join = false;
};

struct VerifyContext {
	const char *stage_name = "";
	LogicalPlanVerifyOptions opts{};
	std::unordered_set<size_t> defined_table_indexes;
	std::unordered_map<size_t, std::vector<core::LogicalType>> active_cte_schemas;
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

void VerifyNode(const LogicalOperator &op,
				VerifyContext &ctx,
				const BindingTypeMap &outer_avail,
				BindingTypeMap &out_avail);

void
VerifyExpression(const Expression *expr,
				 const BindingTypeMap &local_avail,
				 const BindingTypeMap &outer_avail,
				 VerifyContext &ctx,
				 const char *op_label,
				 bool allow_aggregate = false,
				 bool required = false,
				 const BindingTypeMap *secondary_local_avail = nullptr)
{
	const bool is_executable = (ctx.opts.level == InvariantLevel::Executable);
	if (expr == nullptr)
	{
		if (is_executable && required)
		{
			ThrowInvariant(ctx.stage_name,
						   std::string("null required expression in ") + op_label);
		}
		return;
	}

	if (is_executable && !expr->return_type.IsValid())
	{
		ThrowInvariant(ctx.stage_name,
					   std::string("expression with invalid return_type in ") + op_label);
	}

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
			else if (secondary_local_avail != nullptr)
			{
				auto sec_it = secondary_local_avail->find(bk);
				if (sec_it != secondary_local_avail->end())
					resolved_type = &sec_it->second;
			}
			if (resolved_type == nullptr)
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
		case ExpressionType::BOUND_PARAM:
			return;
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (is_executable && fn->winref != 0)
			{
				ThrowInvariant(ctx.stage_name,
							   std::string("unlowered window function (winref != 0) '") +
								   fn->function_name + "' in " + op_label);
			}
			for (const auto &ch : fn->children)
			{
				VerifyExpression(ch.get(), local_avail, outer_avail, ctx, op_label,
								 /*allow_aggregate=*/false, /*required=*/true, secondary_local_avail);
			}
			VerifyExpression(fn->filter_expr.get(), local_avail, outer_avail, ctx, op_label,
							 /*allow_aggregate=*/false, /*required=*/false, secondary_local_avail);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			if (is_executable && !allow_aggregate)
			{
				ThrowInvariant(ctx.stage_name,
							   std::string("BOUND_AGGREGATE outside LogicalAggregate::expressions in ") +
								   op_label);
			}
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			for (const auto &ch : agg->children)
			{
				VerifyExpression(ch.get(), local_avail, outer_avail, ctx, op_label,
								 /*allow_aggregate=*/false, /*required=*/true, secondary_local_avail);
			}
			VerifyExpression(agg->filter_expr.get(), local_avail, outer_avail, ctx, op_label,
							 /*allow_aggregate=*/false, /*required=*/false, secondary_local_avail);
			for (const auto &ok : agg->order_by)
			{
				VerifyExpression(ok.expr.get(), local_avail, outer_avail, ctx, op_label,
								 /*allow_aggregate=*/false, /*required=*/true, secondary_local_avail);
			}
			for (const auto &da : agg->direct_args)
			{
				VerifyExpression(da.get(), local_avail, outer_avail, ctx, op_label,
								 /*allow_aggregate=*/false, /*required=*/true, secondary_local_avail);
			}
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &ch : conj->children)
			{
				VerifyExpression(ch.get(), local_avail, outer_avail, ctx, op_label,
								 /*allow_aggregate=*/false, /*required=*/true, secondary_local_avail);
			}
			return;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				VerifyExpression(chk.when_expr.get(), local_avail, outer_avail, ctx, op_label,
								 /*allow_aggregate=*/false, /*required=*/true, secondary_local_avail);
				VerifyExpression(chk.then_expr.get(), local_avail, outer_avail, ctx, op_label,
								 /*allow_aggregate=*/false, /*required=*/true, secondary_local_avail);
			}
			VerifyExpression(c->else_expr.get(), local_avail, outer_avail, ctx, op_label,
							 /*allow_aggregate=*/false, /*required=*/false, secondary_local_avail);
			return;
		}
		case ExpressionType::BOUND_CAST:
			VerifyExpression(static_cast<const BoundCastExpression *>(expr)->child.get(),
							 local_avail, outer_avail, ctx, op_label,
							 /*allow_aggregate=*/false, /*required=*/true, secondary_local_avail);
			return;
		case ExpressionType::BOUND_SUBQUERY: {
			if (is_executable)
			{
				ThrowInvariant(ctx.stage_name,
							   std::string("unlowered BOUND_SUBQUERY expression in ") + op_label);
			}
			const auto *subq = static_cast<const BoundSubqueryExpression *>(expr);
			BindingTypeMap sub_out;
			if (subq->subquery_plan != nullptr)
			{
				BindingTypeMap merged_outer = outer_avail;
				merged_outer.reserve(outer_avail.size() + local_avail.size() +
									 (secondary_local_avail ? secondary_local_avail->size() : 0));
				for (const auto &kv : local_avail)
					merged_outer[kv.first] = kv.second;
				if (secondary_local_avail != nullptr)
				{
					for (const auto &kv : *secondary_local_avail)
						merged_outer[kv.first] = kv.second;
				}
				VerifyNode(*subq->subquery_plan, ctx, merged_outer, sub_out);
			}
			BindingTypeMap children_sec = sub_out;
			if (secondary_local_avail != nullptr)
			{
				for (const auto &kv : *secondary_local_avail)
					children_sec[kv.first] = kv.second;
			}
			for (const auto &ch : subq->children)
			{
				VerifyExpression(ch.get(), local_avail, outer_avail, ctx, op_label,
								 /*allow_aggregate=*/false, /*required=*/true,
								 children_sec.empty() ? nullptr : &children_sec);
			}
			if (subq->empty_array_const != nullptr)
			{
				VerifyExpression(subq->empty_array_const.get(), local_avail, outer_avail, ctx, op_label,
								 /*allow_aggregate=*/false, /*required=*/true, secondary_local_avail);
			}
			return;
		}
		case ExpressionType::BOUND_LET: {
			if (is_executable)
			{
				ThrowInvariant(ctx.stage_name,
							   std::string("unlowered BOUND_LET expression in ") + op_label);
			}
			const auto *let = static_cast<const BoundLetExpression *>(expr);
			RegisterUniqueTableIndex(ctx, let->let_table_index.index, "BoundLet");
			BindingTypeMap let_avail = local_avail;
			if (secondary_local_avail != nullptr)
			{
				for (const auto &kv : *secondary_local_avail)
					let_avail[kv.first] = kv.second;
			}
			for (size_t i = 0; i < let->bindings.size(); ++i)
			{
				VerifyExpression(let->bindings[i].get(), local_avail, outer_avail, ctx, op_label,
								 /*allow_aggregate=*/false, /*required=*/true, secondary_local_avail);
				const core::LogicalType lt = let->bindings[i]
					? let->bindings[i]->return_type
					: core::LogicalType::Invalid();
				let_avail[BindingKey{let->let_table_index.index, i}] = lt;
			}
			VerifyExpression(let->body.get(), let_avail, outer_avail, ctx, op_label,
							 allow_aggregate, /*required=*/true, nullptr);
			if (ctx.opts.check_types && let->body != nullptr &&
				let->return_type.IsValid() && let->body->return_type.IsValid() &&
				!let->return_type.ExactEquals(let->body->return_type))
			{
				ThrowInvariant(
					ctx.stage_name,
					std::string("BoundLetExpression return_type does not match body return_type in ") +
						op_label);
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
					 const char *op_label,
					 bool allow_aggregate = false,
					 const BindingTypeMap *secondary_local_avail = nullptr)
{
	for (const auto &e : exprs)
	{
		VerifyExpression(e.get(), local_avail, outer_avail, ctx, op_label,
						 allow_aggregate, /*required=*/true, secondary_local_avail);
	}
}

void
ValidateProjectedColumns(const std::vector<ProjectionIndex> &projected_columns,
						 size_t col_count,
						 VerifyContext &ctx,
						 const char *op_label)
{
	std::unordered_set<size_t> seen;
	seen.reserve(projected_columns.size());
	for (const auto &pc : projected_columns)
	{
		if (pc.index >= col_count)
		{
			ThrowInvariant(ctx.stage_name,
						   std::string(op_label) + " projected_column index " +
							   std::to_string(pc.index) + " out of range (col_count=" +
							   std::to_string(col_count) + ")");
		}
		if (!seen.insert(pc.index).second)
		{
			ThrowInvariant(ctx.stage_name,
						   std::string(op_label) + " duplicate projected_column index " +
							   std::to_string(pc.index));
		}
	}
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
			return agg.groups.size() + agg.expressions.size() + agg.grouping_functions.size();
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
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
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

void
VerifyNode(const LogicalOperator &op,
		   VerifyContext &ctx,
		   const BindingTypeMap &outer_avail,
		   BindingTypeMap &out_avail)
{
	switch (op.type)
	{
		case LogicalOperatorType::LOGICAL_GET: {
			const auto &get = static_cast<const LogicalGet &>(op);
			if (!op.children.empty())
				ThrowInvariant(ctx.stage_name, "LogicalGet must be a leaf operator");
			RegisterUniqueTableIndex(ctx, get.table_index.index, "LogicalGet");
			const size_t col_count = std::max(get.output_names.size(), get.output_types.size());
			ValidateProjectedColumns(get.projected_columns, col_count, ctx, "LogicalGet");

			if (get.projected_columns.empty())
			{
				out_avail.reserve(out_avail.size() + col_count);
				for (size_t i = 0; i < col_count; ++i)
				{
					const core::LogicalType lt = (i < get.output_types.size())
						? get.output_types[i].logical_type
						: core::LogicalType::Invalid();
					out_avail[BindingKey{get.table_index.index, i}] = lt;
				}
				VerifyExpressionList(get.filters, out_avail, outer_avail, ctx, "LogicalGet");
				return;
			}

			BindingTypeMap full_avail;
			full_avail.reserve(col_count);
			for (size_t i = 0; i < col_count; ++i)
			{
				const core::LogicalType lt = (i < get.output_types.size())
					? get.output_types[i].logical_type
					: core::LogicalType::Invalid();
				full_avail[BindingKey{get.table_index.index, i}] = lt;
			}
			VerifyExpressionList(get.filters, full_avail, outer_avail, ctx, "LogicalGet");

			out_avail.reserve(out_avail.size() + get.projected_columns.size());
			for (const auto &pc : get.projected_columns)
			{
				const BindingKey bk{get.table_index.index, pc.index};
				out_avail[bk] = full_avail[bk];
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_DUMMY: {
			const auto &dummy = static_cast<const LogicalDummyScan &>(op);
			if (!op.children.empty())
				ThrowInvariant(ctx.stage_name, "LogicalDummyScan must be a leaf operator");
			RegisterUniqueTableIndex(ctx, dummy.table_index.index, "LogicalDummyScan");
			out_avail[BindingKey{dummy.table_index.index, 0}] = core::LogicalType::Boolean();
			return;
		}
		case LogicalOperatorType::LOGICAL_VALUES: {
			const auto &vals = static_cast<const LogicalValues &>(op);
			if (!op.children.empty())
				ThrowInvariant(ctx.stage_name, "LogicalValues must be a leaf operator");
			RegisterUniqueTableIndex(ctx, vals.table_index.index, "LogicalValues");
			const size_t col_count = std::max(vals.output_names.size(), vals.output_types.size());
			ValidateProjectedColumns(vals.projected_columns, col_count, ctx, "LogicalValues");

			BindingTypeMap empty_local;
			for (size_t r = 0; r < vals.rows.size(); ++r)
			{
				const auto &row = vals.rows[r];
				if (col_count > 0 && row.size() != col_count)
				{
					ThrowInvariant(ctx.stage_name,
								   "LogicalValues row " + std::to_string(r) + " width (" +
									   std::to_string(row.size()) + ") mismatches schema width (" +
									   std::to_string(col_count) + ")");
				}
				VerifyExpressionList(row, empty_local, outer_avail, ctx, "LogicalValues");
				if (ctx.opts.check_types)
				{
					for (size_t c = 0; c < row.size() && c < vals.output_types.size(); ++c)
					{
						if (row[c] != nullptr &&
							!TypesCompatibleForBinding(row[c]->return_type,
													   vals.output_types[c].logical_type))
						{
							ThrowInvariant(ctx.stage_name,
										   "LogicalValues row " + std::to_string(r) + " col " +
											   std::to_string(c) + " type mismatches output_types");
						}
					}
				}
			}

			if (vals.projected_columns.empty())
			{
				out_avail.reserve(out_avail.size() + col_count);
				for (size_t i = 0; i < col_count; ++i)
				{
					const core::LogicalType lt = (i < vals.output_types.size())
						? vals.output_types[i].logical_type
						: core::LogicalType::Invalid();
					out_avail[BindingKey{vals.table_index.index, i}] = lt;
				}
				return;
			}

			out_avail.reserve(out_avail.size() + vals.projected_columns.size());
			for (const auto &pc : vals.projected_columns)
			{
				const core::LogicalType lt = (pc.index < vals.output_types.size())
					? vals.output_types[pc.index].logical_type
					: core::LogicalType::Invalid();
				out_avail[BindingKey{vals.table_index.index, pc.index}] = lt;
			}
			return;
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
						if (it->left_avail == nullptr || it->left_avail->count(ToBindingKey(ob)) == 0)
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
			out_avail.reserve(out_avail.size() + dg.correlated_columns.size());
			for (size_t i = 0; i < dg.correlated_columns.size(); ++i)
			{
				core::LogicalType lt = (i < dg.output_types.size())
					? dg.output_types[i]
					: core::LogicalType::Invalid();
				if (matched_frame != nullptr && matched_frame->left_avail != nullptr && i < dg.outer_bindings.size())
				{
					auto oit = matched_frame->left_avail->find(ToBindingKey(dg.outer_bindings[i]));
					if (oit != matched_frame->left_avail->end())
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
				out_avail[BindingKey{dg.table_index.index, i}] = lt;
			}
			return;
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
			out_avail.reserve(out_avail.size() + ref_cols);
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
				out_avail[BindingKey{ref.table_index.index, i}] = lt;
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			const auto &proj = static_cast<const LogicalProjection &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalProjection expects one non-null child");
			RegisterUniqueTableIndex(ctx, proj.table_index.index, "LogicalProjection");
			BindingTypeMap child_avail;
			VerifyNode(*op.children[0], ctx, outer_avail, child_avail);
			VerifyExpressionList(proj.expressions, child_avail, outer_avail, ctx, "LogicalProjection");
			out_avail.reserve(out_avail.size() + proj.expressions.size());
			for (size_t i = 0; i < proj.expressions.size(); ++i)
			{
				const core::LogicalType lt = proj.expressions[i]
					? proj.expressions[i]->return_type
					: core::LogicalType::Invalid();
				out_avail[BindingKey{proj.table_index.index, i}] = lt;
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto &agg = static_cast<const LogicalAggregate &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalAggregate expects one non-null child");
			if (ctx.opts.level == InvariantLevel::Executable)
			{
				if (!agg.grouping_sets.empty() || !agg.grouping_functions.empty())
				{
					ThrowInvariant(ctx.stage_name,
								   "unlowered GROUPING SETS / GROUPING() in LogicalAggregate");
				}
				if (agg.groups.empty() && agg.expressions.empty())
				{
					ThrowInvariant(ctx.stage_name,
								   "unlowered 0-group 0-aggregate LogicalAggregate");
				}
			}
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
			if (!agg.grouping_functions.empty())
			{
				RegisterUniqueTableIndex(ctx, agg.grouping_func_index.index,
										 "LogicalAggregate(grouping_func)");
			}
			for (const auto &gs : agg.grouping_sets)
			{
				for (size_t idx : gs)
				{
					if (idx >= agg.groups.size())
					{
						ThrowInvariant(ctx.stage_name,
									   "LogicalAggregate grouping_sets index out of range");
					}
				}
			}
			for (const auto &gf : agg.grouping_functions)
			{
				for (size_t idx : gf)
				{
					if (idx >= agg.groups.size())
					{
						ThrowInvariant(ctx.stage_name,
									   "LogicalAggregate grouping_functions index out of range");
					}
				}
			}
			BindingTypeMap child_avail;
			VerifyNode(*op.children[0], ctx, outer_avail, child_avail);
			VerifyExpressionList(agg.groups, child_avail, outer_avail, ctx, "LogicalAggregate(groups)");
			VerifyExpressionList(agg.expressions, child_avail, outer_avail, ctx, "LogicalAggregate(aggs)",
								 /*allow_aggregate=*/true);
			out_avail.reserve(
				out_avail.size() + agg.groups.size() + agg.expressions.size() +
				agg.grouping_functions.size());
			for (size_t i = 0; i < agg.groups.size(); ++i)
			{
				const core::LogicalType lt = agg.groups[i]
					? agg.groups[i]->return_type
					: core::LogicalType::Invalid();
				out_avail[BindingKey{agg.group_index.index, i}] = lt;
			}
			for (size_t i = 0; i < agg.expressions.size(); ++i)
			{
				const core::LogicalType lt = agg.expressions[i]
					? agg.expressions[i]->return_type
					: core::LogicalType::Invalid();
				out_avail[BindingKey{agg.aggregate_index.index, i}] = lt;
			}
			for (size_t i = 0; i < agg.grouping_functions.size(); ++i)
			{
				out_avail[BindingKey{agg.grouping_func_index.index, i}] =
					core::LogicalType::Integer();
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION: {
			const auto &setop = static_cast<const LogicalSetOperation &>(op);
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalSetOperation expects two non-null children");
			if (ctx.opts.level == InvariantLevel::Executable &&
				(setop.setop_type != SetOperationType::UNION || !setop.all))
			{
				ThrowInvariant(ctx.stage_name,
							   "unlowered non-UNION-ALL LogicalSetOperation");
			}
			RegisterUniqueTableIndex(ctx, setop.table_index.index, "LogicalSetOperation");
			BindingTypeMap branch_avail;
			VerifyNode(*op.children[0], ctx, outer_avail, branch_avail);
			branch_avail.clear();
			VerifyNode(*op.children[1], ctx, outer_avail, branch_avail);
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
			if (ctx.opts.check_types && !setop.output_types.empty())
			{
				const LogicalRootSchema left_schema = CaptureLogicalRootSchema(*op.children[0]);
				const LogicalRootSchema right_schema = CaptureLogicalRootSchema(*op.children[1]);
				for (size_t i = 0; i < setop.output_types.size(); ++i)
				{
					if (left_schema.IsKnown() && i < left_schema.types.size() &&
						!TypesCompatibleForBinding(left_schema.types[i], setop.output_types[i]))
					{
						ThrowInvariant(ctx.stage_name,
									   "LogicalSetOperation left branch column " +
										   std::to_string(i) + " type mismatches output_types");
					}
					if (right_schema.IsKnown() && i < right_schema.types.size() &&
						!TypesCompatibleForBinding(right_schema.types[i], setop.output_types[i]))
					{
						ThrowInvariant(ctx.stage_name,
									   "LogicalSetOperation right branch column " +
										   std::to_string(i) + " type mismatches output_types");
					}
				}
			}
			out_avail.reserve(out_avail.size() + col_count);
			for (size_t i = 0; i < col_count; ++i)
			{
				const core::LogicalType lt = (i < setop.output_types.size())
					? setop.output_types[i]
					: core::LogicalType::Invalid();
				out_avail[BindingKey{setop.table_index.index, i}] = lt;
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto &win = static_cast<const LogicalWindow &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalWindow expects one non-null child");
			RegisterUniqueTableIndex(ctx, win.table_index.index, "LogicalWindow");
			VerifyNode(*op.children[0], ctx, outer_avail, out_avail);
			VerifyExpressionList(win.partitions, out_avail, outer_avail, ctx, "LogicalWindow(partition)");
			for (const auto &ord : win.orders)
			{
				VerifyExpression(ord.expression.get(), out_avail, outer_avail, ctx,
								 "LogicalWindow(order)", /*allow_aggregate=*/false, /*required=*/true);
			}
			for (const auto &we : win.window_exprs)
			{
				VerifyExpressionList(we.args, out_avail, outer_avail, ctx, "LogicalWindow(arg)");
				VerifyExpression(we.filter_expr.get(), out_avail, outer_avail, ctx,
								 "LogicalWindow(filter)", /*allow_aggregate=*/false, /*required=*/false);
			}
			const size_t win_cols = std::max(win.function_names.size(), win.window_exprs.size());
			out_avail.reserve(out_avail.size() + win_cols);
			for (size_t i = 0; i < win_cols; ++i)
			{
				const core::LogicalType lt = (i < win.window_exprs.size())
					? win.window_exprs[i].return_type
					: core::LogicalType::Invalid();
				out_avail[BindingKey{win.table_index.index, i}] = lt;
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			const auto &flt = static_cast<const LogicalFilter &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalFilter expects one non-null child");
			VerifyNode(*op.children[0], ctx, outer_avail, out_avail);
			VerifyExpressionList(flt.expressions, out_avail, outer_avail, ctx, "LogicalFilter");
			return;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			const auto &ord = static_cast<const LogicalOrder &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalOrder expects one non-null child");
			VerifyNode(*op.children[0], ctx, outer_avail, out_avail);
			for (const auto &node : ord.orders)
			{
				VerifyExpression(node.expression.get(), out_avail, outer_avail, ctx,
								 "LogicalOrder", /*allow_aggregate=*/false, /*required=*/true);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			const auto &dist = static_cast<const LogicalDistinct &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalDistinct expects one non-null child");
			if (ctx.opts.level == InvariantLevel::Executable &&
				(dist.is_distinct_on || !dist.distinct_on_orders.empty()))
			{
				ThrowInvariant(ctx.stage_name, "unlowered DISTINCT ON LogicalDistinct");
			}
			VerifyNode(*op.children[0], ctx, outer_avail, out_avail);
			VerifyExpressionList(dist.expressions, out_avail, outer_avail, ctx, "LogicalDistinct");
			for (const auto &ord : dist.distinct_on_orders)
			{
				VerifyExpression(ord.expression.get(), out_avail, outer_avail, ctx,
								 "LogicalDistinct(order)", /*allow_aggregate=*/false, /*required=*/true);
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto &lim = static_cast<const LogicalLimit &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalLimit expects one non-null child");
			VerifyNode(*op.children[0], ctx, outer_avail, out_avail);
			VerifyExpression(lim.limit_count.get(), out_avail, outer_avail, ctx, "LogicalLimit");
			VerifyExpression(lim.limit_offset.get(), out_avail, outer_avail, ctx, "LogicalLimit");
			return;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
			const auto &exp = static_cast<const LogicalExpandRows &>(op);
			if (op.children.size() != 1 || op.children[0] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalExpandRows expects one non-null child");
			VerifyNode(*op.children[0], ctx, outer_avail, out_avail);
			VerifyExpression(exp.repeat_count.get(), out_avail, outer_avail, ctx,
							 "LogicalExpandRows", /*allow_aggregate=*/false, /*required=*/true);
			return;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalCrossProduct expects two non-null children");
			VerifyNode(*op.children[0], ctx, outer_avail, out_avail);
			BindingTypeMap right_avail;
			VerifyNode(*op.children[1], ctx, outer_avail, right_avail);
			out_avail.reserve(out_avail.size() + right_avail.size());
			for (const auto &kv : right_avail)
				out_avail[kv.first] = kv.second;
			return;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			const auto &join = static_cast<const LogicalComparisonJoin &>(op);
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalJoin expects two non-null children");
			const bool allow_dep = (ctx.opts.level == InvariantLevel::Always);
			if (join.IsDependent() && !allow_dep)
			{
				ThrowInvariant(ctx.stage_name,
							   "unresolved dependent join survived past logical normalization");
			}
			if (join.mark_index.has_value())
				RegisterUniqueTableIndex(ctx, join.mark_index->index, "LogicalJoin(mark)");

			BindingTypeMap left_avail;
			VerifyNode(*op.children[0], ctx, outer_avail, left_avail);
			BindingTypeMap right_avail;
			if (join.IsDependent())
			{
				BindingTypeMap dep_outer = outer_avail;
				dep_outer.reserve(outer_avail.size() + left_avail.size());
				for (const auto &kv : left_avail)
					dep_outer[kv.first] = kv.second;
				DelimScopeFrame frame;
				frame.left_avail = &left_avail;
				frame.corr_width = join.correlated_columns.size();
				frame.is_dependent_join = true;
				ScopedDelimFrame delim_guard(ctx.delim_scopes, std::move(frame));
				VerifyNode(*op.children[1], ctx, dep_outer, right_avail);
			}
			else if (join.IsDelim())
			{
				for (const auto &cb : join.correlated_columns)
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
				frame.left_avail = &left_avail;
				frame.corr_width = join.correlated_columns.size();
				frame.is_dependent_join = false;
				ScopedDelimFrame delim_guard(ctx.delim_scopes, std::move(frame));
				VerifyNode(*op.children[1], ctx, outer_avail, right_avail);
			}
			else
			{
				VerifyNode(*op.children[1], ctx, outer_avail, right_avail);
			}

			VerifyExpressionList(join.conditions, left_avail, outer_avail, ctx, "LogicalJoin",
								 /*allow_aggregate=*/false, &right_avail);

			const bool include_right =
				(join.join_type != JOIN_SEMI &&
				 join.join_type != JOIN_ANTI &&
				 join.join_type != JOIN_MARK);
			if (out_avail.empty())
			{
				out_avail = std::move(left_avail);
			}
			else
			{
				out_avail.reserve(out_avail.size() + left_avail.size() +
								  (include_right ? right_avail.size() : 0));
				for (const auto &kv : left_avail)
					out_avail[kv.first] = kv.second;
			}
			if (join.mark_index.has_value())
				out_avail[BindingKey{join.mark_index->index, 0}] = core::LogicalType::Boolean();
			if (include_right)
			{
				out_avail.reserve(out_avail.size() + right_avail.size());
				for (const auto &kv : right_avail)
					out_avail[kv.first] = kv.second;
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
			const auto &cte = static_cast<const LogicalMaterializedCTE &>(op);
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr)
				ThrowInvariant(ctx.stage_name, "LogicalMaterializedCTE expects two non-null children");
			if (cte.output_bindings.empty())
				ThrowInvariant(ctx.stage_name, "LogicalMaterializedCTE has empty output_bindings");
			RegisterUniqueTableIndex(ctx, cte.table_index.index, "LogicalMaterializedCTE");
			BindingTypeMap prod_avail;
			VerifyNode(*op.children[0], ctx, outer_avail, prod_avail);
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
			VerifyNode(*op.children[1], ctx, outer_avail, out_avail);
			return;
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

			BindingTypeMap nr_avail;
			VerifyNode(*op.children[0], ctx, outer_avail, nr_avail);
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
				BindingTypeMap rec_avail;
				VerifyNode(*op.children[1], ctx, outer_avail, rec_avail);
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
			VerifyNode(*op.children[2], ctx, outer_avail, out_avail);
			return;
		}
	}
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
	BindingTypeMap root_avail;
	VerifyNode(root, ctx, empty_outer, root_avail);
}

LogicalRootSchema
CaptureLogicalRootSchema(const LogicalOperator &root)
{
	LogicalRootSchema schema;
	std::vector<LogicalOutputColumn> cols;
	if (!TryCollectLogicalOutputs(&root, cols, /*respect_projected_columns=*/true))
	{
		schema.status = SchemaCaptureStatus::Unsupported;
		return schema;
	}
	schema.types.reserve(cols.size());
	schema.names.reserve(cols.size());
	for (auto &c : cols)
	{
		schema.types.push_back(std::move(c.type));
		schema.names.push_back(std::move(c.name));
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
		if (i < expected.names.size() && !expected.names[i].empty())
		{
			const std::string actual_name =
				(i < actual.names.size()) ? actual.names[i] : std::string{};
			if (actual_name != expected.names[i])
			{
				ThrowInvariant(stage_name,
							   "root output column " + std::to_string(i) + " name changed from '" +
								   expected.names[i] + "' to '" + actual_name + "'");
			}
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
HashString(const std::string &s, uint64_t &h) noexcept
{
	HashMixU64(h, static_cast<uint64_t>(s.size()));
	for (unsigned char c : s)
		HashMixU64(h, static_cast<uint64_t>(c));
}

inline void
HashStringVec(const std::vector<std::string> &vec, uint64_t &h) noexcept
{
	HashMixU64(h, static_cast<uint64_t>(vec.size()));
	for (const auto &s : vec)
		HashString(s, h);
}

inline void
HashLogicalType(const core::LogicalType &t, uint64_t &h) noexcept
{
	HashMixU64(h, static_cast<uint64_t>(t.id));
	HashMixU64(h, static_cast<uint64_t>(t.physical_type));
	HashMixU64(h, static_cast<uint64_t>(t.capabilities));
	HashMixU64(h, static_cast<uint64_t>(t.precision));
	HashMixU64(h, static_cast<uint64_t>(static_cast<uint8_t>(t.scale)));
	HashMixU64(h, static_cast<uint64_t>(t.flags));
	HashMixU64(h, static_cast<uint64_t>(t.fixed_byte_len));
	HashMixU64(h, static_cast<uint64_t>(t.ext_handle));
	HashMixU64(h, static_cast<uint64_t>(t.collation_tag));
}

inline void
HashWindowRangeOffset(const WindowRangeOffset &off, uint64_t &h) noexcept
{
	HashMixU64(h, static_cast<uint64_t>(off.kind));
	HashMixU64(h, (off.is_null ? 1ULL : 0ULL) |
					  (off.is_negative ? 2ULL : 0ULL) |
					  (off.is_nan ? 4ULL : 0ULL));
	HashMixU64(h, static_cast<uint64_t>(static_cast<uint8_t>(off.decimal_scale)));
	HashMixU64(h, static_cast<uint64_t>(static_cast<uint8_t>(off.inf_sign)));
	HashMixU64(h, static_cast<uint64_t>(off.i64_val));
	HashMixU64(h, static_cast<uint64_t>(off.wide_val));
	HashMixU64(h, static_cast<uint64_t>(static_cast<unsigned __int128>(off.wide_val) >> 64));
	uint64_t f64_bits = 0;
	std::memcpy(&f64_bits, &off.f64_val, sizeof(f64_bits));
	HashMixU64(h, f64_bits);
	for (uint8_t b : off.interval_bytes)
		HashMixU64(h, static_cast<uint64_t>(b));
}

inline void
HashBinding(const ColumnBinding &b, uint64_t &h) noexcept
{
	HashMixU64(h, b.table_index.index);
	HashMixU64(h, b.column_index.index);
}

void
HashExpressionNotNullFlags(const Expression *expr, uint64_t &h) noexcept
{
	if (expr == nullptr)
		return;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
			HashMixU64(h, static_cast<const BoundColumnRefExpression *>(expr)->not_null ? 1ULL : 0ULL);
			return;
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			for (const auto &ch : fn->children)
				HashExpressionNotNullFlags(ch.get(), h);
			HashExpressionNotNullFlags(fn->filter_expr.get(), h);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			for (const auto &ch : agg->children)
				HashExpressionNotNullFlags(ch.get(), h);
			HashExpressionNotNullFlags(agg->filter_expr.get(), h);
			for (const auto &ok : agg->order_by)
				HashExpressionNotNullFlags(ok.expr.get(), h);
			for (const auto &da : agg->direct_args)
				HashExpressionNotNullFlags(da.get(), h);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &ch : conj->children)
				HashExpressionNotNullFlags(ch.get(), h);
			return;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				HashExpressionNotNullFlags(chk.when_expr.get(), h);
				HashExpressionNotNullFlags(chk.then_expr.get(), h);
			}
			HashExpressionNotNullFlags(c->else_expr.get(), h);
			return;
		}
		case ExpressionType::BOUND_CAST:
			HashExpressionNotNullFlags(static_cast<const BoundCastExpression *>(expr)->child.get(), h);
			return;
		case ExpressionType::BOUND_SUBQUERY: {
			const auto *subq = static_cast<const BoundSubqueryExpression *>(expr);
			for (const auto &ch : subq->children)
				HashExpressionNotNullFlags(ch.get(), h);
			return;
		}
		case ExpressionType::BOUND_LET: {
			const auto *let = static_cast<const BoundLetExpression *>(expr);
			for (const auto &b : let->bindings)
				HashExpressionNotNullFlags(b.get(), h);
			HashExpressionNotNullFlags(let->body.get(), h);
			return;
		}
		default:
			return;
	}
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
	HashExpressionNotNullFlags(expr, h);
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
			HashMixU64(h, g.is_partitioned ? 1ULL : 0ULL);
			HashMixU64(h, g.partitions.size());
			for (const auto &part : g.partitions)
			{
				HashMixU64(h, part.relid);
				HashMixU64(h, part.parent_to_leaf_attno.size());
				for (int16_t attno : part.parent_to_leaf_attno)
					HashMixU64(h, static_cast<uint64_t>(static_cast<uint16_t>(attno)));
			}
			HashMixU64(h, static_cast<uint64_t>(g.tablesample.method));
			uint64_t pct_bits = 0;
			std::memcpy(&pct_bits, &g.tablesample.sample_percent, sizeof(pct_bits));
			HashMixU64(h, pct_bits);
			HashMixU64(h, g.tablesample.repeat_seed);
			HashMixU64(h, g.tablesample.has_repeat_seed ? 1ULL : 0ULL);
			HashStringVec(g.output_names, h);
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
			HashStringVec(v.output_names, h);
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
			HashStringVec(p.output_names, h);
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
			HashMixU64(h, d.is_distinct_on ? 1ULL : 0ULL);
			HashMixU64(h, d.expressions.size());
			for (const auto &e : d.expressions)
				HashExpression(e.get(), h);
			HashMixU64(h, d.distinct_on_orders.size());
			for (const auto &ord : d.distinct_on_orders)
			{
				HashMixU64(h, ord.ascending ? 1ULL : 0ULL);
				HashMixU64(h, ord.nulls_first ? 1ULL : 0ULL);
				HashExpression(ord.expression.get(), h);
			}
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
			HashStringVec(w.output_names, h);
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
				HashString(we.function_name, h);
				HashLogicalType(we.return_type, h);
				HashMixU64(h, static_cast<uint64_t>(we.kind));
				HashMixU64(h, static_cast<uint64_t>(we.frame_mode));
				HashMixU64(h, static_cast<uint64_t>(we.frame_start));
				HashMixU64(h, static_cast<uint64_t>(we.frame_end));
				HashMixU64(h, static_cast<uint64_t>(we.frame_exclude));
				HashMixU64(h, static_cast<uint64_t>(we.start_offset));
				HashMixU64(h, static_cast<uint64_t>(we.end_offset));
				HashWindowRangeOffset(we.start_range_offset, h);
				HashWindowRangeOffset(we.end_range_offset, h);
				HashMixU64(h, we.args.size());
				for (const auto &a : we.args)
					HashExpression(a.get(), h);
				HashExpression(we.filter_expr.get(), h);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			const auto &j = static_cast<const LogicalComparisonJoin &>(op);
			HashMixU64(h, static_cast<uint64_t>(j.join_type));
			HashMixU64(h, static_cast<uint64_t>(j.correlation_mode));
			HashMixU64(h, j.convert_mark_to_semi ? 1ULL : 0ULL);
			HashMixU64(h, j.invert_result ? 1ULL : 0ULL);
			HashMixU64(h, j.null_keys_match ? 1ULL : 0ULL);
			HashMixU64(h, j.null_aware_mark ? 1ULL : 0ULL);
			HashMixU64(h, j.mark_index.has_value() ? j.mark_index->index : 0xffffffffULL);
			HashMixU64(h, j.conditions.size());
			for (const auto &c : j.conditions)
				HashExpression(c.get(), h);
			HashMixU64(h, j.any_join ? 1ULL : 0ULL);
			HashMixU64(h, j.has_branch_guard ? 1ULL : 0ULL);
			HashMixU64(h, j.correlated_columns.size());
			for (const auto &cb : j.correlated_columns)
				HashBinding(cb, h);
			break;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto &a = static_cast<const LogicalAggregate &>(op);
			HashMixU64(h, a.group_index.index);
			HashMixU64(h, a.aggregate_index.index);
			HashMixU64(h, a.grouping_func_index.index);
			HashStringVec(a.group_names, h);
			HashStringVec(a.aggregate_names, h);
			HashMixU64(h, a.groups.size());
			for (const auto &g : a.groups)
				HashExpression(g.get(), h);
			HashMixU64(h, a.expressions.size());
			for (const auto &e : a.expressions)
				HashExpression(e.get(), h);
			HashMixU64(h, a.grouping_sets.size());
			for (const auto &gs : a.grouping_sets)
			{
				HashMixU64(h, gs.size());
				for (size_t idx : gs)
					HashMixU64(h, idx);
			}
			HashMixU64(h, a.grouping_functions.size());
			for (const auto &gf : a.grouping_functions)
			{
				HashMixU64(h, gf.size());
				for (size_t idx : gf)
					HashMixU64(h, idx);
			}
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
			HashStringVec(s.output_names, h);
			HashMixU64(h, static_cast<uint64_t>(s.setop_type));
			HashMixU64(h, s.all ? 1ULL : 0ULL);
			HashMixU64(h, s.output_types.size());
			for (const auto &ot : s.output_types)
				HashLogicalType(ot, h);
			break;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
			const auto &m = static_cast<const LogicalMaterializedCTE &>(op);
			HashMixU64(h, m.table_index.index);
			HashStringVec(m.output_names, h);
			HashMixU64(h, m.output_bindings.size());
			for (const auto &b : m.output_bindings)
				HashBinding(b, h);
			break;
		}
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
			const auto &rc = static_cast<const LogicalRecursiveCTE &>(op);
			HashMixU64(h, rc.table_index.index);
			HashMixU64(h, rc.working_table_index.index);
			HashStringVec(rc.output_names, h);
			HashMixU64(h, rc.union_all ? 1ULL : 0ULL);
			HashMixU64(h, rc.output_bindings.size());
			for (const auto &b : rc.output_bindings)
				HashBinding(b, h);
			HashMixU64(h, rc.recursive_output_bindings.size());
			for (const auto &b : rc.recursive_output_bindings)
				HashBinding(b, h);
			HashMixU64(h, rc.output_types.size());
			for (const auto &ot : rc.output_types)
				HashLogicalType(ot, h);
			break;
		}
		case LogicalOperatorType::LOGICAL_CTE_REF: {
			const auto &r = static_cast<const LogicalCTERef &>(op);
			HashMixU64(h, r.table_index.index);
			HashMixU64(h, r.cte_index.index);
			HashStringVec(r.output_names, h);
			HashMixU64(h, r.output_types.size());
			for (const auto &ot : r.output_types)
				HashLogicalType(ot.logical_type, h);
			break;
		}
		case LogicalOperatorType::LOGICAL_DELIM_GET: {
			const auto &d = static_cast<const LogicalDelimGet &>(op);
			HashMixU64(h, d.table_index.index);
			HashStringVec(d.output_names, h);
			HashMixU64(h, d.correlated_columns.size());
			for (const auto &cb : d.correlated_columns)
				HashBinding(cb, h);
			HashMixU64(h, d.outer_bindings.size());
			for (const auto &ob : d.outer_bindings)
				HashBinding(ob, h);
			HashMixU64(h, d.output_types.size());
			for (const auto &ot : d.output_types)
				HashLogicalType(ot, h);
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

namespace {

const char *
LogicalOpTypeLabel(LogicalOperatorType type) noexcept
{
	switch (type)
	{
		case LogicalOperatorType::LOGICAL_GET:
			return "LogicalGet";
		case LogicalOperatorType::LOGICAL_DUMMY:
			return "LogicalDummyScan";
		case LogicalOperatorType::LOGICAL_VALUES:
			return "LogicalValues";
		case LogicalOperatorType::LOGICAL_PROJECTION:
			return "LogicalProjection";
		case LogicalOperatorType::LOGICAL_FILTER:
			return "LogicalFilter";
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
			return "LogicalComparisonJoin";
		case LogicalOperatorType::LOGICAL_DELIM_GET:
			return "LogicalDelimGet";
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			return "LogicalCrossProduct";
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
			return "LogicalAggregate";
		case LogicalOperatorType::LOGICAL_ORDER:
			return "LogicalOrder";
		case LogicalOperatorType::LOGICAL_LIMIT:
			return "LogicalLimit";
		case LogicalOperatorType::LOGICAL_DISTINCT:
			return "LogicalDistinct";
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
			return "LogicalSetOperation";
		case LogicalOperatorType::LOGICAL_WINDOW:
			return "LogicalWindow";
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			return "LogicalMaterializedCTE";
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			return "LogicalRecursiveCTE";
		case LogicalOperatorType::LOGICAL_CTE_REF:
			return "LogicalCTERef";
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			return "LogicalExpandRows";
	}
	return "LogicalUnknown";
}

const char *
JoinTypeLabel(int jt) noexcept
{
	switch (jt)
	{
		case JOIN_INNER:
			return "INNER";
		case JOIN_LEFT:
			return "LEFT";
		case JOIN_FULL:
			return "FULL";
		case JOIN_RIGHT:
			return "RIGHT";
		case JOIN_SEMI:
			return "SEMI";
		case JOIN_ANTI:
			return "ANTI";
		case JOIN_SINGLE:
			return "SINGLE";
		case JOIN_MARK:
			return "MARK";
		default:
			return "OTHER";
	}
}

void
FormatLogicalNode(const LogicalOperator &op, size_t depth, std::string &out)
{
	out.append(depth * 2, ' ');
	out += LogicalOpTypeLabel(op.type);

	switch (op.type)
	{
		case LogicalOperatorType::LOGICAL_GET: {
			const auto &g = static_cast<const LogicalGet &>(op);
			out += " [tbl=" + std::to_string(g.table_index.index);
			if (!g.table_name.empty())
				out += " rel=" + g.table_name;
			else if (g.relid != 0)
				out += " relid=" + std::to_string(g.relid);
			if (!g.projected_columns.empty())
				out += " proj=" + std::to_string(g.projected_columns.size());
			if (!g.filters.empty())
				out += " filters=" + std::to_string(g.filters.size());
			if (g.is_partitioned)
				out += " parts=" + std::to_string(g.partitions.size());
			out += "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_DUMMY: {
			const auto &d = static_cast<const LogicalDummyScan &>(op);
			out += " [tbl=" + std::to_string(d.table_index.index) + "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_VALUES: {
			const auto &v = static_cast<const LogicalValues &>(op);
			out += " [tbl=" + std::to_string(v.table_index.index) +
				   " rows=" + std::to_string(v.rows.size()) + "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			const auto &p = static_cast<const LogicalProjection &>(op);
			out += " [tbl=" + std::to_string(p.table_index.index) +
				   " exprs=" + std::to_string(p.expressions.size()) + "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			const auto &f = static_cast<const LogicalFilter &>(op);
			out += " [exprs=" + std::to_string(f.expressions.size()) + "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			const auto &j = static_cast<const LogicalComparisonJoin &>(op);
			out += " [type=";
			out += JoinTypeLabel(j.join_type);
			if (j.IsDependent())
				out += " mode=DEPENDENT";
			else if (j.IsDelim())
				out += " mode=DELIM";
			out += " conds=" + std::to_string(j.conditions.size());
			if (j.mark_index.has_value())
				out += " mark=" + std::to_string(j.mark_index->index);
			if (!j.correlated_columns.empty())
				out += " corr=" + std::to_string(j.correlated_columns.size());
			out += "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_DELIM_GET: {
			const auto &d = static_cast<const LogicalDelimGet &>(op);
			out += " [tbl=" + std::to_string(d.table_index.index) +
				   " corr=" + std::to_string(d.correlated_columns.size()) + "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto &a = static_cast<const LogicalAggregate &>(op);
			out += " [grp_tbl=" + std::to_string(a.group_index.index) +
				   " agg_tbl=" + std::to_string(a.aggregate_index.index) +
				   " groups=" + std::to_string(a.groups.size()) +
				   " aggs=" + std::to_string(a.expressions.size()) + "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			const auto &o = static_cast<const LogicalOrder &>(op);
			out += " [keys=" + std::to_string(o.orders.size()) + "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto &l = static_cast<const LogicalLimit &>(op);
			out += " [has_count=" + std::string(l.limit_count ? "1" : "0") +
				   " has_offset=" + std::string(l.limit_offset ? "1" : "0") +
				   (l.limit_with_ties ? " ties=1]" : "]");
			break;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			const auto &d = static_cast<const LogicalDistinct &>(op);
			out += " [exprs=" + std::to_string(d.expressions.size()) + "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION: {
			const auto &s = static_cast<const LogicalSetOperation &>(op);
			out += " [tbl=" + std::to_string(s.table_index.index) +
				   " all=" + std::string(s.all ? "1" : "0") + "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto &w = static_cast<const LogicalWindow &>(op);
			out += " [tbl=" + std::to_string(w.table_index.index) +
				   " exprs=" + std::to_string(w.window_exprs.size());
			if (w.rank_limit > 0)
				out += " rank_limit=" + std::to_string(w.rank_limit);
			out += "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
			const auto &m = static_cast<const LogicalMaterializedCTE &>(op);
			out += " [cte=" + std::to_string(m.table_index.index) +
				   " cols=" + std::to_string(m.output_bindings.size()) + "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
			const auto &rc = static_cast<const LogicalRecursiveCTE &>(op);
			out += " [cte=" + std::to_string(rc.table_index.index) +
				   " work=" + std::to_string(rc.working_table_index.index) + "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_CTE_REF: {
			const auto &r = static_cast<const LogicalCTERef &>(op);
			out += " [tbl=" + std::to_string(r.table_index.index) +
				   " cte=" + std::to_string(r.cte_index.index) + "]";
			break;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			break;
	}
	out += "\n";

	for (const auto &ch : op.children)
	{
		if (ch)
		{
			FormatLogicalNode(*ch, depth + 1, out);
		}
		else
		{
			out.append((depth + 1) * 2, ' ');
			out += "<null>\n";
		}
	}
}

}  // namespace

std::string
FormatLogicalPlanTree(const LogicalOperator &root)
{
	std::string out;
	FormatLogicalNode(root, 0, out);
	return out;
}

}  // namespace yaap
