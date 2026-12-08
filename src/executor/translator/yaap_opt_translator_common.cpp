#include "translator/yaap_pipeline_init_internal.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "buffer_manager/yaap_buffer_shared.hpp"
#include "buffer_manager/yaap_segmented_tdc.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "expression/expr_compiler.hpp"

extern "C" {
#include "utils/errcodes.h"
}

#include <cerrno>
#include <cctype>
#include <cstdlib>

namespace pg_yaap::optimizer_translator_detail {

bool
BuildOrderedOutputBindingsForRefs(const std::vector<ColumnRef> &requested_refs,
								  const std::vector<ColumnRef> &raw_refs,
								  const std::vector<yaap::PhysicalOperator::OutputColumn> &raw_outputs,
								  std::vector<yaap::PhysicalOperator::OutputColumn> &out_bindings)
{
	if (raw_refs.size() != raw_outputs.size())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: output binding alignment size mismatch requested=%zu raw_refs=%zu raw_outputs=%zu",
				 requested_refs.size(),
				 raw_refs.size(),
				 raw_outputs.size());
		return false;
	}

	if (requested_refs.size() == raw_refs.size())
	{
		bool identical = true;
		for (size_t i = 0; i < requested_refs.size(); ++i)
		{
			if (requested_refs[i] != raw_refs[i])
			{
				if (pg_yaap_trace_hooks)
					elog(LOG,
						 "pg_yaap: output binding alignment order mismatch idx=%zu requested=(%zu,%zu) raw=(%zu,%zu)",
						 i,
						 requested_refs[i].table_index.index,
						 requested_refs[i].column_index.index,
						 raw_refs[i].table_index.index,
						 raw_refs[i].column_index.index);
				identical = false;
				break;
			}
		}
		if (identical)
		{
			out_bindings = raw_outputs;
			return true;
		}
	}

	out_bindings.clear();
	out_bindings.reserve(requested_refs.size());
	std::vector<bool> used(raw_refs.size(), false);
	for (const ColumnRef &ref : requested_refs)
	{
		bool matched = false;
		for (size_t i = 0; i < raw_refs.size(); ++i)
		{
			if (used[i] || ref != raw_refs[i])
				continue;
			out_bindings.push_back(raw_outputs[i]);
			used[i] = true;
			matched = true;
			break;
		}
		if (!matched)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG,
					 "pg_yaap: output binding alignment missing requested=(%zu,%zu) raw_refs=%zu",
					 ref.table_index.index,
					 ref.column_index.index,
					 raw_refs.size());
			return false;
		}
	}
	return true;
}

namespace {

std::unique_ptr<Expression>
RewritePipelineFilterExpr(const Expression *expr,
						 const PhysicalOperator *source_op)
{
	if (expr == nullptr)
		return nullptr;

	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
		{
			const auto *column = static_cast<const BoundColumnRefExpression *>(expr);
			if (source_op != nullptr)
			{
				if ((source_op->type == PhysicalOperatorType::FILTER ||
					 source_op->type == PhysicalOperatorType::ORDER_BY ||
					 source_op->type == PhysicalOperatorType::LIMIT) &&
					source_op->children.size() == 1 &&
					source_op->children[0] != nullptr)
					return RewritePipelineFilterExpr(expr, source_op->children[0].get());
				if (source_op->type == PhysicalOperatorType::PROJECTION)
				{
					const auto *projection = static_cast<const PhysicalProjection *>(source_op);
					const bool refers_to_projection_output =
						column->binding.table_index.index == projection->table_index.index;
					const size_t ordinal = column->binding.column_index.index;
					if (refers_to_projection_output &&
						ordinal < projection->select_list.size() &&
						projection->children.size() == 1 &&
						projection->children[0] != nullptr)
						return RewritePipelineFilterExpr(projection->select_list[ordinal], projection->children[0].get());
				}
			}
			return column->Clone();
		}
		case ExpressionType::BOUND_CONSTANT:
		{
			const auto *constant = static_cast<const BoundConstantExpression *>(expr);
			return constant->Clone();
		}
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return expr->Copy();
		case ExpressionType::BOUND_AGGREGATE:
		{
			const auto *aggregate = static_cast<const BoundAggregateExpression *>(expr);
			elog(ERROR,
				 "pg_yaap: optimizer filter expression still contains aggregate %s; physical planner must canonicalize it",
				 aggregate->function_name.c_str());
			return nullptr;
		}
		case ExpressionType::BOUND_FUNCTION:
		{
			const auto *function = static_cast<const BoundFunctionExpression *>(expr);
			auto clone = function->CloneHeader();
			for (const auto &child : function->children)
				clone->children.push_back(RewritePipelineFilterExpr(child.get(), source_op));
			return clone;
		}
		case ExpressionType::BOUND_CONJUNCTION:
		{
			const auto *conjunction = static_cast<const BoundConjunctionExpression *>(expr);
			auto clone = std::make_unique<BoundConjunctionExpression>(conjunction->conjunction_kind);
			clone->return_type = conjunction->return_type;
			for (const auto &child : conjunction->children)
				clone->children.push_back(RewritePipelineFilterExpr(child.get(), source_op));
			return clone;
		}
		case ExpressionType::BOUND_CASE:
		{
			const auto *cs = static_cast<const BoundCaseExpression *>(expr);
			auto clone = std::make_unique<BoundCaseExpression>(cs->return_type);
			clone->case_checks.reserve(cs->case_checks.size());
			for (const auto &chk : cs->case_checks)
			{
				yaap::CaseCheck out_chk;
				out_chk.when_expr = RewritePipelineFilterExpr(chk.when_expr.get(), source_op);
				out_chk.then_expr = RewritePipelineFilterExpr(chk.then_expr.get(), source_op);
				clone->case_checks.push_back(std::move(out_chk));
			}
			if (cs->else_expr)
				clone->else_expr = RewritePipelineFilterExpr(cs->else_expr.get(), source_op);
			return clone;
		}
		case ExpressionType::BOUND_CAST:
		{
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			return std::make_unique<BoundCastExpression>(
				RewritePipelineFilterExpr(cast->child.get(), source_op),
				cast->return_type,
				cast->bound_fn,
				cast->try_cast);
		}
		default:
			return nullptr;
	}
}

} // namespace

bool
UseInt32CharDecodeForType(Oid type_oid, int32 typmod)
{
	return yaap::postgres::PgEdgeCodec::IsPgSingleByteCharType(type_oid, typmod);
}

dsa_pointer
BuildFilterArray(dsa_area *dsa, const void *data, size_t elem_size, size_t count)
{
	if (count == 0)
		return InvalidDsaPointer;
	dsa_pointer dp = dsa_allocate0(dsa, elem_size * count);
	if (!DsaPointerIsValid(dp))
		return InvalidDsaPointer;
	std::memcpy(dsa_get_address(dsa, dp), data, elem_size * count);
	return dp;
}

dsa_pointer
BuildCharArray(dsa_area *dsa, const std::vector<char> &bytes)
{
	if (bytes.empty())
		return InvalidDsaPointer;
	dsa_pointer dp = dsa_allocate0(dsa, bytes.size());
	if (!DsaPointerIsValid(dp))
		return InvalidDsaPointer;
	std::memcpy(dsa_get_address(dsa, dp), bytes.data(), bytes.size());
	return dp;
}

uint32_t
EstimateOutputRows(QueryDesc *qd)
{
	double plan_rows = 1024.0;
	if (qd != nullptr && qd->plannedstmt != nullptr && qd->plannedstmt->planTree != nullptr)
		plan_rows = qd->plannedstmt->planTree->plan_rows;
	const double cap_d = std::max(1024.0, std::min(static_cast<double>(1u << 20), plan_rows * 1.5));
	return static_cast<uint32_t>(cap_d);
}

uint32_t
EstimateResultRows(QueryDesc *qd, uint32_t estimated_groups)
{
	if (estimated_groups > 0)
		return std::max<uint32_t>(1024u, std::min<uint32_t>(1u << 20, estimated_groups));
	return EstimateOutputRows(qd);
}

uint32_t
EstimateInitialResultRows(QueryDesc *qd, uint32_t estimated_groups)
{
	return std::min<uint32_t>(8192u, EstimateResultRows(qd, estimated_groups));
}

uint32_t
EstimateHashJoinBuildRows(size_t estimated_rows)
{
	const double rows = estimated_rows > 0 ? static_cast<double>(estimated_rows) : 1024.0;
	const double with_margin = std::max(1024.0, rows * 1.25);
	return static_cast<uint32_t>(std::min(static_cast<double>(1u << 26), with_margin));
}

void
AppendUniqueColumnRef(const ColumnRef &ref, std::vector<ColumnRef> &out)
{
	for (const ColumnRef &existing : out)
	{
		if (existing == ref)
			return;
	}
	out.push_back(ref);
}

void
CollectReferencedColumns(const Expression *expr, std::vector<ColumnRef> &out)
{
	if (expr == nullptr)
		return;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
			AppendUniqueColumnRef(static_cast<const BoundColumnRefExpression *>(expr)->binding, out);
			return;
		case ExpressionType::BOUND_FUNCTION:
		{
			const auto *func = static_cast<const BoundFunctionExpression *>(expr);
			for (const auto &child : func->children)
				CollectReferencedColumns(child.get(), out);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE:
		{
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			for (const auto &child : agg->children)
				CollectReferencedColumns(child.get(), out);
			if (agg->filter_expr)
				CollectReferencedColumns(agg->filter_expr.get(), out);
			for (const auto &ok : agg->order_by)
				CollectReferencedColumns(ok.expr.get(), out);
			for (const auto &da : agg->direct_args)
				CollectReferencedColumns(da.get(), out);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION:
		{
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &child : conj->children)
				CollectReferencedColumns(child.get(), out);
			return;
		}
		case ExpressionType::BOUND_CASE:
		{
			const auto *cs = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : cs->case_checks)
			{
				CollectReferencedColumns(chk.when_expr.get(), out);
				CollectReferencedColumns(chk.then_expr.get(), out);
			}
			CollectReferencedColumns(cs->else_expr.get(), out);
			return;
		}
		case ExpressionType::BOUND_CAST:
		{
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			CollectReferencedColumns(cast->child.get(), out);
			return;
		}
		default:
			return;
	}
}

void
CollectBoundColumnRefs(const Expression *expr,
					   std::vector<const BoundColumnRefExpression *> &out)
{
	if (expr == nullptr)
		return;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
			out.push_back(static_cast<const BoundColumnRefExpression *>(expr));
			return;
		case ExpressionType::BOUND_FUNCTION:
		{
			const auto *func = static_cast<const BoundFunctionExpression *>(expr);
			for (const auto &child : func->children)
				CollectBoundColumnRefs(child.get(), out);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE:
		{
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			for (const auto &child : agg->children)
				CollectBoundColumnRefs(child.get(), out);
			if (agg->filter_expr)
				CollectBoundColumnRefs(agg->filter_expr.get(), out);
			for (const auto &ok : agg->order_by)
				CollectBoundColumnRefs(ok.expr.get(), out);
			for (const auto &da : agg->direct_args)
				CollectBoundColumnRefs(da.get(), out);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION:
		{
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &child : conj->children)
				CollectBoundColumnRefs(child.get(), out);
			return;
		}
		case ExpressionType::BOUND_CASE:
		{
			const auto *cs = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : cs->case_checks)
			{
				CollectBoundColumnRefs(chk.when_expr.get(), out);
				CollectBoundColumnRefs(chk.then_expr.get(), out);
			}
			CollectBoundColumnRefs(cs->else_expr.get(), out);
			return;
		}
		case ExpressionType::BOUND_CAST:
		{
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			CollectBoundColumnRefs(cast->child.get(), out);
			return;
		}
		default:
			return;
	}
}

void
CollectReferencedSourceColumns(const Expression *expr,
							   const PhysicalOperator *source_op,
							   std::vector<ColumnRef> &out)
{
	if (expr == nullptr)
		return;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
		{
			const auto *column = static_cast<const BoundColumnRefExpression *>(expr);
			AppendUniqueColumnRef(column->binding, out);
			return;
		}
		case ExpressionType::BOUND_FUNCTION:
		{
			const auto *func = static_cast<const BoundFunctionExpression *>(expr);
			for (const auto &child : func->children)
				CollectReferencedSourceColumns(child.get(), source_op, out);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE:
		{
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			for (const auto &child : agg->children)
				CollectReferencedSourceColumns(child.get(), source_op, out);
			if (agg->filter_expr)
				CollectReferencedSourceColumns(agg->filter_expr.get(), source_op, out);
			for (const auto &ok : agg->order_by)
				CollectReferencedSourceColumns(ok.expr.get(), source_op, out);
			for (const auto &da : agg->direct_args)
				CollectReferencedSourceColumns(da.get(), source_op, out);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION:
		{
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &child : conj->children)
				CollectReferencedSourceColumns(child.get(), source_op, out);
			return;
		}
		case ExpressionType::BOUND_CASE:
		{
			const auto *cs = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : cs->case_checks)
			{
				CollectReferencedSourceColumns(chk.when_expr.get(), source_op, out);
				CollectReferencedSourceColumns(chk.then_expr.get(), source_op, out);
			}
			CollectReferencedSourceColumns(cs->else_expr.get(), source_op, out);
			return;
		}
		case ExpressionType::BOUND_CAST:
		{
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			CollectReferencedSourceColumns(cast->child.get(), source_op, out);
			return;
		}
		default:
			return;
	}
}

void
FilterRequestedColumns(const std::vector<ColumnRef> &available,
					   const std::vector<ColumnRef> *required,
					   std::vector<ColumnRef> &out)
{
	out.clear();
	if (required == nullptr || required->empty())
	{
		out = available;
		return;
	}
	for (const ColumnRef &ref : *required)
	{
		for (const ColumnRef &candidate : available)
		{
			if (ref == candidate)
			{
				AppendUniqueColumnRef(candidate, out);
				break;
			}
		}
	}
}

bool
InferSyntheticParentTableIndex(const std::vector<ColumnRef> *required,
							   yaap::TableIndex &out_table_index)
{
	if (required == nullptr || required->empty())
		return false;

	const yaap::TableIndex table_index = required->front().table_index;
	if (table_index.index == yaap::ColumnBinding::kInvalidIndex)
		return false;

	for (const ColumnRef &ref : *required)
	{
		if (ref.table_index != table_index)
			return false;
	}
	for (size_t i = 0; i < required->size(); ++i)
	{
		if ((*required)[i].column_index.index != i)
			return false;
	}

	out_table_index = table_index;
	return true;
}

std::vector<ColumnRef>
BuildParentFacingOutputCols(const std::vector<ColumnRef> &selected_raw_output_cols,
							const std::vector<ColumnRef> *required_output_cols)
{
	yaap::TableIndex synthetic_table_index{};
	/*
	 * Only retag outputs when the parent requested the full projected shape.
	 * If the parent asked for a strict subset, preserving the raw child
	 * bindings keeps downstream join/filter expressions aligned with the
	 * projection's own table_index.
	 */
	if (required_output_cols == nullptr ||
		required_output_cols->size() != selected_raw_output_cols.size() ||
		!InferSyntheticParentTableIndex(required_output_cols, synthetic_table_index))
		return selected_raw_output_cols;

	std::vector<ColumnRef> out_cols;
	out_cols.reserve(selected_raw_output_cols.size());
	for (size_t i = 0; i < selected_raw_output_cols.size(); ++i)
	{
		out_cols.push_back(ColumnRef{
			synthetic_table_index,
			yaap::ProjectionIndex{i}});
	}
	return out_cols;
}

bool
LookupBindingColumn(const yaap::ColumnBinding &binding,
					const std::vector<ColumnRef> &cols,
					const std::vector<ColumnSchema> &schema,
					ColumnRef &out_ref,
					const ColumnSchema *&out_col)
{
	out_ref = binding;
	return LookupRawColumn(out_ref, cols, schema, out_col);
}

bool
LookupNamedExprInputColumn(const BoundColumnRefExpression *expr,
						   const std::vector<yaap::PhysicalOperator::OutputColumn> *outputs,
						   const std::vector<ColumnRef> &cols,
						   const std::vector<ColumnSchema> &schema,
						   ColumnRef &out_ref,
						   const ColumnSchema *&out_col)
{
	if (expr == nullptr)
		return false;

	if (outputs != nullptr)
	{
		for (size_t i = 0; i < outputs->size(); ++i)
		{
			const auto &output = (*outputs)[i];
			const bool binding_match =
				output.binding.table_index.index == expr->binding.table_index.index &&
				output.binding.column_index.index == expr->binding.column_index.index;
			if (!binding_match || i >= cols.size() || i >= schema.size())
				continue;
			out_ref = cols[i];
			out_col = &schema[i];
			return true;
		}
		return false;
	}
	return LookupBindingColumn(expr->binding, cols, schema, out_ref, out_col) && out_col != nullptr;
}

bool
ApplyCompiledFilters(OptimizerNodeTranslation node,
					 const std::vector<Expression *> &filters,
					 PgYaapQueryState *state,
					 OptimizerNodeTranslation &out,
					 const yaap::core::RuntimeValueResolver *runtime_resolver)
{
	if (filters.empty())
	{
		out = std::move(node);
		return true;
	}
	if (state == nullptr || state->runtime_dsa == nullptr || node.op == nullptr)
		return false;

	yaap::core::ExprProgram filter_program;
	if (!CompileOptimizerFilterProgram(filters, &node.outputs, node.cols, node.schema, filter_program, runtime_resolver))
		return false;
	if (filter_program.exprs.empty())
	{
		out = std::move(node);
		return true;
	}

	dsa_pointer input_schema_dp = BuildSchemaDescriptorFromColumns(node.schema, state->runtime_dsa);
	if (!DsaPointerIsValid(input_schema_dp))
		return false;

	auto filter_op = std::make_unique<PipelineFilter>(
		input_schema_dp,
		std::move(filter_program));
	filter_op->AddChild(std::move(node.op));
	node.op = std::move(filter_op);
	out = std::move(node);
	return true;
}

bool
ApplyPostAggregateFilters(OptimizerNodeTranslation node,
						  const PhysicalHashAggregate &source_agg,
						  const std::vector<Expression *> &filters,
						  PgYaapQueryState *state,
						  OptimizerNodeTranslation &out,
						  const yaap::core::RuntimeValueResolver *runtime_resolver)
{
	(void) source_agg;
	return ApplyCompiledFilters(std::move(node), filters, state, out, runtime_resolver);
}

bool
ApplyPipelineFilters(OptimizerNodeTranslation node,
					const PhysicalOperator *source_op,
					const std::vector<Expression *> &filters,
					PgYaapQueryState *state,
					OptimizerNodeTranslation &out,
					const yaap::core::RuntimeValueResolver *runtime_resolver)
{
	if (filters.empty())
	{
		out = std::move(node);
		return true;
	}
	if (state == nullptr || state->runtime_dsa == nullptr || node.op == nullptr)
		return false;

	std::vector<std::unique_ptr<Expression>> rewritten_storage;
	std::vector<Expression *> rewritten_filters;
	rewritten_storage.reserve(filters.size());
	rewritten_filters.reserve(filters.size());
	for (Expression *filter_expr : filters)
	{
		auto rewritten = RewritePipelineFilterExpr(filter_expr, source_op);
		if (rewritten == nullptr)
			return false;
		rewritten_filters.push_back(rewritten.get());
		rewritten_storage.push_back(std::move(rewritten));
	}

	yaap::core::ExprProgram rewritten_program;
	if (CompileOptimizerFilterProgram(rewritten_filters, &node.outputs, node.cols, node.schema, rewritten_program, runtime_resolver))
	{
		if (rewritten_program.exprs.empty())
		{
			out = std::move(node);
			return true;
		}
		dsa_pointer input_schema_dp = BuildSchemaDescriptorFromColumns(node.schema, state->runtime_dsa);
		if (!DsaPointerIsValid(input_schema_dp))
			return false;
		auto filter_op = std::make_unique<PipelineFilter>(
			input_schema_dp,
			std::move(rewritten_program));
		filter_op->AddChild(std::move(node.op));
		node.op = std::move(filter_op);
		out = std::move(node);
		return true;
	}

	return ApplyCompiledFilters(std::move(node), filters, state, out, runtime_resolver);
}

bool
IsComparisonName(const std::string &name)
{
	return name == "<" || name == "<=" || name == "=" || name == ">=" || name == ">" || name == "<>" ||
		   name == "!=" || name == "~~" || name == "like";
}

bool
TryParseUInt64(const std::string &text, uint64_t &out)
{
	const char *ptr = text.c_str();
	char *end = nullptr;
	errno = 0;
	unsigned long long value = std::strtoull(ptr, &end, 10);
	if (errno != 0 || end == ptr)
		return false;
	while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
		++end;
	if (*end != '\0')
		return false;
	out = static_cast<uint64_t>(value);
	return true;
}

bool
IsLimitCoercionFunction(const std::string &name)
{
	return yaap::core::IsNumericCoercionCastName(name);
}

bool
TryParseLimitExpression(const Expression *expr, uint64_t &out)
{
	if (expr == nullptr)
		return false;
	if (expr->type == ExpressionType::BOUND_CONSTANT)
	{
		const auto *c = static_cast<const BoundConstantExpression *>(expr);
		if (c->IsNull())
			return false;
		if (c->val.HasInt64())
		{
			const int64_t val = c->val.GetInt64();
			if (val < 0)
				return false;
			out = static_cast<uint64_t>(val);
			return true;
		}
		return TryParseUInt64(c->Text(), out);
	}
	if (expr->type == ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const BoundCastExpression *>(expr);
		if (cast->child != nullptr &&
			(cast->return_type.IsNumericOrInt() || cast->return_type.IsFloatingPoint()))
			return TryParseLimitExpression(cast->child.get(), out);
		return false;
	}
	if (expr->type == ExpressionType::BOUND_FUNCTION)
	{
		const auto *func = static_cast<const BoundFunctionExpression *>(expr);
		if (func->children.size() == 1 &&
			(IsLimitCoercionFunction(func->function_name) ||
			 (func->function_name == "cast" &&
			  (func->return_type.IsNumericOrInt() || func->return_type.IsFloatingPoint()))))
			return TryParseLimitExpression(func->children[0].get(), out);
	}
	return false;
}

static bool
TryResolveLimitRuntimeSpec(const Expression *expr,
						   bool is_offset,
						   const yaap::core::RuntimeValueResolver *runtime_resolver,
						   bool &out_is_null,
						   uint64_t &out_val)
{
	if (expr == nullptr)
	{
		out_is_null = true;
		out_val = 0;
		return true;
	}
	if (expr->type == ExpressionType::BOUND_CONSTANT)
	{
		const auto *c = static_cast<const BoundConstantExpression *>(expr);
		if (c->IsNull())
		{
			out_is_null = true;
			out_val = 0;
			return true;
		}
		if (c->val.HasInt64())
		{
			const int64_t val = c->val.GetInt64();
			if (val < 0)
				return false;
			out_is_null = false;
			out_val = static_cast<uint64_t>(val);
			return true;
		}
		if (TryParseUInt64(c->Text(), out_val))
		{
			out_is_null = false;
			return true;
		}
		return false;
	}
	if (expr->type == ExpressionType::BOUND_PARAM)
	{
		if (runtime_resolver == nullptr || !(*runtime_resolver))
			return false;
		yaap::core::Value rv;
		if (!(*runtime_resolver)(*expr, rv))
			return false;
		if (rv.IsNull())
		{
			out_is_null = true;
			out_val = 0;
			return true;
		}
		int64_t sval = 0;
		bool have_sval = false;
		if (rv.HasInt64())
		{
			sval = rv.GetInt64();
			have_sval = true;
		}
		else if (!rv.Text().empty())
		{
			const char *ptr = rv.Text().c_str();
			char *end = nullptr;
			errno = 0;
			long long parsed = std::strtoll(ptr, &end, 10);
			if (errno == 0 && end != ptr)
			{
				while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
					++end;
				if (*end == '\0')
				{
					sval = static_cast<int64_t>(parsed);
					have_sval = true;
				}
			}
		}
		if (!have_sval)
			return false;
		if (sval < 0)
		{
			if (is_offset)
				ereport(ERROR,
						(errcode(ERRCODE_INVALID_ROW_COUNT_IN_RESULT_OFFSET_CLAUSE),
						 errmsg("OFFSET must not be negative")));
			else
				ereport(ERROR,
						(errcode(ERRCODE_INVALID_ROW_COUNT_IN_LIMIT_CLAUSE),
						 errmsg("LIMIT must not be negative")));
		}
		out_is_null = false;
		out_val = static_cast<uint64_t>(sval);
		return true;
	}
	if (expr->type == ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const BoundCastExpression *>(expr);
		if (cast->child != nullptr &&
			(cast->return_type.IsNumericOrInt() || cast->return_type.IsFloatingPoint()))
			return TryResolveLimitRuntimeSpec(cast->child.get(), is_offset, runtime_resolver, out_is_null, out_val);
		return false;
	}
	if (expr->type == ExpressionType::BOUND_FUNCTION)
	{
		const auto &func = *static_cast<const BoundFunctionExpression *>(expr);
		if (func.children.size() == 1 &&
			(IsLimitCoercionFunction(func.function_name) ||
			 (func.function_name == "cast" &&
			  (func.return_type.IsNumericOrInt() || func.return_type.IsFloatingPoint()))))
			return TryResolveLimitRuntimeSpec(func.children[0].get(), is_offset, runtime_resolver, out_is_null, out_val);
	}
	return false;
}

bool
TryParseLimitCountSpec(const Expression *expr,
					   bool &out_has_limit,
					   uint64_t &out_count,
					   const yaap::core::RuntimeValueResolver *runtime_resolver)
{
	bool is_null = false;
	uint64_t val = 0;
	if (!TryResolveLimitRuntimeSpec(expr, /*is_offset=*/false, runtime_resolver, is_null, val))
		return false;
	if (is_null)
	{
		out_has_limit = false;
		out_count = 0;
		return true;
	}
	out_has_limit = true;
	out_count = val;
	return true;
}

bool
TryParseLimitOffsetSpec(const Expression *expr,
						uint64_t &out_offset,
						const yaap::core::RuntimeValueResolver *runtime_resolver)
{
	bool is_null = false;
	uint64_t val = 0;
	if (!TryResolveLimitRuntimeSpec(expr, /*is_offset=*/true, runtime_resolver, is_null, val))
		return false;
	out_offset = is_null ? 0 : val;
	return true;
}

std::vector<bool>
ParseOrderDirections(const char *source_text, size_t nkeys)
{
	std::vector<bool> out(nkeys, true);
	if (source_text == nullptr || nkeys == 0)
		return out;
	std::string sql(source_text);
	std::string upper(sql);
	std::transform(upper.begin(), upper.end(), upper.begin(),
				   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
	/* Find the LAST top-level (paren depth == 0, outside quotes) ORDER BY clause. */
	size_t order_pos = std::string::npos;
	int paren_depth = 0;
	bool in_quote = false;
	for (size_t i = 0; i < upper.size(); ++i)
	{
		const char ch = upper[i];
		if (ch == '\'')
		{
			if (in_quote && i + 1 < upper.size() && upper[i + 1] == '\'')
				++i;
			else
				in_quote = !in_quote;
			continue;
		}
		if (in_quote)
			continue;
		if (ch == '(')
			++paren_depth;
		else if (ch == ')')
			--paren_depth;
		else if (paren_depth == 0 && i + 8 <= upper.size() &&
				 upper.compare(i, 8, "ORDER BY") == 0 &&
				 (i == 0 || !std::isalnum(static_cast<unsigned char>(upper[i - 1]))) &&
				 (i + 8 == upper.size() || !std::isalnum(static_cast<unsigned char>(upper[i + 8]))))
		{
			order_pos = i;
		}
	}
	if (order_pos == std::string::npos)
		order_pos = upper.rfind("ORDER BY");
	if (order_pos == std::string::npos)
		return out;
	size_t end_pos = sql.size();
	paren_depth = 0;
	in_quote = false;
	for (size_t i = order_pos + 8; i < upper.size(); ++i)
	{
		const char ch = upper[i];
		if (ch == '\'')
		{
			if (in_quote && i + 1 < upper.size() && upper[i + 1] == '\'')
				++i;
			else
				in_quote = !in_quote;
			continue;
		}
		if (in_quote)
			continue;
		if (ch == '(')
			++paren_depth;
		else if (ch == ')')
			--paren_depth;
		else if (paren_depth == 0)
		{
			if (ch == ';')
			{
				end_pos = i;
				break;
			}
			if (i + 5 <= upper.size() && upper.compare(i, 5, "LIMIT") == 0 &&
				(i == 0 || !std::isalnum(static_cast<unsigned char>(upper[i - 1]))) &&
				(i + 5 == upper.size() || !std::isalnum(static_cast<unsigned char>(upper[i + 5]))))
			{
				end_pos = i;
				break;
			}
			if (i + 6 <= upper.size() && upper.compare(i, 6, "OFFSET") == 0 &&
				(i == 0 || !std::isalnum(static_cast<unsigned char>(upper[i - 1]))) &&
				(i + 6 == upper.size() || !std::isalnum(static_cast<unsigned char>(upper[i + 6]))))
			{
				end_pos = i;
				break;
			}
		}
	}
	std::string clause = sql.substr(order_pos + 8, end_pos - (order_pos + 8));
	int depth = 0;
	size_t item_idx = 0;
	size_t start = 0;
	for (size_t i = 0; i <= clause.size() && item_idx < nkeys; ++i)
	{
		const char ch = (i < clause.size()) ? clause[i] : ',';
		if (ch == '(')
			++depth;
		else if (ch == ')')
			--depth;
		else if (ch == ',' && depth == 0)
		{
			std::string item = clause.substr(start, i - start);
			std::string item_upper(item);
			std::transform(item_upper.begin(), item_upper.end(), item_upper.begin(),
						   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
			if (item_upper.find(" DESC") != std::string::npos)
				out[item_idx] = false;
			start = i + 1;
			++item_idx;
		}
	}
	return out;
}

bool
BuildAllTableColumnRefs(Oid relid, yaap::TableIndex table_index, std::vector<ColumnRef> &out_cols)
{
	yaap::postgres::ScopedRelation rel = yaap::postgres::ScopedRelation::Open(relid, AccessShareLock);
	TupleDesc tupdesc = RelationGetDescr(rel.get());
	out_cols.clear();
	for (int attidx = 0; attidx < tupdesc->natts; ++attidx)
	{
		Form_pg_attribute attr = TupleDescAttr(tupdesc, attidx);
		if (attr->attisdropped || attr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL)
			continue;
		out_cols.push_back(ColumnRef{table_index, yaap::ProjectionIndex{static_cast<size_t>(attidx)}});
	}
	return !out_cols.empty();
}

bool
BuildProjectedTableColumnRefs(Oid relid,
							  yaap::TableIndex table_index,
							  const std::vector<yaap::ProjectionIndex> &projected_columns,
							  std::vector<ColumnRef> &out_cols)
{
	if (projected_columns.empty())
		return BuildAllTableColumnRefs(relid, table_index, out_cols);

	yaap::postgres::ScopedRelation rel = yaap::postgres::ScopedRelation::Open(relid, AccessShareLock);
	TupleDesc tupdesc = RelationGetDescr(rel.get());
	out_cols.clear();
	for (const auto &projected : projected_columns)
	{
		const size_t attidx = projected.index;
		if (attidx >= static_cast<size_t>(tupdesc->natts))
		{
			out_cols.clear();
			return false;
		}
		Form_pg_attribute attr = TupleDescAttr(tupdesc, static_cast<int>(attidx));
		if (attr->attisdropped || attr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL)
		{
			out_cols.clear();
			return false;
		}
		out_cols.push_back(ColumnRef{table_index, yaap::ProjectionIndex{attidx}});
	}
	return !out_cols.empty();
}

bool
LookupOrAddScanFilterInput(const ColumnSchema &col,
						   std::vector<FilterInputDesc> &inputs,
						   uint16_t &out_idx)
{
	const bool col_is_dec = pg_yaap::pipeline::ColumnSchemaIsDecimal(col);
	const bool col_is_char1 = pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(col);
	for (size_t i = 0; i < inputs.size(); ++i)
	{
		if (inputs[i].attno == static_cast<uint16_t>(col.src_attno) &&
			inputs[i].storage_phys == col.storage_phys &&
			inputs[i].source_phys == col.storage_phys &&
			inputs[i].is_decimal() == col_is_dec &&
			inputs[i].source_is_decimal() == col_is_dec &&
			inputs[i].source_is_single_byte_char() == col_is_char1)
		{
			out_idx = static_cast<uint16_t>(i);
			return true;
		}
	}
	if (inputs.size() >= pg_yaap::pipeline::FILTER_MAX_INPUTS || col.src_attno <= 0)
		return false;
	uint8_t numeric_scale = 0;
	if (col_is_dec)
	{
		int8_t scale = 0;
		if (!ColumnNumericScale(col, scale))
			return false;
		numeric_scale = static_cast<uint8_t>(std::max<int>(0, scale));
	}
	uint8_t flags = pg_yaap::pipeline::kFilterInputFlagNone;
	if (col_is_dec)
	{
		flags |= pg_yaap::pipeline::kFilterInputFlagTargetDecimal |
			pg_yaap::pipeline::kFilterInputFlagSourceDecimal;
	}
	if (col_is_char1)
		flags |= pg_yaap::pipeline::kFilterInputFlagSourceSingleByteChar;

	out_idx = static_cast<uint16_t>(inputs.size());
	inputs.push_back(FilterInputDesc{
		static_cast<uint16_t>(col.src_attno),
		static_cast<uint8_t>(out_idx),
		col.storage_phys,
		col.storage_phys,
		numeric_scale,
		flags});
	return true;
}

}  // namespace pg_yaap::optimizer_translator_detail
