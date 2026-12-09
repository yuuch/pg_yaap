#include "compiler/pipeline_compiler_internal.hpp"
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

namespace pg_yaap::compiler_detail {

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
ApplyCompiledFilters(CompiledStream node,
					 const std::vector<Expression *> &filters,
					 LoweringContext &lctx,
					 CompiledStream &out)
{
	if (filters.empty())
	{
		out = std::move(node);
		return true;
	}
	if (lctx.builder == nullptr || !node.valid())
		return false;

	yaap::core::ExprProgram filter_program;
	if (!CompileOptimizerFilterProgram(filters, &node.outputs, node.cols, node.schema, filter_program,
									   lctx.runtime_resolver, lctx.runtime_param_binder, lctx.expr_cache))
		return false;
	if (filter_program.exprs.empty())
	{
		out = std::move(node);
		return true;
	}

	pipeline::OpDescriptor desc{};
	desc.kind = pipeline::OpKind::FILTER;
	desc.body.filter.program = lctx.builder->arena().PackExprProgram(filter_program);
	lctx.builder->AppendMidOp(node.pipeline_id, desc, false);
	out = std::move(node);
	return true;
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
	const auto *inner = yaap::core::UnwrapLimitCoercionExpr(expr);
	if (inner == nullptr)
		return false;
	if (inner->type == ExpressionType::BOUND_CONSTANT)
	{
		const auto *c = static_cast<const BoundConstantExpression *>(inner);
		if (c->IsNull())
		{
			out_is_null = true;
			out_val = 0;
			return true;
		}
		if (!yaap::core::TryParseLimitConstantUInt64(inner, out_val))
			return false;
		out_is_null = false;
		return true;
	}
	if (inner->type == ExpressionType::BOUND_PARAM)
	{
		if (runtime_resolver == nullptr || !(*runtime_resolver))
			return false;
		yaap::core::Value rv;
		if (!(*runtime_resolver)(*inner, rv))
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
				throw yaap::core::CoreEvalError(
					yaap::core::CoreErrorCode::INTERNAL,
					"OFFSET must not be negative",
					ERRCODE_INVALID_ROW_COUNT_IN_RESULT_OFFSET_CLAUSE);
			throw yaap::core::CoreEvalError(
				yaap::core::CoreErrorCode::INTERNAL,
				"LIMIT must not be negative",
				ERRCODE_INVALID_ROW_COUNT_IN_LIMIT_CLAUSE);
		}
		out_is_null = false;
		out_val = static_cast<uint64_t>(sval);
		return true;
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
	if (inputs.size() >= yaap::core::kDataChunkMaxSlots || col.src_attno <= 0)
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
		out_idx,
		col.storage_phys,
		col.storage_phys,
		numeric_scale,
		flags});
	return true;
}

}  // namespace pg_yaap::compiler_detail
