#include "translator/yaap_pipeline_init_internal.hpp"

extern "C" {
#include "storage/dsm.h"
#include "storage/shm_toc.h"
}

#include "expression/expr_compiler.hpp"
#include "expression/expression.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/pipeline_descriptor.hpp"

#include <algorithm>
#include <memory>

namespace pg_yaap::optimizer_translator_detail {

using yaap::core::ExprProgram;
using yaap::core::LogicalType;
using yaap::core::LogicalTypeId;
using yaap::core::PhysicalType;

LogicalType
SchemaLogicalType(const ColumnSchema &col)
{
	if (col.logical_type.IsValid())
	{
		LogicalType lt = col.logical_type;
		if (col.storage_phys == PhysicalType::STRING && lt.IsSingleByteChar())
			lt.flags &= ~yaap::core::kFlagBpcharSingleByte;
		return lt;
	}
	return yaap::adapter::postgres::PgEdgeCodec::TryBindLogicalTypeFallback(
		col.type_oid,
		col.typmod,
		col.storage_phys,
		pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(col),
		pg_yaap::pipeline::ColumnSchemaIsDecimal(col));
}

namespace {

std::vector<yaap::core::ExprInputColumn>
BuildExprInputColumns(const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
                      const std::vector<ColumnRef> &cols,
                      const std::vector<ColumnSchema> &schema)
{
	const size_t n = std::min(cols.size(), schema.size());
	std::vector<yaap::core::ExprInputColumn> out;
	out.reserve(n);
	for (size_t i = 0; i < n; ++i)
	{
		yaap::core::ExprInputColumn ec{};
		if (input_outputs != nullptr && i < input_outputs->size())
		{
			ec.has_primary = true;
			ec.primary_binding = (*input_outputs)[i].binding;
		}
		if (cols[i].varno > 0 && cols[i].attno > 0)
		{
			ec.has_fallback = true;
			ec.fallback_binding = yaap::ColumnBinding{
				yaap::TableIndex{static_cast<size_t>(cols[i].varno - 1)},
				yaap::ProjectionIndex{static_cast<size_t>(cols[i].attno - 1)}};
		}
		ec.chunk_slot = schema[i].chunk_slot;
		ec.storage_phys = schema[i].storage_phys;
		ec.type = SchemaLogicalType(schema[i]);
		out.push_back(ec);
	}
	return out;
}

}  // namespace

bool
InferOptimizerExprType(const Expression *expr,
					   const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
					   const std::vector<ColumnRef> &cols,
					   const std::vector<ColumnSchema> &schema,
					   LogicalType &out_type)
{
	const auto inputs = BuildExprInputColumns(input_outputs, cols, schema);
	return yaap::core::InferExprType(expr, inputs, out_type);
}

bool
CompileOptimizerExpr(const Expression *expr,
					 ExprProgram &program,
					 uint8_t &next_output_slot,
					 const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
					 const std::vector<ColumnRef> &cols,
					 const std::vector<ColumnSchema> &schema,
					 const std::vector<MaterializedOptExpr> *cache,
					 ExprCompileResult &out,
					 bool force_new_output_slot)
{
	const auto inputs = BuildExprInputColumns(input_outputs, cols, schema);
	return yaap::core::CompileExpr(expr, program, next_output_slot, inputs, cache, out, force_new_output_slot);
}

bool
CompileOptimizerFilterProgram(const std::vector<Expression *> &filters,
							  const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
							  const std::vector<ColumnRef> &cols,
							  const std::vector<ColumnSchema> &schema,
							  ExprProgram &out_program)
{
	const auto inputs = BuildExprInputColumns(input_outputs, cols, schema);
	return yaap::core::CompileFilterProgram(filters, inputs, out_program);
}

uint8_t
NextFreeSlot(const std::vector<ColumnSchema> &schema)
{
	uint8_t next_slot = 0;
	for (const ColumnSchema &col : schema)
	{
		const uint8_t candidate = static_cast<uint8_t>(col.chunk_slot + 1);
		if (candidate > next_slot)
			next_slot = candidate;
	}
	return next_slot;
}

bool
ClassifyOptimizerAggregate(const BoundAggregateExpression *agg,
						   const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
						   const std::vector<ColumnRef> &cols,
						   const std::vector<ColumnSchema> &schema,
						   ExprProgram &expr_program,
						   std::vector<MaterializedOptExpr> &materialized_exprs,
						   uint8_t &next_slot,
						   AggFuncDesc &out_desc,
						   TdcAggKind &out_kind,
						   int16_t &out_numeric_scale,
						   LogicalType &out_type,
						   PhysicalType &out_input_phys,
						   PhysicalType &out_output_phys,
						   bool &out_input_is_string,
						   uint16_t &out_state_width,
						   uint16_t &out_state_align,
						   uint64_t &out_agg_hash)
{
	if (agg == nullptr)
		return false;

	out_desc = AggFuncDesc{InvalidOid, InvalidOid, InvalidOid, 0, 0};
	out_numeric_scale = 0;
	out_type = agg->return_type;
	out_input_phys = PhysicalType::INT64;
	out_output_phys = PhysicalType::INT64;
	out_input_is_string = false;
	out_state_width = 0;
	out_state_align = 8;
	out_agg_hash = agg->bound_agg.agg_hash;

	if (agg->bound_agg.IsCountStar() ||
		(agg->children.empty() && agg->bound_agg.IsCount()))
	{
		out_kind = TdcAggKind::COUNT_STAR;
		out_type = LogicalType::Bigint();
		return true;
	}
	if (agg->children.size() != 1 || agg->children[0] == nullptr)
		return false;

	const Expression *arg = agg->children[0].get();

	ExprCompileResult compiled{};
	if (!CompileOptimizerExpr(arg,
							  expr_program,
							  next_slot,
							  input_outputs,
							  cols,
							  schema,
							  &materialized_exprs,
							  compiled,
							  false))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: classify aggregate compile failed fn=%s hash=%llu",
				 agg->function_name.c_str(),
				 static_cast<unsigned long long>(agg->bound_agg.agg_hash));
		return false;
	}

	if (arg->type != ExpressionType::BOUND_COLUMN_REF)
	{
		materialized_exprs.push_back(MaterializedOptExpr{
			arg, compiled.type, compiled.phys, compiled.numeric_scale, compiled.slot});
	}

	out_desc.input_col_idx = compiled.slot;
	out_input_phys = compiled.phys;

	if (agg->bound_agg.is_generic_callback)
	{
		if (agg->is_distinct)
			return false;
		const auto *agg_fn = yaap::core::AggregateRegistry::Instance().ResolveByHash(agg->bound_agg.agg_hash);
		if (agg_fn == nullptr || !agg_fn->is_generic_callback || agg_fn->state_size == 0)
			return false;
		if (yaap::core::CanonicalBankType(compiled.phys) != yaap::core::CanonicalBankType(agg_fn->input_phys))
			return false;
		out_kind = TdcAggKind::GENERIC_CALLBACK;
		out_state_width = agg_fn->state_size;
		out_state_align = agg_fn->state_align;
		out_agg_hash = agg_fn->agg_hash;
		out_type = agg->return_type.IsValid() ? agg->return_type : compiled.type;
		out_output_phys = agg_fn->output_phys;
		return true;
	}

	auto is_sum_avg_int_or_dec = [](PhysicalType p) noexcept {
		return p == PhysicalType::INT16 ||
			   p == PhysicalType::INT32 ||
			   p == PhysicalType::UINT32 ||
			   p == PhysicalType::INT64 ||
			   p == PhysicalType::INT128;
	};

	if (agg->bound_agg.IsCount())
	{
		if (agg->is_distinct)
		{
			if (compiled.phys == PhysicalType::FLOAT32 ||
				compiled.phys == PhysicalType::FLOAT64)
				return false;
			out_kind = TdcAggKind::COUNT_DISTINCT_NONNULL;
			out_input_is_string = (compiled.phys == PhysicalType::STRING);
		}
		else
		{
			out_kind = TdcAggKind::COUNT_NONNULL;
			out_input_is_string = (compiled.phys == PhysicalType::STRING);
		}
		out_type = LogicalType::Bigint();
		out_output_phys = PhysicalType::INT64;
		return true;
	}
	if (agg->bound_agg.IsSum())
	{
		if (!is_sum_avg_int_or_dec(compiled.phys))
			return false;
		if (agg->return_type.id == LogicalTypeId::BIGINT &&
			compiled.type.id != LogicalTypeId::DECIMAL &&
			compiled.phys != PhysicalType::INT128)
		{
			out_kind = TdcAggKind::SUM_INT64;
			out_numeric_scale = 0;
			out_type = LogicalType::Bigint();
			out_output_phys = PhysicalType::INT64;
		}
		else
		{
			out_kind = TdcAggKind::SUM_NUMERIC;
			out_numeric_scale = (compiled.type.id == LogicalTypeId::DECIMAL)
				? compiled.type.scale : int16_t{0};
			out_type = LogicalType::Decimal(38, static_cast<int8_t>(out_numeric_scale));
			out_output_phys = PhysicalType::INT128;
		}
		return true;
	}
	if (agg->bound_agg.IsAvg() || agg->bound_agg.IsStddevSamp())
	{
		if (!is_sum_avg_int_or_dec(compiled.phys))
			return false;
		out_kind = agg->bound_agg.IsAvg()
			? TdcAggKind::AVG_NUMERIC
			: TdcAggKind::STDDEV_SAMP;
		out_numeric_scale = static_cast<int16_t>(
			((compiled.type.id == LogicalTypeId::DECIMAL) ? compiled.type.scale : int16_t{0}) +
			kAvgNumericExtraScale);
		out_type = LogicalType::Decimal(38, static_cast<int8_t>(out_numeric_scale));
		out_output_phys = PhysicalType::INT128;
		return true;
	}
	if (agg->bound_agg.IsMin() || agg->bound_agg.IsMax())
	{
		const bool is_min = agg->bound_agg.IsMin();
		if (compiled.type.id == LogicalTypeId::DECIMAL)
		{
			const bool is_wide = (compiled.phys == PhysicalType::INT128 ||
								  compiled.type.precision > 18);
			if (is_wide)
			{
				out_kind = is_min ? TdcAggKind::MIN_INT128 : TdcAggKind::MAX_INT128;
				out_numeric_scale = compiled.type.scale;
				out_type = LogicalType::Decimal(38, compiled.type.scale);
				out_output_phys = PhysicalType::INT128;
			}
			else
			{
				out_kind = is_min ? TdcAggKind::MIN_NUMERIC : TdcAggKind::MAX_NUMERIC;
				out_numeric_scale = compiled.type.scale;
				out_type = LogicalType::Decimal(18, compiled.type.scale);
				out_output_phys = PhysicalType::INT64;
			}
			return true;
		}
		if (compiled.phys == PhysicalType::STRING)
		{
			out_kind = is_min ? TdcAggKind::MIN_STRING : TdcAggKind::MAX_STRING;
			out_input_is_string = true;
			out_type = compiled.type;
			if (out_type.IsSingleByteChar())
				out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
			out_output_phys = PhysicalType::STRING;
			return true;
		}
		if (compiled.phys == PhysicalType::INT128)
		{
			out_kind = is_min ? TdcAggKind::MIN_INT128 : TdcAggKind::MAX_INT128;
			out_type = compiled.type.IsValid() ? compiled.type : agg->return_type;
			out_output_phys = PhysicalType::INT128;
			return true;
		}
		if (compiled.phys == PhysicalType::INT8 ||
			compiled.phys == PhysicalType::INT16 ||
			compiled.phys == PhysicalType::INT32 ||
			compiled.phys == PhysicalType::UINT32 ||
			compiled.phys == PhysicalType::INT64)
		{
			out_kind = is_min ? TdcAggKind::MIN_INT64 : TdcAggKind::MAX_INT64;
			out_type = compiled.type.IsValid() ? compiled.type : agg->return_type;
			out_output_phys = compiled.phys;
			return true;
		}
		return false;
	}
	return false;
}

bool
BuildOptimizerAggOutput(const PhysicalHashAggregate &agg,
						const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
						const std::vector<ColumnRef> &input_cols,
						const std::vector<ColumnSchema> &input_schema,
						const AggBuildState &agg_state,
						const yaap::core::TypeRegistry &reg,
						std::vector<ColumnRef> &out_cols,
						std::vector<ColumnSchema> &out_schema)
{
	out_cols.clear();
	out_schema.clear();
	if (agg.groups.size() + agg.expressions.size() > kDataChunkMaxSlots)
		return false;

	for (size_t i = 0; i < agg.groups.size(); ++i)
	{
		ColumnSchema cs{};
		if (i < agg_state.group_schemas.size())
		{
			cs = agg_state.group_schemas[i];
		}
		else
		{
			const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(agg.groups[i]);
			if (col_expr == nullptr)
				return false;
			ColumnRef ref{};
			const ColumnSchema *src = nullptr;
			if ((!LookupNamedExprInputColumn(col_expr, input_outputs, input_cols, input_schema, ref, src) ||
				 src == nullptr) &&
				(!LookupBindingColumn(col_expr->binding, input_cols, input_schema, ref, src) ||
				 src == nullptr))
				return false;
			cs = *src;
		}
		cs.chunk_slot = static_cast<uint8_t>(i);
		cs.src_attno = 0;
		out_schema.push_back(cs);
		out_cols.push_back(BindingToColumnRef(yaap::ColumnBinding{
			agg.group_index,
			yaap::ProjectionIndex{i}}));
	}

	for (size_t i = 0; i < agg_state.agg_kinds.size(); ++i)
	{
		LogicalType out_lt = (i < agg_state.agg_out_types.size() && agg_state.agg_out_types[i].IsValid())
			? agg_state.agg_out_types[i]
			: LogicalType::Bigint();
		ColumnSchema cs{};
		if (!MapProjectedExprSchema(out_lt, reg, static_cast<uint8_t>(agg.groups.size() + i), cs))
			return false;

		switch (agg_state.agg_kinds[i])
		{
			case TdcAggKind::COUNT_STAR:
			case TdcAggKind::COUNT_NONNULL:
			case TdcAggKind::COUNT_DISTINCT_NONNULL:
			case TdcAggKind::SUM_INT64:
				cs.storage_phys = PhysicalType::INT64;
				cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagNone;
				break;
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MAX_INT64:
				if (i < agg_state.agg_output_phys.size())
					cs.storage_phys = agg_state.agg_output_phys[i];
				break;
			case TdcAggKind::SUM_NUMERIC:
			case TdcAggKind::AVG_NUMERIC:
			case TdcAggKind::STDDEV_SAMP:
				cs.storage_phys = PhysicalType::INT128;
				cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagDecimal;
				cs.typmod = MakeNumericTypmod(38, agg_state.agg_numeric_scales[i]);
				cs.codec.pg_typmod = cs.typmod;
				cs.logical_type = LogicalType::Decimal(38, static_cast<int8_t>(agg_state.agg_numeric_scales[i]));
				cs.codec.scale = static_cast<int8_t>(agg_state.agg_numeric_scales[i]);
				break;
			case TdcAggKind::MIN_NUMERIC:
			case TdcAggKind::MAX_NUMERIC:
				cs.storage_phys = PhysicalType::INT64;
				cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagDecimal;
				cs.typmod = MakeNumericTypmod(18, agg_state.agg_numeric_scales[i]);
				cs.codec.pg_typmod = cs.typmod;
				cs.logical_type = LogicalType::Decimal(18, static_cast<int8_t>(agg_state.agg_numeric_scales[i]));
				cs.codec.scale = static_cast<int8_t>(agg_state.agg_numeric_scales[i]);
				break;
			case TdcAggKind::MIN_INT128:
			case TdcAggKind::MAX_INT128:
				cs.storage_phys = PhysicalType::INT128;
				if (out_lt.id == LogicalTypeId::DECIMAL)
				{
					cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagDecimal;
					cs.typmod = MakeNumericTypmod(38, agg_state.agg_numeric_scales[i]);
					cs.codec.pg_typmod = cs.typmod;
					cs.logical_type = LogicalType::Decimal(38, static_cast<int8_t>(agg_state.agg_numeric_scales[i]));
					cs.codec.scale = static_cast<int8_t>(agg_state.agg_numeric_scales[i]);
				}
				else
				{
					cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagNone;
				}
				break;
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
				cs.storage_phys = PhysicalType::STRING;
				cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagNone;
				break;
			case TdcAggKind::GENERIC_CALLBACK:
				if (i < agg_state.agg_output_phys.size())
					cs.storage_phys = agg_state.agg_output_phys[i];
				cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagNone;
				break;
			default:
				return false;
		}
		out_schema.push_back(cs);
		out_cols.push_back(ColumnRef{
			static_cast<Index>(agg.aggregate_index.index + 1),
			static_cast<AttrNumber>(i + 1)});
	}

	return out_cols.size() == out_schema.size();
}

bool
CollectJoinKeys(const Expression *expr,
				const std::vector<yaap::PhysicalOperator::OutputColumn> *left_outputs,
				const std::vector<ColumnRef> &left_cols,
				const std::vector<ColumnSchema> &left_schema,
				const std::vector<yaap::PhysicalOperator::OutputColumn> *right_outputs,
				const std::vector<ColumnRef> &right_cols,
				const std::vector<ColumnSchema> &right_schema,
				std::vector<ColumnRef> &left_keys,
				std::vector<ColumnRef> &right_keys,
				std::vector<Expression *> &residuals)
{
	if (expr == nullptr)
		return false;
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
		if (conj->conjunction_kind != yaap::ConjunctionKind::AND)
		{
			residuals.push_back(const_cast<Expression *>(expr));
			return true;
		}
		for (const auto &child : conj->children)
		{
			if (!CollectJoinKeys(child.get(),
								 left_outputs,
								 left_cols,
								 left_schema,
								 right_outputs,
								 right_cols,
								 right_schema,
								 left_keys,
								 right_keys,
								 residuals))
				return false;
		}
		return true;
	}
	if (expr->type != ExpressionType::BOUND_FUNCTION)
	{
		residuals.push_back(const_cast<Expression *>(expr));
		return true;
	}
	const auto *func = static_cast<const BoundFunctionExpression *>(expr);
	if (func->function_name != "=" || func->children.size() != 2)
	{
		residuals.push_back(const_cast<Expression *>(expr));
		return true;
	}
	const auto *lhs = dynamic_cast<const BoundColumnRefExpression *>(func->children[0].get());
	const auto *rhs = dynamic_cast<const BoundColumnRefExpression *>(func->children[1].get());
	if (lhs == nullptr || rhs == nullptr)
	{
		residuals.push_back(const_cast<Expression *>(expr));
		return true;
	}

	ColumnRef lhs_left_ref{};
	ColumnRef lhs_right_ref{};
	ColumnRef rhs_left_ref{};
	ColumnRef rhs_right_ref{};
	const ColumnSchema *lhs_left_schema = nullptr;
	const ColumnSchema *lhs_right_schema = nullptr;
	const ColumnSchema *rhs_left_schema = nullptr;
	const ColumnSchema *rhs_right_schema = nullptr;
	const bool lhs_left = LookupNamedExprInputColumn(lhs, left_outputs, left_cols, left_schema, lhs_left_ref, lhs_left_schema);
	const bool lhs_right = LookupNamedExprInputColumn(lhs, right_outputs, right_cols, right_schema, lhs_right_ref, lhs_right_schema);
	const bool rhs_left = LookupNamedExprInputColumn(rhs, left_outputs, left_cols, left_schema, rhs_left_ref, rhs_left_schema);
	const bool rhs_right = LookupNamedExprInputColumn(rhs, right_outputs, right_cols, right_schema, rhs_right_ref, rhs_right_schema);
	auto same_join_key_storage = [](const ColumnSchema &a, const ColumnSchema &b) noexcept {
		if (a.storage_phys != b.storage_phys ||
			pg_yaap::pipeline::ColumnSchemaIsDecimal(a) != pg_yaap::pipeline::ColumnSchemaIsDecimal(b) ||
			pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(a) !=
				pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(b))
			return false;
		if (pg_yaap::pipeline::ColumnSchemaIsDecimal(a))
			return a.logical_type.scale == b.logical_type.scale;
		return true;
	};
	if (lhs_left && rhs_right &&
		lhs_left_schema != nullptr && rhs_right_schema != nullptr &&
		same_join_key_storage(*lhs_left_schema, *rhs_right_schema))
	{
		left_keys.push_back(lhs_left_ref);
		right_keys.push_back(rhs_right_ref);
		return true;
	}
	if (lhs_right && rhs_left &&
		lhs_right_schema != nullptr && rhs_left_schema != nullptr &&
		same_join_key_storage(*lhs_right_schema, *rhs_left_schema))
	{
		left_keys.push_back(rhs_left_ref);
		right_keys.push_back(lhs_right_ref);
		return true;
	}
	if (pg_yaap_trace_hooks &&
		((lhs_left || lhs_right) && (rhs_left || rhs_right)))
		elog(LOG,
			 "pg_yaap: collect join keys schema mismatch lhs=(%zu,%zu left=%d right=%d) rhs=(%zu,%zu left=%d right=%d) lhs_left_phys=%d lhs_right_phys=%d rhs_left_phys=%d rhs_right_phys=%d",
			 lhs->binding.table_index.index,
			 lhs->binding.column_index.index,
			 lhs_left ? 1 : 0,
			 lhs_right ? 1 : 0,
			 rhs->binding.table_index.index,
			 rhs->binding.column_index.index,
			 rhs_left ? 1 : 0,
			 rhs_right ? 1 : 0,
			 lhs_left_schema != nullptr ? static_cast<int>(lhs_left_schema->storage_phys) : -1,
			 lhs_right_schema != nullptr ? static_cast<int>(lhs_right_schema->storage_phys) : -1,
			 rhs_left_schema != nullptr ? static_cast<int>(rhs_left_schema->storage_phys) : -1,
			 rhs_right_schema != nullptr ? static_cast<int>(rhs_right_schema->storage_phys) : -1);
	if (pg_yaap_trace_hooks)
		elog(LOG,
			 "pg_yaap: collect join keys side miss lhs=(%zu,%zu left=%d right=%d) rhs=(%zu,%zu left=%d right=%d)",
			 lhs->binding.table_index.index,
			 lhs->binding.column_index.index,
			 lhs_left ? 1 : 0,
			 lhs_right ? 1 : 0,
			 rhs->binding.table_index.index,
			 rhs->binding.column_index.index,
			 rhs_left ? 1 : 0,
			 rhs_right ? 1 : 0);
	residuals.push_back(const_cast<Expression *>(expr));
	return true;
}

static bool
HasOuterHashJoin(const PipelineOperator *op)
{
	if (op == nullptr)
		return false;
	if (op->type() == pg_yaap::pipeline::PhysicalOperatorType::WINDOW)
		return true;
	if (op->type() == pg_yaap::pipeline::PhysicalOperatorType::HASH_JOIN) {
		const auto *join = static_cast<const PipelineHashJoin *>(op);
		if (join->join_mode() == pg_yaap::pipeline::HashJoinMatchMode::LEFT ||
			join->join_mode() == pg_yaap::pipeline::HashJoinMatchMode::RIGHT ||
			join->join_mode() == pg_yaap::pipeline::HashJoinMatchMode::FULL)
			return true;
	}
	for (const auto &child : op->children())
		if (HasOuterHashJoin(child.get()))
			return true;
	return false;
}

std::unique_ptr<PipelineOperator>
BuildOutputContract(OptimizerNodeTranslation &node,
					QueryDesc *queryDesc,
					PgYaapQueryState *state)
{
	if (node.op == nullptr || state == nullptr || state->runtime_dsa == nullptr || node.schema.empty())
		return nullptr;
	TupleDataLayout output_layout;
	if (!BuildColumnOnlyLayout(node.schema, output_layout))
		return nullptr;
	if (HasOuterHashJoin(node.op.get()))
		TupleDataLayoutEnableValidity(&output_layout);
	dsa_pointer output_schema_dp = BuildSchemaDescriptorFromColumns(node.schema, state->runtime_dsa);
	dsa_pointer output_layout_dp = SerializeTupleDataLayout(output_layout, state->runtime_dsa);
	if (!DsaPointerIsValid(output_schema_dp) || !DsaPointerIsValid(output_layout_dp))
		return nullptr;
	const bool topn_output =
		!node.final_sort_keys.empty() &&
		node.limit_count > 0;
	const bool unsorted_limit_output =
		node.final_sort_keys.empty() &&
		node.limit_count > 0;
	/* `FETCH FIRST n ROWS WITH TIES`: the ordered output is cut by the sink,
	 * which then extends the window with the peers of the last row. */
	const bool with_ties_output =
		node.limit_with_ties &&
		node.limit_count > 0 &&
		!node.final_sort_keys.empty();
	if (node.limit_with_ties && !with_ties_output)
		return nullptr;
	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: output contract limit_count=%llu offset=%llu with_ties=%d sort_keys=%zu",
			 (unsigned long long) node.limit_count, (unsigned long long) node.limit_offset,
			 with_ties_output ? 1 : 0, node.final_sort_keys.size());
	const uint64_t keep_rows_u64 = (node.limit_count > 0)
		? (node.limit_offset <= UINT64_MAX - node.limit_count
			? node.limit_offset + node.limit_count
			: UINT64_MAX)
		: 0;
	uint32_t row_capacity = EstimateInitialResultRows(queryDesc, node.estimated_groups);
	if (topn_output)
		row_capacity = static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(row_capacity, node.limit_count)));
	else if (unsorted_limit_output && keep_rows_u64 <= 4096)
		row_capacity = static_cast<uint32_t>(std::max<uint64_t>(1, keep_rows_u64));
	dsa_pointer segment_arena_dp = InvalidDsaPointer;
	dsa_pointer buffer_state_dp = InvalidDsaPointer;
	if (state->runtime_dsm != nullptr)
	{
		shm_toc *toc = shm_toc_attach(pipeline::PIPELINE_DSM_MAGIC,
			dsm_segment_address(state->runtime_dsm));
		if (toc != nullptr)
		{
			auto *control = static_cast<pipeline::PipelineSharedControl *>(
				shm_toc_lookup(toc, pipeline::PIPELINE_DSM_KEY_CONTROL, true));
			if (control != nullptr)
			{
				segment_arena_dp = control->shared_segment_arena_root;
				buffer_state_dp = control->buffer_state_root;
			}
		}
	}
	/* WITH TIES may return more rows than the limit (peers are unbounded), so it
	 * keeps the segment-backed output path available. */
	if ((topn_output && node.limit_count <= 4096 && !with_ties_output) ||
		(unsorted_limit_output && keep_rows_u64 <= 4096))
	{
		segment_arena_dp = InvalidDsaPointer;
		buffer_state_dp = InvalidDsaPointer;
	}
	const dsa_pointer output_payload_dp = BuildOutputTdc(state->runtime_dsa,
		output_layout_dp, output_layout, row_capacity, segment_arena_dp, buffer_state_dp);
	if (!DsaPointerIsValid(output_payload_dp))
		return nullptr;
	if (auto *output_payload = static_cast<pipeline::OutputSharedPayload *>(
			dsa_get_address(state->runtime_dsa, output_payload_dp)))
	{
		output_payload->skip_emit_rows = node.limit_offset;
		output_payload->limit_with_ties = with_ties_output;
	}
	const dsa_pointer final_sort_keys_dp = BuildFilterArray(state->runtime_dsa,
		node.final_sort_keys.data(),
		sizeof(SortKeyDesc),
		node.final_sort_keys.size());
	if (!node.final_sort_keys.empty() && !DsaPointerIsValid(final_sort_keys_dp))
		return nullptr;

	auto output_op = std::make_unique<OutputSink>(
		queryDesc->dest,
		queryDesc->tupDesc,
		static_cast<int>(queryDesc->operation),
		output_schema_dp,
		output_layout_dp,
		final_sort_keys_dp,
		static_cast<uint16_t>(node.final_sort_keys.size()),
		output_payload_dp,
		row_capacity,
		node.limit_count,
		nullptr);
	output_op->SetSkipEmitRows(node.limit_offset);
	output_op->SetLimitWithTies(with_ties_output);
	output_op->AddChild(std::move(node.op));
	return output_op;
}

}  // namespace pg_yaap::optimizer_translator_detail
