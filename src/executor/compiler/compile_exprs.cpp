#include "compiler/pipeline_compiler_internal.hpp"

extern "C" {
#include "storage/dsm.h"
#include "storage/shm_toc.h"
}

#include "expression/expr_compiler.hpp"
#include "expression/expression.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/pipeline_descriptor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

namespace pg_yaap::compiler_detail {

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
	return yaap::postgres::PgEdgeCodec::TryBindLogicalTypeFallback(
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
		if (cols[i].IsValid())
		{
			ec.has_fallback = true;
			ec.fallback_binding = cols[i];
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
					 uint16_t &next_output_slot,
					 const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
					 const std::vector<ColumnRef> &cols,
					 const std::vector<ColumnSchema> &schema,
					 const std::vector<MaterializedOptExpr> *cache,
					 ExprCompileResult &out,
					 bool force_new_output_slot,
					 const yaap::core::RuntimeValueResolver *runtime_resolver,
					 const yaap::core::RuntimeParamBinder *runtime_param_binder)
{
	const auto inputs = BuildExprInputColumns(input_outputs, cols, schema);
	uint16_t slot16 = next_output_slot;
	const bool ok = yaap::core::CompileExpr(expr, program, slot16, inputs, cache, out, force_new_output_slot, runtime_resolver, runtime_param_binder);
	if (!ok || slot16 > kDataChunkMaxSlots)
		return false;
	next_output_slot = slot16;
	return true;
}

bool
CompileOptimizerFilterProgram(const std::vector<Expression *> &filters,
							  const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
							  const std::vector<ColumnRef> &cols,
							  const std::vector<ColumnSchema> &schema,
							  ExprProgram &out_program,
							  const yaap::core::RuntimeValueResolver *runtime_resolver,
							  const yaap::core::RuntimeParamBinder *runtime_param_binder,
							  const PreCompiledPlanCache *expr_cache)
{
	const auto inputs = BuildExprInputColumns(input_outputs, cols, schema);
	const bool use_cache = (expr_cache != nullptr && runtime_param_binder != nullptr && !filters.empty());
	FilterCacheKey cache_key;
	if (use_cache)
	{
		cache_key.expr_ptrs.reserve(filters.size());
		for (const Expression *f : filters)
			cache_key.expr_ptrs.push_back(static_cast<const void *>(f));
		cache_key.inputs.reserve(inputs.size());
		for (const auto &in : inputs)
		{
			FilterCacheInputKey ik{};
			ik.chunk_slot = in.chunk_slot;
			ik.storage_phys = in.storage_phys;
			ik.type_id = in.type.id;
			ik.type_flags = in.type.flags;
			ik.type_scale = in.type.scale;
			ik.has_primary = in.has_primary;
			if (in.has_primary)
			{
				ik.primary_table_idx = in.primary_binding.table_index.index;
				ik.primary_col_idx = in.primary_binding.column_index.index;
			}
			cache_key.inputs.push_back(ik);
		}
		auto it = expr_cache->filter_cache.find(cache_key);
		if (it != expr_cache->filter_cache.end())
		{
			it->second.RestoreTo(out_program);
			++expr_cache->cache_hits;
			return true;
		}
	}
	if (!yaap::core::CompileFilterProgram(filters, inputs, out_program, runtime_resolver, runtime_param_binder))
		return false;
	if (use_cache)
	{
		PreCompiledExprProgramEntry ent{};
		ent.StoreFrom(out_program);
		expr_cache->filter_cache.emplace(std::move(cache_key), std::move(ent));
		++expr_cache->cache_misses;
	}
	return true;
}

uint16_t
NextFreeSlot(const std::vector<ColumnSchema> &schema)
{
	uint16_t next_slot = 0;
	for (const ColumnSchema &col : schema)
	{
		const uint16_t candidate = static_cast<uint16_t>(col.chunk_slot + 1u);
		if (candidate > next_slot)
			next_slot = candidate;
	}
	return next_slot;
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
			(a.logical_type.id == LogicalTypeId::VARNUMERIC) !=
				(b.logical_type.id == LogicalTypeId::VARNUMERIC) ||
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
	if (pg_yaap::GetExecRuntimeConfig().trace_hooks &&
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
	if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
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

bool
AttachOutputSink(CompiledStream &node,
				 LoweringContext &lctx)
{
	if (!node.valid() || lctx.builder == nullptr || node.schema.empty())
		return false;
	TupleDataLayoutSpec output_layout;
	if (!BuildColumnOnlyLayout(node.schema, output_layout))
		return false;
	const yaap::core::RelOffset output_schema_off = PackSchemaDescriptor(lctx.builder->arena(), node.schema);
	const yaap::core::RelOffset output_layout_off = PackTupleDataLayout(lctx.builder->arena(), output_layout);
	if (output_schema_off.empty() || output_layout_off.empty())
		return false;

	pipeline::OpDescriptor desc{};
	desc.kind = pipeline::OpKind::OUTPUT;
	desc.body.output.input_schema = output_schema_off;
	desc.body.output.layout = output_layout_off;
	lctx.builder->SetSink(node.pipeline_id, desc, pipeline::SharedPayloadKind::OUTPUT);
	return true;
}

bool
AppendColumnCastStep(const ColumnSchema &src,
                     const ColumnSchema &dst,
                     uint16_t dst_slot,
                     yaap::core::ExprProgram &cast_prog)
{
	auto is_int_or_uint_col = [](const ColumnSchema &cs) noexcept {
		if (pg_yaap::pipeline::ColumnSchemaIsDecimal(cs) ||
			pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(cs) ||
			cs.logical_type.id == LogicalTypeId::BOOLEAN ||
			cs.logical_type.IsDateOrTimestamp())
			return false;
		return cs.storage_phys == PhysicalType::INT16 ||
			   cs.storage_phys == PhysicalType::INT32 ||
			   cs.storage_phys == PhysicalType::UINT32 ||
			   cs.storage_phys == PhysicalType::INT64 ||
			   cs.storage_phys == PhysicalType::INT128;
	};

	const uint16_t first_step = static_cast<uint16_t>(cast_prog.steps.size());
	const LogicalType src_lt = SchemaLogicalType(src);
	const LogicalType dst_lt = SchemaLogicalType(dst);
	const yaap::core::StepOperand src_op = yaap::core::MakeStepOperand(src.chunk_slot, src_lt);
	const yaap::core::StepOperand dst_op = yaap::core::MakeStepOperand(dst_slot, dst_lt);

	const bool src_is_dec = pg_yaap::pipeline::ColumnSchemaIsDecimal(src);
	const bool dst_is_dec = pg_yaap::pipeline::ColumnSchemaIsDecimal(dst);
	const bool src_is_char1 = pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(src);
	const int8_t dst_scale = dst_is_dec
		? ((dst.logical_type.IsValid() && dst.logical_type.id == LogicalTypeId::DECIMAL)
			   ? dst.logical_type.scale
			   : static_cast<int8_t>(yaap::postgres::PgGetNumericScaleFromTypmod(dst.typmod)))
		: int8_t{0};

	yaap::core::SerializedExprStep step{};
	if (src_is_char1 && dst.storage_phys == PhysicalType::STRING)
	{
		const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
			yaap::core::NativeKernelId::kChar1ByteToStr,
			"char1_to_str",
			{src_lt},
			dst_lt);
		step.kind = yaap::core::StepKind::CALL_SCALAR;
		step.func_binding_idx = cast_prog.AddFuncBinding(bf);
		step.bind_data = bf.bind_data;
	}
	else if (is_int_or_uint_col(src) && is_int_or_uint_col(dst))
	{
		if (dst.storage_phys == PhysicalType::INT128)
		{
			step.kind = yaap::core::StepKind::COPY_SLOT;
		}
		else
		{
			const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				yaap::core::NativeKernelId::kCastIntToInt,
				"cast",
				{src_lt},
				dst_lt);
			step.kind = yaap::core::StepKind::CALL_SCALAR;
			step.func_binding_idx = cast_prog.AddFuncBinding(bf);
			step.bind_data = bf.bind_data;
		}
	}
	else if (is_int_or_uint_col(src) && dst_is_dec)
	{
		const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
			yaap::core::NativeKernelId::kCastIntToDec,
			"cast",
			{src_lt},
			dst_lt);
		step.kind = yaap::core::StepKind::CALL_SCALAR;
		step.func_binding_idx = cast_prog.AddFuncBinding(bf);
		step.bind_data = bf.bind_data;
	}
	else if (src_is_dec && dst_is_dec)
	{
		const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
			yaap::core::NativeKernelId::kCastDecToDec,
			"cast",
			{src_lt},
			dst_lt);
		step.kind = yaap::core::StepKind::CALL_SCALAR;
		step.func_binding_idx = cast_prog.AddFuncBinding(bf);
		step.bind_data = bf.bind_data;
	}
	else if (src.storage_phys == PhysicalType::FLOAT32 &&
			 dst.storage_phys == PhysicalType::FLOAT64)
	{
		const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
			yaap::core::NativeKernelId::kCastFloatToFloat,
			"cast",
			{LogicalType::Real()},
			LogicalType::Double());
		step.kind = yaap::core::StepKind::CALL_SCALAR;
		step.func_binding_idx = cast_prog.AddFuncBinding(bf);
		step.bind_data = bf.bind_data;
	}
	else if (is_int_or_uint_col(src) &&
			 (dst.storage_phys == PhysicalType::FLOAT32 ||
			  dst.storage_phys == PhysicalType::FLOAT64))
	{
		const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
			yaap::core::NativeKernelId::kCastIntToFloat,
			"cast",
			{src_lt},
			dst_lt);
		step.kind = yaap::core::StepKind::CALL_SCALAR;
		step.func_binding_idx = cast_prog.AddFuncBinding(bf);
		step.bind_data = bf.bind_data;
	}
	else if (src_is_dec &&
			 (dst.storage_phys == PhysicalType::FLOAT32 ||
			  dst.storage_phys == PhysicalType::FLOAT64))
	{
		const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
			yaap::core::NativeKernelId::kCastDecToFloat,
			"cast",
			{src_lt},
			dst_lt);
		step.kind = yaap::core::StepKind::CALL_SCALAR;
		step.func_binding_idx = cast_prog.AddFuncBinding(bf);
		step.bind_data = bf.bind_data;
	}
	else
	{
		return false;
	}

	step.out = dst_op;
	std::vector<yaap::core::StepOperand> args{src_op};
	cast_prog.AppendStep(step, &args);
	cast_prog.exprs.push_back(yaap::core::BoundExprDesc{
		first_step, 1, dst_slot, dst_scale, 0});
	return true;
}

}  // namespace pg_yaap::compiler_detail
