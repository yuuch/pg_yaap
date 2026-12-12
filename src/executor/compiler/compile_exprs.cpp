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

bool
TryExtractFloat64FromValue(const yaap::core::Value &val, bool &out_is_null, double &out_val)
{
	if (val.IsNull())
	{
		out_is_null = true;
		out_val = 0.0;
		return true;
	}
	out_is_null = false;
	if (val.HasFloat64())
	{
		out_val = val.GetFloat64();
		return true;
	}
	if (val.HasInt128())
	{
		const auto w = val.GetInt128();
		if (val.type().id == LogicalTypeId::DECIMAL)
		{
			if (yaap::core::IsDecimalSpecial(w))
			{
				const auto sp = yaap::core::DecimalClassify(w);
				out_val = (sp == yaap::core::DecimalSpecial::kNaN)
					? std::numeric_limits<double>::quiet_NaN()
					: (sp == yaap::core::DecimalSpecial::kPosInf
						   ? std::numeric_limits<double>::infinity()
						   : -std::numeric_limits<double>::infinity());
				return true;
			}
			out_val = static_cast<double>(w) / std::pow(10.0, val.type().scale);
			return true;
		}
		out_val = static_cast<double>(w);
		return true;
	}
	if (val.HasInt64())
	{
		const int64_t iv = val.GetInt64();
		if (val.type().id == LogicalTypeId::DECIMAL)
		{
			if (yaap::core::IsDecimalSpecial(iv))
			{
				const auto sp = yaap::core::DecimalClassify(iv);
				out_val = (sp == yaap::core::DecimalSpecial::kNaN)
					? std::numeric_limits<double>::quiet_NaN()
					: (sp == yaap::core::DecimalSpecial::kPosInf
						   ? std::numeric_limits<double>::infinity()
						   : -std::numeric_limits<double>::infinity());
				return true;
			}
			out_val = static_cast<double>(iv) / std::pow(10.0, val.type().scale);
			return true;
		}
		out_val = static_cast<double>(iv);
		return true;
	}
	return false;
}

bool
TryExtractConstFloat64(const Expression *e,
					   const yaap::core::RuntimeValueResolver *runtime_resolver,
					   bool &out_is_null,
					   double &out_val)
{
	if (e == nullptr)
		return false;
	if (e->type == ExpressionType::BOUND_CONSTANT)
	{
		const auto *dc = static_cast<const BoundConstantExpression *>(e);
		return TryExtractFloat64FromValue(dc->val, out_is_null, out_val);
	}
	if (e->type == ExpressionType::BOUND_PARAM || e->type == ExpressionType::BOUND_SQL_VALUE)
	{
		if (runtime_resolver == nullptr || !(*runtime_resolver))
			return false;
		yaap::core::Value rv;
		if (!(*runtime_resolver)(*e, rv))
			return false;
		return TryExtractFloat64FromValue(rv, out_is_null, out_val);
	}
	if (e->type == ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const BoundCastExpression *>(e);
		return TryExtractConstFloat64(cast->child.get(), runtime_resolver, out_is_null, out_val);
	}
	if (e->type == ExpressionType::BOUND_FUNCTION)
	{
		const auto *fn = static_cast<const BoundFunctionExpression *>(e);
		if (fn->children.size() == 1 &&
			(fn->function_name == "-" ||
			 fn->function_name == "uminus" ||
			 fn->function_name == "float8um" ||
			 fn->function_name == "numeric_uminus"))
		{
			if (!TryExtractConstFloat64(fn->children[0].get(), runtime_resolver, out_is_null, out_val))
				return false;
			if (!out_is_null)
				out_val = -out_val;
			return true;
		}
	}
	return false;
}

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
ClassifyOptimizerAggregate(const BoundAggregateExpression *agg,
						   const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
						   const std::vector<ColumnRef> &cols,
						   const std::vector<ColumnSchema> &schema,
						   const yaap::core::TypeRegistry &reg,
						   ExprProgram &expr_program,
						   std::vector<MaterializedOptExpr> &materialized_exprs,
						   uint16_t &next_slot,
						   ClassifiedOptimizerAgg &out,
						   const yaap::core::RuntimeValueResolver *runtime_resolver,
						   const yaap::core::RuntimeParamBinder *runtime_param_binder)
{
	using pg_yaap::pipeline::TdcAggDistinctColDesc;
	using pg_yaap::pipeline::TdcAggOrderKeyDesc;
	using pg_yaap::pipeline::TdcColumnKind;
	using pg_yaap::pipeline::TdcListAggSubkind;
	using pg_yaap::pipeline::compiler_layout::ColumnNumericScale;
	using pg_yaap::pipeline::compiler_layout::ColumnSchemaToTdc;
	using pg_yaap::pipeline::compiler_layout::ColumnSchemaToTdcFlags;
	using yaap::postgres::PgEdgeCodec;

	if (agg == nullptr)
		return false;

	out = ClassifiedOptimizerAgg{};
	out.input_col_idx = 0;
	out.numeric_scale = 0;
	out.input_numeric_scale = 0;
	out.out_type = agg->return_type;
	out.input_phys = PhysicalType::INT64;
	out.input2_phys = PhysicalType::INT64;
	out.output_phys = PhysicalType::INT64;
	out.input_is_string = false;
	out.input_flags = 0;
	out.input2_flags = 0;
	out.state_width = 0;
	out.state_align = 8;
	out.agg_hash = agg->bound_agg.agg_hash;

	auto compile_subexpr = [&](const Expression *sub,
							   ExprCompileResult &comp_res,
							   ColumnSchema &cs_out) -> bool {
		if (sub == nullptr)
			return false;
		if (!CompileOptimizerExpr(sub,
								  expr_program,
								  next_slot,
								  input_outputs,
								  cols,
								  schema,
								  &materialized_exprs,
								  comp_res,
								  false,
								  runtime_resolver,
								  runtime_param_binder))
			return false;
		if (sub->type != ExpressionType::BOUND_COLUMN_REF)
		{
			materialized_exprs.push_back(MaterializedOptExpr{
				sub, comp_res.type, comp_res.phys, comp_res.numeric_scale, comp_res.slot});
		}
		if (sub->type == ExpressionType::BOUND_COLUMN_REF)
		{
			const auto *cref = static_cast<const BoundColumnRefExpression *>(sub);
			ColumnRef dummy{};
			const ColumnSchema *src = nullptr;
			if ((!LookupNamedExprInputColumn(cref, input_outputs, cols, schema, dummy, src) || src == nullptr) &&
				(!LookupBindingColumn(cref->binding, cols, schema, dummy, src) || src == nullptr))
				src = nullptr;
			if (src != nullptr)
			{
				cs_out = *src;
				cs_out.chunk_slot = comp_res.slot;
				return true;
			}
		}
		return MapProjectedExprSchema(comp_res.type, reg, comp_res.slot, cs_out);
	};

	auto build_col_meta = [&](const ColumnSchema &cs,
							  TdcColumnKind &kind_out,
							  uint8_t &flags_out,
							  int16_t &scale_out) -> bool {
		if (!ColumnSchemaToTdc(cs, kind_out))
			return false;
		flags_out = ColumnSchemaToTdcFlags(cs);
		int8_t s = 0;
		if (!ColumnNumericScale(cs, s))
			return false;
		scale_out = static_cast<int16_t>(s);
		return true;
	};

	if (agg->filter_expr)
	{
		ExprCompileResult fcomp{};
		ColumnSchema fcs{};
		if (!compile_subexpr(agg->filter_expr.get(), fcomp, fcs))
			return false;
		if (yaap::core::CanonicalBankType(fcomp.phys) != PhysicalType::INT8)
			return false;
		out.filter_col_idx = fcomp.slot;
	}

	if (agg->is_ordered_set)
		out.agg_flags |= pg_yaap::pipeline::kTdcAggFlagOrderedSet;

	if (!agg->direct_args.empty())
	{
		if (agg->direct_args.size() != 1 || agg->direct_args[0] == nullptr ||
			agg->direct_args[0]->return_type.id != LogicalTypeId::DOUBLE)
			return false;
		bool d_is_null = false;
		double d_val = 0.0;
		/* When runtime_param_binder is active, only bake true compile-time constants
		 * into kTdcAggFlagDirectIsConst; let BOUND_PARAM / BOUND_SQL_VALUE compile
		 * through compile_subexpr so PERCENTILE_CONT($1) evaluates lazily per EXECUTE. */
		const yaap::core::RuntimeValueResolver *const_direct_resolver =
			(runtime_param_binder != nullptr) ? nullptr : runtime_resolver;
		if (TryExtractConstFloat64(agg->direct_args[0].get(), const_direct_resolver, d_is_null, d_val))
		{
			out.agg_flags |= pg_yaap::pipeline::kTdcAggFlagDirectIsConst;
			if (d_is_null)
				out.agg_flags |= pg_yaap::pipeline::kTdcAggFlagDirectIsNull;
			else
				out.const_direct_f64 = d_val;
		}
		else
		{
			uint32_t param_slot = UINT32_MAX;
			LogicalType param_type = LogicalType::Invalid();
			if (runtime_param_binder != nullptr && *runtime_param_binder &&
				(*runtime_param_binder)(*agg->direct_args[0], param_slot, param_type) &&
				param_slot < UINT16_MAX &&
				yaap::core::CanonicalBankType(param_type.physical_type) == PhysicalType::FLOAT64)
			{
				out.direct_param_slot = static_cast<uint16_t>(param_slot);
			}
			else
			{
				ExprCompileResult dcomp{};
				ColumnSchema dcs{};
				if (!compile_subexpr(agg->direct_args[0].get(), dcomp, dcs))
					return false;
				if (yaap::core::CanonicalBankType(dcomp.phys) != PhysicalType::FLOAT64)
					return false;
				out.direct_col_idx = dcomp.slot;
			}
		}
	}

	if (agg->bound_agg.IsCountStar() ||
		(agg->children.empty() && agg->bound_agg.IsCount()))
	{
		if (agg->is_distinct)
			return false;
		out.kind = TdcAggKind::COUNT_STAR;
		out.out_type = LogicalType::Bigint();
		out.output_phys = PhysicalType::INT64;
		return true;
	}

	if (agg->is_distinct && agg->bound_agg.IsCount() && agg->distinct_keep_nulls)
	{
		if (agg->children.empty() || agg->children.size() > UINT16_MAX)
			return false;
		for (const auto &ch : agg->children)
		{
			ExprCompileResult ccomp{};
			ColumnSchema ccs{};
			if (!compile_subexpr(ch.get(), ccomp, ccs))
				return false;
			TdcAggDistinctColDesc dc{};
			dc.src_col_idx = ccomp.slot;
			dc.pg_type_oid = ccs.type_oid;
			if (!build_col_meta(ccs, dc.col_kind, dc.flags, dc.numeric_scale))
				return false;
			out.distinct_cols.push_back(dc);
		}
		out.kind = TdcAggKind::COUNT_STAR;
		out.agg_flags |= (pg_yaap::pipeline::kTdcAggFlagDistinct |
						  pg_yaap::pipeline::kTdcAggFlagDistinctKeepNulls);
		out.input_col_idx = out.distinct_cols[0].src_col_idx;
		out.out_type = LogicalType::Bigint();
		out.output_phys = PhysicalType::INT64;
		return true;
	}

	if (agg->children.empty() || agg->children.size() > 2 || agg->children[0] == nullptr)
		return false;

	const Expression *arg0 = agg->children[0].get();
	ExprCompileResult compiled{};
	ColumnSchema cs0{};
	if (!compile_subexpr(arg0, compiled, cs0))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: classify aggregate compile failed fn=%s hash=%llu",
				 agg->function_name.c_str(),
				 static_cast<unsigned long long>(agg->bound_agg.agg_hash));
		return false;
	}

	out.input_col_idx = compiled.slot;
	out.input_phys = compiled.phys;
	out.input_is_string = (yaap::core::CanonicalBankType(compiled.phys) == PhysicalType::STRING);
	out.input_flags = ColumnSchemaToTdcFlags(cs0);
	if (compiled.type.id == yaap::core::LogicalTypeId::INTERVAL)
		out.input_flags |= static_cast<uint8_t>(buffer::kTdcColFlagIsInterval);
	else if (compiled.type.id == yaap::core::LogicalTypeId::TIMETZ)
		out.input_flags |= static_cast<uint8_t>(buffer::kTdcColFlagIsTimetz);
	out.collation_oid = NormalizeSortCollationOid(agg->return_type, arg0->return_type);

	ExprCompileResult compiled2{};
	ColumnSchema cs1{};
	const bool has_arg2 = (agg->children.size() == 2);
	if (has_arg2)
	{
		if (!compile_subexpr(agg->children[1].get(), compiled2, cs1))
			return false;
		out.src_col2_idx = compiled2.slot;
		out.input2_phys = compiled2.phys;
		out.input2_flags = ColumnSchemaToTdcFlags(cs1);
		if (yaap::core::CanonicalBankType(compiled2.phys) == PhysicalType::STRING)
			out.agg_flags |= pg_yaap::pipeline::kTdcAggFlagArg2IsString;
	}

	if (agg->is_distinct)
	{
		out.agg_flags |= pg_yaap::pipeline::kTdcAggFlagDistinct;
		if (agg->distinct_keep_nulls)
			out.agg_flags |= pg_yaap::pipeline::kTdcAggFlagDistinctKeepNulls;
		TdcAggDistinctColDesc dc0{};
		dc0.src_col_idx = compiled.slot;
		dc0.pg_type_oid = cs0.type_oid;
		if (!build_col_meta(cs0, dc0.col_kind, dc0.flags, dc0.numeric_scale))
			return false;
		out.distinct_cols.push_back(dc0);
		if (has_arg2)
		{
			TdcAggDistinctColDesc dc1{};
			dc1.src_col_idx = compiled2.slot;
			dc1.pg_type_oid = cs1.type_oid;
			if (!build_col_meta(cs1, dc1.col_kind, dc1.flags, dc1.numeric_scale))
				return false;
			out.distinct_cols.push_back(dc1);
		}
	}

	if (!agg->order_by.empty())
	{
		if (agg->order_by.size() > UINT16_MAX)
			return false;
		for (size_t k = 0; k < agg->order_by.size(); ++k)
		{
			const auto &ok = agg->order_by[k];
			if (!ok.expr)
				return false;
			ExprCompileResult ocomp{};
			ColumnSchema ocs{};
			if (k == 0 && ok.expr->Equals(*arg0))
			{
				ocomp = compiled;
				ocs = cs0;
			}
			else if (has_arg2 && k == 0 && agg->children[1] && ok.expr->Equals(*agg->children[1]))
			{
				ocomp = compiled2;
				ocs = cs1;
			}
			else if (!compile_subexpr(ok.expr.get(), ocomp, ocs))
			{
				return false;
			}
			TdcAggOrderKeyDesc okd{};
			okd.src_col_idx = ocomp.slot;
			okd.ascending = ok.ascending ? 1 : 0;
			okd.nulls_first = ok.nulls_first ? 1 : 0;
			okd.pg_type_oid = ocs.type_oid;
			if (!build_col_meta(ocs, okd.col_kind, okd.flags, okd.numeric_scale))
				return false;
			Oid kcoll = InvalidOid;
			if (ocs.logical_type.IsStringLike() || ok.expr->return_type.IsStringLike())
			{
				if (ok.collation_tag != 0)
				{
					kcoll = static_cast<Oid>(ok.collation_tag);
					if (OidIsValid(kcoll) && pg_yaap_compat_collation_is_c(kcoll))
						kcoll = InvalidOid;
				}
				else
				{
					kcoll = NormalizeSortCollationOid(ok.expr->return_type, ocs.logical_type);
				}
			}
			okd.collation_oid = kcoll;
			out.order_keys.push_back(okd);
		}
	}

	if (agg->bound_agg.is_generic_callback)
	{
		if (agg->children.size() != agg->bound_agg.num_args)
			return false;
		const auto *agg_fn = yaap::core::AggregateRegistry::Instance().ResolveByHash(agg->bound_agg.agg_hash);
		if (agg_fn == nullptr || !agg_fn->is_generic_callback || agg_fn->state_size == 0)
			return false;
		if (yaap::core::CanonicalBankType(compiled.phys) != yaap::core::CanonicalBankType(agg_fn->input_phys))
			return false;
		if (agg_fn->num_args == 2 &&
			(!has_arg2 ||
			 yaap::core::CanonicalBankType(compiled2.phys) != yaap::core::CanonicalBankType(agg_fn->input2_phys)))
			return false;
		out.kind = TdcAggKind::GENERIC_CALLBACK;
		out.state_width = agg_fn->state_size;
		out.state_align = agg_fn->state_align;
		out.agg_hash = agg_fn->agg_hash;
		out.out_type = agg->return_type.IsValid() ? agg->return_type : compiled.type;
		out.output_phys = agg_fn->output_phys;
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
		if (has_arg2)
			return false;
		out.kind = (agg->is_distinct && out.filter_col_idx == UINT16_MAX)
			? TdcAggKind::COUNT_DISTINCT_NONNULL
			: TdcAggKind::COUNT_NONNULL;
		out.input_is_string = (yaap::core::CanonicalBankType(compiled.phys) == PhysicalType::STRING);
		out.out_type = LogicalType::Bigint();
		out.output_phys = PhysicalType::INT64;
		return true;
	}
	if (agg->bound_agg.IsSum())
	{
		if (has_arg2 || !is_sum_avg_int_or_dec(compiled.phys))
			return false;
		if (agg->return_type.id == LogicalTypeId::BIGINT &&
			compiled.type.id != LogicalTypeId::DECIMAL &&
			compiled.phys != PhysicalType::INT128)
		{
			out.kind = TdcAggKind::SUM_INT64;
			out.numeric_scale = 0;
			out.out_type = LogicalType::Bigint();
			out.output_phys = PhysicalType::INT64;
		}
		else
		{
			out.kind = TdcAggKind::SUM_NUMERIC;
			out.numeric_scale = (compiled.type.id == LogicalTypeId::DECIMAL)
				? compiled.type.scale : int16_t{0};
			out.out_type = LogicalType::Decimal(38, static_cast<int8_t>(out.numeric_scale));
			out.output_phys = PhysicalType::INT128;
		}
		return true;
	}
	if (agg->bound_agg.IsAvg() ||
		agg->bound_agg.IsStddevSamp() ||
		agg->bound_agg.IsStddevPop() ||
		agg->bound_agg.IsVarSamp() ||
		agg->bound_agg.IsVarPop())
	{
		if (has_arg2 || !is_sum_avg_int_or_dec(compiled.phys))
			return false;
		if (agg->bound_agg.IsAvg())
			out.kind = TdcAggKind::AVG_NUMERIC;
		else if (agg->bound_agg.IsStddevSamp())
			out.kind = TdcAggKind::STDDEV_SAMP;
		else if (agg->bound_agg.IsStddevPop())
			out.kind = TdcAggKind::STDDEV_POP;
		else if (agg->bound_agg.IsVarSamp())
			out.kind = TdcAggKind::VAR_SAMP;
		else
			out.kind = TdcAggKind::VAR_POP;
		out.input_numeric_scale = (compiled.type.id == LogicalTypeId::DECIMAL)
			? compiled.type.scale : int16_t{0};
		if (out.kind == TdcAggKind::AVG_NUMERIC)
		{
			const bool is_dec_in = (compiled.type.id == yaap::core::LogicalTypeId::DECIMAL);
			out.numeric_scale = static_cast<int16_t>(yaap::core::ComputeAvgDecimalScale(
				is_dec_in ? static_cast<int>(compiled.type.precision) : 0,
				static_cast<int>(out.input_numeric_scale),
				is_dec_in));
		}
		else
		{
			out.numeric_scale = static_cast<int16_t>(
				std::min<int>(18, static_cast<int>(out.input_numeric_scale) + kAvgNumericExtraScale));
		}
		out.out_type = LogicalType::Decimal(38, static_cast<int8_t>(out.numeric_scale));
		out.output_phys = PhysicalType::INT128;
		return true;
	}
	if (agg->bound_agg.IsMin() || agg->bound_agg.IsMax())
	{
		if (has_arg2)
			return false;
		const bool is_min = agg->bound_agg.IsMin();
		if (compiled.type.id == LogicalTypeId::DECIMAL)
		{
			const bool is_wide = (compiled.phys == PhysicalType::INT128 ||
								  compiled.type.precision > 18);
			if (is_wide)
			{
				out.kind = is_min ? TdcAggKind::MIN_INT128 : TdcAggKind::MAX_INT128;
				out.numeric_scale = compiled.type.scale;
				out.out_type = LogicalType::Decimal(38, compiled.type.scale);
				out.output_phys = PhysicalType::INT128;
			}
			else
			{
				out.kind = is_min ? TdcAggKind::MIN_NUMERIC : TdcAggKind::MAX_NUMERIC;
				out.numeric_scale = compiled.type.scale;
				out.out_type = LogicalType::Decimal(18, compiled.type.scale);
				out.output_phys = PhysicalType::INT64;
			}
			return true;
		}
		if (compiled.phys == PhysicalType::STRING)
		{
			out.kind = is_min ? TdcAggKind::MIN_STRING : TdcAggKind::MAX_STRING;
			out.input_is_string = true;
			out.out_type = compiled.type;
			if (agg->return_type.IsStringLike() && agg->return_type.collation_tag != 0)
			{
				out.out_type.collation_tag = agg->return_type.collation_tag;
				out.out_type.capabilities = agg->return_type.capabilities;
			}
			if (out.out_type.IsSingleByteChar())
				out.out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
			out.output_phys = PhysicalType::STRING;
			return true;
		}
		if (compiled.phys == PhysicalType::INT128)
		{
			out.kind = is_min ? TdcAggKind::MIN_INT128 : TdcAggKind::MAX_INT128;
			out.out_type = compiled.type.IsValid() ? compiled.type : agg->return_type;
			out.output_phys = PhysicalType::INT128;
			return true;
		}
		if (compiled.phys == PhysicalType::INT8 ||
			compiled.phys == PhysicalType::INT16 ||
			compiled.phys == PhysicalType::INT32 ||
			compiled.phys == PhysicalType::UINT32 ||
			compiled.phys == PhysicalType::INT64)
		{
			out.kind = is_min ? TdcAggKind::MIN_INT64 : TdcAggKind::MAX_INT64;
			out.out_type = compiled.type.IsValid() ? compiled.type : agg->return_type;
			out.output_phys = compiled.phys;
			return true;
		}
		return false;
	}
	if (agg->bound_agg.IsStringAgg())
	{
		if (!has_arg2 ||
			yaap::core::CanonicalBankType(compiled.phys) != PhysicalType::STRING ||
			yaap::core::CanonicalBankType(compiled2.phys) != PhysicalType::STRING)
			return false;
		out.kind = TdcAggKind::LIST_AGG;
		out.list_subkind = TdcListAggSubkind::STRING_AGG;
		out.out_type = agg->return_type;
		out.output_phys = agg->return_type.physical_type;
		return true;
	}
	if (agg->bound_agg.IsArrayAgg())
	{
		if (has_arg2)
			return false;
		const auto ret_spec = yaap::postgres::BuildColumnCodecSpec(agg->return_type, reg);
		const Oid ret_oid = static_cast<Oid>(ret_spec.pg_type_oid);
		const Oid elem_oid = PgEdgeCodec::PgElementOidForArrayOid(ret_oid);
		if (!OidIsValid(elem_oid))
			return false;
		out.kind = TdcAggKind::LIST_AGG;
		out.list_subkind = TdcListAggSubkind::ARRAY_AGG;
		out.elem_type_oid = elem_oid;
		out.elem_typmod = cs0.typmod;
		out.input_numeric_scale = (compiled.type.id == LogicalTypeId::DECIMAL)
			? compiled.type.scale : int16_t{0};
		out.numeric_scale = out.input_numeric_scale;
		out.out_type = agg->return_type;
		out.output_phys = PhysicalType::VAR_BYTES;
		return true;
	}
	if (agg->bound_agg.IsPercentileCont() ||
		agg->bound_agg.IsPercentileDisc() ||
		agg->bound_agg.IsMode())
	{
		if (has_arg2 || out.order_keys.size() != 1)
			return false;
		out.kind = TdcAggKind::LIST_AGG;
		if (agg->bound_agg.IsPercentileCont())
			out.list_subkind = TdcListAggSubkind::PERCENTILE_CONT;
		else if (agg->bound_agg.IsPercentileDisc())
			out.list_subkind = TdcListAggSubkind::PERCENTILE_DISC;
		else
			out.list_subkind = TdcListAggSubkind::MODE;
		out.out_type = agg->return_type.IsValid() ? agg->return_type : compiled.type;
		if (compiled.type.id == LogicalTypeId::DECIMAL)
		{
			out.input_numeric_scale = compiled.type.scale;
			out.numeric_scale = out.out_type.scale;
		}
		if (out.out_type.IsStringLike() && out.out_type.IsSingleByteChar())
			out.out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
		out.output_phys = out.out_type.physical_type;
		return true;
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
		cs.chunk_slot = static_cast<uint16_t>(i);
		cs.src_attno = 0;
		out_schema.push_back(cs);
		out_cols.push_back(ColumnRef{
			agg.group_index,
			yaap::ProjectionIndex{i}});
	}

	for (size_t i = 0; i < agg_state.agg_kinds.size(); ++i)
	{
		LogicalType out_lt = (i < agg_state.agg_out_types.size() && agg_state.agg_out_types[i].IsValid())
			? agg_state.agg_out_types[i]
			: LogicalType::Bigint();
		ColumnSchema cs{};
		if (!MapProjectedExprSchema(out_lt, reg, static_cast<uint16_t>(agg.groups.size() + i), cs))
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
			case TdcAggKind::STDDEV_POP:
			case TdcAggKind::VAR_SAMP:
			case TdcAggKind::VAR_POP:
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
			case TdcAggKind::LIST_AGG:
				break;
			default:
				return false;
		}
		out_schema.push_back(cs);
		out_cols.push_back(ColumnRef{
			agg.aggregate_index,
			yaap::ProjectionIndex{i}});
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
