#include "compiler/aggregate_lowering.hpp"
#include "common/exec_host_ops.hpp"
#include "compiler/pipeline_compiler_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pg_yaap::compiler_detail {

using yaap::core::ExprProgram;
using yaap::core::LogicalType;
using yaap::core::LogicalTypeId;
using yaap::core::PhysicalType;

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
		const bool is_unary_minus =
			fn->children.size() == 1 &&
			((fn->bound_fn.IsNative() &&
			  yaap::core::IsNativeUnaryMinusKernel(fn->bound_fn.native_kernel_id)) ||
			 (!fn->bound_fn.IsValid() &&
			  (fn->function_name == "-" || fn->function_name == "unary_minus")));
		if (is_unary_minus)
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


}  // namespace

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
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			pg_yaap::host_ops::TraceLogf("pg_yaap: classify aggregate compile failed fn=%s hash=%llu",
				 agg->function_name.c_str(),
				 static_cast<unsigned long long>(agg->bound_agg.agg_hash));
		return false;
	}

	out.input_col_idx = compiled.slot;
	out.input_phys = compiled.phys;
	out.input_is_string = (yaap::core::CanonicalBankType(compiled.phys) == PhysicalType::STRING);
	out.input_flags = ColumnSchemaToTdcFlags(cs0);
	if (compiled.type.id == yaap::core::LogicalTypeId::INTERVAL)
		out.input_flags |= static_cast<uint8_t>(pipeline::kTdcColFlagIsInterval);
	else if (compiled.type.id == yaap::core::LogicalTypeId::TIMETZ)
		out.input_flags |= static_cast<uint8_t>(pipeline::kTdcColFlagIsTimetz);
	else if (compiled.type.id == yaap::core::LogicalTypeId::VARNUMERIC)
		out.input_flags |= static_cast<uint8_t>(pipeline::kTdcColFlagIsVarNumeric);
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
		if (!build_col_meta(cs0, dc0.col_kind, dc0.flags, dc0.numeric_scale))
			return false;
		out.distinct_cols.push_back(dc0);
		if (has_arg2)
		{
			TdcAggDistinctColDesc dc1{};
			dc1.src_col_idx = compiled2.slot;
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
			if (!build_col_meta(ocs, okd.col_kind, okd.flags, okd.numeric_scale))
				return false;
			uint32_t kcoll = 0;
			if (ocs.logical_type.IsStringLike() || ok.expr->return_type.IsStringLike())
			{
				if (ok.byte_orderable)
				{
					kcoll = 0;
				}
				else if (ok.collation_tag != 0)
				{
					kcoll = ok.collation_tag;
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
		if (has_arg2)
			return false;
		if (agg->return_type.id == LogicalTypeId::VARNUMERIC ||
			compiled.type.id == LogicalTypeId::VARNUMERIC)
		{
			if (!is_sum_avg_int_or_dec(compiled.phys) &&
				compiled.type.id != LogicalTypeId::VARNUMERIC)
				return false;
			out.kind = TdcAggKind::LIST_AGG;
			out.list_subkind = TdcListAggSubkind::VARNUMERIC_SUM;
			out.input_numeric_scale = (compiled.type.id == LogicalTypeId::DECIMAL)
				? compiled.type.scale : int16_t{0};
			out.out_type = LogicalType::VarNumeric();
			out.output_phys = PhysicalType::VAR_BYTES;
			return true;
		}
		if (!is_sum_avg_int_or_dec(compiled.phys))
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
		if (has_arg2)
			return false;
		if (agg->return_type.id == LogicalTypeId::VARNUMERIC &&
			compiled.type.id == LogicalTypeId::BIGINT &&
			(agg->bound_agg.IsVarSamp() || agg->bound_agg.IsVarPop() ||
			 agg->bound_agg.IsStddevSamp() || agg->bound_agg.IsStddevPop()))
		{
			/* Use O(1) 256-bit WelfordStddevStateOps emitting VarNumeric wire bytes
			 * directly instead of buffering all rows via LIST_AGG. */
			if (agg->bound_agg.IsVarSamp())
				out.kind = TdcAggKind::VAR_SAMP;
			else if (agg->bound_agg.IsVarPop())
				out.kind = TdcAggKind::VAR_POP;
			else if (agg->bound_agg.IsStddevSamp())
				out.kind = TdcAggKind::STDDEV_SAMP;
			else
				out.kind = TdcAggKind::STDDEV_POP;
			out.input_numeric_scale = 0;
			out.numeric_scale = 16;
			out.out_type = LogicalType::VarNumeric();
			out.output_phys = PhysicalType::VAR_BYTES;
			return true;
		}
		if (agg->return_type.id == LogicalTypeId::VARNUMERIC ||
			compiled.type.id == LogicalTypeId::VARNUMERIC)
		{
			if (!is_sum_avg_int_or_dec(compiled.phys) &&
				compiled.type.id != LogicalTypeId::VARNUMERIC)
				return false;
			out.kind = TdcAggKind::LIST_AGG;
			if (agg->bound_agg.IsAvg())
				out.list_subkind = TdcListAggSubkind::VARNUMERIC_AVG;
			else if (agg->bound_agg.IsStddevSamp())
				out.list_subkind = TdcListAggSubkind::VARNUMERIC_STDDEV_SAMP;
			else if (agg->bound_agg.IsStddevPop())
				out.list_subkind = TdcListAggSubkind::VARNUMERIC_STDDEV_POP;
			else if (agg->bound_agg.IsVarSamp())
				out.list_subkind = TdcListAggSubkind::VARNUMERIC_VAR_SAMP;
			else
				out.list_subkind = TdcListAggSubkind::VARNUMERIC_VAR_POP;
			out.input_numeric_scale = (compiled.type.id == LogicalTypeId::DECIMAL)
				? compiled.type.scale : int16_t{0};
			out.out_type = LogicalType::VarNumeric();
			out.output_phys = PhysicalType::VAR_BYTES;
			return true;
		}
		if (!is_sum_avg_int_or_dec(compiled.phys))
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
		if (agg->return_type.id == yaap::core::LogicalTypeId::DECIMAL)
		{
			out.numeric_scale = static_cast<int16_t>(agg->return_type.scale);
		}
		else
		{
			const bool is_dec_in = (compiled.type.id == yaap::core::LogicalTypeId::DECIMAL);
			const int in_prec = is_dec_in ? static_cast<int>(compiled.type.precision) : 0;
			const int8_t stat_scale =
				(agg->bound_agg.IsVarSamp() || agg->bound_agg.IsVarPop())
					? yaap::core::ComputeVarianceDecimalScale(
						  in_prec, static_cast<int>(out.input_numeric_scale), is_dec_in)
					: yaap::core::ComputeAvgDecimalScale(
						  in_prec, static_cast<int>(out.input_numeric_scale), is_dec_in);
			out.numeric_scale = static_cast<int16_t>(stat_scale);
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
		if (yaap::core::CanonicalBankType(compiled.phys) == PhysicalType::STRING)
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
			out.output_phys = out.out_type.physical_type;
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
		const auto ret_spec = pg_yaap::host_ops::BuildColumnCodecSpec(agg->return_type, reg);
		const uint32_t ret_oid = ret_spec.host_type_tag;
		const uint32_t elem_oid = pg_yaap::host_ops::ElementOidForArrayOid(ret_oid);
		if (elem_oid == 0)
			return false;
		out.kind = TdcAggKind::LIST_AGG;
		out.list_subkind = TdcListAggSubkind::ARRAY_AGG;
		out.elem_type_oid = elem_oid;
		out.elem_typmod = cs0.host_type_mod();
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
		const uint16_t out_slot = static_cast<uint16_t>(agg.groups.size() + i);
		LogicalType out_lt = (i < agg_state.agg_out_types.size() && agg_state.agg_out_types[i].IsValid())
			? agg_state.agg_out_types[i]
			: LogicalType::Bigint();
		ColumnSchema cs{};
		if (!MapProjectedExprSchema(out_lt, reg, out_slot, cs))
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
				if (out_lt.id != LogicalTypeId::VARNUMERIC &&
					!MapLogicalTypeToColumnSchema(
						LogicalType::Decimal(38, static_cast<int8_t>(agg_state.agg_numeric_scales[i])),
						reg, out_slot, 0, cs))
					return false;
				break;
			case TdcAggKind::MIN_NUMERIC:
			case TdcAggKind::MAX_NUMERIC:
				if (!MapLogicalTypeToColumnSchema(
						LogicalType::Decimal(18, static_cast<int8_t>(agg_state.agg_numeric_scales[i])),
						reg, out_slot, 0, cs))
					return false;
				break;
			case TdcAggKind::MIN_INT128:
			case TdcAggKind::MAX_INT128:
				if (out_lt.id == LogicalTypeId::DECIMAL)
				{
					if (!MapLogicalTypeToColumnSchema(
							LogicalType::Decimal(38, static_cast<int8_t>(agg_state.agg_numeric_scales[i])),
							reg, out_slot, 0, cs))
						return false;
				}
				else
				{
					cs.storage_phys = PhysicalType::INT128;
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


}  // namespace pg_yaap::compiler_detail
