#include "compiler/pipeline_compiler_internal.hpp"
#include "expression/expr_compiler.hpp"
#include "optimizer/physical/physical_plan_printer.hpp"
#include "runtime/dsm_control.hpp"

extern "C" {
#include "storage/dsm.h"
#include "storage/shm_toc.h"
}

namespace pg_yaap {

using namespace compiler_detail;

namespace {

static bool
BuildFinalSortKeys(const PhysicalOrderBy &order,
				   const std::vector<yaap::PhysicalOperator::OutputColumn> *outputs,
				   const std::vector<ColumnRef> &cols,
				   const std::vector<ColumnSchema> &schema,
				   std::vector<SortKeyDesc> &out)
{
	out.clear();
	for (size_t i = 0; i < order.orders.size(); ++i)
	{
		const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(order.orders[i]);
		uint16_t output_col_idx = UINT16_MAX;
		if (col_expr == nullptr)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer order rejected: order expr %zu is not a column ref", i);
			return false;
		}
		const ColumnSchema *col = nullptr;
		ColumnRef ref{};
		if (LookupNamedExprInputColumn(col_expr, outputs, cols, schema, ref, col) && col != nullptr)
		{
			for (size_t col_idx = 0; col_idx < cols.size() && col_idx < schema.size(); ++col_idx)
			{
				if (cols[col_idx] == ref)
				{
					output_col_idx = static_cast<uint16_t>(col_idx);
					break;
				}
			}
		}
		if (col == nullptr || output_col_idx == UINT16_MAX)
		{
			if (pg_yaap_trace_hooks)
			{
				elog(LOG,
					 "pg_yaap: optimizer order rejected: order expr %zu binding=(%zu,%zu) not found in output cols=%zu schema=%zu",
					 i,
					 col_expr->binding.table_index.index,
					 col_expr->binding.column_index.index,
					 cols.size(),
					 schema.size());
				if (outputs != nullptr)
				{
					for (size_t out_idx = 0; out_idx < outputs->size(); ++out_idx)
						elog(LOG,
							 "pg_yaap: optimizer order output[%zu]=%s.%s binding=(%zu,%zu)",
							 out_idx,
							 (*outputs)[out_idx].table_name.c_str(),
							 (*outputs)[out_idx].column_name.c_str(),
							 (*outputs)[out_idx].binding.table_index.index,
							 (*outputs)[out_idx].binding.column_index.index);
				}
			}
			return false;
		}
		const bool asc = (i < order.ascending.size()) ? order.ascending[i] : true;
		const bool nf = (i < order.nulls_first.size()) ? order.nulls_first[i] : false;
		const Oid sort_coll = NormalizeSortCollationOid(col_expr->return_type, col->logical_type);
		out.push_back(SortKeyDesc{sort_coll, output_col_idx, asc, nf, 0});
	}
	return true;
}

class ScopedExecutorState {
public:
	ScopedExecutorState()
	{
		estate_ = yaap::postgres::InvokePgKernelCall([]() {
			return CreateExecutorState();
		});
		old_mcxt_ = MemoryContextSwitchTo(estate_->es_query_cxt);
	}

	~ScopedExecutorState() noexcept
	{
		if (estate_ != nullptr)
		{
			MemoryContextSwitchTo(old_mcxt_);
			FreeExecutorState(estate_);
		}
	}

	EState *get() const noexcept { return estate_; }

	ScopedExecutorState(const ScopedExecutorState &) = delete;
	ScopedExecutorState &operator=(const ScopedExecutorState &) = delete;

private:
	EState *estate_ = nullptr;
	MemoryContext old_mcxt_ = nullptr;
};

bool
EvalSqlValueFunctionSpec(uint32_t op_tag,
						 uint32_t type_tag,
						 int32_t typmod,
						 const yaap::core::LogicalType &return_type,
						 const yaap::core::TypeRegistry &reg,
						 yaap::core::Value &out_val)
{
	SQLValueFunction svf{};
	svf.xpr.type = T_SQLValueFunction;
	svf.op = static_cast<SQLValueFunctionOp>(op_tag);
	svf.type = static_cast<Oid>(type_tag);
	svf.typmod = typmod;
	svf.location = -1;

	ScopedExecutorState estate_guard;
	struct EvalDatumResult {
		Datum datum;
		bool isnull;
	};
	const EvalDatumResult eval_res = yaap::postgres::InvokePgKernelCall([&]() {
		ExprState *exprstate = ExecInitExpr(reinterpret_cast<Expr *>(&svf), nullptr);
		bool isnull = false;
		Datum d = ExecEvalExprSwitchContext(
			exprstate, GetPerTupleExprContext(estate_guard.get()), &isnull);
		return EvalDatumResult{d, isnull};
	});
	std::string err;
	return yaap::postgres::PgEdgeCodec::DatumToValue(
		svf.type, svf.typmod, InvalidOid, eval_res.datum, eval_res.isnull,
		reg, nullptr, out_val, &err, &return_type);
}

bool
EvalSqlValueFunction(const yaap::BoundSqlValueExpression *sv,
					 const yaap::core::TypeRegistry &reg,
					 yaap::core::Value &out_val)
{
	if (sv == nullptr)
		return false;
	return EvalSqlValueFunctionSpec(sv->op_tag, sv->type_tag, sv->typmod, sv->return_type, reg, out_val);
}

bool
EvalBoundParamSpec(uint32_t param_id,
				   uint32_t type_tag,
				   int32_t typmod,
				   uint32_t collation_tag,
				   const yaap::core::LogicalType &return_type,
				   ParamListInfo params,
				   const yaap::core::TypeRegistry &reg,
				   yaap::core::Value &out_val)
{
	if (params == nullptr || param_id == 0 ||
		param_id > static_cast<uint32_t>(params->numParams))
		return false;

	ParamExternData pdata_buf;
	const ParamExternData *prm = nullptr;
	if (params->paramFetch != nullptr)
		prm = params->paramFetch(params, static_cast<int>(param_id), true, &pdata_buf);
	else
		prm = &params->params[static_cast<size_t>(param_id - 1)];

	if (prm == nullptr || !OidIsValid(prm->ptype) || prm->ptype != static_cast<Oid>(type_tag))
		return false;

	std::string err;
	const bool ok = yaap::postgres::PgEdgeCodec::DatumToValue(
		static_cast<Oid>(type_tag),
		typmod,
		static_cast<Oid>(collation_tag),
		prm->value,
		prm->isnull,
		reg,
		nullptr,
		out_val,
		&err,
		&return_type);
	if (!ok && pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: failed to convert runtime param $%u: %s", param_id, err.c_str());
	return ok;
}

bool
EvalBoundParam(const yaap::BoundParamExpression *p,
			   ParamListInfo params,
			   const yaap::core::TypeRegistry &reg,
			   yaap::core::Value &out_val)
{
	if (p == nullptr)
		return false;
	return EvalBoundParamSpec(p->param_id, p->type_tag, p->typmod, p->collation_tag, p->return_type, params, reg, out_val);
}

}  // namespace

std::string
DescribeOptimizerPlan(const OptimizerPlanBundle &bundle)
{
	if (!bundle.cached_explain_text.empty())
		return bundle.cached_explain_text;
	if (bundle.physical_plan == nullptr)
		return "NULL";
	std::string out;
	out += "\n";
	out += yaap::FormatPhysicalPlanTree(*bundle.physical_plan);
	if (!out.empty() && out.back() == '\n')
		out.pop_back();
	if (bundle.precompiled_cache != nullptr && !bundle.precompiled_cache->cached_plan.empty())
		out += compiler_detail::FormatCompiledPipelineSummary(bundle.precompiled_cache->cached_plan);
	return out;
}

namespace {

void
CollectParamsFromExpr(const yaap::Expression *expr, RuntimeParamCollector &collector)
{
	if (expr == nullptr)
		return;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_PARAM:
		case yaap::ExpressionType::BOUND_SQL_VALUE:
		{
			uint32_t slot = 0;
			yaap::core::LogicalType lt{};
			(void) collector.Bind(*expr, slot, lt);
			break;
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			for (const auto &ch : fn.children)
				CollectParamsFromExpr(ch.get(), collector);
			break;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			const auto &conj = static_cast<const yaap::BoundConjunctionExpression &>(*expr);
			for (const auto &ch : conj.children)
				CollectParamsFromExpr(ch.get(), collector);
			break;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &cs = static_cast<const yaap::BoundCaseExpression &>(*expr);
			for (const auto &chk : cs.case_checks)
			{
				CollectParamsFromExpr(chk.when_expr.get(), collector);
				CollectParamsFromExpr(chk.then_expr.get(), collector);
			}
			CollectParamsFromExpr(cs.else_expr.get(), collector);
			break;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			const auto &cast = static_cast<const yaap::BoundCastExpression &>(*expr);
			CollectParamsFromExpr(cast.child.get(), collector);
			break;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto &agg = static_cast<const yaap::BoundAggregateExpression &>(*expr);
			for (const auto &ch : agg.children)
				CollectParamsFromExpr(ch.get(), collector);
			CollectParamsFromExpr(agg.filter_expr.get(), collector);
			for (const auto &ok : agg.order_by)
				CollectParamsFromExpr(ok.expr.get(), collector);
			for (const auto &da : agg.direct_args)
				CollectParamsFromExpr(da.get(), collector);
			break;
		}
		default:
			break;
	}
}

void
CollectParamsFromPlan(const yaap::PhysicalOperator *op, RuntimeParamCollector &collector)
{
	if (op == nullptr)
		return;
	switch (op->type)
	{
		case PhysicalOperatorType::TABLE_SCAN:
		{
			const auto &scan = static_cast<const PhysicalTableScan &>(*op);
			for (const Expression *e : scan.filters)
				CollectParamsFromExpr(e, collector);
			if (scan.access_path.IsIndexOrBitmap())
			{
				for (const auto &kb : scan.access_path.index_keys)
					for (const Expression *arg : kb.args)
						CollectParamsFromExpr(arg, collector);
				for (const auto &bn : scan.access_path.bitmap_nodes)
					for (const auto &kb : bn.keys)
						for (const Expression *arg : kb.args)
							CollectParamsFromExpr(arg, collector);
			}
			break;
		}
		case PhysicalOperatorType::PROJECTION:
		{
			const auto &proj = static_cast<const PhysicalProjection &>(*op);
			for (const Expression *e : proj.select_list)
				CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::FILTER:
		{
			const auto &flt = static_cast<const PhysicalFilter &>(*op);
			for (const Expression *e : flt.expressions)
				CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::HASH_JOIN:
		{
			const auto &join = static_cast<const PhysicalHashJoin &>(*op);
			for (const Expression *e : join.conditions)
				CollectParamsFromExpr(e, collector);
			for (const auto &kp : join.left_key_projections)
				CollectParamsFromExpr(kp.expr, collector);
			for (const auto &kp : join.right_key_projections)
				CollectParamsFromExpr(kp.expr, collector);
			break;
		}
		case PhysicalOperatorType::HASH_GROUP_BY:
		{
			const auto &agg = static_cast<const PhysicalHashAggregate &>(*op);
			for (const auto &pp : agg.pre_projections)
				CollectParamsFromExpr(pp.expr, collector);
			for (const Expression *e : agg.groups)
				CollectParamsFromExpr(e, collector);
			for (const Expression *e : agg.expressions)
				CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::WINDOW:
		{
			const auto &win = static_cast<const PhysicalWindow &>(*op);
			for (const auto &pp : win.pre_projections)
				CollectParamsFromExpr(pp.expr, collector);
			for (const Expression *e : win.partitions)
				CollectParamsFromExpr(e, collector);
			for (const Expression *e : win.orders)
				CollectParamsFromExpr(e, collector);
			for (const auto &we : win.window_exprs)
			{
				for (const Expression *e : we.args)
					CollectParamsFromExpr(e, collector);
				CollectParamsFromExpr(we.filter_expr, collector);
			}
			break;
		}
		case PhysicalOperatorType::VALUES_SCAN:
		{
			const auto &vals = static_cast<const PhysicalValuesScan &>(*op);
			for (const auto &row : vals.rows)
				for (const Expression *e : row)
					CollectParamsFromExpr(e, collector);
			break;
		}
		case PhysicalOperatorType::LIMIT:
		{
			const auto &lim = static_cast<const PhysicalLimit &>(*op);
			CollectParamsFromExpr(yaap::core::UnwrapLimitCoercionExpr(lim.limit_count), collector);
			CollectParamsFromExpr(yaap::core::UnwrapLimitCoercionExpr(lim.limit_offset), collector);
			break;
		}
		default:
			break;
	}
	for (const auto &ch : op->children)
		CollectParamsFromPlan(ch.get(), collector);
}

bool
ExprContainsRuntimeParam(const yaap::Expression *expr)
{
	if (expr == nullptr)
		return false;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_PARAM:
		case yaap::ExpressionType::BOUND_SQL_VALUE:
			return true;
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			for (const auto &ch : fn.children)
				if (ExprContainsRuntimeParam(ch.get()))
					return true;
			return false;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			const auto &conj = static_cast<const yaap::BoundConjunctionExpression &>(*expr);
			for (const auto &ch : conj.children)
				if (ExprContainsRuntimeParam(ch.get()))
					return true;
			return false;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &cs = static_cast<const yaap::BoundCaseExpression &>(*expr);
			for (const auto &chk : cs.case_checks)
			{
				if (ExprContainsRuntimeParam(chk.when_expr.get()) ||
				    ExprContainsRuntimeParam(chk.then_expr.get()))
					return true;
			}
			return ExprContainsRuntimeParam(cs.else_expr.get());
		}
		case yaap::ExpressionType::BOUND_CAST:
			return ExprContainsRuntimeParam(
				static_cast<const yaap::BoundCastExpression &>(*expr).child.get());
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto &agg = static_cast<const yaap::BoundAggregateExpression &>(*expr);
			for (const auto &ch : agg.children)
				if (ExprContainsRuntimeParam(ch.get()))
					return true;
			if (ExprContainsRuntimeParam(agg.filter_expr.get()))
				return true;
			for (const auto &ok : agg.order_by)
				if (ExprContainsRuntimeParam(ok.expr.get()))
					return true;
			for (const auto &da : agg.direct_args)
				if (ExprContainsRuntimeParam(da.get()))
					return true;
			return false;
		}
		default:
			return false;
	}
}

bool
PlanRequiresRuntimeCompile(const yaap::PhysicalOperator *op)
{
	if (op == nullptr)
		return false;
	if (op->type == PhysicalOperatorType::RECURSIVE_CTE)
		return true;
	if (op->type == PhysicalOperatorType::TABLE_SCAN)
	{
		const auto &scan = static_cast<const PhysicalTableScan &>(*op);
		if (scan.is_partitioned)
		{
			for (const Expression *f : scan.filters)
				if (ExprContainsRuntimeParam(f))
					return true;
		}
	}
	for (const auto &ch : op->children)
		if (PlanRequiresRuntimeCompile(ch.get()))
			return true;
	return false;
}

}  // namespace

bool
PreCompileOptimizerPlan(OptimizerPlanBundle &bundle, std::string *out_failure_reason)
{
	if (out_failure_reason != nullptr)
		out_failure_reason->clear();
	if (bundle.physical_plan == nullptr)
	{
		if (out_failure_reason != nullptr)
			*out_failure_reason = "physical plan is null";
		return false;
	}

	auto cache = std::make_shared<PreCompiledPlanCache>();
	RuntimeParamCollector collector;
	CollectParamsFromPlan(bundle.physical_plan.get(), collector);

	if (!PlanRequiresRuntimeCompile(bundle.physical_plan.get()))
	{
		auto heap_res = yaap::core::ChunkMemoryResource::FromOps(
			&yaap::core::DefaultChunkAllocatorOps(), nullptr);
		compiler_detail::PipelineGraphBuilder builder(heap_res);
		compiler_detail::CompiledStream root_stream;
		yaap::core::RuntimeParamBinder param_binder =
			[&](const yaap::Expression &expr,
			    uint32_t &out_slot_idx,
			    yaap::core::LogicalType &out_type) -> bool {
				return collector.Bind(expr, out_slot_idx, out_type);
			};
		const bool multi_worker = pg_yaap_parallel_max_workers > 1;
		const bool partition_probe = pg_yaap_hash_join_partition_probe;
		std::string compile_reason;
		compiler_detail::LoweringContext lctx{
			bundle.type_registry,
			&builder,
			nullptr,
			nullptr,
			nullptr,
			nullptr,
			&param_binder,
			nullptr,
			&compile_reason,
			multi_worker,
			partition_probe};
		if (compiler_detail::CompileOptimizerNode(*bundle.physical_plan, lctx, root_stream) &&
		    root_stream.valid() &&
		    compiler_detail::AttachOutputSink(root_stream, lctx))
		{
			auto frozen = builder.Finalize(root_stream.pipeline_id);
			if (!frozen.empty())
			{
				cache->cached_plan = std::move(frozen);
				cache->cached_multi_worker = multi_worker;
				cache->cached_partition_probe = partition_probe;
			}
		}
		if (cache->cached_plan.empty())
		{
			if (out_failure_reason != nullptr)
			{
				*out_failure_reason = !compile_reason.empty()
					? std::move(compile_reason)
					: "plan-time pipeline lowering produced empty FrozenCompiledPlan";
			}
			return false;
		}
	}

	cache->param_specs = std::move(collector.specs);
	bundle.precompiled_cache = std::move(cache);
	if (bundle.cached_explain_text.empty())
		bundle.cached_explain_text = DescribeOptimizerPlan(bundle);
	return true;
}

yaap::core::FrozenCompiledPlan
CompileOptimizerPlan(QueryDesc *queryDesc,
					 PgYaapQueryState *state,
					 const OptimizerPlanBundle &bundle,
					 std::string *out_failure_reason)
{
	return CompileOptimizerPlanWithExternalCtes(queryDesc, state, bundle, nullptr, out_failure_reason);
}

namespace compiler_detail {

bool
RuntimeParamCollector::Bind(const yaap::Expression &expr,
							uint32_t &out_slot_idx,
							yaap::core::LogicalType &out_type)
{
	yaap::core::RuntimeParamSpec spec{};
	if (expr.type == yaap::ExpressionType::BOUND_PARAM)
	{
		const auto *p = static_cast<const yaap::BoundParamExpression *>(&expr);
		spec.kind = yaap::core::RuntimeParamSourceKind::PARAM_EXTERN;
		spec.param_id_or_op = p->param_id;
		spec.pg_type_tag = p->type_tag;
		spec.typmod = p->typmod;
		spec.collation_tag = p->collation_tag;
		spec.target_type = p->return_type;
	}
	else if (expr.type == yaap::ExpressionType::BOUND_SQL_VALUE)
	{
		const auto *sv = static_cast<const yaap::BoundSqlValueExpression *>(&expr);
		spec.kind = yaap::core::RuntimeParamSourceKind::SQL_VALUE_FUNC;
		spec.param_id_or_op = sv->op_tag;
		spec.pg_type_tag = sv->type_tag;
		spec.typmod = sv->typmod;
		spec.collation_tag = 0;
		spec.target_type = sv->return_type;
	}
	else
	{
		return false;
	}

	if (!spec.target_type.IsValid())
		return false;
	/* Normalize BPCHAR runtime parameters to STRING bank so multi-byte UTF-8
	 * values never truncate into single-byte INT8 bank. */
	if (spec.target_type.id == yaap::core::LogicalTypeId::BPCHAR &&
		spec.target_type.IsSingleByteChar())
		spec.target_type.flags &= ~yaap::core::kFlagBpcharSingleByte;

	for (const auto &existing : specs)
	{
		if (existing.kind == spec.kind &&
			existing.param_id_or_op == spec.param_id_or_op &&
			existing.pg_type_tag == spec.pg_type_tag &&
			existing.typmod == spec.typmod &&
			existing.collation_tag == spec.collation_tag &&
			existing.target_type.ExactEquals(spec.target_type))
		{
			out_slot_idx = existing.slot_idx;
			out_type = existing.target_type;
			return true;
		}
	}

	if (specs.size() >= UINT16_MAX)
		return false;
	spec.slot_idx = static_cast<uint16_t>(specs.size());
	specs.push_back(spec);
	out_slot_idx = spec.slot_idx;
	out_type = spec.target_type;
	return true;
}

bool
BindAndPublishRuntimeParams(QueryDesc *queryDesc,
							PgYaapQueryState *state,
							const yaap::core::TypeRegistry &reg,
							const std::vector<yaap::core::RuntimeParamSpec> &specs)
{
	if (state == nullptr || state->runtime_dsa == nullptr || state->runtime_dsm == nullptr)
		return specs.empty();

	shm_toc *toc = shm_toc_attach(pg_yaap::buffer::PIPELINE_DSM_MAGIC, dsm_segment_address(state->runtime_dsm));
	if (toc == nullptr)
		return specs.empty();
	auto *control = static_cast<pipeline::PipelineSharedControl *>(
		shm_toc_lookup(toc, pipeline::PIPELINE_DSM_KEY_CONTROL, true));
	if (control == nullptr)
		return specs.empty();

	/* Release any prior epoch's parameter table before publishing the new one. */
	if (DsaPointerIsValid(control->runtime_params_root))
	{
		dsa_free(state->runtime_dsa, control->runtime_params_root);
		control->runtime_params_root = InvalidDsaPointer;
	}
	control->num_runtime_params = 0;
	if (DsaPointerIsValid(control->runtime_param_str_root))
	{
		dsa_free(state->runtime_dsa, control->runtime_param_str_root);
		control->runtime_param_str_root = InvalidDsaPointer;
	}
	control->runtime_param_str_bytes = 0;

	if (specs.empty())
		return true;

	std::vector<yaap::core::RuntimeParamEntry> entries(specs.size());
	std::string str_blob;

	for (size_t i = 0; i < specs.size(); ++i)
	{
		const auto &spec = specs[i];
		yaap::core::Value val;
		bool eval_ok = false;
		if (spec.kind == yaap::core::RuntimeParamSourceKind::PARAM_EXTERN)
		{
			eval_ok = EvalBoundParamSpec(
				spec.param_id_or_op,
				spec.pg_type_tag,
				spec.typmod,
				spec.collation_tag,
				spec.target_type,
				queryDesc != nullptr ? queryDesc->params : nullptr,
				reg,
				val);
		}
		else if (spec.kind == yaap::core::RuntimeParamSourceKind::SQL_VALUE_FUNC)
		{
			eval_ok = EvalSqlValueFunctionSpec(
				spec.param_id_or_op,
				spec.pg_type_tag,
				spec.typmod,
				spec.target_type,
				reg,
				val);
		}
		if (!eval_ok)
			return false;

		yaap::core::RuntimeParamEntry ent{};
		const yaap::core::PhysicalType bank = spec.target_type.StoragePhysicalType();
		ent.bank_type = bank;
		if (val.IsNull())
		{
			ent.is_null = 1;
			entries[i] = ent;
			continue;
		}

		ent.is_null = 0;
		if (spec.target_type.id == yaap::core::LogicalTypeId::DECIMAL)
		{
			if (bank == yaap::core::PhysicalType::INT64)
			{
				int64_t v = 0;
				if (val.HasInt64())
					v = val.GetInt64();
				else if (val.HasInt128())
				{
					const NumericWideInt w = val.GetInt128();
					if (yaap::core::IsDecimalSpecial(w))
					{
						switch (yaap::core::DecimalClassify(w))
						{
							case yaap::core::DecimalSpecial::kNegInf: v = yaap::core::kDecimal64NegInfinity; break;
							case yaap::core::DecimalSpecial::kPosInf: v = yaap::core::kDecimal64Infinity; break;
							default: v = yaap::core::kDecimal64NaN; break;
						}
					}
					else if (yaap::core::DecimalFitsBank64(w))
						v = static_cast<int64_t>(WideIntLow64(w));
					else
						return false;
				}
				else
					return false;
				ent.val.i64 = v;
				ent.is_decimal_special = yaap::core::IsDecimalSpecial(v) ? 1 : 0;
			}
			else if (bank == yaap::core::PhysicalType::INT128)
			{
				NumericWideInt w{};
				if (val.HasInt128())
					w = val.GetInt128();
				else if (val.HasInt64())
					w = yaap::core::DecimalWiden(val.GetInt64());
				else
					return false;
				ent.val.i128 = w;
				ent.is_decimal_special = yaap::core::IsDecimalSpecial(w) ? 1 : 0;
			}
			else
				return false;
			entries[i] = ent;
			continue;
		}

		switch (bank)
		{
			case yaap::core::PhysicalType::INT8:
				if (!val.HasInt64())
					return false;
				ent.val.u8 = static_cast<uint8_t>(val.GetInt64());
				break;
			case yaap::core::PhysicalType::INT16:
				if (!val.HasInt64())
					return false;
				ent.val.i16 = static_cast<int16_t>(val.GetInt64());
				break;
			case yaap::core::PhysicalType::INT32:
				if (!val.HasInt64())
					return false;
				ent.val.i32 = static_cast<int32_t>(val.GetInt64());
				break;
			case yaap::core::PhysicalType::UINT32:
				if (!val.HasInt64())
					return false;
				ent.val.u32 = static_cast<uint32_t>(val.GetInt64());
				break;
			case yaap::core::PhysicalType::INT64:
				if (!val.HasInt64())
					return false;
				ent.val.i64 = val.GetInt64();
				break;
			case yaap::core::PhysicalType::INT128:
				if (val.HasInt128())
					ent.val.i128 = val.GetInt128();
				else if (val.HasInt64())
					ent.val.i128 = WideIntFromInt64(val.GetInt64());
				else
					return false;
				break;
			case yaap::core::PhysicalType::FLOAT32:
				if (val.HasFloat64())
					ent.val.f32 = static_cast<float>(val.GetFloat64());
				else if (val.HasInt64())
					ent.val.f32 = static_cast<float>(val.GetInt64());
				else
					return false;
				break;
			case yaap::core::PhysicalType::FLOAT64:
				if (val.HasFloat64())
					ent.val.f64 = val.GetFloat64();
				else if (val.HasInt64())
					ent.val.f64 = static_cast<double>(val.GetInt64());
				else
					return false;
				break;
			case yaap::core::PhysicalType::STRING:
			{
				if (!val.HasRawBytes())
					return false;
				const std::string &bytes = val.GetRawBytes();
				if (str_blob.size() + bytes.size() > UINT32_MAX)
					return false;
				ent.str_offset = static_cast<uint32_t>(str_blob.size());
				ent.str_len = static_cast<uint32_t>(bytes.size());
				if (!bytes.empty())
					str_blob.append(bytes.data(), bytes.size());
				break;
			}
			default:
				return false;
		}
		entries[i] = ent;
	}

	const dsa_pointer entries_dp = dsa_allocate0(
		state->runtime_dsa, sizeof(yaap::core::RuntimeParamEntry) * entries.size());
	if (!DsaPointerIsValid(entries_dp))
		return false;
	std::memcpy(
		dsa_get_address(state->runtime_dsa, entries_dp),
		entries.data(),
		sizeof(yaap::core::RuntimeParamEntry) * entries.size());

	dsa_pointer str_dp = InvalidDsaPointer;
	if (!str_blob.empty())
	{
		str_dp = dsa_allocate0(state->runtime_dsa, str_blob.size());
		if (!DsaPointerIsValid(str_dp))
		{
			dsa_free(state->runtime_dsa, entries_dp);
			return false;
		}
		std::memcpy(dsa_get_address(state->runtime_dsa, str_dp), str_blob.data(), str_blob.size());
	}

	control->runtime_params_root = entries_dp;
	control->num_runtime_params = static_cast<uint32>(entries.size());
	control->runtime_param_str_root = str_dp;
	control->runtime_param_str_bytes = static_cast<uint32>(str_blob.size());
	return true;
}

bool
EvalOptimizerRuntimeExpr(QueryDesc *queryDesc,
						 const yaap::core::TypeRegistry &reg,
						 const yaap::Expression &expr,
						 yaap::core::Value &out_val)
{
	if (expr.type == yaap::ExpressionType::BOUND_SQL_VALUE)
		return EvalSqlValueFunction(
			static_cast<const yaap::BoundSqlValueExpression *>(&expr),
			reg,
			out_val);
	if (expr.type == yaap::ExpressionType::BOUND_PARAM)
		return EvalBoundParam(
			static_cast<const yaap::BoundParamExpression *>(&expr),
			queryDesc != nullptr ? queryDesc->params : nullptr,
			reg,
			out_val);
	return false;
}

yaap::core::FrozenCompiledPlan
CompileOptimizerPlanWithExternalCtes(
	QueryDesc *queryDesc,
	PgYaapQueryState *state,
	const OptimizerPlanBundle &bundle,
	const std::map<size_t, ExternalCteSpool> *external_ctes,
	std::string *out_failure_reason)
{
	if (out_failure_reason != nullptr)
		out_failure_reason->clear();
	if (queryDesc == nullptr || state == nullptr || bundle.physical_plan == nullptr || state->runtime_dsa == nullptr)
	{
		if (out_failure_reason != nullptr)
			*out_failure_reason = "missing QueryDesc, query state, physical plan, or runtime DSA";
		return yaap::core::FrozenCompiledPlan{};
	}

	const bool multi_worker = pg_yaap_parallel_max_workers > 1;
	const bool partition_probe = pg_yaap_hash_join_partition_probe;
	std::string local_reason;
	std::string *reason_sink = out_failure_reason != nullptr ? out_failure_reason : &local_reason;

	if (external_ctes == nullptr &&
	    bundle.precompiled_cache != nullptr &&
	    !bundle.precompiled_cache->cached_plan.empty() &&
	    bundle.precompiled_cache->cached_multi_worker == multi_worker &&
	    bundle.precompiled_cache->cached_partition_probe == partition_probe)
	{
		if (!BindAndPublishRuntimeParams(
				queryDesc, state, bundle.type_registry, bundle.precompiled_cache->param_specs))
		{
			if (reason_sink->empty())
				*reason_sink = "failed to evaluate or publish runtime parameters into DSA";
			return yaap::core::FrozenCompiledPlan{};
		}
		auto frozen = bundle.precompiled_cache->cached_plan.Clone();
		pipeline::AcquireCompiledPlanPartitionLocks(frozen);
		return frozen;
	}

	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: optimizer plan matched direct pipeline compiler path");

	PipelineGraphBuilder builder;
	CompiledStream node;
	yaap::core::RuntimeValueResolver runtime_resolver =
		[&](const yaap::Expression &expr, yaap::core::Value &out_val) -> bool {
			return EvalOptimizerRuntimeExpr(queryDesc, bundle.type_registry, expr, out_val);
		};
	RuntimeParamCollector param_collector;
	if (bundle.precompiled_cache != nullptr)
		param_collector.specs = bundle.precompiled_cache->param_specs;
	yaap::core::RuntimeParamBinder param_binder =
		[&](const yaap::Expression &expr, uint32_t &out_slot_idx, yaap::core::LogicalType &out_type) -> bool {
			return param_collector.Bind(expr, out_slot_idx, out_type);
		};
	LoweringContext lctx{
		bundle.type_registry,
		&builder,
		nullptr,
		nullptr,
		external_ctes,
		&runtime_resolver,
		&param_binder,
		bundle.precompiled_cache.get(),
		reason_sink,
		multi_worker,
		partition_probe};
	if (!CompileOptimizerNode(*bundle.physical_plan, lctx, node) || !node.valid())
	{
		lctx.Fail("root physical operator lowering produced invalid pipeline stream");
		return yaap::core::FrozenCompiledPlan{};
	}
	if (!BindAndPublishRuntimeParams(queryDesc, state, bundle.type_registry, param_collector.specs))
	{
		lctx.Fail("failed to evaluate or publish runtime parameters into DSA");
		return yaap::core::FrozenCompiledPlan{};
	}
	if (!AttachOutputSink(node, lctx))
	{
		lctx.Fail("failed to attach root OutputSink matching target TupleDesc");
		return yaap::core::FrozenCompiledPlan{};
	}
	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: pipeline compiler finalized root_pid=%u cols=%zu schema=%zu",
			 node.pipeline_id, node.cols.size(), node.schema.size());
	auto frozen = builder.Finalize(node.pipeline_id);
	if (frozen.empty())
	{
		lctx.Fail("PipelineGraphBuilder::Finalize failed (cycle or incomplete pipeline graph)");
		return yaap::core::FrozenCompiledPlan{};
	}
	pipeline::AcquireCompiledPlanPartitionLocks(frozen);
	return frozen;
}

static bool
CompileOptimizerNodeImpl(const PhysicalOperator &op,
						 LoweringContext &lctx,
						 CompiledStream &out);

bool
CompileOptimizerNode(const PhysicalOperator &op,
					 LoweringContext &lctx,
					 CompiledStream &out)
{
	if (CompileOptimizerNodeImpl(op, lctx, out) && out.valid())
		return true;
	lctx.Fail(std::string("failed to lower operator ") + OptimizerOpTypeName(op));
	return false;
}

static bool
CompileOptimizerNodeImpl(const PhysicalOperator &op,
						 LoweringContext &lctx,
						 CompiledStream &out)
{
	if (lctx.builder == nullptr)
		return false;
	if (pg_yaap_trace_hooks)
		elog(LOG,
			 "pg_yaap: CompileOptimizerNode op_type=%d outputs=%zu",
			 static_cast<int>(op.type),
			 op.outputs.size());
	switch (op.type)
	{
		case PhysicalOperatorType::TABLE_SCAN:
			return CompileTableScanNode(static_cast<const PhysicalTableScan &>(op), lctx, out);
		case PhysicalOperatorType::DUMMY_SCAN:
			return CompileDummyScanNode(static_cast<const PhysicalDummyScan &>(op), lctx, out);
		case PhysicalOperatorType::VALUES_SCAN:
			return CompileValuesScanNode(static_cast<const PhysicalValuesScan &>(op), lctx, out);

		case PhysicalOperatorType::FILTER:
		{
			const auto &filter = static_cast<const PhysicalFilter &>(op);
			if (filter.children.size() != 1 || filter.children[0] == nullptr)
				return false;
			CompiledStream child;
			if (!CompileOptimizerNode(*filter.children[0], lctx, child) || !child.valid())
				return false;
			return ApplyCompiledFilters(std::move(child), filter.expressions, lctx, out);
		}

		case PhysicalOperatorType::PROJECTION:
			return CompileProjectionNode(static_cast<const PhysicalProjection &>(op), lctx, out);

		case PhysicalOperatorType::HASH_GROUP_BY:
			return CompileHashAggregateNode(static_cast<const PhysicalHashAggregate &>(op), lctx, out);

		case PhysicalOperatorType::DISTINCT:
			return CompileDistinctNode(static_cast<const PhysicalDistinct &>(op), lctx, out);

		case PhysicalOperatorType::SET_OPERATION:
			return CompileSetOperationNode(static_cast<const PhysicalSetOperation &>(op), lctx, out);

		case PhysicalOperatorType::WINDOW:
			return CompileWindowNode(static_cast<const PhysicalWindow &>(op), lctx, out);

		case PhysicalOperatorType::HASH_JOIN:
			return CompileHashJoinNode(static_cast<const PhysicalHashJoin &>(op), lctx, out);

		case PhysicalOperatorType::CROSS_PRODUCT:
			return CompileCrossProductNode(static_cast<const PhysicalCrossProduct &>(op), lctx, out);

		case PhysicalOperatorType::DELIM_SCAN:
			return CompileDelimScanNode(static_cast<const PhysicalDelimScan &>(op), lctx, out);

		case PhysicalOperatorType::MATERIALIZED_CTE:
			return CompileMaterializedCteNode(static_cast<const PhysicalMaterializedCTE &>(op), lctx, out);

		case PhysicalOperatorType::RECURSIVE_CTE:
		{
			const auto &rec = static_cast<const PhysicalRecursiveCTE &>(op);
			if (rec.children.size() != 3 || rec.children[2] == nullptr ||
				lctx.external_ctes == nullptr ||
				lctx.external_ctes->count(rec.table_index.index) == 0)
				return false;
			return CompileOptimizerNode(*rec.children[2], lctx, out);
		}

		case PhysicalOperatorType::CTE_SCAN:
			return CompileCteScanNode(static_cast<const PhysicalCTEScan &>(op), lctx, out);

		case PhysicalOperatorType::ORDER_BY:
		{
			const auto &order = static_cast<const PhysicalOrderBy &>(op);
			if (order.children.size() != 1 || order.children[0] == nullptr)
				return false;
			CompiledStream child;
			if (!CompileOptimizerNode(*order.children[0], lctx, child) || !child.valid())
			{
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: optimizer order rejected: child compilation failed");
				return false;
			}
			std::vector<SortKeyDesc> sort_keys;
			if (!BuildFinalSortKeys(order, &child.outputs, child.cols, child.schema, sort_keys))
				return false;
			TupleDataLayoutSpec payload_layout;
			if (!BuildColumnOnlyLayout(child.schema, payload_layout))
				return false;
			auto &arena = lctx.builder->arena();
			const yaap::core::RelOffset payload_layout_off = PackTupleDataLayout(arena, payload_layout);
			const auto sort_keys_slice = arena.AppendSlice(sort_keys.data(), sort_keys.size());
			if (payload_layout_off.empty())
				return false;
			const uint32_t max_rows = std::max<uint32_t>(256u,
				std::min<uint32_t>(16384u,
					std::max<uint32_t>(
						child.estimated_groups,
						static_cast<uint32_t>(std::min<size_t>(order.estimated_cardinality, 16384u)))));
			pipeline::OpDescriptor desc{};
			desc.kind = pipeline::OpKind::ORDER;
			desc.body.order.sort_keys = sort_keys_slice;
			desc.body.order.n_sort_keys = static_cast<uint16_t>(sort_keys.size());
			desc.body.order.key_layout = payload_layout_off;
			desc.body.order.payload_layout = payload_layout_off;
			desc.body.order.limit_count = 0;
			desc.body.order.limit_offset = 0;
			desc.body.order.limit_param_slot = UINT16_MAX;
			desc.body.order.offset_param_slot = UINT16_MAX;
			desc.body.order.limit_with_ties = false;
			desc.body.order.has_limit = false;
			desc.body.order.max_rows = max_rows;
			child.pipeline_id = lctx.builder->EmitPipelineBreaker(child.pipeline_id, desc);
			out = std::move(child);
			return true;
		}

		case PhysicalOperatorType::LIMIT:
		{
			const auto &limit = static_cast<const PhysicalLimit &>(op);
			if (limit.children.size() != 1 || limit.children[0] == nullptr)
				return false;
			uint16_t limit_param_slot = UINT16_MAX;
			uint16_t offset_param_slot = UINT16_MAX;
			bool has_limit = false;
			uint64_t limit_count = 0;
			const auto *inner_cnt = yaap::core::UnwrapLimitCoercionExpr(limit.limit_count);
			if (inner_cnt != nullptr &&
			    inner_cnt->type == ExpressionType::BOUND_PARAM &&
			    inner_cnt->return_type.IsIntegral() &&
			    lctx.runtime_param_binder != nullptr &&
			    (*lctx.runtime_param_binder))
			{
				uint32_t slot = 0;
				yaap::core::LogicalType bound_lt{};
				if (!(*lctx.runtime_param_binder)(*inner_cnt, slot, bound_lt) || slot >= UINT16_MAX)
					return false;
				limit_param_slot = static_cast<uint16_t>(slot);
				has_limit = true;
				limit_count = 0;
			}
			else if (!TryParseLimitCountSpec(limit.limit_count, has_limit, limit_count, lctx.runtime_resolver))
			{
				return false;
			}
			uint64_t limit_offset = 0;
			const auto *inner_off = yaap::core::UnwrapLimitCoercionExpr(limit.limit_offset);
			if (inner_off != nullptr &&
			    inner_off->type == ExpressionType::BOUND_PARAM &&
			    inner_off->return_type.IsIntegral() &&
			    lctx.runtime_param_binder != nullptr &&
			    (*lctx.runtime_param_binder))
			{
				uint32_t slot = 0;
				yaap::core::LogicalType bound_lt{};
				if (!(*lctx.runtime_param_binder)(*inner_off, slot, bound_lt) || slot >= UINT16_MAX)
					return false;
				offset_param_slot = static_cast<uint16_t>(slot);
				limit_offset = 0;
			}
			else if (!TryParseLimitOffsetSpec(limit.limit_offset, limit_offset, lctx.runtime_resolver))
			{
				return false;
			}
			const bool has_runtime_param =
				(limit_param_slot != UINT16_MAX || offset_param_slot != UINT16_MAX);

			if (IsTopNNode(op))
			{
				const auto &order = static_cast<const PhysicalOrderBy &>(*limit.children[0]);
				if (!has_runtime_param && has_limit && limit_count == 0)
				{
					CompiledStream child;
					if (!CompileOptimizerNode(*order.children[0], lctx, child) || !child.valid())
						return false;
					pipeline::OpDescriptor desc{};
					desc.kind = pipeline::OpKind::LIMIT;
					desc.body.limit.limit_count = 0;
					desc.body.limit.limit_offset = limit_offset;
					desc.body.limit.limit_param_slot = UINT16_MAX;
					desc.body.limit.offset_param_slot = UINT16_MAX;
					desc.body.limit.has_limit = true;
					lctx.builder->AppendMidOp(child.pipeline_id, desc, true);
					out = std::move(child);
					return true;
				}
				CompiledStream child;
				if (!CompileOptimizerNode(*order.children[0], lctx, child) || !child.valid())
					return false;
				std::vector<SortKeyDesc> sort_keys;
				if (!BuildFinalSortKeys(order,
						&child.outputs,
						child.cols,
						child.schema,
						sort_keys))
					return false;
				TupleDataLayoutSpec payload_layout;
				if (!BuildColumnOnlyLayout(child.schema, payload_layout))
					return false;
				auto &arena = lctx.builder->arena();
				const yaap::core::RelOffset payload_layout_off = PackTupleDataLayout(arena, payload_layout);
				const auto sort_keys_slice = arena.AppendSlice(sort_keys.data(), sort_keys.size());
				if (payload_layout_off.empty())
					return false;
				const uint64_t keep_rows_u64 = has_limit
					? ((limit_offset <= UINT64_MAX - limit_count)
						? (limit_count + limit_offset)
						: UINT64_MAX)
					: UINT64_MAX;
				const uint64_t topn_fixed_bytes = (keep_rows_u64 <= 65536)
					? (keep_rows_u64 * static_cast<uint64_t>(std::max<uint32_t>(1u, payload_layout.row_width)))
					: UINT64_MAX;
				if (!has_runtime_param && has_limit && limit_count > 0 &&
				    keep_rows_u64 <= 65536 && topn_fixed_bytes <= (8ULL * 1024ULL * 1024ULL))
				{
					const uint32_t keep_rows = static_cast<uint32_t>(keep_rows_u64);
					const yaap::core::RelOffset input_schema_off = PackSchemaDescriptor(arena, child.schema);
					if (input_schema_off.empty())
						return false;
					pipeline::OpDescriptor desc{};
					desc.kind = pipeline::OpKind::TOP_N;
					desc.body.top_n.input_schema = input_schema_off;
					desc.body.top_n.layout = payload_layout_off;
					desc.body.top_n.sort_keys = sort_keys_slice;
					desc.body.top_n.n_sort_keys = static_cast<uint16_t>(sort_keys.size());
					desc.body.top_n.with_ties = limit.with_ties ? 1 : 0;
					desc.body.top_n.max_rows = keep_rows;
					desc.body.top_n.offset_rows = static_cast<uint32_t>(limit_offset);
					const uint32_t producer_pid = child.pipeline_id;
					child.pipeline_id = lctx.builder->EmitPipelineBreaker(producer_pid, desc);

					/* Push Top-N dynamic cutoff filter down to same-pipeline SEQ_SCAN
					 * whenever the leading sort key maps cleanly to a fixed-width
					 * non-decimal scan column. */
					if (!sort_keys.empty() && sort_keys[0].col_idx < child.cols.size() &&
					    sort_keys[0].col_idx < child.schema.size())
					{
						const ColumnSchema &lead_col = child.schema[sort_keys[0].col_idx];
						const auto lead_bank = yaap::core::CanonicalBankType(lead_col.storage_phys);
						const bool lead_supported =
							!pg_yaap::pipeline::ColumnSchemaIsDecimal(lead_col) &&
							!pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(lead_col) &&
							(lead_bank == yaap::core::PhysicalType::INT8 ||
							 lead_bank == yaap::core::PhysicalType::INT16 ||
							 lead_bank == yaap::core::PhysicalType::INT32 ||
							 lead_bank == yaap::core::PhysicalType::UINT32 ||
							 lead_bank == yaap::core::PhysicalType::INT64 ||
							 lead_bank == yaap::core::PhysicalType::FLOAT32 ||
							 lead_bank == yaap::core::PhysicalType::FLOAT64);

						DraftPipeline &src_pipe = lctx.builder->Pipeline(producer_pid);
						bool src_pipe_safe = lead_supported &&
							src_pipe.has_source &&
							src_pipe.source.kind == pipeline::OpKind::SEQ_SCAN &&
							src_pipe.has_sink &&
							src_pipe.sink.kind == pipeline::OpKind::TOP_N &&
							src_pipe.sink.shared_channel_id != pipeline::kInvalidRuntimeId;
						if (src_pipe_safe)
						{
							for (const pipeline::OpDescriptor &mid : src_pipe.ops)
							{
								if (mid.kind == pipeline::OpKind::FILTER ||
								    mid.kind == pipeline::OpKind::PROJECTION)
									continue;
								if ((mid.kind == pipeline::OpKind::HASH_JOIN ||
								     mid.kind == pipeline::OpKind::HASH_JOIN_PROBE) &&
								    (mid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER ||
								     mid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::SEMI))
									continue;
								src_pipe_safe = false;
								break;
							}
						}
						if (src_pipe_safe)
						{
							const PhysicalOperator *opt_cur = order.children[0].get();
							ColumnRef key_ref = child.cols[sort_keys[0].col_idx];
							while (opt_cur != nullptr)
							{
								if (opt_cur->type == PhysicalOperatorType::TABLE_SCAN)
								{
									const auto *opt_scan = static_cast<const PhysicalTableScan *>(opt_cur);
									if (src_pipe.source.body.seq_scan.relid == opt_scan->relid &&
									    key_ref.table_index == opt_scan->table_index &&
									    key_ref.IsValid())
									{
										auto &tf = src_pipe.source.body.seq_scan.topn_filter;
										tf.topn_channel_id = src_pipe.sink.shared_channel_id;
										tf.attno = static_cast<uint16_t>(key_ref.column_index.index + 1);
										tf.storage_phys = lead_bank;
										tf.asc = sort_keys[0].asc ? 1 : 0;
										tf.nulls_first = sort_keys[0].nulls_first ? 1 : 0;
										tf.has_null = (payload_layout.validity_width > 0) ? 1 : 0;
										tf.enabled = 1;
										if (pg_yaap_trace_hooks)
											elog(LOG,
											     "pg_yaap: attached TopN dynamic filter relid=%u attno=%u bank=%u asc=%u nf=%u ch=%u",
											     opt_scan->relid,
											     static_cast<unsigned>(tf.attno),
											     static_cast<unsigned>(tf.storage_phys),
											     static_cast<unsigned>(tf.asc),
											     static_cast<unsigned>(tf.nulls_first),
											     tf.topn_channel_id);
									}
									break;
								}
								if (opt_cur->type == PhysicalOperatorType::FILTER &&
								    opt_cur->children.size() == 1)
								{
									opt_cur = opt_cur->children[0].get();
									continue;
								}
								if (opt_cur->type == PhysicalOperatorType::PROJECTION &&
								    opt_cur->children.size() == 1)
								{
									const auto *opt_proj = static_cast<const PhysicalProjection *>(opt_cur);
									bool remapped = false;
									for (size_t pi = 0; pi < opt_proj->outputs.size() && pi < opt_proj->select_list.size(); ++pi)
									{
										if (opt_proj->outputs[pi].binding == key_ref)
										{
											const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(opt_proj->select_list[pi]);
											if (cr == nullptr)
												break;
											key_ref = cr->binding;
											remapped = true;
											break;
										}
									}
									if (key_ref.table_index == opt_proj->table_index && !remapped)
										break;
									opt_cur = opt_cur->children[0].get();
									continue;
								}
								if (opt_cur->type == PhysicalOperatorType::HASH_JOIN &&
								    opt_cur->children.size() == 2)
								{
									const auto *inner_opt_join = static_cast<const PhysicalHashJoin *>(opt_cur);
									if (inner_opt_join->join_type != yaap::JOIN_INNER &&
									    inner_opt_join->join_type != yaap::JOIN_SEMI)
										break;
									opt_cur = inner_opt_join->build_left
										? inner_opt_join->children[1].get()
										: inner_opt_join->children[0].get();
									continue;
								}
								break;
							}
						}
					}

					out = std::move(child);
					return true;
				}
				const uint32_t max_rows = std::max<uint32_t>(256u,
					std::min<uint32_t>(16384u,
						std::max<uint32_t>(
							child.estimated_groups,
							static_cast<uint32_t>(std::min<size_t>(order.estimated_cardinality, 16384u)))));
				pipeline::OpDescriptor desc{};
				desc.kind = pipeline::OpKind::ORDER;
				desc.body.order.sort_keys = sort_keys_slice;
				desc.body.order.n_sort_keys = static_cast<uint16_t>(sort_keys.size());
				desc.body.order.key_layout = payload_layout_off;
				desc.body.order.payload_layout = payload_layout_off;
				desc.body.order.limit_count = limit_count;
				desc.body.order.limit_offset = limit_offset;
				desc.body.order.limit_param_slot = limit_param_slot;
				desc.body.order.offset_param_slot = offset_param_slot;
				desc.body.order.limit_with_ties = limit.with_ties;
				desc.body.order.has_limit = has_limit;
				desc.body.order.max_rows = max_rows;
				child.pipeline_id = lctx.builder->EmitPipelineBreaker(child.pipeline_id, desc);
				out = std::move(child);
				return true;
			}

			if (limit.with_ties)
			{
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: optimizer limit rejected: WITH TIES without ORDER BY");
				return false;
			}
			CompiledStream child;
			if (!CompileOptimizerNode(*limit.children[0], lctx, child) || !child.valid())
				return false;
			pipeline::OpDescriptor desc{};
			desc.kind = pipeline::OpKind::LIMIT;
			desc.body.limit.limit_count = limit_count;
			desc.body.limit.limit_offset = limit_offset;
			desc.body.limit.limit_param_slot = limit_param_slot;
			desc.body.limit.offset_param_slot = offset_param_slot;
			desc.body.limit.has_limit = has_limit;
			lctx.builder->AppendMidOp(child.pipeline_id, desc, true);
			out = std::move(child);
			return true;
		}

		case PhysicalOperatorType::EXPAND_ROWS:
		{
			const auto &expand = static_cast<const PhysicalExpandRows &>(op);
			if (expand.children.size() != 1 || expand.children[0] == nullptr ||
				expand.repeat_count == nullptr)
				return false;

			CompiledStream child;
			if (!CompileOptimizerNode(*expand.children[0], lctx, child) ||
				!child.valid())
				return false;

			const auto *cnt_expr = dynamic_cast<const BoundColumnRefExpression *>(expand.repeat_count);
			if (cnt_expr == nullptr)
				return false;
			ColumnRef cnt_ref{};
			const ColumnSchema *cnt_col = nullptr;
			if (!LookupNamedExprInputColumn(cnt_expr, &child.outputs, child.cols, child.schema, cnt_ref, cnt_col) ||
				cnt_col == nullptr ||
				yaap::core::CanonicalBankType(cnt_col->storage_phys) != yaap::core::PhysicalType::INT64)
				return false;

			const yaap::core::RelOffset schema_off = PackSchemaDescriptor(lctx.builder->arena(), child.schema);
			if (schema_off.empty())
				return false;

			pipeline::OpDescriptor desc{};
			desc.kind = pipeline::OpKind::EXPAND_ROWS;
			desc.body.expand_rows.schema = schema_off;
			desc.body.expand_rows.count_slot = cnt_col->chunk_slot;
			lctx.builder->AppendMidOp(child.pipeline_id, desc, false);
			out = std::move(child);
			return true;
		}

		default:
			return false;
	}
}

}  // namespace compiler_detail

}  // namespace pg_yaap
