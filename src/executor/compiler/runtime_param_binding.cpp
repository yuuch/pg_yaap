#include "compiler/runtime_param_binding.hpp"
#include "compiler/pipeline_compiler_internal.hpp"
#include "runtime/dsm_control.hpp"

extern "C" {
#include "storage/dsm.h"
#include "storage/shm_toc.h"
}

namespace pg_yaap::compiler_detail {

namespace {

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
	{
		prm = yaap::postgres::InvokePgKernelCall([&]() {
			return params->paramFetch(params, static_cast<int>(param_id), true, &pdata_buf);
		});
	}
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
	if (!ok && pg_yaap::GetExecRuntimeConfig().trace_hooks)
		elog(LOG, "pg_yaap: failed to convert runtime param $%u: %s", param_id, err.c_str());
	return ok;
}

bool
EvalBoundParam(const yaap::BoundParamExpression *p,
			   ParamListInfo params,
			   const yaap::core::TypeRegistry &reg,
			   yaap::core::Value &out_val)
{
	if (p != nullptr && !p->IsExtern())
		return false;
	if (p == nullptr)
		return false;
	return EvalBoundParamSpec(p->param_id, p->type_tag, p->typmod, p->collation_tag, p->return_type, params, reg, out_val);
}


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


}  // namespace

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


bool
RuntimeParamCollector::Bind(const yaap::Expression &expr,
							uint32_t &out_slot_idx,
							yaap::core::LogicalType &out_type)
{
	yaap::core::RuntimeParamSpec spec{};
	if (expr.type == yaap::ExpressionType::BOUND_PARAM)
	{
		const auto *p = static_cast<const yaap::BoundParamExpression *>(&expr);
		if (!p->IsExtern())
			return false;
		spec.kind = yaap::core::RuntimeParamSourceKind::PARAM_EXTERN;
		spec.param_id_or_op = p->param_id;
		spec.host_type_tag = p->type_tag;
		spec.typmod = p->typmod;
		spec.collation_tag = p->collation_tag;
		spec.target_type = p->return_type;
	}
	else if (expr.type == yaap::ExpressionType::BOUND_SQL_VALUE)
	{
		const auto *sv = static_cast<const yaap::BoundSqlValueExpression *>(&expr);
		spec.kind = yaap::core::RuntimeParamSourceKind::SQL_VALUE_FUNC;
		spec.param_id_or_op = sv->op_tag;
		spec.host_type_tag = sv->type_tag;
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
			existing.host_type_tag == spec.host_type_tag &&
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

	shm_toc *toc = shm_toc_attach(pg_yaap::pipeline::PIPELINE_DSM_MAGIC, dsm_segment_address(state->runtime_dsm));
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
				spec.host_type_tag,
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
				spec.host_type_tag,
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


}  // namespace pg_yaap::compiler_detail
