#include "runtime_param_publisher.hpp"

extern "C" {
#include "postgres.h"
#include "executor/executor.h"
#include "nodes/primnodes.h"
#include "storage/dsm.h"
#include "storage/shm_toc.h"
#include "utils/dsa.h"
#include "utils/elog.h"
#include "utils/memutils.h"
}

#include <cstring>
#include <string>
#include <vector>

#include "common/exec_runtime_config.hpp"
#include "common/memory.hpp"
#include "expression/expression.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "runtime/dsm_control.hpp"
#include "types/decimal.hpp"

namespace pg_yaap {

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
	{
		prm = &params->params[static_cast<size_t>(param_id - 1)];
	}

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
	{
		yaap::postgres::InvokePgKernelCall([&]() {
			elog(LOG, "pg_yaap: failed to convert runtime param $%u: %s", param_id, err.c_str());
		});
	}
	return ok;
}

}  // namespace

bool
EvalOptimizerRuntimeExpr(QueryDesc *queryDesc,
                         const yaap::core::TypeRegistry &reg,
                         const yaap::Expression &expr,
                         yaap::core::Value &out_val)
{
	if (expr.type == yaap::ExpressionType::BOUND_SQL_VALUE)
	{
		const auto *sv = static_cast<const yaap::BoundSqlValueExpression *>(&expr);
		return EvalSqlValueFunctionSpec(
			sv->op_tag, sv->type_tag, sv->typmod, sv->return_type, reg, out_val);
	}
	if (expr.type == yaap::ExpressionType::BOUND_PARAM)
	{
		const auto *p = static_cast<const yaap::BoundParamExpression *>(&expr);
		if (!p->IsExtern())
			return false;
		return EvalBoundParamSpec(
			p->param_id, p->type_tag, p->typmod, p->collation_tag, p->return_type,
			queryDesc != nullptr ? queryDesc->params : nullptr,
			reg, out_val);
	}
	return false;
}

bool
BindAndPublishRuntimeParams(QueryDesc *queryDesc,
                            PgYaapQueryState *state,
                            const yaap::core::TypeRegistry &reg,
                            const std::vector<yaap::core::RuntimeParamSpec> &specs)
{
	if (state == nullptr || state->runtime_dsa == nullptr || state->runtime_dsm == nullptr)
		return specs.empty();

	shm_toc *toc = shm_toc_attach(
		pg_yaap::pipeline::PIPELINE_DSM_MAGIC, dsm_segment_address(state->runtime_dsm));
	if (toc == nullptr)
		return specs.empty();
	auto *control = static_cast<pipeline::PipelineSharedControl *>(
		shm_toc_lookup(toc, pipeline::PIPELINE_DSM_KEY_CONTROL, true));
	if (control == nullptr)
		return specs.empty();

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

	PgVector<yaap::core::RuntimeParamEntry> entries(specs.size());
	PgVector<char> str_blob;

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
					const yaap::core::NumericWideInt w = val.GetInt128();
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
						v = static_cast<int64_t>(yaap::core::WideIntLow64(w));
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
				yaap::core::NumericWideInt w{};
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
					ent.val.i128 = yaap::core::WideIntFromInt64(val.GetInt64());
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
					str_blob.insert(str_blob.end(), bytes.data(), bytes.data() + bytes.size());
				break;
			}
			default:
				return false;
		}
		entries[i] = ent;
	}

	const dsa_pointer entries_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(state->runtime_dsa,
		                     sizeof(yaap::core::RuntimeParamEntry) * entries.size());
	});
	if (!DsaPointerIsValid(entries_dp))
		return false;
	std::memcpy(
		dsa_get_address(state->runtime_dsa, entries_dp),
		entries.data(),
		sizeof(yaap::core::RuntimeParamEntry) * entries.size());

	dsa_pointer str_dp = InvalidDsaPointer;
	if (!str_blob.empty())
	{
		str_dp = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(state->runtime_dsa, str_blob.size());
		});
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

}  // namespace pg_yaap
