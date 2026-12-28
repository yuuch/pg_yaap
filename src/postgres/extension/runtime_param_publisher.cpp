#include "runtime_param_publisher.hpp"

extern "C" {
#include "postgres.h"
#include "executor/executor.h"
#include "nodes/primnodes.h"
#include "utils/elog.h"
#include "utils/memutils.h"
}

#include <string>
#include <vector>

#include "common/exec_runtime_config.hpp"
#include "expression/expression.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "runtime/plan_publication.hpp"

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
			EState *es = estate_;
			MemoryContext old = old_mcxt_;
			estate_ = nullptr;
			yaap::postgres::InvokePgCleanupNoThrow([es, old]() {
				MemoryContextSwitchTo(old);
				FreeExecutorState(es);
			});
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

	if (specs.empty())
		return pipeline::PublishEvaluatedRuntimeParams(state, nullptr, nullptr, 0);

	std::vector<yaap::core::Value> values(specs.size());
	for (size_t i = 0; i < specs.size(); ++i)
	{
		const auto &spec = specs[i];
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
				values[i]);
		}
		else if (spec.kind == yaap::core::RuntimeParamSourceKind::SQL_VALUE_FUNC)
		{
			eval_ok = EvalSqlValueFunctionSpec(
				spec.param_id_or_op,
				spec.host_type_tag,
				spec.typmod,
				spec.target_type,
				reg,
				values[i]);
		}
		if (!eval_ok)
		{
			(void) pipeline::PublishEvaluatedRuntimeParams(state, nullptr, nullptr, 0);
			return false;
		}
	}

	return pipeline::PublishEvaluatedRuntimeParams(
		state, specs.data(), values.data(), specs.size());
}

}  // namespace pg_yaap
