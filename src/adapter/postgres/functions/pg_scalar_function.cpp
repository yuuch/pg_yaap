extern "C" {
#include "postgres.h"
#include "catalog/pg_proc.h"
#include "fmgr.h"
#include "utils/elog.h"
#include "utils/memutils.h"

extern bool pg_yaap_trace_hooks;
}

#include "adapter/postgres/catalog/pg_stats_provider.hpp"
#include "adapter/postgres/functions/pg_scalar_function.hpp"
#include "adapter/postgres/host_adapter_init.h"
#include "adapter/postgres/types/pg_edge_codec.hpp"
#include "expression/expr_executor.hpp"
#include "optimizer/trace_logger.hpp"

#include <cstddef>
#include <cstdio>
#include <cstring>

namespace yaap::adapter::postgres {

using yaap::core::BatchVectorBank;
using yaap::core::CoreErrorCode;
using yaap::core::CoreEvalError;
using yaap::core::EvalBatch;
using yaap::core::EvalBatchArena;
using yaap::core::EvalCtx;
using yaap::core::EvalStringRef;
using yaap::core::ExprProgram;
using yaap::core::FunctionProperties;
using yaap::core::FunctionSignature;
using yaap::core::HostScalarFunction;
using yaap::core::NumericWideInt;
using yaap::core::SerializedExprStep;
using yaap::core::StepOperand;
using yaap::core::kSigMaxInlineArgs;

namespace {

inline bool
CanUsePgFuncConstFastPath(const EvalCtx &ctx,
						  const EvalBatch &batch,
						  const EvalBatchArena &arena,
						  const SerializedExprStep &step,
						  const ExprProgram &program,
						  const PgFuncBindingPayload &payload) noexcept
{
	if (ctx.active_rows_override != nullptr || batch.physical_count == 0)
		return false;
	if (payload.provolatile != PROVOLATILE_IMMUTABLE)
		return false;
	for (uint8_t a = 0; a < step.n_args; ++a)
	{
		if (!arena.IsConstant(program.GetArg(step, a).slot))
			return false;
	}
	return true;
}

inline bool
CanUseUnaryDictPeeling(const EvalCtx &ctx,
					   const EvalBatch &batch,
					   const EvalBatchArena &arena,
					   const SerializedExprStep &step,
					   const ExprProgram &program,
					   const PgFuncBindingPayload &payload) noexcept
{
	if (ctx.active_rows_override != nullptr || batch.has_selection)
		return false;
	if (step.n_args != 1 || payload.provolatile != PROVOLATILE_IMMUTABLE)
		return false;
	const StepOperand &op = program.GetArg(step, 0);
	return !arena.IsConstant(op.slot) && arena.HasDictionary(op.slot, op.bank);
}

inline void
CopyDecodedOutRow(EvalBatchArena &arena,
				  const StepOperand &dst,
				  uint16_t src_row,
				  uint16_t dst_row)
{
	uint8_t *nulls = arena.EnsureNullsSlot(dst.slot);
	if (nulls[src_row] != 0)
	{
		nulls[dst_row] = 1;
		return;
	}
	nulls[dst_row] = 0;
	switch (dst.bank)
	{
		case BatchVectorBank::INT32:
		{
			int32_t *col = arena.EnsureInt32Slot(dst.slot);
			col[dst_row] = col[src_row];
			break;
		}
		case BatchVectorBank::INT64:
			if (arena.HasWide128(dst.slot))
			{
				arena.SetWide128(dst.slot, dst_row, arena.GetWide128(dst.slot, src_row));
			}
			else
			{
				int64_t *col = arena.EnsureInt64Slot(dst.slot);
				col[dst_row] = col[src_row];
			}
			break;
		case BatchVectorBank::DOUBLE:
		{
			double *col = arena.EnsureDoubleSlot(dst.slot);
			col[dst_row] = col[src_row];
			break;
		}
		case BatchVectorBank::STRING:
		{
			EvalStringRef *col = arena.EnsureStringSlot(dst.slot);
			col[dst_row] = col[src_row];
			break;
		}
	}
}

void
HostTraceLog(const char *msg)
{
	if (pg_yaap_trace_hooks && msg != nullptr)
		elog(LOG, "%s", msg);
}

bool
HostTraceEnabled()
{
	return pg_yaap_trace_hooks;
}

}  // namespace

PgScalarFunction::PgScalarFunction(PgFuncBindingPayload payload,
								   const FunctionProperties &properties,
								   MemoryContext bind_mcxt)
	: HostScalarFunction(properties),
	  payload_(payload)
{
	MemoryContext target_mcxt = (bind_mcxt != nullptr) ? bind_mcxt : CurrentMemoryContext;
	Oid fn_oid = static_cast<Oid>(payload_.func_oid);
	FmgrInfo *volatile flinfo_ptr = &flinfo_;
	volatile bool pg_err = false;
	int err_sqlstate = 0;
	char err_msg[512];
	err_msg[0] = '\0';

	PG_TRY();
	{
		fmgr_info_cxt(fn_oid, flinfo_ptr, target_mcxt);
	}
	PG_CATCH();
	{
		pg_err = true;
		ErrorData *edata = CopyErrorData();
		FlushErrorState();
		err_sqlstate = edata->sqlerrcode;
		std::snprintf(err_msg, sizeof(err_msg), "%s",
					  (edata->message != nullptr) ? edata->message : "PostgreSQL function lookup failed");
		FreeErrorData(edata);
	}
	PG_END_TRY();

	if (pg_err)
		throw CoreEvalError(CoreErrorCode::INTERNAL, err_msg, err_sqlstate);
}

void
PgScalarFunction::Execute(EvalCtx &ctx,
						  EvalBatch &batch,
						  const SerializedExprStep &step,
						  const ExprProgram &program) const
{
	EvalBatchArena *arena = batch.arena;
	if (arena == nullptr)
		throw CoreEvalError(CoreErrorCode::INTERNAL, "PgScalarFunction missing EvalBatchArena");
	if (step.n_args != payload_.n_args || step.n_args > kSigMaxInlineArgs)
		throw CoreEvalError(CoreErrorCode::INTERNAL, "PgScalarFunction argument count mismatch");

	MemoryContext scratch_mcxt = static_cast<MemoryContext>(ctx.host_scratch_context);
	if (scratch_mcxt == nullptr)
		scratch_mcxt = CurrentMemoryContext;

	alignas(std::max_align_t) uint8_t fcinfo_buf[SizeForFunctionCallInfo(kSigMaxInlineArgs)];
	std::memset(fcinfo_buf, 0, SizeForFunctionCallInfo(step.n_args));
	FunctionCallInfo fcinfo = reinterpret_cast<FunctionCallInfo>(fcinfo_buf);
	InitFunctionCallInfoData(*fcinfo,
							 const_cast<FmgrInfo *>(&flinfo_),
							 step.n_args,
							 static_cast<Oid>(payload_.input_collid),
							 nullptr,
							 nullptr);

	/* 1. Constant fast-path for immutable functions with constant inputs */
	if (CanUsePgFuncConstFastPath(ctx, batch, *arena, step, program, payload_))
	{
		bool any_null = false;
		for (uint8_t a = 0; a < step.n_args; ++a)
		{
			const StepOperand &op = program.GetArg(step, a);
			const bool is_null = arena->ConstantIsNull(op.slot);
			fcinfo->args[a].isnull = is_null;
			if (is_null)
				any_null = true;
		}
		if (payload_.fn_strict && any_null)
		{
			PgEdgeCodec::DecodeDatumToEvalConst(payload_.return_codec, (Datum) 0, true, *arena, step.out);
			return;
		}

		MemoryContext old_mcxt = MemoryContextSwitchTo(scratch_mcxt);
		volatile bool pg_err = false;
		volatile bool cpp_err = false;
		volatile uint8_t cpp_err_code = static_cast<uint8_t>(CoreErrorCode::INTERNAL);
		volatile int err_sqlstate = 0;
		char err_msg[512];
		err_msg[0] = '\0';
		PG_TRY();
		{
			try
			{
				for (uint8_t a = 0; a < step.n_args; ++a)
				{
					if (!fcinfo->args[a].isnull)
					{
						const StepOperand &op = program.GetArg(step, a);
						fcinfo->args[a].value =
							PgEdgeCodec::EncodeDatumFromEvalRow(payload_.arg_codecs[a], batch, op, 0);
					}
					else
					{
						fcinfo->args[a].value = (Datum) 0;
					}
				}
				fcinfo->isnull = false;
				Datum res = FunctionCallInvoke(fcinfo);
				PgEdgeCodec::DecodeDatumToEvalConst(
					payload_.return_codec, res, fcinfo->isnull, *arena, step.out);
				MemoryContextSwitchTo(old_mcxt);
				MemoryContextReset(scratch_mcxt);
			}
			catch (const CoreEvalError &e)
			{
				MemoryContextSwitchTo(old_mcxt);
				MemoryContextReset(scratch_mcxt);
				cpp_err = true;
				cpp_err_code = static_cast<uint8_t>(e.code());
				err_sqlstate = e.host_sqlstate();
				std::snprintf(err_msg, sizeof(err_msg), "%s",
							  (e.what() != nullptr) ? e.what() : "PostgreSQL function evaluation failed");
			}
			catch (const std::exception &e)
			{
				MemoryContextSwitchTo(old_mcxt);
				MemoryContextReset(scratch_mcxt);
				cpp_err = true;
				cpp_err_code = static_cast<uint8_t>(CoreErrorCode::INTERNAL);
				err_sqlstate = 0;
				std::snprintf(err_msg, sizeof(err_msg), "%s",
							  (e.what() != nullptr) ? e.what() : "PostgreSQL function evaluation exception");
			}
		}
		PG_CATCH();
		{
			MemoryContextSwitchTo(old_mcxt);
			pg_err = true;
			ErrorData *edata = CopyErrorData();
			FlushErrorState();
			MemoryContextReset(scratch_mcxt);
			err_sqlstate = edata->sqlerrcode;
			std::snprintf(err_msg, sizeof(err_msg), "%s",
						  (edata->message != nullptr) ? edata->message : "PostgreSQL function evaluation failed");
			FreeErrorData(edata);
		}
		PG_END_TRY();
		if (pg_err)
			throw CoreEvalError(CoreErrorCode::INTERNAL, err_msg, err_sqlstate);
		if (cpp_err)
			throw CoreEvalError(static_cast<CoreErrorCode>(cpp_err_code), err_msg, err_sqlstate);
		return;
	}

	arena->ClearConstant(step.out.slot);
	if (step.out.bank == BatchVectorBank::INT64)
		arena->ClearWide128(step.out.slot);

	/* 2. Unary dictionary peeling for immutable functions */
	if (CanUseUnaryDictPeeling(ctx, batch, *arena, step, program, payload_))
	{
		const StepOperand arg0 = program.GetArg(step, 0);
		const uint8_t src_slot = arena->DictionarySourceSlot(arg0.slot, arg0.bank);
		const uint16_t *sel = arena->DictionaryIndices(arg0.slot, arg0.bank);
		if (sel != nullptr && batch.physical_count <= 2048)
		{
			StepOperand src_op = arg0;
			src_op.slot = src_slot;
			const uint8_t *src_nulls = arena->EnsureNullsSlot(src_slot);
			uint8_t *dst_nulls = arena->EnsureNullsSlot(step.out.slot);
			const uint16_t count = batch.physical_count;
			uint8_t evaluated[2048];
			uint16_t first_out_row[2048];
			std::memset(evaluated, 0, sizeof(evaluated));

			MemoryContext old_mcxt = MemoryContextSwitchTo(scratch_mcxt);
			volatile bool pg_err = false;
			volatile bool cpp_err = false;
			volatile uint8_t cpp_err_code = static_cast<uint8_t>(CoreErrorCode::INTERNAL);
			volatile int err_sqlstate = 0;
			char err_msg[512];
			err_msg[0] = '\0';
			PG_TRY();
			{
				try
				{
					for (uint16_t row = 0; row < count; ++row)
					{
						const uint16_t d = sel[row];
						if (d < 2048 && evaluated[d] != 0)
						{
							CopyDecodedOutRow(*arena, step.out, first_out_row[d], row);
							continue;
						}
						const bool arg_null = (src_nulls[d] != 0);
						if (payload_.fn_strict && arg_null)
						{
							dst_nulls[row] = 1;
						}
						else
						{
							fcinfo->args[0].isnull = arg_null;
							fcinfo->args[0].value = arg_null
								? (Datum) 0
								: PgEdgeCodec::EncodeDatumFromEvalRow(payload_.arg_codecs[0], batch, src_op, d);
							fcinfo->isnull = false;
							Datum res = FunctionCallInvoke(fcinfo);
							PgEdgeCodec::DecodeDatumToEvalSlot(
								payload_.return_codec, res, fcinfo->isnull, *arena, step.out, row);
						}
						if (d < 2048)
						{
							evaluated[d] = 1;
							first_out_row[d] = row;
						}
					}
					MemoryContextSwitchTo(old_mcxt);
					MemoryContextReset(scratch_mcxt);
				}
				catch (const CoreEvalError &e)
				{
					MemoryContextSwitchTo(old_mcxt);
					MemoryContextReset(scratch_mcxt);
					cpp_err = true;
					cpp_err_code = static_cast<uint8_t>(e.code());
					err_sqlstate = e.host_sqlstate();
					std::snprintf(err_msg, sizeof(err_msg), "%s",
								  (e.what() != nullptr) ? e.what() : "PostgreSQL function evaluation failed");
				}
				catch (const std::exception &e)
				{
					MemoryContextSwitchTo(old_mcxt);
					MemoryContextReset(scratch_mcxt);
					cpp_err = true;
					cpp_err_code = static_cast<uint8_t>(CoreErrorCode::INTERNAL);
					err_sqlstate = 0;
					std::snprintf(err_msg, sizeof(err_msg), "%s",
								  (e.what() != nullptr) ? e.what() : "PostgreSQL function evaluation exception");
				}
			}
			PG_CATCH();
			{
				MemoryContextSwitchTo(old_mcxt);
				pg_err = true;
				ErrorData *edata = CopyErrorData();
				FlushErrorState();
				MemoryContextReset(scratch_mcxt);
				err_sqlstate = edata->sqlerrcode;
				std::snprintf(err_msg, sizeof(err_msg), "%s",
							  (edata->message != nullptr) ? edata->message : "PostgreSQL function evaluation failed");
				FreeErrorData(edata);
			}
			PG_END_TRY();
			if (pg_err)
				throw CoreEvalError(CoreErrorCode::INTERNAL, err_msg, err_sqlstate);
			if (cpp_err)
				throw CoreEvalError(static_cast<CoreErrorCode>(cpp_err_code), err_msg, err_sqlstate);
			return;
		}
	}

	/* 3. General active-row batch loop (materialize any dict args first; POD locals in PG_TRY) */
	StepOperand arg_ops[kSigMaxInlineArgs]{};
	bool arg_const[kSigMaxInlineArgs]{};
	bool arg_const_null[kSigMaxInlineArgs]{};
	const uint8_t *arg_nulls[kSigMaxInlineArgs]{};

	for (uint8_t a = 0; a < step.n_args; ++a)
	{
		arg_ops[a] = program.GetArg(step, a);
		arg_const[a] = arena->IsConstant(arg_ops[a].slot);
		if (arg_const[a])
		{
			arg_const_null[a] = arena->ConstantIsNull(arg_ops[a].slot);
		}
		else
		{
			if (arena->HasDictionary(arg_ops[a].slot, arg_ops[a].bank))
				arena->MaterializeDictionary(arg_ops[a].slot, arg_ops[a].bank);
			arg_nulls[a] = arena->EnsureNullsSlot(arg_ops[a].slot);
		}
	}

	const uint16_t *active_rows = nullptr;
	uint16_t active_count = 0;
	if (ctx.active_rows_override != nullptr)
	{
		active_rows = ctx.active_rows_override;
		active_count = ctx.active_count_override;
	}
	else if (batch.has_selection)
	{
		active_rows = batch.sel_rows;
		active_count = batch.sel_count;
	}
	else
	{
		active_count = batch.physical_count;
	}

	if (active_count == 0)
		return;

	uint8_t *out_nulls = arena->EnsureNullsSlot(step.out.slot);
	MemoryContext old_mcxt = MemoryContextSwitchTo(scratch_mcxt);
	volatile bool pg_err = false;
	volatile bool cpp_err = false;
	volatile uint8_t cpp_err_code = static_cast<uint8_t>(CoreErrorCode::INTERNAL);
	volatile int err_sqlstate = 0;
	char err_msg[512];
	err_msg[0] = '\0';
	PG_TRY();
	{
		try
		{
			for (uint16_t i = 0; i < active_count; ++i)
			{
				const uint16_t row = (active_rows != nullptr) ? active_rows[i] : i;
				bool strict_null = false;
				for (uint8_t a = 0; a < step.n_args; ++a)
				{
					const bool is_null = arg_const[a] ? arg_const_null[a] : (arg_nulls[a][row] != 0);
					fcinfo->args[a].isnull = is_null;
					if (is_null)
					{
						fcinfo->args[a].value = (Datum) 0;
						if (payload_.fn_strict)
						{
							strict_null = true;
							break;
						}
					}
					else
					{
						fcinfo->args[a].value = PgEdgeCodec::EncodeDatumFromEvalRow(
							payload_.arg_codecs[a], batch, arg_ops[a], arg_const[a] ? 0 : row);
					}
				}
				if (strict_null)
				{
					out_nulls[row] = 1;
					continue;
				}
				fcinfo->isnull = false;
				Datum res = FunctionCallInvoke(fcinfo);
				PgEdgeCodec::DecodeDatumToEvalSlot(
					payload_.return_codec, res, fcinfo->isnull, *arena, step.out, row);
			}
			MemoryContextSwitchTo(old_mcxt);
			MemoryContextReset(scratch_mcxt);
		}
		catch (const CoreEvalError &e)
		{
			MemoryContextSwitchTo(old_mcxt);
			MemoryContextReset(scratch_mcxt);
			cpp_err = true;
			cpp_err_code = static_cast<uint8_t>(e.code());
			err_sqlstate = e.host_sqlstate();
			std::snprintf(err_msg, sizeof(err_msg), "%s",
						  (e.what() != nullptr) ? e.what() : "PostgreSQL function evaluation failed");
		}
		catch (const std::exception &e)
		{
			MemoryContextSwitchTo(old_mcxt);
			MemoryContextReset(scratch_mcxt);
			cpp_err = true;
			cpp_err_code = static_cast<uint8_t>(CoreErrorCode::INTERNAL);
			err_sqlstate = 0;
			std::snprintf(err_msg, sizeof(err_msg), "%s",
						  (e.what() != nullptr) ? e.what() : "PostgreSQL function evaluation exception");
		}
	}
	PG_CATCH();
	{
		MemoryContextSwitchTo(old_mcxt);
		pg_err = true;
		ErrorData *edata = CopyErrorData();
		FlushErrorState();
		MemoryContextReset(scratch_mcxt);
		err_sqlstate = edata->sqlerrcode;
		std::snprintf(err_msg, sizeof(err_msg), "%s",
					  (edata->message != nullptr) ? edata->message : "PostgreSQL function evaluation failed");
		FreeErrorData(edata);
	}
	PG_END_TRY();
	if (pg_err)
		throw CoreEvalError(CoreErrorCode::INTERNAL, err_msg, err_sqlstate);
	if (cpp_err)
		throw CoreEvalError(static_cast<CoreErrorCode>(cpp_err_code), err_msg, err_sqlstate);
}

std::unique_ptr<HostScalarFunction>
PgHostRuntimeBridge::RebindScalarFunction(const uint8_t *host_payload,
										  uint32_t host_payload_len,
										  const FunctionSignature &signature,
										  const FunctionProperties &properties,
										  void *bind_memory_ctx) const
{
	(void) signature;
	if (host_payload == nullptr || host_payload_len != sizeof(PgFuncBindingPayload))
		return nullptr;

	PgFuncBindingPayload payload{};
	std::memcpy(&payload, host_payload, sizeof(PgFuncBindingPayload));
	return std::make_unique<PgScalarFunction>(
		payload, properties, static_cast<MemoryContext>(bind_memory_ctx));
}

}  // namespace yaap::adapter::postgres

extern "C" void
pg_yaap_init_host_adapter(void)
{
	static const yaap::adapter::postgres::PgHostRuntimeBridge bridge;
	yaap::core::RegisterHostRuntimeBridge(&bridge);
	yaap::adapter::postgres::RegisterPgStatsProvider();
	yaap::SetOptimizerTraceLogger(
		yaap::adapter::postgres::HostTraceLog,
		yaap::adapter::postgres::HostTraceEnabled);
}
