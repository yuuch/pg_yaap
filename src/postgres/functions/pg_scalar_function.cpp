extern "C" {
#include "postgres.h"
#include "access/tupmacs.h"
#include "catalog/pg_proc.h"
#include "catalog/pg_type.h"
#include "fmgr.h"
#include "miscadmin.h"
#include "nodes/pg_list.h"
#include "nodes/primnodes.h"
#include "utils/acl.h"
#include "utils/elog.h"
#include "utils/errcodes.h"
#include "utils/memutils.h"
#include "utils/resowner.h"
}

#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/compat/pg_yaap_guc.h"

#include "postgres/functions/pg_scalar_function.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "expression/expr_executor.hpp"

extern "C" {
#include "utils/array.h"
#include "utils/lsyscache.h"
}

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>

namespace yaap::postgres {

using yaap::core::CanonicalBankType;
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
using yaap::core::PhysicalType;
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
	if (batch.has_selection && batch.sel_count == 0)
		return false;
	/* Both IMMUTABLE and STABLE functions are invariant across rows of a
	 * single statement/chunk when given constant inputs. */
	if (payload.provolatile != PROVOLATILE_IMMUTABLE &&
		payload.provolatile != PROVOLATILE_STABLE)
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
	if (step.n_args != 1 ||
		(payload.provolatile != PROVOLATILE_IMMUTABLE &&
		 payload.provolatile != PROVOLATILE_STABLE))
		return false;
	const StepOperand &op = program.GetArg(step, 0);
	return !arena.IsConstant(op.slot) && arena.HasDictionary(op.slot) && op.slot != step.out.slot;
}

inline void
CopyDecodedOutRow(EvalBatchArena &arena,
				  const StepOperand &dst,
				  uint16_t src_row,
				  uint16_t dst_row)
{
	auto *validity = arena.EnsureValiditySlot(dst.slot);
	if (validity->row_is_null(src_row))
	{
		validity->set_null(dst_row);
		return;
	}
	validity->set_valid(dst_row);
	switch (dst.BankType())
	{
		case PhysicalType::INT8:
		{
			uint8_t *col = arena.EnsureUInt8Slot(dst.slot);
			col[dst_row] = col[src_row];
			break;
		}
		case PhysicalType::INT16:
		{
			int16_t *col = arena.EnsureInt16Slot(dst.slot);
			col[dst_row] = col[src_row];
			break;
		}
		case PhysicalType::INT32:
		{
			int32_t *col = arena.EnsureInt32Slot(dst.slot);
			col[dst_row] = col[src_row];
			break;
		}
		case PhysicalType::UINT32:
		{
			uint32_t *col = arena.EnsureUInt32Slot(dst.slot);
			col[dst_row] = col[src_row];
			break;
		}
		case PhysicalType::INT64:
		{
			int64_t *col = arena.EnsureInt64Slot(dst.slot);
			col[dst_row] = col[src_row];
			break;
		}
		case PhysicalType::INT128:
		{
			NumericWideInt *col = arena.EnsureInt128Slot(dst.slot);
			col[dst_row] = col[src_row];
			break;
		}
		case PhysicalType::FLOAT32:
		{
			float *col = arena.EnsureFloat32Slot(dst.slot);
			col[dst_row] = col[src_row];
			break;
		}
		case PhysicalType::FLOAT64:
		{
			double *col = arena.EnsureDoubleSlot(dst.slot);
			col[dst_row] = col[src_row];
			break;
		}
		case PhysicalType::STRING:
		default:
		{
			EvalStringRef *col = arena.EnsureStringSlot(dst.slot);
			col[dst_row] = col[src_row];
			break;
		}
	}
}

static inline void
CleanupEvalMemoryContext(MemoryContext old_mcxt,
						 MemoryContext eval_mcxt,
						 bool owns_temp_mcxt,
						 int saved_scratch_depth) noexcept
{
	TransientScratchContextDepth() = saved_scratch_depth;
	MemoryContextSwitchTo(old_mcxt);
	if (owns_temp_mcxt)
		MemoryContextDelete(eval_mcxt);
	else
		MemoryContextReset(eval_mcxt);
}

template <typename BodyFn>
inline void
InvokePgWithGuard(void *host_scratch_context, BodyFn &&body)
{
	bool owns_temp_mcxt_raw = false;
	MemoryContext eval_mcxt_raw = static_cast<MemoryContext>(host_scratch_context);
	if (eval_mcxt_raw == nullptr)
	{
		eval_mcxt_raw = AllocSetContextCreate(
			CurrentMemoryContext,
			"YAAP PgScalarFunction temp scratch",
			ALLOCSET_SMALL_SIZES);
		owns_temp_mcxt_raw = true;
	}

	MemoryContext volatile eval_mcxt = eval_mcxt_raw;
	const volatile bool owns_temp_mcxt = owns_temp_mcxt_raw;
	const volatile int saved_scratch_depth = TransientScratchContextDepth();
	++TransientScratchContextDepth();
	MemoryContext volatile old_mcxt = MemoryContextSwitchTo(eval_mcxt);
	ErrorData *volatile captured_edata = nullptr;
	std::exception_ptr cpp_exc;

	PG_TRY();
	{
		try
		{
			body(eval_mcxt);
			CleanupEvalMemoryContext(old_mcxt, eval_mcxt, owns_temp_mcxt, saved_scratch_depth);
		}
		catch (...)
		{
			CleanupEvalMemoryContext(old_mcxt, eval_mcxt, owns_temp_mcxt, saved_scratch_depth);
			cpp_exc = std::current_exception();
		}
	}
	PG_CATCH();
	{
		captured_edata = CaptureErrorDataInOwnContext();
		FlushErrorState();
		TransientScratchContextDepth() = saved_scratch_depth;
		MemoryContextSwitchTo(old_mcxt);
		if (owns_temp_mcxt)
			MemoryContextDelete(eval_mcxt);
		else
			MemoryContextReset(eval_mcxt);
	}
	PG_END_TRY();

	if (captured_edata != nullptr)
		throw PgKernelErrorException(captured_edata);
	if (cpp_exc)
		std::rethrow_exception(cpp_exc);
}

inline void
ResolveActiveRows(const EvalCtx &ctx,
				  const EvalBatch &batch,
				  const uint16_t *&active_rows,
				  uint16_t &active_count) noexcept
{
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
		active_rows = nullptr;
		active_count = batch.physical_count;
	}
}

inline void
PrepareStepOperands(EvalBatchArena &arena,
					const ExprProgram &program,
					const SerializedExprStep &step,
					uint8_t n_args,
					StepOperand *arg_ops,
					bool *arg_const,
					bool *arg_const_null,
					const ::yaap::core::EvalValidityMask **arg_validity)
{
	for (uint8_t a = 0; a < n_args; ++a)
	{
		arg_ops[a] = program.GetArg(step, a);
		arg_const[a] = arena.IsConstant(arg_ops[a].slot);
		if (arg_const[a])
		{
			arg_const_null[a] = arena.ConstantIsNull(arg_ops[a].slot);
			arg_validity[a] = nullptr;
		}
		else
		{
			arg_const_null[a] = false;
			if (arena.HasDictionary(arg_ops[a].slot))
				arena.MaterializeDictionary(arg_ops[a].slot);
			arg_validity[a] = arena.TryValiditySlot(arg_ops[a].slot);
		}
	}
}

void
AttachBinaryFuncExpr(FmgrInfo *flinfo_ptr,
					 MemoryContext target_mcxt,
					 Oid fn_oid,
					 Oid ret_type_oid,
					 uint32_t input_collid,
					 Oid arg0_type_oid,
					 int32_t arg0_typmod,
					 Oid arg1_type_oid,
					 int32_t arg1_typmod)
{
	MemoryContext old_mcxt = MemoryContextSwitchTo(target_mcxt);
	FuncExpr *fexpr = makeNode(FuncExpr);
	fexpr->funcid = fn_oid;
	fexpr->funcresulttype = ret_type_oid;
	fexpr->funcretset = false;
	fexpr->funcvariadic = false;
	fexpr->funcformat = COERCE_EXPLICIT_CALL;
	fexpr->funccollid = InvalidOid;
	fexpr->inputcollid = static_cast<Oid>(input_collid);
	fexpr->args = NIL;
	fexpr->location = -1;
	const Oid ptypes[2] = {arg0_type_oid, arg1_type_oid};
	const int32_t pmods[2] = {arg0_typmod, arg1_typmod};
	for (int a = 0; a < 2; ++a)
	{
		Param *p = makeNode(Param);
		p->paramkind = PARAM_EXTERN;
		p->paramid = a + 1;
		p->paramtype = ptypes[a];
		p->paramtypmod = pmods[a];
		p->paramcollid = static_cast<Oid>(input_collid);
		p->location = -1;
		fexpr->args = lappend(fexpr->args, p);
	}
	flinfo_ptr->fn_expr = reinterpret_cast<Node *>(fexpr);
	MemoryContextSwitchTo(old_mcxt);
}

}  // namespace

PgScalarFunction::PgScalarFunction(PgFuncBindingPayload payload,
								   const FunctionProperties &properties,
								   MemoryContext bind_mcxt)
	: HostScalarFunction(properties),
	  payload_(payload)
{
	MemoryContext volatile target_mcxt = (bind_mcxt != nullptr) ? bind_mcxt : CurrentMemoryContext;
	Oid fn_oid = static_cast<Oid>(payload_.func_oid);
	FmgrInfo *volatile flinfo_ptr = &flinfo_;
	ErrorData *volatile captured_edata = nullptr;

	MemoryContext volatile old_mcxt = CurrentMemoryContext;
	PG_TRY();
	{
		if (payload_.skip_acl_check == 0)
		{
			AclResult aclresult = PG_YAAP_PROC_ACLCHECK(fn_oid, GetUserId(), ACL_EXECUTE);
			if (aclresult != ACLCHECK_OK)
				aclcheck_error(aclresult, OBJECT_FUNCTION, get_func_name(fn_oid));
		}
		fmgr_info_cxt(fn_oid, flinfo_ptr, target_mcxt);
		if (OidIsValid(static_cast<Oid>(payload_.return_codec.host_type_tag)))
		{
			MemoryContextSwitchTo(target_mcxt);
			FuncExpr *fexpr = makeNode(FuncExpr);
			fexpr->funcid = fn_oid;
			fexpr->funcresulttype = static_cast<Oid>(payload_.return_codec.host_type_tag);
			fexpr->funcretset = false;
			fexpr->funcvariadic = (payload_.fn_variadic != 0);
			fexpr->funcformat = COERCE_EXPLICIT_CALL;
			fexpr->funccollid = InvalidOid;
			fexpr->inputcollid = static_cast<Oid>(payload_.input_collid);
			fexpr->args = NIL;
			fexpr->location = -1;
			for (uint8_t a = 0; a < payload_.n_args; ++a)
			{
				Param *p = makeNode(Param);
				p->paramkind = PARAM_EXTERN;
				p->paramid = static_cast<int>(a + 1);
				p->paramtype = static_cast<Oid>(payload_.arg_codecs[a].host_type_tag);
				p->paramtypmod = payload_.arg_codecs[a].host_type_mod;
				p->paramcollid = static_cast<Oid>(payload_.input_collid);
				p->location = -1;
				fexpr->args = lappend(fexpr->args, p);
			}
			flinfo_ptr->fn_expr = reinterpret_cast<Node *>(fexpr);
			MemoryContextSwitchTo(old_mcxt);
		}
	}
	PG_CATCH();
	{
		captured_edata = CaptureErrorDataInOwnContext();
		FlushErrorState();
		MemoryContextSwitchTo(old_mcxt);
	}
	PG_END_TRY();

	if (captured_edata != nullptr)
		throw PgKernelErrorException(captured_edata);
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
	/* A DECIMAL result vector holds no special NUMERIC value unless a decoded
	 * row turns out to be one (PgEdgeCodec::DecodeDatumToEvalSlot marks it). */
	if (step.out.type.id == yaap::core::LogicalTypeId::DECIMAL)
		arena->SetDecimalMayHaveSpecial(step.out.slot, false);

	alignas(std::max_align_t) uint8_t fcinfo_buf[SizeForFunctionCallInfo(kSigMaxInlineArgs)];
	std::memset(fcinfo_buf, 0, SizeForFunctionCallInfo(step.n_args));
	FunctionCallInfo fcinfo = reinterpret_cast<FunctionCallInfo>(fcinfo_buf);
	InitFunctionCallInfoData(*fcinfo,
							 const_cast<FmgrInfo *>(&flinfo_),
							 step.n_args,
							 static_cast<Oid>(payload_.input_collid),
							 nullptr,
							 nullptr);

	/* 1. Constant fast-path for immutable/stable functions with constant inputs */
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

		InvokePgWithGuard(ctx.host_scratch_context, [&](MemoryContext) {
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
		});
		return;
	}

	arena->ClearConstant(step.out.slot);
	arena->Col(step.out.slot).EnsureWritableFlatBytes(
		step.out.BankType(),
		ctx.partial_selection ? batch.physical_count : 0,
		false);

	/* 2. Unary dictionary peeling for immutable functions */
	if (CanUseUnaryDictPeeling(ctx, batch, *arena, step, program, payload_))
	{
		const StepOperand arg0 = program.GetArg(step, 0);
		const uint16_t src_slot = arena->DictionarySourceSlot(arg0.slot);
		const uint16_t *sel = arena->DictionaryIndices(arg0.slot);
		if (sel != nullptr && batch.physical_count <= 2048)
		{
			StepOperand src_op = arg0;
			src_op.slot = src_slot;
			const auto *src_validity = arena->TryValiditySlot(src_slot);
			auto *dst_validity = arena->EnsureValiditySlot(step.out.slot);
			const uint16_t count = batch.physical_count;
			uint8_t evaluated[2048];
			uint16_t first_out_row[2048];
			std::memset(evaluated, 0, sizeof(evaluated));

			InvokePgWithGuard(ctx.host_scratch_context, [&](MemoryContext eval_mcxt) {
				uint16_t eval_iter = 0;
				for (uint16_t row = 0; row < count; ++row)
				{
					const uint16_t d = sel[row];
					if (d < 2048 && evaluated[d] != 0)
					{
						CopyDecodedOutRow(*arena, step.out, first_out_row[d], row);
						continue;
					}
					const bool arg_null = (src_validity != nullptr && src_validity->row_is_null(d));
					if (payload_.fn_strict && arg_null)
					{
						dst_validity->set_null(row);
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
						if (((++eval_iter) & 127u) == 0u)
							MemoryContextReset(eval_mcxt);
					}
					if (d < 2048)
					{
						evaluated[d] = 1;
						first_out_row[d] = row;
					}
				}
			});
			return;
		}
	}

	/* 3. General active-row batch loop (materialize any dict args first; POD locals in PG_TRY) */
	StepOperand arg_ops[kSigMaxInlineArgs]{};
	bool arg_const[kSigMaxInlineArgs]{};
	bool arg_const_null[kSigMaxInlineArgs]{};
	const ::yaap::core::EvalValidityMask *arg_validity[kSigMaxInlineArgs]{};
	PrepareStepOperands(*arena, program, step, step.n_args,
						arg_ops, arg_const, arg_const_null, arg_validity);

	const uint16_t *active_rows = nullptr;
	uint16_t active_count = 0;
	ResolveActiveRows(ctx, batch, active_rows, active_count);

	if (active_count == 0)
		return;

	auto *out_validity = arena->EnsureValiditySlot(step.out.slot);
	InvokePgWithGuard(ctx.host_scratch_context, [&](MemoryContext eval_mcxt) {
		for (uint16_t i = 0; i < active_count; ++i)
		{
			if ((i & 127u) == 0u && i > 0u)
				MemoryContextReset(eval_mcxt);
			const uint16_t row = (active_rows != nullptr) ? active_rows[i] : i;
			bool strict_null = false;
			for (uint8_t a = 0; a < step.n_args; ++a)
			{
				const bool is_null = arg_const[a]
					? arg_const_null[a]
					: (arg_validity[a] != nullptr && arg_validity[a]->row_is_null(row));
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
				out_validity->set_null(row);
				continue;
			}
			fcinfo->isnull = false;
			Datum res = FunctionCallInvoke(fcinfo);
			PgEdgeCodec::DecodeDatumToEvalSlot(
				payload_.return_codec, res, fcinfo->isnull, *arena, step.out, row);
		}
	});
}

PgArrayConstructFunction::PgArrayConstructFunction(PgArrayConstructPayloadHeader header,
												   yaap::core::CoreHostVector<PgColumnCodecSpec> arg_codecs,
												   const FunctionProperties &properties)
	: HostScalarFunction(properties),
	  header_(header),
	  arg_codecs_(std::move(arg_codecs))
{
}

void
PgArrayConstructFunction::Execute(EvalCtx &ctx,
								  EvalBatch &batch,
								  const SerializedExprStep &step,
								  const ExprProgram &program) const
{
	EvalBatchArena *arena = batch.arena;
	if (arena == nullptr || step.n_args != header_.n_elems ||
		arg_codecs_.size() != header_.n_elems)
		throw CoreEvalError(CoreErrorCode::INTERNAL, "PgArrayConstructFunction arity mismatch");

	const uint16_t *active_rows = nullptr;
	uint16_t active_count = 0;
	ResolveActiveRows(ctx, batch, active_rows, active_count);
	if (active_count == 0)
		return;

	const uint16_t n_elems = header_.n_elems;
	yaap::core::CoreHostVector<StepOperand> arg_ops(n_elems);
	yaap::core::CoreHostVector<uint8_t> arg_const(n_elems, 0);
	yaap::core::CoreHostVector<uint8_t> arg_const_null(n_elems, 0);
	yaap::core::CoreHostVector<const ::yaap::core::EvalValidityMask *> arg_validity(n_elems, nullptr);
	bool all_const = (ctx.active_rows_override == nullptr);
	for (uint16_t a = 0; a < n_elems; ++a)
	{
		arg_ops[a] = program.GetArg(step, static_cast<uint8_t>(a));
		arg_const[a] = arena->IsConstant(arg_ops[a].slot) ? 1u : 0u;
		if (arg_const[a] != 0)
		{
			arg_const_null[a] = arena->ConstantIsNull(arg_ops[a].slot) ? 1u : 0u;
		}
		else
		{
			all_const = false;
			if (arena->HasDictionary(arg_ops[a].slot))
				arena->MaterializeDictionary(arg_ops[a].slot);
			arg_validity[a] = arena->TryValiditySlot(arg_ops[a].slot);
		}
	}

	yaap::core::CoreHostVector<Datum> datums(std::max<uint16_t>(1, n_elems));
	auto *nulls_raw = static_cast<bool *>(
		yaap::core::GetDefaultChunkAllocatorOps()->alloc_aligned(
			yaap::core::GetDefaultChunkAllocatorOps()->capture_context(),
			sizeof(bool) * std::max<uint16_t>(1, n_elems),
			alignof(bool),
			true));
	struct ScopedChunkBoolBuf {
		bool *ptr = nullptr;
		~ScopedChunkBoolBuf() noexcept {
			if (ptr != nullptr)
				yaap::core::GetDefaultChunkAllocatorOps()->free_ptr(nullptr, ptr);
		}
	} nulls_guard{nulls_raw};
	const Oid elem_oid = static_cast<Oid>(header_.elem_type_oid);
	const int dims[1] = {static_cast<int>(n_elems)};
	const int lbound[1] = {1};

	if (all_const)
	{
		InvokePgWithGuard(ctx.host_scratch_context, [&](MemoryContext) {
			for (uint16_t a = 0; a < n_elems; ++a)
			{
				const bool is_n = (arg_const_null[a] != 0);
				nulls_raw[a] = is_n;
				datums[a] = is_n
					? (Datum) 0
					: PgEdgeCodec::EncodeDatumFromEvalRow(arg_codecs_[a], batch, arg_ops[a], 0);
			}
			ArrayType *arr = (n_elems == 0)
				? construct_empty_array(elem_oid)
				: construct_md_array(datums.data(),
									 nulls_raw,
									 1,
									 const_cast<int *>(dims),
									 const_cast<int *>(lbound),
									 elem_oid,
									 header_.typlen,
									 header_.typbyval != 0,
									 header_.typalign);
			PgEdgeCodec::DecodeDatumToEvalConst(
				header_.return_codec, PointerGetDatum(arr), false, *arena, step.out);
		});
		return;
	}

	arena->ClearConstant(step.out.slot);
	(void) arena->EnsureValiditySlot(step.out.slot);

	InvokePgWithGuard(ctx.host_scratch_context, [&](MemoryContext eval_mcxt) {
		for (uint16_t i = 0; i < active_count; ++i)
		{
			const uint16_t row = (active_rows != nullptr) ? active_rows[i] : i;
			for (uint16_t a = 0; a < n_elems; ++a)
			{
				const bool is_n = (arg_const[a] != 0)
					? (arg_const_null[a] != 0)
					: (arg_validity[a] != nullptr && arg_validity[a]->row_is_null(row));
				nulls_raw[a] = is_n;
				if (is_n)
				{
					datums[a] = (Datum) 0;
				}
				else
				{
					datums[a] = PgEdgeCodec::EncodeDatumFromEvalRow(
						arg_codecs_[a], batch, arg_ops[a], (arg_const[a] != 0) ? 0 : row);
				}
			}
			ArrayType *arr = (n_elems == 0)
				? construct_empty_array(elem_oid)
				: construct_md_array(datums.data(),
									 nulls_raw,
									 1,
									 const_cast<int *>(dims),
									 const_cast<int *>(lbound),
									 elem_oid,
									 header_.typlen,
									 header_.typbyval != 0,
									 header_.typalign);
			PgEdgeCodec::DecodeDatumToEvalSlot(
				header_.return_codec, PointerGetDatum(arr), false, *arena, step.out, row);
			MemoryContextReset(eval_mcxt);
		}
	});
}

PgScalarArrayOpFunction::PgScalarArrayOpFunction(PgScalarArrayOpPayload payload,
												 const FunctionProperties &properties,
												 MemoryContext bind_mcxt)
	: HostScalarFunction(properties),
	  payload_(payload)
{
	MemoryContext volatile target_mcxt = (bind_mcxt != nullptr) ? bind_mcxt : CurrentMemoryContext;
	Oid fn_oid = static_cast<Oid>(payload_.op_func_oid);
	FmgrInfo *volatile flinfo_ptr = &flinfo_;
	int16 *volatile typlen_ptr = &typlen_;
	bool *volatile typbyval_ptr = &typbyval_;
	char *volatile typalign_ptr = &typalign_;
	ErrorData *volatile captured_edata = nullptr;

	MemoryContext volatile old_mcxt = CurrentMemoryContext;
	PG_TRY();
	{
		if (payload_.skip_acl_check == 0)
		{
			AclResult aclresult = PG_YAAP_PROC_ACLCHECK(fn_oid, GetUserId(), ACL_EXECUTE);
			if (aclresult != ACLCHECK_OK)
				aclcheck_error(aclresult, OBJECT_FUNCTION, get_func_name(fn_oid));
		}
		fmgr_info_cxt(fn_oid, flinfo_ptr, target_mcxt);
		get_typlenbyvalalign(
			static_cast<Oid>(payload_.elem_type_oid),
			typlen_ptr,
			typbyval_ptr,
			typalign_ptr);
		AttachBinaryFuncExpr(
			flinfo_ptr,
			target_mcxt,
			fn_oid,
			BOOLOID,
			payload_.input_collid,
			static_cast<Oid>(payload_.lhs_codec.host_type_tag),
			payload_.lhs_codec.host_type_mod,
			static_cast<Oid>(payload_.elem_type_oid),
			-1);
	}
	PG_CATCH();
	{
		captured_edata = CaptureErrorDataInOwnContext();
		FlushErrorState();
		MemoryContextSwitchTo(old_mcxt);
	}
	PG_END_TRY();

	if (captured_edata != nullptr)
		throw PgKernelErrorException(captured_edata);
}

void
PgScalarArrayOpFunction::Execute(EvalCtx &ctx,
								 EvalBatch &batch,
								 const SerializedExprStep &step,
								 const ExprProgram &program) const
{
	EvalBatchArena *arena = batch.arena;
	if (arena == nullptr || step.n_args != 2)
		throw CoreEvalError(CoreErrorCode::INTERNAL, "PgScalarArrayOpFunction expected 2 args");

	StepOperand arg_ops[2]{};
	bool arg_const[2]{};
	bool arg_const_null[2]{};
	const ::yaap::core::EvalValidityMask *arg_validity[2]{};
	PrepareStepOperands(*arena, program, step, 2,
						arg_ops, arg_const, arg_const_null, arg_validity);

	const uint16_t *active_rows = nullptr;
	uint16_t active_count = 0;
	ResolveActiveRows(ctx, batch, active_rows, active_count);

	arena->ClearConstant(step.out.slot);
	arena->Col(step.out.slot).EnsureWritableFlatBytes(
		PhysicalType::INT8,
		ctx.partial_selection ? batch.physical_count : 0,
		false);
	if (active_count == 0)
		return;

	auto *out_validity = arena->EnsureValiditySlot(step.out.slot);
	uint8_t *out_p = arena->EnsureUInt8Slot(step.out.slot);

	const bool use_or = (payload_.use_or != 0);
	const bool fn_strict = (payload_.fn_strict != 0);
	const Oid expected_elem_oid = static_cast<Oid>(payload_.elem_type_oid);

	InvokePgWithGuard(ctx.host_scratch_context, [&](MemoryContext eval_mcxt) {
		LOCAL_FCINFO(fcinfo, 2);
		InitFunctionCallInfoData(
			*fcinfo,
			const_cast<FmgrInfo *>(&flinfo_),
			2,
			static_cast<Oid>(payload_.input_collid),
			nullptr,
			nullptr);

		for (uint16_t i = 0; i < active_count; ++i)
		{
			MemoryContextReset(eval_mcxt);
			const uint16_t row = (active_rows != nullptr) ? active_rows[i] : i;
			const bool arr_is_null = arg_const[1]
				? arg_const_null[1]
				: (arg_validity[1] != nullptr && arg_validity[1]->row_is_null(row));
			if (arr_is_null)
			{
				out_validity->set_null(row);
				continue;
			}

			Datum arr_datum = PgEdgeCodec::EncodeDatumFromEvalRow(
				payload_.arr_codec, batch, arg_ops[1], arg_const[1] ? 0 : row);
			ArrayType *arr = DatumGetArrayTypeP(arr_datum);
			const int nitems = ArrayGetNItems(ARR_NDIM(arr), ARR_DIMS(arr));
			if (nitems <= 0)
			{
				out_p[row] = use_or ? 0u : 1u;
				out_validity->set_valid(row);
				continue;
			}

			const bool lhs_is_null = arg_const[0]
				? arg_const_null[0]
				: (arg_validity[0] != nullptr && arg_validity[0]->row_is_null(row));
			if (lhs_is_null && fn_strict)
			{
				out_validity->set_null(row);
				continue;
			}

			fcinfo->args[0].isnull = lhs_is_null;
			fcinfo->args[0].value = lhs_is_null
				? (Datum) 0
				: PgEdgeCodec::EncodeDatumFromEvalRow(
					payload_.lhs_codec, batch, arg_ops[0], arg_const[0] ? 0 : row);

			int16 typlen = typlen_;
			bool typbyval = typbyval_;
			char typalign = typalign_;
			if (ARR_ELEMTYPE(arr) != expected_elem_oid)
				get_typlenbyvalalign(ARR_ELEMTYPE(arr), &typlen, &typbyval, &typalign);

			bool result = !use_or;
			bool resultnull = false;
			char *s = reinterpret_cast<char *>(ARR_DATA_PTR(arr));
			uint8 *bitmap = ARR_NULLBITMAP(arr);
			int bitmask = 1;

			for (int j = 0; j < nitems; ++j)
			{
				Datum thisresult = (Datum) 0;
				if (bitmap && (*bitmap & bitmask) == 0)
				{
					fcinfo->args[1].value = (Datum) 0;
					fcinfo->args[1].isnull = true;
				}
				else
				{
					Datum elt = fetch_att(s, typbyval, typlen);
					s = att_addlength_pointer(s, typlen, s);
					s = reinterpret_cast<char *>(att_align_nominal(s, typalign));
					fcinfo->args[1].value = elt;
					fcinfo->args[1].isnull = false;
				}

				if (fcinfo->args[1].isnull && fn_strict)
				{
					fcinfo->isnull = true;
				}
				else
				{
					fcinfo->isnull = false;
					thisresult = FunctionCallInvoke(fcinfo);
				}

				if (fcinfo->isnull)
				{
					resultnull = true;
				}
				else if (use_or)
				{
					if (DatumGetBool(thisresult))
					{
						result = true;
						resultnull = false;
						break;
					}
				}
				else
				{
					if (!DatumGetBool(thisresult))
					{
						result = false;
						resultnull = false;
						break;
					}
				}

				if (bitmap)
				{
					bitmask <<= 1;
					if (bitmask == 0x100)
					{
						bitmap++;
						bitmask = 1;
					}
				}
			}

			if (resultnull)
			{
				out_validity->set_null(row);
			}
			else
			{
				out_p[row] = result ? 1u : 0u;
				out_validity->set_valid(row);
			}
		}
	});
}

std::unique_ptr<HostScalarFunction>
PgHostRuntimeBridge::RebindScalarFunction(const uint8_t *host_payload,
										  uint32_t host_payload_len,
										  const FunctionSignature &signature,
										  const FunctionProperties &properties,
										  void *bind_memory_ctx) const
{
	(void) signature;
	MemoryContext target_mcxt = bind_memory_ctx != nullptr
		? static_cast<MemoryContext>(bind_memory_ctx)
		: CurrentMemoryContext;
	ScopedMemoryContextSwitch restore_guard(target_mcxt);

	if (IsPgArrayConstructPayload(host_payload, host_payload_len))
	{
		PgArrayConstructPayloadHeader hdr{};
		std::memcpy(&hdr, host_payload, sizeof(hdr));
		const size_t expected_len =
			sizeof(PgArrayConstructPayloadHeader) +
			static_cast<size_t>(hdr.n_elems) * sizeof(PgColumnCodecSpec);
		if (host_payload_len != expected_len)
			return nullptr;
		yaap::core::CoreHostVector<PgColumnCodecSpec> arg_codecs(hdr.n_elems);
		if (hdr.n_elems > 0)
			std::memcpy(arg_codecs.data(),
						host_payload + sizeof(PgArrayConstructPayloadHeader),
						static_cast<size_t>(hdr.n_elems) * sizeof(PgColumnCodecSpec));
		return std::make_unique<PgArrayConstructFunction>(
			hdr, std::move(arg_codecs), properties);
	}
	if (IsPgScalarArrayOpPayload(host_payload, host_payload_len))
	{
		PgScalarArrayOpPayload payload{};
		std::memcpy(&payload, host_payload, sizeof(payload));
		return std::make_unique<PgScalarArrayOpFunction>(
			payload, properties, target_mcxt);
	}
	if (!IsPgScalarFuncPayload(host_payload, host_payload_len))
		return nullptr;

	PgFuncBindingPayload payload{};
	std::memcpy(&payload, host_payload, sizeof(PgFuncBindingPayload));
	return std::make_unique<PgScalarFunction>(
		payload, properties, target_mcxt);
}

int
PgHostRuntimeBridge::CompareTextCollation(const char *a,
										  uint32_t alen,
										  const char *b,
										  uint32_t blen,
										  uint32_t collation_tag) const
{
	return PgEdgeCodec::CompareTextCollation(
		a, alen, b, blen, static_cast<Oid>(collation_tag));
}

bool
PgHostRuntimeBridge::RunSandboxedConstantEval(
	const std::function<bool(void *bind_memory_ctx, void *scratch_memory_ctx)> &fn,
	bool *out_numeric_overflow) const
{
	if (out_numeric_overflow != nullptr)
		*out_numeric_overflow = false;
	if (!fn)
		return false;

	auto is_fatal_errcode = [](int code) noexcept -> bool {
		return code == ERRCODE_QUERY_CANCELED ||
			   code == ERRCODE_ADMIN_SHUTDOWN ||
			   code == ERRCODE_CRASH_SHUTDOWN ||
			   code == ERRCODE_CANNOT_CONNECT_NOW ||
			   code == ERRCODE_OUT_OF_MEMORY;
	};

	MemoryContext saved_mcxt = CurrentMemoryContext;
	ResourceOwner saved_resowner = CurrentResourceOwner;
	const int saved_scratch_depth = TransientScratchContextDepth();
	MemoryContext bind_mcxt = nullptr;
	MemoryContext eval_mcxt = nullptr;
	ResourceOwner tmp_resowner = nullptr;

	struct ScopedSandboxGuard {
		MemoryContext saved_mcxt;
		ResourceOwner saved_resowner;
		int saved_scratch_depth;
		MemoryContext &bind_mcxt;
		MemoryContext &eval_mcxt;
		ResourceOwner &tmp_resowner;

		~ScopedSandboxGuard() noexcept
		{
			CurrentResourceOwner = saved_resowner;
			TransientScratchContextDepth() = saved_scratch_depth;
			MemoryContextSwitchTo(saved_mcxt);
			ResourceOwner ro = tmp_resowner;
			tmp_resowner = nullptr;
			MemoryContext mc = bind_mcxt;
			bind_mcxt = nullptr;
			eval_mcxt = nullptr;
			if (ro != nullptr || mc != nullptr)
			{
				InvokePgCleanupNoThrow([ro, mc]() {
					if (ro != nullptr)
					{
						ResourceOwnerRelease(ro, RESOURCE_RELEASE_BEFORE_LOCKS, false, false);
						ResourceOwnerRelease(ro, RESOURCE_RELEASE_LOCKS, false, false);
						ResourceOwnerRelease(ro, RESOURCE_RELEASE_AFTER_LOCKS, false, false);
						ResourceOwnerDelete(ro);
					}
					if (mc != nullptr)
						MemoryContextDelete(mc);
				});
			}
		}
	} sandbox_guard{
		saved_mcxt, saved_resowner, saved_scratch_depth,
		bind_mcxt, eval_mcxt, tmp_resowner};

	bool overflow_seen = false;
	bool ok = false;
	try
	{
		InvokePgKernelCall([&]() {
			bind_mcxt = AllocSetContextCreate(
				saved_mcxt, "yaap_const_eval_bind", ALLOCSET_SMALL_SIZES);
			eval_mcxt = AllocSetContextCreate(
				bind_mcxt, "yaap_const_eval_scratch", ALLOCSET_SMALL_SIZES);
			tmp_resowner = ResourceOwnerCreate(saved_resowner, "yaap_const_eval");
		});
		CurrentResourceOwner = tmp_resowner;
		ok = fn(bind_mcxt, eval_mcxt);
	}
	catch (const CoreEvalError &e)
	{
		if (is_fatal_errcode(e.host_sqlstate()))
			throw;
		if (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE ||
			e.host_sqlstate() == ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE)
		{
			overflow_seen = true;
		}
		ok = false;
	}
	catch (const PgKernelErrorException &e)
	{
		const int code = e.sqlerrcode();
		if (is_fatal_errcode(code))
			throw;
		if (code == ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE)
			overflow_seen = true;
		ok = false;
	}
	catch (const YaapPgError &e)
	{
		if (is_fatal_errcode(e.sqlstate()))
			throw;
		if (e.sqlstate() == ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE)
			overflow_seen = true;
		ok = false;
	}
	catch (const std::bad_alloc &)
	{
		throw;
	}
	catch (...)
	{
		ok = false;
	}

	if (out_numeric_overflow != nullptr && overflow_seen)
		*out_numeric_overflow = true;
	return ok;
}

void
CheckHostFunctionExecuteAcls(const std::vector<uint32_t> &func_oids)
{
	if (func_oids.empty())
		return;
	InvokePgKernelCall([&]() {
		const Oid uid = GetUserId();
		for (size_t i = 0; i < func_oids.size(); ++i)
		{
			const Oid fn_oid = static_cast<Oid>(func_oids[i]);
			if (!OidIsValid(fn_oid))
				continue;
			const AclResult aclresult =
				PG_YAAP_PROC_ACLCHECK(fn_oid, uid, ACL_EXECUTE);
			if (aclresult != ACLCHECK_OK)
				aclcheck_error(aclresult, OBJECT_FUNCTION, get_func_name(fn_oid));
		}
	});
}

}  // namespace yaap::postgres

