#include "postgres/binding/pg_const_fold_probe.hpp"
#include "postgres/compat/pg_planner_sandbox.hpp"
#include "postgres/functions/prosupport_validator.hpp"

extern "C" {
#include "nodes/nodeFuncs.h"
#include "utils/fmgroids.h"
}

#include <cctype>

namespace yaap::postgres::binder_detail {

/* Pure-C variant for callers already executing inside an isolated PG_TRY()
 * scratch context (e.g. FoldConstTreeWithPgMutator), avoiding throwing a C++
 * PgKernelErrorException across an active PG_TRY() frame. */
static bool
PgNumericDatumFits128BitInPgTry(Datum raw_datum, bool allow_bounded_scale_round = false)
{
	const struct varlena *raw_vl =
		reinterpret_cast<const struct varlena *>(DatumGetPointer(raw_datum));
	if (raw_vl == nullptr)
		return true;
	struct varlena *packed = VARATT_IS_EXTENDED(raw_vl)
		? pg_detoast_datum_packed(const_cast<struct varlena *>(raw_vl))
		: const_cast<struct varlena *>(raw_vl);

	if (PgNumericIsSpecial(packed))
	{
		if (packed != nullptr && packed != raw_vl)
			pfree(packed);
		return true;
	}
	const int dscale = PgNumericDscale(packed);
	if (dscale < 0)
	{
		if (packed != nullptr && packed != raw_vl)
			pfree(packed);
		return false;
	}
	if (dscale > 18)
	{
		if (!allow_bounded_scale_round)
		{
			if (packed != nullptr && packed != raw_vl)
				pfree(packed);
			return false;
		}
		/*
		 * In bounded numeric_mode, immutable constant expressions such as
		 * 2.0/3.0 or 95/100.0 fold under PG eval_const_expressions to
		 * dscale=20 even though the result fits comfortably in DECIMAL(38,18)
		 * once rounded to the 18-digit scale cap.  Verify that the rounded
		 * magnitude still fits 128-bit so genuine overflow falls back to PG.
		 */
		Datum rounded = DirectFunctionCall2(
			numeric_round, PointerGetDatum(packed), Int32GetDatum(18));
		struct varlena *r_raw = reinterpret_cast<struct varlena *>(DatumGetPointer(rounded));
		struct varlena *r_packed = VARATT_IS_EXTENDED(r_raw)
			? pg_detoast_datum_packed(r_raw)
			: r_raw;
		yaap::core::NumericWideInt wide_val = 0;
		const bool fits = TryFastNumericToScaledWideInt(
			PointerGetDatum(r_packed), 18, &wide_val);
		if (r_packed != nullptr && r_packed != r_raw)
			pfree(r_packed);
		if (r_raw != nullptr && r_raw != packed && r_raw != raw_vl)
			pfree(r_raw);
		if (packed != nullptr && packed != raw_vl)
			pfree(packed);
		return fits;
	}
	const int eff_scale = std::max(yaap::core::kDefaultNumericScale, dscale);
	yaap::core::NumericWideInt wide_val = 0;
	const bool fits = TryFastNumericToScaledWideInt(PointerGetDatum(packed), eff_scale, &wide_val);
	if (packed != nullptr && packed != raw_vl)
		pfree(packed);
	return fits;
}

bool
PgNumericDatumFits128Bit(Datum raw_datum, bool allow_bounded_scale_round)
{
	return InvokePgKernelCall([&]() {
		return PgNumericDatumFits128BitInPgTry(raw_datum, allow_bounded_scale_round);
	});
}

bool
PgNodeIsImmutableConstTree(const ::Node *n,
						   bool allow_builtin_stable,
						   int depth,
						   int *node_budget)
{
	if (n == nullptr || depth > 16)
		return false;
	if (node_budget != nullptr && --(*node_budget) < 0)
		return false;
	if (IsA(n, Const))
		return true;
	if (IsA(n, RelabelType))
		return PgNodeIsImmutableConstTree(
			reinterpret_cast<const ::Node *>(reinterpret_cast<const RelabelType *>(n)->arg),
			allow_builtin_stable,
			depth + 1,
			node_budget);
	if (IsA(n, CoerceToDomain))
	{
		const auto *ctd = reinterpret_cast<const CoerceToDomain *>(n);
		return !InvokePgKernelCall([dt = ctd->resulttype]() { return pg_yaap_compat_domain_has_constraints(dt); }) &&
			   PgNodeIsImmutableConstTree(
				   reinterpret_cast<const ::Node *>(ctd->arg),
				   allow_builtin_stable,
				   depth + 1,
				   node_budget);
	}
	if (IsA(n, CoerceViaIO))
	{
		const auto *cio = reinterpret_cast<const CoerceViaIO *>(n);
		return PgNodeIsImmutableConstTree(
				   reinterpret_cast<const ::Node *>(cio->arg),
				   allow_builtin_stable,
				   depth + 1,
				   node_budget) &&
			   !InvokePgKernelCall([n, allow_builtin_stable]() {
				   return allow_builtin_stable
					   ? contain_volatile_functions(const_cast<::Node *>(n))
					   : contain_mutable_functions(const_cast<::Node *>(n));
			   });
	}
	if (IsA(n, FuncExpr))
	{
		const auto *fe = reinterpret_cast<const FuncExpr *>(n);
		if (fe->funcretset)
			return false;
		const ListCell *lc = nullptr;
		foreach(lc, fe->args)
		{
			if (!PgNodeIsImmutableConstTree(
					static_cast<const ::Node *>(lfirst(lc)), allow_builtin_stable, depth + 1, node_budget))
				return false;
		}
		const char provol = InvokePgKernelCall([fid = fe->funcid]() { return func_volatile(fid); });
		return provol == PROVOLATILE_IMMUTABLE ||
			   (allow_builtin_stable && provol == PROVOLATILE_STABLE && fe->funcid < FirstNormalObjectId);
	}
	if (IsA(n, OpExpr) || IsA(n, DistinctExpr))
	{
		const auto *oe = reinterpret_cast<const OpExpr *>(n);
		if (oe->opretset)
			return false;
		const ListCell *lc = nullptr;
		foreach(lc, oe->args)
		{
			if (!PgNodeIsImmutableConstTree(
					static_cast<const ::Node *>(lfirst(lc)), allow_builtin_stable, depth + 1, node_budget))
				return false;
		}
		Oid opfid = oe->opfuncid;
		if (!OidIsValid(opfid))
			opfid = InvokePgKernelCall([opno = oe->opno]() { return get_opcode(opno); });
		if (!OidIsValid(opfid))
			return false;
		const char provol = InvokePgKernelCall([opfid]() { return func_volatile(opfid); });
		return provol == PROVOLATILE_IMMUTABLE ||
			   (allow_builtin_stable && provol == PROVOLATILE_STABLE && opfid < FirstNormalObjectId);
	}
	if (IsA(n, NullIfExpr))
	{
		const auto *nie = reinterpret_cast<const NullIfExpr *>(n);
		if (nie->opretset)
			return false;
		const ListCell *lc = nullptr;
		foreach(lc, nie->args)
		{
			if (!PgNodeIsImmutableConstTree(
					static_cast<const ::Node *>(lfirst(lc)), allow_builtin_stable, depth + 1, node_budget))
				return false;
		}
		Oid opfid = nie->opfuncid;
		if (!OidIsValid(opfid))
			opfid = InvokePgKernelCall([opno = nie->opno]() { return get_opcode(opno); });
		if (!OidIsValid(opfid))
			return false;
		const char provol = InvokePgKernelCall([opfid]() { return func_volatile(opfid); });
		return provol == PROVOLATILE_IMMUTABLE ||
			   (allow_builtin_stable && provol == PROVOLATILE_STABLE && opfid < FirstNormalObjectId);
	}
	if (IsA(n, CaseExpr))
	{
		const auto *ce = reinterpret_cast<const CaseExpr *>(n);
		if (ce->arg != nullptr)
			return false;
		const ListCell *lc = nullptr;
		foreach(lc, ce->args)
		{
			const auto *cw = static_cast<const CaseWhen *>(lfirst(lc));
			if (cw == nullptr ||
				!PgNodeIsImmutableConstTree(
					reinterpret_cast<const ::Node *>(cw->expr), allow_builtin_stable, depth + 1) ||
				!PgNodeIsImmutableConstTree(
					reinterpret_cast<const ::Node *>(cw->result), allow_builtin_stable, depth + 1))
				return false;
		}
		return ce->defresult == nullptr ||
			   PgNodeIsImmutableConstTree(
				   reinterpret_cast<const ::Node *>(ce->defresult), allow_builtin_stable, depth + 1);
	}
	if (IsA(n, CoalesceExpr) || IsA(n, BoolExpr))
	{
		const ::List *lst = IsA(n, CoalesceExpr)
			? reinterpret_cast<const CoalesceExpr *>(n)->args
			: reinterpret_cast<const BoolExpr *>(n)->args;
		const ListCell *lc = nullptr;
		foreach(lc, lst)
		{
			if (!PgNodeIsImmutableConstTree(
					static_cast<const ::Node *>(lfirst(lc)), allow_builtin_stable, depth + 1, node_budget))
				return false;
		}
		return true;
	}
	if (IsA(n, NullTest))
	{
		const auto *nt = reinterpret_cast<const NullTest *>(n);
		return !nt->argisrow && PgNodeIsImmutableConstTree(
			reinterpret_cast<const ::Node *>(nt->arg), allow_builtin_stable, depth + 1, node_budget);
	}
	if (IsA(n, BooleanTest))
		return PgNodeIsImmutableConstTree(
			reinterpret_cast<const ::Node *>(reinterpret_cast<const BooleanTest *>(n)->arg),
			allow_builtin_stable, depth + 1, node_budget);
	return false;
}

bool
PgArgListIsAllConsts(const ::List *args, bool allow_builtin_stable, int max_nodes)
{
	if (args == nullptr)
		return true;
	int budget = max_nodes;
	int *budget_ptr = (max_nodes < std::numeric_limits<int>::max()) ? &budget : nullptr;
	const ListCell *lc = nullptr;
	foreach(lc, args)
	{
		if (!PgNodeIsImmutableConstTree(
				static_cast<const ::Node *>(lfirst(lc)), allow_builtin_stable, 0, budget_ptr))
			return false;
	}
	return true;
}

void
CollectImmutableConstTreeExprNodes(const ::Node *n, std::vector<const ::Node *> &out, int depth)
{
	if (n == nullptr || depth > 16)
		return;
	if (IsA(n, RelabelType))
	{
		CollectImmutableConstTreeExprNodes(
			reinterpret_cast<const ::Node *>(reinterpret_cast<const RelabelType *>(n)->arg),
			out,
			depth + 1);
		return;
	}
	if (IsA(n, CoerceToDomain))
	{
		CollectImmutableConstTreeExprNodes(
			reinterpret_cast<const ::Node *>(reinterpret_cast<const CoerceToDomain *>(n)->arg),
			out,
			depth + 1);
		return;
	}
	if (IsA(n, CoerceViaIO))
	{
		CollectImmutableConstTreeExprNodes(
			reinterpret_cast<const ::Node *>(reinterpret_cast<const CoerceViaIO *>(n)->arg),
			out,
			depth + 1);
		return;
	}
	if (IsA(n, FuncExpr))
	{
		out.push_back(n);
		const auto *fe = reinterpret_cast<const FuncExpr *>(n);
		const ListCell *lc = nullptr;
		foreach(lc, fe->args)
			CollectImmutableConstTreeExprNodes(static_cast<const ::Node *>(lfirst(lc)), out, depth + 1);
		return;
	}
	if (IsA(n, OpExpr) || IsA(n, DistinctExpr))
	{
		out.push_back(n);
		const auto *oe = reinterpret_cast<const OpExpr *>(n);
		const ListCell *lc = nullptr;
		foreach(lc, oe->args)
			CollectImmutableConstTreeExprNodes(static_cast<const ::Node *>(lfirst(lc)), out, depth + 1);
		return;
	}
	if (IsA(n, NullIfExpr))
	{
		out.push_back(n);
		const auto *nie = reinterpret_cast<const NullIfExpr *>(n);
		const ListCell *lc = nullptr;
		foreach(lc, nie->args)
			CollectImmutableConstTreeExprNodes(static_cast<const ::Node *>(lfirst(lc)), out, depth + 1);
		return;
	}
	if (IsA(n, CaseExpr))
	{
		const auto *ce = reinterpret_cast<const CaseExpr *>(n);
		const ListCell *lc = nullptr;
		foreach(lc, ce->args)
		{
			const auto *cw = static_cast<const CaseWhen *>(lfirst(lc));
			if (cw != nullptr)
			{
				CollectImmutableConstTreeExprNodes(
					reinterpret_cast<const ::Node *>(cw->expr), out, depth + 1);
				CollectImmutableConstTreeExprNodes(
					reinterpret_cast<const ::Node *>(cw->result), out, depth + 1);
			}
		}
		if (ce->defresult != nullptr)
			CollectImmutableConstTreeExprNodes(
				reinterpret_cast<const ::Node *>(ce->defresult), out, depth + 1);
		return;
	}
	if (IsA(n, CoalesceExpr))
	{
		const auto *ce = reinterpret_cast<const CoalesceExpr *>(n);
		const ListCell *lc = nullptr;
		foreach(lc, ce->args)
			CollectImmutableConstTreeExprNodes(static_cast<const ::Node *>(lfirst(lc)), out, depth + 1);
		return;
	}
	if (IsA(n, BoolExpr))
	{
		const auto *be = reinterpret_cast<const BoolExpr *>(n);
		const ListCell *lc = nullptr;
		foreach(lc, be->args)
			CollectImmutableConstTreeExprNodes(static_cast<const ::Node *>(lfirst(lc)), out, depth + 1);
		return;
	}
	if (IsA(n, NullTest))
	{
		CollectImmutableConstTreeExprNodes(
			reinterpret_cast<const ::Node *>(reinterpret_cast<const NullTest *>(n)->arg),
			out,
			depth + 1);
		return;
	}
	if (IsA(n, BooleanTest))
	{
		CollectImmutableConstTreeExprNodes(
			reinterpret_cast<const ::Node *>(reinterpret_cast<const BooleanTest *>(n)->arg),
			out,
			depth + 1);
		return;
	}
}

static ::Node *
EvalShallowConstOrStableNode(::Node *shallow, bool allow_builtin_stable = true)
{
	::Node *folded = eval_const_expressions(nullptr, shallow);
	if (!allow_builtin_stable || folded == nullptr || IsA(folded, Const))
		return folded;

	Oid fn_oid = InvalidOid;
	Oid input_coll = InvalidOid;
	Oid res_type = InvalidOid;
	int32 res_typmod = -1;
	Oid res_coll = InvalidOid;
	::List *args = NIL;
	if (IsA(folded, FuncExpr))
	{
		const auto *fe = reinterpret_cast<const FuncExpr *>(folded);
		if (fe->funcretset || fe->funcvariadic)
			return folded;
		fn_oid = fe->funcid;
		input_coll = fe->inputcollid;
		res_type = fe->funcresulttype;
		res_typmod = exprTypmod(folded);
		res_coll = fe->funccollid;
		args = fe->args;
	}
	else if (IsA(folded, OpExpr))
	{
		auto *oe = reinterpret_cast<OpExpr *>(folded);
		if (oe->opretset)
			return folded;
		if (!OidIsValid(oe->opfuncid))
			set_opfuncid(oe);
		fn_oid = oe->opfuncid;
		input_coll = oe->inputcollid;
		res_type = oe->opresulttype;
		res_typmod = exprTypmod(folded);
		res_coll = oe->opcollid;
		args = oe->args;
	}
	else
	{
		return folded;
	}

	const int nargs = list_length(args);
	if (!OidIsValid(fn_oid) || res_type == RECORDOID || nargs > FUNC_MAX_ARGS)
		return folded;
	if (fn_oid >= FirstNormalObjectId)
		return folded;
	if (PG_YAAP_PROC_ACLCHECK(fn_oid, GetUserId(), ACL_EXECUTE) != ACLCHECK_OK)
		return folded;

	{
		HeapTuple proc_tup = SearchSysCache1(PROCOID, ObjectIdGetDatum(fn_oid));
		if (!HeapTupleIsValid(proc_tup))
			return folded;
		Form_pg_proc proc_form = reinterpret_cast<Form_pg_proc>(GETSTRUCT(proc_tup));
		const bool allow_probe =
			(proc_form->prolang == INTERNALlanguageId) &&
			!proc_form->proretset &&
			!proc_form->prosecdef &&
			proc_form->prorettype != RECORDOID &&
			(proc_form->provolatile == PROVOLATILE_IMMUTABLE ||
			 proc_form->provolatile == PROVOLATILE_STABLE);
		ReleaseSysCache(proc_tup);
		if (!allow_probe)
			return folded;
	}

	FmgrInfo flinfo;
	fmgr_info(fn_oid, &flinfo);
	if (flinfo.fn_retset)
		return folded;
	fmgr_info_set_expr(folded, &flinfo);

	LOCAL_FCINFO(fcinfo, FUNC_MAX_ARGS);
	InitFunctionCallInfoData(*fcinfo, &flinfo, static_cast<short>(nargs), input_coll, nullptr, nullptr);
	int idx = 0;
	bool any_null = false;
	const ListCell *lc = nullptr;
	foreach(lc, args)
	{
		const ::Node *an = static_cast<const ::Node *>(lfirst(lc));
		if (!IsA(an, Const))
			return folded;
		const auto *ac = reinterpret_cast<const Const *>(an);
		fcinfo->args[idx].value = ac->constvalue;
		fcinfo->args[idx].isnull = ac->constisnull;
		if (ac->constisnull)
			any_null = true;
		++idx;
	}

	int16 typlen = 0;
	bool typbyval = false;
	get_typlenbyval(res_type, &typlen, &typbyval);
	if (flinfo.fn_strict && any_null)
	{
		return reinterpret_cast<::Node *>(
			makeConst(res_type, res_typmod, res_coll, typlen, static_cast<Datum>(0), true, typbyval));
	}

	Datum res = FunctionCallInvoke(fcinfo);
	const bool is_null = fcinfo->isnull;
	if (!is_null && !typbyval)
		res = datumCopy(res, typbyval, typlen);
	return reinterpret_cast<::Node *>(
		makeConst(res_type, res_typmod, res_coll, typlen, res, is_null, typbyval));
}


namespace {

struct NativeConstFoldMutatorCtx {
	bool check_numeric_128 = true;
	bool allow_scale_round = false;
	bool allow_builtin_stable = false;
	bool fits_128 = true;
};

bool
IsNumericOrNumericDomainInPg(Oid oid)
{
	if (oid == NUMERICOID)
		return true;
	if (oid < FirstNormalObjectId)
		return false;
	return getBaseType(oid) == NUMERICOID;
}

void
CheckFoldedNumericConst(::Node *node, NativeConstFoldMutatorCtx &ctx)
{
	if (!ctx.check_numeric_128 || !ctx.fits_128 || node == nullptr || !IsA(node, Const))
		return;
	const auto *con = reinterpret_cast<const Const *>(node);
	if (!con->constisnull && IsNumericOrNumericDomainInPg(con->consttype) &&
		!PgNumericDatumFits128BitInPgTry(con->constvalue, ctx.allow_scale_round))
	{
		ctx.fits_128 = false;
	}
}

::Node *
FoldConstTreeWithPgMutator(::Node *node, void *context)
{
	if (node == nullptr)
		return nullptr;
	auto *ctx = static_cast<NativeConstFoldMutatorCtx *>(context);
	if (!ctx->fits_128)
		return nullptr;
	if (IsA(node, Const))
	{
		CheckFoldedNumericConst(node, *ctx);
		return static_cast<::Node *>(copyObjectImpl(node));
	}
	if (IsA(node, CaseExpr) || IsA(node, CoalesceExpr) || IsA(node, BoolExpr))
	{
		::Node *pre = eval_const_expressions(nullptr, node);
		if (pre == nullptr || IsA(pre, Const))
		{
			CheckFoldedNumericConst(pre, *ctx);
			return pre;
		}
		node = pre;
	}
	::Node *mutated = PG_YAAP_EXPR_TREE_MUTATOR(node, FoldConstTreeWithPgMutator, context);
	if (!ctx->fits_128 || mutated == nullptr)
		return nullptr;
	::Node *folded = EvalShallowConstOrStableNode(mutated, ctx->allow_builtin_stable);
	CheckFoldedNumericConst(folded, *ctx);
	return folded;
}

::Node *
FoldConstNodeNativeInSandbox(const ::Node *n,
							 bool check_numeric_128,
							 bool allow_scale_round,
							 bool allow_builtin_stable,
							 bool &fits_128)
{
	if (n == nullptr || !fits_128)
		return nullptr;
	if (!allow_builtin_stable && !check_numeric_128)
		return eval_const_expressions(nullptr, const_cast<::Node *>(n));
	NativeConstFoldMutatorCtx ctx{};
	ctx.check_numeric_128 = check_numeric_128;
	ctx.allow_scale_round = allow_scale_round;
	ctx.allow_builtin_stable = allow_builtin_stable;
	ctx.fits_128 = true;
	::Node *res = FoldConstTreeWithPgMutator(const_cast<::Node *>(n), &ctx);
	fits_128 = ctx.fits_128;
	return fits_128 ? res : nullptr;
}

}  // namespace

static bool
ContainsPgRuntimeOrSublinkWalker(::Node *node, void *context)
{
	if (node == nullptr)
		return false;
	const bool allow_case_test = (context != nullptr && *static_cast<const bool *>(context));
	if (IsA(node, Var) || IsA(node, SubLink) || IsA(node, Param) ||
		(!allow_case_test && IsA(node, CaseTestExpr)) ||
		IsA(node, Aggref) || IsA(node, WindowFunc) || IsA(node, GroupingFunc))
		return true;
	return PG_YAAP_EXPR_TREE_WALKER(node, ContainsPgRuntimeOrSublinkWalker, context);
}

bool
ContainsPgSubLinkOnlyWalker(::Node *node, void *context)
{
	if (node == nullptr)
		return false;
	if (IsA(node, SubLink))
		return true;
	return PG_YAAP_EXPR_TREE_WALKER(node, ContainsPgSubLinkOnlyWalker, context);
}


FoldedPgConstCopy
FoldAndCopyConstNodeInPgTry(::Node *pg_expr,
							bool allow_scale_round,
							bool allow_builtin_stable,
							bool check_numeric_128)
{
	FoldedPgConstCopy out{};
	if (pg_expr == nullptr)
		return out;

	ErrorData *rethrow_edata = nullptr;
	const bool ok = RunInPgPlannerSandbox(
		"yaap_const_fold_probe",
		[&](MemoryContext saved_mcxt) {
			bool local_fits = true;
			::Node *folded = FoldConstNodeNativeInSandbox(
				pg_expr, check_numeric_128, allow_scale_round, allow_builtin_stable, local_fits);
			out.fits_128 = local_fits;
			if (local_fits && folded != nullptr && IsA(folded, Const))
			{
				const auto *con = reinterpret_cast<const Const *>(folded);
				MemoryContextSwitchTo(saved_mcxt);
				out.type = con->consttype;
				out.typmod = con->consttypmod;
				out.coll = con->constcollid;
				out.isnull = con->constisnull;
				out.byval = con->constbyval;
				out.datum = (!con->constisnull && !con->constbyval)
					? datumCopy(con->constvalue, con->constbyval, con->constlen)
					: con->constvalue;
				out.got_const = true;
			}
		},
		&rethrow_edata);
	if (rethrow_edata != nullptr)
		throw yaap::postgres::PgKernelErrorException(rethrow_edata);
	out.eval_ok = ok;
	return out;
}

bool
IsPgNodeGuaranteedPlanTimeNullRaw(const ::Node *n, int depth)
{
	if (n == nullptr || depth > 24)
		return false;
	if (IsA(n, Const))
		return reinterpret_cast<const Const *>(n)->constisnull;
	if (IsA(n, RelabelType))
		return IsPgNodeGuaranteedPlanTimeNullRaw(
			reinterpret_cast<const ::Node *>(reinterpret_cast<const RelabelType *>(n)->arg),
			depth + 1);
	if (IsA(n, CollateExpr))
		return IsPgNodeGuaranteedPlanTimeNullRaw(
			reinterpret_cast<const ::Node *>(reinterpret_cast<const CollateExpr *>(n)->arg),
			depth + 1);
	if (IsA(n, CoerceViaIO))
	{
		const auto *cio = reinterpret_cast<const CoerceViaIO *>(n);
		return !contain_volatile_functions(const_cast<::Node *>(n)) &&
			   IsPgNodeGuaranteedPlanTimeNullRaw(
				   reinterpret_cast<const ::Node *>(cio->arg), depth + 1);
	}
	if (IsA(n, CoerceToDomain))
	{
		const auto *ctd = reinterpret_cast<const CoerceToDomain *>(n);
		return !pg_yaap_compat_domain_has_constraints(ctd->resulttype) &&
			   IsPgNodeGuaranteedPlanTimeNullRaw(
				   reinterpret_cast<const ::Node *>(ctd->arg), depth + 1);
	}
	if (IsA(n, NullIfExpr))
	{
		const auto *ni = reinterpret_cast<const NullIfExpr *>(n);
		if (list_length(ni->args) != 2)
			return false;
		Oid fid = ni->opfuncid;
		if (!OidIsValid(fid))
			fid = get_opcode(ni->opno);
		if (OidIsValid(fid) && func_volatile(fid) == PROVOLATILE_VOLATILE)
			return false;
		if (contain_volatile_functions(reinterpret_cast<::Node *>(ni->args)))
			return false;
		if (IsPgNodeGuaranteedPlanTimeNullRaw(
				static_cast<const ::Node *>(linitial(ni->args)), depth + 1))
			return true;
		int const_budget = 64;
		if (PgNodeIsImmutableConstTree(n, /*allow_builtin_stable=*/false, 0, &const_budget))
		{
			const FoldedPgConstCopy folded = FoldAndCopyConstNodeInPgTry(
				const_cast<::Node *>(n),
				/*allow_scale_round=*/true,
				/*allow_builtin_stable=*/false);
			ScopedCopiedDatum datum_guard{folded.datum, !folded.isnull && !folded.byval};
			if (folded.eval_ok && folded.got_const && folded.isnull)
				return true;
		}
		return false;
	}
	if (IsA(n, CoalesceExpr))
	{
		const auto *ce = reinterpret_cast<const CoalesceExpr *>(n);
		if (ce->args == NIL)
			return false;
		const ListCell *lc = nullptr;
		foreach(lc, ce->args)
		{
			if (!IsPgNodeGuaranteedPlanTimeNullRaw(
					static_cast<const ::Node *>(lfirst(lc)), depth + 1))
				return false;
		}
		return true;
	}
	if (IsA(n, FuncExpr))
	{
		const auto *fe = reinterpret_cast<const FuncExpr *>(n);
		if (fe->funcretset || !OidIsValid(fe->funcid) ||
			!func_strict(fe->funcid) || func_volatile(fe->funcid) == PROVOLATILE_VOLATILE)
			return false;
		if (contain_volatile_functions(reinterpret_cast<::Node *>(fe->args)))
			return false;
		const ListCell *lc = nullptr;
		foreach(lc, fe->args)
		{
			const ::Node *a = static_cast<const ::Node *>(lfirst(lc));
			if (a != nullptr && IsA(a, NamedArgExpr))
				a = reinterpret_cast<const ::Node *>(reinterpret_cast<const NamedArgExpr *>(a)->arg);
			if (IsPgNodeGuaranteedPlanTimeNullRaw(a, depth + 1))
				return true;
		}
		return false;
	}
	if (IsA(n, OpExpr))
	{
		const auto *oe = reinterpret_cast<const OpExpr *>(n);
		if (oe->opretset)
			return false;
		Oid fid = oe->opfuncid;
		if (!OidIsValid(fid))
			fid = get_opcode(oe->opno);
		if (!OidIsValid(fid) || !func_strict(fid) || func_volatile(fid) == PROVOLATILE_VOLATILE)
			return false;
		if (contain_volatile_functions(reinterpret_cast<::Node *>(oe->args)))
			return false;
		const ListCell *lc = nullptr;
		foreach(lc, oe->args)
		{
			if (IsPgNodeGuaranteedPlanTimeNullRaw(
					static_cast<const ::Node *>(lfirst(lc)), depth + 1))
				return true;
		}
		return false;
	}
	return false;
}

bool TryEvalStaticPgBoolWhen(const ::Node *n, bool &out_truth, const ::Node *case_arg);

static bool
PgNodeHasLiveVolatile(const ::Node *n, int depth = 0)
{
	if (n == nullptr)
		return false;
	if (depth <= 16 && IsA(n, CaseExpr))
	{
		const auto *ce = reinterpret_cast<const ::CaseExpr *>(n);
		if (ce->arg == nullptr)
		{
			const ListCell *lc = nullptr;
			foreach(lc, ce->args)
			{
				const auto *cw = static_cast<const ::CaseWhen *>(lfirst(lc));
				if (cw == nullptr)
					continue;
				if (PgNodeHasLiveVolatile(reinterpret_cast<const ::Node *>(cw->expr), depth + 1))
					return true;
				bool truth = false;
				if (TryEvalStaticPgBoolWhen(reinterpret_cast<const ::Node *>(cw->expr), truth))
				{
					if (!truth)
						continue;
					return PgNodeHasLiveVolatile(reinterpret_cast<const ::Node *>(cw->result), depth + 1);
				}
				if (PgNodeHasLiveVolatile(reinterpret_cast<const ::Node *>(cw->result), depth + 1))
					return true;
			}
			return ce->defresult != nullptr &&
				   PgNodeHasLiveVolatile(reinterpret_cast<const ::Node *>(ce->defresult), depth + 1);
		}
	}
	return InvokePgKernelCall([n]() {
		return contain_volatile_functions(const_cast<::Node *>(n));
	});
}

bool
PgArgListHasVolatile(const ::List *args)
{
	if (args == nullptr)
		return false;
	const ListCell *lc = nullptr;
	foreach(lc, args)
	{
		::Node *an = static_cast<::Node *>(lfirst(lc));
		if (an != nullptr && PgNodeHasLiveVolatile(an))
			return true;
	}
	return false;
}

static ::Node *
SubstTopCaseTestMutator(::Node *node, void *ctx)
{
	if (node == nullptr)
		return nullptr;
	if (IsA(node, CaseTestExpr))
		return static_cast<::Node *>(copyObjectImpl(ctx));
	if (IsA(node, CaseExpr) && reinterpret_cast<CaseExpr *>(node)->arg != nullptr)
	{
		auto *ce = static_cast<CaseExpr *>(copyObjectImpl(node));
		ce->arg = reinterpret_cast<Expr *>(
			SubstTopCaseTestMutator(reinterpret_cast<::Node *>(ce->arg), ctx));
		return reinterpret_cast<::Node *>(ce);
	}
	return PG_YAAP_EXPR_TREE_MUTATOR(node, SubstTopCaseTestMutator, ctx);
}

bool
TryEvalStaticPgBool3Val(const ::Node *n,
						bool &out_isnull,
						bool &out_truth,
						const ::Node *case_arg)
{
	out_isnull = false;
	out_truth = false;
	if (n == nullptr)
		return false;
	bool allow_ct = (case_arg != nullptr);
	const bool blocked = InvokePgKernelCall([n, case_arg, &allow_ct]() {
		if (ContainsPgRuntimeOrSublinkWalker(const_cast<::Node *>(n), &allow_ct) ||
			contain_volatile_functions(const_cast<::Node *>(n)))
			return true;
		return case_arg != nullptr &&
			   (ContainsPgRuntimeOrSublinkWalker(const_cast<::Node *>(case_arg), nullptr) ||
				contain_volatile_functions(const_cast<::Node *>(case_arg)));
	});
	if (blocked)
		return false;

	bool got_bool = false;
	ErrorData *rethrow_edata = nullptr;
	const bool ok = RunInPgPlannerSandbox(
		"yaap_bool_when_probe",
		[&](MemoryContext /*saved_mcxt*/) {
			::Node *target = const_cast<::Node *>(n);
			if (case_arg != nullptr)
			{
				::Node *farg = eval_const_expressions(nullptr, const_cast<::Node *>(case_arg));
				if (farg == nullptr || !IsA(farg, Const))
					return;
				target = SubstTopCaseTestMutator(target, farg);
			}
			::Node *folded = eval_const_expressions(nullptr, target);
			if (folded != nullptr && IsA(folded, Const) &&
				reinterpret_cast<const Const *>(folded)->consttype == BOOLOID)
			{
				const auto *con = reinterpret_cast<const Const *>(folded);
				out_isnull = con->constisnull;
				out_truth = (!con->constisnull && DatumGetBool(con->constvalue));
				got_bool = true;
			}
		},
		&rethrow_edata);
	if (rethrow_edata != nullptr)
		throw yaap::postgres::PgKernelErrorException(rethrow_edata);
	return ok && got_bool;
}

bool
TryEvalStaticPgBoolWhen(const ::Node *n, bool &out_truth, const ::Node *case_arg)
{
	bool is_null = false;
	if (!TryEvalStaticPgBool3Val(n, is_null, out_truth, case_arg))
		return false;
	if (is_null)
		out_truth = false;
	return true;
}

bool
TryEvalStaticPgNonNullConst(const ::Node *n)
{
	if (n == nullptr)
		return false;
	const ::Node *unwrapped = n;
	while (unwrapped != nullptr && IsA(unwrapped, RelabelType))
		unwrapped = reinterpret_cast<const ::Node *>(reinterpret_cast<const RelabelType *>(unwrapped)->arg);
	if (unwrapped != nullptr && IsA(unwrapped, Const))
		return !reinterpret_cast<const Const *>(unwrapped)->constisnull;
	if (InvokePgKernelCall([n]() {
			return ContainsPgRuntimeOrSublinkWalker(const_cast<::Node *>(n), nullptr) ||
				   contain_volatile_functions(const_cast<::Node *>(n));
		}))
		return false;
	bool non_null = false;
	ErrorData *rethrow_edata = nullptr;
	const bool ok = RunInPgPlannerSandbox(
		"yaap_nonnull_const_probe",
		[&](MemoryContext /*saved_mcxt*/) {
			::Node *f = eval_const_expressions(nullptr, const_cast<::Node *>(n));
			non_null = (f != nullptr && IsA(f, Const) && !reinterpret_cast<const Const *>(f)->constisnull);
		},
		&rethrow_edata);
	if (rethrow_edata != nullptr)
		throw yaap::postgres::PgKernelErrorException(rethrow_edata);
	return ok && non_null;
}

}  // namespace yaap::postgres::binder_detail
