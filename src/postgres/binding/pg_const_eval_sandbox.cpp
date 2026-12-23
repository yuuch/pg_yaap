#include "postgres/binding/pg_const_eval_sandbox.hpp"
#include "postgres/compat/pg_planner_sandbox.hpp"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/functions/prosupport_validator.hpp"

extern "C" {
#include "utils/fmgroids.h"
}

#include <cctype>
#include <unordered_map>

namespace yaap::postgres::binder_detail {

bool
PgNumericDatumFits128Bit(Datum raw_datum, bool allow_bounded_scale_round)
{
	const struct varlena *raw_vl =
		reinterpret_cast<const struct varlena *>(DatumGetPointer(raw_datum));
	if (raw_vl == nullptr)
		return true;
	struct varlena *packed = VARATT_IS_EXTENDED(raw_vl)
		? InvokePgKernelCall([&]() {
			  return pg_detoast_datum_packed(const_cast<struct varlena *>(raw_vl));
		  })
		: const_cast<struct varlena *>(raw_vl);
	struct Guard {
		const struct varlena *raw;
		struct varlena *det;
		~Guard()
		{
			if (det != nullptr && det != raw)
				InvokePgKernelCall([p = det]() { pfree(p); });
		}
	} guard{raw_vl, packed};

	if (PgNumericIsSpecial(packed))
		return true;
	const int dscale = PgNumericDscale(packed);
	if (dscale < 0)
		return false;
	if (dscale > 18)
	{
		if (!allow_bounded_scale_round)
			return false;
		/*
		 * In bounded numeric_mode, immutable constant expressions such as
		 * 2.0/3.0 or 95/100.0 fold under PG eval_const_expressions to
		 * dscale=20 even though the result fits comfortably in DECIMAL(38,18)
		 * once rounded to the 18-digit scale cap.  Verify that the rounded
		 * magnitude still fits 128-bit so genuine overflow falls back to PG.
		 */
		return InvokePgKernelCall([&]() -> bool {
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
			return fits;
		});
	}
	const int eff_scale = std::max(yaap::core::kDefaultNumericScale, dscale);
	yaap::core::NumericWideInt wide_val = 0;
	return TryFastNumericToScaledWideInt(PointerGetDatum(packed), eff_scale, &wide_val);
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
		return !InvokePgKernelCall([dt = ctd->resulttype]() { return DomainHasConstraints(dt); }) &&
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
		const char provol = InvokePgKernelCall([fid = fe->funcid]() { return func_volatile(fid); });
		if (!(provol == PROVOLATILE_IMMUTABLE ||
			  (allow_builtin_stable && provol == PROVOLATILE_STABLE && fe->funcid < FirstNormalObjectId)))
			return false;
		const ListCell *lc = nullptr;
		foreach(lc, fe->args)
		{
			if (!PgNodeIsImmutableConstTree(
					static_cast<const ::Node *>(lfirst(lc)),
					allow_builtin_stable,
					depth + 1,
					node_budget))
				return false;
		}
		return true;
	}
	if (IsA(n, OpExpr) || IsA(n, DistinctExpr))
	{
		const auto *oe = reinterpret_cast<const OpExpr *>(n);
		if (oe->opretset)
			return false;
		Oid opfid = oe->opfuncid;
		if (!OidIsValid(opfid))
			opfid = InvokePgKernelCall([opno = oe->opno]() { return get_opcode(opno); });
		if (!OidIsValid(opfid))
			return false;
		const char provol = InvokePgKernelCall([opfid]() { return func_volatile(opfid); });
		if (!(provol == PROVOLATILE_IMMUTABLE ||
			  (allow_builtin_stable && provol == PROVOLATILE_STABLE && opfid < FirstNormalObjectId)))
			return false;
		const ListCell *lc = nullptr;
		foreach(lc, oe->args)
		{
			if (!PgNodeIsImmutableConstTree(
					static_cast<const ::Node *>(lfirst(lc)),
					allow_builtin_stable,
					depth + 1,
					node_budget))
				return false;
		}
		return true;
	}
	if (IsA(n, NullIfExpr))
	{
		const auto *nie = reinterpret_cast<const NullIfExpr *>(n);
		if (nie->opretset)
			return false;
		Oid opfid = nie->opfuncid;
		if (!OidIsValid(opfid))
			opfid = InvokePgKernelCall([opno = nie->opno]() { return get_opcode(opno); });
		if (!OidIsValid(opfid))
			return false;
		const char provol = InvokePgKernelCall([opfid]() { return func_volatile(opfid); });
		if (!(provol == PROVOLATILE_IMMUTABLE ||
			  (allow_builtin_stable && provol == PROVOLATILE_STABLE && opfid < FirstNormalObjectId)))
			return false;
		const ListCell *lc = nullptr;
		foreach(lc, nie->args)
		{
			if (!PgNodeIsImmutableConstTree(
					static_cast<const ::Node *>(lfirst(lc)), allow_builtin_stable, depth + 1))
				return false;
		}
		return true;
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
	if (IsA(n, CoalesceExpr))
	{
		const auto *ce = reinterpret_cast<const CoalesceExpr *>(n);
		const ListCell *lc = nullptr;
		foreach(lc, ce->args)
		{
			if (!PgNodeIsImmutableConstTree(
					static_cast<const ::Node *>(lfirst(lc)), allow_builtin_stable, depth + 1))
				return false;
		}
		return true;
	}
	if (IsA(n, BoolExpr))
	{
		const auto *be = reinterpret_cast<const BoolExpr *>(n);
		const ListCell *lc = nullptr;
		foreach(lc, be->args)
		{
			if (!PgNodeIsImmutableConstTree(
					static_cast<const ::Node *>(lfirst(lc)), allow_builtin_stable, depth + 1))
				return false;
		}
		return true;
	}
	if (IsA(n, NullTest))
	{
		const auto *nt = reinterpret_cast<const NullTest *>(n);
		return !nt->argisrow &&
			   PgNodeIsImmutableConstTree(
				   reinterpret_cast<const ::Node *>(nt->arg), allow_builtin_stable, depth + 1);
	}
	if (IsA(n, BooleanTest))
	{
		const auto *bt = reinterpret_cast<const BooleanTest *>(n);
		return PgNodeIsImmutableConstTree(
			reinterpret_cast<const ::Node *>(bt->arg), allow_builtin_stable, depth + 1);
	}
	return false;
}

bool
PgArgListIsAllConsts(const ::List *args,
					 bool allow_builtin_stable,
					 int max_nodes)
{
	if (args == nullptr)
		return true;
	int budget = max_nodes;
	int *budget_ptr = (max_nodes < std::numeric_limits<int>::max()) ? &budget : nullptr;
	const ListCell *lc = nullptr;
	foreach(lc, args)
	{
		if (!PgNodeIsImmutableConstTree(
				static_cast<const ::Node *>(lfirst(lc)),
				allow_builtin_stable,
				0,
				budget_ptr))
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

/* Pure-C variant for callers already executing inside an isolated PG_TRY()
 * scratch context (e.g. VerifyImmutableConstNumericFits128Bit), avoiding
 * throwing a C++ PgKernelErrorException across an active PG_TRY() frame. */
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
	if (object_aclcheck(ProcedureRelationId, fn_oid, GetUserId(), ACL_EXECUTE) != ACLCHECK_OK)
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

::Node *
FoldAndVerifyConstNodeBottomUp(const ::Node *n,
							   bool allow_scale_round,
							   bool allow_builtin_stable,
							   bool &fits_128)
{
	if (n == nullptr || !fits_128)
		return nullptr;
	if (IsA(n, Const))
		return static_cast<::Node *>(copyObjectImpl(n));

	auto is_numeric_or_numeric_domain = [](Oid oid) -> bool {
		if (oid == NUMERICOID)
			return true;
		if (oid < FirstNormalObjectId)
			return false;
		return getBaseType(oid) == NUMERICOID;
	};

	auto check_folded_numeric = [&](::Node *folded) {
		if (folded != nullptr && IsA(folded, Const))
		{
			const Const *con = reinterpret_cast<const Const *>(folded);
			if (!con->constisnull && is_numeric_or_numeric_domain(con->consttype) &&
				!PgNumericDatumFits128BitInPgTry(con->constvalue, allow_scale_round))
			{
				fits_128 = false;
			}
		}
	};

	if (IsA(n, RelabelType))
	{
		const auto *rt = reinterpret_cast<const RelabelType *>(n);
		::Node *child = FoldAndVerifyConstNodeBottomUp(
			reinterpret_cast<const ::Node *>(rt->arg), allow_scale_round, allow_builtin_stable, fits_128);
		if (!fits_128 || child == nullptr)
			return nullptr;
		RelabelType *shallow = makeNode(RelabelType);
		*shallow = *rt;
		shallow->arg = reinterpret_cast<Expr *>(child);
		::Node *folded = EvalShallowConstOrStableNode(reinterpret_cast<::Node *>(shallow), allow_builtin_stable);
		check_folded_numeric(folded);
		return folded;
	}
	if (IsA(n, CoerceToDomain))
	{
		const auto *ctd = reinterpret_cast<const CoerceToDomain *>(n);
		::Node *child = FoldAndVerifyConstNodeBottomUp(
			reinterpret_cast<const ::Node *>(ctd->arg), allow_scale_round, allow_builtin_stable, fits_128);
		if (!fits_128 || child == nullptr)
			return nullptr;
		CoerceToDomain *shallow = makeNode(CoerceToDomain);
		*shallow = *ctd;
		shallow->arg = reinterpret_cast<Expr *>(child);
		::Node *folded = EvalShallowConstOrStableNode(reinterpret_cast<::Node *>(shallow), allow_builtin_stable);
		check_folded_numeric(folded);
		return folded;
	}
	if (IsA(n, CoerceViaIO))
	{
		const auto *cio = reinterpret_cast<const CoerceViaIO *>(n);
		::Node *child = FoldAndVerifyConstNodeBottomUp(
			reinterpret_cast<const ::Node *>(cio->arg), allow_scale_round, allow_builtin_stable, fits_128);
		if (!fits_128 || child == nullptr)
			return nullptr;
		CoerceViaIO *shallow = makeNode(CoerceViaIO);
		*shallow = *cio;
		shallow->arg = reinterpret_cast<Expr *>(child);
		::Node *folded = EvalShallowConstOrStableNode(reinterpret_cast<::Node *>(shallow), allow_builtin_stable);
		check_folded_numeric(folded);
		return folded;
	}
	if (IsA(n, FuncExpr))
	{
		const auto *fe = reinterpret_cast<const FuncExpr *>(n);
		::List *folded_args = NIL;
		const ListCell *lc = nullptr;
		foreach(lc, fe->args)
		{
			::Node *fa = FoldAndVerifyConstNodeBottomUp(
				static_cast<const ::Node *>(lfirst(lc)), allow_scale_round, allow_builtin_stable, fits_128);
			if (!fits_128 || fa == nullptr)
				return nullptr;
			folded_args = lappend(folded_args, fa);
		}
		FuncExpr *shallow = makeNode(FuncExpr);
		*shallow = *fe;
		shallow->args = folded_args;
		::Node *folded = EvalShallowConstOrStableNode(reinterpret_cast<::Node *>(shallow), allow_builtin_stable);
		check_folded_numeric(folded);
		return folded;
	}
	if (IsA(n, OpExpr))
	{
		const auto *oe = reinterpret_cast<const OpExpr *>(n);
		::List *folded_args = NIL;
		const ListCell *lc = nullptr;
		foreach(lc, oe->args)
		{
			::Node *fa = FoldAndVerifyConstNodeBottomUp(
				static_cast<const ::Node *>(lfirst(lc)), allow_scale_round, allow_builtin_stable, fits_128);
			if (!fits_128 || fa == nullptr)
				return nullptr;
			folded_args = lappend(folded_args, fa);
		}
		OpExpr *shallow = makeNode(OpExpr);
		*shallow = *oe;
		shallow->args = folded_args;
		::Node *folded = EvalShallowConstOrStableNode(reinterpret_cast<::Node *>(shallow), allow_builtin_stable);
		check_folded_numeric(folded);
		return folded;
	}
	if (IsA(n, NullIfExpr))
	{
		const auto *nie = reinterpret_cast<const NullIfExpr *>(n);
		::List *folded_args = NIL;
		const ListCell *lc = nullptr;
		foreach(lc, nie->args)
		{
			::Node *fa = FoldAndVerifyConstNodeBottomUp(
				static_cast<const ::Node *>(lfirst(lc)), allow_scale_round, allow_builtin_stable, fits_128);
			if (!fits_128 || fa == nullptr)
				return nullptr;
			folded_args = lappend(folded_args, fa);
		}
		NullIfExpr *shallow = makeNode(NullIfExpr);
		*shallow = *nie;
		shallow->args = folded_args;
		::Node *folded = EvalShallowConstOrStableNode(reinterpret_cast<::Node *>(shallow), allow_builtin_stable);
		check_folded_numeric(folded);
		return folded;
	}
	if (IsA(n, CaseExpr))
	{
		const auto *ce = reinterpret_cast<const CaseExpr *>(n);
		if (ce->arg == nullptr)
		{
			::List *folded_whens = NIL;
			const ListCell *lc = nullptr;
			foreach(lc, ce->args)
			{
				const auto *cw = static_cast<const CaseWhen *>(lfirst(lc));
				::Node *fe = FoldAndVerifyConstNodeBottomUp(
					reinterpret_cast<const ::Node *>(cw->expr), allow_scale_round, allow_builtin_stable, fits_128);
				if (!fits_128 || fe == nullptr)
					return nullptr;
				::Node *fr = FoldAndVerifyConstNodeBottomUp(
					reinterpret_cast<const ::Node *>(cw->result), allow_scale_round, allow_builtin_stable, fits_128);
				if (!fits_128 || fr == nullptr)
					return nullptr;
				CaseWhen *sw = makeNode(CaseWhen);
				*sw = *cw;
				sw->expr = reinterpret_cast<Expr *>(fe);
				sw->result = reinterpret_cast<Expr *>(fr);
				folded_whens = lappend(folded_whens, sw);
			}
			::Node *fdef = nullptr;
			if (ce->defresult != nullptr)
			{
				fdef = FoldAndVerifyConstNodeBottomUp(
					reinterpret_cast<const ::Node *>(ce->defresult), allow_scale_round, allow_builtin_stable, fits_128);
				if (!fits_128 || fdef == nullptr)
					return nullptr;
			}
			CaseExpr *shallow = makeNode(CaseExpr);
			*shallow = *ce;
			shallow->args = folded_whens;
			shallow->defresult = reinterpret_cast<Expr *>(fdef);
			::Node *folded = EvalShallowConstOrStableNode(reinterpret_cast<::Node *>(shallow), allow_builtin_stable);
			check_folded_numeric(folded);
			return folded;
		}
	}
	if (IsA(n, CoalesceExpr))
	{
		const auto *ce = reinterpret_cast<const CoalesceExpr *>(n);
		::List *folded_args = NIL;
		const ListCell *lc = nullptr;
		foreach(lc, ce->args)
		{
			::Node *fa = FoldAndVerifyConstNodeBottomUp(
				static_cast<const ::Node *>(lfirst(lc)), allow_scale_round, allow_builtin_stable, fits_128);
			if (!fits_128 || fa == nullptr)
				return nullptr;
			folded_args = lappend(folded_args, fa);
		}
		CoalesceExpr *shallow = makeNode(CoalesceExpr);
		*shallow = *ce;
		shallow->args = folded_args;
		::Node *folded = EvalShallowConstOrStableNode(reinterpret_cast<::Node *>(shallow), allow_builtin_stable);
		check_folded_numeric(folded);
		return folded;
	}
	if (IsA(n, BoolExpr))
	{
		const auto *be = reinterpret_cast<const BoolExpr *>(n);
		::List *folded_args = NIL;
		const ListCell *lc = nullptr;
		foreach(lc, be->args)
		{
			::Node *fa = FoldAndVerifyConstNodeBottomUp(
				static_cast<const ::Node *>(lfirst(lc)), allow_scale_round, allow_builtin_stable, fits_128);
			if (!fits_128 || fa == nullptr)
				return nullptr;
			folded_args = lappend(folded_args, fa);
		}
		BoolExpr *shallow = makeNode(BoolExpr);
		*shallow = *be;
		shallow->args = folded_args;
		::Node *folded = EvalShallowConstOrStableNode(reinterpret_cast<::Node *>(shallow), allow_builtin_stable);
		check_folded_numeric(folded);
		return folded;
	}
	if (IsA(n, NullTest))
	{
		const auto *nt = reinterpret_cast<const NullTest *>(n);
		::Node *fa = FoldAndVerifyConstNodeBottomUp(
			reinterpret_cast<const ::Node *>(nt->arg), allow_scale_round, allow_builtin_stable, fits_128);
		if (!fits_128 || fa == nullptr)
			return nullptr;
		NullTest *shallow = makeNode(NullTest);
		*shallow = *nt;
		shallow->arg = reinterpret_cast<Expr *>(fa);
		::Node *folded = EvalShallowConstOrStableNode(reinterpret_cast<::Node *>(shallow), allow_builtin_stable);
		check_folded_numeric(folded);
		return folded;
	}
	if (IsA(n, BooleanTest))
	{
		const auto *bt = reinterpret_cast<const BooleanTest *>(n);
		::Node *fa = FoldAndVerifyConstNodeBottomUp(
			reinterpret_cast<const ::Node *>(bt->arg), allow_scale_round, allow_builtin_stable, fits_128);
		if (!fits_128 || fa == nullptr)
			return nullptr;
		BooleanTest *shallow = makeNode(BooleanTest);
		*shallow = *bt;
		shallow->arg = reinterpret_cast<Expr *>(fa);
		::Node *folded = EvalShallowConstOrStableNode(reinterpret_cast<::Node *>(shallow), allow_builtin_stable);
		check_folded_numeric(folded);
		return folded;
	}
	::Node *copied = static_cast<::Node *>(copyObjectImpl(n));
	::Node *folded = EvalShallowConstOrStableNode(copied, allow_builtin_stable);
	check_folded_numeric(folded);
	return folded;
}

static bool
ContainsPgRuntimeOrSublinkWalker(::Node *node, void *context)
{
	if (node == nullptr)
		return false;
	if (IsA(node, Var) || IsA(node, SubLink) || IsA(node, Param) ||
		IsA(node, CaseTestExpr) || IsA(node, Aggref) || IsA(node, WindowFunc) ||
		IsA(node, GroupingFunc))
		return true;
	return expression_tree_walker(node, ContainsPgRuntimeOrSublinkWalker, context);
}

bool
ContainsPgSubLinkOnlyWalker(::Node *node, void *context)
{
	if (node == nullptr)
		return false;
	if (IsA(node, SubLink))
		return true;
	return expression_tree_walker(node, ContainsPgSubLinkOnlyWalker, context);
}

FoldedPgConstCopy
FoldAndCopyConstNodeInPgTry(::Node *pg_expr,
							bool allow_scale_round,
							bool allow_builtin_stable)
{
	FoldedPgConstCopy out{};
	volatile bool eval_ok = false;
	volatile bool fits_128 = true;
	volatile bool got_const = false;
	volatile Oid out_type = InvalidOid;
	volatile int32 out_typmod = -1;
	volatile Oid out_coll = InvalidOid;
	volatile Datum out_datum = static_cast<Datum>(0);
	volatile bool out_isnull = false;
	volatile bool out_byval = true;
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	MemoryContext volatile tmp_mcxt = nullptr;
	ResourceOwner volatile saved_resowner = CurrentResourceOwner;
	ResourceOwner volatile tmp_resowner = nullptr;
	ErrorData *volatile rethrow_edata = nullptr;
	::Node *volatile raw_expr = pg_expr;
	PG_TRY();
	{
		tmp_mcxt = AllocSetContextCreate(
			saved_mcxt, "yaap_const_fold", ALLOCSET_SMALL_SIZES);
		tmp_resowner = ResourceOwnerCreate(saved_resowner, "yaap_const_fold");
		CurrentResourceOwner = tmp_resowner;
		MemoryContextSwitchTo(tmp_mcxt);
		bool local_fits = true;
		::Node *folded = FoldAndVerifyConstNodeBottomUp(
			raw_expr, allow_scale_round, allow_builtin_stable, local_fits);
		fits_128 = local_fits;
		if (local_fits && folded != nullptr && IsA(folded, Const))
		{
			const Const *con = reinterpret_cast<const Const *>(folded);
			MemoryContextSwitchTo(saved_mcxt);
			out_type = con->consttype;
			out_typmod = con->consttypmod;
			out_coll = con->constcollid;
			out_isnull = con->constisnull;
			out_byval = con->constbyval;
			out_datum = (!con->constisnull && !con->constbyval)
				? datumCopy(con->constvalue, con->constbyval, con->constlen)
				: con->constvalue;
			got_const = true;
		}
		MemoryContextSwitchTo(saved_mcxt);
		CurrentResourceOwner = saved_resowner;
		ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_BEFORE_LOCKS, false, false);
		ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_LOCKS, false, false);
		ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_AFTER_LOCKS, false, false);
		ResourceOwnerDelete(tmp_resowner);
		tmp_resowner = nullptr;
		MemoryContextDelete(tmp_mcxt);
		tmp_mcxt = nullptr;
		eval_ok = true;
	}
	PG_CATCH();
	{
		const int errcode_val = geterrcode();
		if (errcode_val == ERRCODE_QUERY_CANCELED ||
			errcode_val == ERRCODE_ADMIN_SHUTDOWN ||
			errcode_val == ERRCODE_OUT_OF_MEMORY)
		{
			MemoryContextSwitchTo(TopMemoryContext);
			rethrow_edata = CopyErrorData();
		}
		CurrentResourceOwner = saved_resowner;
		MemoryContextSwitchTo(saved_mcxt);
		FlushErrorState();
		if (tmp_resowner != nullptr)
		{
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_BEFORE_LOCKS, false, false);
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_LOCKS, false, false);
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_AFTER_LOCKS, false, false);
			ResourceOwnerDelete(tmp_resowner);
			tmp_resowner = nullptr;
		}
		if (tmp_mcxt != nullptr)
		{
			MemoryContextDelete(tmp_mcxt);
			tmp_mcxt = nullptr;
		}
		eval_ok = false;
	}
	PG_END_TRY();
	if (rethrow_edata != nullptr)
		throw yaap::postgres::PgKernelErrorException(rethrow_edata);

	out.eval_ok = eval_ok;
	out.fits_128 = fits_128;
	out.got_const = got_const;
	out.type = out_type;
	out.typmod = out_typmod;
	out.coll = out_coll;
	out.datum = out_datum;
	out.isnull = out_isnull;
	out.byval = out_byval;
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
		return !DomainHasConstraints(ctd->resulttype) &&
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

bool TryEvalStaticPgBoolWhen(const ::Node *n, bool &out_truth);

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

static bool
TryEvalStaticPgBool3Val(const ::Node *n,
						bool &out_is_null,
						bool &out_val,
						bool &out_skipped_unknown)
{
	if (n == nullptr)
		return false;
	if (IsA(n, RelabelType))
		return TryEvalStaticPgBool3Val(
			reinterpret_cast<const ::Node *>(reinterpret_cast<const ::RelabelType *>(n)->arg),
			out_is_null, out_val, out_skipped_unknown);
	if (IsA(n, Const))
	{
		const auto *c = reinterpret_cast<const ::Const *>(n);
		if (c->constisnull)
		{
			out_is_null = true;
			out_val = false;
			return true;
		}
		if (c->consttype != BOOLOID)
			return false;
		out_is_null = false;
		out_val = DatumGetBool(c->constvalue);
		return true;
	}
	if (IsA(n, Boolean))
	{
		out_is_null = false;
		out_val = reinterpret_cast<const ::Boolean *>(n)->boolval;
		return true;
	}
	if (IsA(n, BoolExpr))
	{
		const auto *be = reinterpret_cast<const ::BoolExpr *>(n);
		if (be->boolop == NOT_EXPR)
		{
			if (list_length(be->args) != 1)
				return false;
			bool cn = false, cv = false;
			if (!TryEvalStaticPgBool3Val(
					static_cast<const ::Node *>(linitial(be->args)),
					cn, cv, out_skipped_unknown))
				return false;
			out_is_null = cn;
			out_val = cn ? false : !cv;
			return true;
		}
		if ((be->boolop != AND_EXPR && be->boolop != OR_EXPR) || be->args == NIL)
			return false;
		const bool is_and = (be->boolop == AND_EXPR);
		bool saw_null = false;
		bool saw_short = false;
		bool has_unknown = false;
		bool any_const_only_unknown = false;
		bool child_skipped = false;
		const ListCell *lc = nullptr;
		foreach(lc, be->args)
		{
			const ::Node *sub = static_cast<const ::Node *>(lfirst(lc));
			bool cn = false, cv = false, sub_skip = false;
			if (!TryEvalStaticPgBool3Val(sub, cn, cv, sub_skip))
			{
				has_unknown = true;
				const bool has_runtime_or_sublink = InvokePgKernelCall([sub]() {
					return ContainsPgRuntimeOrSublinkWalker(const_cast<::Node *>(sub), nullptr);
				});
				if (!has_runtime_or_sublink)
					any_const_only_unknown = true;
				continue;
			}
			if (sub_skip)
				child_skipped = true;
			if (cn)
				saw_null = true;
			else if (cv == !is_and)
				saw_short = true;
		}
		if (saw_short && !any_const_only_unknown)
		{
			if (has_unknown || child_skipped)
				out_skipped_unknown = true;
			out_is_null = false;
			out_val = !is_and;
			return true;
		}
		if (has_unknown || any_const_only_unknown)
			return false;
		if (child_skipped)
			out_skipped_unknown = true;
		if (saw_null)
		{
			out_is_null = true;
			out_val = false;
			return true;
		}
		out_is_null = false;
		out_val = is_and;
		return true;
	}
	return false;
}

bool
TryEvalStaticPgBoolWhen(const ::Node *n, bool &out_truth)
{
	bool is_null = false;
	bool val = false;
	bool skipped_unknown = false;
	if (!TryEvalStaticPgBool3Val(n, is_null, val, skipped_unknown))
		return false;
	if (skipped_unknown &&
		InvokePgKernelCall([n]() { return contain_volatile_functions(const_cast<::Node *>(n)); }))
		return false;
	out_truth = (!is_null && val);
	return true;
}

static bool
ExprIsDeterministicForBoolShortCircuit(const yaap::Expression *e) noexcept
{
	if (e == nullptr)
		return true;
	switch (e->type)
	{
		case yaap::ExpressionType::BOUND_CONSTANT:
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		case yaap::ExpressionType::BOUND_PARAM:
			return true;
		case yaap::ExpressionType::BOUND_CAST:
		{
			const auto *cast = static_cast<const yaap::BoundCastExpression *>(e);
			if (cast->bound_fn.IsValid() && !cast->bound_fn.properties.deterministic)
				return false;
			return ExprIsDeterministicForBoolShortCircuit(cast->child.get());
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			const auto *conj = static_cast<const yaap::BoundConjunctionExpression *>(e);
			for (const auto &ch : conj->children)
				if (!ExprIsDeterministicForBoolShortCircuit(ch.get()))
					return false;
			return true;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto *c = static_cast<const yaap::BoundCaseExpression *>(e);
			for (const auto &chk : c->case_checks)
			{
				if (!ExprIsDeterministicForBoolShortCircuit(chk.when_expr.get()) ||
					!ExprIsDeterministicForBoolShortCircuit(chk.then_expr.get()))
					return false;
			}
			return ExprIsDeterministicForBoolShortCircuit(c->else_expr.get());
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(e);
			if (fn->bound_fn.IsValid() && !fn->bound_fn.properties.deterministic)
				return false;
			for (const auto &ch : fn->children)
				if (!ExprIsDeterministicForBoolShortCircuit(ch.get()))
					return false;
			return ExprIsDeterministicForBoolShortCircuit(fn->filter_expr.get());
		}
		default:
			return false;
	}
}

bool
TryEvalStaticBool3Val(const yaap::Expression *cond, bool &out_is_null, bool &out_val) noexcept
{
	if (cond == nullptr)
		return false;
	if (cond->type == yaap::ExpressionType::BOUND_CONSTANT)
	{
		const auto *c = static_cast<const yaap::BoundConstantExpression *>(cond);
		if (c->IsNull())
		{
			out_is_null = true;
			out_val = false;
			return true;
		}
		if (c->return_type.id != LogicalTypeId::BOOLEAN)
			return false;
		if (c->val.HasInt64())
		{
			out_is_null = false;
			out_val = (c->val.GetInt64() != 0);
			return true;
		}
		const std::string &t = c->Text();
		if (t == "true" || t == "TRUE" || t == "t" || t == "1")
		{
			out_is_null = false;
			out_val = true;
			return true;
		}
		if (t == "false" || t == "FALSE" || t == "f" || t == "0")
		{
			out_is_null = false;
			out_val = false;
			return true;
		}
		return false;
	}
	if (cond->type == yaap::ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const yaap::BoundConjunctionExpression *>(cond);
		if (conj->conjunction_kind == yaap::ConjunctionKind::NOT)
		{
			if (conj->children.size() != 1)
				return false;
			bool cn = false, cv = false;
			if (!TryEvalStaticBool3Val(conj->children[0].get(), cn, cv))
				return false;
			out_is_null = cn;
			out_val = cn ? false : !cv;
			return true;
		}
		if (conj->children.empty())
			return false;
		const bool is_and = (conj->conjunction_kind == yaap::ConjunctionKind::AND);
		bool saw_null = false;
		bool saw_short = false;
		bool has_unknown = false;
		bool all_unknown_deterministic = true;
		for (const auto &ch : conj->children)
		{
			bool cn = false, cv = false;
			if (!TryEvalStaticBool3Val(ch.get(), cn, cv))
			{
				has_unknown = true;
				if (!ExprIsDeterministicForBoolShortCircuit(ch.get()))
					all_unknown_deterministic = false;
				continue;
			}
			if (cn)
				saw_null = true;
			else if (cv == !is_and)
				saw_short = true;
		}
		if (saw_short && all_unknown_deterministic)
		{
			out_is_null = false;
			out_val = !is_and;
			return true;
		}
		if (has_unknown)
			return false;
		if (saw_null)
		{
			out_is_null = true;
			out_val = false;
			return true;
		}
		out_is_null = false;
		out_val = is_and;
		return true;
	}
	return false;
}

bool
TryEvalStaticBoolWhen(const yaap::Expression *cond, bool &out_truth) noexcept
{
	bool is_null = false;
	bool val = false;
	if (!TryEvalStaticBool3Val(cond, is_null, val))
		return false;
	out_truth = (!is_null && val);
	return true;
}

bool
TryFoldDateIntervalConst(const char *date_str,
						 const char *interval_str,
						 bool is_add,
						 Oid &out_type_oid,
						 Datum &out_datum)
{
	Oid result_oid = InvalidOid;
	Datum result_datum = (Datum) 0;
	bool ok = false;
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	const char *volatile dstr = date_str;
	const char *volatile istr = interval_str;
	const bool volatile add_flag = is_add;

	PG_TRY();
	{
		Datum d = DirectFunctionCall1(date_in, CStringGetDatum(const_cast<char *>(dstr)));
		Datum iv = DirectFunctionCall3(interval_in,
									   CStringGetDatum(const_cast<char *>(istr)),
									   InvalidOid,
									   -1);
		/*
		 * The type of date +/- interval is timestamp whatever the value is.  A
		 * midnight result used to be folded to a date instead, and everything
		 * that goes by the operator's declared type read the day number as
		 * microseconds: `select date '2020-01-02' + interval '1 day'` printed
		 * `2000-01-01 00:00:00.007307`.
		 */
		result_oid = TIMESTAMPOID;
		result_datum = add_flag
			? DirectFunctionCall2(date_pl_interval, d, iv)
			: DirectFunctionCall2(date_mi_interval, d, iv);
		ok = true;
	}
	PG_CATCH();
	{
		MemoryContextSwitchTo(saved_mcxt);
		FlushErrorState();
		ok = false;
	}
	PG_END_TRY();
	if (!ok)
		return false;
	out_type_oid = result_oid;
	out_datum = result_datum;
	return true;
}

bool
TryFoldDateIntConst(const char *date_str, int64_t days_in, bool is_add, Datum &out_datum)
{
	const volatile int64_t days = days_in;
	if (days < std::numeric_limits<int32_t>::min() ||
		days > std::numeric_limits<int32_t>::max())
		return false;
	const volatile int64_t signed_delta = is_add ? days : -days;
	if (signed_delta < std::numeric_limits<int32_t>::min() ||
		signed_delta > std::numeric_limits<int32_t>::max())
		return false;

	volatile Datum result_datum = (Datum) 0;
	volatile bool ok = false;
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	const volatile int32 delta = static_cast<int32>(signed_delta);
	const char *volatile dstr = date_str;

	PG_TRY();
	{
		Datum d = DirectFunctionCall1(date_in, CStringGetDatum(const_cast<char *>(dstr)));
		result_datum = DirectFunctionCall2(date_pli, d, Int32GetDatum(delta));
		ok = true;
	}
	PG_CATCH();
	{
		MemoryContextSwitchTo(saved_mcxt);
		FlushErrorState();
		ok = false;
	}
	PG_END_TRY();
	if (!ok)
		return false;
	out_datum = result_datum;
	return true;
}

}  // namespace yaap::postgres::binder_detail
