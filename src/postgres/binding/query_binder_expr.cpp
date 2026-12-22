#include "postgres/binding/query_binder_internal.hpp"
#include "postgres/compat/pg_planner_sandbox.hpp"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/functions/prosupport_validator.hpp"

extern "C" {
#include "utils/fmgroids.h"
}


#include <cctype>
#include <unordered_map>

namespace yaap::postgres {

using namespace binder_detail;

namespace {

inline Oid
SafeExprType(const ::Node *expr)
{
	return InvokePgKernelCall([expr]() { return exprType(expr); });
}

inline int32
SafeExprTypmod(const ::Node *expr)
{
	return InvokePgKernelCall([expr]() { return exprTypmod(expr); });
}

inline Oid
SafeExprCollation(const ::Node *expr)
{
	return InvokePgKernelCall([expr]() { return exprCollation(expr); });
}

inline std::string
LookupOpNameStr(Oid opno)
{
	ScopedPallocPtr<char> nm(InvokePgKernelCall([&]() { return get_opname(opno); }));
	if (!nm)
		return "";
	return std::string(nm.get());
}

inline LogicalType
ReconcileUntypedDecimalBranches(const LogicalType &base_ret,
								const std::vector<const yaap::Expression *> &branches)
{
	if (base_ret.id != yaap::core::LogicalTypeId::DECIMAL)
		return base_ret;
	bool saw_dec = false;
	int8_t max_scale = 0;
	uint8_t max_prec = 0;
	int max_int_digits = 0;
	for (const yaap::Expression *b : branches)
	{
		if (b != nullptr && b->return_type.id == yaap::core::LogicalTypeId::DECIMAL)
		{
			if (b->type == yaap::ExpressionType::BOUND_CONSTANT &&
				static_cast<const yaap::BoundConstantExpression *>(b)->IsNull() &&
				b->return_type.IsUnconstrainedDecimal())
			{
				continue;
			}
			const int b_prec = (b->return_type.precision > 0)
				? static_cast<int>(b->return_type.precision)
				: ((b->return_type.StoragePhysicalType() == yaap::core::PhysicalType::INT128) ? 38 : 18);
			const int b_int_digits = std::max(0, b_prec - static_cast<int>(b->return_type.scale));
			if (!saw_dec)
			{
				max_scale = b->return_type.scale;
				max_prec = b->return_type.precision;
				max_int_digits = b_int_digits;
				saw_dec = true;
			}
			else
			{
				max_scale = std::max(max_scale, b->return_type.scale);
				max_prec = std::max(max_prec, b->return_type.precision);
				max_int_digits = std::max(max_int_digits, b_int_digits);
			}
		}
	}
	if (!saw_dec)
		return base_ret;
	const uint8_t out_prec =
		(max_scale > 6 || max_prec > 18 || (max_int_digits + static_cast<int>(max_scale)) > 18)
			? 38
			: 18;
	return LogicalType::Decimal(out_prec, max_scale);
}

inline bool
PgNumericDatumFits128Bit(Datum raw_datum, bool allow_bounded_scale_round = false)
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

inline bool
PgNodeIsImmutableConstTree(const ::Node *n,
						   bool allow_builtin_stable = true,
						   int depth = 0,
						   int *node_budget = nullptr)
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

inline bool
PgArgListIsAllConsts(const ::List *args,
					 bool allow_builtin_stable = true,
					 int max_nodes = std::numeric_limits<int>::max())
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
CollectImmutableConstTreeExprNodes(const ::Node *n, std::vector<const ::Node *> &out, int depth = 0)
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
inline bool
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

::Node *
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

bool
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

inline bool
IsPlanTimeNullBoundExpr(const yaap::Expression *e) noexcept
{
	while (e != nullptr && e->type == yaap::ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const yaap::BoundCastExpression *>(e);
		if (cast->try_cast)
			return false;
		if (cast->bound_fn.IsValid() &&
			(cast->bound_fn.properties.env_deps & yaap::core::kFuncEnvDepNoExecAcl) != 0)
			return false;
		e = cast->child.get();
	}
	if (e == nullptr || e->type != yaap::ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const yaap::BoundConstantExpression *>(e);
	return c->IsNull();
}

struct ScopedCopiedDatum {
	Datum d = static_cast<Datum>(0);
	bool need_free = false;
	~ScopedCopiedDatum()
	{
		if (need_free && DatumGetPointer(d) != nullptr)
			InvokePgKernelCall([ptr = DatumGetPointer(d)]() { pfree(ptr); });
	}
};

struct FoldedPgConstCopy {
	bool eval_ok = false;
	bool fits_128 = true;
	bool got_const = false;
	Oid type = InvalidOid;
	int32 typmod = -1;
	Oid coll = InvalidOid;
	Datum datum = static_cast<Datum>(0);
	bool isnull = false;
	bool byval = true;
};

inline FoldedPgConstCopy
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
IsPgNodeGuaranteedPlanTimeNullRaw(const ::Node *n, int depth = 0)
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

inline bool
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

inline bool
PgFuncHasCustomOrDeniedExecAcl(Oid fid)
{
	if (!OidIsValid(fid))
		return false;
	HeapTuple proc_tup = SearchSysCache1(PROCOID, ObjectIdGetDatum(fid));
	if (HeapTupleIsValid(proc_tup))
	{
		const bool has_custom_proacl = !heap_attisnull(proc_tup, Anum_pg_proc_proacl, nullptr);
		ReleaseSysCache(proc_tup);
		if (has_custom_proacl)
			return true;
	}
	return object_aclcheck(ProcedureRelationId, fid, GetUserId(), ACL_EXECUTE) != ACLCHECK_OK;
}

static bool
PgNodeHasCustomOrDeniedExecAclWalker(::Node *node, void *context)
{
	if (node == nullptr)
		return false;
	if (IsA(node, FuncExpr))
	{
		const auto *fe = reinterpret_cast<const FuncExpr *>(node);
		if (PgFuncHasCustomOrDeniedExecAcl(fe->funcid))
			return true;
	}
	else if (IsA(node, OpExpr))
	{
		auto *oe = reinterpret_cast<OpExpr *>(node);
		if (!OidIsValid(oe->opfuncid))
			set_opfuncid(oe);
		if (PgFuncHasCustomOrDeniedExecAcl(oe->opfuncid))
			return true;
	}
	else if (IsA(node, DistinctExpr))
	{
		auto *de = reinterpret_cast<DistinctExpr *>(node);
		if (!OidIsValid(de->opfuncid))
			set_opfuncid(reinterpret_cast<OpExpr *>(de));
		if (PgFuncHasCustomOrDeniedExecAcl(de->opfuncid))
			return true;
	}
	else if (IsA(node, NullIfExpr))
	{
		auto *ne = reinterpret_cast<NullIfExpr *>(node);
		if (!OidIsValid(ne->opfuncid))
			set_opfuncid(reinterpret_cast<OpExpr *>(ne));
		if (PgFuncHasCustomOrDeniedExecAcl(ne->opfuncid))
			return true;
	}
	else if (IsA(node, ScalarArrayOpExpr))
	{
		auto *sa = reinterpret_cast<ScalarArrayOpExpr *>(node);
		if (!OidIsValid(sa->opfuncid))
			set_sa_opfuncid(sa);
		if (PgFuncHasCustomOrDeniedExecAcl(sa->opfuncid))
			return true;
	}
	else if (IsA(node, Query))
	{
		return query_tree_walker(reinterpret_cast<Query *>(node),
								 PgNodeHasCustomOrDeniedExecAclWalker,
								 context,
								 0);
	}
	return expression_tree_walker(node, PgNodeHasCustomOrDeniedExecAclWalker, context);
}

inline bool
PgArgListHasCustomOrDeniedExecAcl(const ::List *args)
{
	if (args == nullptr)
		return false;
	return InvokePgKernelCall([args]() {
		const ListCell *lc = nullptr;
		foreach(lc, args)
		{
			::Node *an = static_cast<::Node *>(lfirst(lc));
			if (an != nullptr && PgNodeHasCustomOrDeniedExecAclWalker(an, nullptr))
				return true;
		}
		return false;
	});
}

inline bool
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

bool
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

inline bool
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

bool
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
			if (cast->bound_fn.IsValid() &&
				(!cast->bound_fn.properties.deterministic ||
				 (cast->bound_fn.properties.env_deps & yaap::core::kFuncEnvDepNoExecAcl) != 0))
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
			if (fn->bound_fn.IsValid() &&
				(!fn->bound_fn.properties.deterministic ||
				 (fn->bound_fn.properties.env_deps & yaap::core::kFuncEnvDepNoExecAcl) != 0))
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

inline bool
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

inline bool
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

bool
TryParsePositiveIntConstant(yaap::Expression *expr, int &out_value)
{
	const auto *constant = dynamic_cast<const yaap::BoundConstantExpression *>(expr);
	if (constant == nullptr || constant->IsNull())
		return false;
	if (constant->val.HasInt64())
	{
		const int64_t iv = constant->val.GetInt64();
		if (iv <= 0 || iv > std::numeric_limits<int>::max())
			return false;
		out_value = static_cast<int>(iv);
		return true;
	}
	char *end = nullptr;
	errno = 0;
	const std::string &txt = constant->Text();
	long parsed = std::strtol(txt.c_str(), &end, 10);
	if (errno != 0 || end == txt.c_str())
		return false;
	while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
		++end;
	if (*end != '\0' || parsed <= 0 || parsed > std::numeric_limits<int>::max())
		return false;
	out_value = static_cast<int>(parsed);
	return true;
}

const yaap::BoundColumnRefExpression *
UnwrapPrefixBaseColumn(const yaap::Expression *expr)
{
	if (expr == nullptr)
		return nullptr;
	if (const auto *column = dynamic_cast<const yaap::BoundColumnRefExpression *>(expr))
		return column;
	if (expr->type == yaap::ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const yaap::BoundCastExpression *>(expr);
		const NativeKernelId kid = cast->bound_fn.native_kernel_id;
		/* Never strip kCastBpcharTrim: rewriting substring(char(n), 1, k) to
		 * LIKE on the raw padded column would skip trailing-space trimming. */
		if (kid == NativeKernelId::kCastReinterpret)
			return UnwrapPrefixBaseColumn(cast->child.get());
		return nullptr;
	}
	const auto *func = dynamic_cast<const yaap::BoundFunctionExpression *>(expr);
	if (func == nullptr || func->children.size() != 1)
		return nullptr;
	const bool transparent_cast =
		func->function_name == "text" ||
		func->function_name == "varchar";
	if (!transparent_cast)
		return nullptr;
	return UnwrapPrefixBaseColumn(func->children[0].get());
}

bool
IsPrefixSliceExpr(const yaap::Expression *expr,
				  const yaap::BoundColumnRefExpression *&out_base,
				  int &out_len)
{
	const auto *func = dynamic_cast<const yaap::BoundFunctionExpression *>(expr);
	if (func == nullptr || func->function_name != "prefix_slice" || func->children.size() != 2)
		return false;
	out_base = UnwrapPrefixBaseColumn(func->children[0].get());
	if (out_base == nullptr)
		return false;
	return TryParsePositiveIntConstant(func->children[1].get(), out_len);
}

std::unique_ptr<yaap::Expression>
BuildPrefixLikePredicate(const yaap::BoundColumnRefExpression &column,
						 const std::string &prefix)
{
	auto bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
		NativeKernelId::kStrLike, "~~",
		{column.return_type, LogicalType::Varchar(0, LogicalType::kFullCaps)},
		LogicalType::Boolean());
	auto like = std::make_unique<yaap::BoundFunctionExpression>("~~", std::move(bf), LogicalType::Boolean());
	like->children.push_back(column.Clone());
	std::string pat;
	pat.reserve(prefix.size() + 1);
	for (char ch : prefix)
	{
		if (ch == '\\' || ch == '%' || ch == '_')
			pat.push_back('\\');
		pat.push_back(ch);
	}
	pat.push_back('%');
	auto pat_c = std::make_unique<yaap::BoundConstantExpression>(
		yaap::core::Value::Varchar(pat, LogicalType::Varchar(0, LogicalType::kFullCaps)));
	like->children.push_back(std::move(pat_c));
	return like;
}

bool
IsPrefixSliceFunc(Oid funcid, ::List *args)
{
	if (funcid != F_SUBSTR_TEXT_INT4_INT4 && funcid != F_SUBSTRING_TEXT_INT4_INT4)
		return false;
	if (args == nullptr || list_length(args) != 3)
		return false;
	::Node *str_arg = static_cast<::Node *>(list_nth(args, 0));
	const Oid arg0_oid = InvokePgKernelCall([str_arg]() { return exprType(str_arg); });
	if (arg0_oid != TEXTOID && arg0_oid != VARCHAROID)
		return false;
	::Node *start_arg = static_cast<::Node *>(list_nth(args, 1));
	::Node *len_arg = static_cast<::Node *>(list_nth(args, 2));
	if (!IsA(start_arg, Const) || !IsA(len_arg, Const))
		return false;
	Const *start_const = reinterpret_cast<Const *>(start_arg);
	Const *len_const = reinterpret_cast<Const *>(len_arg);
	if (start_const->constisnull || len_const->constisnull ||
		start_const->consttype != INT4OID || len_const->consttype != INT4OID)
		return false;
	return DatumGetInt32(start_const->constvalue) == 1 &&
		   DatumGetInt32(len_const->constvalue) > 0;
}

std::string
SubLinkName(int sublink_type)
{
	switch (sublink_type)
	{
		case 0: return "EXISTS";
		case 1: return "ALL";
		case 2: return "ANY";
		case 3: return "ROWCOMPARE";
		case 4: return "EXPR";
		case 5: return "MULTIEXPR";
		case 6: return "ARRAY";
		case 7: return "CTE";
		default: return "SUBLINK";
	}
}

const char *
SqlValueOpName(SQLValueFunctionOp op) noexcept
{
	switch (op)
	{
		case SVFOP_CURRENT_DATE:        return "CURRENT_DATE";
		case SVFOP_CURRENT_TIME:        return "CURRENT_TIME";
		case SVFOP_CURRENT_TIME_N:      return "CURRENT_TIME(n)";
		case SVFOP_CURRENT_TIMESTAMP:   return "CURRENT_TIMESTAMP";
		case SVFOP_CURRENT_TIMESTAMP_N: return "CURRENT_TIMESTAMP(n)";
		case SVFOP_LOCALTIME:           return "LOCALTIME";
		case SVFOP_LOCALTIME_N:         return "LOCALTIME(n)";
		case SVFOP_LOCALTIMESTAMP:      return "LOCALTIMESTAMP";
		case SVFOP_LOCALTIMESTAMP_N:    return "LOCALTIMESTAMP(n)";
		case SVFOP_CURRENT_ROLE:        return "CURRENT_ROLE";
		case SVFOP_CURRENT_USER:        return "CURRENT_USER";
		case SVFOP_USER:                return "USER";
		case SVFOP_SESSION_USER:        return "SESSION_USER";
		case SVFOP_CURRENT_CATALOG:     return "CURRENT_CATALOG";
		case SVFOP_CURRENT_SCHEMA:      return "CURRENT_SCHEMA";
	}
	return "SQLVALUE";
}

bool
IsSupportedMinMaxType(const LogicalType &lt) noexcept
{
	switch (lt.id)
	{
		case LogicalTypeId::BOOLEAN:
		case LogicalTypeId::TINYINT:
		case LogicalTypeId::SMALLINT:
		case LogicalTypeId::INTEGER:
		case LogicalTypeId::BIGINT:
		case LogicalTypeId::UINTEGER:
		case LogicalTypeId::REAL:
		case LogicalTypeId::DOUBLE:
		case LogicalTypeId::DECIMAL:
		case LogicalTypeId::DATE:
		case LogicalTypeId::TIME:
		case LogicalTypeId::TIMESTAMP:
		case LogicalTypeId::TIMESTAMPTZ:
		case LogicalTypeId::UUID:
		case LogicalTypeId::VARBINARY:
		case LogicalTypeId::INTERVAL:
		case LogicalTypeId::TIMETZ:
			return true;
		case LogicalTypeId::VARCHAR:
		case LogicalTypeId::BPCHAR:
			return lt.SupportsByteHashEq();
		default:
			return false;
	}
}

}  // namespace

namespace binder_detail {

std::unique_ptr<yaap::Expression>
CastOrAdoptType(std::unique_ptr<yaap::Expression> expr,
				const LogicalType &target,
				TypeRegistry &reg)
{
	if (!expr || !target.IsValid())
		return expr;
	if (!expr->return_type.IsValid() ||
		expr->return_type.id == LogicalTypeId::UNTYPED_NULL)
	{
		expr->return_type = target;
		if (expr->type == yaap::ExpressionType::BOUND_CONSTANT)
			static_cast<yaap::BoundConstantExpression *>(expr.get())->val.SetType(target);
		return expr;
	}
	if (IsPlanTimeNullBoundExpr(expr.get()))
		return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(target));
	if (expr->return_type.id == target.id &&
		expr->return_type.scale == target.scale &&
		expr->return_type.StoragePhysicalType() == target.StoragePhysicalType() &&
		expr->return_type.TrimsTrailingSpaces() == target.TrimsTrailingSpaces())
		return expr;
	return FunctionBinder::MakeExplicitCast(std::move(expr), target, reg);
}

bool
ExpressionContainsSubquery(const yaap::Expression *expr)
{
	if (expr == nullptr)
		return false;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_SUBQUERY:
			return true;
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(expr);
			for (const auto &c : fn->children)
				if (ExpressionContainsSubquery(c.get()))
					return true;
			return false;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			const auto *conj = static_cast<const yaap::BoundConjunctionExpression *>(expr);
			for (const auto &c : conj->children)
				if (ExpressionContainsSubquery(c.get()))
					return true;
			return false;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto *agg = static_cast<const yaap::BoundAggregateExpression *>(expr);
			for (const auto &c : agg->children)
				if (ExpressionContainsSubquery(c.get()))
					return true;
			if (agg->filter_expr && ExpressionContainsSubquery(agg->filter_expr.get()))
				return true;
			for (const auto &ok : agg->order_by)
				if (ExpressionContainsSubquery(ok.expr.get()))
					return true;
			for (const auto &da : agg->direct_args)
				if (ExpressionContainsSubquery(da.get()))
					return true;
			return false;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto *c = static_cast<const yaap::BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (ExpressionContainsSubquery(chk.when_expr.get()) ||
					ExpressionContainsSubquery(chk.then_expr.get()))
					return true;
			}
			return ExpressionContainsSubquery(c->else_expr.get());
		}
		case yaap::ExpressionType::BOUND_CAST:
			return ExpressionContainsSubquery(
				static_cast<const yaap::BoundCastExpression *>(expr)->child.get());
		default:
			return false;
	}
}

std::unique_ptr<yaap::Expression>
ExpandDistinctExprCase(std::unique_ptr<yaap::Expression> eq_expr)
{
	auto *fn = dynamic_cast<yaap::BoundFunctionExpression *>(eq_expr.get());
	if (fn == nullptr || fn->children.size() != 2 || !fn->children[0] || !fn->children[1])
		throw yaap::UnsupportedQueryException("Unsupported DistinctExpr equality shape");

	auto lhs_c1 = fn->children[0]->Copy();
	auto rhs_c1 = fn->children[1]->Copy();
	auto lhs_c2 = fn->children[0]->Copy();
	auto rhs_c2 = fn->children[1]->Copy();
	if (!lhs_c1 || !rhs_c1 || !lhs_c2 || !rhs_c2)
		throw yaap::UnsupportedQueryException("Failed to clone DistinctExpr operands");

	auto both_null = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::AND);
	both_null->children.push_back(MakeNullCheckExpr(false, std::move(lhs_c1)));
	both_null->children.push_back(MakeNullCheckExpr(false, std::move(rhs_c1)));

	auto one_null = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::OR);
	one_null->children.push_back(MakeNullCheckExpr(false, std::move(lhs_c2)));
	one_null->children.push_back(MakeNullCheckExpr(false, std::move(rhs_c2)));

	auto case_expr = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
	case_expr->case_checks.push_back(yaap::CaseCheck{std::move(both_null), MakeTypedBoolConst(false)});
	case_expr->case_checks.push_back(yaap::CaseCheck{std::move(one_null), MakeTypedBoolConst(true)});
	case_expr->else_expr = MakeBoolNotExpr(std::move(eq_expr));
	return case_expr;
}

std::unique_ptr<yaap::Expression>
ExpandNullIfCase(std::unique_ptr<yaap::Expression> a,
				 std::unique_ptr<yaap::Expression> b,
				 uint32_t opfuncid,
				 uint32_t inputcollid,
				 bool reconcile_untyped_dec,
				 LogicalType ret_lt,
				 TypeRegistry &reg)
{
	if (!a || !b)
		throw yaap::UnsupportedQueryException("Failed to expand NullIfExpr operands");
	if (reconcile_untyped_dec)
		ret_lt = ReconcileUntypedDecimalBranches(ret_lt, {a.get()});

	auto a_else = CastOrAdoptType(a->Copy(), ret_lt, reg);
	if (!a_else)
		throw yaap::UnsupportedQueryException("Failed to clone NullIfExpr operand");

	std::vector<std::unique_ptr<yaap::Expression>> eq_args;
	eq_args.push_back(std::move(a));
	eq_args.push_back(std::move(b));
	auto cond = FunctionBinder::BindOpExpr(
		"=",
		opfuncid,
		BOOLOID,
		-1,
		InvalidOid,
		inputcollid,
		std::move(eq_args),
		reg);
	if (cond && cond->type == yaap::ExpressionType::BOUND_FUNCTION)
	{
		static_cast<yaap::BoundFunctionExpression *>(cond.get())
			->bound_fn.properties.env_deps |= core::kFuncEnvDepNullIfEq;
	}

	auto null_res = std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(ret_lt));
	auto case_expr = std::make_unique<yaap::BoundCaseExpression>(ret_lt);
	case_expr->case_checks.push_back(yaap::CaseCheck{std::move(cond), std::move(null_res)});
	case_expr->else_expr = std::move(a_else);
	return case_expr;
}

std::unique_ptr<yaap::Expression>
ExpandScalarArrayOp(std::unique_ptr<yaap::Expression> lhs,
					std::vector<std::unique_ptr<yaap::Expression>> elems,
					bool use_or,
					const std::string &opname,
					uint32_t opfuncid,
					uint32_t inputcollid,
					TypeRegistry &reg)
{
	if (elems.empty())
		return MakeTypedBoolConst(!use_or);

	auto conj = std::make_unique<yaap::BoundConjunctionExpression>(
		use_or ? yaap::ConjunctionKind::OR : yaap::ConjunctionKind::AND);
	for (size_t i = 0; i < elems.size(); ++i)
	{
		auto lhs_copy = (i + 1 == elems.size()) ? std::move(lhs) : lhs->Copy();
		if (!lhs_copy)
			throw yaap::UnsupportedQueryException("Failed to clone LHS for ScalarArrayOpExpr");
		std::vector<std::unique_ptr<yaap::Expression>> cmp_args;
		cmp_args.push_back(std::move(lhs_copy));
		cmp_args.push_back(std::move(elems[i]));
		conj->children.push_back(FunctionBinder::BindOpExpr(
			opname.c_str(),
			opfuncid,
			BOOLOID,
			-1,
			InvalidOid,
			inputcollid,
			std::move(cmp_args),
			reg));
	}
	return (conj->children.size() == 1) ? std::move(conj->children[0]) : std::move(conj);
}

std::unique_ptr<yaap::Expression>
ExpandRowCompareExpr(int cmptype,
					 const std::vector<RowComparePairMeta> &pairs,
					 std::vector<std::unique_ptr<yaap::Expression>> &largs,
					 std::vector<std::unique_ptr<yaap::Expression>> &rargs,
					 TypeRegistry &reg)
{
	if (pairs.empty() || largs.size() != pairs.size() || rargs.size() != pairs.size())
		throw yaap::UnsupportedQueryException("Invalid RowCompareExpr expansion state");

	const size_t n = pairs.size();
	const auto &last = pairs[n - 1];
	std::vector<std::unique_ptr<yaap::Expression>> last_args;
	last_args.push_back(std::move(largs[n - 1]));
	last_args.push_back(std::move(rargs[n - 1]));
	std::string last_name = LookupOpNameStr(static_cast<Oid>(last.last_opno));
	auto tail = FunctionBinder::BindOpExpr(
		last_name.c_str(),
		last.last_func,
		BOOLOID,
		-1,
		InvalidOid,
		last.input_collid,
		std::move(last_args),
		reg);

	const bool want_lt = (cmptype == COMPARE_LT || cmptype == COMPARE_LE);
	for (int i = static_cast<int>(n) - 2; i >= 0; --i)
	{
		const size_t idx = static_cast<size_t>(i);
		const RowComparePairMeta &meta = pairs[idx];
		const Oid strict_op = static_cast<Oid>(want_lt ? meta.lt_opno : meta.gt_opno);
		const uint32_t strict_func = want_lt ? meta.lt_func : meta.gt_func;
		const Oid opp_op = static_cast<Oid>(want_lt ? meta.gt_opno : meta.lt_opno);
		const uint32_t opp_func = want_lt ? meta.gt_func : meta.lt_func;
		const Oid eq_op = static_cast<Oid>(meta.eq_opno);
		const uint32_t eq_func = meta.eq_func;

		auto l_copy_1 = largs[idx]->Copy();
		auto r_copy_1 = rargs[idx]->Copy();
		auto l_copy_2 = largs[idx]->Copy();
		auto r_copy_2 = rargs[idx]->Copy();
		if (!l_copy_1 || !r_copy_1 || !l_copy_2 || !r_copy_2)
			throw yaap::UnsupportedQueryException("Failed to clone RowCompareExpr operands");

		std::vector<std::unique_ptr<yaap::Expression>> s_args;
		s_args.push_back(std::move(l_copy_1));
		s_args.push_back(std::move(r_copy_1));
		std::string s_name = LookupOpNameStr(strict_op);
		auto strict_cmp = FunctionBinder::BindOpExpr(
			s_name.c_str(), strict_func, BOOLOID, -1, InvalidOid, meta.input_collid, std::move(s_args), reg);

		std::vector<std::unique_ptr<yaap::Expression>> o_args;
		o_args.push_back(std::move(l_copy_2));
		o_args.push_back(std::move(r_copy_2));
		std::string o_name = LookupOpNameStr(opp_op);
		auto opp_cmp = FunctionBinder::BindOpExpr(
			o_name.c_str(), opp_func, BOOLOID, -1, InvalidOid, meta.input_collid, std::move(o_args), reg);

		std::vector<std::unique_ptr<yaap::Expression>> e_args;
		e_args.push_back(std::move(largs[idx]));
		e_args.push_back(std::move(rargs[idx]));
		std::string e_name = LookupOpNameStr(eq_op);
		auto eq_cmp = FunctionBinder::BindOpExpr(
			e_name.c_str(), eq_func, BOOLOID, -1, InvalidOid, meta.input_collid, std::move(e_args), reg);

		auto case_expr = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
		case_expr->case_checks.push_back(yaap::CaseCheck{std::move(strict_cmp), MakeTypedBoolConst(true)});
		case_expr->case_checks.push_back(yaap::CaseCheck{std::move(opp_cmp), MakeTypedBoolConst(false)});
		case_expr->case_checks.push_back(yaap::CaseCheck{std::move(eq_cmp), std::move(tail)});
		case_expr->else_expr = std::make_unique<yaap::BoundConstantExpression>(
			yaap::core::Value::Null(LogicalType::Boolean()));
		tail = std::move(case_expr);
	}
	return tail;
}

void
CoerceLagLeadArgs(yaap::WindowFunctionKind kind,
				  std::vector<std::unique_ptr<yaap::Expression>> &args,
				  TypeRegistry &reg)
{
	if ((kind != yaap::WindowFunctionKind::LAG && kind != yaap::WindowFunctionKind::LEAD) ||
		args.size() < 3 || !args[0] || !args[2])
		return;
	const LogicalType &a0 = args[0]->return_type;
	const LogicalType &a2 = args[2]->return_type;
	if (!a0.IsValid())
		return;
	const bool a2_is_null_const =
		(args[2]->type == yaap::ExpressionType::BOUND_CONSTANT &&
		 static_cast<const yaap::BoundConstantExpression *>(args[2].get())->val.IsNull());
	if (!a2.IsValid() || a2.id == LogicalTypeId::UNTYPED_NULL || a2_is_null_const)
	{
		args[2]->return_type = a0;
		if (args[2]->type == yaap::ExpressionType::BOUND_CONSTANT)
			static_cast<yaap::BoundConstantExpression *>(args[2].get())->val = core::Value::Null(a0);
		return;
	}
	if (a0.id == LogicalTypeId::DECIMAL && a2.id == LogicalTypeId::DECIMAL)
	{
		const int8_t target_s = std::max(a0.scale, a2.scale);
		const int a0_prec = (a0.precision > 0)
			? static_cast<int>(a0.precision)
			: ((a0.StoragePhysicalType() == yaap::core::PhysicalType::INT128) ? 38 : 18);
		const int a2_prec = (a2.precision > 0)
			? static_cast<int>(a2.precision)
			: ((a2.StoragePhysicalType() == yaap::core::PhysicalType::INT128) ? 38 : 18);
		const int needed_prec =
			std::max(std::max(0, a0_prec - static_cast<int>(a0.scale)),
					 std::max(0, a2_prec - static_cast<int>(a2.scale))) +
			static_cast<int>(target_s);
		const uint8_t target_p =
			(a0.precision > 18 || a2.precision > 18 || target_s > 6 || needed_prec > 18)
				? 38
				: 18;
		const LogicalType target = LogicalType::Decimal(target_p, target_s);
		if (a0.physical_type != target.physical_type || a0.scale != target.scale || a0.precision != target.precision)
			args[0] = FunctionBinder::MakeExplicitCast(std::move(args[0]), target, reg);
		if (a2.physical_type != target.physical_type || a2.scale != target.scale || a2.precision != target.precision)
			args[2] = FunctionBinder::MakeExplicitCast(std::move(args[2]), target, reg);
		return;
	}
	if (a0.id == LogicalTypeId::BPCHAR && a0.IsSingleByteChar() && a2.IsStringLike() && !a2.IsSingleByteChar())
	{
		const LogicalType target = LogicalType::Bpchar(0, a0.collation_tag, a0.capabilities);
		args[0] = FunctionBinder::MakeExplicitCast(std::move(args[0]), target, reg);
		if (args[2]->return_type.id != LogicalTypeId::BPCHAR ||
			args[2]->return_type.StoragePhysicalType() != target.StoragePhysicalType())
			args[2] = FunctionBinder::MakeExplicitCast(std::move(args[2]), target, reg);
		return;
	}
	if (a0.id != a2.id || a0.StoragePhysicalType() != a2.StoragePhysicalType())
	{
		const LogicalType target = (a0.id == LogicalTypeId::BPCHAR && !a0.IsSingleByteChar())
			? LogicalType::Bpchar(0, a0.collation_tag, a0.capabilities)
			: a0;
		args[2] = FunctionBinder::MakeExplicitCast(std::move(args[2]), target, reg);
	}
}

}  // namespace binder_detail

static std::unique_ptr<yaap::Expression>
TryFoldImmutableHostConstToExpr(::Node *pg_expr,
								uint32_t func_oid,
								const ::List *pg_args,
								const yaap::Expression *bound_expr,
								TypeRegistry &type_registry,
								bool &out_evaluated)
{
	out_evaluated = false;
	if (pg_expr == nullptr || bound_expr == nullptr ||
		bound_expr->type != yaap::ExpressionType::BOUND_FUNCTION)
	{
		return nullptr;
	}
	const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(bound_expr);
	if (fn->bound_fn.provider != yaap::core::FunctionProviderKind::HOST_ADAPTER)
		return nullptr;
	for (const auto &ch : fn->children)
	{
		if (!ch || ch->type != yaap::ExpressionType::BOUND_CONSTANT)
			return nullptr;
	}
	if (!PgArgListIsAllConsts(pg_args, /*allow_builtin_stable=*/false))
		return nullptr;
	const char provol = InvokePgKernelCall([&]() {
		return func_volatile(static_cast<Oid>(func_oid));
	});
	if (provol != PROVOLATILE_IMMUTABLE)
		return nullptr;

	const bool allow_scale_round = (pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT);
	const FoldedPgConstCopy folded_copy = FoldAndCopyConstNodeInPgTry(
		pg_expr, allow_scale_round, /*allow_builtin_stable=*/false);

	out_evaluated = true;
	if (!folded_copy.eval_ok)
	{
		throw yaap::UnsupportedQueryException(
			"Immutable constant expression raised plan-time evaluation error; delegating to PostgreSQL");
	}
	if (!folded_copy.fits_128)
	{
		throw yaap::UnsupportedQueryException(
			"Constant NUMERIC expression result exceeds 128-bit fixed-point capacity");
	}
	if (!folded_copy.got_const)
		return nullptr;

	ScopedCopiedDatum datum_guard{folded_copy.datum, !folded_copy.isnull && !folded_copy.byval};

	yaap::core::Value val;
	if (!yaap::postgres::PgEdgeCodec::DatumToValue(
			folded_copy.type,
			folded_copy.typmod,
			folded_copy.coll,
			folded_copy.datum,
			folded_copy.isnull,
			type_registry,
			&type_registry,
			val,
			nullptr))
	{
		return nullptr;
	}

	const LogicalType &target_lt = bound_expr->return_type;
	if (target_lt.IsValid())
	{
		if (val.type().id == LogicalTypeId::DECIMAL && target_lt.id == LogicalTypeId::DECIMAL)
		{
			if (target_lt.IsUnconstrainedDecimal())
			{
				LogicalType lt = val.type();
				lt.flags |= yaap::core::kFlagUnconstrainedDecimal;
				val.SetType(lt);
				return std::make_unique<yaap::BoundConstantExpression>(std::move(val));
			}
			return CastOrAdoptType(
				std::make_unique<yaap::BoundConstantExpression>(std::move(val)),
				target_lt,
				type_registry);
		}
		if (val.type().id == target_lt.id &&
			val.type().StoragePhysicalType() == target_lt.StoragePhysicalType() &&
			val.type().TrimsTrailingSpaces() == target_lt.TrimsTrailingSpaces())
		{
			val.SetType(target_lt);
			return std::make_unique<yaap::BoundConstantExpression>(std::move(val));
		}
		return CastOrAdoptType(
			std::make_unique<yaap::BoundConstantExpression>(std::move(val)),
			target_lt,
			type_registry);
	}
	return std::make_unique<yaap::BoundConstantExpression>(std::move(val));
}

std::unique_ptr<yaap::BoundConstantExpression>
QueryBinder::BindConstDatum(uint32_t type_oid,
							int32_t typmod,
							uint32_t collid,
							uintptr_t datum_bits,
							bool is_null)
{
	if (!is_null && typmod < VARHDRSZ)
	{
		const Oid raw_oid = static_cast<Oid>(type_oid);
		const Oid base_oid = (raw_oid == NUMERICOID || raw_oid < FirstNormalObjectId)
			? raw_oid
			: InvokePgKernelCall([raw_oid]() { return getBaseType(raw_oid); });
		if (base_oid == NUMERICOID &&
			!PgNumericDatumFits128Bit(
				static_cast<Datum>(datum_bits),
				pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT))
		{
			throw yaap::UnsupportedQueryException(
				"NUMERIC constant literal exceeds 128-bit fixed-point capacity");
		}
	}
	yaap::core::Value val;
	std::string err;
	if (!yaap::postgres::PgEdgeCodec::DatumToValue(
			static_cast<Oid>(type_oid),
			typmod,
			static_cast<Oid>(collid),
			static_cast<Datum>(datum_bits),
			is_null,
			type_registry_,
			&type_registry_,
			val,
			&err))
	{
		throw yaap::UnsupportedQueryException(
			!err.empty() ? err : "Unsupported constant datum conversion");
	}
	return std::make_unique<yaap::BoundConstantExpression>(std::move(val));
}

void
QueryBinder::VerifyImmutableConstNumericFits128Bit(::Node *pg_expr,
												   uint32_t func_oid,
												   uint32_t result_type_oid,
												   const ::List *args,
												   bool delegate_eval_error)
{
	if (pg_expr == nullptr ||
		(!delegate_eval_error && static_cast<Oid>(result_type_oid) != NUMERICOID) ||
		verified_const_numeric_nodes_.count(pg_expr) > 0 ||
		!PgArgListIsAllConsts(args))
	{
		return;
	}
	const char provol = InvokePgKernelCall([&]() {
		return func_volatile(static_cast<Oid>(func_oid));
	});
	if (!(provol == PROVOLATILE_IMMUTABLE ||
		  (provol == PROVOLATILE_STABLE && static_cast<Oid>(func_oid) < FirstNormalObjectId)))
		return;

	const bool allow_scale_round = (pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT);
	bool eval_ok = false;
	bool fits_128 = true;
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	MemoryContext volatile tmp_mcxt = nullptr;
	ResourceOwner volatile saved_resowner = CurrentResourceOwner;
	ResourceOwner volatile tmp_resowner = nullptr;
	ErrorData *volatile rethrow_edata = nullptr;
	::Node *volatile raw_expr = pg_expr;
	PG_TRY();
	{
		tmp_mcxt = AllocSetContextCreate(
			saved_mcxt, "yaap_const_num_verify", ALLOCSET_SMALL_SIZES);
		tmp_resowner = ResourceOwnerCreate(saved_resowner, "yaap_const_num_verify");
		CurrentResourceOwner = tmp_resowner;
		MemoryContextSwitchTo(tmp_mcxt);
		(void)FoldAndVerifyConstNodeBottomUp(
			raw_expr, allow_scale_round, /*allow_builtin_stable=*/true, fits_128);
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

	if (!eval_ok)
	{
		if (delegate_eval_error)
		{
			throw yaap::UnsupportedQueryException(
				"Immutable constant expression raised plan-time evaluation error; delegating to PostgreSQL");
		}
		return;
	}
	if (!fits_128)
	{
		throw yaap::UnsupportedQueryException(
			"Constant NUMERIC expression result exceeds 128-bit fixed-point capacity");
	}
	std::vector<const ::Node *> subtree_nodes;
	CollectImmutableConstTreeExprNodes(pg_expr, subtree_nodes);
	verified_const_numeric_nodes_.insert(subtree_nodes.begin(), subtree_nodes.end());
}


static thread_local int tls_prosupport_simplify_depth = 0;

struct ProsupportSimplifyDepthGuard {
	ProsupportSimplifyDepthGuard() noexcept { ++tls_prosupport_simplify_depth; }
	~ProsupportSimplifyDepthGuard() noexcept { --tls_prosupport_simplify_depth; }
};

static bool
VerifyPgOuterConstEvalAtBind(const ::Node *raw_expr,
							 ErrorData **out_rethrow_edata) noexcept
{
	if (out_rethrow_edata != nullptr)
		*out_rethrow_edata = nullptr;
	if (raw_expr == nullptr || IsA(raw_expr, Const) || IsA(raw_expr, Var) || IsA(raw_expr, Param))
		return true;

	return RunInPgPlannerSandbox(
		"yaap_outer_const_eval",
		[raw_expr](MemoryContext /*saved_mcxt*/) {
			::Node *copied = static_cast<::Node *>(copyObjectImpl(raw_expr));
			(void) eval_const_expressions(nullptr, copied);
		},
		out_rethrow_edata);
}

static void
EnsurePgOuterConstEvalValid(const ::Node *raw_expr)
{
	ErrorData *rethrow_edata = nullptr;
	const bool ok = VerifyPgOuterConstEvalAtBind(raw_expr, &rethrow_edata);
	if (rethrow_edata != nullptr)
		throw yaap::postgres::PgKernelErrorException(rethrow_edata);
	if (!ok)
		throw yaap::UnsupportedQueryException(
			"Immutable constant expression raised plan-time evaluation error; delegating to PostgreSQL");
}

static bool
TrySimplifyOrVerifyPgProsupportAtBind(Oid funcid,
									  Oid result_type,
									  Oid result_collid,
									  Oid input_collid,
									  bool funcvariadic,
									  ::List *effective_args,
									  bool allow_rewrite,
									  ::Node **out_simplified,
									  ErrorData **out_rethrow_edata)
{
	if (out_simplified != nullptr)
		*out_simplified = nullptr;
	if (out_rethrow_edata != nullptr)
		*out_rethrow_edata = nullptr;
	if (!OidIsValid(funcid) || effective_args == NIL)
		return true;

	bool has_foldable_const_arg = false;
	const ListCell *clc = nullptr;
	foreach(clc, effective_args)
	{
		const ::Node *arg = static_cast<const ::Node *>(lfirst(clc));
		if (arg != nullptr &&
			(IsA(arg, Const) || PgNodeIsImmutableConstTree(arg, /*allow_builtin_stable=*/false)))
		{
			has_foldable_const_arg = true;
			break;
		}
	}
	if (!has_foldable_const_arg)
		return true;

	auto make_call_copy = [&](::List *arg_list) -> ::FuncExpr * {
		FuncExpr *call_copy = makeNode(FuncExpr);
		call_copy->funcid = funcid;
		call_copy->funcresulttype = result_type;
		call_copy->funcretset = false;
		call_copy->funcvariadic = funcvariadic;
		call_copy->funcformat = COERCE_EXPLICIT_CALL;
		call_copy->funccollid = result_collid;
		call_copy->inputcollid = input_collid;
		call_copy->args = arg_list;
		call_copy->location = -1;
		return call_copy;
	};

	const bool want_rewrite = (allow_rewrite && out_simplified != nullptr);
	return RunPgProsupportInSandbox(
		static_cast<uint32_t>(funcid),
		[&]() -> ::FuncExpr * {
			::List *arg_list = NIL;
			int param_idx = 1;
			const ListCell *alc = nullptr;
			foreach(alc, effective_args)
			{
				::Node *raw_arg = static_cast<::Node *>(lfirst(alc));
				::Node *arg_node = nullptr;
				if (raw_arg != nullptr && IsA(raw_arg, Const))
				{
					arg_node = static_cast<::Node *>(copyObjectImpl(raw_arg));
				}
				else if (raw_arg != nullptr &&
						 PgNodeIsImmutableConstTree(raw_arg, /*allow_builtin_stable=*/false))
				{
					bool dummy_fits = true;
					::Node *folded = FoldAndVerifyConstNodeBottomUp(
						raw_arg,
						/*allow_scale_round=*/true,
						/*allow_builtin_stable=*/false,
						dummy_fits);
					if (folded != nullptr && IsA(folded, Const))
						arg_node = folded;
				}
				if (arg_node == nullptr)
				{
					if (want_rewrite)
					{
						if (raw_arg != nullptr)
							arg_node = static_cast<::Node *>(copyObjectImpl(raw_arg));
					}
					else
					{
						Param *prm = makeNode(Param);
						prm->paramkind = PARAM_EXTERN;
						prm->paramid = param_idx++;
						prm->paramtype = raw_arg != nullptr ? exprType(raw_arg) : UNKNOWNOID;
						prm->paramtypmod = raw_arg != nullptr ? exprTypmod(raw_arg) : -1;
						prm->paramcollid = raw_arg != nullptr ? exprCollation(raw_arg) : InvalidOid;
						prm->location = -1;
						arg_node = reinterpret_cast<::Node *>(prm);
					}
				}
				arg_list = lappend(arg_list, arg_node);
			}
			return make_call_copy(arg_list);
		},
		want_rewrite ? out_simplified : nullptr,
		out_rethrow_edata);
}

std::unique_ptr<yaap::BoundConstantExpression>
QueryBinder::BindConstNode(const ::Const *con)
{
	return BindConstDatum(
		static_cast<uint32_t>(con->consttype),
		con->consttypmod,
		static_cast<uint32_t>(con->constcollid),
		static_cast<uintptr_t>(con->constvalue),
		con->constisnull);
}

std::unique_ptr<yaap::Expression>
QueryBinder::BindFilterExpression(::Node *pg_expr)
{
	struct FilterRootGuard {
		bool &flag;
		bool prev;
		explicit FilterRootGuard(bool &f) : flag(f), prev(f) { f = true; }
		~FilterRootGuard() { flag = prev; }
	} root_guard(in_filter_truth_context_);
	return BindExpression(pg_expr);
}

std::unique_ptr<yaap::Expression>
QueryBinder::BindExpression(::Node *pg_expr)
{
	if (!pg_expr)
		return nullptr;

	const bool in_filter_truth_ctx = in_filter_truth_context_;
	struct FilterTruthResetGuard {
		bool &flag;
		bool prev;
		explicit FilterTruthResetGuard(bool &f) : flag(f), prev(f) { f = false; }
		~FilterTruthResetGuard() { flag = prev; }
	} filter_truth_guard(in_filter_truth_context_);

	struct PulledUpConstSubstGuard {
		bool &flag;
		bool prev;
		explicit PulledUpConstSubstGuard(bool &f) : flag(f), prev(f) { f = true; }
		~PulledUpConstSubstGuard() { flag = prev; }
	};
	if (!substituting_pulled_up_consts_)
		pg_expr = SubstitutePulledUpConsts(pg_expr);
	PulledUpConstSubstGuard subst_guard(substituting_pulled_up_consts_);

	if (IsA(pg_expr, Var))
	{
		Var *var = reinterpret_cast<Var *>(pg_expr);
		RangeTblEntry *rte = GetRte(var);
		if (Node *gexpr = pg_yaap_compat_rte_group_expr(rte, var->varattno))
		{
			QueryBinder *owner = this;
			for (Index sup = 0; sup < var->varlevelsup; ++sup)
			{
				if (!owner)
					break;
				owner = owner->parent_;
			}
			if (!owner)
				throw yaap::UnsupportedQueryException("Correlated RTE_GROUP Var missing parent binder");
			return owner->BindExpression(owner->SubstitutePulledUpConsts(gexpr));
		}

		if (var->varattno <= 0)
			throw yaap::UnsupportedQueryException("Unsupported system or whole-row column reference");

		QueryBinder *owner = this;
		for (Index sup = 0; sup < var->varlevelsup; ++sup)
		{
			if (!owner)
				break;
			owner = owner->parent_;
		}
		const bool nullable_by_outer_join =
			!bms_is_empty(var->varnullingrels) ||
			(owner != nullptr && owner->IsNullableRtIndex(var->varno));

		bool attr_not_null = false;
		if (rte != nullptr && rte->rtekind == RTE_RELATION && OidIsValid(rte->relid))
		{
			ScopedRelation relation = ScopedRelation::Open(rte->relid, NoLock);
			if (relation)
			{
				TupleDesc desc = RelationGetDescr(relation.get());
				if (var->varattno <= desc->natts)
				{
					Form_pg_attribute attr = TupleDescAttr(desc, var->varattno - 1);
					if (!attr->attisdropped && attr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL)
					{
						if (nullable_by_outer_join)
							throw yaap::UnsupportedQueryException(
								"Unsupported query shape: outer-joined virtual generated column");
						Node *gen_expr = InvokePgKernelCall([&]() {
							return build_generation_expression(relation.get(), var->varattno);
						});
						relation.Close();
						if (gen_expr == nullptr)
							throw yaap::UnsupportedQueryException(
								"Failed to build virtual generated column expression");
						InvokePgKernelCall([&]() {
							ChangeVarNodes(gen_expr, 1, var->varno, 0);
							if (var->varlevelsup > 0)
								IncrementVarSublevelsUp(gen_expr, var->varlevelsup, 0);
						});
						return BindExpression(gen_expr);
					}
					attr_not_null = attr->attnotnull && !nullable_by_outer_join;
				}
			}
		}

		LogicalType var_lt = TypeBinder::BindType(
			static_cast<uint32_t>(var->vartype),
			var->vartypmod,
			static_cast<uint32_t>(var->varcollid),
			type_registry_).logical_type;
		if (var->vartypmod < VARHDRSZ && var_lt.id == LogicalTypeId::DECIMAL)
		{
			LogicalType reg_lt;
			if (TryLookupRegisteredColumnType(var, reg_lt) && reg_lt.id == LogicalTypeId::DECIMAL)
				var_lt = reg_lt;
		}

		auto result = std::make_unique<yaap::BoundColumnRefExpression>(
			GetBaseColumnBinding(var),
			GetRteName(var),
			GetColumnName(var),
			var_lt);
		result->not_null = attr_not_null;
		return result;
	}

	if (IsA(pg_expr, FuncExpr))
	{
		FuncExpr *func = reinterpret_cast<FuncExpr *>(pg_expr);
		if (func->funcretset)
			throw yaap::UnsupportedQueryException("Unsupported query shape: set-returning function");

		::List *effective_args = func->args;
		bool has_named_arg = false;
		ListCell *nalc = nullptr;
		foreach(nalc, func->args)
		{
			if (lfirst(nalc) != nullptr && IsA(lfirst(nalc), NamedArgExpr))
			{
				has_named_arg = true;
				break;
			}
		}
		ScopedSysCacheTuple proc_tup =
			ScopedSysCacheTuple::Search1(PROCOID, ObjectIdGetDatum(func->funcid));
		if (proc_tup.valid())
		{
			Form_pg_proc proc = reinterpret_cast<Form_pg_proc>(GETSTRUCT(proc_tup.get()));
			const int nargs = list_length(func->args);
			if (has_named_arg && nargs > proc->pronargs)
			{
				proc_tup.Reset();
				throw yaap::UnsupportedQueryException(
					"Unsupported query shape: named-argument call exceeds pg_proc pronargs");
			}
			const bool need_defaults =
				(proc->pronargdefaults > 0 && nargs < proc->pronargs);
			if ((has_named_arg || need_defaults) && nargs <= proc->pronargs)
			{
				effective_args = InvokePgKernelCall([&]() {
					::List *copied = static_cast<::List *>(copyObjectImpl(func->args));
					return expand_function_arguments(
						copied, false, func->funcresulttype, proc_tup.get());
				});
			}
			proc_tup.Reset();
		}

		{
			const bool can_rw_prosupport =
				tls_prosupport_simplify_depth < 8 &&
				!InvokePgKernelCall([effective_args]() {
					return ContainsPgSubLinkOnlyWalker(reinterpret_cast<::Node *>(effective_args), nullptr);
				});
			::Node *simplified_node = nullptr;
			ErrorData *prosupport_rethrow = nullptr;
			const bool prosupport_ok = TrySimplifyOrVerifyPgProsupportAtBind(
				func->funcid,
				func->funcresulttype,
				func->funccollid,
				func->inputcollid,
				static_cast<bool>(func->funcvariadic),
				effective_args,
				can_rw_prosupport,
				&simplified_node,
				&prosupport_rethrow);
			if (prosupport_rethrow != nullptr)
				throw yaap::postgres::PgKernelErrorException(prosupport_rethrow);
			if (!prosupport_ok)
				throw yaap::UnsupportedQueryException(
					"PostgreSQL prosupport rejected constant arguments at bind time; delegating to PostgreSQL");
			if (simplified_node != nullptr)
			{
				if (IsA(simplified_node, Const))
				{
					ListCell *vlc = nullptr;
					foreach(vlc, effective_args)
						EnsurePgOuterConstEvalValid(static_cast<::Node *>(lfirst(vlc)));
				}
				ProsupportSimplifyDepthGuard depth_guard;
				return BindExpression(simplified_node);
			}
		}

		if (GetDatabaseEncoding() == PG_UTF8 && IsPrefixSliceFunc(func->funcid, effective_args))
		{
			auto base_expr = BindExpression(static_cast<::Node *>(list_nth(effective_args, 0)));
			auto len_expr = BindExpression(static_cast<::Node *>(list_nth(effective_args, 2)));
			if (!base_expr || !len_expr)
				throw yaap::UnsupportedQueryException("Failed to bind substring prefix arguments");
			const LogicalType ret_lt = TypeBinder::BindType(
				static_cast<uint32_t>(func->funcresulttype),
				SafeExprTypmod(pg_expr),
				static_cast<uint32_t>(func->funccollid),
				type_registry_).logical_type;
			auto bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kStrPrefixSlice, "prefix_slice",
				{base_expr->return_type, len_expr->return_type},
				ret_lt);
			auto prefix_expr = std::make_unique<yaap::BoundFunctionExpression>(
				"prefix_slice", std::move(bf), ret_lt);
			prefix_expr->children.push_back(std::move(base_expr));
			prefix_expr->children.push_back(std::move(len_expr));
			return prefix_expr;
		}

		/* Preserve lightweight constant cast folding for numeric/int literals when safe in range */
		if (list_length(effective_args) == 1 && IsA(linitial(effective_args), Const))
		{
			Const *c0 = static_cast<Const *>(linitial(effective_args));
			if ((func->funcid == F_NUMERIC_INT2 ||
				 func->funcid == F_NUMERIC_INT4 ||
				 func->funcid == F_NUMERIC_INT8) &&
				!c0->constisnull &&
				SafeExprTypmod(pg_expr) < VARHDRSZ &&
				(c0->consttype == INT2OID || c0->consttype == INT4OID || c0->consttype == INT8OID))
			{
				const int64_t v = (c0->consttype == INT2OID)
					? static_cast<int64_t>(DatumGetInt16(c0->constvalue))
					: (c0->consttype == INT4OID
						? static_cast<int64_t>(DatumGetInt32(c0->constvalue))
						: DatumGetInt64(c0->constvalue));
				constexpr int64_t kDec18Max = INT64CONST(999999999999999999);
				if (v >= -kDec18Max && v <= kDec18Max)
				{
					const LogicalType lt = LogicalType::Decimal(18, 0);
					auto ce = std::make_unique<yaap::BoundConstantExpression>(
						std::to_string(v), false, lt);
					ce->val.SetInt128(yaap::core::WideIntFromInt64(v));
					ce->val.SetInt64(v);
					return ce;
				}
				else
				{
					const LogicalType lt = LogicalType::Decimal(38, 0);
					auto ce = std::make_unique<yaap::BoundConstantExpression>(
						std::to_string(v), false, lt);
					ce->val.SetInt128(yaap::core::WideIntFromInt64(v));
					return ce;
				}
			}
			if ((func->funcid == F_INT8_INT4 || func->funcid == F_INT8_INT2) &&
				!c0->constisnull && (c0->consttype == INT4OID || c0->consttype == INT2OID))
			{
				const int64_t v = (c0->consttype == INT2OID)
					? static_cast<int64_t>(DatumGetInt16(c0->constvalue))
					: static_cast<int64_t>(DatumGetInt32(c0->constvalue));
				return BindConstDatum(INT8OID, -1, InvalidOid, static_cast<uintptr_t>(Int64GetDatum(v)), false);
			}
			if (func->funcid == F_INT4_INT2 &&
				!c0->constisnull && c0->consttype == INT2OID)
			{
				const int32_t v = static_cast<int32_t>(DatumGetInt16(c0->constvalue));
				return BindConstDatum(INT4OID, -1, InvalidOid, static_cast<uintptr_t>(Int32GetDatum(v)), false);
			}
		}

		const bool fn_strict_nonvol = InvokePgKernelCall([fid = func->funcid]() {
			return func_strict(fid) &&
				   func_volatile(fid) != PROVOLATILE_VOLATILE &&
				   !PgFuncHasCustomOrDeniedExecAcl(fid);
		}) && !PgArgListHasCustomOrDeniedExecAcl(effective_args);
		const int n_eff_args = list_length(effective_args);
		std::vector<::Node *> raw_fn_args;
		std::vector<bool> fn_arg_has_sublink;
		raw_fn_args.reserve(static_cast<size_t>(std::max(0, n_eff_args)));
		fn_arg_has_sublink.reserve(static_cast<size_t>(std::max(0, n_eff_args)));
		bool saw_plan_null_arg = false;
		ListCell *lc;
		foreach(lc, effective_args)
		{
			::Node *an = static_cast<::Node *>(lfirst(lc));
			raw_fn_args.push_back(an);
			if (fn_strict_nonvol && !saw_plan_null_arg && an != nullptr &&
				InvokePgKernelCall([an]() { return IsPgNodeGuaranteedPlanTimeNullRaw(an); }))
			{
				saw_plan_null_arg = true;
			}
			const bool has_sl = fn_strict_nonvol && an != nullptr &&
				InvokePgKernelCall([an]() { return ContainsPgSubLinkOnlyWalker(an, nullptr); });
			fn_arg_has_sublink.push_back(has_sl);
		}
		if (fn_strict_nonvol && saw_plan_null_arg && !PgArgListHasVolatile(effective_args))
		{
			for (::Node *an : raw_fn_args)
				EnsurePgOuterConstEvalValid(an);
			NoteHostAdapterBound();
			const LogicalType ret_lt = TypeBinder::BindType(
				static_cast<uint32_t>(func->funcresulttype),
				SafeExprTypmod(pg_expr),
				static_cast<uint32_t>(func->funccollid),
				type_registry_).logical_type;
			return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(ret_lt));
		}
		std::vector<std::unique_ptr<yaap::Expression>> arg_slots(raw_fn_args.size());
		for (size_t i = 0; i < raw_fn_args.size(); ++i)
		{
			if (fn_arg_has_sublink[i])
				continue;
			arg_slots[i] = BindExpression(raw_fn_args[i]);
			if (!arg_slots[i])
				throw yaap::UnsupportedQueryException("Failed to bind FuncExpr argument");
			if (IsPlanTimeNullBoundExpr(arg_slots[i].get()))
				saw_plan_null_arg = true;
		}
		if (fn_strict_nonvol && saw_plan_null_arg && !PgArgListHasVolatile(effective_args))
		{
			for (size_t i = 0; i < raw_fn_args.size(); ++i)
			{
				if (!arg_slots[i])
					EnsurePgOuterConstEvalValid(raw_fn_args[i]);
			}
			NoteHostAdapterBound();
			const LogicalType ret_lt = TypeBinder::BindType(
				static_cast<uint32_t>(func->funcresulttype),
				SafeExprTypmod(pg_expr),
				static_cast<uint32_t>(func->funccollid),
				type_registry_).logical_type;
			return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(ret_lt));
		}
		std::vector<std::unique_ptr<yaap::Expression>> translated_args;
		translated_args.reserve(raw_fn_args.size());
		for (size_t i = 0; i < raw_fn_args.size(); ++i)
		{
			if (!arg_slots[i])
			{
				arg_slots[i] = BindExpression(raw_fn_args[i]);
				if (!arg_slots[i])
					throw yaap::UnsupportedQueryException("Failed to bind FuncExpr argument");
				if (IsPlanTimeNullBoundExpr(arg_slots[i].get()))
					saw_plan_null_arg = true;
			}
			translated_args.push_back(std::move(arg_slots[i]));
		}
		if (fn_strict_nonvol && saw_plan_null_arg && !PgArgListHasVolatile(effective_args))
		{
			NoteHostAdapterBound();
			const LogicalType ret_lt = TypeBinder::BindType(
				static_cast<uint32_t>(func->funcresulttype),
				SafeExprTypmod(pg_expr),
				static_cast<uint32_t>(func->funccollid),
				type_registry_).logical_type;
			return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(ret_lt));
		}

		auto bound_func_expr = FunctionBinder::BindFuncExpr(
			static_cast<uint32_t>(func->funcid),
			static_cast<uint32_t>(func->funcresulttype),
			SafeExprTypmod(pg_expr),
			static_cast<uint32_t>(func->funccollid),
			static_cast<uint32_t>(func->inputcollid),
			std::move(translated_args),
			type_registry_,
			static_cast<bool>(func->funcvariadic));
		const bool is_host_adapter =
			bound_func_expr &&
			bound_func_expr->type == yaap::ExpressionType::BOUND_FUNCTION &&
			static_cast<const yaap::BoundFunctionExpression *>(bound_func_expr.get())->bound_fn.provider ==
				yaap::core::FunctionProviderKind::HOST_ADAPTER;
		bool host_const_evaluated = false;
		if (is_host_adapter)
		{
			NoteHostAdapterBound();
			if (auto folded = TryFoldImmutableHostConstToExpr(
					pg_expr, func->funcid, effective_args, bound_func_expr.get(), type_registry_, host_const_evaluated))
			{
				return folded;
			}
			if (host_const_evaluated)
			{
				std::vector<const ::Node *> subtree_nodes;
				CollectImmutableConstTreeExprNodes(pg_expr, subtree_nodes);
				verified_const_numeric_nodes_.insert(subtree_nodes.begin(), subtree_nodes.end());
			}
		}
		if (!host_const_evaluated)
		{
			VerifyImmutableConstNumericFits128Bit(
				pg_expr, func->funcid, func->funcresulttype, effective_args, is_host_adapter);
		}
		return bound_func_expr;
	}

	if (IsA(pg_expr, OpExpr))
	{
		OpExpr *op = reinterpret_cast<OpExpr *>(pg_expr);
		if (op->opretset)
			throw yaap::UnsupportedQueryException("Unsupported query shape: set-returning operator");
		InvokePgKernelCall([&]() { set_opfuncid(op); });

		{
			const bool can_rw_prosupport =
				tls_prosupport_simplify_depth < 8 &&
				!InvokePgKernelCall([op_args = op->args]() {
					return ContainsPgSubLinkOnlyWalker(reinterpret_cast<::Node *>(op_args), nullptr);
				});
			::Node *simplified_node = nullptr;
			ErrorData *prosupport_rethrow = nullptr;
			const bool prosupport_ok = TrySimplifyOrVerifyPgProsupportAtBind(
				op->opfuncid,
				op->opresulttype,
				op->opcollid,
				op->inputcollid,
				false,
				op->args,
				can_rw_prosupport,
				&simplified_node,
				&prosupport_rethrow);
			if (prosupport_rethrow != nullptr)
				throw yaap::postgres::PgKernelErrorException(prosupport_rethrow);
			if (!prosupport_ok)
				throw yaap::UnsupportedQueryException(
					"PostgreSQL prosupport rejected constant arguments at bind time; delegating to PostgreSQL");
			if (simplified_node != nullptr)
			{
				if (IsA(simplified_node, Const))
				{
					ListCell *vlc = nullptr;
					foreach(vlc, op->args)
						EnsurePgOuterConstEvalValid(static_cast<::Node *>(lfirst(vlc)));
				}
				ProsupportSimplifyDepthGuard depth_guard;
				return BindExpression(simplified_node);
			}
		}

		const std::string op_name = LookupOpNameStr(op->opno);
		const bool op_strict_nonvol = InvokePgKernelCall([fid = op->opfuncid]() {
			return OidIsValid(fid) &&
				   func_strict(fid) &&
				   func_volatile(fid) != PROVOLATILE_VOLATILE &&
				   !PgFuncHasCustomOrDeniedExecAcl(fid);
		}) && !PgArgListHasCustomOrDeniedExecAcl(op->args);
		const int n_op_args = list_length(op->args);
		std::vector<::Node *> raw_op_args;
		std::vector<bool> op_arg_has_sublink;
		raw_op_args.reserve(static_cast<size_t>(std::max(0, n_op_args)));
		op_arg_has_sublink.reserve(static_cast<size_t>(std::max(0, n_op_args)));
		bool saw_op_plan_null = false;
		ListCell *lc;
		foreach(lc, op->args)
		{
			::Node *an = static_cast<::Node *>(lfirst(lc));
			raw_op_args.push_back(an);
			if (op_strict_nonvol && !saw_op_plan_null && an != nullptr &&
				InvokePgKernelCall([an]() { return IsPgNodeGuaranteedPlanTimeNullRaw(an); }))
			{
				saw_op_plan_null = true;
			}
			const bool has_sl = op_strict_nonvol && an != nullptr &&
				InvokePgKernelCall([an]() { return ContainsPgSubLinkOnlyWalker(an, nullptr); });
			op_arg_has_sublink.push_back(has_sl);
		}
		if (op_strict_nonvol && saw_op_plan_null && !PgArgListHasVolatile(op->args))
		{
			for (::Node *an : raw_op_args)
				EnsurePgOuterConstEvalValid(an);
			NoteHostAdapterBound();
			const LogicalType ret_lt = TypeBinder::BindType(
				static_cast<uint32_t>(op->opresulttype),
				SafeExprTypmod(pg_expr),
				static_cast<uint32_t>(op->opcollid),
				type_registry_).logical_type;
			return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(ret_lt));
		}
		std::vector<std::unique_ptr<yaap::Expression>> op_slots(raw_op_args.size());
		for (size_t i = 0; i < raw_op_args.size(); ++i)
		{
			if (op_arg_has_sublink[i])
				continue;
			op_slots[i] = BindExpression(raw_op_args[i]);
			if (!op_slots[i])
				throw yaap::UnsupportedQueryException("Failed to bind OpExpr argument");
			if (IsPlanTimeNullBoundExpr(op_slots[i].get()))
				saw_op_plan_null = true;
		}
		if (op_strict_nonvol && saw_op_plan_null && !PgArgListHasVolatile(op->args))
		{
			for (size_t i = 0; i < raw_op_args.size(); ++i)
			{
				if (!op_slots[i])
					EnsurePgOuterConstEvalValid(raw_op_args[i]);
			}
			NoteHostAdapterBound();
			const LogicalType ret_lt = TypeBinder::BindType(
				static_cast<uint32_t>(op->opresulttype),
				SafeExprTypmod(pg_expr),
				static_cast<uint32_t>(op->opcollid),
				type_registry_).logical_type;
			return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(ret_lt));
		}
		std::vector<std::unique_ptr<yaap::Expression>> args;
		args.reserve(raw_op_args.size());
		for (size_t i = 0; i < raw_op_args.size(); ++i)
		{
			if (!op_slots[i])
			{
				op_slots[i] = BindExpression(raw_op_args[i]);
				if (!op_slots[i])
					throw yaap::UnsupportedQueryException("Failed to bind OpExpr argument");
				if (IsPlanTimeNullBoundExpr(op_slots[i].get()))
					saw_op_plan_null = true;
			}
			args.push_back(std::move(op_slots[i]));
		}
		if (op_strict_nonvol && saw_op_plan_null && !PgArgListHasVolatile(op->args))
		{
			NoteHostAdapterBound();
			const LogicalType ret_lt = TypeBinder::BindType(
				static_cast<uint32_t>(op->opresulttype),
				SafeExprTypmod(pg_expr),
				static_cast<uint32_t>(op->opcollid),
				type_registry_).logical_type;
			return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(ret_lt));
		}

		/* Fold built-in constant boolean comparisons cleanly at bind time via F_* OID. */
		if (args.size() == 2 &&
			args[0]->type == yaap::ExpressionType::BOUND_CONSTANT &&
			args[1]->type == yaap::ExpressionType::BOUND_CONSTANT &&
			op->opresulttype == BOOLOID &&
			(op->opfuncid == F_BOOLEQ || op->opfuncid == F_BOOLNE ||
			 op->opfuncid == F_BOOLLT || op->opfuncid == F_BOOLLE ||
			 op->opfuncid == F_BOOLGT || op->opfuncid == F_BOOLGE))
		{
			const auto *lhs = static_cast<const yaap::BoundConstantExpression *>(args[0].get());
			const auto *rhs = static_cast<const yaap::BoundConstantExpression *>(args[1].get());
			bool cn0 = false, b0 = false, cn1 = false, b1 = false;
			if (lhs->return_type.id == LogicalTypeId::BOOLEAN &&
				rhs->return_type.id == LogicalTypeId::BOOLEAN &&
				TryEvalStaticBool3Val(lhs, cn0, b0) &&
				TryEvalStaticBool3Val(rhs, cn1, b1) &&
				!cn0 && !cn1)
			{
				bool cmp_res = false;
				switch (op->opfuncid)
				{
					case F_BOOLEQ: cmp_res = (b0 == b1); break;
					case F_BOOLNE: cmp_res = (b0 != b1); break;
					case F_BOOLLT: cmp_res = (!b0 && b1); break;
					case F_BOOLLE: cmp_res = (!b0 || b1); break;
					case F_BOOLGT: cmp_res = (b0 && !b1); break;
					case F_BOOLGE: cmp_res = (b0 || !b1); break;
					default: break;
				}
				return MakeTypedBoolConst(cmp_res);
			}
		}

		/* Fold constant date +/- interval and date +/- int expressions cleanly at bind time */
		if (args.size() == 2 &&
			args[0]->type == yaap::ExpressionType::BOUND_CONSTANT &&
			args[1]->type == yaap::ExpressionType::BOUND_CONSTANT &&
			(op_name == "+" || op_name == "-" || op_name == "*"))
		{
			const auto *lhs = static_cast<const yaap::BoundConstantExpression *>(args[0].get());
			const auto *rhs = static_cast<const yaap::BoundConstantExpression *>(args[1].get());
			if (!lhs->IsNull() && !rhs->IsNull())
			{
				const bool is_add = (op_name == "+");
				if (is_add || op_name == "-")
				{
					const bool l_iv = (lhs->return_type.id == LogicalTypeId::INTERVAL ||
									   (lhs->return_type.id == LogicalTypeId::EXTERNAL &&
										type_registry_.Find(lhs->return_type.ext_handle) &&
										type_registry_.Find(lhs->return_type.ext_handle)->host_type_tag == INTERVALOID));
					const bool r_iv = (rhs->return_type.id == LogicalTypeId::INTERVAL ||
									   (rhs->return_type.id == LogicalTypeId::EXTERNAL &&
										type_registry_.Find(rhs->return_type.ext_handle) &&
										type_registry_.Find(rhs->return_type.ext_handle)->host_type_tag == INTERVALOID));
					if (lhs->return_type.id == LogicalTypeId::DATE && r_iv)
					{
						Oid out_oid = InvalidOid;
						Datum out_d = (Datum) 0;
						if (TryFoldDateIntervalConst(lhs->Text().c_str(), rhs->Text().c_str(), is_add, out_oid, out_d))
							return BindConstDatum(out_oid, -1, InvalidOid, static_cast<uintptr_t>(out_d), false);
					}
					else if (is_add && l_iv && rhs->return_type.id == LogicalTypeId::DATE)
					{
						Oid out_oid = InvalidOid;
						Datum out_d = (Datum) 0;
						if (TryFoldDateIntervalConst(rhs->Text().c_str(), lhs->Text().c_str(), true, out_oid, out_d))
							return BindConstDatum(out_oid, -1, InvalidOid, static_cast<uintptr_t>(out_d), false);
					}
					else if (lhs->return_type.id == LogicalTypeId::DATE && rhs->return_type.IsIntegral() && rhs->val.HasInt64())
					{
						Datum out_d = (Datum) 0;
						if (TryFoldDateIntConst(lhs->Text().c_str(), rhs->val.GetInt64(), is_add, out_d))
							return BindConstDatum(DATEOID, -1, InvalidOid, static_cast<uintptr_t>(out_d), false);
					}
					else if (is_add && lhs->return_type.IsIntegral() && lhs->val.HasInt64() && rhs->return_type.id == LogicalTypeId::DATE)
					{
						Datum out_d = (Datum) 0;
						if (TryFoldDateIntConst(rhs->Text().c_str(), lhs->val.GetInt64(), true, out_d))
							return BindConstDatum(DATEOID, -1, InvalidOid, static_cast<uintptr_t>(out_d), false);
					}
				}
				if (lhs->val.HasInt64() && rhs->val.HasInt64() &&
					(op->opresulttype == INT2OID || op->opresulttype == INT4OID || op->opresulttype == INT8OID))
				{
					int64_t res = 0;
					bool ov = false;
					if (op_name == "+") ov = __builtin_add_overflow(lhs->val.GetInt64(), rhs->val.GetInt64(), &res);
					else if (op_name == "-") ov = __builtin_sub_overflow(lhs->val.GetInt64(), rhs->val.GetInt64(), &res);
					else ov = __builtin_mul_overflow(lhs->val.GetInt64(), rhs->val.GetInt64(), &res);
					if (!ov)
					{
						if (op->opresulttype == INT2OID &&
							res >= std::numeric_limits<int16_t>::min() &&
							res <= std::numeric_limits<int16_t>::max())
							return BindConstDatum(INT2OID, -1, InvalidOid, static_cast<uintptr_t>(Int16GetDatum(static_cast<int16>(res))), false);
						if (op->opresulttype == INT4OID &&
							res >= std::numeric_limits<int32_t>::min() &&
							res <= std::numeric_limits<int32_t>::max())
							return BindConstDatum(INT4OID, -1, InvalidOid, static_cast<uintptr_t>(Int32GetDatum(static_cast<int32>(res))), false);
						if (op->opresulttype == INT8OID)
							return BindConstDatum(INT8OID, -1, InvalidOid, static_cast<uintptr_t>(Int64GetDatum(res)), false);
					}
				}
				if (lhs->return_type.id == LogicalTypeId::DECIMAL &&
					rhs->return_type.id == LogicalTypeId::DECIMAL &&
					op->opresulttype == NUMERICOID &&
					(op->opfuncid == F_NUMERIC_ADD ||
					 op->opfuncid == F_NUMERIC_SUB ||
					 op->opfuncid == F_NUMERIC_MUL) &&
					PgArgListIsAllConsts(op->args, /*allow_builtin_stable=*/false, /*max_nodes=*/64))
				{
					const bool allow_scale_round = (pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT);
					const FoldedPgConstCopy folded_copy = FoldAndCopyConstNodeInPgTry(
						pg_expr, allow_scale_round, /*allow_builtin_stable=*/false);
					ScopedCopiedDatum datum_guard{
						folded_copy.datum, !folded_copy.isnull && !folded_copy.byval};
					if (folded_copy.eval_ok && folded_copy.fits_128 && folded_copy.got_const)
					{
						std::vector<const ::Node *> subtree_nodes;
						CollectImmutableConstTreeExprNodes(pg_expr, subtree_nodes);
						verified_const_numeric_nodes_.insert(subtree_nodes.begin(), subtree_nodes.end());
						return BindConstDatum(
							static_cast<uint32_t>(folded_copy.type),
							folded_copy.typmod,
							static_cast<uint32_t>(folded_copy.coll),
							static_cast<uintptr_t>(folded_copy.datum),
							folded_copy.isnull);
					}
				}
			}
		}

		auto bound_op_expr = FunctionBinder::BindOpExpr(
			op_name.c_str(),
			static_cast<uint32_t>(op->opfuncid),
			static_cast<uint32_t>(op->opresulttype),
			SafeExprTypmod(pg_expr),
			static_cast<uint32_t>(op->opcollid),
			static_cast<uint32_t>(op->inputcollid),
			std::move(args),
			type_registry_);
		const bool is_host_adapter =
			bound_op_expr &&
			bound_op_expr->type == yaap::ExpressionType::BOUND_FUNCTION &&
			static_cast<const yaap::BoundFunctionExpression *>(bound_op_expr.get())->bound_fn.provider ==
				yaap::core::FunctionProviderKind::HOST_ADAPTER;
		bool host_const_evaluated = false;
		if (is_host_adapter)
		{
			NoteHostAdapterBound();
			if (auto folded = TryFoldImmutableHostConstToExpr(
					pg_expr, op->opfuncid, op->args, bound_op_expr.get(), type_registry_, host_const_evaluated))
			{
				return folded;
			}
			if (host_const_evaluated)
			{
				std::vector<const ::Node *> subtree_nodes;
				CollectImmutableConstTreeExprNodes(pg_expr, subtree_nodes);
				verified_const_numeric_nodes_.insert(subtree_nodes.begin(), subtree_nodes.end());
			}
		}
		if (!host_const_evaluated)
		{
			VerifyImmutableConstNumericFits128Bit(
				pg_expr, op->opfuncid, op->opresulttype, op->args, is_host_adapter);
		}
		return bound_op_expr;
	}

	if (IsA(pg_expr, DistinctExpr))
	{
		OpExpr *op = reinterpret_cast<OpExpr *>(pg_expr);
		InvokePgKernelCall([&]() { set_opfuncid(op); });
		if (list_length(op->args) != 2)
			throw yaap::UnsupportedQueryException("Unsupported DistinctExpr arity");

		std::vector<std::unique_ptr<yaap::Expression>> eq_args;
		eq_args.push_back(BindExpression(static_cast<::Node *>(list_nth(op->args, 0))));
		eq_args.push_back(BindExpression(static_cast<::Node *>(list_nth(op->args, 1))));
		if (!eq_args[0] || !eq_args[1])
			throw yaap::UnsupportedQueryException("Failed to bind DistinctExpr operands");

		auto eq_expr = FunctionBinder::BindOpExpr(
			"=",
			static_cast<uint32_t>(op->opfuncid),
			BOOLOID,
			-1,
			InvalidOid,
			static_cast<uint32_t>(op->inputcollid),
			std::move(eq_args),
			type_registry_);
		if (auto *fn = dynamic_cast<yaap::BoundFunctionExpression *>(eq_expr.get()))
		{
			switch (fn->bound_fn.native_kernel_id)
			{
				case NativeKernelId::kCmpU8:
				case NativeKernelId::kCmpI16:
				case NativeKernelId::kCmpI32:
				case NativeKernelId::kCmpI64:
				case NativeKernelId::kCmpU32:
				case NativeKernelId::kCmpDec:
				case NativeKernelId::kCmpF32:
				case NativeKernelId::kCmpF64:
				case NativeKernelId::kCmpStrEqNe:
				case NativeKernelId::kCmpBytesEqNe:
				case NativeKernelId::kCmpInterval:
				case NativeKernelId::kCmpTimetz:
					fn->function_name = "is_distinct";
					fn->bound_fn.bind_data = core::KernelBindData::Cmp(CmpKind::IS_DISTINCT);
					return eq_expr;
				default:
					break;
			}
			if (ExpressionContainsSubquery(fn))
			{
				BoundFunction placeholder = FunctionRegistry::Instance().MakeNativeBoundFunction(
					NativeKernelId::kCopySlot, "__deferred_distinct_from", {}, LogicalType::Boolean());
				auto deferred = std::make_unique<yaap::BoundFunctionExpression>(
					"__deferred_distinct_from", std::move(placeholder), LogicalType::Boolean());
				deferred->children.push_back(std::move(eq_expr));
				return deferred;
			}
			return ExpandDistinctExprCase(std::move(eq_expr));
		}
		throw yaap::UnsupportedQueryException("Unsupported DistinctExpr binding");
	}

	if (IsA(pg_expr, NullIfExpr))
	{
		OpExpr *op = reinterpret_cast<OpExpr *>(pg_expr);
		InvokePgKernelCall([&]() { set_opfuncid(op); });
		if (list_length(op->args) != 2)
			throw yaap::UnsupportedQueryException("Unsupported NullIfExpr arity");
		{
			int const_budget = 64;
			if (PgNodeIsImmutableConstTree(
					pg_expr, /*allow_builtin_stable=*/false, 0, &const_budget))
			{
				const bool allow_scale_round = (pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT);
				const FoldedPgConstCopy folded_copy = FoldAndCopyConstNodeInPgTry(
					pg_expr, allow_scale_round, /*allow_builtin_stable=*/false);
				ScopedCopiedDatum datum_guard{
					folded_copy.datum, !folded_copy.isnull && !folded_copy.byval};
				if (!folded_copy.eval_ok)
				{
					throw yaap::UnsupportedQueryException(
						"Immutable constant NullIfExpr raised plan-time evaluation error; delegating to PostgreSQL");
				}
				if (!folded_copy.fits_128)
				{
					throw yaap::UnsupportedQueryException(
						"Constant NUMERIC NullIfExpr result exceeds 128-bit fixed-point capacity");
				}
				if (folded_copy.got_const)
				{
					std::vector<const ::Node *> subtree_nodes;
					CollectImmutableConstTreeExprNodes(pg_expr, subtree_nodes);
					verified_const_numeric_nodes_.insert(subtree_nodes.begin(), subtree_nodes.end());
					return BindConstDatum(
						static_cast<uint32_t>(folded_copy.type),
						folded_copy.typmod,
						static_cast<uint32_t>(folded_copy.coll),
						static_cast<uintptr_t>(folded_copy.datum),
						folded_copy.isnull);
				}
			}
		}

		::Node *raw_a = static_cast<::Node *>(list_nth(op->args, 0));
		::Node *raw_b = static_cast<::Node *>(list_nth(op->args, 1));
		LogicalType ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(SafeExprType(pg_expr)),
			SafeExprTypmod(pg_expr),
			static_cast<uint32_t>(SafeExprCollation(pg_expr)),
			type_registry_).logical_type;
		const bool reconcile_untyped = (SafeExprTypmod(pg_expr) < VARHDRSZ);
		const bool op_nonvol = InvokePgKernelCall([fid = op->opfuncid]() {
			return !OidIsValid(fid) ||
				   (func_volatile(fid) != PROVOLATILE_VOLATILE &&
					!PgFuncHasCustomOrDeniedExecAcl(fid));
		});

		auto a = BindExpression(raw_a);
		if (!a)
			throw yaap::UnsupportedQueryException("Failed to bind NullIfExpr operands");
		/*
		 * Match PostgreSQL's eval_const_expressions_mutator (T_NullIfExpr):
		 * if either input simplifies to a plan-time NULL Const (and neither the
		 * equality operator nor a discarded sibling is volatile or ACL-restricted),
		 * return arg0 directly at plan time without executing arg1 or flattening
		 * SubLinks inside arg1.
		 */
		if (op_nonvol && IsPlanTimeNullBoundExpr(a.get()) &&
			!InvokePgKernelCall([raw_b]() {
				return raw_b != nullptr &&
					   (contain_volatile_functions(raw_b) ||
						PgNodeHasCustomOrDeniedExecAclWalker(raw_b, nullptr));
			}))
		{
			EnsurePgOuterConstEvalValid(raw_b);
			NoteHostAdapterBound();
			return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(ret_lt));
		}

		auto b = BindExpression(raw_b);
		if (!b)
			throw yaap::UnsupportedQueryException("Failed to bind NullIfExpr operands");
		if (op_nonvol && IsPlanTimeNullBoundExpr(b.get()))
		{
			NoteHostAdapterBound();
			if (reconcile_untyped)
				ret_lt = ReconcileUntypedDecimalBranches(ret_lt, {a.get()});
			return CastOrAdoptType(std::move(a), ret_lt, type_registry_);
		}

		if (ExpressionContainsSubquery(a.get()))
		{
			BoundFunction placeholder = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kCopySlot, "__deferred_nullif", {}, ret_lt);
			placeholder.bind_data.flags = reconcile_untyped ? 1u : 0u;
			placeholder.bind_data.i32 = static_cast<int32_t>(op->opfuncid);
			placeholder.bind_data.i64 = static_cast<int64_t>(op->inputcollid);
			auto deferred = std::make_unique<yaap::BoundFunctionExpression>(
				"__deferred_nullif", std::move(placeholder), ret_lt);
			deferred->children.push_back(std::move(a));
			deferred->children.push_back(std::move(b));
			return deferred;
		}
		return ExpandNullIfCase(
			std::move(a),
			std::move(b),
			static_cast<uint32_t>(op->opfuncid),
			static_cast<uint32_t>(op->inputcollid),
			reconcile_untyped,
			ret_lt,
			type_registry_);
	}

	if (IsA(pg_expr, BoolExpr))
	{
		BoolExpr *b = reinterpret_cast<BoolExpr *>(pg_expr);
		yaap::ConjunctionKind kind = yaap::ConjunctionKind::AND;
		switch (b->boolop)
		{
			case AND_EXPR: kind = yaap::ConjunctionKind::AND; break;
			case OR_EXPR:  kind = yaap::ConjunctionKind::OR;  break;
			case NOT_EXPR: kind = yaap::ConjunctionKind::NOT; break;
			default:
				throw yaap::UnsupportedQueryException("Unsupported BoolExpr operator");
		}
		auto bool_expr = std::make_unique<yaap::BoundConjunctionExpression>(kind);
		if (kind == yaap::ConjunctionKind::AND || kind == yaap::ConjunctionKind::OR)
		{
			const bool is_or = (kind == yaap::ConjunctionKind::OR);
			std::vector<::Node *> raw_args;
			std::vector<bool> arg_has_sublink;
			ListCell *lc;
			foreach(lc, b->args)
			{
				::Node *an = static_cast<::Node *>(lfirst(lc));
				raw_args.push_back(an);
				const bool has_sl = InvokePgKernelCall([an]() {
					return ContainsPgSubLinkOnlyWalker(an, nullptr);
				});
				arg_has_sublink.push_back(has_sl);
			}
			std::vector<std::unique_ptr<yaap::Expression>> slots(raw_args.size());
			/*
			 * Match PostgreSQL's simplify_and_arguments / simplify_or_arguments:
			 * evaluate non-SubLink arguments left-to-right (SubLinks themselves
			 * are not entered by eval_const_expressions until SS_process_sublinks)
			 * and stop immediately once a plan-time FALSE (AND) or TRUE (OR)
			 * short-circuits all non-volatile siblings.
			 */
			for (size_t i = 0; i < raw_args.size(); ++i)
			{
				if (arg_has_sublink[i])
					continue;
				in_filter_truth_context_ = in_filter_truth_ctx;
				slots[i] = BindExpression(raw_args[i]);
				in_filter_truth_context_ = false;
				if (!slots[i])
					throw yaap::UnsupportedQueryException("Failed to bind BoolExpr argument");
				bool cn = false, cv = false;
				if (TryEvalStaticBool3Val(slots[i].get(), cn, cv))
				{
					const bool short_circuited_from_filter_null = (in_filter_truth_ctx && cn);
					if (short_circuited_from_filter_null)
					{
						cn = false;
						cv = false;
						slots[i] = MakeTypedBoolConst(false);
					}
					if (!cn && cv == is_or)
					{
						bool other_volatile = false;
						for (size_t j = 0; j < raw_args.size(); ++j)
						{
							if (j == i)
								continue;
							if (InvokePgKernelCall([n = raw_args[j]]() {
									return contain_volatile_functions(n);
								}))
							{
								other_volatile = true;
								break;
							}
						}
						if (!other_volatile)
						{
							const size_t check_limit =
								short_circuited_from_filter_null ? raw_args.size() : i;
							for (size_t j = 0; j < check_limit; ++j)
							{
								if (j != i && !slots[j])
									EnsurePgOuterConstEvalValid(raw_args[j]);
							}
							return MakeTypedBoolConst(is_or);
						}
					}
				}
			}
			bool_expr->children.reserve(raw_args.size());
			for (size_t i = 0; i < raw_args.size(); ++i)
			{
				if (!slots[i])
				{
					in_filter_truth_context_ = in_filter_truth_ctx;
					slots[i] = BindExpression(raw_args[i]);
					in_filter_truth_context_ = false;
					if (!slots[i])
						throw yaap::UnsupportedQueryException("Failed to bind BoolExpr argument");
				}
				bool_expr->children.push_back(std::move(slots[i]));
			}
		}
		else
		{
			ListCell *lc;
			foreach(lc, b->args)
			{
				auto ch = BindExpression(static_cast<::Node *>(lfirst(lc)));
				if (!ch)
					throw yaap::UnsupportedQueryException("Failed to bind BoolExpr argument");
				bool_expr->children.push_back(std::move(ch));
			}
		}
		bool cn = false, cv = false;
		if (TryEvalStaticBool3Val(bool_expr.get(), cn, cv))
		{
			if (in_filter_truth_ctx && cn)
				return MakeTypedBoolConst(false);
			return cn
				? std::make_unique<yaap::BoundConstantExpression>(
					  yaap::core::Value::Null(LogicalType::Boolean()))
				: MakeTypedBoolConst(cv);
		}
		return bool_expr;
	}

	if (IsA(pg_expr, ScalarArrayOpExpr))
	{
		ScalarArrayOpExpr *saop = reinterpret_cast<ScalarArrayOpExpr *>(pg_expr);
		if (list_length(saop->args) != 2)
			throw yaap::UnsupportedQueryException("Unsupported ScalarArrayOpExpr arity");

		::Node *lhs_node = static_cast<::Node *>(linitial(saop->args));
		::Node *rhs_node = static_cast<::Node *>(lsecond(saop->args));
		auto lhs = BindExpression(lhs_node);
		if (!lhs)
			throw yaap::UnsupportedQueryException("Failed to bind ScalarArrayOpExpr LHS");

		const std::string opname = LookupOpNameStr(saop->opno);
		const Oid opfuncid = InvokePgKernelCall([&]() { return get_opcode(saop->opno); });
		if (opname.empty() || !OidIsValid(opfuncid))
			throw yaap::UnsupportedQueryException("ScalarArrayOpExpr missing operator proc");

		std::vector<std::unique_ptr<yaap::Expression>> elem_exprs;
		bool expand_inline = false;
		bool all_const_elems = false;

		if (rhs_node != nullptr && IsA(rhs_node, Const))
		{
			Const *con = reinterpret_cast<Const *>(rhs_node);
			if (con->constisnull)
				return std::make_unique<yaap::BoundConstantExpression>(
					yaap::core::Value::Null(LogicalType::Boolean()));
			Oid elem_type = InvokePgKernelCall([&]() { return get_element_type(con->consttype); });
			if (!OidIsValid(elem_type))
				throw yaap::UnsupportedQueryException("Unsupported ScalarArrayOpExpr non-array RHS");
			int16 typlen = 0;
			bool typbyval = false;
			char typalign = 0;
			InvokePgKernelCall([&]() {
				get_typlenbyvalalign(elem_type, &typlen, &typbyval, &typalign);
			});
			Datum *datums_raw = nullptr;
			bool *nulls_raw = nullptr;
			int nelems = 0;
			InvokePgKernelCall([&]() {
				ArrayType *arr_val = DatumGetArrayTypeP(con->constvalue);
				deconstruct_array(arr_val,
								  elem_type, typlen, typbyval, typalign,
								  &datums_raw, &nulls_raw, &nelems);
				if (reinterpret_cast<struct varlena *>(arr_val) !=
					reinterpret_cast<struct varlena *>(DatumGetPointer(con->constvalue)))
					pfree(arr_val);
			});
			ScopedPallocPtr<Datum> datums(datums_raw);
			ScopedPallocPtr<bool> nulls(nulls_raw);
			if (nelems > 65536)
				throw yaap::UnsupportedQueryException("ScalarArrayOpExpr exceeds rewrite threshold");
			elem_exprs.reserve(static_cast<size_t>(nelems));
			for (int i = 0; i < nelems; ++i)
				elem_exprs.push_back(BindConstDatum(
					static_cast<uint32_t>(elem_type),
					-1,
					static_cast<uint32_t>(saop->inputcollid),
					static_cast<uintptr_t>(datums.get()[i]),
					nulls.get()[i]));
			expand_inline = true;
			all_const_elems = true;
		}
		else if (rhs_node != nullptr && IsA(rhs_node, ArrayExpr) &&
				 !reinterpret_cast<ArrayExpr *>(rhs_node)->multidims &&
				 list_length(reinterpret_cast<ArrayExpr *>(rhs_node)->elements) <= 64 &&
				 !InvokePgKernelCall([lhs_node]() { return contain_volatile_functions(lhs_node); }))
		{
			ArrayExpr *arr = reinterpret_cast<ArrayExpr *>(rhs_node);
			elem_exprs.reserve(static_cast<size_t>(list_length(arr->elements)));
			all_const_elems = true;
			ListCell *lc;
			foreach(lc, arr->elements)
			{
				auto ec = BindExpression(static_cast<::Node *>(lfirst(lc)));
				if (!ec)
					throw yaap::UnsupportedQueryException("Failed to bind ScalarArrayOpExpr element");
				if (ec->type != yaap::ExpressionType::BOUND_CONSTANT)
					all_const_elems = false;
				elem_exprs.push_back(std::move(ec));
			}
			expand_inline = true;
		}
		else if (rhs_node != nullptr && IsA(rhs_node, ArrayCoerceExpr) &&
				 reinterpret_cast<ArrayCoerceExpr *>(rhs_node)->arg != nullptr &&
				 IsA(reinterpret_cast<ArrayCoerceExpr *>(rhs_node)->arg, ArrayExpr) &&
				 !reinterpret_cast<ArrayExpr *>(reinterpret_cast<ArrayCoerceExpr *>(rhs_node)->arg)->multidims &&
				 list_length(reinterpret_cast<ArrayExpr *>(reinterpret_cast<ArrayCoerceExpr *>(rhs_node)->arg)->elements) <= 64 &&
				 !InvokePgKernelCall([lhs_node]() { return contain_volatile_functions(lhs_node); }))
		{
			ArrayExpr *arr = reinterpret_cast<ArrayExpr *>(reinterpret_cast<ArrayCoerceExpr *>(rhs_node)->arg);
			bool ok_const = true;
			ListCell *lc;
			foreach(lc, arr->elements)
			{
				auto ec = BindExpression(static_cast<::Node *>(lfirst(lc)));
				if (!ec || ec->type != yaap::ExpressionType::BOUND_CONSTANT)
				{
					ok_const = false;
					break;
				}
				elem_exprs.push_back(std::move(ec));
			}
			if (!ok_const)
				throw yaap::UnsupportedQueryException("Unsupported non-constant element inside IN/ANY/ALL array");
			expand_inline = true;
			all_const_elems = true;
		}

		if (expand_inline)
		{
			if (elem_exprs.empty())
				return MakeTypedBoolConst(!saop->useOr);

			bool has_subquery = ExpressionContainsSubquery(lhs.get());
			for (const auto &ec : elem_exprs)
			{
				if (ExpressionContainsSubquery(ec.get()))
				{
					has_subquery = true;
					break;
				}
			}
			if (has_subquery)
			{
				const std::string deferred_name = "__deferred_saop:" + opname;
				BoundFunction placeholder = FunctionRegistry::Instance().MakeNativeBoundFunction(
					NativeKernelId::kCopySlot, deferred_name, {}, LogicalType::Boolean());
				placeholder.bind_data.flags = saop->useOr ? 1u : 0u;
				placeholder.bind_data.i32 = static_cast<int32_t>(opfuncid);
				placeholder.bind_data.i64 = static_cast<int64_t>(saop->inputcollid);
				auto deferred = std::make_unique<yaap::BoundFunctionExpression>(
					deferred_name, std::move(placeholder), LogicalType::Boolean());
				deferred->children.reserve(1 + elem_exprs.size());
				deferred->children.push_back(std::move(lhs));
				for (auto &ec : elem_exprs)
					deferred->children.push_back(std::move(ec));
				return deferred;
			}

			if (all_const_elems)
			{
				const yaap::BoundColumnRefExpression *base = nullptr;
				int prefix_len = 0;
				const bool det_coll =
					!OidIsValid(saop->inputcollid) ||
					InvokePgKernelCall([&]() { return get_collation_isdeterministic(saop->inputcollid); });
				if (saop->useOr && opfuncid == F_TEXTEQ && det_coll &&
					GetDatabaseEncoding() == PG_UTF8 &&
					IsPrefixSliceExpr(lhs.get(), base, prefix_len) &&
					base->return_type.id == LogicalTypeId::VARCHAR &&
					base->return_type.SupportsByteHashEq())
				{
					bool prefix_ok = true;
					for (const auto &ec : elem_exprs)
					{
						const auto *c = static_cast<const yaap::BoundConstantExpression *>(ec.get());
						if (c->IsNull() ||
							c->Text().size() > static_cast<size_t>(std::numeric_limits<int>::max()) ||
							InvokePgKernelCall([&]() {
								return pg_mbstrlen_with_len(c->Text().data(), static_cast<int>(c->Text().size()));
							}) != prefix_len)
						{
							prefix_ok = false;
							break;
						}
					}
					if (prefix_ok)
					{
						auto disj = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::OR);
						for (const auto &ec : elem_exprs)
						{
							const auto *c = static_cast<const yaap::BoundConstantExpression *>(ec.get());
							disj->children.push_back(BuildPrefixLikePredicate(*base, c->Text()));
						}
						return (disj->children.size() == 1) ? std::move(disj->children[0]) : std::move(disj);
					}
				}
			}

			return ExpandScalarArrayOp(
				std::move(lhs),
				std::move(elem_exprs),
				saop->useOr,
				opname,
				static_cast<uint32_t>(opfuncid),
				static_cast<uint32_t>(saop->inputcollid),
				type_registry_);
		}

		/* Dynamic RHS path (array column, $1 param, dynamic ArrayExpr, etc.) */
		auto rhs = BindExpression(rhs_node);
		if (!rhs)
			throw yaap::UnsupportedQueryException("Failed to bind ScalarArrayOpExpr array RHS");
		if (!lhs->return_type.IsValid() || !lhs->return_type.IsPassThroughSafe() ||
			!rhs->return_type.IsValid() || !rhs->return_type.IsPassThroughSafe())
			throw yaap::UnsupportedQueryException("Unsupported ScalarArrayOpExpr operand type");

		const Oid arr_oid = SafeExprType(rhs_node);
		const Oid elem_oid = InvokePgKernelCall([&]() { return get_element_type(arr_oid); });
		if (!OidIsValid(elem_oid))
			throw yaap::UnsupportedQueryException("Unsupported non-array ScalarArrayOpExpr RHS");

		ScopedSysCacheTuple proc_tup =
			ScopedSysCacheTuple::Search1(PROCOID, ObjectIdGetDatum(opfuncid));
		if (!proc_tup.valid())
			throw yaap::UnsupportedQueryException("ScalarArrayOpExpr missing pg_proc entry");
		Form_pg_proc proc = reinterpret_cast<Form_pg_proc>(GETSTRUCT(proc_tup.get()));
		const bool is_srf = proc->proretset;
		const char provol = proc->provolatile;
		const char propar = proc->proparallel;
		const bool is_strict = proc->proisstrict;
		const int pronargs = proc->pronargs;
		bool has_custom_proacl = false;
		InvokePgKernelCall([&]() {
			bool proacl_isnull = true;
			(void) SysCacheGetAttr(PROCOID, proc_tup.get(), Anum_pg_proc_proacl, &proacl_isnull);
			has_custom_proacl = !proacl_isnull;
		});
		proc_tup.Reset();

		if (is_srf || provol == PROVOLATILE_VOLATILE || propar != PROPARALLEL_SAFE || pronargs != 2)
			throw yaap::UnsupportedQueryException("ScalarArrayOpExpr operator proc not parallel-safe non-volatile binary");

		PgScalarArrayOpPayload payload{};
		std::memset(static_cast<void *>(&payload), 0, sizeof(payload));
		payload.magic = kPgHostScalarArrayOpMagic;
		payload.op_func_oid = static_cast<uint32_t>(opfuncid);
		payload.input_collid = static_cast<uint32_t>(saop->inputcollid);
		payload.elem_type_oid = static_cast<uint32_t>(elem_oid);
		payload.use_or = saop->useOr ? 1 : 0;
		payload.fn_strict = is_strict ? 1 : 0;
		payload.provolatile = static_cast<uint8_t>(provol);
		payload.lhs_codec = BuildColumnCodecSpec(lhs->return_type, type_registry_);
		payload.arr_codec = BuildColumnCodecSpec(rhs->return_type, type_registry_);

		uint8_t env_deps = yaap::core::kFuncEnvDepNone;
		if (OidIsValid(saop->inputcollid) &&
			saop->inputcollid != C_COLLATION_OID)
			env_deps |= yaap::core::kFuncEnvDepCollation;
		if (lhs->return_type.id == LogicalTypeId::TIMESTAMPTZ ||
			lhs->return_type.id == LogicalTypeId::TIMETZ)
			env_deps |= yaap::core::kFuncEnvDepTimezone;
		if (provol != PROVOLATILE_IMMUTABLE)
			env_deps |= yaap::core::kFuncEnvDepSessionGuc;
		if (has_custom_proacl ||
			InvokePgKernelCall([opfuncid]() {
				return object_aclcheck(
					ProcedureRelationId, opfuncid, GetUserId(), ACL_EXECUTE) != ACLCHECK_OK;
			}))
		{
			env_deps |= yaap::core::kFuncEnvDepNoExecAcl;
		}

		NoteHostAdapterBound();
		const std::string fname = saop->useOr ? ("scalar_array_any:" + opname) : ("scalar_array_all:" + opname);
		BoundFunction bf;
		bf.provider = yaap::core::FunctionProviderKind::HOST_ADAPTER;
		bf.native_kernel_id = NativeKernelId::kNone;
		bf.canonical_name = fname;
		bf.kernel_hash = yaap::core::Fnv1a64(fname);
		bf.signature.name = fname;
		bf.signature.return_type = LogicalType::Boolean();
		bf.signature.arg_types = {lhs->return_type, rhs->return_type};
		bf.properties.deterministic = (provol == PROVOLATILE_IMMUTABLE);
		bf.properties.default_null_behavior = false;
		bf.properties.can_throw_on_active_row = true;
		bf.properties.env_deps = env_deps;
		bf.properties.placement = yaap::core::ExecutionPlacement::ANY_WORKER;
		bf.host_payload.resize(sizeof(payload));
		std::memcpy(bf.host_payload.data(), &payload, sizeof(payload));

		auto fn = std::make_unique<yaap::BoundFunctionExpression>(fname, std::move(bf), LogicalType::Boolean());
		fn->children.push_back(std::move(lhs));
		fn->children.push_back(std::move(rhs));
		return fn;
	}

	if (IsA(pg_expr, NullTest))
	{
		NullTest *test = reinterpret_cast<NullTest *>(pg_expr);
		if (test->argisrow)
		{
			if (test->arg == nullptr || !IsA(test->arg, RowExpr))
				throw yaap::UnsupportedQueryException("Unsupported non-RowExpr row-level NullTest");
			RowExpr *row = reinterpret_cast<RowExpr *>(test->arg);
			if (InvokePgKernelCall([row]() {
					return contain_volatile_functions(reinterpret_cast<::Node *>(row));
				}))
				throw yaap::UnsupportedQueryException("Unsupported volatile expression in row-level NullTest");
			const int n = list_length(row->args);
			if (n == 0)
				return MakeTypedBoolConst(true);
			const bool check_not_null = (test->nulltesttype != IS_NULL);
			std::vector<std::unique_ptr<yaap::Expression>> checks;
			checks.reserve(static_cast<size_t>(n));
			ListCell *lc;
			foreach(lc, row->args)
			{
				::Node *field = static_cast<::Node *>(lfirst(lc));
				if (field == nullptr || IsA(field, RowExpr) ||
					InvokePgKernelCall([field]() { return type_is_rowtype(exprType(field)); }))
					throw yaap::UnsupportedQueryException("Unsupported nested composite field in row NullTest");
				auto bound_field = BindExpression(field);
				if (!bound_field)
					throw yaap::UnsupportedQueryException("Failed to bind row NullTest field");
				checks.push_back(MakeNullCheckExpr(check_not_null, std::move(bound_field)));
			}
			if (checks.size() == 1)
				return std::move(checks[0]);
			auto conj = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::AND);
			conj->children = std::move(checks);
			return conj;
		}
		auto child_expr = BindExpression(reinterpret_cast<::Node *>(test->arg));
		if (!child_expr)
			throw yaap::UnsupportedQueryException("Failed to bind NullTest operand");
		if (child_expr->type == yaap::ExpressionType::BOUND_CONSTANT)
		{
			const auto *c = static_cast<const yaap::BoundConstantExpression *>(child_expr.get());
			const bool want_not_null = (test->nulltesttype != IS_NULL);
			return MakeTypedBoolConst(c->IsNull() ? !want_not_null : want_not_null);
		}
		return MakeNullCheckExpr(test->nulltesttype != IS_NULL, std::move(child_expr));
	}

	if (IsA(pg_expr, BooleanTest))
	{
		BooleanTest *test = reinterpret_cast<BooleanTest *>(pg_expr);
		auto arg = BindExpression(reinterpret_cast<::Node *>(test->arg));
		if (!arg)
			throw yaap::UnsupportedQueryException("Failed to bind BooleanTest operand");

		switch (test->booltesttype)
		{
			case IS_UNKNOWN:
				return MakeNullCheckExpr(false, std::move(arg));
			case IS_NOT_UNKNOWN:
				return MakeNullCheckExpr(true, std::move(arg));
			case IS_TRUE:
			case IS_NOT_TRUE:
			{
				const bool is_true = (test->booltesttype == IS_TRUE);
				auto c = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
				c->case_checks.push_back(yaap::CaseCheck{std::move(arg), MakeTypedBoolConst(is_true)});
				c->else_expr = MakeTypedBoolConst(!is_true);
				return c;
			}
			case IS_FALSE:
			case IS_NOT_FALSE:
				return MakeBoolIsFalseExpr(test->booltesttype == IS_NOT_FALSE, std::move(arg));
		}
	}

	if (IsA(pg_expr, ArrayExpr))
	{
		ArrayExpr *arr = reinterpret_cast<ArrayExpr *>(pg_expr);
		if (arr->multidims)
			throw yaap::UnsupportedQueryException("Unsupported multidimensional ArrayExpr");

		const int n = list_length(arr->elements);
		bool all_const = true;
		std::vector<Const *> const_elems;
		const_elems.reserve(static_cast<size_t>(n));
		ListCell *lc;
		foreach(lc, arr->elements)
		{
			::Node *elem = static_cast<::Node *>(lfirst(lc));
			if (elem != nullptr && IsA(elem, RelabelType))
				elem = reinterpret_cast<::Node *>(reinterpret_cast<RelabelType *>(elem)->arg);
			if (elem == nullptr || !IsA(elem, Const))
			{
				all_const = false;
				break;
			}
			const_elems.push_back(reinterpret_cast<Const *>(elem));
		}

		int16 typlen = 0;
		bool typbyval = false;
		char typalign = 0;
		InvokePgKernelCall([&]() {
			get_typlenbyvalalign(arr->element_typeid, &typlen, &typbyval, &typalign);
		});

		if (all_const)
		{
			ScopedPallocPtr<Datum> datums(InvokePgKernelCall([&]() {
				return static_cast<Datum *>(palloc0(sizeof(Datum) * std::max(1, n)));
			}));
			ScopedPallocPtr<bool> nulls(InvokePgKernelCall([&]() {
				return static_cast<bool *>(palloc0(sizeof(bool) * std::max(1, n)));
			}));
			for (int i = 0; i < n; ++i)
			{
				datums.get()[i] = const_elems[static_cast<size_t>(i)]->constvalue;
				nulls.get()[i] = const_elems[static_cast<size_t>(i)]->constisnull;
			}
			int dim = n;
			int lbound = 1;
			ScopedPallocPtr<ArrayType> pg_arr(InvokePgKernelCall([&]() {
				return (n == 0)
					? construct_empty_array(arr->element_typeid)
					: construct_md_array(datums.get(), nulls.get(), 1, &dim, &lbound,
										 arr->element_typeid, typlen, typbyval, typalign);
			}));
			datums.Reset();
			nulls.Reset();
			return BindConstDatum(
				static_cast<uint32_t>(arr->array_typeid),
				-1,
				static_cast<uint32_t>(arr->array_collid),
				static_cast<uintptr_t>(PointerGetDatum(pg_arr.get())),
				false);
		}

		if (n > 255)
			throw yaap::UnsupportedQueryException("Unsupported ArrayExpr with > 255 elements");

		const TypeBindResult ret_bind = TypeBinder::BindType(
			static_cast<uint32_t>(arr->array_typeid),
			-1,
			static_cast<uint32_t>(arr->array_collid),
			type_registry_);
		const TypeBindResult elem_bind = TypeBinder::BindType(
			static_cast<uint32_t>(arr->element_typeid),
			-1,
			static_cast<uint32_t>(arr->array_collid),
			type_registry_);
		if (!ret_bind.logical_type.IsValid() || !ret_bind.logical_type.IsPassThroughSafe() ||
			!elem_bind.logical_type.IsValid() || !elem_bind.logical_type.IsPassThroughSafe())
			throw yaap::UnsupportedQueryException("Unsupported non-constant ArrayExpr type");

		std::vector<std::unique_ptr<yaap::Expression>> children;
		std::vector<LogicalType> arg_types;
		std::vector<PgColumnCodecSpec> arg_codecs;
		children.reserve(static_cast<size_t>(n));
		arg_types.reserve(static_cast<size_t>(n));
		arg_codecs.reserve(static_cast<size_t>(n));

		foreach(lc, arr->elements)
		{
			auto elem_expr = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!elem_expr)
				throw yaap::UnsupportedQueryException("Failed to bind ArrayExpr element");
			elem_expr = CastOrAdoptType(std::move(elem_expr), elem_bind.logical_type, type_registry_);
			if (!elem_expr->return_type.IsValid() || !elem_expr->return_type.IsPassThroughSafe())
				throw yaap::UnsupportedQueryException("Unsupported ArrayExpr element type");
			arg_types.push_back(elem_expr->return_type);
			arg_codecs.push_back(BuildColumnCodecSpec(elem_expr->return_type, type_registry_));
			children.push_back(std::move(elem_expr));
		}

		PgArrayConstructPayloadHeader hdr{};
		std::memset(static_cast<void *>(&hdr), 0, sizeof(hdr));
		hdr.magic = kPgHostArrayConstructMagic;
		hdr.elem_type_oid = static_cast<uint32_t>(arr->element_typeid);
		hdr.array_type_oid = static_cast<uint32_t>(arr->array_typeid);
		hdr.n_elems = static_cast<uint16_t>(n);
		hdr.typlen = typlen;
		hdr.typbyval = typbyval ? 1 : 0;
		hdr.typalign = typalign;
		hdr.return_codec = ret_bind.codec;

		NoteHostAdapterBound();
		BoundFunction bf;
		bf.provider = yaap::core::FunctionProviderKind::HOST_ADAPTER;
		bf.native_kernel_id = NativeKernelId::kNone;
		bf.canonical_name = "array_construct";
		bf.kernel_hash = yaap::core::Fnv1a64("array_construct");
		bf.signature.name = "array_construct";
		bf.signature.return_type = ret_bind.logical_type;
		bf.signature.arg_types = std::move(arg_types);
		bf.properties.deterministic = true;
		bf.properties.default_null_behavior = false;
		bf.properties.can_throw_on_active_row = true;
		bf.properties.env_deps = yaap::core::kFuncEnvDepNone;
		bf.properties.placement = yaap::core::ExecutionPlacement::ANY_WORKER;
		bf.host_payload.resize(
			sizeof(PgArrayConstructPayloadHeader) +
			static_cast<size_t>(n) * sizeof(PgColumnCodecSpec));
		std::memcpy(bf.host_payload.data(), &hdr, sizeof(hdr));
		if (n > 0)
			std::memcpy(bf.host_payload.data() + sizeof(hdr),
						arg_codecs.data(),
						static_cast<size_t>(n) * sizeof(PgColumnCodecSpec));

		auto fn = std::make_unique<yaap::BoundFunctionExpression>(
			"array_construct", std::move(bf), ret_bind.logical_type);
		fn->children = std::move(children);
		return fn;
	}

	if (IsA(pg_expr, RowCompareExpr))
	{
		RowCompareExpr *rc = reinterpret_cast<RowCompareExpr *>(pg_expr);
		if (rc->cmptype != COMPARE_LT && rc->cmptype != COMPARE_LE &&
			rc->cmptype != COMPARE_GT && rc->cmptype != COMPARE_GE)
			throw yaap::UnsupportedQueryException("Unsupported RowCompareExpr comparison type");
		const int n = list_length(rc->opnos);
		if (n <= 0 ||
			list_length(rc->largs) != n ||
			list_length(rc->rargs) != n ||
			list_length(rc->opfamilies) != n ||
			list_length(rc->inputcollids) != n)
			throw yaap::UnsupportedQueryException("Malformed RowCompareExpr argument lists");
		if (InvokePgKernelCall([rc]() {
				return contain_volatile_functions(reinterpret_cast<::Node *>(rc));
			}))
			throw yaap::UnsupportedQueryException("Unsupported volatile expression in RowCompareExpr");

		std::vector<RowComparePairMeta> pairs;
		pairs.reserve(static_cast<size_t>(n));
		std::vector<std::unique_ptr<yaap::Expression>> largs;
		std::vector<std::unique_ptr<yaap::Expression>> rargs;
		largs.reserve(static_cast<size_t>(n));
		rargs.reserve(static_cast<size_t>(n));

		bool has_subquery = false;
		for (int i = 0; i < n; ++i)
		{
			const Oid opno = list_nth_oid(rc->opnos, i);
			const Oid opfamily = list_nth_oid(rc->opfamilies, i);
			const Oid inputcollid = list_nth_oid(rc->inputcollids, i);
			int strategy = 0;
			Oid lefttype = InvalidOid;
			Oid righttype = InvalidOid;
			InvokePgKernelCall([&]() {
				get_op_opfamily_properties(opno, opfamily, false, &strategy, &lefttype, &righttype);
			});

			RowComparePairMeta meta{};
			std::memset(static_cast<void *>(&meta), 0, sizeof(meta));
			meta.last_opno = static_cast<uint32_t>(opno);
			meta.last_func = static_cast<uint32_t>(InvokePgKernelCall([&]() { return get_opcode(opno); }));
			meta.input_collid = static_cast<uint32_t>(inputcollid);
			if (!OidIsValid(static_cast<Oid>(meta.last_func)))
				throw yaap::UnsupportedQueryException("RowCompareExpr missing pair opcode");

			if (i + 1 < n)
			{
				const Oid lt_op = InvokePgKernelCall([&]() {
					return get_opfamily_member(opfamily, lefttype, righttype, BTLessStrategyNumber);
				});
				const Oid gt_op = InvokePgKernelCall([&]() {
					return get_opfamily_member(opfamily, lefttype, righttype, BTGreaterStrategyNumber);
				});
				const Oid eq_op = InvokePgKernelCall([&]() {
					return get_opfamily_member(opfamily, lefttype, righttype, BTEqualStrategyNumber);
				});
				if (!OidIsValid(lt_op) || !OidIsValid(gt_op) || !OidIsValid(eq_op))
					throw yaap::UnsupportedQueryException("RowCompareExpr missing btree opfamily comparison operator");
				meta.lt_opno = static_cast<uint32_t>(lt_op);
				meta.lt_func = static_cast<uint32_t>(InvokePgKernelCall([&]() { return get_opcode(lt_op); }));
				meta.gt_opno = static_cast<uint32_t>(gt_op);
				meta.gt_func = static_cast<uint32_t>(InvokePgKernelCall([&]() { return get_opcode(gt_op); }));
				meta.eq_opno = static_cast<uint32_t>(eq_op);
				meta.eq_func = static_cast<uint32_t>(InvokePgKernelCall([&]() { return get_opcode(eq_op); }));
				if (!OidIsValid(static_cast<Oid>(meta.lt_func)) ||
					!OidIsValid(static_cast<Oid>(meta.gt_func)) ||
					!OidIsValid(static_cast<Oid>(meta.eq_func)))
					throw yaap::UnsupportedQueryException("RowCompareExpr missing btree pair proc");
			}
			pairs.push_back(meta);

			auto le = BindExpression(static_cast<::Node *>(list_nth(rc->largs, i)));
			auto re = BindExpression(static_cast<::Node *>(list_nth(rc->rargs, i)));
			if (!le || !re)
				throw yaap::UnsupportedQueryException("Failed to bind RowCompareExpr operand");
			if (ExpressionContainsSubquery(le.get()) || ExpressionContainsSubquery(re.get()))
				has_subquery = true;
			largs.push_back(std::move(le));
			rargs.push_back(std::move(re));
		}

		if (has_subquery)
		{
			BoundFunction placeholder = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kCopySlot, "__deferred_row_compare", {}, LogicalType::Boolean());
			const int32_t cmptype_i32 = static_cast<int32_t>(rc->cmptype);
			const uint32_t n_u32 = static_cast<uint32_t>(n);
			placeholder.host_payload.resize(
				sizeof(cmptype_i32) + sizeof(n_u32) + pairs.size() * sizeof(RowComparePairMeta));
			std::memcpy(placeholder.host_payload.data(), &cmptype_i32, sizeof(cmptype_i32));
			std::memcpy(placeholder.host_payload.data() + sizeof(cmptype_i32), &n_u32, sizeof(n_u32));
			std::memcpy(placeholder.host_payload.data() + sizeof(cmptype_i32) + sizeof(n_u32),
						pairs.data(),
						pairs.size() * sizeof(RowComparePairMeta));
			auto deferred = std::make_unique<yaap::BoundFunctionExpression>(
				"__deferred_row_compare", std::move(placeholder), LogicalType::Boolean());
			deferred->children.reserve(static_cast<size_t>(n) * 2);
			for (int i = 0; i < n; ++i)
			{
				deferred->children.push_back(std::move(largs[static_cast<size_t>(i)]));
				deferred->children.push_back(std::move(rargs[static_cast<size_t>(i)]));
			}
			return deferred;
		}

		return ExpandRowCompareExpr(
			static_cast<int>(rc->cmptype), pairs, largs, rargs, type_registry_);
	}

	if (IsA(pg_expr, RelabelType))
	{
		RelabelType *relabel = reinterpret_cast<RelabelType *>(pg_expr);
		in_filter_truth_context_ = in_filter_truth_ctx;
		auto inner = BindExpression(reinterpret_cast<::Node *>(relabel->arg));
		in_filter_truth_context_ = false;
		if (!inner)
			return nullptr;
		const LogicalType dst = TypeBinder::BindType(
			static_cast<uint32_t>(relabel->resulttype),
			relabel->resulttypmod,
			static_cast<uint32_t>(relabel->resultcollid),
			type_registry_).logical_type;
		/*
		 * A RelabelType is a no-op on the value.  The parser wraps every domain
		 * column passed where its base type is expected in one, so a domain over
		 * NUMERIC(p,s) arrives as DECIMAL(p,s) relabelled to the unconstrained
		 * NUMERIC.  PostgreSQL keeps the value's digits, so keep the operand's
		 * own type and let the column behave exactly like a plain NUMERIC(p,s)
		 * column: retagging it as DECIMAL(18,3) used to reinterpret the scaled
		 * integer at another scale (values off by a power of ten), and rescaling
		 * would round away digits beyond scale 3.
		 */
		if (inner->return_type.id == LogicalTypeId::DECIMAL && dst.id == LogicalTypeId::DECIMAL)
			return inner;
		if (IsPlanTimeNullBoundExpr(inner.get()) && dst.IsValid())
			return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(dst));
		if (inner->return_type.id == dst.id &&
			inner->return_type.physical_type == dst.physical_type)
		{
			inner->return_type = dst;
			if (inner->type == yaap::ExpressionType::BOUND_CONSTANT)
				static_cast<yaap::BoundConstantExpression *>(inner.get())->val.SetType(dst);
			return inner;
		}
		auto cast_res = FunctionBinder::MakeExplicitCast(std::move(inner), dst, type_registry_);
		if (cast_res && yaap::ExprUsesHostAdapterFunction(cast_res.get()))
			NoteHostAdapterBound();
		return cast_res;
	}

	if (IsA(pg_expr, CoerceViaIO))
	{
		CoerceViaIO *coercion = reinterpret_cast<CoerceViaIO *>(pg_expr);
		auto inner = BindExpression(reinterpret_cast<::Node *>(coercion->arg));
		if (!inner)
			return nullptr;
		if (IsPlanTimeNullBoundExpr(inner.get()) &&
			!InvokePgKernelCall([pg_expr]() { return contain_volatile_functions(pg_expr); }))
		{
			const LogicalType dst = TypeBinder::BindType(
				static_cast<uint32_t>(coercion->resulttype),
				-1,
				static_cast<uint32_t>(coercion->resultcollid),
				type_registry_).logical_type;
			if (dst.IsValid())
				return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(dst));
		}
		const Oid src_oid = coercion->arg ? SafeExprType(reinterpret_cast<::Node *>(coercion->arg)) : InvalidOid;
		const int32 src_tm = coercion->arg ? SafeExprTypmod(reinterpret_cast<::Node *>(coercion->arg)) : -1;
		const Oid src_coll = coercion->arg ? SafeExprCollation(reinterpret_cast<::Node *>(coercion->arg)) : InvalidOid;
		auto cio_res = FunctionBinder::BindCoerceViaIO(
			std::move(inner),
			static_cast<uint32_t>(src_oid), src_tm, static_cast<uint32_t>(src_coll),
			static_cast<uint32_t>(coercion->resulttype), -1,
			static_cast<uint32_t>(coercion->resultcollid),
			type_registry_);
		if (cio_res && yaap::ExprUsesHostAdapterFunction(cio_res.get()))
			NoteHostAdapterBound();
		return cio_res;
	}

	if (IsA(pg_expr, CoerceToDomain))
	{
		CoerceToDomain *ctd = reinterpret_cast<CoerceToDomain *>(pg_expr);
		if (InvokePgKernelCall([&]() { return DomainHasConstraints(ctd->resulttype); }))
			throw yaap::UnsupportedQueryException("Unsupported query shape: CoerceToDomain with constraints");
		auto inner = BindExpression(reinterpret_cast<::Node *>(ctd->arg));
		if (!inner)
			return nullptr;
		const LogicalType dst = TypeBinder::BindType(
			static_cast<uint32_t>(ctd->resulttype),
			ctd->resulttypmod,
			static_cast<uint32_t>(ctd->resultcollid),
			type_registry_).logical_type;
		return CastOrAdoptType(std::move(inner), dst, type_registry_);
	}

	if (IsA(pg_expr, CollateExpr))
	{
		CollateExpr *collate = reinterpret_cast<CollateExpr *>(pg_expr);
		auto inner = BindExpression(reinterpret_cast<::Node *>(collate->arg));
		if (!inner)
			return nullptr;
		const LogicalType dst = TypeBinder::BindType(
			static_cast<uint32_t>(SafeExprType(pg_expr)),
			SafeExprTypmod(pg_expr),
			static_cast<uint32_t>(collate->collOid),
			type_registry_).logical_type;
		if (inner->return_type.id == dst.id &&
			inner->return_type.physical_type == dst.physical_type)
		{
			inner->return_type = dst;
			if (inner->type == yaap::ExpressionType::BOUND_CONSTANT)
				static_cast<yaap::BoundConstantExpression *>(inner.get())->val.SetType(dst);
		}
		return inner;
	}

	if (IsA(pg_expr, CoalesceExpr))
	{
		CoalesceExpr *coalesce_expr = reinterpret_cast<CoalesceExpr *>(pg_expr);
		const int32 coal_typmod = SafeExprTypmod(pg_expr);
		LogicalType ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(coalesce_expr->coalescetype),
			coal_typmod,
			static_cast<uint32_t>(coalesce_expr->coalescecollid),
			type_registry_).logical_type;

		std::vector<std::unique_ptr<yaap::Expression>> raw_children;
		std::vector<std::unique_ptr<yaap::Expression>> dropped_null_branches;
		std::vector<const yaap::Expression *> branch_ptrs;
		ListCell *lc;
		foreach(lc, coalesce_expr->args)
		{
			auto arg = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!arg)
				throw yaap::UnsupportedQueryException("Failed to bind CoalesceExpr argument");
			branch_ptrs.push_back(arg.get());
			if (IsPlanTimeNullBoundExpr(arg.get()))
			{
				dropped_null_branches.push_back(std::move(arg));
				continue;
			}
			const bool stop_after_const =
				arg->type == yaap::ExpressionType::BOUND_CONSTANT &&
				!static_cast<const yaap::BoundConstantExpression *>(arg.get())->IsNull();
			raw_children.push_back(std::move(arg));
			if (stop_after_const)
				break;
		}
		if (coal_typmod < VARHDRSZ)
			ret_lt = ReconcileUntypedDecimalBranches(ret_lt, branch_ptrs);
		if (raw_children.empty())
			return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(ret_lt));
		if (raw_children.size() == 1)
			return CastOrAdoptType(std::move(raw_children[0]), ret_lt, type_registry_);

		std::vector<LogicalTypeId> arg_ids;
		std::vector<std::unique_ptr<yaap::Expression>> children;
		arg_ids.reserve(raw_children.size());
		std::vector<LogicalType> arg_lts;
		arg_lts.reserve(raw_children.size());
		children.reserve(raw_children.size());
		for (auto &arg : raw_children)
		{
			arg = CastOrAdoptType(std::move(arg), ret_lt, type_registry_);
			arg_lts.push_back(arg->return_type);
			children.push_back(std::move(arg));
		}
		auto bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kCoalesce, "coalesce", std::move(arg_lts), ret_lt);
		auto fn = std::make_unique<yaap::BoundFunctionExpression>("coalesce", std::move(bf), ret_lt);
		fn->children = std::move(children);
		return fn;
	}

	if (IsA(pg_expr, CaseTestExpr))
	{
		if (!case_test_arg_stack_.empty() && case_test_arg_stack_.back() != nullptr)
			return BindExpression(case_test_arg_stack_.back());
		throw yaap::UnsupportedQueryException("Unsupported CaseTestExpr outside CaseExpr context");
	}

	if (IsA(pg_expr, CaseExpr))
	{
		CaseExpr *case_expr = reinterpret_cast<CaseExpr *>(pg_expr);
		const int32 case_typmod = SafeExprTypmod(pg_expr);
		LogicalType ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(case_expr->casetype),
			case_typmod,
			static_cast<uint32_t>(case_expr->casecollid),
			type_registry_).logical_type;

		struct CaseArgGuard {
			std::vector<::Node *> &stack;
			bool pushed = false;
			CaseArgGuard(std::vector<::Node *> &s, ::Node *arg) : stack(s)
			{
				if (arg != nullptr)
				{
					stack.push_back(arg);
					pushed = true;
				}
			}
			~CaseArgGuard()
			{
				if (pushed)
					stack.pop_back();
			}
		} guard(case_test_arg_stack_, reinterpret_cast<::Node *>(case_expr->arg));

		struct RawWhen {
			std::unique_ptr<yaap::Expression> cond;
			std::unique_ptr<yaap::Expression> res;
		};
		std::vector<RawWhen> raw_whens;
		std::vector<const yaap::Expression *> branch_ptrs;
		std::unique_ptr<yaap::Expression> else_expr;
		bool matched_static_true = false;
		ListCell *lc;
		foreach(lc, case_expr->args)
		{
			CaseWhen *when = static_cast<CaseWhen *>(lfirst(lc));
			bool pre_static_truth = false;
			if (TryEvalStaticPgBoolWhen(reinterpret_cast<const ::Node *>(when->expr), pre_static_truth))
			{
				if (!pre_static_truth)
					continue;
				auto res_expr = BindExpression(reinterpret_cast<::Node *>(when->result));
				if (!res_expr)
					throw yaap::UnsupportedQueryException("Failed to bind CaseExpr branch");
				branch_ptrs.push_back(res_expr.get());
				else_expr = std::move(res_expr);
				matched_static_true = true;
				break;
			}
			auto cond_expr = BindExpression(reinterpret_cast<::Node *>(when->expr));
			if (!cond_expr)
				throw yaap::UnsupportedQueryException("Failed to bind CaseExpr condition");
			bool static_truth = false;
			if (TryEvalStaticBoolWhen(cond_expr.get(), static_truth))
			{
				if (!static_truth)
				{
					/* Prune unreachable WHEN FALSE / WHEN NULL branch without
					 * evaluating its THEN result (matching PostgreSQL eval_const_expressions). */
					continue;
				}
				auto res_expr = BindExpression(reinterpret_cast<::Node *>(when->result));
				if (!res_expr)
					throw yaap::UnsupportedQueryException("Failed to bind CaseExpr branch");
				branch_ptrs.push_back(res_expr.get());
				else_expr = std::move(res_expr);
				matched_static_true = true;
				break;
			}
			auto res_expr = BindExpression(reinterpret_cast<::Node *>(when->result));
			if (!res_expr)
				throw yaap::UnsupportedQueryException("Failed to bind CaseExpr branch");
			branch_ptrs.push_back(res_expr.get());
			raw_whens.push_back(RawWhen{std::move(cond_expr), std::move(res_expr)});
		}
		if (!matched_static_true && case_expr->defresult != nullptr)
		{
			else_expr = BindExpression(reinterpret_cast<::Node *>(case_expr->defresult));
			if (!else_expr)
				throw yaap::UnsupportedQueryException("Failed to bind CaseExpr default branch");
			branch_ptrs.push_back(else_expr.get());
		}

		if (case_typmod < VARHDRSZ)
			ret_lt = ReconcileUntypedDecimalBranches(ret_lt, branch_ptrs);

		if (raw_whens.empty())
		{
			if (else_expr != nullptr)
				return CastOrAdoptType(std::move(else_expr), ret_lt, type_registry_);
			return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(ret_lt));
		}

		auto out = std::make_unique<yaap::BoundCaseExpression>(ret_lt);
		out->case_checks.reserve(raw_whens.size());
		for (auto &w : raw_whens)
		{
			auto res = CastOrAdoptType(std::move(w.res), ret_lt, type_registry_);
			out->case_checks.push_back(yaap::CaseCheck{std::move(w.cond), std::move(res)});
		}
		if (else_expr != nullptr)
			out->else_expr = CastOrAdoptType(std::move(else_expr), ret_lt, type_registry_);
		return out;
	}

	if (IsA(pg_expr, Aggref))
	{
		Aggref *agg = reinterpret_cast<Aggref *>(pg_expr);
		if (agg->agglevelsup > 0)
			throw yaap::UnsupportedQueryException("Unsupported query shape: correlated outer aggregate in subquery");
		if (agg->aggvariadic || agg->aggsplit != AGGSPLIT_SIMPLE)
			throw yaap::UnsupportedQueryException("Unsupported query shape: complex Aggref (VARIADIC / split)");
		if (agg->aggkind != AGGKIND_NORMAL && agg->aggkind != AGGKIND_ORDERED_SET)
			throw yaap::UnsupportedQueryException("Unsupported query shape: unsupported Aggref kind");
		if (agg->aggkind == AGGKIND_ORDERED_SET && agg->aggdistinct != nullptr)
			throw yaap::UnsupportedQueryException("Unsupported query shape: ordered-set aggregate with DISTINCT");

		const std::string fname = LookupProcNameStr(agg->aggfnoid);
		std::string fname_lower = fname;
		for (char &ch : fname_lower)
			ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
		const Oid eff_coll = OidIsValid(agg->inputcollid) ? agg->inputcollid : agg->aggcollid;
		const LogicalType ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(agg->aggtype),
			-1,
			static_cast<uint32_t>(eff_coll),
			type_registry_).logical_type;

		std::unordered_map<Index, const TargetEntry *> tle_by_sortref;
		std::vector<const TargetEntry *> arg_tes;
		ListCell *lc;
		foreach(lc, agg->args)
		{
			const TargetEntry *arg_te = static_cast<const TargetEntry *>(lfirst(lc));
			if (arg_te != nullptr && arg_te->ressortgroupref != 0)
				tle_by_sortref[arg_te->ressortgroupref] = arg_te;
			if (arg_te != nullptr && !arg_te->resjunk)
				arg_tes.push_back(arg_te);
		}

		std::vector<std::unique_ptr<yaap::Expression>> children;
		std::vector<LogicalType> arg_types;
		bool distinct_keep_nulls = false;
		if (agg->aggdistinct != nullptr && fname_lower == "count" && arg_tes.size() == 1)
		{
			const ::Node *raw = reinterpret_cast<const ::Node *>(arg_tes[0]->expr);
			while (raw != nullptr && IsA(raw, RelabelType))
				raw = reinterpret_cast<const ::Node *>(reinterpret_cast<const RelabelType *>(raw)->arg);
			if (raw != nullptr && IsA(raw, RowExpr))
			{
				const RowExpr *row = reinterpret_cast<const RowExpr *>(raw);
				if (row->args == nullptr || list_length(row->args) == 0)
					throw yaap::UnsupportedQueryException("Unsupported empty RowExpr in COUNT(DISTINCT)");
				distinct_keep_nulls = true;
				ListCell *rlc;
				foreach(rlc, row->args)
				{
					auto ch = BindExpression(static_cast<::Node *>(lfirst(rlc)));
					if (!ch)
						throw yaap::UnsupportedQueryException("Failed to bind RowExpr field in COUNT(DISTINCT)");
					arg_types.push_back(ch->return_type);
					children.push_back(std::move(ch));
				}
			}
		}
		if (children.empty())
		{
			for (const TargetEntry *arg_te : arg_tes)
			{
				auto ch = BindExpression(reinterpret_cast<::Node *>(arg_te->expr));
				if (!ch)
					throw yaap::UnsupportedQueryException("Failed to bind Aggref argument");
				arg_types.push_back(ch->return_type);
				children.push_back(std::move(ch));
			}
		}

		std::unique_ptr<yaap::Expression> filter_expr;
		if (agg->aggfilter != nullptr)
		{
			filter_expr = BindExpression(reinterpret_cast<::Node *>(agg->aggfilter));
			if (!filter_expr || filter_expr->return_type.id != LogicalTypeId::BOOLEAN)
				throw yaap::UnsupportedQueryException("Failed to bind Aggref FILTER clause");
		}

		std::vector<yaap::AggregateOrderKey> order_by;
		if (agg->aggorder != nullptr)
		{
			ListCell *olc;
			foreach(olc, agg->aggorder)
			{
				const SortGroupClause *sgc = static_cast<const SortGroupClause *>(lfirst(olc));
				auto it = tle_by_sortref.find(sgc->tleSortGroupRef);
				if (it == tle_by_sortref.end() || it->second == nullptr)
					throw yaap::UnsupportedQueryException("Missing Aggref ORDER BY target entry");
				bool asc = true;
				const Oid key_type = SafeExprType(reinterpret_cast<const ::Node *>(it->second->expr));
				if (!InvokePgKernelCall([&]() { return pg_yaap_compat_is_ordering_op_asc(key_type, sgc->sortop, &asc); }))
					throw yaap::UnsupportedQueryException("Unsupported Aggref ORDER BY sort operator");
				auto ok_expr = BindExpression(reinterpret_cast<::Node *>(it->second->expr));
				if (!ok_expr)
					throw yaap::UnsupportedQueryException("Failed to bind Aggref ORDER BY expression");
				Oid key_coll = SafeExprCollation(reinterpret_cast<const ::Node *>(it->second->expr));
				if (!OidIsValid(key_coll))
					key_coll = DEFAULT_COLLATION_OID;
				yaap::AggregateOrderKey key;
				key.expr = std::move(ok_expr);
				key.ascending = asc;
				key.nulls_first = sgc->nulls_first;
				key.collation_tag = static_cast<uint32_t>(key_coll);
				order_by.push_back(std::move(key));
			}
		}

		std::vector<std::unique_ptr<yaap::Expression>> direct_args;
		if (agg->aggdirectargs != nullptr)
		{
			ListCell *dlc;
			foreach(dlc, agg->aggdirectargs)
			{
				auto da = BindExpression(static_cast<::Node *>(lfirst(dlc)));
				if (!da)
					throw yaap::UnsupportedQueryException("Failed to bind Aggref direct argument");
				direct_args.push_back(std::move(da));
			}
		}

		bool found_agg = false;
		yaap::core::BoundAggregateFunction bound_agg =
			yaap::core::AggregateRegistry::Instance().Resolve(
				fname, arg_types, agg->aggstar, ret_lt, &found_agg);
		if (!found_agg || !bound_agg.IsValid())
			throw yaap::UnsupportedQueryException("Unsupported aggregate function: " + fname);

		auto aggregate = std::make_unique<yaap::BoundAggregateExpression>(
			fname, std::move(bound_agg), agg->aggdistinct != nullptr, ret_lt);
		aggregate->is_ordered_set = (agg->aggkind == AGGKIND_ORDERED_SET);
		aggregate->distinct_keep_nulls = distinct_keep_nulls ||
			(aggregate->is_distinct && aggregate->bound_agg.IsArrayAgg());
		aggregate->children = std::move(children);
		aggregate->filter_expr = std::move(filter_expr);
		aggregate->order_by = std::move(order_by);
		aggregate->direct_args = std::move(direct_args);

		if (aggregate->return_type.id == LogicalTypeId::DECIMAL &&
			!aggregate->children.empty() && aggregate->children[0] != nullptr)
		{
			const LogicalType ct = aggregate->children[0]->return_type;
			const int8_t in_scale = (ct.id == LogicalTypeId::DECIMAL) ? ct.scale : int8_t{0};
			if (aggregate->bound_agg.IsSum())
			{
				aggregate->return_type = LogicalType::Decimal(38, in_scale);
			}
			else if (aggregate->bound_agg.IsAvg() ||
					 aggregate->bound_agg.IsStddevSamp() ||
					 aggregate->bound_agg.IsStddevPop() ||
					 aggregate->bound_agg.IsVarSamp() ||
					 aggregate->bound_agg.IsVarPop())
			{
				const bool is_dec_in =
					(!aggregate->children.empty() && aggregate->children[0] &&
					 aggregate->children[0]->return_type.id == LogicalTypeId::DECIMAL);
				const int in_prec = is_dec_in
					? static_cast<int>(aggregate->children[0]->return_type.precision)
					: 0;
				const int8_t stat_scale =
					(aggregate->bound_agg.IsVarSamp() || aggregate->bound_agg.IsVarPop())
						? yaap::core::ComputeVarianceDecimalScale(
							  in_prec, static_cast<int>(in_scale), is_dec_in)
						: yaap::core::ComputeAvgDecimalScale(
							  in_prec, static_cast<int>(in_scale), is_dec_in);
				aggregate->return_type = LogicalType::Decimal(38, stat_scale);
			}
			else if ((aggregate->bound_agg.IsMin() ||
					  aggregate->bound_agg.IsMax() ||
					  aggregate->bound_agg.IsPercentileDisc() ||
					  aggregate->bound_agg.IsMode()) &&
					 ct.id == LogicalTypeId::DECIMAL)
			{
				aggregate->return_type = LogicalType::Decimal(
					(ct.precision > 18 || ct.scale > 6) ? 38 : 18, ct.scale);
			}
			aggregate->bound_agg.return_type = aggregate->return_type;
		}
		return aggregate;
	}

	if (IsA(pg_expr, WindowFunc))
	{
		WindowFunc *window = reinterpret_cast<WindowFunc *>(pg_expr);
		const std::string fname = LookupProcNameStr(window->winfnoid);
		const yaap::WindowFunctionKind kind = FunctionBinder::ClassifyWindow(fname);
		if (!IsExecutorSupportedWindowKind(kind))
			throw yaap::UnsupportedQueryException("Unsupported window function: " + fname);
		if (window->aggfilter != nullptr &&
			kind != yaap::WindowFunctionKind::SUM &&
			kind != yaap::WindowFunctionKind::COUNT &&
			kind != yaap::WindowFunctionKind::COUNT_STAR &&
			kind != yaap::WindowFunctionKind::AVG &&
			kind != yaap::WindowFunctionKind::MIN &&
			kind != yaap::WindowFunctionKind::MAX)
		{
			throw yaap::UnsupportedQueryException(
				"Unsupported query shape: window function with FILTER clause: " + fname);
		}

		std::unique_ptr<yaap::Expression> filter_expr;
		if (window->aggfilter != nullptr)
		{
			filter_expr = BindExpression(reinterpret_cast<::Node *>(window->aggfilter));
			if (!filter_expr)
				throw yaap::UnsupportedQueryException("Failed to bind WindowFunc FILTER clause");
		}

		const LogicalType base_ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(window->wintype),
			-1,
			static_cast<uint32_t>(window->wincollid),
			type_registry_).logical_type;

		std::vector<std::unique_ptr<yaap::Expression>> children;
		ListCell *lc;
		foreach(lc, window->args)
		{
			auto ch = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!ch)
				throw yaap::UnsupportedQueryException("Failed to bind WindowFunc argument");
			children.push_back(std::move(ch));
		}
		CoerceLagLeadArgs(kind, children, type_registry_);

		const LogicalType ret_lt = ComputeWindowReturnType(kind, base_ret_lt, children);

		BoundFunction placeholder = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kCopySlot, fname, {}, ret_lt);

		auto fn = std::make_unique<yaap::BoundFunctionExpression>(fname, std::move(placeholder), ret_lt);
		fn->winref = window->winref;
		fn->children = std::move(children);
		fn->filter_expr = std::move(filter_expr);
		return fn;
	}

	if (IsA(pg_expr, SubLink))
	{
		SubLink *sublink = reinterpret_cast<SubLink *>(pg_expr);
		if (sublink->subLinkType == CTE_SUBLINK)
			throw yaap::UnsupportedQueryException(
				"Unsupported SubLink type: " + SubLinkName(static_cast<int>(sublink->subLinkType)));
		LogicalType sublink_lt = LogicalType::Boolean();
		if (sublink->subLinkType == EXPR_SUBLINK ||
			sublink->subLinkType == ROWCOMPARE_SUBLINK ||
			sublink->subLinkType == MULTIEXPR_SUBLINK ||
			sublink->subLinkType == ARRAY_SUBLINK)
		{
			sublink_lt = TypeBinder::BindType(
				static_cast<uint32_t>(SafeExprType(pg_expr)),
				SafeExprTypmod(pg_expr),
				static_cast<uint32_t>(SafeExprCollation(pg_expr)),
				type_registry_).logical_type;
		}
		auto subquery_expr = std::make_unique<yaap::BoundSubqueryExpression>(
			static_cast<int>(sublink->subLinkType),
			SubLinkName(static_cast<int>(sublink->subLinkType)));
		subquery_expr->return_type = sublink_lt;

		if (sublink->subselect != nullptr && IsA(sublink->subselect, Query))
		{
			{
				ScopedPallocPtr<char> subq_str(InvokePgKernelCall([&]() {
					return nodeToString(sublink->subselect);
				}));
				if (subq_str)
					subquery_expr->subplan_semantic_key = subq_str.get();
			}
			::Query *sub_q = reinterpret_cast<::Query *>(sublink->subselect);
			bool simplified_exists = false;
			if (sublink->subLinkType == EXISTS_SUBLINK &&
				sub_q->commandType == CMD_SELECT &&
				sub_q->setOperations == nullptr &&
				!sub_q->hasAggs &&
				!sub_q->hasWindowFuncs &&
				sub_q->groupingSets == NIL &&
				!sub_q->hasTargetSRFs &&
				!sub_q->hasModifyingCTE &&
				sub_q->havingQual == nullptr &&
				sub_q->limitOffset == nullptr &&
				sub_q->rowMarks == NIL &&
				!sub_q->hasGroupRTE)
			{
				bool limit_simplifiable = true;
				if (sub_q->limitCount != nullptr)
				{
					limit_simplifiable = false;
					const ::Node *ln = sub_q->limitCount;
					if (IsA(ln, RelabelType))
						ln = reinterpret_cast<const ::Node *>(reinterpret_cast<const ::RelabelType *>(ln)->arg);
					if (IsA(ln, FuncExpr))
					{
						const auto *lfn = reinterpret_cast<const ::FuncExpr *>(ln);
						if ((lfn->funcid == F_INT8_INT4 || lfn->funcid == F_INT8_INT2) &&
							list_length(lfn->args) == 1)
							ln = static_cast<const ::Node *>(linitial(lfn->args));
					}
					if (ln != nullptr && IsA(ln, Const))
					{
						const auto *lc = reinterpret_cast<const ::Const *>(ln);
						if (lc->constisnull)
							limit_simplifiable = true;
						else if (lc->consttype == INT8OID)
							limit_simplifiable = (DatumGetInt64(lc->constvalue) > 0);
						else if (lc->consttype == INT4OID)
							limit_simplifiable = (DatumGetInt32(lc->constvalue) > 0);
						else if (lc->consttype == INT2OID)
							limit_simplifiable = (DatumGetInt16(lc->constvalue) > 0);
					}
				}
				if (limit_simplifiable)
				{
					simplified_exists = true;
					sub_q = InvokePgKernelCall([&]() {
						auto *cloned = static_cast<::Query *>(copyObjectImpl(sub_q));
						cloned->limitCount = nullptr;
						::Const *one = makeConst(
							INT4OID, -1, InvalidOid, sizeof(int32), Int32GetDatum(1), false, true);
						::TargetEntry *te = makeTargetEntry(
							reinterpret_cast<::Expr *>(one), 1, pstrdup("?column?"), false);
						cloned->targetList = list_make1(te);
						cloned->groupClause = NIL;
						cloned->windowClause = NIL;
						cloned->hasWindowFuncs = false;
						cloned->distinctClause = NIL;
						cloned->sortClause = NIL;
						cloned->hasDistinctOn = false;
						return cloned;
					});
				}
			}
			QueryBinder child(type_registry_, this);
			child.next_table_index_ = next_table_index_;
			child.cte_scopes_ = cte_scopes_;
			const bool preserve_exists_tlist =
				(sublink->subLinkType == EXISTS_SUBLINK && !simplified_exists);
			auto plan = child.BindQuery(sub_q, preserve_exists_tlist);
			if (!plan)
				throw yaap::UnsupportedQueryException("Failed to bind SubLink subquery");
			next_table_index_ = child.next_table_index_;
			if (sublink->subLinkType == EXPR_SUBLINK &&
				SafeExprTypmod(pg_expr) < VARHDRSZ &&
				sublink_lt.id == LogicalTypeId::DECIMAL)
			{
				auto sub_outputs = CollectProducedOutputs(plan.get());
				if (sub_outputs.size() == 1 &&
					sub_outputs[0].logical_type.id == LogicalTypeId::DECIMAL)
				{
					sublink_lt = sub_outputs[0].logical_type;
					subquery_expr->return_type = sublink_lt;
				}
			}
			if (sublink->subLinkType == ARRAY_SUBLINK)
			{
				if (sublink->testexpr != nullptr)
					throw yaap::UnsupportedQueryException("Unsupported ARRAY_SUBLINK with testexpr");
				const Oid arr_oid = SafeExprType(pg_expr);
				const int32 arr_typmod = SafeExprTypmod(pg_expr);
				const Oid arr_coll = SafeExprCollation(pg_expr);
				const Oid elem_oid = InvokePgKernelCall([&]() { return get_element_type(arr_oid); });
				if (!OidIsValid(elem_oid) || OidIsValid(InvokePgKernelCall([&]() { return get_element_type(elem_oid); })))
					throw yaap::UnsupportedQueryException("Unsupported ARRAY_SUBLINK element type");
				ScopedPallocPtr<ArrayType> empty_arr(InvokePgKernelCall([&]() {
					return construct_empty_array(elem_oid);
				}));
				auto empty_const = BindConstDatum(
					static_cast<uint32_t>(arr_oid),
					arr_typmod,
					static_cast<uint32_t>(arr_coll),
					static_cast<uintptr_t>(PointerGetDatum(empty_arr.get())),
					false);
				empty_arr.Reset();
				plan = WrapArraySublinkPlan(*this, std::move(plan), sublink_lt, std::move(empty_const));
			}
			subquery_expr->subquery_plan = std::move(plan);
		}
		if (sublink->testexpr != nullptr)
		{
			auto testexpr = BindExpression(sublink->testexpr);
			if (!testexpr)
				throw yaap::UnsupportedQueryException("Failed to bind SubLink test expression");
			subquery_expr->children.push_back(std::move(testexpr));
		}
		return subquery_expr;
	}

	if (IsA(pg_expr, GroupingFunc))
	{
		GroupingFunc *gf = reinterpret_cast<GroupingFunc *>(pg_expr);
		if (gf->agglevelsup > 0)
			throw yaap::UnsupportedQueryException("Unsupported query shape: correlated outer GROUPING in subquery");
		auto fn = std::make_unique<yaap::BoundFunctionExpression>(
			"__grouping_func", BoundFunction{}, LogicalType::Integer());
		ListCell *lc;
		foreach(lc, gf->refs)
			fn->children.push_back(MakeTypedInt32Const(lfirst_int(lc)));
		return fn;
	}

	if (IsA(pg_expr, SQLValueFunction))
	{
		SQLValueFunction *svf = reinterpret_cast<SQLValueFunction *>(pg_expr);
		const LogicalType ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(svf->type),
			svf->typmod,
			InvalidOid,
			type_registry_).logical_type;
		if (!ret_lt.IsValid() || !ret_lt.IsPassThroughSafe())
			throw yaap::UnsupportedQueryException("Unsupported SQLValueFunction return type");
		return std::make_unique<yaap::BoundSqlValueExpression>(
			static_cast<uint16_t>(svf->op),
			static_cast<uint32_t>(svf->type),
			svf->typmod,
			SqlValueOpName(svf->op),
			ret_lt);
	}

	if (IsA(pg_expr, MinMaxExpr))
	{
		MinMaxExpr *mm = reinterpret_cast<MinMaxExpr *>(pg_expr);
		if (mm->args == nullptr || list_length(mm->args) == 0)
			throw yaap::UnsupportedQueryException("Unsupported empty MinMaxExpr");

		const Oid eff_coll = OidIsValid(mm->inputcollid) ? mm->inputcollid : mm->minmaxcollid;
		const int32 mm_typmod = SafeExprTypmod(pg_expr);
		LogicalType ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(mm->minmaxtype),
			mm_typmod,
			static_cast<uint32_t>(eff_coll),
			type_registry_).logical_type;
		if (!IsSupportedMinMaxType(ret_lt))
			throw yaap::UnsupportedQueryException("Unsupported MinMaxExpr argument/return type");

		std::vector<std::unique_ptr<yaap::Expression>> raw_children;
		std::vector<const yaap::Expression *> branch_ptrs;
		ListCell *lc;
		foreach(lc, mm->args)
		{
			auto arg = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!arg)
				throw yaap::UnsupportedQueryException("Failed to bind MinMaxExpr argument");
			branch_ptrs.push_back(arg.get());
			raw_children.push_back(std::move(arg));
		}
		if (mm_typmod < VARHDRSZ)
			ret_lt = ReconcileUntypedDecimalBranches(ret_lt, branch_ptrs);
		if (ret_lt.id == LogicalTypeId::BPCHAR && ret_lt.IsSingleByteChar())
			ret_lt.flags &= ~yaap::core::kFlagBpcharSingleByte;

		std::vector<LogicalType> arg_lts;
		arg_lts.reserve(raw_children.size());
		std::vector<std::unique_ptr<yaap::Expression>> children;
		children.reserve(raw_children.size());
		for (auto &arg : raw_children)
		{
			arg = CastOrAdoptType(std::move(arg), ret_lt, type_registry_);
			arg_lts.push_back(arg->return_type);
			children.push_back(std::move(arg));
		}

		const char *fname = (mm->op == IS_LEAST) ? "least" : "greatest";
		auto bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kMinMax, fname, std::move(arg_lts), ret_lt);
		bf.bind_data.sub_op = (mm->op == IS_LEAST) ? 1 : 0;
		if (ret_lt.TrimsTrailingSpaces())
			bf.bind_data.flags |= 0x1;
		if (ret_lt.IsStringLike() && !ret_lt.SupportsByteOrder())
		{
			bf.bind_data.flags |= 0x2;
			bf.bind_data.i64 = static_cast<int64_t>(eff_coll);
		}
		if (ret_lt.id == LogicalTypeId::INTERVAL)
			bf.bind_data.flags |= 0x4;
		else if (ret_lt.id == LogicalTypeId::TIMETZ)
			bf.bind_data.flags |= 0x8;
		auto fn = std::make_unique<yaap::BoundFunctionExpression>(fname, std::move(bf), ret_lt);
		fn->children = std::move(children);
		return fn;
	}

	if (IsA(pg_expr, Const))
		return BindConstNode(reinterpret_cast<const ::Const *>(pg_expr));

	if (IsA(pg_expr, Param))
	{
		Param *param = reinterpret_cast<Param *>(pg_expr);
		if (param->paramkind == PARAM_SUBLINK)
		{
			const LogicalType plt = TypeBinder::BindType(
				static_cast<uint32_t>(param->paramtype),
				param->paramtypmod,
				static_cast<uint32_t>(param->paramcollid),
				type_registry_).logical_type;
			return yaap::BoundParamExpression::MakeSublink(
				static_cast<uint32_t>(param->paramid),
				static_cast<uint32_t>(param->paramtype),
				param->paramtypmod,
				static_cast<uint32_t>(param->paramcollid),
				plt);
		}
		if (param->paramkind == PARAM_EXTERN)
		{
			if (bound_params_ != nullptr &&
				param->paramid >= 1 &&
				param->paramid <= bound_params_->numParams)
			{
				ParamExternData pdata_buf;
				const ParamExternData *prm = nullptr;
				if (bound_params_->paramFetch != nullptr)
				{
					prm = InvokePgKernelCall([&]() {
						return bound_params_->paramFetch(
							bound_params_, param->paramid, true, &pdata_buf);
					});
				}
				else
					prm = &bound_params_->params[param->paramid - 1];
				if (prm != nullptr &&
					OidIsValid(prm->ptype) &&
					prm->ptype == param->paramtype &&
					(prm->pflags & PARAM_FLAG_CONST) != 0)
				{
					return BindConstDatum(
						static_cast<uint32_t>(param->paramtype),
						param->paramtypmod,
						static_cast<uint32_t>(param->paramcollid),
						static_cast<uintptr_t>(prm->value),
						prm->isnull);
				}
			}
			if (param->paramtype == NUMERICOID && param->paramtypmod < VARHDRSZ)
				throw yaap::UnsupportedQueryException(
					"Unsupported query shape: unconstrained NUMERIC generic Param");
			const LogicalType plt = TypeBinder::BindType(
				static_cast<uint32_t>(param->paramtype),
				param->paramtypmod,
				static_cast<uint32_t>(param->paramcollid),
				type_registry_).logical_type;
			if (!plt.IsValid() || !plt.IsPassThroughSafe())
				throw yaap::UnsupportedQueryException("Unsupported Param return type");
			return std::make_unique<yaap::BoundParamExpression>(
				static_cast<uint32_t>(param->paramid),
				static_cast<uint32_t>(param->paramtype),
				param->paramtypmod,
				static_cast<uint32_t>(param->paramcollid),
				"$" + std::to_string(param->paramid),
				plt);
		}
		throw yaap::UnsupportedQueryException("Unsupported query shape: external/exec Param");
	}

	if (IsA(pg_expr, Integer))
		return MakeTypedInt32Const(static_cast<int32_t>(intVal(pg_expr)));

	if (IsA(pg_expr, Boolean))
		return MakeTypedBoolConst(boolVal(pg_expr));

	throw yaap::UnsupportedQueryException(
		std::string("Unsupported expression node tag: ") + std::to_string(nodeTag(pg_expr)));
}

void
QueryBinder::PruneNullablePulledUpConsts()
{
	for (auto it = pulled_up_rte_consts_.begin(); it != pulled_up_rte_consts_.end(); )
	{
		if (IsNullableRtIndex(it->first.first))
			it = pulled_up_rte_consts_.erase(it);
		else
			++it;
	}
}

void
QueryBinder::CollectPulledUpSubqueryConsts(int rtindex,
										   ::Query *subq,
										   const QueryBinder &child_binder)
{
	if (binding_setop_leaf_ || has_grouping_sets_ ||
		rtindex <= 0 || subq == nullptr || IsNullableRtIndex(rtindex))
		return;
	if (subq->commandType != CMD_SELECT ||
		subq->setOperations != nullptr ||
		subq->hasAggs ||
		subq->hasWindowFuncs ||
		subq->hasTargetSRFs ||
		subq->hasModifyingCTE ||
		subq->hasForUpdate ||
		subq->hasRowSecurity ||
		subq->hasGroupRTE ||
		subq->rowMarks != NIL ||
		subq->groupClause != NIL ||
		subq->groupingSets != NIL ||
		subq->havingQual != nullptr ||
		subq->windowClause != NIL ||
		subq->distinctClause != NIL ||
		subq->limitOffset != nullptr ||
		subq->limitCount != nullptr ||
		subq->cteList != NIL ||
		subq->jointree == nullptr)
	{
		return;
	}
	if (subq->jointree->fromlist == NIL)
	{
		if (subq->jointree->quals != nullptr)
			return;
		const bool has_vol = InvokePgKernelCall([subq]() {
			return contain_volatile_functions(reinterpret_cast<::Node *>(subq->targetList));
		});
		if (has_vol)
			return;
	}

	const bool allow_scale_round = (pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT);
	ListCell *lc = nullptr;
	foreach(lc, subq->targetList)
	{
		const auto *te = static_cast<const ::TargetEntry *>(lfirst(lc));
		if (te == nullptr || te->resjunk || te->resno <= 0 || te->expr == nullptr)
			continue;
		::Node *expr = child_binder.SubstitutePulledUpConsts(
			const_cast<::Node *>(reinterpret_cast<const ::Node *>(te->expr)));
		int budget = 64;
		if (!PgNodeIsImmutableConstTree(
				expr, /*allow_builtin_stable=*/false, 0, &budget))
		{
			continue;
		}
		if (IsA(expr, Const))
		{
			::Const *copied = InvokePgKernelCall([expr]() {
				return static_cast<::Const *>(copyObjectImpl(expr));
			});
			pulled_up_rte_consts_[{rtindex, static_cast<int>(te->resno)}] = copied;
			continue;
		}
		const FoldedPgConstCopy folded = FoldAndCopyConstNodeInPgTry(
			expr, allow_scale_round, /*allow_builtin_stable=*/false);
		ScopedCopiedDatum datum_guard{folded.datum, !folded.isnull && !folded.byval};
		if (!folded.eval_ok || !folded.fits_128 || !folded.got_const)
			continue;
		::Const *con = InvokePgKernelCall([&]() -> ::Const * {
			int16 typlen = 0;
			bool typbyval = false;
			get_typlenbyval(folded.type, &typlen, &typbyval);
			Datum d = (!folded.isnull && !typbyval)
				? datumCopy(folded.datum, typbyval, typlen)
				: folded.datum;
			return makeConst(
				folded.type, folded.typmod, folded.coll, typlen, d, folded.isnull, typbyval);
		});
		pulled_up_rte_consts_[{rtindex, static_cast<int>(te->resno)}] = con;
	}
}

::Node *
QueryBinder::SubstitutePulledUpConsts(::Node *pg_expr) const
{
	if (pg_expr == nullptr)
		return nullptr;

	bool any_consts = false;
	for (const QueryBinder *cur = this; cur != nullptr; cur = cur->parent_)
	{
		if (!cur->pulled_up_rte_consts_.empty())
		{
			any_consts = true;
			break;
		}
	}
	if (!any_consts)
		return pg_expr;

	struct SubstCtx {
		const QueryBinder *binder = nullptr;
		const ::Const *
		Lookup(const ::Var *v) const
		{
			if (v == nullptr || v->varattno <= 0 || !bms_is_empty(v->varnullingrels))
				return nullptr;
			const QueryBinder *owner = binder;
			for (Index sup = 0; sup < v->varlevelsup; ++sup)
			{
				if (owner == nullptr)
					return nullptr;
				owner = owner->parent_;
			}
			if (owner == nullptr || owner->IsNullableRtIndex(v->varno))
				return nullptr;
			auto it = owner->pulled_up_rte_consts_.find({v->varno, static_cast<int>(v->varattno)});
			return (it != owner->pulled_up_rte_consts_.end()) ? it->second : nullptr;
		}
		static bool
		HasMatchWalker(::Node *node, void *context)
		{
			if (node == nullptr || IsA(node, Query))
				return false;
			const auto *ctx = static_cast<const SubstCtx *>(context);
			if (IsA(node, Var))
				return ctx->Lookup(reinterpret_cast<const ::Var *>(node)) != nullptr;
			return expression_tree_walker(node, HasMatchWalker, context);
		}
		static ::Node *
		Mutator(::Node *node, void *context)
		{
			if (node == nullptr || IsA(node, Query))
				return node;
			const auto *ctx = static_cast<const SubstCtx *>(context);
			if (IsA(node, Var))
			{
				const auto *v = reinterpret_cast<const ::Var *>(node);
				if (const ::Const *con = ctx->Lookup(v))
				{
					auto *copied = static_cast<::Const *>(copyObjectImpl(con));
					if (v->vartype != copied->consttype ||
						v->vartypmod != copied->consttypmod ||
						v->varcollid != copied->constcollid)
					{
						return reinterpret_cast<::Node *>(makeRelabelType(
							reinterpret_cast<::Expr *>(copied),
							v->vartype,
							v->vartypmod,
							v->varcollid,
							COERCE_IMPLICIT_CAST));
					}
					return reinterpret_cast<::Node *>(copied);
				}
				return node;
			}
			return expression_tree_mutator(node, Mutator, context);
		}
	} ctx{this};

	return InvokePgKernelCall([&]() -> ::Node * {
		if (!SubstCtx::HasMatchWalker(pg_expr, &ctx))
			return pg_expr;
		return SubstCtx::Mutator(pg_expr, &ctx);
	});
}

}  // namespace yaap::postgres
