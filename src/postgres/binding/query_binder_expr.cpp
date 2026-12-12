#include "postgres/binding/query_binder_internal.hpp"

#include <cctype>
#include <unordered_map>

namespace yaap::postgres {

using namespace binder_detail;

namespace {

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
			if (!saw_dec)
			{
				max_scale = b->return_type.scale;
				max_prec = b->return_type.precision;
				saw_dec = true;
			}
			else
			{
				max_scale = std::max(max_scale, b->return_type.scale);
				max_prec = std::max(max_prec, b->return_type.precision);
			}
		}
	}
	if (!saw_dec)
		return base_ret;
	const uint8_t out_prec = (max_scale > 6 || max_prec > 18) ? 38 : 18;
	return LogicalType::Decimal(out_prec, max_scale);
}

inline bool
PgNumericDatumFits128Bit(Datum raw_datum)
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
	if (dscale < 0 || dscale > 18)
		return false;
	const int eff_scale = std::max(yaap::core::kDefaultNumericScale, dscale);
	yaap::core::NumericWideInt wide_val = 0;
	return TryFastNumericToScaledWideInt(PointerGetDatum(packed), eff_scale, &wide_val);
}

inline bool
PgNodeIsImmutableConstTree(const ::Node *n, int depth = 0)
{
	if (n == nullptr || depth > 16)
		return false;
	if (IsA(n, Const))
		return true;
	if (IsA(n, RelabelType))
		return PgNodeIsImmutableConstTree(
			reinterpret_cast<const ::Node *>(reinterpret_cast<const RelabelType *>(n)->arg), depth + 1);
	if (IsA(n, CoerceViaIO))
	{
		const auto *cio = reinterpret_cast<const CoerceViaIO *>(n);
		return PgNodeIsImmutableConstTree(reinterpret_cast<const ::Node *>(cio->arg), depth + 1) &&
			   !InvokePgKernelCall([n]() { return contain_volatile_functions(const_cast<::Node *>(n)); });
	}
	if (IsA(n, FuncExpr))
	{
		const auto *fe = reinterpret_cast<const FuncExpr *>(n);
		if (fe->funcretset)
			return false;
		if (InvokePgKernelCall([fid = fe->funcid]() { return func_volatile(fid); }) != PROVOLATILE_IMMUTABLE)
			return false;
		const ListCell *lc = nullptr;
		foreach(lc, fe->args)
		{
			if (!PgNodeIsImmutableConstTree(static_cast<const ::Node *>(lfirst(lc)), depth + 1))
				return false;
		}
		return true;
	}
	if (IsA(n, OpExpr))
	{
		const auto *oe = reinterpret_cast<const OpExpr *>(n);
		if (oe->opretset)
			return false;
		Oid opfid = oe->opfuncid;
		if (!OidIsValid(opfid))
			opfid = InvokePgKernelCall([opno = oe->opno]() { return get_opcode(opno); });
		if (!OidIsValid(opfid) ||
			InvokePgKernelCall([opfid]() { return func_volatile(opfid); }) != PROVOLATILE_IMMUTABLE)
			return false;
		const ListCell *lc = nullptr;
		foreach(lc, oe->args)
		{
			if (!PgNodeIsImmutableConstTree(static_cast<const ::Node *>(lfirst(lc)), depth + 1))
				return false;
		}
		return true;
	}
	return false;
}

inline bool
PgArgListIsAllConsts(const ::List *args)
{
	if (args == nullptr)
		return true;
	const ListCell *lc = nullptr;
	foreach(lc, args)
	{
		if (!PgNodeIsImmutableConstTree(static_cast<const ::Node *>(lfirst(lc)), 0))
			return false;
	}
	return true;
}

inline void
VerifyImmutableConstNumericFits128Bit(::Node *pg_expr, Oid func_oid, Oid result_type_oid, const ::List *args)
{
	if (result_type_oid != NUMERICOID || pg_expr == nullptr || !PgArgListIsAllConsts(args))
		return;
	const char provol = InvokePgKernelCall([&]() { return func_volatile(func_oid); });
	if (provol != PROVOLATILE_IMMUTABLE)
		return;

	bool eval_ok = false;
	bool fits_128 = true;
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	::Node *volatile raw_expr = pg_expr;
	PG_TRY();
	{
		::Node *copied = static_cast<::Node *>(copyObjectImpl(raw_expr));
		::Node *folded = eval_const_expressions(nullptr, copied);
		if (folded != nullptr && IsA(folded, Const))
		{
			const Const *con = reinterpret_cast<const Const *>(folded);
			if (!con->constisnull && con->consttype == NUMERICOID)
				fits_128 = PgNumericDatumFits128Bit(con->constvalue);
		}
		eval_ok = true;
	}
	PG_CATCH();
	{
		MemoryContextSwitchTo(saved_mcxt);
		FlushErrorState();
		eval_ok = false;
	}
	PG_END_TRY();

	if (eval_ok && !fits_128)
	{
		throw yaap::UnsupportedQueryException(
			"Constant NUMERIC expression result exceeds 128-bit fixed-point capacity");
	}
}

inline bool
TryEvalStaticBoolWhen(const yaap::Expression *cond, bool &out_truth) noexcept
{
	if (cond == nullptr || cond->type != yaap::ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const yaap::BoundConstantExpression *>(cond);
	if (!c->IsNull() && c->Text().size() >= 6 && c->Text().compare(0, 6, "param$") == 0)
		return false;
	if (c->IsNull())
	{
		out_truth = false;
		return true;
	}
	if (c->return_type.id != LogicalTypeId::BOOLEAN)
		return false;
	if (c->val.HasInt64())
	{
		out_truth = (c->val.GetInt64() != 0);
		return true;
	}
	const std::string &t = c->Text();
	if (t == "true" || t == "TRUE" || t == "t" || t == "1")
	{
		out_truth = true;
		return true;
	}
	if (t == "false" || t == "FALSE" || t == "f" || t == "0")
	{
		out_truth = false;
		return true;
	}
	return false;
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
TryFoldDateIntConst(const char *date_str, int64_t days, bool is_add, Datum &out_datum)
{
	if (days < std::numeric_limits<int32_t>::min() ||
		days > std::numeric_limits<int32_t>::max())
		return false;
	const int64_t signed_delta = is_add ? days : -days;
	if (signed_delta < std::numeric_limits<int32_t>::min() ||
		signed_delta > std::numeric_limits<int32_t>::max())
		return false;

	Datum result_datum = (Datum) 0;
	bool ok = false;
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	const int32 delta = static_cast<int32>(signed_delta);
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
	const Oid arg0_oid = exprType(str_arg);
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
		const uint8_t target_p = (a0.precision > 18 || a2.precision > 18 || target_s > a0.scale)
			? 38
			: a0.precision;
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

std::unique_ptr<yaap::BoundConstantExpression>
QueryBinder::BindConstDatum(uint32_t type_oid,
							int32_t typmod,
							uint32_t collid,
							uintptr_t datum_bits,
							bool is_null)
{
	if (!is_null && static_cast<Oid>(type_oid) == NUMERICOID && typmod < VARHDRSZ)
	{
		if (!PgNumericDatumFits128Bit(static_cast<Datum>(datum_bits)))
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
QueryBinder::BindExpression(::Node *pg_expr)
{
	if (!pg_expr)
		return nullptr;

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
			return owner->BindExpression(gexpr);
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

		if (GetDatabaseEncoding() == PG_UTF8 && IsPrefixSliceFunc(func->funcid, effective_args))
		{
			auto base_expr = BindExpression(static_cast<::Node *>(list_nth(effective_args, 0)));
			auto len_expr = BindExpression(static_cast<::Node *>(list_nth(effective_args, 2)));
			if (!base_expr || !len_expr)
				throw yaap::UnsupportedQueryException("Failed to bind substring prefix arguments");
			const LogicalType ret_lt = TypeBinder::BindType(
				static_cast<uint32_t>(func->funcresulttype),
				exprTypmod(pg_expr),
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
				exprTypmod(pg_expr) < VARHDRSZ &&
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

		VerifyImmutableConstNumericFits128Bit(
			pg_expr, func->funcid, func->funcresulttype, effective_args);

		std::vector<std::unique_ptr<yaap::Expression>> translated_args;
		ListCell *lc;
		foreach(lc, effective_args)
		{
			auto ch = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!ch)
				throw yaap::UnsupportedQueryException("Failed to bind FuncExpr argument");
			translated_args.push_back(std::move(ch));
		}

		return FunctionBinder::BindFuncExpr(
			static_cast<uint32_t>(func->funcid),
			static_cast<uint32_t>(func->funcresulttype),
			exprTypmod(pg_expr),
			static_cast<uint32_t>(func->funccollid),
			static_cast<uint32_t>(func->inputcollid),
			std::move(translated_args),
			type_registry_,
			static_cast<bool>(func->funcvariadic));
	}

	if (IsA(pg_expr, OpExpr))
	{
		OpExpr *op = reinterpret_cast<OpExpr *>(pg_expr);
		if (op->opretset)
			throw yaap::UnsupportedQueryException("Unsupported query shape: set-returning operator");
		InvokePgKernelCall([&]() { set_opfuncid(op); });

		VerifyImmutableConstNumericFits128Bit(
			pg_expr, op->opfuncid, op->opresulttype, op->args);

		const std::string op_name = LookupOpNameStr(op->opno);
		std::vector<std::unique_ptr<yaap::Expression>> args;
		ListCell *lc;
		foreach(lc, op->args)
		{
			auto ch = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!ch)
				throw yaap::UnsupportedQueryException("Failed to bind OpExpr argument");
			args.push_back(std::move(ch));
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
			}
		}

		return FunctionBinder::BindOpExpr(
			op_name.c_str(),
			static_cast<uint32_t>(op->opfuncid),
			static_cast<uint32_t>(op->opresulttype),
			exprTypmod(pg_expr),
			static_cast<uint32_t>(op->opcollid),
			static_cast<uint32_t>(op->inputcollid),
			std::move(args),
			type_registry_);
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

		auto a = BindExpression(static_cast<::Node *>(list_nth(op->args, 0)));
		auto b = BindExpression(static_cast<::Node *>(list_nth(op->args, 1)));
		if (!a || !b)
			throw yaap::UnsupportedQueryException("Failed to bind NullIfExpr operands");

		LogicalType ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(exprType(pg_expr)),
			exprTypmod(pg_expr),
			static_cast<uint32_t>(exprCollation(pg_expr)),
			type_registry_).logical_type;
		const bool reconcile_untyped = (exprTypmod(pg_expr) < VARHDRSZ);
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
		ListCell *lc;
		foreach(lc, b->args)
		{
			auto ch = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!ch)
				throw yaap::UnsupportedQueryException("Failed to bind BoolExpr argument");
			bool_expr->children.push_back(std::move(ch));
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
				 !contain_volatile_functions(lhs_node))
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
				 list_length(reinterpret_cast<ArrayExpr *>(reinterpret_cast<ArrayCoerceExpr *>(rhs_node)->arg)->elements) <= 64)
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

		const Oid arr_oid = exprType(rhs_node);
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
		proc_tup.Reset();

		if (is_srf || provol == PROVOLATILE_VOLATILE || propar != PROPARALLEL_SAFE || pronargs != 2)
			throw yaap::UnsupportedQueryException("ScalarArrayOpExpr operator proc not parallel-safe non-volatile binary");

		PgScalarArrayOpPayload payload{};
		std::memset(&payload, 0, sizeof(payload));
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
			if (contain_volatile_functions(reinterpret_cast<::Node *>(row)))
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
				if (field == nullptr || IsA(field, RowExpr) || type_is_rowtype(exprType(field)))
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
		std::memset(&hdr, 0, sizeof(hdr));
		hdr.magic = kPgHostArrayConstructMagic;
		hdr.elem_type_oid = static_cast<uint32_t>(arr->element_typeid);
		hdr.array_type_oid = static_cast<uint32_t>(arr->array_typeid);
		hdr.n_elems = static_cast<uint16_t>(n);
		hdr.typlen = typlen;
		hdr.typbyval = typbyval ? 1 : 0;
		hdr.typalign = typalign;
		hdr.return_codec = ret_bind.codec;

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
		if (contain_volatile_functions(reinterpret_cast<::Node *>(rc)))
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
			std::memset(&meta, 0, sizeof(meta));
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
		auto inner = BindExpression(reinterpret_cast<::Node *>(relabel->arg));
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
		if (inner->return_type.id == dst.id &&
			inner->return_type.physical_type == dst.physical_type)
		{
			inner->return_type = dst;
			if (inner->type == yaap::ExpressionType::BOUND_CONSTANT)
				static_cast<yaap::BoundConstantExpression *>(inner.get())->val.SetType(dst);
			return inner;
		}
		return FunctionBinder::MakeExplicitCast(std::move(inner), dst, type_registry_);
	}

	if (IsA(pg_expr, CoerceViaIO))
	{
		CoerceViaIO *coercion = reinterpret_cast<CoerceViaIO *>(pg_expr);
		auto inner = BindExpression(reinterpret_cast<::Node *>(coercion->arg));
		if (!inner)
			return nullptr;
		const Oid src_oid = coercion->arg ? exprType(reinterpret_cast<::Node *>(coercion->arg)) : InvalidOid;
		const int32 src_tm = coercion->arg ? exprTypmod(reinterpret_cast<::Node *>(coercion->arg)) : -1;
		const Oid src_coll = coercion->arg ? exprCollation(reinterpret_cast<::Node *>(coercion->arg)) : InvalidOid;
		return FunctionBinder::BindCoerceViaIO(
			std::move(inner),
			static_cast<uint32_t>(src_oid), src_tm, static_cast<uint32_t>(src_coll),
			static_cast<uint32_t>(coercion->resulttype), -1,
			static_cast<uint32_t>(coercion->resultcollid),
			type_registry_);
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
			static_cast<uint32_t>(exprType(pg_expr)),
			exprTypmod(pg_expr),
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
		const int32 coal_typmod = exprTypmod(pg_expr);
		LogicalType ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(coalesce_expr->coalescetype),
			coal_typmod,
			static_cast<uint32_t>(coalesce_expr->coalescecollid),
			type_registry_).logical_type;

		std::vector<std::unique_ptr<yaap::Expression>> raw_children;
		std::vector<const yaap::Expression *> branch_ptrs;
		ListCell *lc;
		foreach(lc, coalesce_expr->args)
		{
			auto arg = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!arg)
				throw yaap::UnsupportedQueryException("Failed to bind CoalesceExpr argument");
			branch_ptrs.push_back(arg.get());
			raw_children.push_back(std::move(arg));
		}
		if (coal_typmod < VARHDRSZ)
			ret_lt = ReconcileUntypedDecimalBranches(ret_lt, branch_ptrs);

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
		const int32 case_typmod = exprTypmod(pg_expr);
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
				const Oid key_type = InvokePgKernelCall([&]() {
					return exprType(reinterpret_cast<const ::Node *>(it->second->expr));
				});
				if (!InvokePgKernelCall([&]() { return pg_yaap_compat_is_ordering_op_asc(key_type, sgc->sortop, &asc); }))
					throw yaap::UnsupportedQueryException("Unsupported Aggref ORDER BY sort operator");
				auto ok_expr = BindExpression(reinterpret_cast<::Node *>(it->second->expr));
				if (!ok_expr)
					throw yaap::UnsupportedQueryException("Failed to bind Aggref ORDER BY expression");
				Oid key_coll = exprCollation(reinterpret_cast<const ::Node *>(it->second->expr));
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
			else if (aggregate->bound_agg.IsAvg())
			{
				const bool is_dec_in =
					(!aggregate->children.empty() && aggregate->children[0] &&
					 aggregate->children[0]->return_type.id == LogicalTypeId::DECIMAL);
				const int in_prec = is_dec_in
					? static_cast<int>(aggregate->children[0]->return_type.precision)
					: 0;
				const int8_t avg_scale = yaap::core::ComputeAvgDecimalScale(
					in_prec, static_cast<int>(in_scale), is_dec_in);
				aggregate->return_type = LogicalType::Decimal(38, avg_scale);
			}
			else if (aggregate->bound_agg.IsStddevSamp() ||
					 aggregate->bound_agg.IsStddevPop() ||
					 aggregate->bound_agg.IsVarSamp() ||
					 aggregate->bound_agg.IsVarPop())
			{
				aggregate->return_type = LogicalType::Decimal(
					38, static_cast<int8_t>(std::min<int>(18, static_cast<int>(in_scale) + 4)));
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
				static_cast<uint32_t>(exprType(pg_expr)),
				exprTypmod(pg_expr),
				static_cast<uint32_t>(exprCollation(pg_expr)),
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
			if (sublink->subLinkType == EXISTS_SUBLINK &&
				sub_q->commandType == CMD_SELECT &&
				sub_q->setOperations == nullptr &&
				!sub_q->hasAggs &&
				sub_q->groupingSets == NIL &&
				!sub_q->hasWindowFuncs &&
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
			auto plan = child.BindQuery(sub_q);
			if (!plan)
				throw yaap::UnsupportedQueryException("Failed to bind SubLink subquery");
			next_table_index_ = child.next_table_index_;
			if (sublink->subLinkType == ARRAY_SUBLINK)
			{
				if (sublink->testexpr != nullptr)
					throw yaap::UnsupportedQueryException("Unsupported ARRAY_SUBLINK with testexpr");
				const Oid arr_oid = exprType(pg_expr);
				const int32 arr_typmod = exprTypmod(pg_expr);
				const Oid arr_coll = exprCollation(pg_expr);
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
		const int32 mm_typmod = exprTypmod(pg_expr);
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
			return std::make_unique<yaap::BoundConstantExpression>(
				"param$" + std::to_string(param->paramid), false, plt);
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
					prm = bound_params_->paramFetch(
						bound_params_, param->paramid, true, &pdata_buf);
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

}  // namespace yaap::postgres
