#include "postgres/binding/decimal_bounds_analysis.hpp"
#include "postgres/binding/pg_const_eval_sandbox.hpp"
#include "postgres/binding/plan_time_validator.h"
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
		NativeKernelId::kStrLike, "like",
		{column.return_type, LogicalType::Varchar(0, LogicalType::kFullCaps)},
		LogicalType::Boolean());
	auto like = std::make_unique<yaap::BoundFunctionExpression>("like", std::move(bf), LogicalType::Boolean());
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


}  // namespace

namespace binder_detail {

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

namespace binder_detail {
void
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

}  // namespace binder_detail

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


std::unique_ptr<yaap::Expression>
QueryBinder::BindCallableOrOperatorExpr(::Node *pg_expr, bool in_filter_truth_ctx)
{
	(void) in_filter_truth_ctx;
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
				CollectNodeFuncAcls(reinterpret_cast<const ::Node *>(effective_args), *extra_func_acls_);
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
			return func_strict(fid) && func_volatile(fid) != PROVOLATILE_VOLATILE;
		});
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
			return OidIsValid(fid) && func_strict(fid) && func_volatile(fid) != PROVOLATILE_VOLATILE;
		});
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
			return !OidIsValid(fid) || func_volatile(fid) != PROVOLATILE_VOLATILE;
		});

		auto a = BindExpression(raw_a);
		if (!a)
			throw yaap::UnsupportedQueryException("Failed to bind NullIfExpr operands");
		/*
		 * Match PostgreSQL's eval_const_expressions_mutator (T_NullIfExpr):
		 * if either input simplifies to a plan-time NULL Const (and neither the
		 * equality operator nor a discarded sibling is volatile), return arg0
		 * directly at plan time without executing arg1 or flattening SubLinks
		 * inside arg1.
		 */
		if (op_nonvol && IsPlanTimeNullBoundExpr(a.get()) &&
			!InvokePgKernelCall([raw_b]() { return raw_b != nullptr && contain_volatile_functions(raw_b); }))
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

	return nullptr;
}

}  // namespace yaap::postgres
