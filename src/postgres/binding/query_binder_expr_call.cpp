#include "postgres/compat/pg_catalog_raii.hpp"
#include "optimizer/analysis/decimal_bounds_analysis.hpp"
#include "postgres/binding/pg_const_fold_probe.hpp"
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
		pg_expr, allow_scale_round, /*allow_builtin_stable=*/false, allow_scale_round);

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
	const bool check_128 =
		(pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT) &&
		(static_cast<Oid>(result_type_oid) == NUMERICOID);
	const bool check_immutable_eval = (in_values_expr_depth_ == 0);
	if (pg_expr == nullptr ||
		(!delegate_eval_error && !check_128 && !check_immutable_eval) ||
		verified_const_numeric_nodes_.count(pg_expr) > 0 ||
		!PgArgListIsAllConsts(args, /*allow_builtin_stable=*/(delegate_eval_error || check_128)))
	{
		return;
	}
	const char provol = InvokePgKernelCall([&]() {
		return func_volatile(static_cast<Oid>(func_oid));
	});
	const bool is_immutable = (provol == PROVOLATILE_IMMUTABLE);
	const bool is_builtin_stable =
		(provol == PROVOLATILE_STABLE && static_cast<Oid>(func_oid) < FirstNormalObjectId);

	bool allow_builtin_stable = false;
	bool should_delegate_eval_err = false;
	if (is_immutable && PgArgListIsAllConsts(args, /*allow_builtin_stable=*/false))
	{
		allow_builtin_stable = false;
		should_delegate_eval_err = delegate_eval_error || check_immutable_eval;
	}
	else if ((delegate_eval_error || check_128) &&
			 (is_immutable || is_builtin_stable) &&
			 PgArgListIsAllConsts(args, /*allow_builtin_stable=*/true))
	{
		allow_builtin_stable = true;
		should_delegate_eval_err = delegate_eval_error;
	}
	else
	{
		return;
	}

	const FoldedPgConstCopy folded = FoldAndCopyConstNodeInPgTry(
		pg_expr, check_128, allow_builtin_stable, check_128);
	ScopedCopiedDatum datum_guard{folded.datum, !folded.isnull && !folded.byval};
	if (!folded.eval_ok)
	{
		if (should_delegate_eval_err)
		{
			throw yaap::UnsupportedQueryException(
				"Immutable constant expression raised plan-time evaluation error; delegating to PostgreSQL");
		}
		return;
	}
	if (!folded.fits_128)
	{
		throw yaap::UnsupportedQueryException(
			"Constant NUMERIC expression result exceeds 128-bit fixed-point capacity");
	}
	std::vector<const ::Node *> subtree_nodes;
	CollectImmutableConstTreeExprNodes(pg_expr, subtree_nodes);
	verified_const_numeric_nodes_.insert(subtree_nodes.begin(), subtree_nodes.end());
}

void
QueryBinder::VerifyImmutableConstExprNode(::Node *pg_expr, uint32_t result_type_oid)
{
	if (pg_expr == nullptr ||
		in_values_expr_depth_ > 0 ||
		verified_const_numeric_nodes_.count(pg_expr) > 0 ||
		!PgNodeIsImmutableConstTree(pg_expr, /*allow_builtin_stable=*/false))
	{
		return;
	}
	const bool check_128 =
		(pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT) &&
		(static_cast<Oid>(result_type_oid) == NUMERICOID);
	const FoldedPgConstCopy folded =
		FoldAndCopyConstNodeInPgTry(pg_expr, check_128, /*allow_builtin_stable=*/false, check_128);
	ScopedCopiedDatum datum_guard{folded.datum, !folded.isnull && !folded.byval};
	if (!folded.eval_ok)
		throw yaap::UnsupportedQueryException(
			"Immutable constant expression raised plan-time evaluation error; delegating to PostgreSQL");
	if (!folded.fits_128)
		throw yaap::UnsupportedQueryException(
			"Constant NUMERIC expression result exceeds 128-bit fixed-point capacity");
	std::vector<const ::Node *> subtree_nodes;
	CollectImmutableConstTreeExprNodes(pg_expr, subtree_nodes);
	verified_const_numeric_nodes_.insert(subtree_nodes.begin(), subtree_nodes.end());
}

namespace binder_detail {

bool
WalkPgLiveExprChildren(::Node *node,
					   bool (*walker)(::Node *, void *),
					   void *context,
					   std::exception_ptr &cpp_exc)
{
	if (IsA(node, CoalesceExpr))
	{
		auto *ce = reinterpret_cast<CoalesceExpr *>(node);
		ListCell *lc = nullptr;
		foreach(lc, ce->args)
		{
			::Node *arg = static_cast<::Node *>(lfirst(lc));
			if (walker(arg, context))
				return true;
			try { if (TryEvalStaticPgNonNullConst(arg)) break; }
			catch (...) { cpp_exc = std::current_exception(); return true; }
		}
		return false;
	}
	if (IsA(node, CaseExpr))
	{
		auto *ce = reinterpret_cast<CaseExpr *>(node);
		if (ce->arg != nullptr && walker(reinterpret_cast<::Node *>(ce->arg), context))
			return true;
		const auto *case_arg = reinterpret_cast<const ::Node *>(ce->arg);
		ListCell *lc = nullptr;
		foreach(lc, ce->args)
		{
			auto *cw = static_cast<CaseWhen *>(lfirst(lc));
			if (cw == nullptr)
				continue;
			if (walker(reinterpret_cast<::Node *>(cw->expr), context))
				return true;
			bool is_static = false, truth = false;
			try { is_static = TryEvalStaticPgBoolWhen(reinterpret_cast<const ::Node *>(cw->expr), truth, case_arg); }
			catch (...) { cpp_exc = std::current_exception(); return true; }
			if (is_static)
			{
				if (!truth)
					continue;
				return walker(reinterpret_cast<::Node *>(cw->result), context);
			}
			if (walker(reinterpret_cast<::Node *>(cw->result), context))
				return true;
		}
		return ce->defresult != nullptr &&
			   walker(reinterpret_cast<::Node *>(ce->defresult), context);
	}
	if (IsA(node, BoolExpr))
	{
		auto *be = reinterpret_cast<BoolExpr *>(node);
		if (be->boolop == AND_EXPR || be->boolop == OR_EXPR)
		{
			const bool is_or = (be->boolop == OR_EXPR);
			bool fold_const = false;
			try
			{
				if (!contain_volatile_functions(node))
				{
					ListCell *lc = nullptr;
					foreach(lc, be->args)
					{
						bool is_null = false, truth = false;
						if (TryEvalStaticPgBool3Val(static_cast<const ::Node *>(lfirst(lc)), is_null, truth) &&
							!is_null && truth == is_or)
						{
							fold_const = true;
							break;
						}
					}
				}
			}
			catch (...) { cpp_exc = std::current_exception(); return true; }
			if (fold_const)
				return false;
		}
	}
	return PG_YAAP_EXPR_TREE_WALKER(node, walker, context);
}

}  // namespace binder_detail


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
					::Node *folded = eval_const_expressions(
						nullptr, static_cast<::Node *>(copyObjectImpl(raw_arg)));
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
				CollectNodeFuncAcls(reinterpret_cast<const ::Node *>(effective_args), shared_state_->extra_func_acls);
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
					if (((lhs->return_type.id == LogicalTypeId::DATE && (r_iv || rhs->return_type.IsIntegral())) ||
						 (is_add && rhs->return_type.id == LogicalTypeId::DATE && (l_iv || lhs->return_type.IsIntegral()))) &&
						PgArgListIsAllConsts(op->args, /*allow_builtin_stable=*/false, /*max_nodes=*/64))
					{
						const FoldedPgConstCopy folded_dt = FoldAndCopyConstNodeInPgTry(
							pg_expr, false, /*allow_builtin_stable=*/false, /*check_numeric_128=*/false);
						ScopedCopiedDatum datum_guard{
							folded_dt.datum, !folded_dt.isnull && !folded_dt.byval};
						if (folded_dt.eval_ok && folded_dt.got_const)
						{
							return BindConstDatum(
								static_cast<uint32_t>(folded_dt.type),
								folded_dt.typmod,
								static_cast<uint32_t>(folded_dt.coll),
								static_cast<uintptr_t>(folded_dt.datum),
								folded_dt.isnull);
						}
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
				if ((lhs->return_type.id == LogicalTypeId::DECIMAL || lhs->return_type.id == LogicalTypeId::VARNUMERIC) &&
					(rhs->return_type.id == LogicalTypeId::DECIMAL || rhs->return_type.id == LogicalTypeId::VARNUMERIC) &&
					op->opresulttype == NUMERICOID &&
					(op->opfuncid == F_NUMERIC_ADD ||
					 op->opfuncid == F_NUMERIC_SUB ||
					 op->opfuncid == F_NUMERIC_MUL) &&
					PgArgListIsAllConsts(op->args, /*allow_builtin_stable=*/false, /*max_nodes=*/64))
				{
					const bool allow_scale_round = (pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT);
					const FoldedPgConstCopy folded_copy = FoldAndCopyConstNodeInPgTry(
						pg_expr, allow_scale_round, /*allow_builtin_stable=*/false, allow_scale_round);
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
				case NativeKernelId::kCmpVarNumeric:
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
					pg_expr, allow_scale_round, /*allow_builtin_stable=*/false, allow_scale_round);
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

		if (reconcile_untyped)
			ret_lt = ReconcileUntypedDecimalBranches(ret_lt, {a.get()});
		if (ExpressionContainsSubquery(a.get()))
		{
			/*
			 * Reconcile ret_lt BEFORE returning the placeholder so enclosing
			 * expressions (host arg codecs, casts, comparisons) bind against
			 * the exact type/bank ExpandNullIfCase will produce.
			 */
			BoundFunction placeholder = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kCopySlot, "__deferred_nullif", {}, ret_lt);
			placeholder.bind_data.flags = 0u;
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
			/*reconcile_untyped_dec=*/false,
			ret_lt,
			type_registry_);
	}

	return BindArrayOrRowExpr(pg_expr);
}

}  // namespace yaap::postgres
