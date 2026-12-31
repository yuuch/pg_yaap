#include "postgres/compat/pg_catalog_raii.hpp"
#include "optimizer/analysis/decimal_bounds_analysis.hpp"
#include "postgres/binding/pg_query_readonly.hpp"
#include "postgres/binding/plan_time_validator.h"
#include "postgres/binding/query_binder_internal.hpp"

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

std::unique_ptr<yaap::Expression>
QueryBinder::BindCallableOrOperatorExpr(::Node *pg_expr)
{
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

		std::vector<std::unique_ptr<yaap::Expression>> translated_args;
		translated_args.reserve(static_cast<size_t>(std::max(0, list_length(effective_args))));
		ListCell *lc;
		foreach(lc, effective_args)
		{
			auto arg = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!arg)
				throw yaap::UnsupportedQueryException("Failed to bind FuncExpr argument");
			translated_args.push_back(std::move(arg));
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
		if (bound_func_expr &&
			bound_func_expr->type == yaap::ExpressionType::BOUND_FUNCTION &&
			static_cast<const yaap::BoundFunctionExpression *>(bound_func_expr.get())->bound_fn.provider ==
				yaap::core::FunctionProviderKind::HOST_ADAPTER)
		{
			NoteHostAdapterBound();
		}
		return bound_func_expr;
	}

	if (IsA(pg_expr, OpExpr))
	{
		OpExpr *op = reinterpret_cast<OpExpr *>(pg_expr);
		if (op->opretset)
			throw yaap::UnsupportedQueryException("Unsupported query shape: set-returning operator");
		const Oid opfuncid = InvokePgKernelCall([&]() { return LookupOpFuncIdReadOnly(op); });
		const std::string op_name = LookupOpNameStr(op->opno);

		std::vector<std::unique_ptr<yaap::Expression>> args;
		args.reserve(static_cast<size_t>(std::max(0, list_length(op->args))));
		ListCell *lc;
		foreach(lc, op->args)
		{
			auto arg = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!arg)
				throw yaap::UnsupportedQueryException("Failed to bind OpExpr argument");
			args.push_back(std::move(arg));
		}

		auto bound_op_expr = FunctionBinder::BindOpExpr(
			op_name.c_str(),
			static_cast<uint32_t>(opfuncid),
			static_cast<uint32_t>(op->opresulttype),
			SafeExprTypmod(pg_expr),
			static_cast<uint32_t>(op->opcollid),
			static_cast<uint32_t>(op->inputcollid),
			std::move(args),
			type_registry_);
		if (bound_op_expr &&
			bound_op_expr->type == yaap::ExpressionType::BOUND_FUNCTION &&
			static_cast<const yaap::BoundFunctionExpression *>(bound_op_expr.get())->bound_fn.provider ==
				yaap::core::FunctionProviderKind::HOST_ADAPTER)
		{
			NoteHostAdapterBound();
		}
		return bound_op_expr;
	}

	if (IsA(pg_expr, DistinctExpr))
	{
		OpExpr *op = reinterpret_cast<OpExpr *>(pg_expr);
		const Oid opfuncid = InvokePgKernelCall([&]() { return LookupOpFuncIdReadOnly(op); });
		if (list_length(op->args) != 2)
			throw yaap::UnsupportedQueryException("Unsupported DistinctExpr arity");

		std::vector<std::unique_ptr<yaap::Expression>> eq_args;
		eq_args.push_back(BindExpression(static_cast<::Node *>(list_nth(op->args, 0))));
		eq_args.push_back(BindExpression(static_cast<::Node *>(list_nth(op->args, 1))));
		if (!eq_args[0] || !eq_args[1])
			throw yaap::UnsupportedQueryException("Failed to bind DistinctExpr operands");

		auto eq_expr = FunctionBinder::BindOpExpr(
			"=",
			static_cast<uint32_t>(opfuncid),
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
		const Oid opfuncid = InvokePgKernelCall([&]() { return LookupOpFuncIdReadOnly(op); });
		if (list_length(op->args) != 2)
			throw yaap::UnsupportedQueryException("Unsupported NullIfExpr arity");

		::Node *raw_a = static_cast<::Node *>(list_nth(op->args, 0));
		::Node *raw_b = static_cast<::Node *>(list_nth(op->args, 1));
		LogicalType ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(SafeExprType(pg_expr)),
			SafeExprTypmod(pg_expr),
			static_cast<uint32_t>(SafeExprCollation(pg_expr)),
			type_registry_).logical_type;
		const bool reconcile_untyped = (SafeExprTypmod(pg_expr) < VARHDRSZ);

		auto a = BindExpression(raw_a);
		auto b = BindExpression(raw_b);
		if (!a || !b)
			throw yaap::UnsupportedQueryException("Failed to bind NullIfExpr operands");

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
			placeholder.bind_data.i32 = static_cast<int32_t>(opfuncid);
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
			static_cast<uint32_t>(opfuncid),
			static_cast<uint32_t>(op->inputcollid),
			/*reconcile_untyped_dec=*/false,
			ret_lt,
			type_registry_);
	}

	return BindArrayOrRowExpr(pg_expr);
}

}  // namespace yaap::postgres
