#include "postgres/compat/pg_catalog_raii.hpp"
#include "optimizer/analysis/decimal_bounds_analysis.hpp"
#include "postgres/binding/pg_const_fold_probe.hpp"
#include "postgres/binding/query_binder_internal.hpp"
#include "postgres/binding/plan_time_validator.h"
#include "postgres/compat/pg_planner_sandbox.hpp"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/functions/prosupport_validator.hpp"

extern "C" {
#include "access/transam.h"
#include "utils/fmgroids.h"
}

#include <cctype>
#include <unordered_map>

namespace yaap::postgres {

using namespace binder_detail;

namespace {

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
		case LogicalTypeId::CHAR1:
		case LogicalTypeId::TINYINT:
		case LogicalTypeId::SMALLINT:
		case LogicalTypeId::INTEGER:
		case LogicalTypeId::BIGINT:
		case LogicalTypeId::UINTEGER:
		case LogicalTypeId::REAL:
		case LogicalTypeId::DOUBLE:
		case LogicalTypeId::DECIMAL:
		case LogicalTypeId::VARNUMERIC:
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
	if (a0.id == LogicalTypeId::VARNUMERIC || a2.id == LogicalTypeId::VARNUMERIC)
	{
		const LogicalType target = LogicalType::VarNumeric();
		args[0] = CastOrAdoptType(std::move(args[0]), target, reg);
		args[2] = CastOrAdoptType(std::move(args[2]), target, reg);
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

std::unique_ptr<yaap::BoundConstantExpression>
QueryBinder::BindConstDatum(uint32_t type_oid,
							int32_t typmod,
							uint32_t collid,
							uintptr_t datum_bits,
							bool is_null)
{
	if (pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT && !is_null && typmod < VARHDRSZ)
	{
		const Oid raw_oid = static_cast<Oid>(type_oid);
		const Oid base_oid = (raw_oid == NUMERICOID || raw_oid < FirstNormalObjectId)
			? raw_oid
			: InvokePgKernelCall([raw_oid]() { return getBaseType(raw_oid); });
		if (base_oid == NUMERICOID &&
			!PgNumericDatumFits128Bit(static_cast<Datum>(datum_bits), true))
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
						CollectNodeFuncAcls(gen_expr, *extra_func_acls_);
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
		if (var->vartypmod < VARHDRSZ &&
			(var_lt.id == LogicalTypeId::DECIMAL ||
			 var_lt.id == LogicalTypeId::VARNUMERIC))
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


	if (IsA(pg_expr, FuncExpr) ||
		IsA(pg_expr, OpExpr) ||
		IsA(pg_expr, DistinctExpr) ||
		IsA(pg_expr, NullIfExpr) ||
		IsA(pg_expr, ScalarArrayOpExpr) ||
		IsA(pg_expr, ArrayExpr) ||
		IsA(pg_expr, RowCompareExpr))
	{
		return BindCallableOrOperatorExpr(pg_expr, in_filter_truth_ctx);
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
		if (inner->return_type.id == LogicalTypeId::DECIMAL &&
			(dst.id == LogicalTypeId::DECIMAL ||
			 (dst.id == LogicalTypeId::VARNUMERIC && relabel->resulttypmod < VARHDRSZ)))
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
				const bool is_c_coll = InvokePgKernelCall([&]() {
					return pg_yaap_compat_collation_is_c(key_coll);
				});
				yaap::AggregateOrderKey key;
				key.expr = std::move(ok_expr);
				key.ascending = asc;
				key.nulls_first = sgc->nulls_first;
				key.collation_tag = is_c_coll ? 0u : static_cast<uint32_t>(key_coll);
				key.byte_orderable = is_c_coll;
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
		else if (aggregate->return_type.id == LogicalTypeId::VARNUMERIC &&
				 !aggregate->children.empty() && aggregate->children[0] != nullptr)
		{
			const LogicalType ct = aggregate->children[0]->return_type;
			if (aggregate->bound_agg.IsSum() &&
				(ct.id == LogicalTypeId::DECIMAL || ct.id == LogicalTypeId::BIGINT))
			{
				const int8_t in_scale = (ct.id == LogicalTypeId::DECIMAL) ? ct.scale : int8_t{0};
				aggregate->return_type = LogicalType::Decimal(38, in_scale);
				aggregate->bound_agg.return_type = aggregate->return_type;
			}
			else if ((aggregate->bound_agg.IsMin() ||
					  aggregate->bound_agg.IsMax() ||
					  aggregate->bound_agg.IsPercentileDisc() ||
					  aggregate->bound_agg.IsMode()) &&
					 ct.id == LogicalTypeId::DECIMAL)
			{
				aggregate->return_type = LogicalType::Decimal(
					(ct.precision > 18 || ct.scale > 6) ? 38 : 18, ct.scale);
				aggregate->bound_agg.return_type = aggregate->return_type;
			}
		}
		return aggregate;
	}

	if (IsA(pg_expr, WindowFunc))
	{
		WindowFunc *window = reinterpret_cast<WindowFunc *>(pg_expr);
		const std::string fname = LookupProcNameStr(window->winfnoid);
		const yaap::WindowFunctionKind kind =
			(window->winfnoid < static_cast<Oid>(FirstNormalObjectId))
				? FunctionBinder::ClassifyWindow(fname)
				: yaap::WindowFunctionKind::UNKNOWN;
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
				(sublink_lt.id == LogicalTypeId::DECIMAL ||
				 sublink_lt.id == LogicalTypeId::VARNUMERIC))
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
		else if (ret_lt.id == LogicalTypeId::VARNUMERIC)
			bf.bind_data.flags |= 0x10;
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
			if (pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT &&
				param->paramtype == NUMERICOID && param->paramtypmod < VARHDRSZ)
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
			expr, allow_scale_round, /*allow_builtin_stable=*/false, allow_scale_round);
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
