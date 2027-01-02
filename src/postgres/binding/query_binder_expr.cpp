#include "postgres/compat/pg_catalog_raii.hpp"
#include "optimizer/analysis/decimal_bounds_analysis.hpp"
#include "postgres/binding/pg_query_readonly.hpp"
#include "postgres/compat/pg_compat.h"
#include "postgres/binding/query_binder_internal.hpp"
#include "postgres/binding/plan_time_validator.h"
#include "postgres/compat/pg_yaap_guc.h"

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
CanonicalizePgSubselectSemanticKey(const char *raw)
{
	if (raw == nullptr)
		return {};
	static constexpr const char *kLocFields[] = {
		"location ",
		"list_start ",
		"list_end ",
		"rexpr_list_start ",
		"rexpr_list_end ",
		"stmt_location ",
		"stmt_len ",
		"name_location ",
		"lsn_location ",
	};
	const size_t len = std::strlen(raw);
	std::string out;
	out.reserve(len);
	bool escaped = false;
	for (size_t i = 0; i < len;)
	{
		if (!escaped && raw[i] == ' ' && i + 2 < len && raw[i + 1] == ':')
		{
			size_t matched_end = 0;
			for (const char *fld : kLocFields)
			{
				const size_t flen = std::strlen(fld);
				if (i + 2 + flen < len && std::memcmp(raw + i + 2, fld, flen) == 0)
				{
					size_t p = i + 2 + flen;
					if (p < len && raw[p] == '-')
						++p;
					const size_t digits_start = p;
					while (p < len && raw[p] >= '0' && raw[p] <= '9')
						++p;
					if (p > digits_start &&
						(p == len || raw[p] == ' ' || raw[p] == '}' || raw[p] == ')'))
					{
						matched_end = p;
						break;
					}
				}
			}
			if (matched_end > i)
			{
				i = matched_end;
				continue;
			}
		}
		out.push_back(raw[i]);
		escaped = (!escaped && raw[i] == '\\');
		++i;
	}
	return out;
}

yaap::SubqueryKind
MapPgSubLinkType(::SubLinkType sublink_type)
{
	switch (sublink_type)
	{
		case EXISTS_SUBLINK:     return yaap::SubqueryKind::EXISTS;
		case ALL_SUBLINK:        return yaap::SubqueryKind::ALL;
		case ANY_SUBLINK:        return yaap::SubqueryKind::ANY;
		case ROWCOMPARE_SUBLINK: return yaap::SubqueryKind::ROWCOMPARE;
		case EXPR_SUBLINK:       return yaap::SubqueryKind::SCALAR;
		case MULTIEXPR_SUBLINK:  return yaap::SubqueryKind::MULTIEXPR;
		case ARRAY_SUBLINK:      return yaap::SubqueryKind::ARRAY;
		case CTE_SUBLINK:
			throw yaap::UnsupportedQueryException("Unsupported SubLink type: CTE");
	}
	throw yaap::UnsupportedQueryException("Unsupported SubLink type");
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
		if (expr->type == yaap::ExpressionType::BOUND_LET)
		{
			auto *let = static_cast<yaap::BoundLetExpression *>(expr.get());
			if (let->body)
				let->body = CastOrAdoptType(std::move(let->body), target, reg);
			expr->return_type = let->body ? let->body->return_type : target;
			return expr;
		}
		expr->return_type = target;
		if (expr->type == yaap::ExpressionType::BOUND_CONSTANT)
			static_cast<yaap::BoundConstantExpression *>(expr.get())->val.SetType(target);
		return expr;
	}
	if (IsPlanTimeNullBoundExpr(expr.get()))
		return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(target));
	if (expr->return_type.SameLogicalKind(target) &&
		expr->return_type.scale == target.scale &&
		expr->return_type.StoragePhysicalType() == target.StoragePhysicalType() &&
		expr->return_type.TrimsTrailingSpaces() == target.TrimsTrailingSpaces())
	{
		if (target.id == LogicalTypeId::DECIMAL &&
			expr->return_type.precision != target.precision)
		{
			if (target.precision < expr->return_type.precision)
				return FunctionBinder::MakeExplicitCast(std::move(expr), target, reg);
			if (expr->type == yaap::ExpressionType::BOUND_CONSTANT)
			{
				expr->return_type = target;
				static_cast<yaap::BoundConstantExpression *>(expr.get())->val.SetType(target);
				return expr;
			}
			const LogicalType src = expr->return_type;
			BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kCastReinterpret, "cast", {src}, target, core::KernelBindData::None());
			return std::make_unique<yaap::BoundCastExpression>(
				std::move(expr), target, std::move(bf), false);
		}
		if (target.id == LogicalTypeId::BPCHAR &&
			expr->return_type.fixed_byte_len != target.fixed_byte_len)
		{
			if (target.fixed_byte_len != 0)
				return FunctionBinder::MakeExplicitCast(std::move(expr), target, reg);
			const LogicalType src = expr->return_type;
			BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kCastReinterpret, "cast", {src}, target, core::KernelBindData::None());
			return std::make_unique<yaap::BoundCastExpression>(
				std::move(expr), target, std::move(bf), false);
		}
		return expr;
	}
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
		case yaap::ExpressionType::BOUND_LET:
		{
			const auto *let = static_cast<const yaap::BoundLetExpression *>(expr);
			for (const auto &b : let->bindings)
				if (ExpressionContainsSubquery(b.get()))
					return true;
			return ExpressionContainsSubquery(let->body.get());
		}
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
		if (args[2]->type == yaap::ExpressionType::BOUND_LET)
		{
			args[2] = CastOrAdoptType(std::move(args[2]), a0, reg);
			return;
		}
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

	struct ExprDepthGuard {
		int &depth;
		explicit ExprDepthGuard(int &d) : depth(d) { ++depth; }
		~ExprDepthGuard() { --depth; }
	} expr_depth_guard(shared_state_->expr_depth);
	if (shared_state_->expr_depth > 256)
		throw yaap::UnsupportedQueryException("Expression nesting depth exceeds YAAP binder limit");

	if (IsA(pg_expr, Var))
	{
		Var *var = reinterpret_cast<Var *>(pg_expr);
		RangeTblEntry *rte = GetRte(var);
		QueryBinder *owner = this;
		for (Index sup = 0; sup < var->varlevelsup && owner != nullptr; ++sup)
			owner = owner->parent_;
		if (Node *gexpr = pg_yaap_compat_rte_group_expr(rte, var->varattno))
		{
			if (!owner)
				throw yaap::UnsupportedQueryException("Correlated RTE_GROUP Var missing parent binder");
			auto bound = owner->BindExpression(gexpr);
			if (bound && bound->type == yaap::ExpressionType::BOUND_COLUMN_REF &&
				(pg_yaap_compat_var_has_nullingrels(var) || owner->has_grouping_sets_))
				static_cast<yaap::BoundColumnRefExpression *>(bound.get())->not_null = false;
			return bound;
		}

		if (var->varattno <= 0)
			throw yaap::UnsupportedQueryException("Unsupported system or whole-row column reference");

		const bool nullable_by_outer_join =
			pg_yaap_compat_var_has_nullingrels(var) ||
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
					if (!attr->attisdropped && pg_yaap_compat_att_is_generated_virtual(attr))
					{
						if (nullable_by_outer_join)
							throw yaap::UnsupportedQueryException(
								"Unsupported query shape: outer-joined virtual generated column");
						Node *gen_expr = InvokePgKernelCall([&]() {
							return pg_yaap_compat_build_generation_expression(relation.get(), var->varattno);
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
						CollectNodeFuncAcls(gen_expr, shared_state_->extra_func_acls);
						return BindExpression(gen_expr);
					}
					if (!nullable_by_outer_join)
						attr_not_null = InvokePgKernelCall([&]() {
							return pg_yaap_compat_rel_attr_is_guaranteed_notnull(
								rte, relation.get(), var->varattno);
						});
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
			if (TryLookupRegisteredColumnType(var, reg_lt) &&
				(reg_lt.id == LogicalTypeId::DECIMAL ||
				 reg_lt.id == LogicalTypeId::VARNUMERIC))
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
		return BindCallableOrOperatorExpr(pg_expr);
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
		bool_expr->children.reserve(static_cast<size_t>(std::max(0, list_length(b->args))));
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

	if (IsA(pg_expr, NullTest))
	{
		NullTest *test = reinterpret_cast<NullTest *>(pg_expr);
		if (test->argisrow)
		{
			if (test->arg == nullptr || !IsA(test->arg, RowExpr))
				throw yaap::UnsupportedQueryException("Unsupported non-RowExpr row-level NullTest");
			RowExpr *row = reinterpret_cast<RowExpr *>(test->arg);
			if (InvokePgKernelCall([row]() {
					return PgExprContainsVolatileReadOnly(reinterpret_cast<const ::Node *>(row));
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
		auto inner = BindExpression(reinterpret_cast<::Node *>(relabel->arg));
		if (!inner)
			return nullptr;
		LogicalType dst = TypeBinder::BindType(
			static_cast<uint32_t>(relabel->resulttype),
			relabel->resulttypmod,
			static_cast<uint32_t>(relabel->resultcollid),
			type_registry_).logical_type;
		if (!inner->return_type.IsSingleByteChar() && dst.IsSingleByteChar())
			dst.flags &= ~yaap::core::kFlagBpcharSingleByte;
		/*
		 * RelabelType is a no-op on the value. Domains over NUMERIC(p,s) arrive as
		 * DECIMAL(p,s) relabelled to unconstrained NUMERIC; keep the operand's own
		 * type so scaled integers are never reinterpreted at scale 3 or rounded.
		 */
		if ((inner->return_type.id == LogicalTypeId::DECIMAL &&
			 (dst.id == LogicalTypeId::DECIMAL ||
			  (dst.id == LogicalTypeId::VARNUMERIC && relabel->resulttypmod < VARHDRSZ))) ||
			(inner->return_type.id == LogicalTypeId::VARNUMERIC &&
			 relabel->resulttypmod < VARHDRSZ &&
			 (dst.id == LogicalTypeId::DECIMAL || dst.id == LogicalTypeId::VARNUMERIC)))
			return inner;
		if (IsPlanTimeNullBoundExpr(inner.get()) && dst.IsValid())
			return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(dst));
		if (inner->return_type.SameLogicalKind(dst) &&
			inner->return_type.physical_type == dst.physical_type &&
			inner->return_type.StoragePhysicalType() == dst.StoragePhysicalType())
		{
			if (inner->return_type.ExactEquals(dst))
				return inner;
			if (inner->type == yaap::ExpressionType::BOUND_CONSTANT)
			{
				inner->return_type = dst;
				static_cast<yaap::BoundConstantExpression *>(inner.get())->val.SetType(dst);
				return inner;
			}
			if (inner->type == yaap::ExpressionType::BOUND_LET ||
				(dst.id == LogicalTypeId::BPCHAR &&
				 inner->return_type.fixed_byte_len != dst.fixed_byte_len))
			{
				const LogicalType src = inner->return_type;
				BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
					NativeKernelId::kCastReinterpret, "cast", {src}, dst, core::KernelBindData::None());
				return std::make_unique<yaap::BoundCastExpression>(
					std::move(inner), dst, std::move(bf), false);
			}
			inner->return_type = dst;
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
		const Oid src_oid = coercion->arg ? SafeExprType(reinterpret_cast<::Node *>(coercion->arg)) : InvalidOid;
		const int32 src_tm = coercion->arg ? SafeExprTypmod(reinterpret_cast<::Node *>(coercion->arg)) : -1;
		const Oid src_coll = coercion->arg ? SafeExprCollation(reinterpret_cast<::Node *>(coercion->arg)) : InvalidOid;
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
		if (InvokePgKernelCall([&]() { return pg_yaap_compat_domain_has_constraints(ctd->resulttype); }))
			throw yaap::UnsupportedQueryException("Unsupported query shape: CoerceToDomain with constraints");
		auto inner = BindExpression(reinterpret_cast<::Node *>(ctd->arg));
		if (!inner)
			return nullptr;
		LogicalType dst = TypeBinder::BindType(
			static_cast<uint32_t>(ctd->resulttype),
			ctd->resulttypmod,
			static_cast<uint32_t>(ctd->resultcollid),
			type_registry_).logical_type;
		if (!inner->return_type.IsSingleByteChar() && dst.IsSingleByteChar())
			dst.flags &= ~yaap::core::kFlagBpcharSingleByte;
		if ((inner->return_type.id == LogicalTypeId::DECIMAL ||
			 inner->return_type.id == LogicalTypeId::VARNUMERIC) &&
			ctd->resulttypmod < VARHDRSZ &&
			(dst.id == LogicalTypeId::DECIMAL || dst.id == LogicalTypeId::VARNUMERIC))
			return inner;
		return CastOrAdoptType(std::move(inner), dst, type_registry_);
	}

	if (IsA(pg_expr, CollateExpr))
	{
		CollateExpr *collate = reinterpret_cast<CollateExpr *>(pg_expr);
		auto inner = BindExpression(reinterpret_cast<::Node *>(collate->arg));
		if (!inner)
			return nullptr;
		LogicalType dst = TypeBinder::BindType(
			static_cast<uint32_t>(SafeExprType(pg_expr)),
			SafeExprTypmod(pg_expr),
			static_cast<uint32_t>(collate->collOid),
			type_registry_).logical_type;
		if (inner->return_type.id == dst.id &&
			inner->return_type.physical_type == dst.physical_type)
		{
			if (!inner->return_type.IsSingleByteChar() && dst.IsSingleByteChar())
				dst.flags &= ~yaap::core::kFlagBpcharSingleByte;
			if (inner->return_type.ExactEquals(dst))
				return inner;
			if (inner->return_type.StoragePhysicalType() != dst.StoragePhysicalType())
				return FunctionBinder::MakeExplicitCast(std::move(inner), dst, type_registry_);
			if (inner->type == yaap::ExpressionType::BOUND_LET)
			{
				const LogicalType src = inner->return_type;
				BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
					NativeKernelId::kCastReinterpret, "cast", {src}, dst, core::KernelBindData::None());
				return std::make_unique<yaap::BoundCastExpression>(
					std::move(inner), dst, std::move(bf), false);
			}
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
		ClearIndeterminateCollationCaps(coalesce_expr->coalescetype, coalesce_expr->coalescecollid, ret_lt);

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
		if (raw_children.empty())
			return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(ret_lt));
		if (raw_children.size() == 1)
			return CastOrAdoptType(std::move(raw_children[0]), ret_lt, type_registry_);

		std::vector<std::unique_ptr<yaap::Expression>> children;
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
		ClearIndeterminateCollationCaps(case_expr->casetype, case_expr->casecollid, ret_lt);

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
		ListCell *lc;
		foreach(lc, case_expr->args)
		{
			CaseWhen *when = static_cast<CaseWhen *>(lfirst(lc));
			auto cond_expr = BindExpression(reinterpret_cast<::Node *>(when->expr));
			if (!cond_expr)
				throw yaap::UnsupportedQueryException("Failed to bind CaseExpr condition");
			auto res_expr = BindExpression(reinterpret_cast<::Node *>(when->result));
			if (!res_expr)
				throw yaap::UnsupportedQueryException("Failed to bind CaseExpr branch");
			branch_ptrs.push_back(res_expr.get());
			raw_whens.push_back(RawWhen{std::move(cond_expr), std::move(res_expr)});
		}
		if (case_expr->defresult != nullptr)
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
		if ((fname_lower == "min" || fname_lower == "max") &&
			IsIndeterminateCollatableType(agg->aggtype, agg->inputcollid))
			throw yaap::UnsupportedQueryException("Unsupported indeterminate collation in MIN/MAX aggregate");
		LogicalType ret_lt = TypeBinder::BindType(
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
				if (IsIndeterminateCollatableType(key_type, key_coll))
					throw yaap::UnsupportedQueryException("Unsupported indeterminate collation in Aggref ORDER BY");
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

		if (ret_lt.id == LogicalTypeId::DECIMAL &&
			!arg_types.empty() && arg_types[0].id == LogicalTypeId::VARNUMERIC)
		{
			ret_lt = LogicalType::VarNumeric();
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
			if (ct.id == LogicalTypeId::VARNUMERIC)
			{
				aggregate->return_type = LogicalType::VarNumeric();
				aggregate->bound_agg.return_type = aggregate->return_type;
				return aggregate;
			}
			const int8_t in_scale = (ct.id == LogicalTypeId::DECIMAL) ? ct.scale : int8_t{0};
			if (aggregate->bound_agg.IsSum())
			{
				aggregate->return_type = LogicalType::Decimal(38, in_scale);
			}
			else if ((aggregate->bound_agg.IsVarSamp() || aggregate->bound_agg.IsVarPop() ||
					  aggregate->bound_agg.IsStddevSamp() || aggregate->bound_agg.IsStddevPop()) &&
					 ct.id == LogicalTypeId::BIGINT)
			{
				/* BIGINT variance can reach ~1.7e38 (39 integer digits), exceeding
				 * 128-bit DECIMAL(38, 16), and PostgreSQL stddev rounds both the
				 * intermediate variance and sqrt to select_div_scale(num, den).
				 * Emit unbounded VarNumeric directly from the O(1) 256-bit
				 * Welford/sum_x2 accumulator so all int64 values match PG exactly
				 * without overflow or plan-time data sampling. */
				aggregate->return_type = LogicalType::VarNumeric();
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
				(ct.id == LogicalTypeId::BIGINT ||
				 (ct.id == LogicalTypeId::DECIMAL && ct.precision > 0 && ct.precision <= 18)))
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
		if ((kind == yaap::WindowFunctionKind::SUM ||
			 kind == yaap::WindowFunctionKind::AVG) &&
			(children.size() != 1 || !children[0] ||
			 !yaap::IsWindowSumAvgSupportedArgType(children[0]->return_type)))
		{
			throw yaap::UnsupportedQueryException(
				"Unsupported window function argument type for: " + fname);
		}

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
		const yaap::SubqueryKind subq_kind = MapPgSubLinkType(sublink->subLinkType);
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
		auto subquery_expr = std::make_unique<yaap::BoundSubqueryExpression>(subq_kind);
		subquery_expr->return_type = sublink_lt;

		if (sublink->subselect != nullptr && IsA(sublink->subselect, Query))
		{
			{
				ScopedPallocPtr<char> subq_str(InvokePgKernelCall([&]() {
					return nodeToString(sublink->subselect);
				}));
				if (subq_str)
					subquery_expr->subplan_semantic_key =
						CanonicalizePgSubselectSemanticKey(subq_str.get());
			}
			const ::Query *sub_q = reinterpret_cast<const ::Query *>(sublink->subselect);
			BindQueryMode sub_mode = BindQueryMode::NORMAL;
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
				!pg_yaap_compat_query_has_group_rte(sub_q))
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
					sub_mode = BindQueryMode::SIMPLIFIED_EXISTS;
			}
			QueryBinder child(type_registry_, this);
			child.cte_scopes_ = cte_scopes_;
			auto plan = child.BindQuery(sub_q, sub_mode);
			if (!plan)
				throw yaap::UnsupportedQueryException("Failed to bind SubLink subquery");
			if (sublink->subLinkType == EXPR_SUBLINK ||
				sublink->subLinkType == MULTIEXPR_SUBLINK)
			{
				auto sub_outputs = CollectProducedOutputs(plan.get(), shared_state_.get());
				if (sub_outputs.size() != 1)
					throw yaap::UnsupportedQueryException("Scalar SubLink must return 1 column");
				if (sublink->subLinkType == EXPR_SUBLINK &&
					SafeExprTypmod(pg_expr) < VARHDRSZ &&
					(sublink_lt.id == LogicalTypeId::DECIMAL ||
					 sublink_lt.id == LogicalTypeId::VARNUMERIC) &&
					(sub_outputs[0].logical_type.id == LogicalTypeId::DECIMAL ||
					 sub_outputs[0].logical_type.id == LogicalTypeId::VARNUMERIC))
				{
					sublink_lt = sub_outputs[0].logical_type;
					subquery_expr->return_type = sublink_lt;
				}
				else if (sublink_lt.IsValid() &&
						 sublink_lt.id != LogicalTypeId::UNTYPED_NULL &&
						 sub_outputs[0].logical_type.IsValid() &&
						 (sub_outputs[0].logical_type.id != sublink_lt.id ||
						  sub_outputs[0].logical_type.StoragePhysicalType() !=
							  sublink_lt.StoragePhysicalType() ||
						  (sub_outputs[0].logical_type.id == LogicalTypeId::DECIMAL &&
						   (sub_outputs[0].logical_type.scale != sublink_lt.scale ||
							sub_outputs[0].logical_type.precision != sublink_lt.precision))))
				{
					auto col_ref = std::make_unique<yaap::BoundColumnRefExpression>(
						sub_outputs[0].binding,
						"subquery",
						sub_outputs[0].name,
						sub_outputs[0].logical_type);
					auto coerced = CastOrAdoptType(std::move(col_ref), sublink_lt, type_registry_);
					auto coerce_proj = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
					coerce_proj->output_names.push_back(sub_outputs[0].name);
					coerce_proj->expressions.push_back(std::move(coerced));
					coerce_proj->children.push_back(std::move(plan));
					plan = std::move(coerce_proj);
				}
			}
			else if (sublink->subLinkType == ARRAY_SUBLINK)
			{
				if (sublink->testexpr != nullptr)
					throw yaap::UnsupportedQueryException("Unsupported ARRAY_SUBLINK with testexpr");
				auto sub_outputs = CollectProducedOutputs(plan.get(), shared_state_.get());
				if (sub_outputs.size() != 1 ||
					!sub_outputs[0].logical_type.IsValid() ||
					!sub_outputs[0].logical_type.IsPassThroughSafe())
				{
					throw yaap::UnsupportedQueryException(
						"Unsupported ARRAY_SUBLINK element expression type");
				}
				const Oid arr_oid = SafeExprType(pg_expr);
				const int32 arr_typmod = SafeExprTypmod(pg_expr);
				const Oid arr_coll = SafeExprCollation(pg_expr);
				const Oid elem_oid = InvokePgKernelCall([&]() { return get_element_type(arr_oid); });
				if (!OidIsValid(elem_oid) ||
					OidIsValid(InvokePgKernelCall([&]() { return get_element_type(elem_oid); })))
				{
					throw yaap::UnsupportedQueryException("Unsupported ARRAY_SUBLINK element type");
				}
				bool found_arr_agg = false;
				auto arr_agg_probe = yaap::core::AggregateRegistry::Instance().Resolve(
					"array_agg", {sub_outputs[0].logical_type}, false, sublink_lt, &found_arr_agg);
				if (!found_arr_agg || !arr_agg_probe.IsValid())
					throw yaap::UnsupportedQueryException("Failed to resolve array_agg for ARRAY_SUBLINK");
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
				subquery_expr->empty_array_const = std::move(empty_const);
			}
			subquery_expr->subquery_plan = std::move(plan);
		}
		if (sublink->testexpr != nullptr)
		{
			SublinkParamScope scope;
			if (subquery_expr->subquery_plan)
			{
				auto sub_outputs = CollectProducedOutputs(
					subquery_expr->subquery_plan.get(), shared_state_.get());
				scope.outputs.reserve(sub_outputs.size());
				subquery_expr->inner_output_bindings.reserve(sub_outputs.size());
				for (const auto &out : sub_outputs)
				{
					scope.outputs.push_back(SublinkParamOutput{
						out.binding, out.name, out.logical_type});
					subquery_expr->inner_output_bindings.push_back(out.binding);
				}
			}
			if (scope.outputs.empty())
				throw yaap::UnsupportedQueryException("SubLink testexpr missing subquery outputs");

			struct SublinkParamScopeGuard {
				std::vector<SublinkParamScope> &stack;
				SublinkParamScopeGuard(std::vector<SublinkParamScope> &s,
									   SublinkParamScope sc)
					: stack(s)
				{
					stack.push_back(std::move(sc));
				}
				~SublinkParamScopeGuard() { stack.pop_back(); }
			} param_guard(sublink_param_stack_, std::move(scope));

			auto testexpr = BindExpression(sublink->testexpr);
			if (!testexpr)
				throw yaap::UnsupportedQueryException("Failed to bind SubLink test expression");
			if (sublink->subLinkType == ROWCOMPARE_SUBLINK &&
				sublink_param_stack_.back().matched_outputs.size() !=
					sublink_param_stack_.back().outputs.size())
			{
				throw yaap::UnsupportedQueryException(
					"ROWCOMPARE_SUBLINK did not reference all subquery columns");
			}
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
		if (IsIndeterminateCollatableType(mm->minmaxtype, mm->inputcollid))
			throw yaap::UnsupportedQueryException("Unsupported indeterminate collation in MinMaxExpr");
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
			if (sublink_param_stack_.empty() ||
				param->paramid < 1 ||
				static_cast<size_t>(param->paramid) > sublink_param_stack_.back().outputs.size())
			{
				throw yaap::UnsupportedQueryException(
					"Invalid SubLink PARAM_SUBLINK column reference");
			}
			auto &scope = sublink_param_stack_.back();
			const size_t out_idx = static_cast<size_t>(param->paramid - 1);
			scope.matched_outputs.insert(out_idx);
			const auto &output = scope.outputs[out_idx];

			LogicalType plt = TypeBinder::BindType(
				static_cast<uint32_t>(param->paramtype),
				param->paramtypmod,
				static_cast<uint32_t>(param->paramcollid),
				type_registry_).logical_type;
			if (param->paramtypmod < VARHDRSZ &&
				(plt.id == LogicalTypeId::DECIMAL || plt.id == LogicalTypeId::VARNUMERIC) &&
				(output.logical_type.id == LogicalTypeId::DECIMAL ||
				 output.logical_type.id == LogicalTypeId::VARNUMERIC))
			{
				plt = output.logical_type;
			}
			const LogicalType rt = output.logical_type.IsValid() ? output.logical_type : plt;
			std::unique_ptr<yaap::Expression> col_ref =
				std::make_unique<yaap::BoundColumnRefExpression>(
					output.binding, "subquery", output.name, rt);
			if (plt.IsValid() &&
				plt.id != LogicalTypeId::UNTYPED_NULL &&
				rt.IsValid() &&
				(rt.id != plt.id ||
				 rt.StoragePhysicalType() != plt.StoragePhysicalType() ||
				 (rt.id == LogicalTypeId::DECIMAL &&
				  (rt.scale != plt.scale || rt.precision != plt.precision))))
			{
				col_ref = CastOrAdoptType(std::move(col_ref), plt, type_registry_);
			}
			return col_ref;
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
			int32_t eff_param_typmod = param->paramtypmod;
			const Oid base_param_type = InvokePgKernelCall([&]() {
				return getBaseTypeAndTypmod(param->paramtype, &eff_param_typmod);
			});
			if (pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT &&
				base_param_type == NUMERICOID && eff_param_typmod < VARHDRSZ)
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
