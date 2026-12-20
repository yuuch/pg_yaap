#include "optimizer/rewrite/constant_null_folding.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

bool
IsNonVolatileFunction(const BoundFunctionExpression *fn)
{
	if (!fn || !fn->bound_fn.IsValid())
		return true;
	return fn->bound_fn.properties.deterministic ||
		   (fn->bound_fn.properties.env_deps & core::kFuncEnvDepSessionGuc) != 0;
}

bool
MayTriggerProsupportOnConstArg(const BoundFunctionExpression *fn)
{
	if (!fn || !fn->bound_fn.IsValid() || !fn->bound_fn.properties.has_support_fn)
		return false;
	auto unwrap_const = [](const Expression *e) -> const BoundConstantExpression * {
		while (e && e->type == ExpressionType::BOUND_CAST)
		{
			const auto &cast = static_cast<const BoundCastExpression &>(*e);
			if (cast.bound_fn.IsNative() &&
				(cast.bound_fn.native_kernel_id == core::NativeKernelId::kCastReinterpret ||
				 (cast.bound_fn.native_kernel_id == core::NativeKernelId::kCastIntToInt &&
				  cast.child &&
				  cast.child->return_type.StoragePhysicalType() <=
					  cast.return_type.StoragePhysicalType())))
			{
				e = cast.child.get();
			}
			else
			{
				break;
			}
		}
		if (e && e->type == ExpressionType::BOUND_CONSTANT)
			return static_cast<const BoundConstantExpression *>(e);
		return nullptr;
	};
	for (const auto &ch : fn->children)
	{
		const auto *c = unwrap_const(ch.get());
		if (!c)
			continue;
		if (!c->IsNull() &&
			(c->return_type.IsIntegral() || c->return_type.id == core::LogicalTypeId::BOOLEAN))
		{
			return true;
		}
	}
	return false;
}

bool
IsPlanShortCircuitDiscardableExpr(const Expression *expr)
{
	if (!expr)
		return true;
	switch (expr->type)
	{
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_COLUMN_REF:
		case ExpressionType::BOUND_PARAM:
		case ExpressionType::BOUND_SQL_VALUE:
			return true;
		case ExpressionType::BOUND_CAST:
			return IsPlanShortCircuitDiscardableExpr(
				static_cast<const BoundCastExpression *>(expr)->child.get());
		case ExpressionType::BOUND_CONJUNCTION: {
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(expr)->children)
			{
				if (!IsPlanShortCircuitDiscardableExpr(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (!IsPlanShortCircuitDiscardableExpr(chk.when_expr.get()) ||
					!IsPlanShortCircuitDiscardableExpr(chk.then_expr.get()))
				{
					return false;
				}
			}
			return IsPlanShortCircuitDiscardableExpr(c->else_expr.get());
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (MayTriggerProsupportOnConstArg(fn) || !IsNonVolatileFunction(fn))
				return false;
			if (!IsPlanShortCircuitDiscardableExpr(fn->filter_expr.get()))
				return false;
			for (const auto &ch : fn->children)
			{
				if (!IsPlanShortCircuitDiscardableExpr(ch.get()))
					return false;
			}
			return true;
		}
		default:
			return false;
	}
}

bool
IsPlanTimeDiscardableExpr(const Expression *expr)
{
	if (!expr)
		return true;
	switch (expr->type)
	{
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_COLUMN_REF:
			return true;
		case ExpressionType::BOUND_CAST:
			return IsPlanTimeDiscardableExpr(
				static_cast<const BoundCastExpression *>(expr)->child.get());
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &ch : conj->children)
			{
				if (!IsPlanTimeDiscardableExpr(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (!IsPlanTimeDiscardableExpr(chk.when_expr.get()) ||
					!IsPlanTimeDiscardableExpr(chk.then_expr.get()))
				{
					return false;
				}
			}
			return IsPlanTimeDiscardableExpr(c->else_expr.get());
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->bound_fn.IsValid() &&
				(fn->bound_fn.properties.env_deps & core::kFuncEnvDepNoExecAcl) != 0)
			{
				return false;
			}
			if (MayTriggerProsupportOnConstArg(fn) || !IsNonVolatileFunction(fn))
				return false;
			if (!IsPlanTimeDiscardableExpr(fn->filter_expr.get()))
				return false;
			for (const auto &ch : fn->children)
			{
				if (!IsPlanTimeDiscardableExpr(ch.get()))
					return false;
			}
			return true;
		}
		default:
			return false;
	}
}

bool
IsPureFoldableExpr(const Expression *expr)
{
	if (!expr)
		return true;
	switch (expr->type)
	{
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_COLUMN_REF:
			return true;
		case ExpressionType::BOUND_CAST:
			return IsPureFoldableExpr(static_cast<const BoundCastExpression *>(expr)->child.get());
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &ch : conj->children)
			{
				if (!IsPureFoldableExpr(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (!IsPureFoldableExpr(chk.when_expr.get()) ||
					!IsPureFoldableExpr(chk.then_expr.get()))
				{
					return false;
				}
			}
			return IsPureFoldableExpr(c->else_expr.get());
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->winref != 0 || fn->filter_expr != nullptr)
				return false;
			if (fn->bound_fn.IsValid() &&
				(fn->bound_fn.properties.env_deps & core::kFuncEnvDepNoExecAcl) != 0)
			{
				return false;
			}
			if (MayTriggerProsupportOnConstArg(fn) || !IsNonVolatileFunction(fn))
				return false;
			for (const auto &ch : fn->children)
			{
				if (!IsPureFoldableExpr(ch.get()))
					return false;
			}
			return true;
		}
		default:
			return false;
	}
}

bool
IsBoolNotFunction(const BoundFunctionExpression *fn)
{
	if (!fn || fn->children.size() != 1 || fn->winref != 0 || fn->filter_expr != nullptr)
		return false;
	if (fn->bound_fn.IsValid() &&
		fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
		fn->bound_fn.native_kernel_id == core::NativeKernelId::kBoolNot)
	{
		return true;
	}
	return fn->function_name == "bool_not" || fn->function_name == "not";
}

bool
IsNonStrictFunctionName(const std::string &raw_name)
{
	std::string name = raw_name;
	std::transform(name.begin(), name.end(), name.begin(),
				   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	return name == "is_null" || name == "is_not_null" ||
		   name == "is_false" || name == "is_not_false" ||
		   name == "is_true" || name == "is_not_true" ||
		   name == "is_unknown" || name == "is_not_unknown" ||
		   name == "is_distinct" || name == "is_not_distinct" ||
		   name == "is_distinct_from" || name == "is_not_distinct_from" ||
		   name == "coalesce" || name == "nullif" ||
		   name == "greatest" || name == "least" ||
		   name == "concat" || name == "concat_ws" ||
		   name == "and" || name == "or" ||
		   name == "in" || name == "not_in" || name == "in_const_set" ||
		   name == "array_agg" || name == "string_agg";
}

bool
IsStrictComparisonName(const std::string &n)
{
	return n == "=" || n == "<>" || n == "!=" ||
		   n == "<" || n == "<=" || n == ">" || n == ">=";
}

bool
IsStrictFoldableFunction(const BoundFunctionExpression *fn)
{
	if (!fn || fn->winref != 0 || fn->filter_expr != nullptr)
		return false;
	if (IsNonStrictFunctionName(fn->function_name))
		return false;
	if (IsStrictComparisonName(fn->function_name))
		return IsNonVolatileFunction(fn) && !MayTriggerProsupportOnConstArg(fn);
	if (!fn->return_type.IsValid())
		return false;
	if (fn->bound_fn.IsValid())
	{
		if (!IsNonVolatileFunction(fn) ||
			!fn->bound_fn.properties.default_null_behavior ||
			MayTriggerProsupportOnConstArg(fn))
		{
			return false;
		}
		if (fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
			fn->bound_fn.native_kernel_id == core::NativeKernelId::kInConstSet)
		{
			return false;
		}
		return true;
	}
	const std::string &n = fn->function_name;
	return n == "+" || n == "-" || n == "*" || n == "/" || n == "%" ||
		   n == "||" || n == "unary_minus" || n == "unary_plus";
}

bool
CanAdoptFoldedReturnType(const core::LogicalType &src, const core::LogicalType &dst)
{
	if (!src.IsValid() || !dst.IsValid() ||
		src.StoragePhysicalType() != dst.StoragePhysicalType() ||
		src.TrimsTrailingSpaces() != dst.TrimsTrailingSpaces())
	{
		return false;
	}
	if (src == dst)
		return true;
	return src.id == core::LogicalTypeId::DECIMAL &&
		   dst.id == core::LogicalTypeId::DECIMAL &&
		   src.scale == dst.scale &&
		   src.collation_tag == dst.collation_tag;
}

std::unique_ptr<BoundConstantExpression>
MakeFoldedConst(core::Value v, bool runtime_derived = false, bool from_not_null_test = false)
{
	const ConstProvenance prov = from_not_null_test
		? ConstProvenance::NOT_NULL_DERIVED
		: (runtime_derived ? ConstProvenance::RUNTIME_DERIVED : ConstProvenance::LITERAL);
	return std::make_unique<BoundConstantExpression>(std::move(v), prov);
}

bool
IsRuntimeDerivedConst(const Expression *e) noexcept
{
	return e && e->type == ExpressionType::BOUND_CONSTANT &&
		   static_cast<const BoundConstantExpression *>(e)->IsRuntimeDerived();
}

bool
IsFromNotNullTestConst(const Expression *e) noexcept
{
	return e && e->type == ExpressionType::BOUND_CONSTANT &&
		   static_cast<const BoundConstantExpression *>(e)->IsFromNotNullTest();
}

void
MarkConstRuntimeDerived(Expression *e, bool runtime_derived) noexcept
{
	if (runtime_derived && e && e->type == ExpressionType::BOUND_CONSTANT)
		static_cast<BoundConstantExpression *>(e)->provenance = ConstProvenance::RUNTIME_DERIVED;
}

void
AdoptFoldedReturnType(std::unique_ptr<Expression> &e, const core::LogicalType &dst)
{
	if (!e || !dst.IsValid())
		return;
	e->return_type = dst;
	if (e->type == ExpressionType::BOUND_CONSTANT)
		static_cast<BoundConstantExpression *>(e.get())->val.SetType(dst);
}

bool
IsProvablySafeSingleSubplan(const LogicalOperator *op)
{
	if (!op)
		return false;
	if (op->type == LogicalOperatorType::LOGICAL_DUMMY)
		return true;
	if (op->type == LogicalOperatorType::LOGICAL_PROJECTION && op->children.size() == 1)
	{
		const auto *proj = static_cast<const LogicalProjection *>(op);
		for (const auto &e : proj->expressions)
		{
			if (!IsPureFoldableExpr(e.get()) || !IsGuaranteedNonThrowingOptimizerExpr(e.get()))
				return false;
		}
		return IsProvablySafeSingleSubplan(proj->children[0].get());
	}
	return false;
}

void
CollectSubplanTableIndices(const LogicalOperator *op, std::set<size_t> &out)
{
	if (!op)
		return;
	CollectOutputTables(op, out);
	for (const auto &ch : op->children)
		CollectSubplanTableIndices(ch.get(), out);
}

void
CollectUnsafeSingleJoinTables(const LogicalOperator *op, std::set<size_t> &out)
{
	if (!op)
		return;
	if ((op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		 op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		 op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
		op->children.size() >= 2)
	{
		const auto *j = static_cast<const LogicalComparisonJoin *>(op);
		if (j->join_type == JOIN_SINGLE && !IsProvablySafeSingleSubplan(j->children[1].get()))
			CollectSubplanTableIndices(j->children[1].get(), out);
	}
	for (const auto &ch : op->children)
		CollectUnsafeSingleJoinTables(ch.get(), out);
}

void FoldConstantNullExprImpl(std::unique_ptr<Expression> &expr,
							  bool in_filter_truth_context,
							  const std::set<size_t> &unsafe_single_tables);

void
FoldNotIntoExpr(std::unique_ptr<Expression> &out_expr,
				std::unique_ptr<Expression> child,
				bool in_filter_truth_context,
				const std::set<size_t> &unsafe_single_tables)
{
	if (!child)
		return;
	if (IsNullConstantExpr(child.get()))
	{
		out_expr = MakeFoldedConst(
			core::Value::Null(core::LogicalType::Boolean()),
			IsRuntimeDerivedConst(child.get()));
		return;
	}
	bool bval = false;
	if (TryGetBoolConstantValue(child.get(), bval))
	{
		out_expr = MakeFoldedConst(
			core::Value::Boolean(!bval),
			IsRuntimeDerivedConst(child.get()),
			IsFromNotNullTestConst(child.get()));
		return;
	}
	if (child->type == ExpressionType::BOUND_CONJUNCTION)
	{
		auto *inner_conj = static_cast<BoundConjunctionExpression *>(child.get());
		if (inner_conj->conjunction_kind == ConjunctionKind::NOT &&
			inner_conj->children.size() == 1)
		{
			out_expr = std::move(inner_conj->children[0]);
			return;
		}
		if ((inner_conj->conjunction_kind == ConjunctionKind::OR ||
			 inner_conj->conjunction_kind == ConjunctionKind::AND) &&
			!inner_conj->children.empty())
		{
			const ConjunctionKind flipped = (inner_conj->conjunction_kind == ConjunctionKind::OR)
				? ConjunctionKind::AND
				: ConjunctionKind::OR;
			auto rebuilt = std::make_unique<BoundConjunctionExpression>(flipped);
			rebuilt->children.reserve(inner_conj->children.size());
			for (auto &sub : inner_conj->children)
			{
				auto neg = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::NOT);
				neg->children.push_back(std::move(sub));
				rebuilt->children.push_back(std::move(neg));
			}
			out_expr = std::move(rebuilt);
			FoldConstantNullExprImpl(out_expr, in_filter_truth_context, unsafe_single_tables);
			return;
		}
	}
	else if (child->type == ExpressionType::BOUND_FUNCTION)
	{
		auto *inner_fn = static_cast<BoundFunctionExpression *>(child.get());
		if (IsBoolNotFunction(inner_fn))
		{
			out_expr = std::move(inner_fn->children[0]);
			return;
		}
	}
	if (out_expr && out_expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		auto *conj = static_cast<BoundConjunctionExpression *>(out_expr.get());
		conj->children.clear();
		conj->children.push_back(std::move(child));
	}
	else if (out_expr && out_expr->type == ExpressionType::BOUND_FUNCTION)
	{
		auto *fn = static_cast<BoundFunctionExpression *>(out_expr.get());
		fn->children.clear();
		fn->children.push_back(std::move(child));
	}
}

void
FoldConstantNullExprImpl(std::unique_ptr<Expression> &expr,
						 bool in_filter_truth_context,
						 const std::set<size_t> &unsafe_single_tables)
{
	if (!expr)
		return;
	auto finalize_truth_context = [&]() {
		if (in_filter_truth_context && IsNullConstantExpr(expr.get()))
		{
			const bool rd = IsRuntimeDerivedConst(expr.get());
			expr = MakeFoldedConst(core::Value::Boolean(false), rd);
		}
	};
	struct TruthContextGuard {
		decltype(finalize_truth_context) &fn;
		~TruthContextGuard() { fn(); }
	} truth_guard{finalize_truth_context};

	switch (expr->type)
	{
		case ExpressionType::BOUND_CAST: {
			auto *cast = static_cast<BoundCastExpression *>(expr.get());
			FoldConstantNullExprImpl(cast->child, /*in_filter_truth_context=*/false, unsafe_single_tables);
			if (IsNullConstantExpr(cast->child.get()) && cast->return_type.IsValid())
			{
				expr = MakeFoldedConst(
					core::Value::Null(cast->return_type),
					IsRuntimeDerivedConst(cast->child.get()));
			}
			return;
		}
		case ExpressionType::BOUND_CASE: {
			auto *c = static_cast<BoundCaseExpression *>(expr.get());
			for (auto &chk : c->case_checks)
			{
				FoldConstantNullExprImpl(chk.when_expr, /*in_filter_truth_context=*/false, unsafe_single_tables);
				FoldConstantNullExprImpl(chk.then_expr, /*in_filter_truth_context=*/false, unsafe_single_tables);
			}
			FoldConstantNullExprImpl(c->else_expr, /*in_filter_truth_context=*/false, unsafe_single_tables);
			std::vector<CaseCheck> kept_checks;
			kept_checks.reserve(c->case_checks.size());
			bool saw_runtime_when = false;
			for (size_t ci = 0; ci < c->case_checks.size(); ++ci)
			{
				auto &chk = c->case_checks[ci];
				if (IsNullConstantExpr(chk.when_expr.get()))
				{
					const bool rd = IsRuntimeDerivedConst(chk.when_expr.get());
					if (rd && ExprContainsNoExecAcl(chk.then_expr.get()))
					{
						kept_checks.push_back(std::move(chk));
						continue;
					}
					saw_runtime_when = saw_runtime_when || rd;
					continue;
				}
				bool bval = false;
				if (TryGetBoolConstantValue(chk.when_expr.get(), bval))
				{
					const bool rd = IsRuntimeDerivedConst(chk.when_expr.get());
					if (!bval)
					{
						if (rd && ExprContainsNoExecAcl(chk.then_expr.get()))
						{
							kept_checks.push_back(std::move(chk));
							continue;
						}
						saw_runtime_when = saw_runtime_when || rd;
						continue;
					}
					if (rd)
					{
						bool trailing_no_acl = ExprContainsNoExecAcl(c->else_expr.get());
						for (size_t tj = ci + 1; !trailing_no_acl && tj < c->case_checks.size(); ++tj)
						{
							trailing_no_acl =
								ExprContainsNoExecAcl(c->case_checks[tj].when_expr.get()) ||
								ExprContainsNoExecAcl(c->case_checks[tj].then_expr.get());
						}
						if (trailing_no_acl)
						{
							kept_checks.push_back(std::move(chk));
							continue;
						}
					}
					saw_runtime_when = saw_runtime_when || rd;
					MarkConstRuntimeDerived(chk.then_expr.get(), saw_runtime_when);
					c->else_expr = std::move(chk.then_expr);
					break;
				}
				kept_checks.push_back(std::move(chk));
			}
			if (!kept_checks.empty() && c->return_type.IsValid() &&
				(c->else_expr == nullptr || IsNullConstantExpr(c->else_expr.get())))
			{
				bool all_null_non_throwing = !ExprContainsNoExecAcl(c->else_expr.get());
				for (const auto &chk : kept_checks)
				{
					if (!all_null_non_throwing ||
						!IsNullConstantExpr(chk.then_expr.get()) ||
						!IsPureFoldableExpr(chk.when_expr.get()) ||
						!IsGuaranteedNonThrowingOptimizerExpr(chk.when_expr.get()) ||
						ExpressionReferencesAnyAllowedTable(chk.when_expr.get(), unsafe_single_tables))
					{
						all_null_non_throwing = false;
						break;
					}
				}
				if (all_null_non_throwing)
				{
					expr = MakeFoldedConst(core::Value::Null(c->return_type), /*runtime_derived=*/true);
					return;
				}
			}
			if (kept_checks.empty())
			{
				if (c->else_expr)
				{
					const bool rd = saw_runtime_when || IsRuntimeDerivedConst(c->else_expr.get());
					if (CanAdoptFoldedReturnType(c->else_expr->return_type, c->return_type))
					{
						auto folded = std::move(c->else_expr);
						AdoptFoldedReturnType(folded, c->return_type);
						MarkConstRuntimeDerived(folded.get(), rd);
						expr = std::move(folded);
						return;
					}
					if (IsNullConstantExpr(c->else_expr.get()) && c->return_type.IsValid())
					{
						expr = MakeFoldedConst(core::Value::Null(c->return_type), rd);
						return;
					}
					if (c->return_type.IsValid())
					{
						kept_checks.push_back(CaseCheck{
							std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)),
							MakeFoldedConst(core::Value::Null(c->return_type), rd)});
					}
				}
				else if (c->return_type.IsValid())
				{
					expr = MakeFoldedConst(core::Value::Null(c->return_type), saw_runtime_when);
					return;
				}
			}
			c->case_checks = std::move(kept_checks);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			auto *agg = static_cast<BoundAggregateExpression *>(expr.get());
			for (auto &ch : agg->children)
				FoldConstantNullExprImpl(ch, /*in_filter_truth_context=*/false, unsafe_single_tables);
			FoldConstantNullExprImpl(agg->filter_expr, /*in_filter_truth_context=*/true, unsafe_single_tables);
			return;
		}
		case ExpressionType::BOUND_FUNCTION: {
			auto *fn = static_cast<BoundFunctionExpression *>(expr.get());
			if (fn->winref != 0 || fn->filter_expr != nullptr)
				return;
			for (auto &ch : fn->children)
				FoldConstantNullExprImpl(ch, /*in_filter_truth_context=*/false, unsafe_single_tables);
			const bool is_coalesce =
				(fn->function_name == "coalesce") ||
				(fn->bound_fn.IsValid() &&
				 fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
				 fn->bound_fn.native_kernel_id == core::NativeKernelId::kCoalesce);
			if (is_coalesce)
			{
				std::vector<std::unique_ptr<Expression>> kept;
				kept.reserve(fn->children.size());
				bool dropped_runtime_null = false;
				for (auto &ch : fn->children)
				{
					if (IsNullConstantExpr(ch.get()))
					{
						dropped_runtime_null =
							dropped_runtime_null || IsRuntimeDerivedConst(ch.get());
						continue;
					}
					const bool is_non_null_const =
						ch && ch->type == ExpressionType::BOUND_CONSTANT &&
						!IsRuntimeDerivedConst(ch.get());
					kept.push_back(std::move(ch));
					if (is_non_null_const)
						break;
				}
				if (kept.empty())
				{
					if (fn->return_type.IsValid())
						expr = MakeFoldedConst(core::Value::Null(fn->return_type), dropped_runtime_null);
					return;
				}
				if (kept.size() == 1 && kept[0] &&
					CanAdoptFoldedReturnType(kept[0]->return_type, fn->return_type))
				{
					auto folded = std::move(kept[0]);
					AdoptFoldedReturnType(folded, fn->return_type);
					MarkConstRuntimeDerived(folded.get(), dropped_runtime_null);
					expr = std::move(folded);
					return;
				}
				const bool shrunk = (kept.size() != fn->children.size());
				fn->children = std::move(kept);
				if (shrunk && !fn->bound_fn.signature.arg_types.empty())
				{
					fn->bound_fn.signature.arg_types.clear();
					fn->bound_fn.signature.arg_types.reserve(fn->children.size());
					for (const auto &ch : fn->children)
					{
						fn->bound_fn.signature.arg_types.push_back(
							ch ? ch->return_type : core::LogicalType::Invalid());
					}
				}
				return;
			}
			if (fn->children.size() == 1 && fn->children[0])
			{
				if (IsBoolNotFunction(fn))
				{
					auto child = std::move(fn->children[0]);
					FoldNotIntoExpr(expr, std::move(child), in_filter_truth_context, unsafe_single_tables);
					return;
				}
				if (fn->children[0]->type == ExpressionType::BOUND_CONSTANT)
				{
					const auto *c =
						static_cast<const BoundConstantExpression *>(fn->children[0].get());
					{
						const bool rd = c->IsRuntimeDerived();
						if (fn->function_name == "is_null" || fn->function_name == "is_unknown")
						{
							expr = MakeFoldedConst(core::Value::Boolean(c->IsNull()), rd);
							return;
						}
						if (fn->function_name == "is_not_null" ||
							fn->function_name == "is_not_unknown")
						{
							expr = MakeFoldedConst(core::Value::Boolean(!c->IsNull()), rd);
							return;
						}
						if (fn->function_name == "is_false" || fn->function_name == "is_not_false")
						{
							const bool invert = (fn->function_name == "is_not_false");
							if (c->IsNull())
							{
								expr = MakeFoldedConst(core::Value::Boolean(invert), rd);
								return;
							}
							bool bval = false;
							if (TryGetBoolConstantValue(c, bval))
							{
								expr = MakeFoldedConst(
									core::Value::Boolean(invert ? bval : !bval), rd);
								return;
							}
						}
						if (fn->function_name == "is_true" || fn->function_name == "is_not_true")
						{
							const bool invert = (fn->function_name == "is_not_true");
							if (c->IsNull())
							{
								expr = MakeFoldedConst(core::Value::Boolean(invert), rd);
								return;
							}
							bool bval = false;
							if (TryGetBoolConstantValue(c, bval))
							{
								expr = MakeFoldedConst(
									core::Value::Boolean(invert ? !bval : bval), rd);
								return;
							}
						}
					}
				}
			}
			if (IsStrictComparisonName(fn->function_name) &&
				fn->return_type.id == core::LogicalTypeId::BOOLEAN &&
				fn->children.size() == 2 &&
				fn->children[0] && fn->children[1] &&
				fn->children[0]->type == ExpressionType::BOUND_CONSTANT &&
				fn->children[1]->type == ExpressionType::BOUND_CONSTANT &&
				(!fn->bound_fn.IsValid() ||
				 fn->bound_fn.provider == core::FunctionProviderKind::NATIVE) &&
				IsNonVolatileFunction(fn) &&
				!(fn->bound_fn.IsValid() &&
				  (fn->bound_fn.properties.env_deps & core::kFuncEnvDepNoExecAcl) != 0))
			{
				const auto *c0 = static_cast<const BoundConstantExpression *>(fn->children[0].get());
				const auto *c1 = static_cast<const BoundConstantExpression *>(fn->children[1].get());
				bool b0 = false, b1 = false;
				if (!c0->IsNull() && !c1->IsNull() &&
					c0->return_type.id == core::LogicalTypeId::BOOLEAN &&
					c1->return_type.id == core::LogicalTypeId::BOOLEAN &&
					TryGetBoolConstantValue(c0, b0) &&
					TryGetBoolConstantValue(c1, b1))
				{
					bool cmp_res = false;
					if (fn->function_name == "=") cmp_res = (b0 == b1);
					else if (fn->function_name == "<>" || fn->function_name == "!=") cmp_res = (b0 != b1);
					else if (fn->function_name == "<") cmp_res = (!b0 && b1);
					else if (fn->function_name == "<=") cmp_res = (!b0 || b1);
					else if (fn->function_name == ">") cmp_res = (b0 && !b1);
					else cmp_res = (b0 || !b1);
					expr = MakeFoldedConst(
						core::Value::Boolean(cmp_res),
						c0->IsRuntimeDerived() || c1->IsRuntimeDerived());
					return;
				}
			}
			if (fn->function_name == "=" &&
				fn->return_type.id == core::LogicalTypeId::BOOLEAN &&
				fn->children.size() == 2 &&
				fn->children[0] && fn->children[1] &&
				fn->children[0]->type == ExpressionType::BOUND_CONSTANT &&
				fn->children[1]->type == ExpressionType::BOUND_CONSTANT &&
				(!fn->bound_fn.IsValid() ||
				 fn->bound_fn.provider == core::FunctionProviderKind::NATIVE) &&
				IsNonVolatileFunction(fn) &&
				!(fn->bound_fn.IsValid() &&
				  (fn->bound_fn.properties.env_deps & core::kFuncEnvDepNoExecAcl) != 0))
			{
				const auto *c0 = static_cast<const BoundConstantExpression *>(fn->children[0].get());
				const auto *c1 = static_cast<const BoundConstantExpression *>(fn->children[1].get());
				auto is_param_or_nan = [](const BoundConstantExpression *c) noexcept -> bool {
					return c->IsNull() || IsNanConstant(c);
				};
				auto is_reflexive_native_scalar_type = [](const core::LogicalType &t) noexcept -> bool {
					switch (t.id)
					{
						case core::LogicalTypeId::BOOLEAN:
						case core::LogicalTypeId::TINYINT:
						case core::LogicalTypeId::SMALLINT:
						case core::LogicalTypeId::INTEGER:
						case core::LogicalTypeId::BIGINT:
						case core::LogicalTypeId::HUGEINT:
						case core::LogicalTypeId::UINTEGER:
						case core::LogicalTypeId::REAL:
						case core::LogicalTypeId::DOUBLE:
						case core::LogicalTypeId::DECIMAL:
						case core::LogicalTypeId::DATE:
						case core::LogicalTypeId::TIME:
						case core::LogicalTypeId::TIMESTAMP:
						case core::LogicalTypeId::TIMESTAMPTZ:
						case core::LogicalTypeId::TIMETZ:
						case core::LogicalTypeId::INTERVAL:
						case core::LogicalTypeId::UUID:
						case core::LogicalTypeId::VARBINARY:
							return true;
						case core::LogicalTypeId::VARCHAR:
						case core::LogicalTypeId::BPCHAR:
							return t.SupportsByteHashEq();
						default:
							return false;
					}
				};
				if (!is_param_or_nan(c0) && !is_param_or_nan(c1) &&
					is_reflexive_native_scalar_type(c0->return_type) &&
					c0->return_type.ExactEquals(c1->return_type) &&
					c0->Text() == c1->Text())
				{
					expr = MakeFoldedConst(
						core::Value::Boolean(true),
						c0->IsRuntimeDerived() || c1->IsRuntimeDerived());
					return;
				}
			}
			if (IsStrictFoldableFunction(fn))
			{
				const bool fn_has_no_exec_acl =
					fn->bound_fn.IsValid() &&
					(fn->bound_fn.properties.env_deps & core::kFuncEnvDepNoExecAcl) != 0;
				const bool is_nullif_eq =
					fn->bound_fn.IsValid() &&
					(fn->bound_fn.properties.env_deps & core::kFuncEnvDepNullIfEq) != 0;
				bool has_plan_null_arg = false;
				bool has_runtime_null_arg = false;
				bool all_non_throwing = true;
				bool all_plan_discardable = true;
				for (const auto &ch : fn->children)
				{
					if (IsNullConstantExpr(ch.get()))
					{
						if (IsRuntimeDerivedConst(ch.get()))
							has_runtime_null_arg = true;
						else
							has_plan_null_arg = true;
					}
					if (!IsGuaranteedNonThrowingOptimizerExpr(ch.get()) ||
						ExpressionReferencesAnyAllowedTable(ch.get(), unsafe_single_tables))
					{
						all_non_throwing = false;
					}
					if (!IsPlanTimeDiscardableExpr(ch.get()))
						all_plan_discardable = false;
				}
				const bool can_strict_fold =
					!fn_has_no_exec_acl &&
					(has_plan_null_arg
						 ? (is_nullif_eq ? (IsPureFoldableExpr(fn) && all_non_throwing)
										 : all_plan_discardable)
						 : (has_runtime_null_arg &&
							IsPureFoldableExpr(fn) &&
							all_non_throwing));
				if (can_strict_fold)
				{
					const core::LogicalType null_type = fn->return_type.IsValid()
						? fn->return_type
						: core::LogicalType::Boolean();
					expr = MakeFoldedConst(core::Value::Null(null_type), !has_plan_null_arg);
					return;
				}
			}
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			auto *conj = static_cast<BoundConjunctionExpression *>(expr.get());
			if (conj->conjunction_kind == ConjunctionKind::NOT)
			{
				for (auto &ch : conj->children)
					FoldConstantNullExprImpl(ch, /*in_filter_truth_context=*/false, unsafe_single_tables);
				if (conj->children.size() == 1)
				{
					auto child = std::move(conj->children[0]);
					FoldNotIntoExpr(expr, std::move(child), in_filter_truth_context, unsafe_single_tables);
				}
				return;
			}
			for (auto &ch : conj->children)
				FoldConstantNullExprImpl(ch, in_filter_truth_context, unsafe_single_tables);
			const bool is_and = (conj->conjunction_kind == ConjunctionKind::AND);
			const bool short_circuit_val = !is_and;
			const bool identity_val = is_and;
			std::vector<std::unique_ptr<Expression>> flattened;
			flattened.reserve(conj->children.size());
			for (auto &ch : conj->children)
			{
				if (ch && ch->type == ExpressionType::BOUND_CONJUNCTION &&
					static_cast<BoundConjunctionExpression *>(ch.get())->conjunction_kind ==
						conj->conjunction_kind)
				{
					auto *sub = static_cast<BoundConjunctionExpression *>(ch.get());
					for (auto &gch : sub->children)
						flattened.push_back(std::move(gch));
				}
				else
				{
					flattened.push_back(std::move(ch));
				}
			}
			bool saw_plan_short_circuit = false;
			bool saw_pure_literal_plan_short_circuit = false;
			bool saw_not_null_plan_short_circuit = false;
			bool saw_runtime_short_circuit = false;
			bool all_plan_short_circuit_ok = true;
			bool any_no_exec_acl = false;
			bool all_pure = true;
			bool all_non_throwing = true;
			for (const auto &ch : flattened)
			{
				bool bval = false;
				if (TryGetBoolConstantValue(ch.get(), bval) && bval == short_circuit_val)
				{
					if (!IsRuntimeDerivedConst(ch.get()))
					{
						saw_plan_short_circuit = true;
						saw_pure_literal_plan_short_circuit = true;
					}
					else if (IsFromNotNullTestConst(ch.get()))
					{
						saw_plan_short_circuit = true;
						saw_not_null_plan_short_circuit = true;
					}
					else
					{
						saw_runtime_short_circuit = true;
					}
				}
				if (!IsPlanShortCircuitDiscardableExpr(ch.get()))
					all_plan_short_circuit_ok = false;
				if (ExprContainsNoExecAcl(ch.get()))
					any_no_exec_acl = true;
				if (!IsPureFoldableExpr(ch.get()))
					all_pure = false;
				if (!IsGuaranteedNonThrowingOptimizerExpr(ch.get()) && !IsNullConstantExpr(ch.get()))
					all_non_throwing = false;
				if (ExpressionReferencesAnyAllowedTable(ch.get(), unsafe_single_tables))
					all_non_throwing = false;
			}
			const bool can_discard_no_acl =
				!any_no_exec_acl || (in_filter_truth_context && saw_not_null_plan_short_circuit);
			if (saw_plan_short_circuit && all_plan_short_circuit_ok && can_discard_no_acl)
			{
				const bool only_not_null = !saw_pure_literal_plan_short_circuit;
				expr = MakeFoldedConst(
					core::Value::Boolean(short_circuit_val), only_not_null, only_not_null);
				return;
			}
			if (saw_runtime_short_circuit && all_pure && all_non_throwing)
			{
				expr = MakeFoldedConst(core::Value::Boolean(short_circuit_val), true);
				return;
			}
			/* In top-level filter truth context, PostgreSQL canonicalize_qual(is_check=false)
			 * turns plan-time NULL into plan-time FALSE unconditionally (short-circuiting AND),
			 * whereas runtime-derived NULL (EEOP_BOOL_AND_STEP) still evaluates siblings. */
			if (in_filter_truth_context)
			{
				for (auto &ch : flattened)
				{
					if (IsNullConstantExpr(ch.get()))
					{
						const bool rd = IsRuntimeDerivedConst(ch.get());
						if (!rd)
						{
							ch = MakeFoldedConst(core::Value::Boolean(false), false);
							if (is_and)
							{
								saw_plan_short_circuit = true;
								saw_pure_literal_plan_short_circuit = true;
							}
						}
						else if (!is_and || (all_pure && all_non_throwing))
						{
							ch = MakeFoldedConst(core::Value::Boolean(false), true);
							if (is_and)
								saw_runtime_short_circuit = true;
						}
					}
				}
				const bool can_discard_no_acl_after_null =
					!any_no_exec_acl || saw_not_null_plan_short_circuit;
				if (saw_plan_short_circuit && all_plan_short_circuit_ok &&
					can_discard_no_acl_after_null)
				{
					const bool only_not_null = !saw_pure_literal_plan_short_circuit;
					expr = MakeFoldedConst(
						core::Value::Boolean(short_circuit_val), only_not_null, only_not_null);
					return;
				}
				if (saw_runtime_short_circuit && all_pure && all_non_throwing)
				{
					expr = MakeFoldedConst(core::Value::Boolean(short_circuit_val), true);
					return;
				}
			}
			std::vector<std::unique_ptr<Expression>> kept;
			kept.reserve(flattened.size());
			bool kept_null = false;
			bool stripped_runtime_identity = false;
			for (auto &ch : flattened)
			{
				bool bval = false;
				if (TryGetBoolConstantValue(ch.get(), bval) && bval == identity_val)
				{
					stripped_runtime_identity =
						stripped_runtime_identity || IsRuntimeDerivedConst(ch.get());
					continue;
				}
				if (IsNullConstantExpr(ch.get()))
				{
					if (kept_null)
						continue;
					kept_null = true;
				}
				kept.push_back(std::move(ch));
			}
			if (kept.empty())
			{
				expr = MakeFoldedConst(core::Value::Boolean(identity_val), stripped_runtime_identity);
				return;
			}
			if (kept.size() == 1)
			{
				MarkConstRuntimeDerived(kept[0].get(), stripped_runtime_identity);
				expr = std::move(kept[0]);
				return;
			}
			conj->children = std::move(kept);
			return;
		}
		default:
			return;
	}
}

void
FoldConstantNullExpressionsInSubtree(LogicalOperator *op,
									 const std::set<size_t> &unsafe_single_tables)
{
	if (!op)
		return;
	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_FILTER:
			for (auto &e : static_cast<LogicalFilter *>(op)->expressions)
				FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/true, unsafe_single_tables);
			break;
		case LogicalOperatorType::LOGICAL_GET:
			for (auto &e : static_cast<LogicalGet *>(op)->filters)
				FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/true, unsafe_single_tables);
			break;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			for (auto &e : static_cast<LogicalProjection *>(op)->expressions)
				FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, unsafe_single_tables);
			break;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			auto *j = static_cast<LogicalComparisonJoin *>(op);
			if (j->join_type == JOIN_INNER && !j->null_aware_mark)
			{
				for (auto &e : j->conditions)
					FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/true, unsafe_single_tables);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			auto *agg = static_cast<LogicalAggregate *>(op);
			for (auto &e : agg->groups)
				FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, unsafe_single_tables);
			for (auto &e : agg->expressions)
				FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, unsafe_single_tables);
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER:
			for (auto &node : static_cast<LogicalOrder *>(op)->orders)
				FoldConstantNullExprImpl(node.expression, /*in_filter_truth_context=*/false, unsafe_single_tables);
			break;
		case LogicalOperatorType::LOGICAL_WINDOW: {
			auto *win = static_cast<LogicalWindow *>(op);
			for (auto &e : win->partitions)
				FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, unsafe_single_tables);
			for (auto &node : win->orders)
				FoldConstantNullExprImpl(node.expression, /*in_filter_truth_context=*/false, unsafe_single_tables);
			for (auto &wexpr : win->window_exprs)
			{
				for (auto &arg : wexpr.args)
					FoldConstantNullExprImpl(arg, /*in_filter_truth_context=*/false, unsafe_single_tables);
				FoldConstantNullExprImpl(wexpr.filter_expr, /*in_filter_truth_context=*/true, unsafe_single_tables);
			}
			break;
		}
		default:
			break;
	}
	for (auto &ch : op->children)
		FoldConstantNullExpressionsInSubtree(ch.get(), unsafe_single_tables);
}

bool
IsAlwaysNullSafeWindowExpr(const LogicalWindow &win, const WindowExprNode &we) noexcept
{
	if (win.rank_limit != 0 || !we.return_type.IsValid() || WindowClausesMayThrow(win))
		return false;
	const bool has_range_offset =
		(we.frame_mode == WindowFrameMode::RANGE) &&
		(we.frame_start == WindowFrameBound::OFFSET_PRECEDING ||
		 we.frame_start == WindowFrameBound::OFFSET_FOLLOWING ||
		 we.frame_end == WindowFrameBound::OFFSET_PRECEDING ||
		 we.frame_end == WindowFrameBound::OFFSET_FOLLOWING);
	if (has_range_offset || we.start_offset < 0 || we.end_offset < 0)
		return false;
	if (!IsGuaranteedNonThrowingOptimizerExpr(we.filter_expr.get()))
		return false;
	if (we.args.empty() || !IsNullConstantExpr(we.args[0].get()))
		return false;
	switch (we.kind)
	{
		case WindowFunctionKind::MIN:
		case WindowFunctionKind::MAX:
		case WindowFunctionKind::SUM:
		case WindowFunctionKind::AVG:
		case WindowFunctionKind::FIRST_VALUE:
		case WindowFunctionKind::LAST_VALUE:
			return we.args.size() == 1;
		case WindowFunctionKind::LAG:
		case WindowFunctionKind::LEAD:
			if (we.args.size() >= 2 &&
				!IsNullConstantExpr(we.args[1].get()) &&
				!IsGuaranteedNonThrowingOptimizerExpr(we.args[1].get()))
			{
				return false;
			}
			if (we.args.size() >= 3 && !IsNullConstantExpr(we.args[2].get()))
				return false;
			return we.args.size() <= 3;
		default:
			return false;
	}
}

void
CollectNullConstantWindowOutputs(
	const LogicalOperator *op,
	const std::set<size_t> &unsafe_single_tables,
	std::map<std::pair<size_t, size_t>, core::LogicalType> &out)
{
	if (!op)
		return;
	if (op->type == LogicalOperatorType::LOGICAL_WINDOW)
	{
		const auto *win = static_cast<const LogicalWindow *>(op);
		if (unsafe_single_tables.count(win->table_index.index) == 0 &&
			win->rank_limit == 0 &&
			!WindowClausesMayThrow(*win))
		{
			for (size_t idx = 0; idx < win->window_exprs.size(); ++idx)
			{
				if (IsAlwaysNullSafeWindowExpr(*win, win->window_exprs[idx]))
				{
					out[{win->table_index.index, idx}] = win->window_exprs[idx].return_type;
				}
			}
		}
	}
	for (const auto &ch : op->children)
		CollectNullConstantWindowOutputs(ch.get(), unsafe_single_tables, out);
}

bool
ReplaceWindowColumnRefsInExpr(
	std::unique_ptr<Expression> &expr,
	const std::map<std::pair<size_t, size_t>, core::LogicalType> &null_win_outputs)
{
	if (!expr)
		return false;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *cr = static_cast<const BoundColumnRefExpression *>(expr.get());
			auto it = null_win_outputs.find(
				{cr->binding.table_index.index, cr->binding.column_index.index});
			if (it != null_win_outputs.end())
			{
				const core::LogicalType lt =
					cr->return_type.IsValid() ? cr->return_type : it->second;
				expr = MakeFoldedConst(core::Value::Null(lt), /*runtime_derived=*/true);
				return true;
			}
			return false;
		}
		case ExpressionType::BOUND_CAST:
			return ReplaceWindowColumnRefsInExpr(
				static_cast<BoundCastExpression *>(expr.get())->child, null_win_outputs);
		case ExpressionType::BOUND_CONJUNCTION: {
			bool changed = false;
			for (auto &ch : static_cast<BoundConjunctionExpression *>(expr.get())->children)
				changed |= ReplaceWindowColumnRefsInExpr(ch, null_win_outputs);
			return changed;
		}
		case ExpressionType::BOUND_CASE: {
			auto *c = static_cast<BoundCaseExpression *>(expr.get());
			bool changed = false;
			for (auto &chk : c->case_checks)
			{
				changed |= ReplaceWindowColumnRefsInExpr(chk.when_expr, null_win_outputs);
				changed |= ReplaceWindowColumnRefsInExpr(chk.then_expr, null_win_outputs);
			}
			changed |= ReplaceWindowColumnRefsInExpr(c->else_expr, null_win_outputs);
			return changed;
		}
		case ExpressionType::BOUND_FUNCTION: {
			auto *fn = static_cast<BoundFunctionExpression *>(expr.get());
			bool changed = false;
			for (auto &ch : fn->children)
				changed |= ReplaceWindowColumnRefsInExpr(ch, null_win_outputs);
			changed |= ReplaceWindowColumnRefsInExpr(fn->filter_expr, null_win_outputs);
			return changed;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			auto *agg = static_cast<BoundAggregateExpression *>(expr.get());
			bool changed = false;
			for (auto &ch : agg->children)
				changed |= ReplaceWindowColumnRefsInExpr(ch, null_win_outputs);
			changed |= ReplaceWindowColumnRefsInExpr(agg->filter_expr, null_win_outputs);
			for (auto &ok : agg->order_by)
				changed |= ReplaceWindowColumnRefsInExpr(ok.expr, null_win_outputs);
			for (auto &da : agg->direct_args)
				changed |= ReplaceWindowColumnRefsInExpr(da, null_win_outputs);
			return changed;
		}
		default:
			return false;
	}
}

bool
ReplaceWindowColumnRefsInSubtree(
	LogicalOperator *op,
	const std::map<std::pair<size_t, size_t>, core::LogicalType> &null_win_outputs)
{
	if (!op)
		return false;
	bool changed = false;
	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_FILTER:
			for (auto &e : static_cast<LogicalFilter *>(op)->expressions)
				changed |= ReplaceWindowColumnRefsInExpr(e, null_win_outputs);
			break;
		case LogicalOperatorType::LOGICAL_GET:
			for (auto &e : static_cast<LogicalGet *>(op)->filters)
				changed |= ReplaceWindowColumnRefsInExpr(e, null_win_outputs);
			break;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			for (auto &e : static_cast<LogicalProjection *>(op)->expressions)
				changed |= ReplaceWindowColumnRefsInExpr(e, null_win_outputs);
			break;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN:
			for (auto &e : static_cast<LogicalComparisonJoin *>(op)->conditions)
				changed |= ReplaceWindowColumnRefsInExpr(e, null_win_outputs);
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			auto *agg = static_cast<LogicalAggregate *>(op);
			for (auto &e : agg->groups)
				changed |= ReplaceWindowColumnRefsInExpr(e, null_win_outputs);
			for (auto &e : agg->expressions)
				changed |= ReplaceWindowColumnRefsInExpr(e, null_win_outputs);
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER:
			for (auto &node : static_cast<LogicalOrder *>(op)->orders)
				changed |= ReplaceWindowColumnRefsInExpr(node.expression, null_win_outputs);
			break;
		case LogicalOperatorType::LOGICAL_DISTINCT:
			for (auto &e : static_cast<LogicalDistinct *>(op)->expressions)
				changed |= ReplaceWindowColumnRefsInExpr(e, null_win_outputs);
			break;
		case LogicalOperatorType::LOGICAL_WINDOW: {
			auto *win = static_cast<LogicalWindow *>(op);
			for (auto &e : win->partitions)
				changed |= ReplaceWindowColumnRefsInExpr(e, null_win_outputs);
			for (auto &node : win->orders)
				changed |= ReplaceWindowColumnRefsInExpr(node.expression, null_win_outputs);
			for (auto &wexpr : win->window_exprs)
			{
				for (auto &arg : wexpr.args)
					changed |= ReplaceWindowColumnRefsInExpr(arg, null_win_outputs);
				changed |= ReplaceWindowColumnRefsInExpr(wexpr.filter_expr, null_win_outputs);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			auto *lim = static_cast<LogicalLimit *>(op);
			changed |= ReplaceWindowColumnRefsInExpr(lim->limit_count, null_win_outputs);
			changed |= ReplaceWindowColumnRefsInExpr(lim->limit_offset, null_win_outputs);
			break;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			changed |= ReplaceWindowColumnRefsInExpr(
				static_cast<LogicalExpandRows *>(op)->repeat_count, null_win_outputs);
			break;
		default:
			break;
	}
	for (auto &ch : op->children)
		changed |= ReplaceWindowColumnRefsInSubtree(ch.get(), null_win_outputs);
	return changed;
}

}  // namespace

void
FoldConstantNullExpr(std::unique_ptr<Expression> &expr, bool in_filter_truth_context)
{
	static const std::set<size_t> kEmptyTables;
	FoldConstantNullExprImpl(expr, in_filter_truth_context, kEmptyTables);
}

void
FoldConstantNullExpressionsInPlan(LogicalOperator *op)
{
	if (!op)
		return;
	std::set<size_t> unsafe_single_tables;
	CollectUnsafeSingleJoinTables(op, unsafe_single_tables);
	FoldConstantNullExpressionsInSubtree(op, unsafe_single_tables);
	std::map<std::pair<size_t, size_t>, core::LogicalType> null_win_outputs;
	CollectNullConstantWindowOutputs(op, unsafe_single_tables, null_win_outputs);
	if (!null_win_outputs.empty() && ReplaceWindowColumnRefsInSubtree(op, null_win_outputs))
		FoldConstantNullExpressionsInSubtree(op, unsafe_single_tables);
}

void
PruneConstantOrderKeysInPlan(std::unique_ptr<LogicalOperator> &plan, bool under_limit_with_ties)
{
	if (!plan)
		return;

	auto is_pure_constant_order_expr = [](const Expression *e) -> bool {
		return e != nullptr && e->type == ExpressionType::BOUND_CONSTANT;
	};

	auto try_extract_static_limit_count = [](const Expression *e,
											 bool &out_unbounded,
											 int64_t &out_count) -> bool {
		out_unbounded = false;
		out_count = 0;
		if (!e)
		{
			out_unbounded = true;
			return true;
		}
		while (e && e->type == ExpressionType::BOUND_CAST)
		{
			const auto &cast = static_cast<const BoundCastExpression &>(*e);
			if (cast.bound_fn.IsNative() &&
				(cast.bound_fn.native_kernel_id == core::NativeKernelId::kCastReinterpret ||
				 (cast.bound_fn.native_kernel_id == core::NativeKernelId::kCastIntToInt &&
				  cast.child &&
				  cast.child->return_type.IsIntegral() &&
				  cast.return_type.IsIntegral() &&
				  cast.child->return_type.StoragePhysicalType() <=
					  cast.return_type.StoragePhysicalType())))
			{
				e = cast.child.get();
			}
			else
			{
				break;
			}
		}
		if (!e || e->type != ExpressionType::BOUND_CONSTANT)
			return false;
		const auto *c = static_cast<const BoundConstantExpression *>(e);
		if (c->IsNull())
		{
			out_unbounded = true;
			return true;
		}
		if (!c->return_type.IsIntegral() || !c->val.HasInt64())
			return false;
		out_count = c->val.GetInt64();
		return true;
	};

	if (plan->type == LogicalOperatorType::LOGICAL_LIMIT)
	{
		auto *lim = static_cast<LogicalLimit *>(plan.get());
		if (!lim->children.empty())
			PruneConstantOrderKeysInPlan(lim->children[0], lim->limit_with_ties);
		for (size_t i = 1; i < lim->children.size(); ++i)
			PruneConstantOrderKeysInPlan(lim->children[i], false);
		if (lim->limit_with_ties && !lim->children.empty() && lim->children[0] != nullptr)
		{
			std::unique_ptr<LogicalOperator> *ord_slot = &lim->children[0];
			while (*ord_slot &&
				   (*ord_slot)->type == LogicalOperatorType::LOGICAL_PROJECTION &&
				   (*ord_slot)->children.size() == 1 &&
				   (*ord_slot)->children[0] != nullptr)
			{
				ord_slot = &(*ord_slot)->children[0];
			}
			if (*ord_slot &&
				(*ord_slot)->type == LogicalOperatorType::LOGICAL_ORDER &&
				(*ord_slot)->children.size() == 1 &&
				(*ord_slot)->children[0] != nullptr)
			{
				auto *ord = static_cast<LogicalOrder *>(ord_slot->get());
				bool all_pure_const = true;
				for (const auto &node : ord->orders)
				{
					if (!is_pure_constant_order_expr(node.expression.get()))
					{
						all_pure_const = false;
						break;
					}
				}
				bool unbounded = false;
				int64_t cnt = 0;
				if (all_pure_const &&
					try_extract_static_limit_count(lim->limit_count.get(), unbounded, cnt) &&
					(unbounded || cnt >= 0))
				{
					if (unbounded || cnt > 0)
						lim->limit_count.reset();
					lim->limit_with_ties = false;
					*ord_slot = std::move(ord->children[0]);
					if (!lim->limit_count && !lim->limit_offset && lim->children.size() == 1)
						plan = std::move(lim->children[0]);
				}
			}
		}
		return;
	}
	else if (plan->type == LogicalOperatorType::LOGICAL_PROJECTION)
	{
		if (!plan->children.empty())
			PruneConstantOrderKeysInPlan(plan->children[0], under_limit_with_ties);
		for (size_t i = 1; i < plan->children.size(); ++i)
			PruneConstantOrderKeysInPlan(plan->children[i], false);
	}
	else
	{
		for (auto &ch : plan->children)
			PruneConstantOrderKeysInPlan(ch, false);
	}

	if (plan->type == LogicalOperatorType::LOGICAL_ORDER)
	{
		auto *ord = static_cast<LogicalOrder *>(plan.get());
		bool any_const = false;
		for (const auto &node : ord->orders)
		{
			if (is_pure_constant_order_expr(node.expression.get()))
			{
				any_const = true;
				break;
			}
		}
		if (!any_const)
		{
			if (ord->orders.empty() && !under_limit_with_ties &&
				ord->children.size() == 1 && ord->children[0] != nullptr)
			{
				plan = std::move(ord->children[0]);
			}
			return;
		}
		std::vector<OrderByNode> kept;
		kept.reserve(ord->orders.size());
		for (auto &node : ord->orders)
		{
			if (!is_pure_constant_order_expr(node.expression.get()))
				kept.push_back(std::move(node));
		}
		if (!kept.empty())
		{
			ord->orders = std::move(kept);
			return;
		}
		if (!under_limit_with_ties &&
			ord->children.size() == 1 &&
			ord->children[0] != nullptr)
		{
			plan = std::move(ord->children[0]);
		}
	}
}

}  // namespace yaap
