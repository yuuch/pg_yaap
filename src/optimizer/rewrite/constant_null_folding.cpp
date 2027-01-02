#include "optimizer/rewrite/constant_null_folding.hpp"
#include "functions/function_registry.hpp"
#include "functions/host_runtime_bridge.hpp"
#include "types/varnumeric_compare.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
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
			if (!IsNonVolatileFunction(fn))
				return false;
			for (const auto &ch : fn->children)
			{
				if (!IsPureFoldableExpr(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_LET: {
			const auto *let = static_cast<const BoundLetExpression *>(expr);
			for (const auto &b : let->bindings)
			{
				if (!IsPureFoldableExpr(b.get()))
					return false;
			}
			return IsPureFoldableExpr(let->body.get());
		}
		case ExpressionType::BOUND_SUBQUERY: {
			const auto *subq = static_cast<const BoundSubqueryExpression *>(expr);
			if (!subq->subquery_plan)
				return false;
			for (const auto &ch : subq->children)
			{
				if (!IsPureFoldableExpr(ch.get()) ||
					!IsGuaranteedNonThrowingOptimizerExpr(ch.get()))
				{
					return false;
				}
			}
			const bool needs_at_most_one =
				(subq->subquery_kind == SubqueryKind::SCALAR ||
				 subq->subquery_kind == SubqueryKind::MULTIEXPR ||
				 subq->subquery_kind == SubqueryKind::ROWCOMPARE);
			if (needs_at_most_one &&
				!IsSubplanProvablyAtMostOneRow(subq->subquery_plan.get()))
			{
				return false;
			}
			return IsSubplanGuaranteedNonThrowing(
				subq->subquery_plan.get(),
				/*allow_single_join_if_at_most_one=*/true,
				/*allow_setop_and_cte=*/true);
		}
		default:
			return false;
	}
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
	if (IsFunctionNonStrict(fn))
		return false;
	if (IsStrictComparisonName(fn->function_name))
		return IsNonVolatileFunction(fn);
	if (!fn->return_type.IsValid())
		return false;
	if (fn->bound_fn.IsValid())
	{
		return IsNonVolatileFunction(fn);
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
	if (src.ExactEquals(dst))
		return true;
	return src.id == core::LogicalTypeId::DECIMAL &&
		   dst.id == core::LogicalTypeId::DECIMAL &&
		   src.scale == dst.scale &&
		   dst.precision >= src.precision &&
		   src.collation_tag == dst.collation_tag &&
		   src.capabilities == dst.capabilities &&
		   src.flags == dst.flags;
}

std::unique_ptr<BoundConstantExpression>
MakeFoldedConst(core::Value v)
{
	return std::make_unique<BoundConstantExpression>(std::move(v));
}

bool
CanFoldConstantCast(const BoundCastExpression *cast) noexcept
{
	if (!cast || !cast->child || !cast->return_type.IsValid())
		return false;
	if (cast->child->type != ExpressionType::BOUND_CONSTANT)
		return false;
	if (cast->bound_fn.IsValid())
	{
		if (!cast->bound_fn.properties.deterministic)
			return false;
		if ((cast->bound_fn.properties.env_deps &
			 (core::kFuncEnvDepSessionGuc | core::kFuncEnvDepTimezone)) != 0)
		{
			return false;
		}
		if (cast->bound_fn.IsHost() && core::GetHostRuntimeBridge() == nullptr)
			return false;
	}
	return true;
}

bool
CanFoldConstantFunction(const BoundFunctionExpression *fn) noexcept
{
	if (!fn || fn->winref != 0 || fn->filter_expr != nullptr || !fn->return_type.IsValid())
		return false;
	for (const auto &ch : fn->children)
	{
		if (!ch || ch->type != ExpressionType::BOUND_CONSTANT)
			return false;
	}
	if (fn->bound_fn.IsValid())
	{
		if (!fn->bound_fn.properties.deterministic)
			return false;
		if ((fn->bound_fn.properties.env_deps &
			 (core::kFuncEnvDepSessionGuc | core::kFuncEnvDepTimezone)) != 0)
		{
			return false;
		}
		if (fn->bound_fn.IsHost() && core::GetHostRuntimeBridge() == nullptr)
			return false;
		return true;
	}
	const std::string &n = fn->function_name;
	return IsStrictComparisonName(n) ||
		   n == "+" || n == "-" || n == "*" || n == "/" || n == "%" ||
		   n == "is_distinct" || n == "is_not_distinct";
}

std::unique_ptr<Expression>
TryReduceDateConstTimestampComparison(BoundFunctionExpression *fn)
{
	if (!fn || fn->winref != 0 || fn->filter_expr != nullptr ||
		fn->children.size() != 2 || !fn->children[0] || !fn->children[1] ||
		fn->return_type.id != core::LogicalTypeId::BOOLEAN)
	{
		return nullptr;
	}

	size_t date_idx = 0;
	if (fn->children[0]->return_type.id == core::LogicalTypeId::DATE &&
		fn->children[1]->type == ExpressionType::BOUND_CONSTANT &&
		fn->children[1]->return_type.id == core::LogicalTypeId::TIMESTAMP)
	{
		date_idx = 0;
	}
	else if (fn->children[1]->return_type.id == core::LogicalTypeId::DATE &&
			 fn->children[0]->type == ExpressionType::BOUND_CONSTANT &&
			 fn->children[0]->return_type.id == core::LogicalTypeId::TIMESTAMP)
	{
		date_idx = 1;
	}
	else
	{
		return nullptr;
	}

	core::CmpKind cmp_kind = core::CmpKind::EQ;
	if (fn->bound_fn.IsValid())
	{
		if (fn->bound_fn.bind_data.kind != core::BindDataKind::CMP ||
			!fn->bound_fn.properties.deterministic ||
			(fn->bound_fn.properties.env_deps &
			 (core::kFuncEnvDepTimezone | core::kFuncEnvDepSessionGuc)) != 0)
		{
			return nullptr;
		}
		cmp_kind = fn->bound_fn.bind_data.AsCmpKind();
		if (cmp_kind != core::CmpKind::EQ && cmp_kind != core::CmpKind::NE &&
			cmp_kind != core::CmpKind::LT && cmp_kind != core::CmpKind::LE &&
			cmp_kind != core::CmpKind::GT && cmp_kind != core::CmpKind::GE)
		{
			return nullptr;
		}
	}
	else
	{
		const std::string &n = fn->function_name;
		if (n == "=") cmp_kind = core::CmpKind::EQ;
		else if (n == "<>" || n == "!=") cmp_kind = core::CmpKind::NE;
		else if (n == "<") cmp_kind = core::CmpKind::LT;
		else if (n == "<=") cmp_kind = core::CmpKind::LE;
		else if (n == ">") cmp_kind = core::CmpKind::GT;
		else if (n == ">=") cmp_kind = core::CmpKind::GE;
		else return nullptr;
	}

	if (date_idx == 1)
	{
		switch (cmp_kind)
		{
			case core::CmpKind::LT: cmp_kind = core::CmpKind::GT; break;
			case core::CmpKind::LE: cmp_kind = core::CmpKind::GE; break;
			case core::CmpKind::GT: cmp_kind = core::CmpKind::LT; break;
			case core::CmpKind::GE: cmp_kind = core::CmpKind::LE; break;
			default: break;
		}
	}

	auto cmp_sym = [](core::CmpKind k) noexcept -> const char * {
		switch (k)
		{
			case core::CmpKind::EQ: return "=";
			case core::CmpKind::NE: return "<>";
			case core::CmpKind::LT: return "<";
			case core::CmpKind::LE: return "<=";
			case core::CmpKind::GT: return ">";
			case core::CmpKind::GE: return ">=";
			default:                return "=";
		}
	};

	const auto *ts_const =
		static_cast<const BoundConstantExpression *>(fn->children[1u - date_idx].get());
	if (ts_const->IsNull())
	{
		core::BoundFunction bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
			core::NativeKernelId::kCmpI32,
			cmp_sym(cmp_kind),
			{core::LogicalType::Date(), core::LogicalType::Date()},
			core::LogicalType::Boolean(),
			core::KernelBindData::Cmp(cmp_kind));
		auto out = std::make_unique<BoundFunctionExpression>(
			cmp_sym(cmp_kind), std::move(bf), core::LogicalType::Boolean());
		out->children.push_back(std::move(fn->children[date_idx]));
		out->children.push_back(
			std::make_unique<BoundConstantExpression>(core::Value::Null(core::LogicalType::Date())));
		return out;
	}
	if (!ts_const->val.HasInt64())
		return nullptr;

	const int64_t ts = ts_const->val.GetInt64();
	int32_t target_day = 0;
	core::CmpKind eff_cmp = cmp_kind;
	if (ts == std::numeric_limits<int64_t>::min())
	{
		target_day = std::numeric_limits<int32_t>::min();
	}
	else if (ts == std::numeric_limits<int64_t>::max())
	{
		target_day = std::numeric_limits<int32_t>::max();
	}
	else
	{
		constexpr int64_t kUsecsPerDay = 86400000000LL;
		int64_t day64 = ts / kUsecsPerDay;
		int64_t rem = ts % kUsecsPerDay;
		if (rem < 0)
		{
			rem += kUsecsPerDay;
			--day64;
		}
		if (day64 <= std::numeric_limits<int32_t>::min() ||
			day64 >= std::numeric_limits<int32_t>::max())
		{
			return nullptr;
		}
		if (rem > 0)
		{
			if (eff_cmp == core::CmpKind::EQ || eff_cmp == core::CmpKind::NE)
				return nullptr;
			if (eff_cmp == core::CmpKind::LT)
				eff_cmp = core::CmpKind::LE;
			else if (eff_cmp == core::CmpKind::GE)
				eff_cmp = core::CmpKind::GT;
		}
		target_day = static_cast<int32_t>(day64);
	}

	core::BoundFunction bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		core::NativeKernelId::kCmpI32,
		cmp_sym(eff_cmp),
		{core::LogicalType::Date(), core::LogicalType::Date()},
		core::LogicalType::Boolean(),
		core::KernelBindData::Cmp(eff_cmp));
	auto out = std::make_unique<BoundFunctionExpression>(
		cmp_sym(eff_cmp), std::move(bf), core::LogicalType::Boolean());
	out->children.push_back(std::move(fn->children[date_idx]));
	out->children.push_back(
		std::make_unique<BoundConstantExpression>(core::Value::Date(target_day)));
	return out;
}

bool
TryExtractConstInt64Value(const Expression *expr, int64_t &out_val) noexcept
{
	if (!expr || expr->type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const BoundConstantExpression *>(expr);
	if (c->IsNull() || !c->return_type.IsIntegral() || !c->val.HasInt64())
		return false;
	out_val = c->val.GetInt64();
	return true;
}

bool
TryCountValidUtf8Codepoints(std::string_view sv, int64_t &out_codepoints) noexcept
{
	out_codepoints = 0;
	const auto *bytes = reinterpret_cast<const unsigned char *>(sv.data());
	const size_t n = sv.size();
	size_t i = 0;
	while (i < n)
	{
		const unsigned char b0 = bytes[i];
		if (b0 < 0x80u)
		{
			++i;
			++out_codepoints;
			continue;
		}
		if (b0 < 0xC2u || b0 > 0xF4u)
			return false;
		if (b0 < 0xE0u)
		{
			if (i + 2 > n || (bytes[i + 1] & 0xC0u) != 0x80u)
				return false;
			i += 2;
		}
		else if (b0 < 0xF0u)
		{
			if (i + 3 > n ||
				(bytes[i + 1] & 0xC0u) != 0x80u ||
				(bytes[i + 2] & 0xC0u) != 0x80u)
				return false;
			if ((b0 == 0xE0u && bytes[i + 1] < 0xA0u) ||
				(b0 == 0xEDu && bytes[i + 1] >= 0xA0u))
				return false;
			i += 3;
		}
		else
		{
			if (i + 4 > n ||
				(bytes[i + 1] & 0xC0u) != 0x80u ||
				(bytes[i + 2] & 0xC0u) != 0x80u ||
				(bytes[i + 3] & 0xC0u) != 0x80u)
				return false;
			if ((b0 == 0xF0u && bytes[i + 1] < 0x90u) ||
				(b0 == 0xF4u && bytes[i + 1] >= 0x90u))
				return false;
			i += 4;
		}
		++out_codepoints;
	}
	return true;
}

const BoundColumnRefExpression *
UnwrapTransparentPrefixBaseColumn(const Expression *expr) noexcept
{
	while (expr != nullptr)
	{
		if (expr->type == ExpressionType::BOUND_COLUMN_REF)
			return static_cast<const BoundColumnRefExpression *>(expr);
		if (expr->type == ExpressionType::BOUND_CAST)
		{
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			/* Never strip kCastBpcharTrim: rewriting substring(char(n), 1, k) to
			 * LIKE on the raw padded column would skip trailing-space trimming. */
			if (cast->bound_fn.IsNative() &&
				cast->bound_fn.native_kernel_id == core::NativeKernelId::kCastReinterpret)
			{
				expr = cast->child.get();
				continue;
			}
			return nullptr;
		}
		if (expr->type == ExpressionType::BOUND_FUNCTION)
		{
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->children.size() == 1 &&
				(fn->function_name == "text" || fn->function_name == "varchar"))
			{
				expr = fn->children[0].get();
				continue;
			}
		}
		return nullptr;
	}
	return nullptr;
}

std::unique_ptr<Expression>
TrySimplifySubstringToPrefixSlice(BoundFunctionExpression *fn)
{
	if (!fn || fn->winref != 0 || fn->filter_expr != nullptr ||
		!fn->bound_fn.IsNative() ||
		fn->bound_fn.native_kernel_id != core::NativeKernelId::kStrSubstring ||
		fn->children.size() != 3 ||
		!fn->children[0] || !fn->children[1] || !fn->children[2] ||
		fn->children[0]->return_type.id != core::LogicalTypeId::VARCHAR)
	{
		return nullptr;
	}
	int64_t start_val = 0;
	int64_t len_val = 0;
	if (!TryExtractConstInt64Value(fn->children[1].get(), start_val) ||
		!TryExtractConstInt64Value(fn->children[2].get(), len_val) ||
		start_val != 1 || len_val <= 0 || len_val > std::numeric_limits<int32_t>::max())
	{
		return nullptr;
	}
	auto len_const = std::make_unique<BoundConstantExpression>(
		core::Value::Integer(static_cast<int32_t>(len_val)));
	core::BoundFunction bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		core::NativeKernelId::kStrPrefixSlice,
		"prefix_slice",
		{fn->children[0]->return_type, core::LogicalType::Integer()},
		fn->return_type);
	auto out = std::make_unique<BoundFunctionExpression>(
		"prefix_slice", std::move(bf), fn->return_type);
	out->children.push_back(std::move(fn->children[0]));
	out->children.push_back(std::move(len_const));
	return out;
}

std::unique_ptr<Expression>
TrySimplifyPrefixSliceEqToLike(BoundFunctionExpression *fn)
{
	if (!fn || fn->winref != 0 || fn->filter_expr != nullptr ||
		fn->children.size() != 2 || !fn->children[0] || !fn->children[1] ||
		fn->return_type.id != core::LogicalTypeId::BOOLEAN ||
		!fn->bound_fn.IsNative() ||
		fn->bound_fn.native_kernel_id != core::NativeKernelId::kCmpStrEqNe ||
		fn->bound_fn.bind_data.AsCmpKind() != core::CmpKind::EQ)
	{
		return nullptr;
	}

	auto match_side = [](const Expression *slice_cand,
						 const Expression *const_cand,
						 const BoundColumnRefExpression *&out_col,
						 std::string &out_prefix) -> bool {
		if (!slice_cand || !const_cand ||
			slice_cand->type != ExpressionType::BOUND_FUNCTION ||
			const_cand->type != ExpressionType::BOUND_CONSTANT)
		{
			return false;
		}
		const auto *sfn = static_cast<const BoundFunctionExpression *>(slice_cand);
		const bool is_prefix_slice =
			(sfn->bound_fn.IsNative() &&
			 sfn->bound_fn.native_kernel_id == core::NativeKernelId::kStrPrefixSlice) ||
			(!sfn->bound_fn.IsValid() && sfn->function_name == "prefix_slice");
		if (!is_prefix_slice || sfn->children.size() != 2)
			return false;
		const BoundColumnRefExpression *base_col =
			UnwrapTransparentPrefixBaseColumn(sfn->children[0].get());
		if (!base_col ||
			base_col->return_type.id != core::LogicalTypeId::VARCHAR ||
			!base_col->return_type.SupportsByteHashEq())
		{
			return false;
		}
		int64_t prefix_len = 0;
		if (!TryExtractConstInt64Value(sfn->children[1].get(), prefix_len) ||
			prefix_len <= 0 || prefix_len > std::numeric_limits<int32_t>::max())
		{
			return false;
		}
		const auto *lit = static_cast<const BoundConstantExpression *>(const_cand);
		if (lit->IsNull() ||
			!lit->return_type.IsStringLike() ||
			!lit->return_type.SupportsByteHashEq())
		{
			return false;
		}
		const std::string &txt = lit->val.HasRawBytes() ? lit->val.GetRawBytes() : lit->Text();
		int64_t cp_count = 0;
		if (!TryCountValidUtf8Codepoints(txt, cp_count) || cp_count != prefix_len)
			return false;
		out_col = base_col;
		out_prefix = txt;
		return true;
	};

	const BoundColumnRefExpression *base_col = nullptr;
	std::string prefix;
	if (!match_side(fn->children[0].get(), fn->children[1].get(), base_col, prefix) &&
		!match_side(fn->children[1].get(), fn->children[0].get(), base_col, prefix))
	{
		return nullptr;
	}

	const core::LogicalType pat_lt =
		core::LogicalType::Varchar(0, core::LogicalType::kFullCaps);
	core::BoundFunction bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		core::NativeKernelId::kStrLike,
		"like",
		{base_col->return_type, pat_lt},
		core::LogicalType::Boolean());
	auto like = std::make_unique<BoundFunctionExpression>(
		"like", std::move(bf), core::LogicalType::Boolean());
	like->children.push_back(base_col->Clone());
	std::string pat;
	pat.reserve(prefix.size() + 1);
	for (char ch : prefix)
	{
		if (ch == '\\' || ch == '%' || ch == '_')
			pat.push_back('\\');
		pat.push_back(ch);
	}
	pat.push_back('%');
	like->children.push_back(std::make_unique<BoundConstantExpression>(
		core::Value::Varchar(std::move(pat), pat_lt)));
	return like;
}

void
AdoptFoldedReturnType(std::unique_ptr<Expression> &e, const core::LogicalType &dst)
{
	if (!e || !dst.IsValid() || e->return_type.ExactEquals(dst))
		return;
	if (e->type == ExpressionType::BOUND_CONSTANT)
	{
		e->return_type = dst;
		static_cast<BoundConstantExpression *>(e.get())->val.SetType(dst);
		return;
	}
	if (e->type == ExpressionType::BOUND_CAST)
	{
		auto *cast = static_cast<BoundCastExpression *>(e.get());
		if (cast->bound_fn.IsNative() &&
			cast->bound_fn.native_kernel_id == core::NativeKernelId::kCastReinterpret &&
			cast->child != nullptr)
		{
			if (cast->child->return_type.ExactEquals(dst))
			{
				e = std::move(cast->child);
				return;
			}
			if (CanAdoptFoldedReturnType(cast->child->return_type, dst))
			{
				cast->return_type = dst;
				cast->bound_fn.signature.return_type = dst;
				return;
			}
		}
	}
	const core::LogicalType src = e->return_type;
	core::BoundFunction bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		core::NativeKernelId::kCastReinterpret,
		"cast",
		{src},
		dst,
		core::KernelBindData::None());
	e = std::make_unique<BoundCastExpression>(
		std::move(e), dst, std::move(bf), /*try_cast=*/false);
}

bool
IsProvablySafeSingleSubplan(const LogicalOperator *op)
{
	if (!op)
		return false;
	return IsSubplanProvablyAtMostOneRow(op) &&
		   IsSubplanGuaranteedNonThrowing(op, /*allow_single_join_if_at_most_one=*/true);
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

struct FoldTablesContext {
	std::set<size_t> unsafe_single_tables;
	std::set<size_t> cardinality_unsafe_single_tables;
	std::set<size_t> nullable_join_tables;
};

void
CollectUnsafeSingleJoinTables(const LogicalOperator *op,
							  std::set<size_t> &out_unsafe,
							  std::set<size_t> &out_card_unsafe)
{
	if (!op)
		return;
	if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		op->children.size() >= 2)
	{
		const auto *j = static_cast<const LogicalComparisonJoin *>(op);
		if (j->join_type == JOIN_SINGLE)
		{
			if (!IsProvablySafeSingleSubplan(j->children[1].get()))
				CollectSubplanTableIndices(j->children[1].get(), out_unsafe);
			if (!IsSubplanProvablyAtMostOneRow(j->children[1].get()))
				CollectSubplanTableIndices(j->children[1].get(), out_card_unsafe);
		}
	}
	for (const auto &ch : op->children)
		CollectUnsafeSingleJoinTables(ch.get(), out_unsafe, out_card_unsafe);
}

void
CollectNullableJoinTables(const LogicalOperator *op, std::set<size_t> &out)
{
	if (!op)
		return;
	if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		op->children.size() >= 2)
	{
		const auto *j = static_cast<const LogicalComparisonJoin *>(op);
		if (j->join_type == JOIN_LEFT || j->join_type == JOIN_FULL || j->join_type == JOIN_SINGLE)
			CollectSubplanTableIndices(j->children[1].get(), out);
		if (j->join_type == JOIN_RIGHT || j->join_type == JOIN_FULL)
			CollectSubplanTableIndices(j->children[0].get(), out);
	}
	for (const auto &ch : op->children)
		CollectNullableJoinTables(ch.get(), out);
}

bool
IsGuaranteedNonNullExpr(const Expression *expr,
						const FoldTablesContext &tables,
						int depth = 0)
{
	if (!expr || depth > 32)
		return false;
	switch (expr->type)
	{
		case ExpressionType::BOUND_CONSTANT:
			return !static_cast<const BoundConstantExpression *>(expr)->IsNull();
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *col = static_cast<const BoundColumnRefExpression *>(expr);
			return col->not_null &&
				   tables.unsafe_single_tables.count(col->binding.table_index.index) == 0 &&
				   tables.nullable_join_tables.count(col->binding.table_index.index) == 0;
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			if (cast->bound_fn.IsNative() &&
				cast->bound_fn.native_kernel_id == core::NativeKernelId::kCastReinterpret)
			{
				return IsGuaranteedNonNullExpr(cast->child.get(), tables, depth + 1);
			}
			return false;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			if (!c->else_expr ||
				!IsGuaranteedNonNullExpr(c->else_expr.get(), tables, depth + 1))
			{
				return false;
			}
			for (const auto &chk : c->case_checks)
			{
				if (!IsGuaranteedNonNullExpr(chk.then_expr.get(), tables, depth + 1) ||
					!IsPureFoldableExpr(chk.when_expr.get()) ||
					ExpressionReferencesAnyAllowedTable(
						chk.when_expr.get(), tables.unsafe_single_tables))
				{
					return false;
				}
			}
			return true;
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->winref != 0 || fn->filter_expr != nullptr)
				return false;
			const bool is_coalesce =
				(fn->function_name == "coalesce") ||
				(fn->bound_fn.IsValid() &&
				 fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
				 fn->bound_fn.native_kernel_id == core::NativeKernelId::kCoalesce);
			if (!is_coalesce)
				return false;
			for (const auto &ch : fn->children)
			{
				if (IsGuaranteedNonNullExpr(ch.get(), tables, depth + 1))
					return true;
				if (!IsPureFoldableExpr(ch.get()) ||
					!IsGuaranteedNonThrowingOptimizerExpr(ch.get()) ||
					ExpressionReferencesAnyAllowedTable(ch.get(), tables.unsafe_single_tables))
				{
					return false;
				}
			}
			return false;
		}
		default:
			return false;
	}
}

void FoldConstantNullExprImpl(std::unique_ptr<Expression> &expr,
							  bool in_filter_truth_context,
							  const FoldTablesContext &tables,
							  bool allow_all_null_case_fold = true);

void
FoldNotIntoExpr(std::unique_ptr<Expression> &out_expr,
				std::unique_ptr<Expression> child,
				bool in_filter_truth_context,
				const FoldTablesContext &tables,
				bool allow_all_null_case_fold)
{
	if (!child)
		return;
	if (IsNullConstantExpr(child.get()))
	{
		out_expr = MakeFoldedConst(core::Value::Null(core::LogicalType::Boolean()));
		return;
	}
	bool bval = false;
	if (TryGetBoolConstantValue(child.get(), bval))
	{
		out_expr = MakeFoldedConst(core::Value::Boolean(!bval));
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
			FoldConstantNullExprImpl(
				out_expr, in_filter_truth_context, tables, allow_all_null_case_fold);
			return;
		}
	}
	else if (child->type == ExpressionType::BOUND_FUNCTION)
	{
		auto *inner_fn = static_cast<BoundFunctionExpression *>(child.get());
		if (IsBoolNotFunctionExpr(inner_fn))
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
						 const FoldTablesContext &tables,
						 bool allow_all_null_case_fold)
{
	const auto &unsafe_single_tables = tables.unsafe_single_tables;
	const auto &cardinality_unsafe_single_tables = tables.cardinality_unsafe_single_tables;
	if (!expr)
		return;
	auto finalize_truth_context = [&]() {
		if (in_filter_truth_context && IsNullConstantExpr(expr.get()))
			expr = MakeFoldedConst(core::Value::Boolean(false));
	};
	struct TruthContextGuard {
		decltype(finalize_truth_context) &fn;
		~TruthContextGuard() { fn(); }
	} truth_guard{finalize_truth_context};

	switch (expr->type)
	{
		case ExpressionType::BOUND_CAST: {
			auto *cast = static_cast<BoundCastExpression *>(expr.get());
			FoldConstantNullExprImpl(cast->child, /*in_filter_truth_context=*/false, tables, allow_all_null_case_fold);
			if (IsNullConstantExpr(cast->child.get()) && cast->return_type.IsValid())
			{
				expr = MakeFoldedConst(core::Value::Null(cast->return_type));
				return;
			}
			if (CanFoldConstantCast(cast))
			{
				core::Value folded_val;
				if (TryEvaluateConstantExpr(cast, folded_val))
					expr = MakeFoldedConst(std::move(folded_val));
			}
			return;
		}
		case ExpressionType::BOUND_CASE: {
			auto *c = static_cast<BoundCaseExpression *>(expr.get());
			std::vector<CaseCheck> kept_checks;
			kept_checks.reserve(c->case_checks.size());
			bool matched_static_true = false;
			for (size_t ci = 0; ci < c->case_checks.size(); ++ci)
			{
				auto &chk = c->case_checks[ci];
				FoldConstantNullExprImpl(
					chk.when_expr, /*in_filter_truth_context=*/false, tables, allow_all_null_case_fold);
				if (IsNullConstantExpr(chk.when_expr.get()))
					continue;
				bool bval = false;
				if (TryGetBoolConstantValue(chk.when_expr.get(), bval))
				{
					if (!bval)
						continue;
					FoldConstantNullExprImpl(
						chk.then_expr, /*in_filter_truth_context=*/false, tables, allow_all_null_case_fold);
					c->else_expr = std::move(chk.then_expr);
					matched_static_true = true;
					break;
				}
				FoldConstantNullExprImpl(
					chk.then_expr, /*in_filter_truth_context=*/false, tables, allow_all_null_case_fold);
				kept_checks.push_back(std::move(chk));
			}
			if (!matched_static_true)
			{
				FoldConstantNullExprImpl(
					c->else_expr, /*in_filter_truth_context=*/false, tables, allow_all_null_case_fold);
			}
			if (allow_all_null_case_fold &&
				!kept_checks.empty() && c->return_type.IsValid() &&
				(c->else_expr == nullptr || IsNullConstantExpr(c->else_expr.get())))
			{
				bool all_null_non_throwing = true;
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
					expr = MakeFoldedConst(core::Value::Null(c->return_type));
					return;
				}
			}
			if (kept_checks.empty())
			{
				if (c->else_expr)
				{
					if (CanAdoptFoldedReturnType(c->else_expr->return_type, c->return_type))
					{
						auto folded = std::move(c->else_expr);
						AdoptFoldedReturnType(folded, c->return_type);
						expr = std::move(folded);
						return;
					}
					if (IsNullConstantExpr(c->else_expr.get()) && c->return_type.IsValid())
					{
						expr = MakeFoldedConst(core::Value::Null(c->return_type));
						return;
					}
					if (c->return_type.IsValid())
					{
						kept_checks.push_back(CaseCheck{
							std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)),
							MakeFoldedConst(core::Value::Null(c->return_type))});
					}
				}
				else if (c->return_type.IsValid())
				{
					expr = MakeFoldedConst(core::Value::Null(c->return_type));
					return;
				}
			}
			c->case_checks = std::move(kept_checks);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			auto *agg = static_cast<BoundAggregateExpression *>(expr.get());
			for (auto &ch : agg->children)
				FoldConstantNullExprImpl(ch, /*in_filter_truth_context=*/false, tables);
			FoldConstantNullExprImpl(agg->filter_expr, /*in_filter_truth_context=*/true, tables);
			for (auto &ok : agg->order_by)
				FoldConstantNullExprImpl(ok.expr, /*in_filter_truth_context=*/false, tables);
			for (auto &da : agg->direct_args)
				FoldConstantNullExprImpl(da, /*in_filter_truth_context=*/false, tables);
			return;
		}
		case ExpressionType::BOUND_FUNCTION: {
			auto *fn = static_cast<BoundFunctionExpression *>(expr.get());
			if (fn->winref != 0 || fn->filter_expr != nullptr)
				return;
			const bool is_coalesce =
				(fn->function_name == "coalesce") ||
				(fn->bound_fn.IsValid() &&
				 fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
				 fn->bound_fn.native_kernel_id == core::NativeKernelId::kCoalesce);
			if (is_coalesce)
			{
				std::vector<std::unique_ptr<Expression>> kept;
				kept.reserve(fn->children.size());
				for (auto &ch : fn->children)
				{
					FoldConstantNullExprImpl(
						ch, /*in_filter_truth_context=*/false, tables, allow_all_null_case_fold);
					if (IsNullConstantExpr(ch.get()))
						continue;
					const bool is_non_null_const =
						ch && ch->type == ExpressionType::BOUND_CONSTANT;
					kept.push_back(std::move(ch));
					if (is_non_null_const)
						break;
				}
				if (kept.empty())
				{
					if (fn->return_type.IsValid())
						expr = MakeFoldedConst(core::Value::Null(fn->return_type));
					return;
				}
				if (kept.size() == 1 && kept[0] &&
					CanAdoptFoldedReturnType(kept[0]->return_type, fn->return_type))
				{
					auto folded = std::move(kept[0]);
					AdoptFoldedReturnType(folded, fn->return_type);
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
			const bool strict_fn = IsStrictFoldableFunction(fn);
			bool any_card_unsafe_single_arg = false;
			if (strict_fn)
			{
				for (const auto &ch : fn->children)
				{
					if (ExpressionReferencesAnyAllowedTable(ch.get(), cardinality_unsafe_single_tables))
					{
						any_card_unsafe_single_arg = true;
						break;
					}
				}
			}
			for (size_t i = 0; i < fn->children.size(); ++i)
			{
				bool other_sibling_may_throw = false;
				if (strict_fn && !any_card_unsafe_single_arg)
				{
					for (size_t j = 0; j < fn->children.size(); ++j)
					{
						if (j != i &&
							(!IsGuaranteedNonThrowingOptimizerExpr(fn->children[j].get()) ||
							 ExpressionReferencesAnyAllowedTable(fn->children[j].get(), unsafe_single_tables)))
						{
							other_sibling_may_throw = true;
							break;
						}
					}
				}
				FoldConstantNullExprImpl(
					fn->children[i],
					/*in_filter_truth_context=*/false,
					tables,
					allow_all_null_case_fold && !other_sibling_may_throw);
			}
			if (fn->children.size() == 1 && fn->children[0])
			{
				if (IsBoolNotFunctionExpr(fn))
				{
					auto child = std::move(fn->children[0]);
					FoldNotIntoExpr(
						expr, std::move(child), in_filter_truth_context, tables, allow_all_null_case_fold);
					return;
				}
				const bool is_bound = fn->bound_fn.IsValid();
				const core::NativeKernelId kid = fn->bound_fn.IsNative()
					? fn->bound_fn.native_kernel_id
					: core::NativeKernelId::kNone;
				const bool is_null_fn =
					kid == core::NativeKernelId::kIsNull ||
					(!is_bound && fn->function_name == "is_null");
				const bool is_not_null_fn =
					kid == core::NativeKernelId::kIsNotNull ||
					(!is_bound && fn->function_name == "is_not_null");
				if ((is_null_fn || is_not_null_fn) &&
					IsGuaranteedNonNullExpr(fn->children[0].get(), tables))
				{
					expr = MakeFoldedConst(core::Value::Boolean(is_not_null_fn));
					return;
				}
				if (fn->children[0]->type == ExpressionType::BOUND_CONSTANT)
				{
					const auto *c =
						static_cast<const BoundConstantExpression *>(fn->children[0].get());
					if (is_null_fn)
					{
						expr = MakeFoldedConst(core::Value::Boolean(c->IsNull()));
						return;
					}
					if (is_not_null_fn)
					{
						expr = MakeFoldedConst(core::Value::Boolean(!c->IsNull()));
						return;
					}
					const bool is_false_fn =
						kid == core::NativeKernelId::kIsFalse ||
						(!is_bound && fn->function_name == "is_false");
					const bool is_not_false_fn =
						kid == core::NativeKernelId::kIsNotFalse ||
						(!is_bound && fn->function_name == "is_not_false");
					if (is_false_fn || is_not_false_fn)
					{
						const bool invert = is_not_false_fn;
						if (c->IsNull())
						{
							expr = MakeFoldedConst(core::Value::Boolean(invert));
							return;
						}
						bool bval = false;
						if (TryGetBoolConstantValue(c, bval))
						{
							expr = MakeFoldedConst(
								core::Value::Boolean(invert ? bval : !bval));
							return;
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
				IsNonVolatileFunction(fn))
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
					expr = MakeFoldedConst(core::Value::Boolean(cmp_res));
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
				IsNonVolatileFunction(fn))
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
						case core::LogicalTypeId::CHAR1:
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
						case core::LogicalTypeId::VARNUMERIC:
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
					((c0->val.type().IsValid() && c1->val.type().IsValid() && c0->val.Equals(c1->val)) ||
					 c0->Text() == c1->Text()))
				{
					expr = MakeFoldedConst(core::Value::Boolean(true));
					return;
				}
			}
			if (strict_fn)
			{
				bool has_null_arg = false;
				bool any_card_unsafe_single = false;
				for (const auto &ch : fn->children)
				{
					if (IsNullConstantExpr(ch.get()))
						has_null_arg = true;
					if (ExpressionReferencesAnyAllowedTable(ch.get(), cardinality_unsafe_single_tables))
						any_card_unsafe_single = true;
				}
				if (has_null_arg && IsPureFoldableExpr(fn) && !any_card_unsafe_single)
				{
					const core::LogicalType null_type = fn->return_type.IsValid()
						? fn->return_type
						: core::LogicalType::Boolean();
					expr = MakeFoldedConst(core::Value::Null(null_type));
					return;
				}
			}
			if (auto reduced_date_ts = TryReduceDateConstTimestampComparison(fn))
			{
				expr = std::move(reduced_date_ts);
				FoldConstantNullExprImpl(
					expr, in_filter_truth_context, tables, allow_all_null_case_fold);
				return;
			}
			if (auto prefix_slice = TrySimplifySubstringToPrefixSlice(fn))
			{
				expr = std::move(prefix_slice);
				fn = static_cast<BoundFunctionExpression *>(expr.get());
			}
			if (auto prefix_like = TrySimplifyPrefixSliceEqToLike(fn))
			{
				expr = std::move(prefix_like);
				return;
			}
			if (CanFoldConstantFunction(fn))
			{
				core::Value folded_val;
				if (TryEvaluateConstantExpr(fn, folded_val))
					expr = MakeFoldedConst(std::move(folded_val));
			}
			return;
		}
		case ExpressionType::BOUND_SUBQUERY: {
			auto *subq = static_cast<BoundSubqueryExpression *>(expr.get());
			for (auto &ch : subq->children)
			{
				FoldConstantNullExprImpl(
					ch, /*in_filter_truth_context=*/false, tables, allow_all_null_case_fold);
			}
			if (subq->subquery_plan)
				FoldConstantNullExpressionsInPlan(subq->subquery_plan.get());
			return;
		}
		case ExpressionType::BOUND_LET: {
			auto *let = static_cast<BoundLetExpression *>(expr.get());
			std::map<BindingKey, Expression *> inline_repls;
			for (size_t i = 0; i < let->bindings.size(); ++i)
			{
				FoldConstantNullExprImpl(
					let->bindings[i],
					/*in_filter_truth_context=*/false,
					tables,
					allow_all_null_case_fold);
				if (let->bindings[i] &&
					(let->bindings[i]->type == ExpressionType::BOUND_CONSTANT ||
					 let->bindings[i]->type == ExpressionType::BOUND_COLUMN_REF))
				{
					inline_repls[{let->let_table_index.index, i}] = let->bindings[i].get();
				}
			}
			if (!inline_repls.empty() && let->body)
				ReplaceExpressionBindingsInPlace(let->body, inline_repls);
			FoldConstantNullExprImpl(
				let->body, /*in_filter_truth_context=*/false, tables, allow_all_null_case_fold);
			if (!let->body)
				return;
			std::set<BindingKey> body_refs;
			CollectExpressionBindings(let->body.get(), body_refs);
			std::vector<std::unique_ptr<Expression>> kept_bindings;
			std::map<BindingKey, ColumnBinding> remap_let;
			for (size_t i = 0; i < let->bindings.size(); ++i)
			{
				const BindingKey bk{let->let_table_index.index, i};
				if (body_refs.count(bk) == 0 &&
					(inline_repls.count(bk) > 0 ||
					 (IsPureFoldableExpr(let->bindings[i].get()) &&
					  IsGuaranteedNonThrowingOptimizerExpr(let->bindings[i].get()))))
				{
					continue;
				}
				const size_t new_idx = kept_bindings.size();
				if (new_idx != i)
					remap_let[bk] = ColumnBinding{let->let_table_index, ProjectionIndex{new_idx}};
				kept_bindings.push_back(std::move(let->bindings[i]));
			}
			if (!remap_let.empty())
				RemapExpressionBindingsInPlace(let->body.get(), remap_let);
			if (kept_bindings.empty())
			{
				const core::LogicalType let_ret_lt = let->return_type;
				auto folded_body = std::move(let->body);
				if (let_ret_lt.IsValid() &&
					folded_body &&
					folded_body->return_type.IsValid() &&
					!folded_body->return_type.ExactEquals(let_ret_lt) &&
					folded_body->return_type.SameLogicalKind(let_ret_lt) &&
					folded_body->return_type.StoragePhysicalType() == let_ret_lt.StoragePhysicalType() &&
					(let_ret_lt.id != core::LogicalTypeId::DECIMAL ||
					 (folded_body->return_type.precision == let_ret_lt.precision &&
					  folded_body->return_type.scale == let_ret_lt.scale)))
				{
					AdoptFoldedReturnType(folded_body, let_ret_lt);
				}
				expr = std::move(folded_body);
				return;
			}
			let->bindings = std::move(kept_bindings);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			auto *conj = static_cast<BoundConjunctionExpression *>(expr.get());
			if (conj->conjunction_kind == ConjunctionKind::NOT)
			{
				for (auto &ch : conj->children)
				{
					FoldConstantNullExprImpl(
						ch, /*in_filter_truth_context=*/false, tables, allow_all_null_case_fold);
				}
				if (conj->children.size() == 1)
				{
					auto child = std::move(conj->children[0]);
					FoldNotIntoExpr(
						expr, std::move(child), in_filter_truth_context, tables, allow_all_null_case_fold);
				}
				return;
			}
			for (size_t i = 0; i < conj->children.size(); ++i)
			{
				FoldConstantNullExprImpl(
					conj->children[i],
					in_filter_truth_context,
					tables,
					allow_all_null_case_fold);
			}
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
			bool saw_short_circuit = false;
			bool all_pure = true;
			bool any_unsafe_single = false;
			for (auto &ch : flattened)
			{
				if (in_filter_truth_context && IsNullConstantExpr(ch.get()))
					ch = MakeFoldedConst(core::Value::Boolean(false));
				bool bval = false;
				if (TryGetBoolConstantValue(ch.get(), bval) && bval == short_circuit_val)
					saw_short_circuit = true;
				if (!IsPureFoldableExpr(ch.get()))
					all_pure = false;
				if (ExpressionReferencesAnyAllowedTable(ch.get(), unsafe_single_tables))
					any_unsafe_single = true;
			}
			if (saw_short_circuit && all_pure && !any_unsafe_single)
			{
				expr = MakeFoldedConst(core::Value::Boolean(short_circuit_val));
				return;
			}
			std::vector<std::unique_ptr<Expression>> kept;
			kept.reserve(flattened.size());
			bool kept_null = false;
			for (auto &ch : flattened)
			{
				bool bval = false;
				if (TryGetBoolConstantValue(ch.get(), bval) && bval == identity_val)
					continue;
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
				expr = MakeFoldedConst(core::Value::Boolean(identity_val));
				return;
			}
			if (kept.size() == 1)
			{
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
									 const FoldTablesContext &tables)
{
	if (!op)
		return;
	const auto &unsafe_single_tables = tables.unsafe_single_tables;
	auto fold_filter_conjuncts = [&](std::vector<std::unique_ptr<Expression>> &exprs) {
		bool saw_const_false = false;
		bool all_pure = true;
		bool any_unsafe_single = false;
		for (size_t i = 0; i < exprs.size(); ++i)
		{
			auto &e = exprs[i];
			FoldConstantNullExprImpl(
				e,
				/*in_filter_truth_context=*/true,
				tables,
				/*allow_all_null_case_fold=*/true);
			bool bval = false;
			if (TryGetBoolConstantValue(e.get(), bval) && !bval)
				saw_const_false = true;
			if (!IsPureFoldableExpr(e.get()))
				all_pure = false;
			if (ExpressionReferencesAnyAllowedTable(e.get(), unsafe_single_tables))
				any_unsafe_single = true;
		}
		if (saw_const_false && exprs.size() > 1 && all_pure && !any_unsafe_single)
		{
			exprs.clear();
			exprs.push_back(MakeFoldedConst(core::Value::Boolean(false)));
		}
	};
	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_FILTER:
			fold_filter_conjuncts(static_cast<LogicalFilter *>(op)->expressions);
			break;
		case LogicalOperatorType::LOGICAL_GET:
			fold_filter_conjuncts(static_cast<LogicalGet *>(op)->filters);
			break;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			for (auto &e : static_cast<LogicalProjection *>(op)->expressions)
				FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, tables);
			break;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			auto *j = static_cast<LogicalComparisonJoin *>(op);
			if (j->join_type == JOIN_INNER && !j->null_aware_mark && !j->null_keys_match)
			{
				for (auto &e : j->conditions)
					FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/true, tables);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			auto *agg = static_cast<LogicalAggregate *>(op);
			for (auto &e : agg->groups)
				FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, tables);
			for (auto &e : agg->expressions)
				FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, tables);
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER:
			for (auto &node : static_cast<LogicalOrder *>(op)->orders)
				FoldConstantNullExprImpl(node.expression, /*in_filter_truth_context=*/false, tables);
			break;
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			auto *dist = static_cast<LogicalDistinct *>(op);
			for (auto &e : dist->expressions)
				FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, tables);
			for (auto &node : dist->distinct_on_orders)
				FoldConstantNullExprImpl(node.expression, /*in_filter_truth_context=*/false, tables);
			break;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			auto *lim = static_cast<LogicalLimit *>(op);
			FoldConstantNullExprImpl(lim->limit_count, /*in_filter_truth_context=*/false, tables);
			FoldConstantNullExprImpl(lim->limit_offset, /*in_filter_truth_context=*/false, tables);
			break;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			FoldConstantNullExprImpl(
				static_cast<LogicalExpandRows *>(op)->repeat_count,
				/*in_filter_truth_context=*/false,
				tables);
			break;
		case LogicalOperatorType::LOGICAL_VALUES:
			for (auto &row : static_cast<LogicalValues *>(op)->rows)
			{
				for (auto &e : row)
					FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, tables);
			}
			break;
		case LogicalOperatorType::LOGICAL_WINDOW: {
			auto *win = static_cast<LogicalWindow *>(op);
			for (auto &e : win->partitions)
				FoldConstantNullExprImpl(e, /*in_filter_truth_context=*/false, tables);
			for (auto &node : win->orders)
				FoldConstantNullExprImpl(node.expression, /*in_filter_truth_context=*/false, tables);
			for (auto &wexpr : win->window_exprs)
			{
				for (auto &arg : wexpr.args)
					FoldConstantNullExprImpl(arg, /*in_filter_truth_context=*/false, tables);
				FoldConstantNullExprImpl(wexpr.filter_expr, /*in_filter_truth_context=*/true, tables);
			}
			break;
		}
		default:
			break;
	}
	for (auto &ch : op->children)
		FoldConstantNullExpressionsInSubtree(ch.get(), tables);
}

bool
IsAlwaysNullSafeWindowExpr(const LogicalWindow &win, const WindowExprNode &we) noexcept
{
	if (win.rank_limit != 0 || !we.return_type.IsValid() || WindowClausesMayThrow(win))
		return false;
	if (WindowHasRangeOffset(we) || we.start_offset < 0 || we.end_offset < 0)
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

bool ReplaceWindowColumnRefsInSubtree(
	LogicalOperator *op,
	const std::map<std::pair<size_t, size_t>, core::LogicalType> &null_win_outputs);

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
				expr = MakeFoldedConst(core::Value::Null(lt));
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
		case ExpressionType::BOUND_SUBQUERY: {
			auto *subq = static_cast<BoundSubqueryExpression *>(expr.get());
			bool changed = false;
			for (auto &ch : subq->children)
				changed |= ReplaceWindowColumnRefsInExpr(ch, null_win_outputs);
			if (subq->subquery_plan)
				changed |= ReplaceWindowColumnRefsInSubtree(subq->subquery_plan.get(), null_win_outputs);
			return changed;
		}
		case ExpressionType::BOUND_LET: {
			auto *let = static_cast<BoundLetExpression *>(expr.get());
			bool changed = false;
			for (auto &b : let->bindings)
				changed |= ReplaceWindowColumnRefsInExpr(b, null_win_outputs);
			changed |= ReplaceWindowColumnRefsInExpr(let->body, null_win_outputs);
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
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			auto *dist = static_cast<LogicalDistinct *>(op);
			for (auto &e : dist->expressions)
				changed |= ReplaceWindowColumnRefsInExpr(e, null_win_outputs);
			for (auto &node : dist->distinct_on_orders)
				changed |= ReplaceWindowColumnRefsInExpr(node.expression, null_win_outputs);
			break;
		}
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
		case LogicalOperatorType::LOGICAL_VALUES:
			for (auto &row : static_cast<LogicalValues *>(op)->rows)
			{
				for (auto &e : row)
					changed |= ReplaceWindowColumnRefsInExpr(e, null_win_outputs);
			}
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
	static const FoldTablesContext kEmptyTables{};
	FoldConstantNullExprImpl(expr, in_filter_truth_context, kEmptyTables);
}

void
FoldConstantNullExpressionsInPlan(LogicalOperator *op)
{
	if (!op)
		return;
	FoldTablesContext tables;
	CollectUnsafeSingleJoinTables(op, tables.unsafe_single_tables, tables.cardinality_unsafe_single_tables);
	CollectNullableJoinTables(op, tables.nullable_join_tables);
	FoldConstantNullExpressionsInSubtree(op, tables);
	std::map<std::pair<size_t, size_t>, core::LogicalType> null_win_outputs;
	CollectNullConstantWindowOutputs(op, tables.unsafe_single_tables, null_win_outputs);
	if (!null_win_outputs.empty() && ReplaceWindowColumnRefsInSubtree(op, null_win_outputs))
		FoldConstantNullExpressionsInSubtree(op, tables);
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
