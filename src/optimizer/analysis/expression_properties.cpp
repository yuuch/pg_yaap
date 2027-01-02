#include "optimizer/analysis/expression_properties.hpp"
#include "expression/expr_compiler.hpp"
#include "expression/expr_executor.hpp"
#include "functions/host_runtime_bridge.hpp"
#include "types/decimal.hpp"
#include "types/temporal_compare.hpp"
#include "types/varnumeric_compare.hpp"

#include "optimizer/analysis/binding_analysis.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <string_view>
#include <utility>

namespace yaap {

namespace {

bool
EqualsIgnoreCaseAscii(std::string_view s, const char *lit) noexcept
{
	if (lit == nullptr)
		return false;
	size_t i = 0;
	for (; i < s.size() && lit[i] != '\0'; ++i)
	{
		unsigned char c = static_cast<unsigned char>(s[i]);
		if (c >= 'A' && c <= 'Z')
			c = static_cast<unsigned char>(c + ('a' - 'A'));
		unsigned char l = static_cast<unsigned char>(lit[i]);
		if (l >= 'A' && l <= 'Z')
			l = static_cast<unsigned char>(l + ('a' - 'A'));
		if (c != l)
			return false;
	}
	return i == s.size() && lit[i] == '\0';
}

bool
IsKnownStringType(core::LogicalType type) noexcept
{
	return type.IsStringLike() ||
		   type.id == core::LogicalTypeId::CHAR1 ||
		   (type.id == core::LogicalTypeId::EXTERNAL &&
			type.physical_type == core::PhysicalType::FIXED_BYTES);
}

std::string
TrimTrailingSpaces(const std::string &s)
{
	size_t end = s.size();
	while (end > 0 && s[end - 1] == ' ')
		--end;
	return s.substr(0, end);
}

bool
CanFoldStaticComparison(const BoundFunctionExpression *fn,
						const BoundConstantExpression *c0,
						const BoundConstantExpression *c1,
						std::string &out_s0,
						std::string &out_s1)
{
	if (fn->return_type.id != core::LogicalTypeId::BOOLEAN)
		return false;
	if (fn->bound_fn.IsValid() && fn->bound_fn.provider != core::FunctionProviderKind::NATIVE)
		return false;
	const core::LogicalType types[4] = {
		fn->children[0]->return_type,
		fn->children[1]->return_type,
		c0->return_type,
		c1->return_type,
	};
	for (const auto &t : types)
	{
		if ((t.IsStringLike() || t.id == core::LogicalTypeId::EXTERNAL || t.IsNested()) &&
			!t.SupportsByteHashEq())
		{
			return false;
		}
	}
	const bool trim0 = fn->children[0]->return_type.TrimsTrailingSpaces() ||
					   c0->return_type.TrimsTrailingSpaces();
	const bool trim1 = fn->children[1]->return_type.TrimsTrailingSpaces() ||
					   c1->return_type.TrimsTrailingSpaces();
	out_s0 = trim0 ? TrimTrailingSpaces(c0->Text()) : c0->Text();
	out_s1 = trim1 ? TrimTrailingSpaces(c1->Text()) : c1->Text();
	return true;
}

bool
IsNeverTrueNullState(NullEvalState s) noexcept
{
	return s == NullEvalState::ALWAYS_NULL ||
		   s == NullEvalState::ALWAYS_FALSE ||
		   s == NullEvalState::NEVER_TRUE;
}

bool
IsAlwaysNonNullState(NullEvalState s) noexcept
{
	return s == NullEvalState::ALWAYS_TRUE ||
		   s == NullEvalState::ALWAYS_FALSE ||
		   s == NullEvalState::ALWAYS_NON_NULL;
}

}  // namespace

bool
IsNullConstantExpr(const Expression *expr) noexcept
{
	if (expr == nullptr || expr->type != ExpressionType::BOUND_CONSTANT)
		return false;
	return static_cast<const BoundConstantExpression *>(expr)->IsNull();
}

bool
IsNanConstant(const BoundConstantExpression *c) noexcept
{
	if (c == nullptr || c->IsNull())
		return false;
	if (c->val.HasFloat64() && std::isnan(c->val.GetFloat64()))
		return true;
	if (c->return_type.id == core::LogicalTypeId::DECIMAL)
	{
		if (c->val.HasInt128() &&
			core::DecimalClassify(c->val.GetInt128()) == core::DecimalSpecial::kNaN)
			return true;
		if (c->val.HasInt64() &&
			core::DecimalClassify(c->val.GetInt64()) == core::DecimalSpecial::kNaN)
			return true;
	}
	if (c->return_type.id == core::LogicalTypeId::VARNUMERIC && c->val.HasRawBytes())
	{
		const auto &b = c->val.GetRawBytes();
		if (core::IsVarNumericNaNBytes(b.data(), static_cast<uint32_t>(b.size())))
			return true;
	}
	return EqualsIgnoreCaseAscii(c->Text(), "nan");
}

bool
TryGetBoolConstantValue(const Expression *expr, bool &out) noexcept
{
	if (expr == nullptr || expr->type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const BoundConstantExpression *>(expr);
	if (c->IsNull() || c->return_type.id != core::LogicalTypeId::BOOLEAN)
		return false;
	if (c->val.HasInt64())
	{
		out = (c->val.GetInt64() != 0);
		return true;
	}
	const std::string &t = c->Text();
	if (t == "true" || t == "TRUE" || t == "t" || t == "1")
	{
		out = true;
		return true;
	}
	if (t == "false" || t == "FALSE" || t == "f" || t == "0")
	{
		out = false;
		return true;
	}
	return false;
}

bool
TryParseStrictInt64(const std::string &s, int64_t &out) noexcept
{
	if (s.empty())
		return false;
	size_t start = 0;
	if (s[0] == '-')
	{
		if (s.size() == 1)
			return false;
		start = 1;
	}
	for (size_t i = start; i < s.size(); ++i)
	{
		if (!std::isdigit(static_cast<unsigned char>(s[i])))
			return false;
	}
	char *end = nullptr;
	errno = 0;
	const long long val = std::strtoll(s.c_str(), &end, 10);
	if (errno != 0 || end == nullptr || *end != '\0')
		return false;
	out = static_cast<int64_t>(val);
	return true;
}

bool
TryExtractConstNonNegInt64(const Expression *expr, int64_t &out) noexcept
{
	if (expr == nullptr || expr->type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const BoundConstantExpression *>(expr);
	if (c->IsNull())
		return false;
	if (c->val.HasInt64())
	{
		out = c->val.GetInt64();
		return out >= 0;
	}
	const std::string &s = c->Text();
	if (s.empty())
		return false;
	for (unsigned char ch : s)
	{
		if (!std::isdigit(ch))
			return false;
	}
	char *end = nullptr;
	errno = 0;
	const long long parsed = std::strtoll(s.c_str(), &end, 10);
	if (errno != 0 || end == s.c_str() || (end != nullptr && *end != '\0') || parsed < 0)
		return false;
	out = static_cast<int64_t>(parsed);
	return true;
}

bool
IsZeroOrNullOffsetExpr(const Expression *expr) noexcept
{
	if (expr == nullptr)
		return true;
	if (expr->type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const BoundConstantExpression *>(expr);
	if (c->IsNull())
		return true;
	int64_t v = -1;
	return TryExtractConstNonNegInt64(expr, v) && v == 0;
}

bool
IsConstFalseOrNullFilterExpr(const Expression *expr) noexcept
{
	if (expr == nullptr || expr->type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const BoundConstantExpression *>(expr);
	if (c->IsNull())
		return true;
	if (c->return_type.id == core::LogicalTypeId::BOOLEAN)
	{
		if (c->val.HasInt64())
			return c->val.GetInt64() == 0;
		const std::string &t = c->Text();
		return t == "false" || t == "FALSE" || t == "f" || t == "0";
	}
	return false;
}

bool
ExprListHasConstFalseOrNull(const std::vector<std::unique_ptr<Expression>> &exprs) noexcept
{
	for (const auto &e : exprs)
	{
		if (IsConstFalseOrNullFilterExpr(e.get()))
			return true;
	}
	return false;
}

const BoundConstantExpression *
UnwrapConstantExpr(const Expression *expr) noexcept
{
	while (expr != nullptr)
	{
		if (expr->type == ExpressionType::BOUND_CONSTANT)
			return static_cast<const BoundConstantExpression *>(expr);
		if (expr->type == ExpressionType::BOUND_CAST)
		{
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			const auto kid = cast->bound_fn.native_kernel_id;
			if (kid == core::NativeKernelId::kCastReinterpret ||
				kid == core::NativeKernelId::kCastBpcharTrim)
			{
				expr = cast->child.get();
				continue;
			}
			if (cast->child &&
				cast->child->return_type.IsIntegral() &&
				cast->return_type.IsIntegral() &&
				cast->child->return_type.id != core::LogicalTypeId::BOOLEAN &&
				cast->return_type.id != core::LogicalTypeId::BOOLEAN)
			{
				const auto src_id = cast->child->return_type.id;
				const auto dst_id = cast->return_type.id;
				const bool widening =
					(dst_id == core::LogicalTypeId::BIGINT) ||
					(dst_id == core::LogicalTypeId::INTEGER &&
					 (src_id == core::LogicalTypeId::TINYINT ||
					  src_id == core::LogicalTypeId::SMALLINT ||
					  src_id == core::LogicalTypeId::INTEGER)) ||
					(dst_id == core::LogicalTypeId::SMALLINT &&
					 (src_id == core::LogicalTypeId::TINYINT ||
					  src_id == core::LogicalTypeId::SMALLINT));
				if (widening)
				{
					expr = cast->child.get();
					continue;
				}
			}
			return nullptr;
		}
		if (expr->type == ExpressionType::BOUND_FUNCTION)
		{
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (core::IsTransparentCastExprNode(fn) && fn->return_type.IsStringLike())
			{
				expr = fn->children[0].get();
				continue;
			}
		}
		return nullptr;
	}
	return nullptr;
}

bool
IsExpressionStaticallyTrue(const Expression *expr)
{
	if (expr == nullptr)
		return false;
	if (expr->type == ExpressionType::BOUND_CONSTANT)
	{
		bool bval = false;
		return TryGetBoolConstantValue(expr, bval) && bval;
	}
	if (expr->type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
	if (fn->function_name != "=" || fn->children.size() != 2)
		return false;
	const auto *c0 = UnwrapConstantExpr(fn->children[0].get());
	const auto *c1 = UnwrapConstantExpr(fn->children[1].get());
	if (!c0 || !c1 || c0->IsNull() || c1->IsNull() ||
		IsNanConstant(c0) || IsNanConstant(c1))
	{
		return false;
	}
	std::string s0, s1;
	if (!CanFoldStaticComparison(fn, c0, c1, s0, s1))
		return false;
	return s0 == s1;
}

bool
IsExpressionStaticallyFalse(const Expression *expr)
{
	if (expr == nullptr)
		return false;
	if (expr->type == ExpressionType::BOUND_CONSTANT)
		return IsConstFalseOrNullFilterExpr(expr);
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
		if (conj->conjunction_kind == ConjunctionKind::AND)
		{
			for (const auto &ch : conj->children)
			{
				if (IsExpressionStaticallyFalse(ch.get()))
					return true;
			}
			return false;
		}
		if (conj->conjunction_kind == ConjunctionKind::OR && !conj->children.empty())
		{
			for (const auto &ch : conj->children)
			{
				if (!IsExpressionStaticallyFalse(ch.get()))
					return false;
			}
			return true;
		}
		return false;
	}
	if (expr->type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
	if (fn->children.size() != 2)
		return false;
	if ((fn->function_name == "<" || fn->function_name == ">" ||
		 fn->function_name == "<>" || fn->function_name == "!=") &&
		fn->children[0] && fn->children[1] &&
		fn->children[0]->return_type.ExactEquals(fn->children[1]->return_type) &&
		fn->bound_fn.IsValid() &&
		fn->bound_fn.provider == core::FunctionProviderKind::NATIVE)
	{
		auto unwrap_col_ref = [](const Expression *e) -> const BoundColumnRefExpression * {
			while (e && e->type == ExpressionType::BOUND_CAST)
			{
				const auto *cast = static_cast<const BoundCastExpression *>(e);
				if (cast->bound_fn.native_kernel_id == core::NativeKernelId::kCastReinterpret)
				{
					e = cast->child.get();
					continue;
				}
				break;
			}
			return (e && e->type == ExpressionType::BOUND_COLUMN_REF)
				? static_cast<const BoundColumnRefExpression *>(e)
				: nullptr;
		};
		const auto *r0 = unwrap_col_ref(fn->children[0].get());
		const auto *r1 = unwrap_col_ref(fn->children[1].get());
		if (r0 && r1 && r0->binding == r1->binding)
			return true;
	}
	const auto *c0 = UnwrapConstantExpr(fn->children[0].get());
	const auto *c1 = UnwrapConstantExpr(fn->children[1].get());
	if (!c0 || !c1 || c0->IsNull() || c1->IsNull() ||
		IsNanConstant(c0) || IsNanConstant(c1))
	{
		return false;
	}
	std::string s0, s1;
	if (!CanFoldStaticComparison(fn, c0, c1, s0, s1))
		return false;
	if (fn->function_name == "=")
	{
		auto extract_int64 = [](const BoundConstantExpression *c, int64_t &out) noexcept -> bool {
			if (c->return_type.IsIntegral() &&
				c->return_type.id != core::LogicalTypeId::HUGEINT &&
				c->val.HasInt64())
			{
				out = c->val.GetInt64();
				return true;
			}
			return TryParseStrictInt64(c->Text(), out);
		};
		int64_t v0 = 0, v1 = 0;
		if (extract_int64(c0, v0) && extract_int64(c1, v1))
			return v0 != v1;
		const bool both_string_types =
			IsKnownStringType(c0->return_type) && IsKnownStringType(c1->return_type);
		if (both_string_types)
			return s0 != s1;
		if (c0->return_type.id == core::LogicalTypeId::INTERVAL &&
			c1->return_type.id == core::LogicalTypeId::INTERVAL &&
			c0->val.HasRawBytes() && c1->val.HasRawBytes())
		{
			const auto &b0 = c0->val.GetRawBytes();
			const auto &b1 = c1->val.GetRawBytes();
			if (b0.size() == 16 && b1.size() == 16)
				return core::CompareIntervalBytes(b0.data(), 16, b1.data(), 16) != 0;
		}
		if (c0->return_type.id == core::LogicalTypeId::TIMETZ &&
			c1->return_type.id == core::LogicalTypeId::TIMETZ &&
			c0->val.HasRawBytes() && c1->val.HasRawBytes())
		{
			const auto &b0 = c0->val.GetRawBytes();
			const auto &b1 = c1->val.GetRawBytes();
			if (b0.size() >= 12 && b1.size() >= 12)
				return core::CompareTimetzBytes(b0.data(), static_cast<uint32_t>(b0.size()),
												b1.data(), static_cast<uint32_t>(b1.size())) != 0;
		}
		if (c0->return_type.id == c1->return_type.id)
		{
			if ((c0->return_type.id == core::LogicalTypeId::DATE ||
				 c0->return_type.id == core::LogicalTypeId::TIME ||
				 c0->return_type.id == core::LogicalTypeId::TIMESTAMP ||
				 c0->return_type.id == core::LogicalTypeId::TIMESTAMPTZ ||
				 c0->return_type.id == core::LogicalTypeId::BOOLEAN) &&
				c0->val.HasInt64() && c1->val.HasInt64())
			{
				return c0->val.GetInt64() != c1->val.GetInt64();
			}
			if (c0->return_type.id == core::LogicalTypeId::UUID)
				return s0 != s1;
		}
		return false;
	}
	if (fn->function_name == "<>" || fn->function_name == "!=")
		return s0 == s1;
	return false;
}

bool
HasContradictoryConjuncts(const std::vector<std::unique_ptr<Expression>> &exprs)
{
	struct ColIntBounds {
		bool has_eq = false;
		int64_t eq_val = 0;
		bool has_min = false;
		int64_t min_incl = 0;
		bool has_max = false;
		int64_t max_incl = 0;
		std::vector<int64_t> ne_vals;
	};
	struct ColStrBounds {
		bool has_eq = false;
		std::string eq_val;
		std::vector<std::string> ne_vals;
	};
	std::map<std::pair<size_t, size_t>, ColIntBounds> int_bounds;
	std::map<std::pair<size_t, size_t>, ColStrBounds> str_bounds;

	std::function<bool(const Expression *)> visit = [&](const Expression *e) -> bool {
		if (!e)
			return false;
		if (IsExpressionStaticallyFalse(e))
			return true;
		if (e->type == ExpressionType::BOUND_CONJUNCTION)
		{
			const auto *conj = static_cast<const BoundConjunctionExpression *>(e);
			if (conj->conjunction_kind == ConjunctionKind::AND)
			{
				for (const auto &ch : conj->children)
				{
					if (visit(ch.get()))
						return true;
				}
			}
			return false;
		}
		if (e->type != ExpressionType::BOUND_FUNCTION)
			return false;
		const auto *fn = static_cast<const BoundFunctionExpression *>(e);
		if (fn->children.size() != 2 || !fn->children[0] || !fn->children[1])
			return false;
		const BoundColumnRefExpression *col = nullptr;
		const BoundConstantExpression *con = nullptr;
		std::string op = fn->function_name;
		if (fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF)
		{
			col = static_cast<const BoundColumnRefExpression *>(fn->children[0].get());
			con = UnwrapConstantExpr(fn->children[1].get());
		}
		else if (fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF)
		{
			col = static_cast<const BoundColumnRefExpression *>(fn->children[1].get());
			con = UnwrapConstantExpr(fn->children[0].get());
			if (op == "<") op = ">";
			else if (op == "<=") op = ">=";
			else if (op == ">") op = "<";
			else if (op == ">=") op = "<=";
		}
		if (!col || !con || IsNanConstant(con))
			return false;
		if (fn->bound_fn.IsValid() &&
			fn->bound_fn.provider != core::FunctionProviderKind::NATIVE)
		{
			return false;
		}
		if (con->IsNull())
		{
			return op == "=" || op == "<>" || op == "!=" ||
				   op == "<" || op == "<=" || op == ">" || op == ">=";
		}
		const auto key = std::make_pair(col->binding.table_index.index, col->binding.column_index.index);
		if (col->return_type.IsIntegral())
		{
			int64_t cv = 0;
			if (con->return_type.IsIntegral() &&
				con->return_type.id != core::LogicalTypeId::HUGEINT &&
				con->val.HasInt64())
			{
				cv = con->val.GetInt64();
			}
			else if (!TryParseStrictInt64(con->Text(), cv))
			{
				return false;
			}
			auto &b = int_bounds[key];
			if (op == "=")
			{
				if (b.has_eq && b.eq_val != cv) return true;
				b.has_eq = true;
				b.eq_val = cv;
			}
			else if (op == "<>" || op == "!=")
			{
				b.ne_vals.push_back(cv);
			}
			else if (op == "<")
			{
				if (cv == std::numeric_limits<int64_t>::min()) return true;
				b.max_incl = b.has_max ? std::min(b.max_incl, cv - 1) : (cv - 1);
				b.has_max = true;
			}
			else if (op == "<=")
			{
				b.max_incl = b.has_max ? std::min(b.max_incl, cv) : cv;
				b.has_max = true;
			}
			else if (op == ">")
			{
				if (cv == std::numeric_limits<int64_t>::max()) return true;
				b.min_incl = b.has_min ? std::max(b.min_incl, cv + 1) : (cv + 1);
				b.has_min = true;
			}
			else if (op == ">=")
			{
				b.min_incl = b.has_min ? std::max(b.min_incl, cv) : cv;
				b.has_min = true;
			}
			else
			{
				return false;
			}
			if (b.has_min && b.has_max && b.min_incl > b.max_incl) return true;
			if (b.has_eq)
			{
				if ((b.has_min && b.eq_val < b.min_incl) || (b.has_max && b.eq_val > b.max_incl))
					return true;
				for (int64_t nv : b.ne_vals)
				{
					if (nv == b.eq_val) return true;
				}
			}
			if (b.has_min && b.has_max && b.min_incl == b.max_incl)
			{
				for (int64_t nv : b.ne_vals)
				{
					if (nv == b.min_incl) return true;
				}
			}
			return false;
		}
		if (IsKnownStringType(col->return_type) && col->return_type.SupportsByteHashEq() &&
			!col->return_type.TrimsTrailingSpaces() && !con->return_type.TrimsTrailingSpaces())
		{
			auto &b = str_bounds[key];
			if (op == "=")
			{
				if (b.has_eq && b.eq_val != con->Text()) return true;
				b.has_eq = true;
				b.eq_val = con->Text();
			}
			else if (op == "<>" || op == "!=")
			{
				b.ne_vals.push_back(con->Text());
			}
			else
			{
				return false;
			}
			if (b.has_eq)
			{
				for (const auto &nv : b.ne_vals)
				{
					if (nv == b.eq_val) return true;
				}
			}
		}
		return false;
	};

	for (const auto &expr : exprs)
	{
		if (visit(expr.get()))
			return true;
	}
	return false;
}

bool
ExprMayThrow(const Expression *expr) noexcept
{
	if (!expr)
		return false;
	switch (expr->type)
	{
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->bound_fn.IsValid())
			{
				if (fn->bound_fn.provider != core::FunctionProviderKind::NATIVE ||
					fn->bound_fn.properties.can_throw_on_active_row)
				{
					return true;
				}
			}
			for (const auto &ch : fn->children)
			{
				if (ExprMayThrow(ch.get()))
					return true;
			}
			return ExprMayThrow(fn->filter_expr.get());
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			if (!cast->try_cast && cast->bound_fn.IsValid())
			{
				if (cast->bound_fn.provider != core::FunctionProviderKind::NATIVE ||
					cast->bound_fn.properties.can_throw_on_active_row)
				{
					return true;
				}
			}
			return ExprMayThrow(cast->child.get());
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &ch : conj->children)
			{
				if (ExprMayThrow(ch.get()))
					return true;
			}
			return false;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (ExprMayThrow(chk.when_expr.get()) || ExprMayThrow(chk.then_expr.get()))
					return true;
			}
			return ExprMayThrow(c->else_expr.get());
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			if (agg->bound_agg.is_generic_callback ||
				(agg->bound_agg.IsValid() &&
				 !core::IsBoundAggregateKernelNonThrowing(*agg, false)))
			{
				return true;
			}
			for (const auto &ch : agg->children)
			{
				if (ExprMayThrow(ch.get()))
					return true;
			}
			if (ExprMayThrow(agg->filter_expr.get()))
				return true;
			for (const auto &ok : agg->order_by)
			{
				if (ExprMayThrow(ok.expr.get()))
					return true;
			}
			for (const auto &da : agg->direct_args)
			{
				if (ExprMayThrow(da.get()))
					return true;
			}
			return false;
		}
		case ExpressionType::BOUND_LET: {
			const auto *let = static_cast<const BoundLetExpression *>(expr);
			for (const auto &b : let->bindings)
			{
				if (ExprMayThrow(b.get()))
					return true;
			}
			return ExprMayThrow(let->body.get());
		}
		case ExpressionType::BOUND_SUBQUERY:
			return true;
		default:
			return false;
	}
}

bool
IsGuaranteedNonThrowingOptimizerExpr(const Expression *expr) noexcept
{
	return core::IsGuaranteedNonThrowingExpr(
		expr, /*allow_window_ref=*/true, /*allow_single_table_i16_sum_i64=*/false);
}

bool
CanPropagateNativeEquality(const BoundFunctionExpression *fn) noexcept
{
	if (!fn || fn->function_name != "=" || fn->children.size() != 2 ||
		!fn->children[0] || !fn->children[1])
	{
		return false;
	}
	if (fn->bound_fn.IsValid() && !fn->bound_fn.properties.deterministic)
		return false;
	const auto &t0 = fn->children[0]->return_type;
	const auto &t1 = fn->children[1]->return_type;
	if (fn->bound_fn.IsValid() &&
		fn->bound_fn.provider != core::FunctionProviderKind::NATIVE)
	{
		return false;
	}
	if (t0.TrimsTrailingSpaces() != t1.TrimsTrailingSpaces())
		return false;
	if (t0.collation_tag != t1.collation_tag)
		return false;
	for (const auto &ch : fn->children)
	{
		const auto &t = ch->return_type;
		if (t.IsStringLike() && !t.SupportsByteHashEq())
			return false;
	}
	return true;
}

bool
IsBoolNotFunctionExpr(const BoundFunctionExpression *fn) noexcept
{
	if (!fn || fn->children.size() != 1 || fn->winref != 0 || fn->filter_expr != nullptr)
		return false;
	if (fn->bound_fn.IsValid())
	{
		return fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
			   fn->bound_fn.native_kernel_id == core::NativeKernelId::kBoolNot;
	}
	return EqualsIgnoreCaseAscii(fn->function_name, "bool_not") ||
		   EqualsIgnoreCaseAscii(fn->function_name, "not");
}

bool
IsFunctionNonStrict(const BoundFunctionExpression *fn) noexcept
{
	if (!fn)
		return false;
	if (fn->bound_fn.IsValid())
	{
		if (fn->bound_fn.provider == core::FunctionProviderKind::NATIVE)
		{
			return core::IsNativeNonStrictKernel(
				fn->bound_fn.native_kernel_id, fn->bound_fn.bind_data);
		}
		return !fn->bound_fn.properties.default_null_behavior;
	}
	const std::string_view name = fn->function_name;
	return EqualsIgnoreCaseAscii(name, "is_null") ||
		   EqualsIgnoreCaseAscii(name, "is_not_null") ||
		   EqualsIgnoreCaseAscii(name, "is_false") ||
		   EqualsIgnoreCaseAscii(name, "is_not_false") ||
		   EqualsIgnoreCaseAscii(name, "is_distinct") ||
		   EqualsIgnoreCaseAscii(name, "is_not_distinct") ||
		   EqualsIgnoreCaseAscii(name, "coalesce") ||
		   EqualsIgnoreCaseAscii(name, "nullif") ||
		   EqualsIgnoreCaseAscii(name, "and") ||
		   EqualsIgnoreCaseAscii(name, "or") ||
		   EqualsIgnoreCaseAscii(name, "in") ||
		   EqualsIgnoreCaseAscii(name, "not_in") ||
		   EqualsIgnoreCaseAscii(name, "in_const_set");
}

namespace {

bool
ExprIsDeterministicForBoolShortCircuit(const Expression *e) noexcept
{
	if (e == nullptr)
		return true;
	switch (e->type)
	{
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_COLUMN_REF:
		case ExpressionType::BOUND_PARAM:
			return true;
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(e);
			if (cast->bound_fn.IsValid() && !cast->bound_fn.properties.deterministic)
				return false;
			return ExprIsDeterministicForBoolShortCircuit(cast->child.get());
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(e);
			for (const auto &ch : conj->children)
			{
				if (!ExprIsDeterministicForBoolShortCircuit(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(e);
			for (const auto &chk : c->case_checks)
			{
				if (!ExprIsDeterministicForBoolShortCircuit(chk.when_expr.get()) ||
					!ExprIsDeterministicForBoolShortCircuit(chk.then_expr.get()))
				{
					return false;
				}
			}
			return ExprIsDeterministicForBoolShortCircuit(c->else_expr.get());
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(e);
			if (fn->bound_fn.IsValid() && !fn->bound_fn.properties.deterministic)
				return false;
			for (const auto &ch : fn->children)
			{
				if (!ExprIsDeterministicForBoolShortCircuit(ch.get()))
					return false;
			}
			return ExprIsDeterministicForBoolShortCircuit(fn->filter_expr.get());
		}
		case ExpressionType::BOUND_LET: {
			const auto *let = static_cast<const BoundLetExpression *>(e);
			for (const auto &b : let->bindings)
			{
				if (!ExprIsDeterministicForBoolShortCircuit(b.get()))
					return false;
			}
			return ExprIsDeterministicForBoolShortCircuit(let->body.get());
		}
		default:
			return false;
	}
}

}  // namespace

bool
TryEvalStaticBool3Val(const Expression *cond, bool &out_is_null, bool &out_val) noexcept
{
	if (cond == nullptr)
		return false;
	if (cond->type == ExpressionType::BOUND_CONSTANT)
	{
		const auto *c = static_cast<const BoundConstantExpression *>(cond);
		if (c->IsNull())
		{
			out_is_null = true;
			out_val = false;
			return true;
		}
		bool bval = false;
		if (TryGetBoolConstantValue(cond, bval))
		{
			out_is_null = false;
			out_val = bval;
			return true;
		}
		return false;
	}
	if (cond->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(cond);
		if (conj->conjunction_kind == ConjunctionKind::NOT)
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
		const bool is_and = (conj->conjunction_kind == ConjunctionKind::AND);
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
TryEvalStaticBoolWhen(const Expression *cond, bool &out_truth) noexcept
{
	bool is_null = false;
	bool val = false;
	if (!TryEvalStaticBool3Val(cond, is_null, val))
		return false;
	out_truth = (!is_null && val);
	return true;
}

NullEvalState
EvaluateExprUnderNullTables(const Expression *expr, const std::set<size_t> &null_tables)
{
	if (!expr)
		return NullEvalState::UNKNOWN;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *cr = static_cast<const BoundColumnRefExpression *>(expr);
			return null_tables.count(cr->binding.table_index.index) > 0
				? NullEvalState::ALWAYS_NULL
				: NullEvalState::UNKNOWN;
		}
		case ExpressionType::BOUND_CONSTANT: {
			const auto *c = static_cast<const BoundConstantExpression *>(expr);
			if (c->IsNull())
				return NullEvalState::ALWAYS_NULL;
			bool bval = false;
			if (TryGetBoolConstantValue(expr, bval))
				return bval ? NullEvalState::ALWAYS_TRUE : NullEvalState::ALWAYS_FALSE;
			return NullEvalState::ALWAYS_NON_NULL;
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			const NullEvalState cs = EvaluateExprUnderNullTables(cast->child.get(), null_tables);
			if (cs == NullEvalState::ALWAYS_NULL && !cast->try_cast && cast->return_type.IsValid())
				return NullEvalState::ALWAYS_NULL;
			return NullEvalState::UNKNOWN;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			if (conj->conjunction_kind == ConjunctionKind::NOT)
			{
				if (conj->children.size() != 1)
					return NullEvalState::UNKNOWN;
				const NullEvalState cs =
					EvaluateExprUnderNullTables(conj->children[0].get(), null_tables);
				if (cs == NullEvalState::ALWAYS_NULL)
					return NullEvalState::ALWAYS_NULL;
				if (cs == NullEvalState::ALWAYS_FALSE)
					return NullEvalState::ALWAYS_TRUE;
				if (cs == NullEvalState::ALWAYS_TRUE)
					return NullEvalState::ALWAYS_FALSE;
				return NullEvalState::UNKNOWN;
			}
			if (conj->conjunction_kind == ConjunctionKind::AND)
			{
				bool saw_null = false;
				bool saw_never_true = false;
				bool saw_unknown = false;
				for (const auto &ch : conj->children)
				{
					const NullEvalState cs = EvaluateExprUnderNullTables(ch.get(), null_tables);
					if (cs == NullEvalState::ALWAYS_FALSE)
						return NullEvalState::ALWAYS_FALSE;
					if (cs == NullEvalState::ALWAYS_NULL)
						saw_null = true;
					else if (cs == NullEvalState::NEVER_TRUE)
						saw_never_true = true;
					else if (cs == NullEvalState::UNKNOWN)
						saw_unknown = true;
				}
				if (saw_null && !saw_never_true && !saw_unknown)
					return NullEvalState::ALWAYS_NULL;
				if (saw_null || saw_never_true)
					return NullEvalState::NEVER_TRUE;
				return saw_unknown ? NullEvalState::UNKNOWN : NullEvalState::ALWAYS_TRUE;
			}
			if (conj->conjunction_kind == ConjunctionKind::OR && !conj->children.empty())
			{
				bool all_false = true;
				bool all_null = true;
				bool all_never_true = true;
				for (const auto &ch : conj->children)
				{
					const NullEvalState cs = EvaluateExprUnderNullTables(ch.get(), null_tables);
					if (cs == NullEvalState::ALWAYS_TRUE)
						return NullEvalState::ALWAYS_TRUE;
					if (cs != NullEvalState::ALWAYS_FALSE)
						all_false = false;
					if (cs != NullEvalState::ALWAYS_NULL)
						all_null = false;
					if (!IsNeverTrueNullState(cs))
						all_never_true = false;
				}
				if (all_false)
					return NullEvalState::ALWAYS_FALSE;
				if (all_null)
					return NullEvalState::ALWAYS_NULL;
				if (all_never_true)
					return NullEvalState::NEVER_TRUE;
			}
			return NullEvalState::UNKNOWN;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *cs = static_cast<const BoundCaseExpression *>(expr);
			bool any_branch_possible = false;
			bool all_possible_null = true;
			bool all_possible_never_true = true;
			for (const auto &chk : cs->case_checks)
			{
				const NullEvalState ws = EvaluateExprUnderNullTables(chk.when_expr.get(), null_tables);
				if (IsNeverTrueNullState(ws))
					continue;
				const NullEvalState ts = EvaluateExprUnderNullTables(chk.then_expr.get(), null_tables);
				if (ws == NullEvalState::ALWAYS_TRUE)
				{
					if (!any_branch_possible)
						return ts;
					if (ts != NullEvalState::ALWAYS_NULL)
						all_possible_null = false;
					if (!IsNeverTrueNullState(ts))
						all_possible_never_true = false;
					if (all_possible_null)
						return NullEvalState::ALWAYS_NULL;
					if (all_possible_never_true)
						return NullEvalState::NEVER_TRUE;
					return NullEvalState::UNKNOWN;
				}
				any_branch_possible = true;
				if (ts != NullEvalState::ALWAYS_NULL)
					all_possible_null = false;
				if (!IsNeverTrueNullState(ts))
					all_possible_never_true = false;
			}
			const NullEvalState es = cs->else_expr
				? EvaluateExprUnderNullTables(cs->else_expr.get(), null_tables)
				: NullEvalState::ALWAYS_NULL;
			if (!any_branch_possible)
				return es;
			if (es != NullEvalState::ALWAYS_NULL)
				all_possible_null = false;
			if (!IsNeverTrueNullState(es))
				all_possible_never_true = false;
			if (all_possible_null)
				return NullEvalState::ALWAYS_NULL;
			if (all_possible_never_true)
				return NullEvalState::NEVER_TRUE;
			return NullEvalState::UNKNOWN;
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->winref != 0 || fn->filter_expr != nullptr)
				return NullEvalState::UNKNOWN;
			const bool is_bound = fn->bound_fn.IsValid();
			const bool is_native =
				is_bound && fn->bound_fn.provider == core::FunctionProviderKind::NATIVE;
			const core::NativeKernelId kid = is_native
				? fn->bound_fn.native_kernel_id
				: core::NativeKernelId::kNone;
			const std::string_view fname = fn->function_name;
			if (fn->children.size() == 1)
			{
				const NullEvalState a0 = EvaluateExprUnderNullTables(fn->children[0].get(), null_tables);
				if (kid == core::NativeKernelId::kIsNull ||
					(!is_bound && EqualsIgnoreCaseAscii(fname, "is_null")))
				{
					if (a0 == NullEvalState::ALWAYS_NULL)
						return NullEvalState::ALWAYS_TRUE;
					if (IsAlwaysNonNullState(a0))
						return NullEvalState::ALWAYS_FALSE;
					return NullEvalState::UNKNOWN;
				}
				if (kid == core::NativeKernelId::kIsNotNull ||
					(!is_bound && EqualsIgnoreCaseAscii(fname, "is_not_null")))
				{
					if (a0 == NullEvalState::ALWAYS_NULL)
						return NullEvalState::ALWAYS_FALSE;
					if (IsAlwaysNonNullState(a0))
						return NullEvalState::ALWAYS_TRUE;
					return NullEvalState::UNKNOWN;
				}
				if (kid == core::NativeKernelId::kIsFalse ||
					(!is_bound && EqualsIgnoreCaseAscii(fname, "is_false")))
				{
					if (a0 == NullEvalState::ALWAYS_FALSE)
						return NullEvalState::ALWAYS_TRUE;
					if (a0 == NullEvalState::ALWAYS_NULL || a0 == NullEvalState::ALWAYS_TRUE)
						return NullEvalState::ALWAYS_FALSE;
					return NullEvalState::UNKNOWN;
				}
				if (kid == core::NativeKernelId::kIsNotFalse ||
					(!is_bound && EqualsIgnoreCaseAscii(fname, "is_not_false")))
				{
					if (a0 == NullEvalState::ALWAYS_FALSE)
						return NullEvalState::ALWAYS_FALSE;
					if (a0 == NullEvalState::ALWAYS_NULL || a0 == NullEvalState::ALWAYS_TRUE)
						return NullEvalState::ALWAYS_TRUE;
					return NullEvalState::UNKNOWN;
				}
				if (IsBoolNotFunctionExpr(fn))
				{
					if (a0 == NullEvalState::ALWAYS_NULL)
						return NullEvalState::ALWAYS_NULL;
					if (a0 == NullEvalState::ALWAYS_FALSE)
						return NullEvalState::ALWAYS_TRUE;
					if (a0 == NullEvalState::ALWAYS_TRUE)
						return NullEvalState::ALWAYS_FALSE;
					return NullEvalState::UNKNOWN;
				}
			}
			if (kid == core::NativeKernelId::kCoalesce ||
				(!is_bound && EqualsIgnoreCaseAscii(fname, "coalesce")))
			{
				bool all_null = true;
				bool all_never_true = true;
				for (const auto &ch : fn->children)
				{
					const NullEvalState cs = EvaluateExprUnderNullTables(ch.get(), null_tables);
					if (cs == NullEvalState::ALWAYS_NULL)
						continue;
					if (all_null && IsAlwaysNonNullState(cs))
						return cs;
					all_null = false;
					if (!IsNeverTrueNullState(cs))
						all_never_true = false;
				}
				if (all_null)
					return NullEvalState::ALWAYS_NULL;
				if (all_never_true)
					return NullEvalState::NEVER_TRUE;
				return NullEvalState::UNKNOWN;
			}
			const bool is_strict_op_sym =
				fname == "=" || fname == "<>" || fname == "!=" ||
				fname == "<" || fname == "<=" || fname == ">" || fname == ">=";
			const bool is_strict =
				!IsFunctionNonStrict(fn) &&
				(is_bound || is_strict_op_sym);
			if (is_strict)
			{
				for (const auto &ch : fn->children)
				{
					if (EvaluateExprUnderNullTables(ch.get(), null_tables) ==
						NullEvalState::ALWAYS_NULL)
					{
						return NullEvalState::ALWAYS_NULL;
					}
				}
			}
			return NullEvalState::UNKNOWN;
		}
		default:
			return NullEvalState::UNKNOWN;
	}
}

bool
FiltersRejectNullTables(const std::vector<std::unique_ptr<Expression>> &filters,
						const std::set<size_t> &null_tables)
{
	if (null_tables.empty())
		return false;
	for (const auto &f : filters)
	{
		if (IsNeverTrueNullState(EvaluateExprUnderNullTables(f.get(), null_tables)))
			return true;
	}
	return false;
}

bool
ExpressionReferencesOnlyAllowedTables(const Expression *expression,
									  const std::set<size_t> &allowed_tables)
{
	if (!expression)
		return true;
	std::set<size_t> referenced_tables;
	CollectReferencedTables(expression, referenced_tables);
	for (auto table_index : referenced_tables)
	{
		if (allowed_tables.find(table_index) == allowed_tables.end())
			return false;
	}
	return true;
}

bool
ExpressionReferencesAnyAllowedTable(const Expression *expression,
									const std::set<size_t> &allowed_tables)
{
	if (!expression || allowed_tables.empty())
		return false;
	std::set<size_t> referenced_tables;
	CollectReferencedTables(expression, referenced_tables);
	for (auto table_index : referenced_tables)
	{
		if (allowed_tables.find(table_index) != allowed_tables.end())
			return true;
	}
	return false;
}

bool
ExpressionsReferenceOnlyAllowedTables(
	const std::vector<std::unique_ptr<Expression>> &expressions,
	const std::set<size_t> &allowed_tables)
{
	for (const auto &expression : expressions)
	{
		if (!ExpressionReferencesOnlyAllowedTables(expression.get(), allowed_tables))
			return false;
	}
	return true;
}

namespace {

bool
ExtractFoldedRow0Value(const core::ColumnVector &col,
					   const core::LogicalType &target_lt,
					   core::Value &out_val)
{
	if (!col.is_active() || !target_lt.IsValid())
		return false;
	if (col.IsNull(0))
	{
		out_val = core::Value::Null(target_lt);
		return true;
	}
	const core::PhysicalType bank = target_lt.StoragePhysicalType();
	if (col.ptype() != bank)
		return false;

	switch (bank)
	{
		case core::PhysicalType::INT8: {
			const uint8_t v = col.GetValue<uint8_t>(0);
			if (target_lt.id == core::LogicalTypeId::BOOLEAN)
			{
				out_val = core::Value::Boolean(v != 0, (v != 0) ? "true" : "false");
				out_val.SetType(target_lt);
				return true;
			}
			if (target_lt.id == core::LogicalTypeId::TINYINT)
			{
				out_val = core::Value::Tinyint(static_cast<int8_t>(v));
				out_val.SetType(target_lt);
				return true;
			}
			if (target_lt.id == core::LogicalTypeId::CHAR1)
			{
				out_val = core::Value::SingleByteChar(v);
				out_val.SetType(target_lt);
				return true;
			}
			if (target_lt.id == core::LogicalTypeId::BPCHAR && target_lt.IsSingleByteChar())
			{
				std::string bytes(1, static_cast<char>(v));
				out_val = core::Value::Varchar(std::move(bytes), target_lt);
				out_val.SetInt64(static_cast<int64_t>(v));
				return true;
			}
			out_val = core::Value::Tinyint(static_cast<int8_t>(v));
			out_val.SetType(target_lt);
			return true;
		}
		case core::PhysicalType::INT16: {
			const int16_t v = col.GetValue<int16_t>(0);
			out_val = core::Value::Smallint(v);
			out_val.SetType(target_lt);
			return true;
		}
		case core::PhysicalType::INT32: {
			const int32_t v = col.GetValue<int32_t>(0);
			out_val = (target_lt.id == core::LogicalTypeId::DATE)
				? core::Value::Date(v)
				: core::Value::Integer(v);
			out_val.SetType(target_lt);
			return true;
		}
		case core::PhysicalType::UINT32: {
			const uint32_t v = col.GetValue<uint32_t>(0);
			out_val = core::Value::UInteger(v);
			out_val.SetType(target_lt);
			return true;
		}
		case core::PhysicalType::INT64: {
			const int64_t v = col.GetValue<int64_t>(0);
			if (target_lt.id == core::LogicalTypeId::DECIMAL)
				out_val = core::Value::Decimal(v, target_lt.precision, target_lt.scale);
			else if (target_lt.id == core::LogicalTypeId::TIME)
				out_val = core::Value::Time(v);
			else if (target_lt.id == core::LogicalTypeId::TIMESTAMP)
				out_val = core::Value::Timestamp(v);
			else if (target_lt.id == core::LogicalTypeId::TIMESTAMPTZ)
				out_val = core::Value::Timestamptz(v);
			else
				out_val = core::Value::Bigint(v);
			out_val.SetType(target_lt);
			return true;
		}
		case core::PhysicalType::INT128: {
			const core::NumericWideInt v = col.GetValue<core::NumericWideInt>(0);
			if (target_lt.id == core::LogicalTypeId::DECIMAL)
				out_val = core::Value::DecimalWide(v, target_lt.precision, target_lt.scale);
			else
				out_val = core::Value::Hugeint(v);
			out_val.SetType(target_lt);
			return true;
		}
		case core::PhysicalType::FLOAT32: {
			const float v = col.GetValue<float>(0);
			out_val = core::Value::Float(v);
			out_val.SetType(target_lt);
			return true;
		}
		case core::PhysicalType::FLOAT64: {
			const double v = col.GetValue<double>(0);
			out_val = core::Value::Double(v);
			out_val.SetType(target_lt);
			return true;
		}
		case core::PhysicalType::STRING: {
			static constexpr uint32_t kMaxFoldedConstBytes = 4096;
			const core::YaapStringView sv = col.GetStringRef(0);
			if (sv.size() > kMaxFoldedConstBytes)
				return false;
			if (target_lt.physical_type == core::PhysicalType::FIXED_BYTES &&
				target_lt.fixed_byte_len > 0 &&
				sv.size() != target_lt.fixed_byte_len)
			{
				return false;
			}
			std::string bytes(sv.data() != nullptr ? sv.data() : "", sv.size());
			if (target_lt.id == core::LogicalTypeId::VARCHAR ||
				target_lt.id == core::LogicalTypeId::BPCHAR)
			{
				out_val = core::Value::Varchar(std::move(bytes), target_lt);
			}
			else if (target_lt.id == core::LogicalTypeId::VARBINARY)
			{
				out_val = core::Value::Varbinary(std::move(bytes));
				out_val.SetType(target_lt);
			}
			else
			{
				out_val = core::Value::FixedBytes(std::move(bytes), target_lt);
			}
			return true;
		}
		default:
			return false;
	}
}

}  // namespace

bool
TryEvaluateConstantExpr(const Expression *expr,
						core::Value &out_val,
						bool *out_numeric_overflow)
{
	if (out_numeric_overflow != nullptr)
		*out_numeric_overflow = false;
	if (!expr || !expr->return_type.IsValid())
		return false;
	const core::LogicalType target_lt = expr->return_type;
	core::ExprProgram program;
	core::ExprCompileResult compiled{};
	uint16_t next_out_slot = 0;
	try
	{
		const std::vector<core::ExprInputColumn> no_inputs;
		if (!core::CompileExpr(expr, program, next_out_slot, no_inputs, nullptr, compiled,
							   /*force_new_output_slot=*/true))
		{
			return false;
		}
		if (!compiled.type.IsValid() ||
			compiled.type.id != target_lt.id ||
			compiled.type.StoragePhysicalType() != target_lt.StoragePhysicalType() ||
			compiled.type.TrimsTrailingSpaces() != target_lt.TrimsTrailingSpaces())
		{
			return false;
		}
		if (target_lt.id == core::LogicalTypeId::DECIMAL &&
			compiled.type.scale != target_lt.scale)
		{
			return false;
		}
	}
	catch (const std::bad_alloc &)
	{
		throw;
	}
	catch (const std::exception &)
	{
		return false;
	}

	const core::HostRuntimeBridge *bridge = core::GetHostRuntimeBridge();
	bool needs_host_sandbox = false;
	for (const auto &fb : program.FuncBindingsView())
	{
		if (fb.provider == core::FunctionProviderKind::HOST_ADAPTER)
		{
			needs_host_sandbox = true;
			break;
		}
	}
	if (!needs_host_sandbox)
	{
		for (const auto &st : program.StepsView())
		{
			if (st.out.type.collation_tag != 0)
			{
				needs_host_sandbox = true;
				break;
			}
			const uint8_t n_in =
				st.n_args < core::kExprStepInlineArgs ? st.n_args : core::kExprStepInlineArgs;
			for (uint8_t i = 0; i < n_in; ++i)
			{
				if (st.inline_args[i].type.collation_tag != 0)
				{
					needs_host_sandbox = true;
					break;
				}
			}
			if (needs_host_sandbox)
				break;
		}
	}
	if (!needs_host_sandbox)
	{
		for (const auto &op : program.ExtraArgsView())
		{
			if (op.type.collation_tag != 0)
			{
				needs_host_sandbox = true;
				break;
			}
		}
	}

	auto run_eval = [&](void *bind_mcxt, void *scratch_mcxt) -> bool {
		struct ScopedResolvedBindingsCleanup {
			core::ExprProgram &prog;
			~ScopedResolvedBindingsCleanup() noexcept { prog.ClearResolvedBindings(); }
		} bindings_cleanup{program};
		program.ResolveBindings(bridge, bind_mcxt);

		const core::ChunkAllocatorOps *alloc_ops = core::GetDefaultChunkAllocatorOps();
		core::DataChunk<core::kDefaultChunkCapacity> chunk(alloc_ops, bind_mcxt);
		if (next_out_slot > 0)
			chunk.EnsureColumnSlots(next_out_slot);
		chunk.count = 1;
		core::ExprScratchBank scratch(alloc_ops, bind_mcxt);
		const uint16_t scratch_slots = program.ComputeMaxScratchSlots();
		if (scratch_slots > 0)
			scratch.ReserveSlots(scratch_slots);
		core::EvalBatchArena arena(chunk, &scratch);
		core::EvalBatch batch{};
		batch.physical_count = 1;
		batch.has_selection = false;
		batch.arena = &arena;
		core::EvalCtx ctx{};
		ctx.mask_frame_pool = &scratch.mask_frame_pool;
		ctx.host_scratch_context = scratch_mcxt;
		ctx.decimal_special_seen = true;

		uint32_t dec_special_flag = 1;
		core::decimal_special::ScopedAttach dec_guard(&dec_special_flag);
		core::ExprExecutor::Execute(ctx, batch, program);

		return ExtractFoldedRow0Value(arena.Col(compiled.slot), target_lt, out_val);
	};

	if (needs_host_sandbox)
	{
		if (bridge == nullptr)
			return false;
		return bridge->RunSandboxedConstantEval(run_eval, out_numeric_overflow);
	}

	try
	{
		return run_eval(nullptr, nullptr);
	}
	catch (const core::CoreEvalError &e)
	{
		if (out_numeric_overflow != nullptr &&
			e.code() == core::CoreErrorCode::NUMERIC_OUT_OF_RANGE)
		{
			*out_numeric_overflow = true;
		}
		return false;
	}
	catch (const std::bad_alloc &)
	{
		throw;
	}
	catch (const std::exception &)
	{
		return false;
	}
}

bool
ConstantDecimalExprOverflows128Bit(const Expression &expr)
{
	if (expr.type == ExpressionType::BOUND_FUNCTION)
	{
		const auto &fn = static_cast<const BoundFunctionExpression &>(expr);
		if (fn.winref != 0 || fn.filter_expr != nullptr ||
			!fn.bound_fn.IsValid() ||
			fn.return_type.id != core::LogicalTypeId::DECIMAL ||
			fn.children.empty())
		{
			return false;
		}
		if (!fn.bound_fn.properties.deterministic ||
			(fn.bound_fn.properties.env_deps &
			 (core::kFuncEnvDepSessionGuc | core::kFuncEnvDepTimezone)) != 0)
		{
			return false;
		}
		if (fn.bound_fn.IsNative())
		{
			const auto kid = fn.bound_fn.native_kernel_id;
			if (kid != core::NativeKernelId::kAddDec &&
				kid != core::NativeKernelId::kSubDec &&
				kid != core::NativeKernelId::kMulDec &&
				kid != core::NativeKernelId::kDivDec &&
				kid != core::NativeKernelId::kModDec &&
				kid != core::NativeKernelId::kNegDec &&
				kid != core::NativeKernelId::kAbsDec &&
				kid != core::NativeKernelId::kRoundDec &&
				kid != core::NativeKernelId::kFloorDec &&
				kid != core::NativeKernelId::kCeilDec)
			{
				return false;
			}
		}
		else if (fn.bound_fn.IsHost())
		{
			if (!fn.return_type.IsUnconstrainedDecimal() ||
				core::GetHostRuntimeBridge() == nullptr)
			{
				return false;
			}
		}
		else
		{
			return false;
		}
		for (const auto &ch : fn.children)
		{
			if (!ch || ch->type != ExpressionType::BOUND_CONSTANT ||
				static_cast<const BoundConstantExpression *>(ch.get())->IsNull())
			{
				return false;
			}
		}
		core::Value dummy;
		bool overflowed = false;
		(void) TryEvaluateConstantExpr(&fn, dummy, &overflowed);
		return overflowed;
	}

	if (expr.type == ExpressionType::BOUND_CAST)
	{
		const auto &cast = static_cast<const BoundCastExpression &>(expr);
		if (cast.try_cast || !cast.bound_fn.IsValid() ||
			cast.return_type.id != core::LogicalTypeId::DECIMAL ||
			!cast.return_type.IsUnconstrainedDecimal() ||
			!cast.child || cast.child->type != ExpressionType::BOUND_CONSTANT ||
			static_cast<const BoundConstantExpression *>(cast.child.get())->IsNull())
		{
			return false;
		}
		if (cast.bound_fn.IsNative() &&
			cast.bound_fn.bind_data.AsNumericTypmodPrecision() >= 1)
		{
			return false;
		}
		if (!cast.bound_fn.properties.deterministic ||
			(cast.bound_fn.properties.env_deps &
			 (core::kFuncEnvDepSessionGuc | core::kFuncEnvDepTimezone)) != 0 ||
			(cast.bound_fn.IsHost() && core::GetHostRuntimeBridge() == nullptr))
		{
			return false;
		}
		core::Value dummy;
		bool overflowed = false;
		(void) TryEvaluateConstantExpr(&cast, dummy, &overflowed);
		return overflowed;
	}

	return false;
}

bool
IsSingleEvalSafeForDuplicateInlining(const Expression *e, int depth) noexcept
{
	if (!e || depth > 24)
		return false;
	switch (e->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_PARAM:
		case ExpressionType::BOUND_SQL_VALUE:
			return true;
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(e);
			if (cast->bound_fn.IsValid() && !cast->bound_fn.properties.deterministic &&
				(cast->bound_fn.properties.env_deps & core::kFuncEnvDepSessionGuc) == 0)
			{
				return false;
			}
			return IsSingleEvalSafeForDuplicateInlining(cast->child.get(), depth + 1);
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(e);
			if (fn->winref != 0 ||
				(fn->bound_fn.IsValid() && !fn->bound_fn.properties.deterministic &&
				 (fn->bound_fn.properties.env_deps & core::kFuncEnvDepSessionGuc) == 0))
			{
				return false;
			}
			for (const auto &ch : fn->children)
			{
				if (!IsSingleEvalSafeForDuplicateInlining(ch.get(), depth + 1))
					return false;
			}
			return !fn->filter_expr ||
				   IsSingleEvalSafeForDuplicateInlining(fn->filter_expr.get(), depth + 1);
		}
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(e)->children)
			{
				if (!IsSingleEvalSafeForDuplicateInlining(ch.get(), depth + 1))
					return false;
			}
			return true;
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(e);
			for (const auto &chk : c->case_checks)
			{
				if (!IsSingleEvalSafeForDuplicateInlining(chk.when_expr.get(), depth + 1) ||
					!IsSingleEvalSafeForDuplicateInlining(chk.then_expr.get(), depth + 1))
				{
					return false;
				}
			}
			return !c->else_expr ||
				   IsSingleEvalSafeForDuplicateInlining(c->else_expr.get(), depth + 1);
		}
		default:
			return false;
	}
}

namespace {

bool
HasInjectiveSetopEquality(const core::LogicalType &lt) noexcept
{
	return lt.IsValid() &&
		   lt.SupportsByteHashEq() &&
		   !lt.TrimsTrailingSpaces() &&
		   !lt.IsFloatingPoint() &&
		   lt.id != core::LogicalTypeId::VARNUMERIC &&
		   lt.id != core::LogicalTypeId::INTERVAL &&
		   lt.id != core::LogicalTypeId::EXTERNAL &&
		   !lt.IsNested();
}

}  // namespace

bool
ExpressionUsesOnlyInjectiveEqualityColumns(const Expression *expr) noexcept
{
	if (!expr)
		return false;
	switch (expr->type)
	{
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_PARAM:
		case ExpressionType::BOUND_SQL_VALUE:
			return true;
		case ExpressionType::BOUND_COLUMN_REF:
			return HasInjectiveSetopEquality(expr->return_type);
		case ExpressionType::BOUND_CAST:
			return ExpressionUsesOnlyInjectiveEqualityColumns(
				static_cast<const BoundCastExpression *>(expr)->child.get());
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &ch : conj->children)
			{
				if (!ExpressionUsesOnlyInjectiveEqualityColumns(ch.get()))
					return false;
			}
			return !conj->children.empty();
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (!ExpressionUsesOnlyInjectiveEqualityColumns(chk.when_expr.get()) ||
					!ExpressionUsesOnlyInjectiveEqualityColumns(chk.then_expr.get()))
				{
					return false;
				}
			}
			return !c->else_expr ||
				   ExpressionUsesOnlyInjectiveEqualityColumns(c->else_expr.get());
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->winref != 0 || fn->filter_expr != nullptr)
				return false;
			for (const auto &ch : fn->children)
			{
				if (!ExpressionUsesOnlyInjectiveEqualityColumns(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_LET: {
			const auto *let = static_cast<const BoundLetExpression *>(expr);
			for (const auto &b : let->bindings)
			{
				if (!ExpressionUsesOnlyInjectiveEqualityColumns(b.get()))
					return false;
			}
			return ExpressionUsesOnlyInjectiveEqualityColumns(let->body.get());
		}
		default:
			return false;
	}
}

bool
IsSafeSetopPushFilter(const Expression *expr)
{
	if (!expr || !IsGuaranteedNonThrowingOptimizerExpr(expr) ||
		!IsSingleEvalSafeForDuplicateInlining(expr))
	{
		return false;
	}
	if (ExpressionUsesOnlyInjectiveEqualityColumns(expr))
		return true;
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
		for (const auto &ch : conj->children)
		{
			if (!IsSafeSetopPushFilter(ch.get()))
				return false;
		}
		return !conj->children.empty();
	}
	if (expr->type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
	if (fn->winref != 0 || fn->filter_expr != nullptr ||
		(fn->bound_fn.IsValid() && !fn->bound_fn.IsNative()))
	{
		return false;
	}
	auto is_leaf_col_or_const = [](const Expression *op) -> bool {
		if (!op)
			return false;
		if (op->type == ExpressionType::BOUND_CONSTANT ||
			op->type == ExpressionType::BOUND_PARAM ||
			op->type == ExpressionType::BOUND_SQL_VALUE)
			return true;
		if (op->type == ExpressionType::BOUND_COLUMN_REF)
		{
			const auto &lt = op->return_type;
			if (lt.IsStringLike() && !lt.SupportsByteHashEq())
				return false;
			return true;
		}
		return false;
	};
	if (fn->children.size() == 1 &&
		(fn->function_name == "is_null" || fn->function_name == "is_not_null"))
	{
		return is_leaf_col_or_const(fn->children[0].get());
	}
	if (fn->children.size() == 2 &&
		(fn->function_name == "=" || fn->function_name == "<>" || fn->function_name == "!=" ||
		 fn->function_name == "<" || fn->function_name == "<=" ||
		 fn->function_name == ">" || fn->function_name == ">="))
	{
		return is_leaf_col_or_const(fn->children[0].get()) &&
			   is_leaf_col_or_const(fn->children[1].get());
	}
	return false;
}

}  // namespace yaap
