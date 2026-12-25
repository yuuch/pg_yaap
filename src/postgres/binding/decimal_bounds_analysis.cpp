#include "postgres/binding/decimal_bounds_analysis.hpp"

#include "optimizer/logical_operator.hpp"
#include "types/decimal.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>

namespace yaap::postgres {

namespace {

using yaap::core::LogicalType;
using yaap::core::LogicalTypeId;

bool
IsStructuralControlFunction(const yaap::BoundFunctionExpression &fn) noexcept
{
	return fn.function_name == "coalesce" ||
		   fn.function_name == "nullif" ||
		   fn.function_name == "greatest" ||
		   fn.function_name == "least";
}

bool
EqualsAsciiCaseInsensitive3(const std::string &s, char c0, char c1, char c2) noexcept
{
	return s.size() == 3 &&
		   std::tolower(static_cast<unsigned char>(s[0])) == c0 &&
		   std::tolower(static_cast<unsigned char>(s[1])) == c1 &&
		   std::tolower(static_cast<unsigned char>(s[2])) == c2;
}

int
IntegralTypeMaxDigits(LogicalTypeId id) noexcept
{
	switch (id)
	{
		case LogicalTypeId::BOOLEAN:  return 1;
		case LogicalTypeId::CHAR1:
		case LogicalTypeId::TINYINT:  return 3;
		case LogicalTypeId::SMALLINT: return 5;
		case LogicalTypeId::INTEGER:
		case LogicalTypeId::UINTEGER: return 10;
		case LogicalTypeId::BIGINT:   return 19;
		default:                      return -1;
	}
}

}  // namespace

bool
InferTightDecimalBounds(const yaap::Expression *expr,
						int &out_int_digits,
						int &out_scale,
						int depth) noexcept
{
	if (expr == nullptr || !expr->return_type.IsValid() || depth > 32)
		return false;
	const LogicalType &t = expr->return_type;

	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		case yaap::ExpressionType::BOUND_PARAM:
		case yaap::ExpressionType::BOUND_SQL_VALUE: {
			if (t.id == LogicalTypeId::DECIMAL && !t.IsUnconstrainedDecimal())
			{
				out_scale = std::max<int>(0, t.scale);
				out_int_digits = std::max(0, static_cast<int>(t.precision) - out_scale);
				return true;
			}
			const int idig = IntegralTypeMaxDigits(t.id);
			if (idig >= 0)
			{
				out_int_digits = idig;
				out_scale = 0;
				return true;
			}
			return false;
		}
		case yaap::ExpressionType::BOUND_CONSTANT: {
			const auto &c = static_cast<const yaap::BoundConstantExpression &>(*expr);
			if (c.IsNull())
			{
				out_int_digits = 0;
				out_scale = (t.id == LogicalTypeId::DECIMAL) ? std::max<int>(0, t.scale) : 0;
				return true;
			}
			if (t.id == LogicalTypeId::DECIMAL)
			{
				out_scale = std::max<int>(0, t.scale);
				if (!c.val.HasInt128() && !c.val.HasInt64())
					return false;
				const yaap::core::NumericWideInt w = c.val.HasInt128()
					? c.val.GetInt128()
					: yaap::core::WideIntFromInt64(c.val.GetInt64());
				if (yaap::core::IsDecimalSpecial(w))
				{
					out_int_digits = 0;
					return true;
				}
				unsigned __int128 u = (w < 0)
					? (static_cast<unsigned __int128>(-(w + 1)) + 1u)
					: static_cast<unsigned __int128>(w);
				int digits = 0;
				while (u > 0)
				{
					u /= 10u;
					++digits;
				}
				out_int_digits = std::max(0, digits - out_scale);
				return true;
			}
			if (t.IsIntegral() && c.val.HasInt64())
			{
				const int64_t v = c.val.GetInt64();
				uint64_t u = (v < 0)
					? (static_cast<uint64_t>(-(v + 1)) + 1ULL)
					: static_cast<uint64_t>(v);
				int digits = 0;
				while (u > 0)
				{
					u /= 10ULL;
					++digits;
				}
				out_int_digits = digits;
				out_scale = 0;
				return true;
			}
			return false;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE: {
			const auto &agg = static_cast<const yaap::BoundAggregateExpression &>(*expr);
			if (agg.bound_agg.IsSum() && agg.children.size() == 1 && agg.children[0])
			{
				int ci = 0, cs = 0;
				if (InferTightDecimalBounds(agg.children[0].get(), ci, cs, depth + 1))
				{
					out_scale = (t.id == LogicalTypeId::DECIMAL) ? std::max<int>(0, t.scale) : cs;
					out_int_digits = ci + 10;
					if (t.id == LogicalTypeId::DECIMAL && !t.IsUnconstrainedDecimal())
					{
						out_int_digits = std::min(
							out_int_digits,
							std::max(0, static_cast<int>(t.precision) - out_scale));
					}
					return true;
				}
			}
			if (t.id == LogicalTypeId::DECIMAL && !t.IsUnconstrainedDecimal())
			{
				out_scale = std::max<int>(0, t.scale);
				out_int_digits = std::max(0, static_cast<int>(t.precision) - out_scale);
				return true;
			}
			return false;
		}
		case yaap::ExpressionType::BOUND_SUBQUERY: {
			const auto &sq = static_cast<const yaap::BoundSubqueryExpression &>(*expr);
			const yaap::LogicalOperator *cur = sq.subquery_plan.get();
			while (cur != nullptr && cur->type == yaap::LogicalOperatorType::LOGICAL_LIMIT &&
				   cur->children.size() == 1)
			{
				cur = cur->children[0].get();
			}
			if (cur != nullptr && cur->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION &&
				cur->children.size() == 1)
			{
				const auto *proj = static_cast<const yaap::LogicalProjection *>(cur);
				if (proj->expressions.size() == 1 && proj->expressions[0] &&
					proj->expressions[0]->type == yaap::ExpressionType::BOUND_COLUMN_REF)
				{
					const auto *cr = static_cast<const yaap::BoundColumnRefExpression *>(
						proj->expressions[0].get());
					const yaap::LogicalOperator *ch = cur->children[0].get();
					if (ch != nullptr &&
						ch->type == yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
					{
						const auto *lagg = static_cast<const yaap::LogicalAggregate *>(ch);
						if (cr->binding.table_index == lagg->aggregate_index &&
							cr->binding.column_index.index < lagg->expressions.size())
						{
							return InferTightDecimalBounds(
								lagg->expressions[cr->binding.column_index.index].get(),
								out_int_digits,
								out_scale,
								depth + 1);
						}
					}
				}
			}
			if (t.id == LogicalTypeId::DECIMAL && !t.IsUnconstrainedDecimal())
			{
				out_scale = std::max<int>(0, t.scale);
				out_int_digits = std::max(0, static_cast<int>(t.precision) - out_scale);
				return true;
			}
			return false;
		}
		case yaap::ExpressionType::BOUND_CAST: {
			const auto &cast = static_cast<const yaap::BoundCastExpression &>(*expr);
			int ci = 0, cs = 0;
			const bool child_ok = InferTightDecimalBounds(cast.child.get(), ci, cs, depth + 1);
			if (t.id == LogicalTypeId::DECIMAL)
			{
				out_scale = std::max<int>(0, t.scale);
				if (!t.IsUnconstrainedDecimal())
				{
					const int target_int = std::max(0, static_cast<int>(t.precision) - out_scale);
					const bool has_explicit_typmod =
						cast.bound_fn.IsNative() &&
						cast.bound_fn.bind_data.AsNumericTypmodPrecision() >= 1;
					if (has_explicit_typmod)
					{
						out_int_digits = child_ok
							? std::min(target_int, ci + ((out_scale < cs) ? 1 : 0))
							: target_int;
						return true;
					}
					if (child_ok)
					{
						out_int_digits = ci + ((out_scale < cs) ? 1 : 0);
						return true;
					}
					out_int_digits = target_int;
					return true;
				}
				if (child_ok)
				{
					out_int_digits = ci + ((out_scale < cs) ? 1 : 0);
					return true;
				}
				return false;
			}
			const int idig = IntegralTypeMaxDigits(t.id);
			if (idig >= 0)
			{
				out_int_digits = child_ok ? std::min(idig, ci + 1) : idig;
				out_scale = 0;
				return true;
			}
			return false;
		}
		case yaap::ExpressionType::BOUND_FUNCTION: {
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			if (fn.winref != 0 &&
				EqualsAsciiCaseInsensitive3(fn.function_name, 's', 'u', 'm') &&
				fn.children.size() == 1 && fn.children[0])
			{
				int ci = 0, cs = 0;
				if (InferTightDecimalBounds(fn.children[0].get(), ci, cs, depth + 1))
				{
					out_scale = (t.id == LogicalTypeId::DECIMAL) ? std::max<int>(0, t.scale) : cs;
					out_int_digits = ci + 10;
					if (t.id == LogicalTypeId::DECIMAL && !t.IsUnconstrainedDecimal())
					{
						out_int_digits = std::min(
							out_int_digits,
							std::max(0, static_cast<int>(t.precision) - out_scale));
					}
					return true;
				}
			}
			if (IsStructuralControlFunction(fn))
			{
				int max_i = 0;
				int max_s = (t.id == LogicalTypeId::DECIMAL) ? std::max<int>(0, t.scale) : 0;
				bool any = false;
				for (const auto &ch : fn.children)
				{
					int ci = 0, cs = 0;
					if (!InferTightDecimalBounds(ch.get(), ci, cs, depth + 1))
						return false;
					max_i = any ? std::max(max_i, ci) : ci;
					max_s = std::max(max_s, cs);
					any = true;
				}
				if (!any)
					return false;
				out_int_digits = max_i;
				out_scale = max_s;
				return true;
			}
			if (!fn.bound_fn.IsNative())
			{
				if (t.id == LogicalTypeId::DECIMAL && !t.IsUnconstrainedDecimal())
				{
					out_scale = std::max<int>(0, t.scale);
					out_int_digits = std::max(0, static_cast<int>(t.precision) - out_scale);
					return true;
				}
				return false;
			}
			const auto kid = fn.bound_fn.native_kernel_id;
			if ((kid == yaap::core::NativeKernelId::kAddDec ||
				 kid == yaap::core::NativeKernelId::kSubDec ||
				 kid == yaap::core::NativeKernelId::kMulDec ||
				 kid == yaap::core::NativeKernelId::kModDec) &&
				fn.children.size() == 2)
			{
				int li = 0, ls = 0, ri = 0, rs = 0;
				if (!InferTightDecimalBounds(fn.children[0].get(), li, ls, depth + 1) ||
					!InferTightDecimalBounds(fn.children[1].get(), ri, rs, depth + 1))
				{
					return false;
				}
				if (kid == yaap::core::NativeKernelId::kMulDec)
				{
					out_int_digits = li + ri;
					out_scale = ls + rs;
				}
				else if (kid == yaap::core::NativeKernelId::kModDec)
				{
					out_int_digits = std::min(li, ri);
					out_scale = std::max(ls, rs);
				}
				else
				{
					out_int_digits = std::max(li, ri) + 1;
					out_scale = std::max(ls, rs);
				}
				return true;
			}
			if ((kid == yaap::core::NativeKernelId::kNegDec ||
				 kid == yaap::core::NativeKernelId::kAbsDec ||
				 kid == yaap::core::NativeKernelId::kRoundDec ||
				 kid == yaap::core::NativeKernelId::kFloorDec ||
				 kid == yaap::core::NativeKernelId::kCeilDec ||
				 kid == yaap::core::NativeKernelId::kRescaleDec) &&
				!fn.children.empty())
			{
				int ci = 0, cs = 0;
				if (!InferTightDecimalBounds(fn.children[0].get(), ci, cs, depth + 1))
					return false;
				out_scale = std::max<int>(0, t.scale);
				const bool rounds_int =
					(kid == yaap::core::NativeKernelId::kRoundDec ||
					 kid == yaap::core::NativeKernelId::kFloorDec ||
					 kid == yaap::core::NativeKernelId::kCeilDec ||
					 (kid == yaap::core::NativeKernelId::kRescaleDec && out_scale < cs));
				out_int_digits = ci + (rounds_int ? 1 : 0);
				return true;
			}
			const int idig = IntegralTypeMaxDigits(t.id);
			if (idig >= 0)
			{
				out_int_digits = idig;
				out_scale = 0;
				return true;
			}
			return false;
		}
		case yaap::ExpressionType::BOUND_CASE: {
			const auto &c = static_cast<const yaap::BoundCaseExpression &>(*expr);
			int max_i = 0;
			int max_s = (t.id == LogicalTypeId::DECIMAL) ? std::max<int>(0, t.scale) : 0;
			bool any = false;
			for (const auto &chk : c.case_checks)
			{
				int ci = 0, cs = 0;
				if (!InferTightDecimalBounds(chk.then_expr.get(), ci, cs, depth + 1))
					return false;
				max_i = any ? std::max(max_i, ci) : ci;
				max_s = std::max(max_s, cs);
				any = true;
			}
			if (c.else_expr)
			{
				int ci = 0, cs = 0;
				if (!InferTightDecimalBounds(c.else_expr.get(), ci, cs, depth + 1))
					return false;
				max_i = any ? std::max(max_i, ci) : ci;
				max_s = std::max(max_s, cs);
				any = true;
			}
			if (!any)
				return false;
			out_int_digits = max_i;
			out_scale = max_s;
			return true;
		}
		default:
			return false;
	}
}

int
InferTightBranchDecimalIntDigits(const yaap::Expression *branch) noexcept
{
	if (branch == nullptr || !branch->return_type.IsValid())
		return 38;
	const LogicalType &lt = branch->return_type;
	int inferred_int = 0;
	int inferred_scale = 0;
	const bool ok = InferTightDecimalBounds(branch, inferred_int, inferred_scale);
	if (lt.id != LogicalTypeId::DECIMAL)
		return ok ? inferred_int : 38;

	const int b_prec = (lt.precision > 0)
		? static_cast<int>(lt.precision)
		: ((lt.StoragePhysicalType() == yaap::core::PhysicalType::INT128) ? 38 : 18);
	const int b_scale = std::max<int>(0, lt.scale);
	const int declared_int_digits = std::max(0, b_prec - b_scale);
	return ok ? std::min(declared_int_digits, inferred_int) : declared_int_digits;
}

LogicalType
ReconcileUntypedDecimalBranches(const LogicalType &base_ret,
								const std::vector<const yaap::Expression *> &branches)
{
	if (base_ret.id != LogicalTypeId::DECIMAL && base_ret.id != LogicalTypeId::VARNUMERIC)
		return base_ret;
	bool saw_dec = false;
	int8_t max_scale = 0;
	bool has_scale_lt_16 = false;
	int8_t max_scale_lt_16 = 0;
	uint8_t max_prec = 0;
	int max_int_digits = 0;
	for (const yaap::Expression *b : branches)
	{
		if (b == nullptr)
			continue;
		const yaap::Expression *unwrapped = b;
		while (unwrapped != nullptr && unwrapped->type == yaap::ExpressionType::BOUND_CAST)
		{
			const auto *ce = static_cast<const yaap::BoundCastExpression *>(unwrapped);
			if (ce->try_cast)
				break;
			unwrapped = ce->child.get();
		}
		const bool is_null_const =
			(unwrapped != nullptr && unwrapped->type == yaap::ExpressionType::BOUND_CONSTANT &&
			 static_cast<const yaap::BoundConstantExpression *>(unwrapped)->IsNull());
		if (b->return_type.id == LogicalTypeId::VARNUMERIC)
		{
			if (is_null_const)
				continue;
			return LogicalType::VarNumeric();
		}
		if (b->return_type.id == LogicalTypeId::DECIMAL)
		{
			if (is_null_const && b->return_type.IsUnconstrainedDecimal())
			{
				continue;
			}
			const int b_int_digits = InferTightBranchDecimalIntDigits(b);
			if (b->return_type.scale < 16)
			{
				if (!has_scale_lt_16 || b->return_type.scale > max_scale_lt_16)
					max_scale_lt_16 = b->return_type.scale;
				has_scale_lt_16 = true;
			}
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
	if ((max_int_digits + static_cast<int>(max_scale)) > 38 || max_scale > 18 || max_scale < 0)
	{
		if (base_ret.id == LogicalTypeId::VARNUMERIC)
			return LogicalType::VarNumeric();
		const int8_t floor_scale = (max_scale >= 16 && has_scale_lt_16)
			? max_scale_lt_16
			: max_scale;
		max_scale = static_cast<int8_t>(
			std::clamp(38 - max_int_digits, static_cast<int>(floor_scale), 18));
	}
	const uint8_t out_prec =
		(max_scale > 6 || max_prec > 18 || (max_int_digits + static_cast<int>(max_scale)) > 18)
			? 38
			: 18;
	return LogicalType::Decimal(out_prec, max_scale);
}

}  // namespace yaap::postgres
