extern "C" {
#include "postgres.h"
#include "access/htup_details.h"
#include "catalog/pg_collation_d.h"
#include "catalog/pg_proc.h"
#include "catalog/pg_type.h"
#include "fmgr.h"
#include "mb/pg_wchar.h"
#include "miscadmin.h"
#include "utils/acl.h"
#include "utils/builtins.h"
#include "utils/date.h"
#include "utils/fmgroids.h"
#include "utils/fmgrprotos.h"
#include "utils/lsyscache.h"
#include "utils/pg_locale.h"
#include "utils/syscache.h"
#include "utils/timestamp.h"
}

#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_catalog_raii.hpp"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/functions/function_binder.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "postgres/types/pg_numeric_layout.h"
#include "postgres/types/type_binder.hpp"
#include "functions/function_registry.hpp"
#include "types/decimal.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>
#include <string>

namespace yaap::postgres {

using namespace yaap::core;

namespace {

inline bool
DatabaseIsUtf8() noexcept
{
	return GetDatabaseEncoding() == PG_UTF8;
}

[[maybe_unused]] inline bool
EqualsIgnoreCaseAscii(const std::string &s, const char *lit) noexcept
{
	const size_t n = std::strlen(lit);
	if (s.size() != n)
		return false;
	for (size_t i = 0; i < n; ++i)
	{
		unsigned char c = static_cast<unsigned char>(s[i]);
		if (c >= 'A' && c <= 'Z')
			c = static_cast<unsigned char>(c + ('a' - 'A'));
		if (c != static_cast<unsigned char>(lit[i]))
			return false;
	}
	return true;
}

inline std::string
ToLowerAscii(std::string s)
{
	for (char &ch : s)
	{
		unsigned char c = static_cast<unsigned char>(ch);
		if (c >= 'A' && c <= 'Z')
			ch = static_cast<char>(c + ('a' - 'A'));
	}
	return s;
}

inline std::string
LookupProcName(Oid func_oid)
{
	ScopedPallocPtr<char> name(InvokePgKernelCall([&]() { return get_func_name(func_oid); }));
	if (!name)
		return "pg_fn_" + std::to_string(func_oid);
	return std::string(name.get());
}

inline bool
TryParseExtractField(const yaap::Expression *expr, DatetimeField &out) noexcept
{
	const auto *c = dynamic_cast<const yaap::BoundConstantExpression *>(expr);
	if (c == nullptr || c->IsNull())
		return false;
	const std::string s = ToLowerAscii(c->Text());
	if (s == "year") { out = DatetimeField::YEAR; return true; }
	if (s == "month") { out = DatetimeField::MONTH; return true; }
	if (s == "day") { out = DatetimeField::DAY; return true; }
	if (s == "hour") { out = DatetimeField::HOUR; return true; }
	if (s == "minute") { out = DatetimeField::MINUTE; return true; }
	if (s == "second") { out = DatetimeField::SECOND; return true; }
	if (s == "dow") { out = DatetimeField::DOW; return true; }
	if (s == "doy") { out = DatetimeField::DOY; return true; }
	if (s == "epoch") { out = DatetimeField::EPOCH; return true; }
	return false;
}

inline bool
TryParseDateTruncUnit(const yaap::Expression *expr, DateTruncUnit &out) noexcept
{
	const auto *c = dynamic_cast<const yaap::BoundConstantExpression *>(expr);
	if (c == nullptr || c->IsNull())
		return false;
	const std::string s = ToLowerAscii(c->Text());
	if (s == "second") { out = DateTruncUnit::SECOND; return true; }
	if (s == "minute") { out = DateTruncUnit::MINUTE; return true; }
	if (s == "hour") { out = DateTruncUnit::HOUR; return true; }
	if (s == "day") { out = DateTruncUnit::DAY; return true; }
	if (s == "month") { out = DateTruncUnit::MONTH; return true; }
	if (s == "year") { out = DateTruncUnit::YEAR; return true; }
	if (s == "week") { out = DateTruncUnit::WEEK; return true; }
	return false;
}

inline bool
TryExtractConstInt64(const yaap::Expression *expr, int64_t &out) noexcept
{
	const auto *c = dynamic_cast<const yaap::BoundConstantExpression *>(expr);
	if (c == nullptr || c->IsNull())
		return false;
	if (c->val.HasInt64())
	{
		out = c->val.GetInt64();
		return true;
	}
	char *end = nullptr;
	const long long v = std::strtoll(c->Text().c_str(), &end, 10);
	if (end == c->Text().c_str() || (end != nullptr && *end != '\0'))
		return false;
	out = static_cast<int64_t>(v);
	return true;
}

std::unique_ptr<yaap::Expression>
CastChildTo(std::unique_ptr<yaap::Expression> child, const LogicalType &target, TypeRegistry &reg)
{
	return FunctionBinder::MakeExplicitCast(std::move(child), target, reg);
}

std::unique_ptr<yaap::Expression>
MakeNativeCall(const std::string &name,
			   NativeKernelId kid,
			   std::vector<std::unique_ptr<yaap::Expression>> args,
			   const LogicalType &ret_type,
			   KernelBindData bind_data = KernelBindData::None())
{
	std::vector<LogicalType> arg_lts;
	arg_lts.reserve(args.size());
	for (const auto &a : args)
		arg_lts.push_back(a ? a->return_type : LogicalType::Invalid());

	BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
		kid, name, std::move(arg_lts), ret_type, bind_data);
	auto expr = std::make_unique<yaap::BoundFunctionExpression>(name, std::move(bf), ret_type);
	expr->children = std::move(args);
	return expr;
}

inline bool
IsDeterministicCollation(uint32_t collid)
{
	return OidIsValid(static_cast<Oid>(collid)) &&
		   InvokePgKernelCall([&]() {
			   return get_collation_isdeterministic(static_cast<Oid>(collid));
		   });
}

inline bool
IsPgNonThrowingTemporalCmp(Oid func_oid) noexcept
{
	switch (func_oid)
	{
		case F_TIMESTAMP_LT_TIMESTAMPTZ:
		case F_TIMESTAMP_LE_TIMESTAMPTZ:
		case F_TIMESTAMP_EQ_TIMESTAMPTZ:
		case F_TIMESTAMP_GT_TIMESTAMPTZ:
		case F_TIMESTAMP_GE_TIMESTAMPTZ:
		case F_TIMESTAMP_NE_TIMESTAMPTZ:
		case F_TIMESTAMPTZ_LT_TIMESTAMP:
		case F_TIMESTAMPTZ_LE_TIMESTAMP:
		case F_TIMESTAMPTZ_EQ_TIMESTAMP:
		case F_TIMESTAMPTZ_GT_TIMESTAMP:
		case F_TIMESTAMPTZ_GE_TIMESTAMP:
		case F_TIMESTAMPTZ_NE_TIMESTAMP:
		case F_DATE_LT_TIMESTAMPTZ:
		case F_DATE_LE_TIMESTAMPTZ:
		case F_DATE_EQ_TIMESTAMPTZ:
		case F_DATE_GT_TIMESTAMPTZ:
		case F_DATE_GE_TIMESTAMPTZ:
		case F_DATE_NE_TIMESTAMPTZ:
		case F_TIMESTAMPTZ_LT_DATE:
		case F_TIMESTAMPTZ_LE_DATE:
		case F_TIMESTAMPTZ_EQ_DATE:
		case F_TIMESTAMPTZ_GT_DATE:
		case F_TIMESTAMPTZ_GE_DATE:
		case F_TIMESTAMPTZ_NE_DATE:
			return true;
		default:
			return false;
	}
}

inline bool
IsCCollation(uint32_t collid)
{
	return InvokePgKernelCall([&]() {
		return pg_yaap_compat_collation_is_c(static_cast<Oid>(collid));
	});
}

/*
 * Whether PostgreSQL folds case with plain ASCII rules for this collation
 * (str_tolower/str_toupper test pg_locale_t.ctype_is_c).  That is a property
 * of the locale's ctype, not of its sort order: pg_c_utf8 orders bytes like C
 * (collate_is_c is true, so IsCCollation() is true) but maps case with the
 * C.UTF-8 ctype.  The ASCII lower/upper/ILIKE kernels are only equivalent to
 * PostgreSQL when this returns true; otherwise the host function must run.
 */
inline bool
IsAsciiCaseCollation(uint32_t collid)
{
	if (!OidIsValid(static_cast<Oid>(collid)))
		return false;
	return InvokePgKernelCall([&]() {
		return pg_yaap_compat_collation_ctype_is_c(static_cast<Oid>(collid));
	});
}

inline int
CoreIntegralMaxDigits(LogicalTypeId id) noexcept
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

inline int
CountAbsWideDecimalDigits(yaap::core::NumericWideInt v) noexcept
{
	unsigned __int128 u = (v < 0)
		? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(v))
		: static_cast<unsigned __int128>(v);
	int d = 0;
	while (u > 0)
	{
		++d;
		u /= 10u;
	}
	return d;
}

inline bool
InferCoreDecimalBounds(const yaap::Expression *expr,
					   int &out_int_digits,
					   int &out_scale,
					   int depth = 0) noexcept
{
	if (expr == nullptr || !expr->return_type.IsValid() || depth > 24)
		return false;
	const LogicalType &lt = expr->return_type;
	if (lt.id != LogicalTypeId::DECIMAL)
	{
		const int idig = CoreIntegralMaxDigits(lt.id);
		if (idig < 0)
			return false;
		out_int_digits = idig;
		out_scale = 0;
		return true;
	}
	const int s = std::max<int>(0, lt.scale);
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_CONSTANT:
		{
			const auto &c = static_cast<const yaap::BoundConstantExpression &>(*expr);
			if (c.IsNull())
			{
				out_int_digits = 0;
				out_scale = s;
				return true;
			}
			yaap::core::NumericWideInt raw = 0;
			if (c.val.HasInt128())
			{
				raw = c.val.GetInt128();
				if (yaap::core::IsDecimalSpecial(raw))
				{
					out_int_digits = 0;
					out_scale = s;
					return true;
				}
			}
			else if (c.val.HasInt64())
			{
				const int64_t r64 = c.val.GetInt64();
				if (yaap::core::IsDecimalSpecial(r64))
				{
					out_int_digits = 0;
					out_scale = s;
					return true;
				}
				raw = yaap::core::WideIntFromInt64(r64);
			}
			else
			{
				break;
			}
			const int total_d = CountAbsWideDecimalDigits(raw);
			out_int_digits = std::max(0, total_d - s);
			out_scale = s;
			return true;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			const auto &ce = static_cast<const yaap::BoundCastExpression &>(*expr);
			if (!lt.IsUnconstrainedDecimal() && lt.precision >= 1 && lt.precision <= 38 &&
				ce.bound_fn.IsNative() && ce.bound_fn.bind_data.AsNumericTypmodPrecision() >= 1)
			{
				out_int_digits = std::max(0, static_cast<int>(lt.precision) - s);
				out_scale = s;
				return true;
			}
			int ci = 0, cs = 0;
			if (ce.child && InferCoreDecimalBounds(ce.child.get(), ci, cs, depth + 1))
			{
				out_int_digits = ci + ((s < cs) ? 1 : 0);
				out_scale = s;
				return true;
			}
			break;
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			if (fn.bound_fn.IsNative())
			{
				const NativeKernelId fk = fn.bound_fn.native_kernel_id;
				if ((fk == NativeKernelId::kAddDec || fk == NativeKernelId::kSubDec || fk == NativeKernelId::kMulDec) &&
					fn.children.size() == 2)
				{
					int li = 0, ls = 0, ri = 0, rs = 0;
					if (InferCoreDecimalBounds(fn.children[0].get(), li, ls, depth + 1) &&
						InferCoreDecimalBounds(fn.children[1].get(), ri, rs, depth + 1))
					{
						out_int_digits = (fk == NativeKernelId::kMulDec) ? (li + ri) : (std::max(li, ri) + 1);
						out_scale = s;
						return true;
					}
				}
				if ((fk == NativeKernelId::kNegDec || fk == NativeKernelId::kAbsDec) && fn.children.size() == 1)
					return InferCoreDecimalBounds(fn.children[0].get(), out_int_digits, out_scale, depth + 1);
			}
			break;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &ce = static_cast<const yaap::BoundCaseExpression &>(*expr);
			int max_i = 0;
			for (const auto &chk : ce.case_checks)
			{
				int bi = 0, bs = 0;
				if (!InferCoreDecimalBounds(chk.then_expr.get(), bi, bs, depth + 1))
					return false;
				max_i = std::max(max_i, bi);
			}
			if (ce.else_expr)
			{
				int ei = 0, es = 0;
				if (!InferCoreDecimalBounds(ce.else_expr.get(), ei, es, depth + 1))
					return false;
				max_i = std::max(max_i, ei);
			}
			out_int_digits = max_i;
			out_scale = s;
			return true;
		}
		default:
			break;
	}
	if (!lt.IsUnconstrainedDecimal() && lt.precision >= 1 && lt.precision <= 38)
	{
		out_int_digits = std::max(0, static_cast<int>(lt.precision) - s);
		out_scale = s;
		return true;
	}
	return false;
}

inline bool
DecimalBinOpFitsStrict128(NativeKernelId kid,
						  const yaap::Expression *lhs,
						  const yaap::Expression *rhs)
{
	if (lhs == nullptr || rhs == nullptr ||
		lhs->return_type.id != LogicalTypeId::DECIMAL ||
		rhs->return_type.id != LogicalTypeId::DECIMAL ||
		kid == NativeKernelId::kDivDec)
		return false;
	int li = 0, ls = 0, ri = 0, rs = 0;
	if (!InferCoreDecimalBounds(lhs, li, ls))
	{
		const auto &lt = lhs->return_type;
		ls = std::max<int>(0, lt.scale);
		li = std::max(0, static_cast<int>(lt.precision) - ls);
	}
	if (!InferCoreDecimalBounds(rhs, ri, rs))
	{
		const auto &rt = rhs->return_type;
		rs = std::max<int>(0, rt.scale);
		ri = std::max(0, static_cast<int>(rt.precision) - rs);
	}
	if (kid == NativeKernelId::kMulDec)
	{
		const int s = ls + rs;
		return s >= 0 && s <= 18 && (li + ri + s) <= 38;
	}
	if (kid == NativeKernelId::kAddDec || kid == NativeKernelId::kSubDec)
	{
		const int s = std::max(ls, rs);
		return s >= 0 && s <= 18 && (std::max(li, ri) + 1 + s) <= 38;
	}
	if (kid == NativeKernelId::kModDec)
	{
		const int s = std::max(ls, rs);
		return s >= 0 && s <= 18 && (ri + s) <= 38;
	}
	return false;
}

inline void
ResolveNumericBinOpResultType(Oid result_type_oid,
							  int32_t result_typmod,
							  const yaap::Expression *lhs,
							  const yaap::Expression *rhs,
							  NativeKernelId kid,
							  TypeRegistry &reg,
							  LogicalType &out)
{
	out = TypeBinder::BindType(result_type_oid, result_typmod, InvalidOid, reg).logical_type;
	if ((out.id == LogicalTypeId::DECIMAL || out.id == LogicalTypeId::VARNUMERIC) &&
		result_typmod < VARHDRSZ && lhs && rhs &&
		lhs->return_type.id == LogicalTypeId::DECIMAL &&
		rhs->return_type.id == LogicalTypeId::DECIMAL)
	{
		if (kid == NativeKernelId::kMulDec &&
			static_cast<int>(lhs->return_type.scale) + static_cast<int>(rhs->return_type.scale) > 18)
		{
			throw yaap::UnsupportedQueryException(
				"DECIMAL multiplication output scale exceeds 128-bit fixed-point scale limit (18)");
		}
		const bool has_const =
			yaap::ExpressionIsUnwrappedConstant(lhs) ||
			yaap::ExpressionIsUnwrappedConstant(rhs);
		out = yaap::ComputeDecimalBinaryResultType(
			kid, lhs->return_type, rhs->return_type, has_const);
	}
}

inline const char *
CmpKindSymbol(CmpKind k) noexcept
{
	switch (k)
	{
		case CmpKind::EQ: return "=";
		case CmpKind::NE: return "<>";
		case CmpKind::LT: return "<";
		case CmpKind::LE: return "<=";
		case CmpKind::GT: return ">";
		case CmpKind::GE: return ">=";
		default:          break;
	}
	return "=";
}

inline std::unique_ptr<yaap::Expression>
TryReduceDateTimestampConstCmp(Oid func_oid,
							   std::vector<std::unique_ptr<yaap::Expression>> &children,
							   TypeRegistry &reg)
{
	if (children.size() != 2 || !children[0] || !children[1])
		return nullptr;

	size_t date_idx = 0;
	CmpKind cmp_kind = CmpKind::EQ;
	switch (func_oid)
	{
		case F_DATE_EQ_TIMESTAMP: date_idx = 0; cmp_kind = CmpKind::EQ; break;
		case F_DATE_NE_TIMESTAMP: date_idx = 0; cmp_kind = CmpKind::NE; break;
		case F_DATE_LT_TIMESTAMP: date_idx = 0; cmp_kind = CmpKind::LT; break;
		case F_DATE_LE_TIMESTAMP: date_idx = 0; cmp_kind = CmpKind::LE; break;
		case F_DATE_GT_TIMESTAMP: date_idx = 0; cmp_kind = CmpKind::GT; break;
		case F_DATE_GE_TIMESTAMP: date_idx = 0; cmp_kind = CmpKind::GE; break;
		case F_TIMESTAMP_EQ_DATE: date_idx = 1; cmp_kind = CmpKind::EQ; break;
		case F_TIMESTAMP_NE_DATE: date_idx = 1; cmp_kind = CmpKind::NE; break;
		case F_TIMESTAMP_LT_DATE: date_idx = 1; cmp_kind = CmpKind::GT; break;
		case F_TIMESTAMP_LE_DATE: date_idx = 1; cmp_kind = CmpKind::GE; break;
		case F_TIMESTAMP_GT_DATE: date_idx = 1; cmp_kind = CmpKind::LT; break;
		case F_TIMESTAMP_GE_DATE: date_idx = 1; cmp_kind = CmpKind::LE; break;
		default:
			return nullptr;
	}

	const size_t ts_idx = 1u - date_idx;
	if (children[date_idx]->return_type.id != LogicalTypeId::DATE ||
		children[ts_idx]->type != yaap::ExpressionType::BOUND_CONSTANT ||
		children[ts_idx]->return_type.id != LogicalTypeId::TIMESTAMP)
	{
		return nullptr;
	}

	const auto *ts_const = static_cast<const yaap::BoundConstantExpression *>(children[ts_idx].get());
	if (ts_const->IsNull())
	{
		std::vector<std::unique_ptr<yaap::Expression>> cmp_args;
		cmp_args.reserve(2);
		cmp_args.push_back(std::move(children[date_idx]));
		cmp_args.push_back(std::make_unique<yaap::BoundConstantExpression>(
			yaap::core::Value::Null(LogicalType::Date())));
		return MakeNativeCall(
			CmpKindSymbol(cmp_kind),
			NativeKernelId::kCmpI32,
			std::move(cmp_args),
			LogicalType::Boolean(),
			KernelBindData::Cmp(cmp_kind));
	}
	if (!ts_const->val.HasInt64())
		return nullptr;

	const int64_t ts = ts_const->val.GetInt64();
	DateADT target_day = 0;
	CmpKind eff_cmp = cmp_kind;
	if (ts == DT_NOBEGIN)
	{
		target_day = DATEVAL_NOBEGIN;
	}
	else if (ts == DT_NOEND)
	{
		target_day = DATEVAL_NOEND;
	}
	else
	{
		constexpr int64_t kUsecsPerDay = USECS_PER_DAY;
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
			if (eff_cmp == CmpKind::EQ || eff_cmp == CmpKind::NE)
				return nullptr;
			if (eff_cmp == CmpKind::LT)
				eff_cmp = CmpKind::LE;
			else if (eff_cmp == CmpKind::GE)
				eff_cmp = CmpKind::GT;
		}
		target_day = static_cast<DateADT>(day64);
	}

	yaap::core::Value date_val;
	if (!PgEdgeCodec::DatumToValue(
			DATEOID,
			-1,
			InvalidOid,
			DateADTGetDatum(target_day),
			false,
			reg,
			&reg,
			date_val,
			nullptr))
	{
		return nullptr;
	}

	std::vector<std::unique_ptr<yaap::Expression>> cmp_args;
	cmp_args.reserve(2);
	cmp_args.push_back(std::move(children[date_idx]));
	cmp_args.push_back(std::make_unique<yaap::BoundConstantExpression>(std::move(date_val)));
	return MakeNativeCall(
		CmpKindSymbol(eff_cmp),
		NativeKernelId::kCmpI32,
		std::move(cmp_args),
		LogicalType::Boolean(),
		KernelBindData::Cmp(eff_cmp));
}

}  // namespace

std::unique_ptr<yaap::Expression>
FunctionBinder::MakeExplicitCast(std::unique_ptr<yaap::Expression> child,
								 const LogicalType &target,
								 TypeRegistry &reg,
								 bool enforce_numeric_typmod)
{
	if (!child)
		return nullptr;
	LogicalType src = child->return_type;
	if (!src.IsValid() || !target.IsValid())
		throw yaap::UnsupportedQueryException("Unsupported query shape: untyped cast");

	if (src.id == target.id && src.id != LogicalTypeId::DECIMAL)
	{
		if (src.ext_handle == target.ext_handle &&
			src.collation_tag == target.collation_tag &&
			src.capabilities == target.capabilities &&
			src.IsSingleByteChar() == target.IsSingleByteChar() &&
			src.fixed_byte_len == target.fixed_byte_len)
			return child;
		if (src.id == LogicalTypeId::BPCHAR &&
			target.fixed_byte_len != 0 &&
			src.fixed_byte_len != target.fixed_byte_len)
		{
			throw yaap::UnsupportedQueryException(
				"Unsupported query shape: BPCHAR length-changing cast from " +
				src.ToString() + " to " + target.ToString());
		}
		if (src.id == LogicalTypeId::BPCHAR && src.IsSingleByteChar() && !target.IsSingleByteChar())
		{
			BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kChar1ByteToStr, "cast", {src}, target, KernelBindData::None());
			return std::make_unique<yaap::BoundCastExpression>(std::move(child), target, std::move(bf), false);
		}
		if (src.StoragePhysicalType() == target.StoragePhysicalType())
		{
			BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kCastReinterpret, "cast", {src}, target, KernelBindData::None());
			return std::make_unique<yaap::BoundCastExpression>(std::move(child), target, std::move(bf), false);
		}
	}
	if (src.id == LogicalTypeId::DECIMAL && target.id == LogicalTypeId::DECIMAL &&
		src.scale == target.scale && src.physical_type == target.physical_type &&
		src.precision == target.precision &&
		src.IsUnconstrainedDecimal() == target.IsUnconstrainedDecimal())
	{
		/* Same-slot DECIMAL expressions (e.g. a + b, SUM, COALESCE, CASE) can hold
		 * values exceeding 10^p - 1 or +/-Infinity inside the 64/128-bit bank, so
		 * explicit ::numeric(p, s) casts must still run typmod validation unless
		 * the child already validated an equal or tighter typmod. */
		if (!enforce_numeric_typmod)
			return child;
		if (child->type == yaap::ExpressionType::BOUND_CAST)
		{
			const auto *bc = static_cast<const yaap::BoundCastExpression *>(child.get());
			if (bc->bound_fn.IsNative())
			{
				const uint8_t checked_prec = bc->bound_fn.bind_data.AsNumericTypmodPrecision();
				if (checked_prec >= 1 && checked_prec <= target.precision)
					return child;
			}
		}
	}

	if (target.id == LogicalTypeId::VARNUMERIC)
	{
		if (child->type == yaap::ExpressionType::BOUND_CONSTANT)
		{
			const auto *ce = static_cast<const yaap::BoundConstantExpression *>(child.get());
			if (ce->IsNull())
				return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(target));
			if (src.id == LogicalTypeId::DECIMAL || src.IsSignedIntegral())
			{
				Datum d = static_cast<Datum>(0);
				bool is_null = false;
				const Oid src_oid = PgEdgeCodec::PgTypeOidForLogicalType(src);
				if (OidIsValid(src_oid) && PgEdgeCodec::ValueToDatum(ce->val, src_oid, -1, reg, d, is_null) && !is_null)
				{
					Datum num_d = d;
					if (src.id != LogicalTypeId::DECIMAL)
					{
						const int64_t iv = ce->val.GetInt64();
						num_d = InvokePgKernelCall([iv]() {
							return DirectFunctionCall1(int8_numeric, Int64GetDatum(iv));
						});
					}
					yaap::core::Value out_v;
					if (PgEdgeCodec::DatumToValue(NUMERICOID, -1, InvalidOid, num_d, false, reg, &reg, out_v, nullptr, &target))
						return std::make_unique<yaap::BoundConstantExpression>(std::move(out_v));
				}
			}
		}
		uint32_t cast_foid = 0;
		const char *cast_fname = nullptr;
		if (src.id == LogicalTypeId::DECIMAL) { cast_foid = F_NUMERIC_UPLUS; cast_fname = "numeric_uplus"; }
		else if (src.id == LogicalTypeId::SMALLINT) { cast_foid = F_NUMERIC_INT2; cast_fname = "numeric"; }
		else if (src.id == LogicalTypeId::INTEGER) { cast_foid = F_NUMERIC_INT4; cast_fname = "numeric"; }
		else if (src.id == LogicalTypeId::BIGINT) { cast_foid = F_NUMERIC_INT8; cast_fname = "numeric"; }
		else if (src.id == LogicalTypeId::REAL) { cast_foid = F_NUMERIC_FLOAT4; cast_fname = "numeric"; }
		else if (src.id == LogicalTypeId::DOUBLE) { cast_foid = F_NUMERIC_FLOAT8; cast_fname = "numeric"; }
		if (cast_foid != 0)
		{
			BoundFunction bf = MakeHostScalarBinding(
				cast_fname, cast_foid, InvalidOid, NUMERICOID, -1, InvalidOid, {src}, reg);
			return std::make_unique<yaap::BoundCastExpression>(std::move(child), target, std::move(bf), false);
		}
		if (src.IsStringLike())
		{
			if (src.id == LogicalTypeId::BPCHAR)
			{
				child = MakeExplicitCast(std::move(child), LogicalType::Varchar(src.collation_tag, src.capabilities), reg);
				src = child->return_type;
			}
			auto oid_arg = std::make_unique<yaap::BoundConstantExpression>(
				yaap::core::Value::UInteger(0, "0"));
			auto tm_arg = std::make_unique<yaap::BoundConstantExpression>(
				yaap::core::Value::Integer(-1, "-1"));
			BoundFunction bf = MakeHostScalarBinding(
				"numeric_in", F_NUMERIC_IN, InvalidOid, NUMERICOID, -1, InvalidOid,
				{src, LogicalType::UInteger(), LogicalType::Integer()}, reg);
			auto fn = std::make_unique<yaap::BoundFunctionExpression>("numeric_in", std::move(bf), target);
			fn->children.push_back(std::move(child));
			fn->children.push_back(std::move(oid_arg));
			fn->children.push_back(std::move(tm_arg));
			return fn;
		}
	}
	if (src.id == LogicalTypeId::VARNUMERIC)
	{
		if (target.id == LogicalTypeId::VARCHAR)
		{
			BoundFunction bf = MakeHostScalarBinding(
				"numeric_out", F_NUMERIC_OUT, target.collation_tag, TEXTOID, -1,
				target.collation_tag, {src}, reg, true);
			return std::make_unique<yaap::BoundCastExpression>(std::move(child), target, std::move(bf), false);
		}
		if (target.id == LogicalTypeId::BPCHAR && target.fixed_byte_len == 0 && !target.IsSingleByteChar())
		{
			auto as_vc = MakeExplicitCast(
				std::move(child), LogicalType::Varchar(target.collation_tag, target.capabilities), reg);
			return MakeExplicitCast(std::move(as_vc), target, reg);
		}
		uint32_t to_foid = 0;
		Oid to_oid = InvalidOid;
		const char *to_fname = nullptr;
		if (target.id == LogicalTypeId::SMALLINT) { to_foid = F_INT2_NUMERIC; to_oid = INT2OID; to_fname = "int2"; }
		else if (target.id == LogicalTypeId::INTEGER) { to_foid = F_INT4_NUMERIC; to_oid = INT4OID; to_fname = "int4"; }
		else if (target.id == LogicalTypeId::BIGINT) { to_foid = F_INT8_NUMERIC; to_oid = INT8OID; to_fname = "int8"; }
		else if (target.id == LogicalTypeId::REAL) { to_foid = F_FLOAT4_NUMERIC; to_oid = FLOAT4OID; to_fname = "float4"; }
		else if (target.id == LogicalTypeId::DOUBLE) { to_foid = F_FLOAT8_NUMERIC; to_oid = FLOAT8OID; to_fname = "float8"; }
		if (to_foid != 0)
		{
			BoundFunction bf = MakeHostScalarBinding(
				to_fname, to_foid, InvalidOid, to_oid, -1, InvalidOid, {src}, reg);
			return std::make_unique<yaap::BoundCastExpression>(std::move(child), target, std::move(bf), false);
		}
		if (target.id == LogicalTypeId::DECIMAL && target.precision >= 1 && target.precision <= 38 &&
			target.scale >= 0 && target.scale <= 18)
		{
			const int32_t tm = PgMakeNumericTypmod(target.precision, target.scale);
			auto tm_arg = std::make_unique<yaap::BoundConstantExpression>(
				yaap::core::Value::Integer(tm, std::to_string(tm)));
			BoundFunction bf = MakeHostScalarBinding(
				"numeric", F_NUMERIC_NUMERIC_INT4, InvalidOid, NUMERICOID, tm, InvalidOid,
				{src, LogicalType::Integer()}, reg);
			auto fn = std::make_unique<yaap::BoundFunctionExpression>("numeric", std::move(bf), target);
			fn->children.push_back(std::move(child));
			fn->children.push_back(std::move(tm_arg));
			return fn;
		}
	}

	if ((src.id == LogicalTypeId::REAL || src.id == LogicalTypeId::DOUBLE) &&
		target.id == LogicalTypeId::VARCHAR)
	{
		/*
		 * PostgreSQL prints floating point values as the shortest decimal that
		 * reads back as the same value (and honours extra_float_digits).  Route
		 * the cast through the type output function to get exactly that: the
		 * native kernel printed %.15g, which silently changed every value that
		 * needs 16-17 digits (0.1 + 0.2 became "0.3", 1e15 + 1 became "1e+15",
		 * 1735689599.999999 became "1735689600").
		 */
		const bool is_real = (src.id == LogicalTypeId::REAL);
		BoundFunction bf = MakeHostScalarBinding(
			is_real ? "float4out" : "float8out",
			static_cast<uint32_t>(is_real ? F_FLOAT4OUT : F_FLOAT8OUT),
			target.collation_tag,
			TEXTOID,
			-1,
			target.collation_tag,
			{src},
			reg,
			true);
		return std::make_unique<yaap::BoundCastExpression>(std::move(child), target, std::move(bf), false);
	}

	NativeKernelId kid = NativeKernelId::kNone;
	KernelBindData bind_data = KernelBindData::None();

	if ((src.IsIntegral() || src.id == LogicalTypeId::BOOLEAN) &&
		(target.IsIntegral() || target.id == LogicalTypeId::BOOLEAN))
		kid = NativeKernelId::kCastIntToInt;
	else if ((src.IsIntegral() || src.id == LogicalTypeId::BOOLEAN) && target.id == LogicalTypeId::DECIMAL)
		kid = NativeKernelId::kCastIntToDec;
	else if (src.id == LogicalTypeId::DECIMAL && (target.IsIntegral() || target.id == LogicalTypeId::BOOLEAN))
		kid = NativeKernelId::kCastDecToInt;
	else if (src.id == LogicalTypeId::DECIMAL && target.id == LogicalTypeId::DECIMAL)
		kid = NativeKernelId::kCastDecToDec;
	else if ((src.IsIntegral() || src.id == LogicalTypeId::BOOLEAN) && target.IsFloatingPoint())
		kid = NativeKernelId::kCastIntToFloat;
	else if (src.IsFloatingPoint() && (target.IsIntegral() || target.id == LogicalTypeId::BOOLEAN))
		kid = NativeKernelId::kCastFloatToInt;
	else if (src.IsFloatingPoint() && target.IsFloatingPoint())
		kid = NativeKernelId::kCastFloatToFloat;
	else if (src.id == LogicalTypeId::DECIMAL && target.IsFloatingPoint())
		kid = NativeKernelId::kCastDecToFloat;
	else if (src.IsFloatingPoint() && target.id == LogicalTypeId::DECIMAL)
		kid = NativeKernelId::kCastFloatToDec;
	else if ((src.IsIntegral() && src.id != LogicalTypeId::BOOLEAN) && target.id == LogicalTypeId::VARCHAR)
		kid = NativeKernelId::kCastIntToStr;
	else if (src.id == LogicalTypeId::DECIMAL && target.id == LogicalTypeId::VARCHAR)
		kid = NativeKernelId::kCastDecToStr;
	else if (src.IsFloatingPoint() && target.id == LogicalTypeId::VARCHAR)
		kid = NativeKernelId::kCastFloatToStr;
	else if (src.id == LogicalTypeId::BOOLEAN && target.id == LogicalTypeId::VARCHAR)
		kid = NativeKernelId::kCastBoolToStr;
	else if (src.id == LogicalTypeId::DATE && target.id == LogicalTypeId::TIMESTAMP)
		kid = NativeKernelId::kCastDateToTimestamp;
	else if (src.id == LogicalTypeId::TIMESTAMP && target.id == LogicalTypeId::DATE)
		kid = NativeKernelId::kCastTimestampToDate;
	else if (src.IsStringLike() && (target.IsIntegral() || target.id == LogicalTypeId::BOOLEAN))
		kid = NativeKernelId::kCastStrToInt;
	else if (src.IsStringLike() && target.id == LogicalTypeId::DECIMAL)
		kid = NativeKernelId::kCastStrToDec;
	else if (src.IsStringLike() && target.IsFloatingPoint())
		kid = NativeKernelId::kCastStrToFloat;
	else if (src.id == LogicalTypeId::BPCHAR && target.id == LogicalTypeId::VARCHAR)
	{
		if (src.IsSingleByteChar())
		{
			LogicalType mid = LogicalType::Bpchar(0, src.collation_tag, src.capabilities);
			BoundFunction char_to_str = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kChar1ByteToStr, "cast", {src}, mid, KernelBindData::None());
			child = std::make_unique<yaap::BoundCastExpression>(
				std::move(child), mid, std::move(char_to_str), false);
			src = mid;
		}
		kid = NativeKernelId::kCastBpcharTrim;
	}
	else if (src.id == LogicalTypeId::VARCHAR && target.id == LogicalTypeId::BPCHAR &&
			 target.fixed_byte_len == 0 && !target.IsSingleByteChar())
		kid = NativeKernelId::kCastReinterpret;
	else if (src.StoragePhysicalType() == target.StoragePhysicalType() &&
			 ((src.id == LogicalTypeId::EXTERNAL && target.id == LogicalTypeId::VARCHAR) ||
			  (src.id == LogicalTypeId::VARCHAR && target.id == LogicalTypeId::EXTERNAL) ||
			  (src.id == LogicalTypeId::UINTEGER && target.id == LogicalTypeId::EXTERNAL) ||
			  (src.id == LogicalTypeId::EXTERNAL && target.id == LogicalTypeId::UINTEGER)))
		kid = NativeKernelId::kCastReinterpret;

	if (kid == NativeKernelId::kNone)
		throw yaap::UnsupportedQueryException(
			"Unsupported query shape: cast from " + src.ToString() + " to " + target.ToString());

	if (enforce_numeric_typmod &&
		target.id == LogicalTypeId::DECIMAL &&
		!target.IsUnconstrainedDecimal() &&
		target.precision >= 1 && target.precision <= 38)
	{
		bind_data = KernelBindData::NumericTypmod(target.precision, target.scale);
	}

	BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
		kid, "cast", {src}, target, bind_data);
	return std::make_unique<yaap::BoundCastExpression>(std::move(child), target, std::move(bf), false);
}

BoundFunction
FunctionBinder::MakeHostScalarBinding(const std::string &func_name,
									  uint32_t func_oid,
									  uint32_t input_collid,
									  uint32_t result_type_oid,
									  int32_t result_typmod,
									  uint32_t result_collid,
									  const std::vector<LogicalType> &arg_types,
									  TypeRegistry &reg,
									  bool force_cstring_return,
									  bool func_variadic,
									  bool skip_acl_check)
{
	if (!OidIsValid(static_cast<Oid>(func_oid)) || arg_types.size() > kSigMaxInlineArgs)
		throw yaap::UnsupportedQueryException(
			"Unsupported query shape: host function oid/arity unsupported for " + func_name);

	ScopedSysCacheTuple proc_tup =
		ScopedSysCacheTuple::Search1(PROCOID, ObjectIdGetDatum(static_cast<Oid>(func_oid)));
	if (!proc_tup.valid())
		throw yaap::UnsupportedQueryException("Unsupported query shape: unknown pg_proc oid " + std::to_string(func_oid));

	Form_pg_proc proc = reinterpret_cast<Form_pg_proc>(GETSTRUCT(proc_tup.get()));
	const bool is_srf = proc->proretset;
	const char provol = proc->provolatile;
	const char propar = proc->proparallel;
	const bool is_strict = proc->proisstrict;
	const bool is_leakproof = proc->proleakproof;
	const bool has_support = OidIsValid(proc->prosupport);
	const Oid provariadic = proc->provariadic;
	const int pronargs = proc->pronargs;
	std::vector<Oid> proc_arg_oids(pronargs);
	for (int i = 0; i < pronargs; ++i)
		proc_arg_oids[i] = proc->proargtypes.values[i];
	proc_tup.Reset();

	if (is_srf || provol == PROVOLATILE_VOLATILE || propar != PROPARALLEL_SAFE)
		throw yaap::UnsupportedQueryException(
			"Unsupported query shape: function '" + func_name +
			"' is not parallel-safe/non-volatile scalar");

	const bool is_variadic_any = (provariadic == ANYOID && pronargs >= 1);
	const size_t fixed_nargs = is_variadic_any
		? static_cast<size_t>(pronargs - 1)
		: static_cast<size_t>(pronargs);
	if (is_variadic_any)
	{
		if (func_variadic)
		{
			if (arg_types.size() != static_cast<size_t>(pronargs))
				throw yaap::UnsupportedQueryException(
					"Unsupported query shape: explicit VARIADIC arity mismatch for " + func_name);
		}
		else if (arg_types.size() < fixed_nargs)
		{
			throw yaap::UnsupportedQueryException(
				"Unsupported query shape: insufficient args for variadic " + func_name);
		}
	}
	else if (static_cast<size_t>(pronargs) != arg_types.size())
	{
		throw yaap::UnsupportedQueryException(
			"Unsupported query shape: variadic/mismatched proc args for " + func_name);
	}

	TypeBindResult ret_bind;
	if (force_cstring_return)
	{
		ret_bind.logical_type = LogicalType::Varchar(
			static_cast<uint32_t>(result_collid),
			kCapPassThroughSafe | kCapByteHashEq);
		ret_bind.codec = BuildColumnCodecSpec(ret_bind.logical_type, reg);
		ret_bind.codec.host_type_tag = CSTRINGOID;
		ret_bind.codec.kind = PgCodecKind::kCString;
	}
	else
	{
		const bool any_varnum_arg = std::any_of(
			arg_types.begin(), arg_types.end(),
			[](const LogicalType &t) { return t.id == LogicalTypeId::VARNUMERIC; });
		ret_bind = TypeBinder::BindType(result_type_oid, result_typmod, result_collid, reg);
		/*
		 * Host functions returning an unconstrained NUMERIC (e.g. factorial,
		 * to_number, power, round on +/-Infinity) can produce magnitudes >= 10^15
		 * or special +/-Infinity/NaN values even when all inputs are non-wide
		 * integers, strings, or narrow decimals; always use the 128-bit bank.
		 * When any input is already VARNUMERIC (>128-bit), preserve VARNUMERIC
		 * even in bounded/fast numeric mode.
		 */
		if (result_type_oid == NUMERICOID && result_typmod < VARHDRSZ && any_varnum_arg)
		{
			ret_bind.logical_type = LogicalType::VarNumeric();
			ret_bind.codec = BuildColumnCodecSpec(ret_bind.logical_type, reg);
		}
		else if (result_type_oid == NUMERICOID && result_typmod < VARHDRSZ &&
				 ret_bind.logical_type.id == LogicalTypeId::DECIMAL)
		{
			ret_bind = TypeBinder::BindType(
				NUMERICOID, PgMakeNumericTypmod(38, yaap::core::kDefaultNumericScale), result_collid, reg);
			ret_bind.logical_type.flags |= yaap::core::kFlagUnconstrainedDecimal;
			ret_bind.codec.host_type_mod = -1;
		}
		if (pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT &&
			ret_bind.codec.kind == PgCodecKind::kNumericScaled)
		{
			ret_bind.codec.flags |= kPgCodecFlagAllowNumericRound;
		}
	}

	PgFuncBindingPayload payload{};
	std::memset(static_cast<void *>(&payload), 0, sizeof(payload));
	payload.func_oid = func_oid;
	payload.input_collid = input_collid;
	payload.return_codec = ret_bind.codec;
	payload.return_phys = static_cast<uint8_t>(ret_bind.logical_type.StoragePhysicalType());
	payload.fn_strict = is_strict ? 1 : 0;
	payload.provolatile = static_cast<uint8_t>(provol);
	payload.n_args = static_cast<uint8_t>(arg_types.size());
	payload.fn_variadic = func_variadic ? 1 : 0;
	payload.skip_acl_check = (force_cstring_return || skip_acl_check) ? 1 : 0;
	payload.has_pg_prosupport = has_support ? 1 : 0;

	uint8_t env_deps = kFuncEnvDepNone;
	if (OidIsValid(static_cast<Oid>(input_collid)) && !IsCCollation(input_collid))
		env_deps |= kFuncEnvDepCollation;
	if (ret_bind.logical_type.id == LogicalTypeId::TIMESTAMPTZ ||
		ret_bind.logical_type.id == LogicalTypeId::TIMETZ)
		env_deps |= kFuncEnvDepTimezone;
	if (provol != PROVOLATILE_IMMUTABLE)
		env_deps |= kFuncEnvDepSessionGuc;

	BoundFunction bf;
	bf.provider = FunctionProviderKind::HOST_ADAPTER;
	bf.native_kernel_id = NativeKernelId::kNone;
	bf.canonical_name = func_name;
	bf.kernel_hash = Fnv1a64(func_name);
	bf.signature.name = func_name;
	bf.signature.return_type = ret_bind.logical_type;
	bf.properties.deterministic = (provol == PROVOLATILE_IMMUTABLE);
	bf.properties.default_null_behavior = is_strict;
	bf.properties.can_throw_on_active_row =
		!(is_strict && !has_support && IsPgNonThrowingTemporalCmp(static_cast<Oid>(func_oid)));
	bf.properties.leakproof = is_leakproof;
	bf.properties.validates_const_args_on_null = has_support;
	/* PostgreSQL parallel workers inherit the session execution environment. */
	bf.properties.placement = ExecutionPlacement::ANY_WORKER;

	for (size_t i = 0; i < arg_types.size(); ++i)
	{
		const bool is_cstring_str_arg =
			(!is_variadic_any || i < fixed_nargs) &&
			proc_arg_oids[i] == CSTRINGOID &&
			arg_types[i].IsStringLike();
		if (!is_variadic_any || i < fixed_nargs)
		{
			if (!is_cstring_str_arg && !IsPolymorphicType(proc_arg_oids[i]))
				(void) TypeBinder::BindType(proc_arg_oids[i], -1, input_collid, reg);
		}
		else if (!arg_types[i].IsValid() || !arg_types[i].IsPassThroughSafe())
		{
			throw yaap::UnsupportedQueryException(
				"Unsupported query shape: unsupported variadic arg type for " + func_name);
		}
		if (arg_types[i].id == LogicalTypeId::TIMESTAMPTZ ||
			arg_types[i].id == LogicalTypeId::TIMETZ)
			env_deps |= kFuncEnvDepTimezone;
		payload.arg_codecs[i] = BuildColumnCodecSpec(arg_types[i], reg);
		if (is_cstring_str_arg)
		{
			payload.arg_codecs[i].host_type_tag = CSTRINGOID;
			payload.arg_codecs[i].kind = PgCodecKind::kCString;
		}
		payload.arg_phys[i] = static_cast<uint8_t>(arg_types[i].StoragePhysicalType());
		bf.signature.arg_types.push_back(arg_types[i]);
	}
	bf.properties.env_deps = env_deps;

	bf.host_payload.resize(sizeof(PgFuncBindingPayload));
	std::memcpy(bf.host_payload.data(), &payload, sizeof(PgFuncBindingPayload));
	return bf;
}

/*
 * Result typmod for an EXTRACT() that the native kernels do not cover and that
 * therefore runs as a host function: every unit of a timestamptz / timetz (the
 * session time zone decides) and the units left to PostgreSQL for a date /
 * timestamp (julian, isoyear, decade, century, millennium, microseconds,
 * milliseconds).
 *
 * PostgreSQL reports EXTRACT() with six decimals for second and epoch, three
 * for milliseconds, none for every other unit and for any unit of a date --
 * except julian of a timestamp / timestamptz, which adds the time of day as a
 * fraction of a day (PostgreSQL prints that division with 20 to 28 decimal
 * places, the more the smaller the numerator).  It gets the largest scale a
 * DECIMAL accepts, 18: a microsecond is 1.2e-11 of a day, so nothing of the
 * input is lost, and only the places beyond the 18th decimal differ from
 * PostgreSQL (12:00 rounded to whole days became the next day).  The monotonic units (year, epoch, julian, isoyear, decade, century, millennium)
 * of an infinite input are numeric +/-Infinity.  The wide NUMERIC carries both;
 * the default unconstrained NUMERIC(18,3) would print three decimals, round
 * julian to them, and cannot hold an infinity.  Units that are not a constant
 * keep the default.
 */
inline int32_t
ExtractHostResultTypmod(uint32_t func_oid,
						const std::vector<std::unique_ptr<yaap::Expression>> &children)
{
	int32_t scale = 0;
	if (static_cast<Oid>(func_oid) != F_EXTRACT_TEXT_DATE && children.size() == 2 && children[0] &&
		children[0]->type == yaap::ExpressionType::BOUND_CONSTANT)
	{
		const auto *unit = static_cast<const yaap::BoundConstantExpression *>(children[0].get());
		if (!unit->IsNull())
		{
			const std::string &raw_u = unit->Text();
			size_t b = 0;
			size_t e = raw_u.size();
			while (b < e && std::isspace(static_cast<unsigned char>(raw_u[b])))
				++b;
			while (e > b && std::isspace(static_cast<unsigned char>(raw_u[e - 1])))
				--e;
			const std::string u = ToLowerAscii(raw_u.substr(b, e - b));
			if (pg_yaap_numeric_mode == YAAP_NUMERIC_STRICT && (u == "julian" || u == "j"))
				return -1;
			scale = (u == "julian" || u == "j") ? 18
				: ((u == "second" || u == "seconds" || u == "s" || u == "sec" || u == "secs" || u == "epoch") ? 6
				   : ((u == "millisecond" || u == "milliseconds" || u == "ms" || u == "msec" || u == "msecs" ||
					   u == "msecond" || u == "mseconds") ? 3 : 0));
			return PgMakeNumericTypmod(38, scale);
		}
	}
	if (pg_yaap_numeric_mode == YAAP_NUMERIC_STRICT)
		return -1;
	return PgMakeNumericTypmod(38, scale);
}

std::unique_ptr<yaap::Expression>
FunctionBinder::BindFuncExpr(uint32_t func_oid,
							 uint32_t result_type_oid,
							 int32_t result_typmod_in,
							 uint32_t result_collid,
							 uint32_t input_collid,
							 std::vector<std::unique_ptr<yaap::Expression>> children,
							 TypeRegistry &reg,
							 bool func_variadic)
{
	const volatile int32_t result_typmod = result_typmod_in;
	/* Result typmod used when the call falls through to the host adapter. */
	volatile int32_t host_result_typmod = result_typmod;

	if (auto reduced_cmp = TryReduceDateTimestampConstCmp(
			static_cast<Oid>(func_oid), children, reg))
	{
		return reduced_cmp;
	}

	/* Check table-driven native binary ops & comparisons first. */
	switch (static_cast<Oid>(func_oid))
	{
#define YAAP_NATIVE_BIN(FOID, SYM, KID, WORK_TID, RHS_TID, OUT_TID)                                     \
		case FOID:                                                                                      \
		{                                                                                               \
			static_assert(LogicalTypeId::WORK_TID == LogicalTypeId::RHS_TID,                            \
						  "YAAP_NATIVE_BIN work type mismatch");                                        \
			if (children.size() == 2 && children[0] && children[1])                                     \
			{                                                                                           \
				LogicalType work_type = LogicalType::Invalid();                                         \
				LogicalType out_type = LogicalType::Invalid();                                          \
				if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::DECIMAL)                        \
				{                                                                                       \
					const bool any_varnum =                                                             \
						children[0]->return_type.id == LogicalTypeId::VARNUMERIC ||                     \
						children[1]->return_type.id == LogicalTypeId::VARNUMERIC;                       \
					if (any_varnum ||                                                                   \
						(pg_yaap_numeric_mode == YAAP_NUMERIC_STRICT && result_typmod < VARHDRSZ &&     \
						 !DecimalBinOpFitsStrict128(NativeKernelId::KID, children[0].get(), children[1].get()))) \
					{                                                                                   \
						children[0] = CastChildTo(std::move(children[0]), LogicalType::VarNumeric(), reg); \
						children[1] = CastChildTo(std::move(children[1]), LogicalType::VarNumeric(), reg); \
						break;                                                                          \
					}                                                                                   \
					ResolveNumericBinOpResultType(                                                      \
						result_type_oid, result_typmod, children[0].get(), children[1].get(),           \
						NativeKernelId::KID, reg, out_type);                                            \
					work_type = out_type;                                                               \
				}                                                                                       \
				else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::SMALLINT)                   \
				{                                                                                       \
					work_type = LogicalType::Smallint();                                                \
					out_type = work_type;                                                               \
				}                                                                                       \
				else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::INTEGER)                   \
				{                                                                                       \
					work_type = LogicalType::Integer();                                                 \
					out_type = (LogicalTypeId::OUT_TID == LogicalTypeId::SMALLINT)                      \
						? LogicalType::Smallint() : work_type;                                          \
				}                                                                                       \
				else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::BIGINT)                    \
				{                                                                                       \
					work_type = LogicalType::Bigint();                                                  \
					out_type = work_type;                                                               \
				}                                                                                       \
				else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::REAL)                      \
				{                                                                                       \
					work_type = LogicalType::Real();                                                    \
					out_type = work_type;                                                               \
				}                                                                                       \
				else                                                                                    \
				{                                                                                       \
					work_type = LogicalType::Double();                                                  \
					out_type = (LogicalTypeId::OUT_TID == LogicalTypeId::REAL)                          \
						? LogicalType::Real() : work_type;                                              \
				}                                                                                       \
				if (LogicalTypeId::WORK_TID != LogicalTypeId::DECIMAL)                                  \
				{                                                                                       \
					children[0] = CastChildTo(std::move(children[0]), work_type, reg);                  \
					children[1] = CastChildTo(std::move(children[1]), work_type, reg);                  \
				}                                                                                       \
				auto expr = MakeNativeCall(                                                             \
					SYM, NativeKernelId::KID, std::move(children), work_type);                          \
				if (out_type.id != work_type.id)                                                        \
					expr = CastChildTo(std::move(expr), out_type, reg);                                 \
				return expr;                                                                            \
			}                                                                                           \
			break;                                                                                      \
		}

#define YAAP_NATIVE_CMP(FOID, SYM, CKIND, KID, WORK_TID)                                                \
		case FOID:                                                                                      \
		{                                                                                               \
			if (children.size() == 2 && children[0] && children[1])                                     \
			{                                                                                           \
				if (LogicalTypeId::WORK_TID == LogicalTypeId::EXTERNAL)                                 \
				{                                                                                       \
					if (!children[0]->return_type.SupportsByteOrder() &&                                \
						CmpKind::CKIND != CmpKind::EQ && CmpKind::CKIND != CmpKind::NE)                 \
						break;                                                                          \
				}                                                                                       \
				else                                                                                    \
				{                                                                                       \
					LogicalType wt = LogicalType::Invalid();                                            \
					if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::CHAR1) wt = LogicalType::SingleByteChar(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::TINYINT) wt = LogicalType::Tinyint(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::SMALLINT) wt = LogicalType::Smallint(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::INTEGER) wt = LogicalType::Integer(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::BIGINT) wt = LogicalType::Bigint(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::UINTEGER) wt = LogicalType::UInteger(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::REAL) wt = LogicalType::Real(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::DOUBLE) wt = LogicalType::Double(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::DATE) wt = LogicalType::Date(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::TIMESTAMP) wt = LogicalType::Timestamp(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::TIMESTAMPTZ) wt = LogicalType::Timestamptz(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::TIME) wt = LogicalType::Time(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::BOOLEAN) wt = LogicalType::Boolean(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::UUID) wt = LogicalType::Uuid(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::VARBINARY) wt = LogicalType::Varbinary(); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::INTERVAL) wt = LogicalType::Interval(kCapPassThroughSafe); \
					else if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::TIMETZ) wt = LogicalType::Timetz(kCapPassThroughSafe | kCapByteHashEq); \
					if (wt.IsValid() && LogicalTypeId::WORK_TID != LogicalTypeId::DECIMAL)              \
					{                                                                                   \
						children[0] = CastChildTo(std::move(children[0]), wt, reg);                     \
						children[1] = CastChildTo(std::move(children[1]), wt, reg);                     \
					}                                                                                   \
				}                                                                                       \
				if constexpr (LogicalTypeId::WORK_TID == LogicalTypeId::DECIMAL)                        \
				{                                                                                       \
					if (children[0]->return_type.id == LogicalTypeId::VARNUMERIC ||                     \
						children[1]->return_type.id == LogicalTypeId::VARNUMERIC)                       \
					{                                                                                   \
						children[0] = CastChildTo(std::move(children[0]), LogicalType::VarNumeric(), reg); \
						children[1] = CastChildTo(std::move(children[1]), LogicalType::VarNumeric(), reg); \
						return MakeNativeCall(                                                          \
							SYM, NativeKernelId::kCmpVarNumeric, std::move(children),                   \
							LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::CKIND));               \
					}                                                                                   \
				}                                                                                       \
				return MakeNativeCall(                                                                  \
					SYM, NativeKernelId::KID, std::move(children),                                      \
					LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::CKIND));                       \
			}                                                                                           \
			break;                                                                                      \
		}

#include "postgres/functions/native_function_mapping.inc"
#undef YAAP_NATIVE_BIN
#undef YAAP_NATIVE_CMP

		/* Unary arithmetic */
		case F_INT2UM:
			if (children.size() == 1)
			{
				children[0] = CastChildTo(std::move(children[0]), LogicalType::Smallint(), reg);
				return MakeNativeCall("-", NativeKernelId::kNegI16Checked, std::move(children), LogicalType::Smallint());
			}
			break;
		case F_INT4UM:
			if (children.size() == 1)
			{
				children[0] = CastChildTo(std::move(children[0]), LogicalType::Integer(), reg);
				return MakeNativeCall("-", NativeKernelId::kNegI32Checked, std::move(children), LogicalType::Integer());
			}
			break;
		case F_INT8UM:
			if (children.size() == 1)
				return MakeNativeCall("-", NativeKernelId::kNegI64Checked, std::move(children), LogicalType::Bigint());
			break;
		case F_NUMERIC_UMINUS:
			if (children.size() == 1 && children[0] && children[0]->return_type.id == LogicalTypeId::DECIMAL)
			{
				const LogicalType out_t = children[0]->return_type;
				return MakeNativeCall("-", NativeKernelId::kNegDec, std::move(children), out_t);
			}
			break;
		case F_FLOAT4UM:
			if (children.size() == 1)
			{
				children[0] = CastChildTo(std::move(children[0]), LogicalType::Real(), reg);
				return MakeNativeCall("-", NativeKernelId::kNegF32, std::move(children), LogicalType::Real());
			}
			break;
		case F_FLOAT8UM:
			if (children.size() == 1)
			{
				children[0] = CastChildTo(std::move(children[0]), LogicalType::Double(), reg);
				return MakeNativeCall("-", NativeKernelId::kNegF64, std::move(children), LogicalType::Double());
			}
			break;
		case F_NUMERIC_UPLUS:
		case F_FLOAT4UP:
		case F_FLOAT8UP:
			if (children.size() == 1)
				return std::move(children[0]);
			break;

		case F_INT2ABS:
		case F_ABS_INT2:
			if (children.size() == 1)
			{
				children[0] = CastChildTo(std::move(children[0]), LogicalType::Smallint(), reg);
				return MakeNativeCall("abs", NativeKernelId::kAbsI16Checked, std::move(children), LogicalType::Smallint());
			}
			break;
		case F_INT4ABS:
		case F_ABS_INT4:
			if (children.size() == 1)
			{
				children[0] = CastChildTo(std::move(children[0]), LogicalType::Integer(), reg);
				return MakeNativeCall("abs", NativeKernelId::kAbsI32Checked, std::move(children), LogicalType::Integer());
			}
			break;
		case F_INT8ABS:
		case F_ABS_INT8:
			if (children.size() == 1)
				return MakeNativeCall("abs", NativeKernelId::kAbsI64Checked, std::move(children), LogicalType::Bigint());
			break;
		case F_NUMERIC_ABS:
		case F_ABS_NUMERIC:
			if (children.size() == 1 && children[0] && children[0]->return_type.id == LogicalTypeId::DECIMAL)
			{
				const LogicalType out_t = children[0]->return_type;
				return MakeNativeCall("abs", NativeKernelId::kAbsDec, std::move(children), out_t);
			}
			break;
		case F_FLOAT4ABS:
		case F_ABS_FLOAT4:
			if (children.size() == 1)
			{
				children[0] = CastChildTo(std::move(children[0]), LogicalType::Real(), reg);
				return MakeNativeCall("abs", NativeKernelId::kAbsF32, std::move(children), LogicalType::Real());
			}
			break;
		case F_FLOAT8ABS:
		case F_ABS_FLOAT8:
			if (children.size() == 1)
			{
				children[0] = CastChildTo(std::move(children[0]), LogicalType::Double(), reg);
				return MakeNativeCall("abs", NativeKernelId::kAbsF64, std::move(children), LogicalType::Double());
			}
			break;

		/* Numeric / Float rounding */
		case F_ROUND_NUMERIC:
			if (children.size() == 1 && children[0] && children[0]->return_type.id == LogicalTypeId::DECIMAL)
			{
				LogicalType out_t = children[0]->return_type;
				out_t.scale = 0;
				return MakeNativeCall("round", NativeKernelId::kRoundDec, std::move(children), out_t,
									  KernelBindData::RoundDigits(0));
			}
			break;
		case F_ROUND_NUMERIC_INT4:
			if (children.size() == 2 && children[0] && children[0]->return_type.id == LogicalTypeId::DECIMAL)
			{
				int64_t digits = 0;
				const auto &in_check = children[0]->return_type;
				const int in_int_chk = std::max<int>(0, static_cast<int>(in_check.precision) - static_cast<int>(in_check.scale));
				if (TryExtractConstInt64(children[1].get(), digits) &&
					digits >= std::numeric_limits<int32_t>::min() && digits <= 18 &&
					(pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT ||
					 (digits >= 0 && (in_int_chk + 1 + static_cast<int>(digits)) <= 38)))
				{
					std::vector<std::unique_ptr<yaap::Expression>> unary;
					unary.push_back(std::move(children[0]));
					const LogicalType &in_t = unary[0]->return_type;
					const int8_t out_scale = static_cast<int8_t>(std::max<int64_t>(0, digits));
					const int in_int = std::max<int>(
						0, static_cast<int>(in_t.precision) - static_cast<int>(in_t.scale));
					const int carry = (digits < static_cast<int64_t>(in_t.scale)) ? 1 : 0;
					const int needed_prec = in_int + carry + static_cast<int>(out_scale);
					const uint8_t out_prec =
						(in_t.precision > 18 || needed_prec > 18) ? 38 : 18;
					const LogicalType out_t = LogicalType::Decimal(out_prec, out_scale);
					return MakeNativeCall("round", NativeKernelId::kRoundDec, std::move(unary), out_t,
										  KernelBindData::RoundDigits(static_cast<int32_t>(digits)));
				}
			}
			break;
		case F_FLOOR_NUMERIC:
			if (children.size() == 1 && children[0] && children[0]->return_type.id == LogicalTypeId::DECIMAL)
			{
				LogicalType out_t = children[0]->return_type;
				out_t.scale = 0;
				return MakeNativeCall("floor", NativeKernelId::kFloorDec, std::move(children), out_t);
			}
			break;
		case F_CEIL_NUMERIC:
		case F_CEILING_NUMERIC:
			if (children.size() == 1 && children[0] && children[0]->return_type.id == LogicalTypeId::DECIMAL)
			{
				LogicalType out_t = children[0]->return_type;
				out_t.scale = 0;
				return MakeNativeCall("ceil", NativeKernelId::kCeilDec, std::move(children), out_t);
			}
			break;
		case F_ROUND_FLOAT8:
		case F_DROUND:
			if (children.size() == 1)
				return MakeNativeCall("round", NativeKernelId::kRoundF64, std::move(children), LogicalType::Double());
			break;
		case F_FLOOR_FLOAT8:
			if (children.size() == 1)
				return MakeNativeCall("floor", NativeKernelId::kFloorF64, std::move(children), LogicalType::Double());
			break;
		case F_CEIL_FLOAT8:
		case F_CEILING_FLOAT8:
			if (children.size() == 1)
				return MakeNativeCall("ceil", NativeKernelId::kCeilF64, std::move(children), LogicalType::Double());
			break;

		/* Date +/- int4 */
		case F_DATE_PLI:
			if (children.size() == 2)
				return MakeNativeCall("date_add_days", NativeKernelId::kDateAddDays, std::move(children), LogicalType::Date());
			break;
		case F_DATE_MII:
			if (children.size() == 2)
				return MakeNativeCall("date_sub_days", NativeKernelId::kDateSubDays, std::move(children), LogicalType::Date());
			break;

		/* Extract / Date_part / Date_trunc on non-tz DATE & TIMESTAMP (tz types carry kFuncEnvDepTimezone via host) */
		case F_EXTRACT_TEXT_DATE:
		case F_DATE_PART_TEXT_DATE:
		{
			DatetimeField field = DatetimeField::YEAR;
			if (children.size() == 2 && TryParseExtractField(children[0].get(), field) &&
				field != DatetimeField::HOUR && field != DatetimeField::MINUTE && field != DatetimeField::SECOND)
			{
				std::vector<std::unique_ptr<yaap::Expression>> unary;
				unary.push_back(std::move(children[1]));
				const bool is_part = (static_cast<Oid>(func_oid) == F_DATE_PART_TEXT_DATE);
				auto res = MakeNativeCall(
					"extract_date", NativeKernelId::kExtractDateField, std::move(unary),
					LogicalType::Decimal(38, 0), KernelBindData::Datetime(field));
				return is_part ? CastChildTo(std::move(res), LogicalType::Double(), reg) : std::move(res);
			}
			if (static_cast<Oid>(func_oid) == F_EXTRACT_TEXT_DATE)
				host_result_typmod = ExtractHostResultTypmod(func_oid, children);
			break;
		}
		case F_EXTRACT_TEXT_TIMESTAMP:
		case F_DATE_PART_TEXT_TIMESTAMP:
		{
			DatetimeField field = DatetimeField::YEAR;
			if (children.size() == 2 &&
				children[1] &&
				children[1]->return_type.id != LogicalTypeId::TIMESTAMPTZ &&
				children[1]->return_type.id != LogicalTypeId::TIMETZ &&
				TryParseExtractField(children[0].get(), field))
			{
				std::vector<std::unique_ptr<yaap::Expression>> unary;
				unary.push_back(std::move(children[1]));
				const bool is_part = (static_cast<Oid>(func_oid) == F_DATE_PART_TEXT_TIMESTAMP);
				/* PostgreSQL reports second and epoch with the microsecond fraction
				 * (EXTRACT returns numeric with six decimals); every other field is a
				 * whole number. */
				const bool fractional = (field == DatetimeField::SECOND || field == DatetimeField::EPOCH);
				auto res = MakeNativeCall(
					"extract_ts", NativeKernelId::kExtractTimestampField, std::move(unary),
					LogicalType::Decimal(38, fractional ? 6 : 0), KernelBindData::Datetime(field));
				return is_part ? CastChildTo(std::move(res), LogicalType::Double(), reg) : std::move(res);
			}
			if (static_cast<Oid>(func_oid) == F_EXTRACT_TEXT_TIMESTAMP)
				host_result_typmod = ExtractHostResultTypmod(func_oid, children);
			break;
		}
		case F_DATE_TRUNC_TEXT_TIMESTAMP:
		{
			DateTruncUnit unit = DateTruncUnit::DAY;
			if (children.size() == 2 &&
				children[1] &&
				children[1]->return_type.id != LogicalTypeId::TIMESTAMPTZ &&
				children[1]->return_type.id != LogicalTypeId::TIMETZ &&
				TryParseDateTruncUnit(children[0].get(), unit))
			{
				std::vector<std::unique_ptr<yaap::Expression>> unary;
				unary.push_back(std::move(children[1]));
				return MakeNativeCall(
					"date_trunc_ts", NativeKernelId::kDateTruncTimestamp, std::move(unary),
					LogicalType::Timestamp(), KernelBindData::DateTrunc(unit));
			}
			break;
		}

		/* EXTRACT() from timestamptz / timetz runs as a host function (it depends
		 * on the session time zone).  PostgreSQL reports it with a fixed number
		 * of decimals -- six for second and epoch, three for milliseconds, none
		 * for every other unit -- and as numeric +/-Infinity for the monotonic
		 * units of an infinite input; the wide NUMERIC with that scale carries both. */
		/* EXTRACT() that the native kernels do not cover -- every unit of a
		 * timestamptz / timetz (they depend on the session time zone), and the
		 * units the date / timestamp kernels leave to PostgreSQL (julian, isoyear,
		 * decade, century, millennium, microseconds, milliseconds) -- runs as a
		 * host function.  PostgreSQL reports it with a fixed number of decimals
		 * -- six for second and epoch, three for milliseconds, none for every
		 * other unit and for any unit of a date -- and as numeric +/-Infinity for
		 * the monotonic units of an infinite input; the wide NUMERIC with that
		 * scale carries both. */
		case F_EXTRACT_TEXT_TIME:
		case F_EXTRACT_TEXT_TIMESTAMPTZ:
		case F_EXTRACT_TEXT_TIMETZ:
		case F_EXTRACT_TEXT_INTERVAL:
			host_result_typmod = ExtractHostResultTypmod(func_oid, children);
			break;

		/* Collation-guarded string comparisons */
		case F_TEXTEQ:
		case F_TEXTNE:
		case F_BPCHAREQ:
		case F_BPCHARNE:
			if (children.size() == 2 && IsDeterministicCollation(input_collid))
			{
				const bool eq = (static_cast<Oid>(func_oid) == F_TEXTEQ || static_cast<Oid>(func_oid) == F_BPCHAREQ);
				if (static_cast<Oid>(func_oid) == F_BPCHAREQ || static_cast<Oid>(func_oid) == F_BPCHARNE)
				{
					auto is_single_byte_const = [](const yaap::Expression *e) -> bool {
						const auto *c = dynamic_cast<const yaap::BoundConstantExpression *>(e);
						if (c == nullptr || c->IsNull())
							return false;
						const std::string &bytes = c->val.HasRawBytes() ? c->val.GetRawBytes() : c->Text();
						if (bytes.size() != 1)
							return false;
						const uint8_t b = static_cast<uint8_t>(bytes[0]);
						return b != 0 && b != static_cast<uint8_t>(' ') && b < 0x80;
					};
					const bool lhs_col_sb = children[0] && children[0]->return_type.IsSingleByteChar();
					const bool rhs_col_sb = children[1] && children[1]->return_type.IsSingleByteChar();
					const int const_idx =
						(lhs_col_sb && is_single_byte_const(children[1].get())) ? 1 :
						((rhs_col_sb && is_single_byte_const(children[0].get())) ? 0 : -1);
					if (const_idx >= 0)
					{
						auto *cst = static_cast<yaap::BoundConstantExpression *>(children[const_idx].get());
						const auto &col_lt = children[1 - const_idx]->return_type;
						if (!cst->return_type.IsSingleByteChar())
						{
							cst->val.SetType(col_lt);
							cst->return_type = col_lt;
						}
						return MakeNativeCall(eq ? "=" : "<>", NativeKernelId::kCmpU8, std::move(children),
											  LogicalType::Boolean(), KernelBindData::Cmp(eq ? CmpKind::EQ : CmpKind::NE));
					}
				}
				return MakeNativeCall(eq ? "=" : "<>", NativeKernelId::kCmpStrEqNe, std::move(children),
									  LogicalType::Boolean(), KernelBindData::Cmp(eq ? CmpKind::EQ : CmpKind::NE));
			}
			break;
		case F_TEXT_LT:
		case F_TEXT_LE:
		case F_TEXT_GT:
		case F_TEXT_GE:
		case F_BPCHARLT:
		case F_BPCHARLE:
		case F_BPCHARGT:
		case F_BPCHARGE:
			if (children.size() == 2 && IsCCollation(input_collid))
			{
				CmpKind kind = CmpKind::LT;
				const char *sym = "<";
				switch (static_cast<Oid>(func_oid))
				{
					case F_TEXT_LE: case F_BPCHARLE: kind = CmpKind::LE; sym = "<="; break;
					case F_TEXT_GT: case F_BPCHARGT: kind = CmpKind::GT; sym = ">"; break;
					case F_TEXT_GE: case F_BPCHARGE: kind = CmpKind::GE; sym = ">="; break;
					default: break;
				}
				return MakeNativeCall(sym, NativeKernelId::kCmpStrOrder, std::move(children),
									  LogicalType::Boolean(), KernelBindData::Cmp(kind));
			}
			break;
		case F_NAMEEQ:
		case F_NAMENE:
			if (children.size() == 2 && IsDeterministicCollation(input_collid))
			{
				const bool eq = (static_cast<Oid>(func_oid) == F_NAMEEQ);
				return MakeNativeCall(eq ? "=" : "<>", NativeKernelId::kCmpBytesEqNe, std::move(children),
									  LogicalType::Boolean(), KernelBindData::Cmp(eq ? CmpKind::EQ : CmpKind::NE));
			}
			break;
		case F_NAMELT:
		case F_NAMELE:
		case F_NAMEGT:
		case F_NAMEGE:
			if (children.size() == 2 && IsCCollation(input_collid))
			{
				CmpKind kind = CmpKind::LT;
				const char *sym = "<";
				switch (static_cast<Oid>(func_oid))
				{
					case F_NAMELE: kind = CmpKind::LE; sym = "<="; break;
					case F_NAMEGT: kind = CmpKind::GT; sym = ">"; break;
					case F_NAMEGE: kind = CmpKind::GE; sym = ">="; break;
					default: break;
				}
				return MakeNativeCall(sym, NativeKernelId::kCmpBytesOrder, std::move(children),
									  LogicalType::Boolean(), KernelBindData::Cmp(kind));
			}
			break;

		/* LIKE / string ops */
		case F_TEXTLIKE:
		case F_TEXTNLIKE:
		case F_TEXTICLIKE:
		case F_TEXTICNLIKE:
		case F_BPCHARLIKE:
		case F_BPCHARNLIKE:
		case F_BPCHARICLIKE:
		case F_BPCHARICNLIKE:
		case F_NAMELIKE:
		case F_NAMENLIKE:
		case F_NAMEICLIKE:
		case F_NAMEICNLIKE:
			if (children.size() == 2 && DatabaseIsUtf8() && IsDeterministicCollation(input_collid))
			{
				NativeKernelId kid = NativeKernelId::kStrLike;
				const char *nm = "like";
				const Oid foid = static_cast<Oid>(func_oid);
				bool case_insensitive = false;
				if (foid == F_TEXTNLIKE || foid == F_BPCHARNLIKE || foid == F_NAMENLIKE)
				{
					kid = NativeKernelId::kStrNotLike;
					nm = "not_like";
				}
				else if (foid == F_TEXTICLIKE || foid == F_BPCHARICLIKE || foid == F_NAMEICLIKE)
				{
					kid = NativeKernelId::kStrILike;
					nm = "ilike";
					case_insensitive = true;
				}
				else if (foid == F_TEXTICNLIKE || foid == F_BPCHARICNLIKE || foid == F_NAMEICNLIKE)
				{
					kid = NativeKernelId::kStrNotILike;
					nm = "not_ilike";
					case_insensitive = true;
				}
				/* ILIKE folds case with the collation's ctype; the kernel only folds ASCII. */
				if (!case_insensitive || IsAsciiCaseCollation(input_collid))
					return MakeNativeCall(nm, kid, std::move(children), LogicalType::Boolean());
			}
			break;
		case F_SUBSTR_TEXT_INT4:
		case F_SUBSTR_TEXT_INT4_INT4:
		case F_SUBSTRING_TEXT_INT4:
		case F_SUBSTRING_TEXT_INT4_INT4:
			if ((children.size() == 2 || children.size() == 3) && DatabaseIsUtf8())
				return MakeNativeCall("substr", NativeKernelId::kStrSubstring, std::move(children),
									  TypeBinder::BindType(result_type_oid, result_typmod, result_collid, reg).logical_type);
			break;
		case F_LENGTH_TEXT:
		case F_CHAR_LENGTH_TEXT:
		case F_CHARACTER_LENGTH_TEXT:
		case F_TEXTLEN:
			if (children.size() == 1 && DatabaseIsUtf8())
				return MakeNativeCall("length", NativeKernelId::kStrLength, std::move(children), LogicalType::Integer());
			break;
		case F_OCTET_LENGTH_TEXT:
		case F_OCTET_LENGTH_BYTEA:
			if (children.size() == 1)
				return MakeNativeCall("octet_length", NativeKernelId::kStrByteLen, std::move(children), LogicalType::Integer());
			break;
		case F_BTRIM_TEXT:
		case F_BTRIM_TEXT_TEXT:
			if ((children.size() == 1 || children.size() == 2) && DatabaseIsUtf8())
				return MakeNativeCall("btrim", NativeKernelId::kStrBtrim, std::move(children),
									  TypeBinder::BindType(result_type_oid, result_typmod, result_collid, reg).logical_type);
			break;
		case F_LTRIM_TEXT:
		case F_LTRIM_TEXT_TEXT:
			if ((children.size() == 1 || children.size() == 2) && DatabaseIsUtf8())
				return MakeNativeCall("ltrim", NativeKernelId::kStrLtrim, std::move(children),
									  TypeBinder::BindType(result_type_oid, result_typmod, result_collid, reg).logical_type);
			break;
		case F_RTRIM_TEXT:
		case F_RTRIM_TEXT_TEXT:
			if ((children.size() == 1 || children.size() == 2) && DatabaseIsUtf8())
				return MakeNativeCall("rtrim", NativeKernelId::kStrRtrim, std::move(children),
									  TypeBinder::BindType(result_type_oid, result_typmod, result_collid, reg).logical_type);
			break;
		case F_REPLACE:
			if (children.size() == 3 && DatabaseIsUtf8() && IsDeterministicCollation(input_collid))
				return MakeNativeCall("replace", NativeKernelId::kStrReplace, std::move(children),
									  TypeBinder::BindType(result_type_oid, result_typmod, result_collid, reg).logical_type);
			break;
		case F_TEXTCAT:
			if (children.size() == 2)
				return MakeNativeCall("concat2", NativeKernelId::kStrConcat, std::move(children),
									  TypeBinder::BindType(result_type_oid, result_typmod, result_collid, reg).logical_type);
			break;
		case F_LOWER_TEXT:
		case F_UPPER_TEXT:
			/* lower_ascii/upper_ascii are only PostgreSQL's answer for a C ctype
			 * (pg_c_utf8 sorts like C but does not fold case like C). */
			if (children.size() == 1 && IsAsciiCaseCollation(input_collid))
			{
				const bool is_lower = (static_cast<Oid>(func_oid) == F_LOWER_TEXT);
				return MakeNativeCall(
					is_lower ? "lower_ascii" : "upper_ascii",
					is_lower ? NativeKernelId::kStrLower : NativeKernelId::kStrUpper,
					std::move(children),
					TypeBinder::BindType(result_type_oid, result_typmod, result_collid, reg).logical_type);
			}
			break;

		/* Explicit PG cast functions */
		case F_NUMERIC_INT2:
		case F_NUMERIC_INT4:
		case F_NUMERIC_INT8:
			if (children.size() == 1)
			{
				LogicalType dec_t = LogicalType::Invalid();
				if (result_typmod >= VARHDRSZ)
				{
					dec_t = TypeBinder::BindType(
						result_type_oid, result_typmod, result_collid, reg).logical_type;
				}
				else
				{
					dec_t = LogicalType::Decimal(
						(static_cast<Oid>(func_oid) == F_NUMERIC_INT8) ? 38 : 18, 0);
					dec_t.flags |= yaap::core::kFlagUnconstrainedDecimal;
				}
				return MakeExplicitCast(
					std::move(children[0]), dec_t, reg, result_typmod >= VARHDRSZ);
			}
			break;
		case F_INT4_INT2:
		case F_INT2_INT4:
		case F_INT8_INT4:
		case F_INT4_INT8:
		case F_INT8_INT2:
		case F_INT2_INT8:
		case F_BOOL_INT4:
		case F_INT4_BOOL:
		case F_INT8_OID:
		case F_OID:
		case F_INT2_NUMERIC:
		case F_INT4_NUMERIC:
		case F_INT8_NUMERIC:
		case F_INT2_FLOAT4:
		case F_INT2_FLOAT8:
		case F_INT4_FLOAT4:
		case F_INT4_FLOAT8:
		case F_INT8_FLOAT4:
		case F_INT8_FLOAT8:
		case F_FLOAT4_INT2:
		case F_FLOAT4_INT4:
		case F_FLOAT4_INT8:
		case F_FLOAT8_INT2:
		case F_FLOAT8_INT4:
		case F_FLOAT8_INT8:
		case F_FLOAT8_FLOAT4:
		case F_FLOAT4_FLOAT8:
		case F_NUMERIC_FLOAT4:
		case F_NUMERIC_FLOAT8:
		case F_FLOAT4_NUMERIC:
		case F_FLOAT8_NUMERIC:
		case F_DATE_TIMESTAMP:
		case F_TIMESTAMP_DATE:
		case F_TEXT_BPCHAR:
			if (children.size() == 1)
			{
				const LogicalType target =
					TypeBinder::BindType(result_type_oid, result_typmod, result_collid, reg).logical_type;
				return MakeExplicitCast(
					std::move(children[0]),
					target,
					reg,
					target.id == LogicalTypeId::DECIMAL && result_typmod >= VARHDRSZ);
			}
			break;
		case F_NUMERIC_NUMERIC_INT4:
			if (children.size() == 2)
			{
				int64_t tm = -1;
				uint8_t p = 0;
				int8_t s = 0;
				if (TryExtractConstInt64(children[1].get(), tm) &&
					tm >= VARHDRSZ &&
					TypeBinder::ExtractNumericPrecScale(static_cast<int32_t>(tm), p, s))
				{
					/*
					 * PostgreSQL parses float/text/int :: numeric(p, s) as an
					 * inner unconstrained numeric cast wrapped in
					 * numeric(numeric, typmod).  Fuse that wrapper away so
					 * precision and scale (e.g. scale > 3 or precision > 18)
					 * are applied directly without intermediate rounding or
					 * bank64 overflow at default (18, 3).  Explicitly
					 * constrained casts like (x::numeric(10,2))::numeric(10,4)
					 * keep both steps.
					 */
					std::unique_ptr<yaap::Expression> src_expr = std::move(children[0]);
					if (src_expr && src_expr->type == yaap::ExpressionType::BOUND_CAST)
					{
						auto *inner = static_cast<yaap::BoundCastExpression *>(src_expr.get());
						if (inner->bound_fn.IsNative())
						{
							const NativeKernelId ikid = inner->bound_fn.native_kernel_id;
							const bool can_fuse =
								(ikid == NativeKernelId::kCastFloatToDec ||
								 ikid == NativeKernelId::kCastStrToDec ||
								 ikid == NativeKernelId::kCastIntToDec) &&
								inner->return_type.IsUnconstrainedDecimal();
							if (can_fuse && inner->child)
							{
								auto unwrapped = std::move(inner->child);
								src_expr = std::move(unwrapped);
							}
						}
						else if (inner->return_type.id == LogicalTypeId::VARNUMERIC && inner->child &&
								 (inner->child->return_type.IsFloatingPoint() ||
								  inner->child->return_type.IsIntegral()))
						{
							auto unwrapped = std::move(inner->child);
							src_expr = std::move(unwrapped);
						}
					}
					else if (src_expr && src_expr->type == yaap::ExpressionType::BOUND_FUNCTION &&
							 src_expr->return_type.id == LogicalTypeId::VARNUMERIC)
					{
						auto *fn_in = static_cast<yaap::BoundFunctionExpression *>(src_expr.get());
						if (fn_in->function_name == "numeric_in" && fn_in->children.size() == 3 &&
							fn_in->children[0] && fn_in->children[0]->return_type.IsStringLike())
						{
							auto unwrapped = std::move(fn_in->children[0]);
							src_expr = std::move(unwrapped);
						}
					}
					return MakeExplicitCast(std::move(src_expr), LogicalType::Decimal(p, s), reg, true);
				}
			}
			break;
		default:
			break;
	}

	/* Fall back to host-side pg_proc evaluation for safe non-volatile parallel-safe PG functions */
	std::vector<LogicalType> arg_types;
	arg_types.reserve(children.size());
	for (const auto &ch : children)
	{
		if (!ch || !ch->return_type.IsValid())
			throw yaap::UnsupportedQueryException("Unsupported query shape: invalid host func child");
		arg_types.push_back(ch->return_type);
	}
	const std::string fname = LookupProcName(static_cast<Oid>(func_oid));
	bool mark_unconstrained_host_numeric = false;
	const bool is_builtin_pg_func = (static_cast<Oid>(func_oid) < FirstNormalObjectId);
	/* PG scale()/numeric_scale() inspects the runtime varlena dscale header
	 * (including trailing zeros); hash_numeric()/hash_numeric_extended() hash
	 * exact arbitrary-precision value digits. Fixed-scale DECIMAL(38, >=16)
	 * synthetic banks (e.g. variance()/avg()/stddev()/ln()/sqrt() in bounded
	 * mode) cannot preserve PG's dynamic per-value dscale or >16-digit
	 * non-terminating fractional precision. */
	if (is_builtin_pg_func &&
		(fname == "scale" || fname == "numeric_scale" ||
		 (pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT &&
		  (fname == "hash_numeric" || fname == "hash_numeric_extended"))) &&
		!arg_types.empty() &&
		arg_types[0].id == LogicalTypeId::DECIMAL &&
		arg_types[0].precision == 38 &&
		arg_types[0].scale >= 16)
	{
		throw yaap::UnsupportedQueryException(
			"Unsupported query shape: PG numeric " + fname +
			"() depends on dynamic arbitrary-precision scale");
	}
	const bool any_varnum_arg = std::any_of(
		arg_types.begin(), arg_types.end(),
		[](const LogicalType &t) { return t.id == LogicalTypeId::VARNUMERIC; });
	if (pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT &&
		!any_varnum_arg &&
		is_builtin_pg_func &&
		static_cast<Oid>(result_type_oid) == NUMERICOID &&
		host_result_typmod < VARHDRSZ)
	{
		enum class BuiltinNumericKind {
			None,
			SuperExponential,
			Power,
			ScaleZero,
			PreserveInputScale,
			Lcm,
			RoundOrTrunc2Arg,
			Scale16,
		};
		auto classify_numeric_fn = [](const std::string &n, size_t nargs) -> BuiltinNumericKind {
			if (n == "exp" || n == "numeric_exp" || n == "factorial" || n == "numeric_fac")
				return BuiltinNumericKind::SuperExponential;
			if (n == "power" || n == "pow" || n == "numeric_power")
				return BuiltinNumericKind::Power;
			if (n == "sign" || n == "numeric_sign" ||
				n == "scale" || n == "numeric_scale" ||
				n == "min_scale" || n == "numeric_min_scale" ||
				n == "width_bucket" ||
				n == "div" || n == "numeric_div_trunc" ||
				((n == "trunc" || n == "numeric_trunc") && nargs == 1))
				return BuiltinNumericKind::ScaleZero;
			if (n == "gcd" || n == "numeric_gcd" ||
				n == "numeric_inc" || n == "abs" || n == "numeric_abs" ||
				n == "trim_scale" || n == "numeric_trim_scale" ||
				n == "numeric_uplus" || n == "numeric_uminus")
				return BuiltinNumericKind::PreserveInputScale;
			if (n == "lcm" || n == "numeric_lcm")
				return BuiltinNumericKind::Lcm;
			if ((n == "trunc" || n == "numeric_trunc" ||
				 n == "round" || n == "numeric_round") && nargs == 2)
				return BuiltinNumericKind::RoundOrTrunc2Arg;
			if (n == "ln" || n == "numeric_ln" ||
				n == "log" || n == "numeric_log" ||
				n == "log10" || n == "numeric_log10" ||
				n == "sqrt" || n == "numeric_sqrt" ||
				n == "cbrt" || n == "radians" || n == "degrees" || n == "pi")
				return BuiltinNumericKind::Scale16;
			return BuiltinNumericKind::None;
		};

		const BuiltinNumericKind num_kind = classify_numeric_fn(fname, children.size());
		if (num_kind == BuiltinNumericKind::SuperExponential)
		{
			throw yaap::UnsupportedQueryException(
				"Unsupported query shape: unbounded super-exponential NUMERIC function '" + fname + "'");
		}
		if (num_kind == BuiltinNumericKind::Power)
		{
			auto unwrap_lossless_const = [](const yaap::Expression *e) -> const yaap::BoundConstantExpression * {
				while (e && e->type == yaap::ExpressionType::BOUND_CAST)
				{
					const auto &cast = static_cast<const yaap::BoundCastExpression &>(*e);
					if (cast.bound_fn.IsNative() &&
						(cast.bound_fn.native_kernel_id == NativeKernelId::kCastReinterpret ||
						 cast.bound_fn.native_kernel_id == NativeKernelId::kCastIntToDec ||
						 (cast.bound_fn.native_kernel_id == NativeKernelId::kCastIntToInt &&
						  cast.child &&
						  cast.child->return_type.StoragePhysicalType() <= cast.return_type.StoragePhysicalType())))
					{
						e = cast.child.get();
					}
					else
					{
						break;
					}
				}
				return (e && e->type == yaap::ExpressionType::BOUND_CONSTANT)
					? static_cast<const yaap::BoundConstantExpression *>(e)
					: nullptr;
			};
			auto is_small_nonneg_int_exp = [](const yaap::BoundConstantExpression *cc) -> bool {
				if (!cc)
					return false;
				if (cc->IsNull())
					return true;
				if (cc->return_type.IsIntegral() && cc->val.HasInt64())
				{
					const int64_t v = cc->val.GetInt64();
					return v >= 0 && v <= 4;
				}
				if (cc->return_type.id == LogicalTypeId::DECIMAL)
				{
					const int scale = cc->return_type.scale;
					if (scale < 0 || scale > 18)
						return false;
					NumericWideInt raw = 0;
					if (cc->val.HasInt128())
					{
						raw = cc->val.GetInt128();
						if (IsDecimalSpecial(raw))
							return false;
					}
					else if (cc->val.HasInt64())
					{
						const int64_t raw64 = cc->val.GetInt64();
						if (IsDecimalSpecial(raw64))
							return false;
						raw = WideIntFromInt64(raw64);
					}
					else
					{
						return false;
					}
					const NumericWideInt factor = Pow10WideSmall(scale);
					if (raw < 0 || (raw % factor) != 0)
						return false;
					const NumericWideInt iv = raw / factor;
					return iv >= 0 && iv <= 4;
				}
				return false;
			};
			const yaap::BoundConstantExpression *base_const =
				children.size() >= 1 ? unwrap_lossless_const(children[0].get()) : nullptr;
			const yaap::BoundConstantExpression *exp_const =
				children.size() >= 2 ? unwrap_lossless_const(children[1].get()) : nullptr;
			const bool both_const =
				children.size() == 2 &&
				base_const != nullptr &&
				exp_const != nullptr;
			const bool small_int_exp =
				children.size() == 2 && is_small_nonneg_int_exp(exp_const);
			if (!both_const && !small_int_exp)
			{
				throw yaap::UnsupportedQueryException(
					"Unsupported query shape: non-constant NUMERIC '" + fname + "' may exceed 128-bit precision/scale");
			}
			host_result_typmod = PgMakeNumericTypmod(38, 16);
			mark_unconstrained_host_numeric = true;
		}
		else if (num_kind == BuiltinNumericKind::ScaleZero)
		{
			host_result_typmod = PgMakeNumericTypmod(38, 0);
			mark_unconstrained_host_numeric = true;
		}
		else if (num_kind == BuiltinNumericKind::Lcm)
		{
			auto unwrap_const_arg = [](const yaap::Expression *e) -> const yaap::BoundConstantExpression * {
				while (e != nullptr && e->type == yaap::ExpressionType::BOUND_CAST)
				{
					const auto &cast = static_cast<const yaap::BoundCastExpression &>(*e);
					if (cast.bound_fn.IsNative() &&
						(cast.bound_fn.native_kernel_id == NativeKernelId::kCastReinterpret ||
						 cast.bound_fn.native_kernel_id == NativeKernelId::kCastIntToDec))
					{
						e = cast.child.get();
					}
					else
					{
						break;
					}
				}
				return (e != nullptr && e->type == yaap::ExpressionType::BOUND_CONSTANT)
					? static_cast<const yaap::BoundConstantExpression *>(e)
					: nullptr;
			};
			auto count_uint128_digits = [](unsigned __int128 v) noexcept -> int {
				int d = 0;
				while (v > 0)
				{
					++d;
					v /= 10u;
				}
				return d;
			};

			int max_scale = 0;
			std::vector<int> operand_int_digits;
			operand_int_digits.reserve(arg_types.size());
			for (size_t i = 0; i < arg_types.size(); ++i)
			{
				const auto &t = arg_types[i];
				if (t.id != LogicalTypeId::DECIMAL)
					continue;
				const yaap::Expression *ch = (i < children.size()) ? children[i].get() : nullptr;
				const yaap::BoundConstantExpression *c = unwrap_const_arg(ch);
				if (t.IsUnconstrainedDecimal() && c == nullptr)
				{
					throw yaap::UnsupportedQueryException(
						"Unsupported query shape: unconstrained NUMERIC '" + fname + "' may exceed 128-bit precision");
				}
				if (c != nullptr)
				{
					if (c->IsNull())
						continue;
					const LogicalType &ct = c->return_type;
					if (ct.id == LogicalTypeId::DECIMAL)
					{
						const int cs = static_cast<int>(ct.scale);
						if (cs < 0 || cs > 18)
						{
							throw yaap::UnsupportedQueryException(
								"Unsupported query shape: NUMERIC '" + fname + "' constant scale exceeds 128-bit range");
						}
						NumericWideInt raw = 0;
						if (c->val.HasInt128())
							raw = c->val.GetInt128();
						else if (c->val.HasInt64())
							raw = WideIntFromInt64(c->val.GetInt64());
						else
							throw yaap::UnsupportedQueryException(
								"Unsupported query shape: NUMERIC '" + fname + "' constant lacks fixed-point value");
						if (IsDecimalSpecial(raw))
							continue;
						const unsigned __int128 abs_raw = (raw < 0)
							? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(raw))
							: static_cast<unsigned __int128>(raw);
						const unsigned __int128 scale_factor =
							static_cast<unsigned __int128>(Pow10WideSmall(cs));
						const int int_digits = count_uint128_digits(abs_raw / scale_factor);
						max_scale = std::max(max_scale, cs);
						operand_int_digits.push_back(int_digits);
					}
					else if (ct.IsIntegral() && c->val.HasInt64())
					{
						const int64_t iv = c->val.GetInt64();
						const unsigned __int128 abs_iv = (iv < 0)
							? (static_cast<unsigned __int128>(0) -
							   static_cast<unsigned __int128>(static_cast<uint64_t>(iv)))
							: static_cast<unsigned __int128>(static_cast<uint64_t>(iv));
						operand_int_digits.push_back(count_uint128_digits(abs_iv));
					}
					else
					{
						const int op_scale = std::clamp<int>(t.scale, 0, 18);
						const int op_prec = (t.precision > 0) ? static_cast<int>(t.precision) : 18;
						max_scale = std::max(max_scale, op_scale);
						operand_int_digits.push_back(std::max(0, op_prec - op_scale));
					}
				}
				else
				{
					const int op_scale = static_cast<int>(t.scale);
					if (op_scale < 0 || op_scale > 18)
					{
						throw yaap::UnsupportedQueryException(
							"Unsupported query shape: NUMERIC '" + fname + "' scale exceeds 128-bit range");
					}
					const int op_prec = (t.precision > 0) ? static_cast<int>(t.precision) : 18;
					max_scale = std::max(max_scale, op_scale);
					operand_int_digits.push_back(std::max(0, op_prec - op_scale));
				}
			}
			/* When operands are scaled to common scale S = max_scale, operand i's
			 * scaled integer has up to (int_digits_i + S) digits, so the 128-bit
			 * scaled integer stored in DECIMAL(38, S) for lcm() has up to
			 * sum_i(int_digits_i + S) decimal digits. */
			int max_scaled_digits = 0;
			for (int idig : operand_int_digits)
				max_scaled_digits += idig + max_scale;
			if (max_scale > 18 || max_scaled_digits > 38)
			{
				throw yaap::UnsupportedQueryException(
					"Unsupported query shape: NUMERIC '" + fname + "' may exceed 128-bit precision");
			}
			host_result_typmod = PgMakeNumericTypmod(38, max_scale);
			mark_unconstrained_host_numeric = true;
		}
		else if (num_kind == BuiltinNumericKind::PreserveInputScale)
		{
			int max_scale = 0;
			for (const auto &t : arg_types)
			{
				if (t.id == LogicalTypeId::DECIMAL)
					max_scale = std::max(max_scale, static_cast<int>(t.scale));
			}
			host_result_typmod = PgMakeNumericTypmod(38, std::clamp(max_scale, 0, 18));
			mark_unconstrained_host_numeric = true;
		}
		else if (num_kind == BuiltinNumericKind::RoundOrTrunc2Arg)
		{
			int64_t digits = 0;
			if (TryExtractConstInt64(children[1].get(), digits))
			{
				const int clamped = static_cast<int>(std::clamp<int64_t>(digits, 0, 18));
				host_result_typmod = PgMakeNumericTypmod(38, clamped);
				mark_unconstrained_host_numeric = true;
			}
		}
		else if (num_kind == BuiltinNumericKind::Scale16)
		{
			host_result_typmod = PgMakeNumericTypmod(38, 16);
			mark_unconstrained_host_numeric = true;
		}
	}
	BoundFunction bf = MakeHostScalarBinding(
		fname, func_oid, input_collid, result_type_oid, host_result_typmod, result_collid,
		arg_types, reg, /*force_cstring_return=*/false, func_variadic);
	if (children.size() == 2)
	{
		switch (static_cast<Oid>(func_oid))
		{
			case F_DATE_EQ_TIMESTAMP:
			case F_TIMESTAMP_EQ_DATE:
				bf.bind_data = KernelBindData::Cmp(CmpKind::EQ);
				break;
			case F_DATE_NE_TIMESTAMP:
			case F_TIMESTAMP_NE_DATE:
				bf.bind_data = KernelBindData::Cmp(CmpKind::NE);
				break;
			case F_DATE_LT_TIMESTAMP:
			case F_TIMESTAMP_LT_DATE:
				bf.bind_data = KernelBindData::Cmp(CmpKind::LT);
				break;
			case F_DATE_LE_TIMESTAMP:
			case F_TIMESTAMP_LE_DATE:
				bf.bind_data = KernelBindData::Cmp(CmpKind::LE);
				break;
			case F_DATE_GT_TIMESTAMP:
			case F_TIMESTAMP_GT_DATE:
				bf.bind_data = KernelBindData::Cmp(CmpKind::GT);
				break;
			case F_DATE_GE_TIMESTAMP:
			case F_TIMESTAMP_GE_DATE:
				bf.bind_data = KernelBindData::Cmp(CmpKind::GE);
				break;
			default:
				break;
		}
	}
	if (children.size() == 2 && IsDeterministicCollation(input_collid))
	{
		switch (static_cast<Oid>(func_oid))
		{
			case F_TEXT_LT: case F_BPCHARLT: case F_NAMELT: bf.bind_data = KernelBindData::Cmp(CmpKind::LT); break;
			case F_TEXT_LE: case F_BPCHARLE: case F_NAMELE: bf.bind_data = KernelBindData::Cmp(CmpKind::LE); break;
			case F_TEXT_GT: case F_BPCHARGT: case F_NAMEGT: bf.bind_data = KernelBindData::Cmp(CmpKind::GT); break;
			case F_TEXT_GE: case F_BPCHARGE: case F_NAMEGE: bf.bind_data = KernelBindData::Cmp(CmpKind::GE); break;
			default: break;
		}
	}
	if (mark_unconstrained_host_numeric && bf.signature.return_type.id == LogicalTypeId::DECIMAL)
	{
		bf.signature.return_type.flags |= yaap::core::kFlagUnconstrainedDecimal;
		if (bf.host_payload.size() == sizeof(PgFuncBindingPayload))
		{
			PgFuncBindingPayload patched{};
			std::memcpy(&patched, bf.host_payload.data(), sizeof(PgFuncBindingPayload));
			patched.return_codec.host_type_mod = -1;
			std::memcpy(bf.host_payload.data(), &patched, sizeof(PgFuncBindingPayload));
		}
	}
	/* The binding's own result type: MakeHostScalarBinding may have widened an
	 * unconstrained NUMERIC result to the 128-bit bank. */
	const LogicalType ret_lt = bf.signature.return_type.IsValid()
		? bf.signature.return_type
		: TypeBinder::BindType(result_type_oid, host_result_typmod, result_collid, reg).logical_type;
	auto expr = std::make_unique<yaap::BoundFunctionExpression>(fname, std::move(bf), ret_lt);
	expr->children = std::move(children);
	return expr;
}

std::unique_ptr<yaap::Expression>
FunctionBinder::BindOpExpr(const char *op_name_fallback,
						   uint32_t func_oid,
						   uint32_t result_type_oid,
						   int32_t result_typmod,
						   uint32_t result_collid,
						   uint32_t input_collid,
						   std::vector<std::unique_ptr<yaap::Expression>> children,
						   TypeRegistry &reg)
{
	auto bound = BindFuncExpr(
		func_oid, result_type_oid, result_typmod, result_collid, input_collid, std::move(children), reg);
	if (op_name_fallback != nullptr && op_name_fallback[0] != '\0')
	{
		if (auto *fn = dynamic_cast<yaap::BoundFunctionExpression *>(bound.get()))
		{
			if (fn->bound_fn.IsHost())
			{
				/* Normalize PostgreSQL catalog LIKE/ILIKE operator tokens at the
				 * postgres boundary so downstream layers remain PG-token-free. */
				if (std::strcmp(op_name_fallback, "~~") == 0)
					fn->function_name = "like";
				else if (std::strcmp(op_name_fallback, "!~~") == 0)
					fn->function_name = "not_like";
				else if (std::strcmp(op_name_fallback, "~~*") == 0)
					fn->function_name = "ilike";
				else if (std::strcmp(op_name_fallback, "!~~*") == 0)
					fn->function_name = "not_ilike";
				else
					fn->function_name = op_name_fallback;
			}
		}
	}
	return bound;
}

std::unique_ptr<yaap::Expression>
FunctionBinder::BindCoerceViaIO(std::unique_ptr<yaap::Expression> child,
								uint32_t src_type_oid,
								int32_t src_typmod,
								uint32_t src_collid,
								uint32_t dst_type_oid,
								int32_t dst_typmod,
								uint32_t dst_collid,
								TypeRegistry &reg)
{
	if (!child)
		return nullptr;
	LogicalType src = child->return_type;
	const LogicalType dst = TypeBinder::BindType(dst_type_oid, dst_typmod, dst_collid, reg).logical_type;
	(void) src_typmod;
	(void) src_collid;

	if ((src.IsStringLike() && (dst.IsIntegral() || dst.id == LogicalTypeId::BOOLEAN ||
								dst.IsFloatingPoint() || dst.id == LogicalTypeId::DECIMAL ||
								dst.id == LogicalTypeId::VARNUMERIC) &&
		 dst.id != LogicalTypeId::UINTEGER) ||
		(((src.IsIntegral() && src.id != LogicalTypeId::UINTEGER) ||
		  src.id == LogicalTypeId::BOOLEAN ||
		  src.IsFloatingPoint() || src.id == LogicalTypeId::DECIMAL ||
		  src.id == LogicalTypeId::VARNUMERIC) &&
		 dst.id == LogicalTypeId::VARCHAR))
	{
		return MakeExplicitCast(
			std::move(child),
			dst,
			reg,
			dst.id == LogicalTypeId::DECIMAL && dst_typmod >= VARHDRSZ);
	}
	if (dst_type_oid == TEXTOID ||
		((dst_type_oid == VARCHAROID || dst_type_oid == BPCHAROID) && dst_typmod < VARHDRSZ))
	{
		int32 tm = src_typmod;
		Oid canonical_src = InvokePgKernelCall([&]() {
			return getBaseTypeAndTypmod(static_cast<Oid>(src_type_oid), &tm);
		});
		Oid typoutput = InvalidOid;
		bool typisvarlena = false;
		InvokePgKernelCall([&]() { getTypeOutputInfo(canonical_src, &typoutput, &typisvarlena); });
		if (OidIsValid(typoutput))
		{
			BoundFunction bf = MakeHostScalarBinding(
				LookupProcName(typoutput), typoutput, dst_collid,
				dst_type_oid, dst_typmod, dst_collid, {src}, reg, true);
			return std::make_unique<yaap::BoundCastExpression>(
				std::move(child), dst, std::move(bf), false);
		}
	}
	if (src.IsStringLike() && dst.IsValid() && dst.IsPassThroughSafe())
	{
		const Oid canonical_src = InvokePgKernelCall([&]() {
			return getBaseType(static_cast<Oid>(src_type_oid));
		});
		if (canonical_src == TEXTOID || canonical_src == VARCHAROID || canonical_src == BPCHAROID)
		{
			if (InvokePgKernelCall([&]() {
					return pg_yaap_compat_domain_has_constraints(static_cast<Oid>(dst_type_oid));
				}))
			{
				throw yaap::UnsupportedQueryException(
					"Unsupported query shape: CoerceViaIO to constrained domain " + dst.ToString());
			}
			int32 dtm = dst_typmod;
			const Oid canonical_dst = InvokePgKernelCall([&]() {
				return getBaseTypeAndTypmod(static_cast<Oid>(dst_type_oid), &dtm);
			});
			Oid typinput = InvalidOid;
			Oid typioparam = InvalidOid;
			InvokePgKernelCall([&]() {
				getTypeInputInfo(canonical_dst, &typinput, &typioparam);
			});
			if (OidIsValid(typinput))
			{
				bool can_bind_input = false;
				int pronargs = 0;
				{
					ScopedSysCacheTuple proc_tup =
						ScopedSysCacheTuple::Search1(PROCOID, ObjectIdGetDatum(typinput));
					if (proc_tup.valid())
					{
						Form_pg_proc proc = reinterpret_cast<Form_pg_proc>(GETSTRUCT(proc_tup.get()));
						pronargs = proc->pronargs;
						can_bind_input =
							proc->proisstrict &&
							!proc->proretset &&
							proc->provolatile != PROVOLATILE_VOLATILE &&
							proc->proparallel == PROPARALLEL_SAFE &&
							pronargs >= 1 && pronargs <= 3 &&
							proc->proargtypes.values[0] == CSTRINGOID &&
							(pronargs < 2 || proc->proargtypes.values[1] == OIDOID) &&
							(pronargs < 3 || proc->proargtypes.values[2] == INT4OID);
					}
				}
				if (can_bind_input)
				{
					if (src.IsSingleByteChar())
					{
						LogicalType mid = LogicalType::Bpchar(0, src.collation_tag, src.capabilities);
						BoundFunction char_to_str = FunctionRegistry::Instance().MakeNativeBoundFunction(
							NativeKernelId::kChar1ByteToStr, "cast", {src}, mid, KernelBindData::None());
						child = std::make_unique<yaap::BoundCastExpression>(
							std::move(child), mid, std::move(char_to_str), false);
						src = mid;
					}
					std::vector<LogicalType> arg_types;
					arg_types.push_back(src);
					if (pronargs >= 2)
						arg_types.push_back(LogicalType::UInteger());
					if (pronargs >= 3)
						arg_types.push_back(LogicalType::Integer());
					const std::string input_name = LookupProcName(typinput);
					BoundFunction bf = MakeHostScalarBinding(
						input_name,
						static_cast<uint32_t>(typinput),
						dst_collid,
						static_cast<uint32_t>(canonical_dst),
						dtm,
						dst_collid,
						arg_types,
						reg,
						/*force_cstring_return=*/false,
						/*func_variadic=*/false,
						/*skip_acl_check=*/true);
					const LogicalType ret_lt = bf.signature.return_type;
					if (pronargs == 1)
					{
						return std::make_unique<yaap::BoundCastExpression>(
							std::move(child), ret_lt, std::move(bf), false);
					}
					auto fn = std::make_unique<yaap::BoundFunctionExpression>(
						input_name, std::move(bf), ret_lt);
					fn->children.push_back(std::move(child));
					fn->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
						yaap::core::Value::UInteger(
							static_cast<uint32_t>(typioparam), std::to_string(typioparam))));
					if (pronargs >= 3)
					{
						fn->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
							yaap::core::Value::Integer(dtm, std::to_string(dtm))));
					}
					return fn;
				}
			}
		}
	}
	throw yaap::UnsupportedQueryException(
		"Unsupported query shape: CoerceViaIO from " + src.ToString() + " to " + dst.ToString());
}

yaap::WindowFunctionKind
FunctionBinder::ClassifyWindow(const std::string &win_name) noexcept
{
	const std::string lower = ToLowerAscii(win_name);
	if (lower == "row_number")  return yaap::WindowFunctionKind::ROW_NUMBER;
	if (lower == "rank")        return yaap::WindowFunctionKind::RANK;
	if (lower == "dense_rank")  return yaap::WindowFunctionKind::DENSE_RANK;
	if (lower == "sum")         return yaap::WindowFunctionKind::SUM;
	if (lower == "count")       return yaap::WindowFunctionKind::COUNT;
	if (lower == "avg")         return yaap::WindowFunctionKind::AVG;
	if (lower == "min")         return yaap::WindowFunctionKind::MIN;
	if (lower == "max")         return yaap::WindowFunctionKind::MAX;
	if (lower == "lag")         return yaap::WindowFunctionKind::LAG;
	if (lower == "lead")        return yaap::WindowFunctionKind::LEAD;
	if (lower == "first_value")  return yaap::WindowFunctionKind::FIRST_VALUE;
	if (lower == "last_value")   return yaap::WindowFunctionKind::LAST_VALUE;
	if (lower == "nth_value")    return yaap::WindowFunctionKind::NTH_VALUE;
	if (lower == "ntile")        return yaap::WindowFunctionKind::NTILE;
	if (lower == "percent_rank") return yaap::WindowFunctionKind::PERCENT_RANK;
	if (lower == "cume_dist")    return yaap::WindowFunctionKind::CUME_DIST;
	return yaap::WindowFunctionKind::UNKNOWN;
}

}  // namespace yaap::postgres
