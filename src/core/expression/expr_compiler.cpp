#include "expression/expr_compiler.hpp"

#include "functions/function_registry.hpp"
#include "functions/kernels/in_const_set.hpp"
#include "types/decimal.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>

namespace yaap::core {

using yaap::BoundCaseExpression;
using yaap::BoundCastExpression;
using yaap::BoundColumnRefExpression;
using yaap::BoundConjunctionExpression;
using yaap::BoundConstantExpression;
using yaap::BoundFunctionExpression;
using yaap::ColumnBinding;
using yaap::ConjunctionKind;
using yaap::Expression;
using yaap::ExpressionType;

namespace {

inline constexpr int32_t kPostgresEpochUnixDays = 10957;  /* 2000-01-01 minus 1970-01-01 */
inline constexpr int32_t kPgDateInfinity = std::numeric_limits<int32_t>::max();
inline constexpr int32_t kPgDateNegInfinity = std::numeric_limits<int32_t>::min();
inline constexpr int64_t kPgTimestampInfinity = std::numeric_limits<int64_t>::max();
inline constexpr int64_t kPgTimestampNegInfinity = std::numeric_limits<int64_t>::min();

bool
EqualsIgnoreCaseAscii(const std::string &s, const char *lit) noexcept
{
	if (lit == nullptr)
		return false;
	size_t i = 0;
	for (; i < s.size() && lit[i] != '\0'; ++i)
	{
		if (std::tolower(static_cast<unsigned char>(s[i])) !=
			std::tolower(static_cast<unsigned char>(lit[i])))
			return false;
	}
	return i == s.size() && lit[i] == '\0';
}

bool
EqualsIgnoreCaseTrimmed(const std::string &s, const char *lit) noexcept
{
	size_t b = 0;
	size_t e = s.size();
	while (b < e && std::isspace(static_cast<unsigned char>(s[b])))
		++b;
	while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])))
		--e;
	const size_t n = e - b;
	size_t i = 0;
	for (; i < n && lit[i] != '\0'; ++i)
	{
		if (std::tolower(static_cast<unsigned char>(s[b + i])) !=
			std::tolower(static_cast<unsigned char>(lit[i])))
			return false;
	}
	return i == n && lit[i] == '\0';
}

bool
TryParseInt64Text(const std::string &s, int64_t &out) noexcept
{
	const char *ptr = s.c_str();
	char *end = nullptr;
	errno = 0;
	long long parsed = std::strtoll(ptr, &end, 10);
	if (errno != 0 || end == ptr)
		return false;
	while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
		++end;
	if (*end != '\0')
		return false;
	out = static_cast<int64_t>(parsed);
	return true;
}

bool
TryParseUInt32Text(const std::string &s, uint32_t &out) noexcept
{
	const char *ptr = s.c_str();
	char *end = nullptr;
	errno = 0;
	unsigned long parsed = std::strtoul(ptr, &end, 10);
	if (errno != 0 || end == ptr || parsed > UINT32_MAX)
		return false;
	while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
		++end;
	if (*end != '\0')
		return false;
	out = static_cast<uint32_t>(parsed);
	return true;
}

bool
TryParseBoolText(const std::string &s, bool &out) noexcept
{
	if (EqualsIgnoreCaseAscii(s, "true") ||
		EqualsIgnoreCaseAscii(s, "t") ||
		s == "1")
	{
		out = true;
		return true;
	}
	if (EqualsIgnoreCaseAscii(s, "false") ||
		EqualsIgnoreCaseAscii(s, "f") ||
		s == "0")
	{
		out = false;
		return true;
	}
	return false;
}

bool
TryParseFloatText(const std::string &s, double &out) noexcept
{
	size_t b = 0;
	size_t e = s.size();
	while (b < e && std::isspace(static_cast<unsigned char>(s[b])))
		++b;
	while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])))
		--e;
	if (b == e)
		return false;

	const std::string trimmed = s.substr(b, e - b);
	if (EqualsIgnoreCaseAscii(trimmed, "nan"))
	{
		out = std::numeric_limits<double>::quiet_NaN();
		return true;
	}
	if (EqualsIgnoreCaseAscii(trimmed, "inf") ||
		EqualsIgnoreCaseAscii(trimmed, "+inf") ||
		EqualsIgnoreCaseAscii(trimmed, "infinity") ||
		EqualsIgnoreCaseAscii(trimmed, "+infinity"))
	{
		out = std::numeric_limits<double>::infinity();
		return true;
	}
	if (EqualsIgnoreCaseAscii(trimmed, "-inf") ||
		EqualsIgnoreCaseAscii(trimmed, "-infinity"))
	{
		out = -std::numeric_limits<double>::infinity();
		return true;
	}

	const char *ptr = trimmed.c_str();
	char *end = nullptr;
	errno = 0;
	const double parsed = std::strtod(ptr, &end);
	if (errno != 0 || end == ptr || *end != '\0')
		return false;
	out = parsed;
	return true;
}

bool
IsLeapYear(int64_t y) noexcept
{
	return (y % 4 == 0) && (y % 100 != 0 || y % 400 == 0);
}

int
DaysInMonth(int64_t y, int m) noexcept
{
	static constexpr int kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
	if (m < 1 || m > 12)
		return 0;
	if (m == 2 && IsLeapYear(y))
		return 29;
	return kDays[m - 1];
}

int64_t
DaysFromCivil(int64_t y, unsigned m, unsigned d) noexcept
{
	y -= m <= 2;
	const int64_t era = (y >= 0 ? y : y - 399) / 400;
	const unsigned yoe = static_cast<unsigned>(y - era * 400);
	const unsigned doy = (153 * (m + (m > 2 ? static_cast<unsigned>(-3) : 9)) + 2) / 5 + d - 1;
	const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
	return era * 146097 + static_cast<int64_t>(doe) - 719468;
}

bool
ParseTwoDigits(const char *p, int &out) noexcept
{
	if (!std::isdigit(static_cast<unsigned char>(p[0])) ||
		!std::isdigit(static_cast<unsigned char>(p[1])))
		return false;
	out = (p[0] - '0') * 10 + (p[1] - '0');
	return true;
}

bool
TryParseIsoDatePrefix(const char *p, const char *end, int32_t &out_pg_date, const char *&after_date) noexcept
{
	const char *y_start = p;
	while (p < end && std::isdigit(static_cast<unsigned char>(*p)))
		++p;
	const size_t y_digits = static_cast<size_t>(p - y_start);
	if (y_digits < 4 || p + 6 > end || p[0] != '-' || p[3] != '-')
		return false;
	int64_t year = 0;
	for (const char *q = y_start; q < y_start + y_digits; ++q)
		year = year * 10 + (*q - '0');
	int month = 0;
	int day = 0;
	if (!ParseTwoDigits(p + 1, month) || !ParseTwoDigits(p + 4, day))
		return false;
	if (month < 1 || month > 12 || day < 1 || day > DaysInMonth(year, month))
		return false;
	const int64_t unix_days = DaysFromCivil(year, static_cast<unsigned>(month), static_cast<unsigned>(day));
	const int64_t pg_days = unix_days - kPostgresEpochUnixDays;
	if (pg_days <= kPgDateNegInfinity || pg_days >= kPgDateInfinity)
		return false;
	out_pg_date = static_cast<int32_t>(pg_days);
	after_date = p + 6;
	return true;
}

bool
TryParseIsoTimeBody(const char *p, const char *end, int64_t &out_usec, const char *&after_time) noexcept
{
	if (p + 8 > end || p[2] != ':' || p[5] != ':')
		return false;
	int hour = 0;
	int minute = 0;
	int second = 0;
	if (!ParseTwoDigits(p, hour) || !ParseTwoDigits(p + 3, minute) || !ParseTwoDigits(p + 6, second))
		return false;
	if (hour < 0 || hour > 24 || minute < 0 || minute > 59 || second < 0 || second > 59)
		return false;
	if (hour == 24 && (minute != 0 || second != 0))
		return false;
	p += 8;
	int64_t frac_us = 0;
	if (p < end && *p == '.')
	{
		++p;
		int64_t mult = 100000;
		while (p < end && std::isdigit(static_cast<unsigned char>(*p)))
		{
			if (mult > 0)
			{
				frac_us += static_cast<int64_t>(*p - '0') * mult;
				mult /= 10;
			}
			++p;
		}
		if (hour == 24 && frac_us != 0)
			return false;
	}
	out_usec = ((static_cast<int64_t>(hour) * 3600LL +
				 static_cast<int64_t>(minute) * 60LL +
				 static_cast<int64_t>(second)) *
				1000000LL) +
			   frac_us;
	after_time = p;
	return true;
}

bool
TryParseDateText(const std::string &s, int32_t &out) noexcept
{
	if (EqualsIgnoreCaseTrimmed(s, "infinity") || EqualsIgnoreCaseTrimmed(s, "+infinity"))
	{
		out = kPgDateInfinity;
		return true;
	}
	if (EqualsIgnoreCaseTrimmed(s, "-infinity"))
	{
		out = kPgDateNegInfinity;
		return true;
	}
	size_t b = 0;
	size_t e = s.size();
	while (b < e && std::isspace(static_cast<unsigned char>(s[b])))
		++b;
	while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])))
		--e;
	const char *after = nullptr;
	if (TryParseIsoDatePrefix(s.data() + b, s.data() + e, out, after) && after == s.data() + e)
		return true;
	int64_t raw = 0;
	if (TryParseInt64Text(s, raw) && raw >= INT32_MIN && raw <= INT32_MAX)
	{
		out = static_cast<int32_t>(raw);
		return true;
	}
	return false;
}

bool
TryParseTimeText(const std::string &s, int64_t &out) noexcept
{
	size_t b = 0;
	size_t e = s.size();
	while (b < e && std::isspace(static_cast<unsigned char>(s[b])))
		++b;
	while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])))
		--e;
	const char *after = nullptr;
	if (TryParseIsoTimeBody(s.data() + b, s.data() + e, out, after) && after == s.data() + e)
		return true;
	return TryParseInt64Text(s, out);
}

bool
TryParseTimestampText(const std::string &s, int64_t &out) noexcept
{
	if (EqualsIgnoreCaseTrimmed(s, "infinity") || EqualsIgnoreCaseTrimmed(s, "+infinity"))
	{
		out = kPgTimestampInfinity;
		return true;
	}
	if (EqualsIgnoreCaseTrimmed(s, "-infinity"))
	{
		out = kPgTimestampNegInfinity;
		return true;
	}
	size_t b = 0;
	size_t e = s.size();
	while (b < e && std::isspace(static_cast<unsigned char>(s[b])))
		++b;
	while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])))
		--e;
	int32_t pg_date = 0;
	const char *p = nullptr;
	if (TryParseIsoDatePrefix(s.data() + b, s.data() + e, pg_date, p))
	{
		int64_t time_us = 0;
		if (p == s.data() + e)
		{
			out = static_cast<int64_t>(pg_date) * 86400000000LL;
			return true;
		}
		if ((*p == ' ' || *p == 'T' || *p == 't') &&
			TryParseIsoTimeBody(p + 1, s.data() + e, time_us, p))
		{
			if (p == s.data() + e)
			{
				out = static_cast<int64_t>(pg_date) * 86400000000LL + time_us;
				return true;
			}
			/* Support explicit UTC suffix ('Z' / '+00' / '+00:00') cleanly. */
			if ((*p == 'Z' || *p == 'z') && p + 1 == s.data() + e)
			{
				out = static_cast<int64_t>(pg_date) * 86400000000LL + time_us;
				return true;
			}
		}
	}
	return TryParseInt64Text(s, out);
}

bool
TryParseDecimalWideConstant(const BoundConstantExpression *c,
							int8_t target_scale,
							bool &out_fits_int64,
							int64_t &out_i64,
							NumericWideInt &out_wide)
{
	if (c == nullptr || c->IsNull())
		return false;
	if (c->val.HasInt64())
	{
		out_fits_int64 = true;
		out_i64 = c->val.GetInt64();
		/* A DECIMAL of the 64-bit bank keeps -Infinity / Infinity / NaN when it
		 * is read in the 128-bit bank. */
		const LogicalType const_type = c->return_type.IsValid() ? c->return_type : c->val.type();
		out_wide = (const_type.id == LogicalTypeId::DECIMAL) ? DecimalWiden(out_i64)
															 : WideIntFromInt64(out_i64);
		return true;
	}
	if (c->val.HasInt128())
	{
		out_wide = c->val.GetInt128();
		out_fits_int64 = DecimalFitsBank64(out_wide);
		if (out_fits_int64)
			out_i64 = static_cast<int64_t>(WideIntLow64(out_wide));
		return true;
	}

	DecimalSpecial special_kind = DecimalSpecial::kNone;
	if (ParseDecimalSpecial(c->Text(), special_kind))
	{
		out_fits_int64 = true;
		switch (special_kind)
		{
			case DecimalSpecial::kNegInf:
				out_i64 = kDecimal64NegInfinity;
				out_wide = kDecimalNegInfinity;
				return true;
			case DecimalSpecial::kPosInf:
				out_i64 = kDecimal64Infinity;
				out_wide = kDecimalInfinity;
				return true;
			case DecimalSpecial::kNaN:
				out_i64 = kDecimal64NaN;
				out_wide = kDecimalNaN;
				return true;
			case DecimalSpecial::kNone:
				break;
		}
	}

	if (EqualsIgnoreCaseAscii(c->Text(), "true") || EqualsIgnoreCaseAscii(c->Text(), "false"))
	{
		const int64_t base_val = EqualsIgnoreCaseAscii(c->Text(), "true") ? 1 : 0;
		int64_t factor = 1;
		if (!Pow10Int64(target_scale, factor))
			return false;
		out_i64 = base_val * factor;
		out_wide = WideIntFromInt64(out_i64);
		out_fits_int64 = DecimalFitsBank64(out_wide);
		return true;
	}

	int8_t parsed_scale = 0;
	int64_t parsed_i64 = 0;
	bool parsed_wide = false;
	if (!ParseDecimalStringScaled(c->Text(), target_scale, false,
								  parsed_scale, parsed_i64, out_wide, parsed_wide))
		return false;

	out_fits_int64 = DecimalFitsBank64(out_wide);
	if (out_fits_int64)
		out_i64 = static_cast<int64_t>(WideIntLow64(out_wide));
	return true;
}

bool
IsSynthesizedComparisonName(const std::string &name) noexcept
{
	return name == "=" || name == "==" || name == "<>" || name == "!=" ||
		   name == "<" || name == "<=" || name == ">" || name == ">=" ||
		   name == "is_distinct" || name == "is_not_distinct";
}

bool
IsSynthesizedArithName(const std::string &name) noexcept
{
	return name == "+" || name == "-" || name == "*" || name == "/" || name == "%";
}

bool
ResolveInputColumn(const ColumnBinding &binding,
				   const std::vector<ExprInputColumn> &inputs,
				   const ExprInputColumn *&out_col) noexcept
{
	for (const auto &in : inputs)
	{
		if (in.has_primary &&
			in.primary_binding.table_index.index == binding.table_index.index &&
			in.primary_binding.column_index.index == binding.column_index.index)
		{
			out_col = &in;
			return true;
		}
	}
	for (const auto &in : inputs)
	{
		if (in.has_fallback &&
			in.fallback_binding.table_index.index == binding.table_index.index &&
			in.fallback_binding.column_index.index == binding.column_index.index)
		{
			out_col = &in;
			return true;
		}
	}
	out_col = nullptr;
	return false;
}

class ExprCompiler {
public:
	ExprCompiler(ExprProgram &program,
				 uint16_t &next_output_slot,
				 const std::vector<ExprInputColumn> &inputs,
				 const std::vector<MaterializedExprSlot> *cache,
				 const RuntimeValueResolver *runtime_resolver = nullptr,
				 const RuntimeParamBinder *runtime_param_binder = nullptr)
		: program_(program),
		  next_output_slot_(next_output_slot),
		  inputs_(inputs),
		  cache_(cache),
		  runtime_resolver_(runtime_resolver),
		  runtime_param_binder_(runtime_param_binder)
	{}

	bool CompileRoot(const Expression *expr,
					 bool force_new_output_slot,
					 ExprCompileResult &out,
					 bool keep_output_in_scratch = false)
	{
		if (expr == nullptr)
			return false;

		ResetScratchAllocator();
		mask_branch_depth_ = 0;
		local_cse_.clear();
		cse_candidates_.clear();

		if (!force_new_output_slot && cache_ != nullptr)
		{
			for (const auto &entry : *cache_)
			{
				if (entry.expr == expr)
				{
					out = ExprCompileResult{entry.slot, entry.phys, entry.type, entry.scale};
					return true;
				}
			}
		}

		if (expr->type == ExpressionType::BOUND_COLUMN_REF && !force_new_output_slot)
		{
			const auto *col_expr = static_cast<const BoundColumnRefExpression *>(expr);
			const ExprInputColumn *src_col = nullptr;
			if (!ResolveColumn(col_expr, src_col) || src_col == nullptr)
				return false;
			LogicalType lt = src_col->type;
			if (col_expr->return_type.IsValid() &&
				col_expr->return_type.id == lt.id &&
				col_expr->return_type.StoragePhysicalType() == lt.StoragePhysicalType())
			{
				const uint16_t preserved_single_byte = lt.flags & kFlagBpcharSingleByte;
				lt.collation_tag = col_expr->return_type.collation_tag;
				lt.capabilities = col_expr->return_type.capabilities;
				lt.flags = static_cast<uint16_t>((col_expr->return_type.flags & ~kFlagBpcharSingleByte) |
												 preserved_single_byte);
			}
			const PhysicalType phys = src_col->storage_phys;
			if (phys == PhysicalType::STRING && lt.IsSingleByteChar())
				lt.flags &= ~kFlagBpcharSingleByte;
			const int8_t scale = (lt.id == LogicalTypeId::DECIMAL) ? lt.scale : int8_t{0};
			if (keep_output_in_scratch)
			{
				if (program_.steps.size() > UINT16_MAX)
					return false;
				program_.exprs.push_back(BoundExprDesc{
					static_cast<uint16_t>(program_.steps.size()),
					0,
					src_col->chunk_slot,
					scale,
					0});
			}
			out = ExprCompileResult{
				src_col->chunk_slot,
				phys,
				lt,
				scale};
			return true;
		}

		const size_t saved_steps = program_.steps.size();
		const size_t saved_extra = program_.extra_args.size();
		const size_t saved_bytes = program_.const_bytes.size();
		const size_t saved_funcs = program_.func_bindings.size();
		const size_t saved_blob = program_.host_func_blob.size();
		const uint16_t saved_out_slot = next_output_slot_;
		const uint16_t saved_max_scratch = program_.max_scratch_slots;
		const std::vector<uint64_t> saved_scratch_words = free_scratch_words_;
		const uint16_t first_step = static_cast<uint16_t>(saved_steps);

		auto rollback = [&]() {
			program_.steps.resize(saved_steps);
			program_.extra_args.resize(saved_extra);
			program_.const_bytes.resize(saved_bytes);
			program_.func_bindings.resize(saved_funcs);
			program_.host_func_blob.resize(saved_blob);
			program_.max_scratch_slots = saved_max_scratch;
			next_output_slot_ = saved_out_slot;
			free_scratch_words_ = saved_scratch_words;
			ClearPinnedCseMask();
			mask_branch_depth_ = 0;
			local_cse_.clear();
			cse_candidates_.clear();
		};

		PreScanCse(expr, 0, 0);
		cse_candidates_.erase(
			std::remove_if(cse_candidates_.begin(), cse_candidates_.end(),
				[](const CseCandidate &c) { return c.uses < 2; }),
			cse_candidates_.end());
		if (cse_candidates_.size() > 16)
			cse_candidates_.resize(16);

		StepOperand val_op{};
		if (!CompileNode(expr, val_op) || !ok_)
		{
			rollback();
			return false;
		}

		if (!keep_output_in_scratch && (IsExprScratchSlot(val_op.slot) || force_new_output_slot))
		{
			if (next_output_slot_ >= kExprMaxChunkSlots)
			{
				rollback();
				return false;
			}
			const StepOperand old_op = val_op;
			const uint16_t dst_slot = next_output_slot_++;
			const bool can_retarg_last =
				IsExprScratchSlot(val_op.slot) &&
				!IsCsePinnedSlot(val_op.slot) &&
				program_.steps.size() > saved_steps &&
				program_.steps.back().kind != StepKind::MASK_CASE_END &&
				program_.steps.back().out.slot == val_op.slot;
			if (can_retarg_last)
			{
				program_.steps.back().out.slot = dst_slot;
				val_op.slot = dst_slot;
			}
			else
			{
				StepOperand dst = MakeStepOperand(dst_slot, val_op.type);
				SerializedExprStep cp{};
				cp.kind = StepKind::COPY_SLOT;
				cp.out = dst;
				std::vector<StepOperand> args{val_op};
				if (!EmitStep(cp, &args))
				{
					rollback();
					return false;
				}
				val_op = dst;
			}
			ReleaseScratchOperand(old_op);
		}

		const int8_t out_scale = (val_op.type.id == LogicalTypeId::DECIMAL) ? val_op.type.scale : int8_t{0};
		if (program_.steps.size() > saved_steps)
		{
			const size_t n_steps_sz = program_.steps.size() - saved_steps;
			if (n_steps_sz > UINT16_MAX || saved_steps > UINT16_MAX)
			{
				rollback();
				return false;
			}
			program_.exprs.push_back(BoundExprDesc{
				first_step,
				static_cast<uint16_t>(n_steps_sz),
				val_op.slot,
				out_scale,
				0});
		}
		else if (keep_output_in_scratch)
		{
			if (saved_steps > UINT16_MAX)
			{
				rollback();
				return false;
			}
			program_.exprs.push_back(BoundExprDesc{
				first_step,
				0,
				val_op.slot,
				out_scale,
				0});
		}

		if (keep_output_in_scratch)
			ReleaseScratchOperand(val_op);

		ReleaseAllPinnedCseSlots();
		local_cse_.clear();
		cse_candidates_.clear();
		mask_branch_depth_ = 0;

		out = ExprCompileResult{
			val_op.slot,
			val_op.BankType(),
			val_op.type,
			out_scale};
		return true;
	}

	static size_t CountNotInRun(const Expression *const *exprs, size_t max_count)
	{
		if (exprs == nullptr || max_count < 4)
			return 0;
		const Expression *lhs0 = nullptr;
		const BoundConstantExpression *c0 = nullptr;
		if (!MatchCmpEqNeConst(exprs[0], true, lhs0, c0))
			return 0;
		const uint64_t h0 = lhs0->Hash();
		size_t n = 1;
		while (n < max_count)
		{
			const Expression *lhsi = nullptr;
			const BoundConstantExpression *ci = nullptr;
			if (!MatchCmpEqNeConst(exprs[n], true, lhsi, ci) ||
				lhsi->Hash() != h0 || !lhs0->Equals(*lhsi))
				break;
			++n;
		}
		return (n >= 4) ? n : 0;
	}

	bool CompileInConstSetRoot(const Expression *const *exprs,
							   size_t count,
							   bool is_not_in,
							   ExprCompileResult &out,
							   bool keep_output_in_scratch = true)
	{
		if (exprs == nullptr || count < 4)
			return false;

		ResetScratchAllocator();
		mask_branch_depth_ = 0;
		local_cse_.clear();
		cse_candidates_.clear();

		const size_t saved_steps = program_.steps.size();
		const size_t saved_extra = program_.extra_args.size();
		const size_t saved_bytes = program_.const_bytes.size();
		const size_t saved_funcs = program_.func_bindings.size();
		const size_t saved_blob = program_.host_func_blob.size();
		const uint16_t saved_out_slot = next_output_slot_;
		const uint16_t saved_max_scratch = program_.max_scratch_slots;
		const std::vector<uint64_t> saved_scratch_words = free_scratch_words_;
		const uint16_t first_step = static_cast<uint16_t>(saved_steps);

		auto rollback = [&]() {
			program_.steps.resize(saved_steps);
			program_.extra_args.resize(saved_extra);
			program_.const_bytes.resize(saved_bytes);
			program_.func_bindings.resize(saved_funcs);
			program_.host_func_blob.resize(saved_blob);
			program_.max_scratch_slots = saved_max_scratch;
			next_output_slot_ = saved_out_slot;
			free_scratch_words_ = saved_scratch_words;
			ClearPinnedCseMask();
			mask_branch_depth_ = 0;
			local_cse_.clear();
			cse_candidates_.clear();
			ok_ = true;
		};

		StepOperand val_op{};
		if (!TryCompileInConstSet(exprs, count, is_not_in, val_op) || !ok_)
		{
			rollback();
			return false;
		}

		if (!keep_output_in_scratch && IsExprScratchSlot(val_op.slot))
		{
			if (next_output_slot_ >= kExprMaxChunkSlots)
			{
				rollback();
				return false;
			}
			const StepOperand old_op = val_op;
			const uint16_t dst_slot = next_output_slot_++;
			if (IsExprScratchSlot(val_op.slot) &&
				program_.steps.size() > saved_steps &&
				program_.steps.back().out.slot == val_op.slot)
			{
				program_.steps.back().out.slot = dst_slot;
				val_op.slot = dst_slot;
			}
			else
			{
				StepOperand dst = MakeStepOperand(dst_slot, val_op.type);
				SerializedExprStep cp{};
				cp.kind = StepKind::COPY_SLOT;
				cp.out = dst;
				std::vector<StepOperand> args{val_op};
				if (!EmitStep(cp, &args))
				{
					rollback();
					return false;
				}
				val_op = dst;
			}
			ReleaseScratchOperand(old_op);
		}

		const size_t n_steps_sz = program_.steps.size() - saved_steps;
		if (n_steps_sz > UINT16_MAX || saved_steps > UINT16_MAX)
		{
			rollback();
			return false;
		}
		program_.exprs.push_back(BoundExprDesc{
			first_step,
			static_cast<uint16_t>(n_steps_sz),
			val_op.slot,
			0,
			0});

		if (keep_output_in_scratch)
			ReleaseScratchOperand(val_op);

		out = ExprCompileResult{
			val_op.slot,
			val_op.BankType(),
			val_op.type,
			0};
		return true;
	}

private:
	struct CseCandidate {
		const Expression *expr = nullptr;
		uint64_t hash = 0;
		uint32_t uses = 0;
	};

	struct LocalCseEntry {
		const Expression *expr = nullptr;
		uint64_t hash = 0;
		StepOperand op{};
	};

	struct DepthBumpGuard {
		uint32_t &depth;
		bool active = false;
		explicit DepthBumpGuard(uint32_t &d) noexcept : depth(d) {}
		void Bump() noexcept
		{
			if (!active)
			{
				++depth;
				active = true;
			}
		}
		~DepthBumpGuard() noexcept
		{
			if (active)
				--depth;
		}
	};

	void ResetScratchAllocator()
	{
		free_scratch_words_.assign(1u, ~uint64_t{0});
		pinned_cse_words_.assign(1u, uint64_t{0});
	}

	void ClearPinnedCseMask() noexcept
	{
		std::fill(pinned_cse_words_.begin(), pinned_cse_words_.end(), uint64_t{0});
	}

	void ReleaseAllPinnedCseSlots() noexcept
	{
		const size_t n = std::min(free_scratch_words_.size(), pinned_cse_words_.size());
		for (size_t i = 0; i < n; ++i)
		{
			free_scratch_words_[i] |= pinned_cse_words_[i];
			pinned_cse_words_[i] = 0;
		}
	}

	void PinCseScratchSlot(uint16_t slot)
	{
		if (!IsExprScratchSlot(slot))
			return;
		const uint16_t idx = ExprScratchSlotIndex(slot);
		const size_t w = static_cast<size_t>(idx >> 6);
		if (w >= pinned_cse_words_.size())
			pinned_cse_words_.resize(w + 1u, uint64_t{0});
		pinned_cse_words_[w] |= (uint64_t{1} << (idx & 63u));
	}

	bool IsCsePinnedSlot(uint16_t slot) const noexcept
	{
		if (!IsExprScratchSlot(slot))
			return false;
		const uint16_t idx = ExprScratchSlotIndex(slot);
		const size_t w = static_cast<size_t>(idx >> 6);
		return w < pinned_cse_words_.size() &&
			   (pinned_cse_words_[w] & (uint64_t{1} << (idx & 63u))) != 0;
	}

	bool IsCseCandidate(const Expression *e, uint64_t hash) const
	{
		for (const auto &c : cse_candidates_)
		{
			if (c.hash == hash && c.expr->Equals(*e))
				return true;
		}
		return false;
	}

	static bool IsSubtreeDeterministic(const Expression *e, uint32_t depth = 0) noexcept
	{
		if (e == nullptr || depth > 64)
			return false;
		switch (e->type)
		{
			case ExpressionType::BOUND_CONSTANT:
			case ExpressionType::BOUND_SQL_VALUE:
			case ExpressionType::BOUND_PARAM:
			case ExpressionType::BOUND_COLUMN_REF:
				return true;
			case ExpressionType::BOUND_CONJUNCTION:
			{
				const auto *c = static_cast<const BoundConjunctionExpression *>(e);
				for (const auto &ch : c->children)
				{
					if (!IsSubtreeDeterministic(ch.get(), depth + 1))
						return false;
				}
				return true;
			}
			case ExpressionType::BOUND_CASE:
			{
				const auto *cs = static_cast<const BoundCaseExpression *>(e);
				for (const auto &chk : cs->case_checks)
				{
					if (!IsSubtreeDeterministic(chk.when_expr.get(), depth + 1) ||
						!IsSubtreeDeterministic(chk.then_expr.get(), depth + 1))
						return false;
				}
				return cs->else_expr == nullptr ||
					   IsSubtreeDeterministic(cs->else_expr.get(), depth + 1);
			}
			case ExpressionType::BOUND_CAST:
			{
				const auto *cast = static_cast<const BoundCastExpression *>(e);
				if (cast->bound_fn.IsValid() && !cast->bound_fn.properties.deterministic)
					return false;
				return IsSubtreeDeterministic(cast->child.get(), depth + 1);
			}
			case ExpressionType::BOUND_FUNCTION:
			{
				const auto *fn = static_cast<const BoundFunctionExpression *>(e);
				if (fn->bound_fn.IsValid() && !fn->bound_fn.properties.deterministic)
					return false;
				for (const auto &ch : fn->children)
				{
					if (!IsSubtreeDeterministic(ch.get(), depth + 1))
						return false;
				}
				return true;
			}
			default:
				return false;
		}
	}

	void PreScanCse(const Expression *e, uint32_t mask_depth, uint32_t tree_depth)
	{
		if (e == nullptr || tree_depth > 64)
			return;
		const bool eligible =
			(e->type == ExpressionType::BOUND_FUNCTION ||
			 e->type == ExpressionType::BOUND_CAST ||
			 e->type == ExpressionType::BOUND_CONJUNCTION) &&
			IsSubtreeDeterministic(e);
		if (eligible)
		{
			const uint64_t h = e->Hash();
			for (auto &cand : cse_candidates_)
			{
				if (cand.hash == h && cand.expr->Equals(*e))
				{
					++cand.uses;
					return;
				}
			}
			if (mask_depth == 0 && cse_candidates_.size() < 64)
				cse_candidates_.push_back(CseCandidate{e, h, 1});
		}

		switch (e->type)
		{
			case ExpressionType::BOUND_CASE:
			{
				const auto *cs = static_cast<const BoundCaseExpression *>(e);
				for (size_t i = 0; i < cs->case_checks.size(); ++i)
				{
					const uint32_t w_depth = (i == 0) ? mask_depth : (mask_depth + 1);
					PreScanCse(cs->case_checks[i].when_expr.get(), w_depth, tree_depth + 1);
					PreScanCse(cs->case_checks[i].then_expr.get(), mask_depth + 1, tree_depth + 1);
				}
				if (cs->else_expr != nullptr)
					PreScanCse(cs->else_expr.get(), mask_depth + 1, tree_depth + 1);
				break;
			}
			case ExpressionType::BOUND_CONJUNCTION:
			{
				const auto *conj = static_cast<const BoundConjunctionExpression *>(e);
				bool sc = false;
				if (conj->conjunction_kind != ConjunctionKind::NOT && conj->children.size() >= 2)
				{
					for (size_t i = 1; i < conj->children.size(); ++i)
					{
						if (ExprSubtreeNeedsShortCircuit(conj->children[i].get()))
						{
							sc = true;
							break;
						}
					}
				}
				for (size_t i = 0; i < conj->children.size(); ++i)
				{
					const uint32_t d = (sc && i >= 1) ? (mask_depth + 1) : mask_depth;
					PreScanCse(conj->children[i].get(), d, tree_depth + 1);
				}
				break;
			}
			case ExpressionType::BOUND_FUNCTION:
			{
				const auto *fn = static_cast<const BoundFunctionExpression *>(e);
				const bool is_coal = (fn->function_name == "coalesce" ||
					(fn->bound_fn.IsNative() && fn->bound_fn.native_kernel_id == NativeKernelId::kCoalesce));
				for (size_t i = 0; i < fn->children.size(); ++i)
				{
					const uint32_t d = (is_coal && i >= 1) ? (mask_depth + 1) : mask_depth;
					PreScanCse(fn->children[i].get(), d, tree_depth + 1);
				}
				break;
			}
			case ExpressionType::BOUND_CAST:
			{
				const auto *cast = static_cast<const BoundCastExpression *>(e);
				PreScanCse(cast->child.get(), mask_depth, tree_depth + 1);
				break;
			}
			default:
				break;
		}
	}

	bool EmitStep(SerializedExprStep step, const std::vector<StepOperand> *all_args = nullptr)
	{
		if (program_.steps.size() >= UINT16_MAX)
		{
			ok_ = false;
			return false;
		}
		if (all_args != nullptr)
		{
			if (all_args->size() > UINT8_MAX)
			{
				ok_ = false;
				return false;
			}
			if (all_args->size() > kExprStepInlineArgs)
			{
				const size_t extra = all_args->size() - kExprStepInlineArgs;
				if (program_.extra_args.size() > UINT16_MAX ||
					extra > static_cast<size_t>(UINT16_MAX) - program_.extra_args.size())
				{
					ok_ = false;
					return false;
				}
			}
		}
		program_.AppendStep(step, all_args);
		return true;
	}

	uint16_t AddFuncBindingChecked(const BoundFunction &bf)
	{
		if (program_.func_bindings.size() >= UINT16_MAX)
		{
			ok_ = false;
			return 0;
		}
		return program_.AddFuncBinding(bf);
	}

	uint16_t AllocScratchSlot()
	{
		size_t w = 0;
		while (w < free_scratch_words_.size() && free_scratch_words_[w] == 0)
			++w;
		if (w == free_scratch_words_.size())
		{
			if (w * 64u >= kExprMaxScratchSlots)
			{
				ok_ = false;
				return 0;
			}
			free_scratch_words_.push_back(~uint64_t{0});
			pinned_cse_words_.push_back(uint64_t{0});
		}
		const int bit_idx = std::countr_zero(free_scratch_words_[w]);
		const size_t full_idx = w * 64u + static_cast<size_t>(bit_idx);
		if (full_idx >= kExprMaxScratchSlots)
		{
			ok_ = false;
			return 0;
		}
		free_scratch_words_[w] &= ~(uint64_t{1} << bit_idx);
		const uint16_t idx16 = static_cast<uint16_t>(full_idx);
		if (static_cast<uint16_t>(idx16 + 1u) > program_.max_scratch_slots)
			program_.max_scratch_slots = static_cast<uint16_t>(idx16 + 1u);
		return MakeExprScratchSlot(idx16);
	}

	void ReleaseScratchSlot(uint16_t slot) noexcept
	{
		if (!IsExprScratchSlot(slot))
			return;
		const uint16_t idx = ExprScratchSlotIndex(slot);
		const size_t w = static_cast<size_t>(idx >> 6);
		if (w < free_scratch_words_.size())
		{
			const uint64_t bit = uint64_t{1} << (idx & 63u);
			const bool pinned = (w < pinned_cse_words_.size()) &&
				((pinned_cse_words_[w] & bit) != 0);
			if (!pinned)
				free_scratch_words_[w] |= bit;
		}
	}

	void ReleaseScratchOperand(const StepOperand &op) noexcept
	{
		ReleaseScratchSlot(op.slot);
	}

	bool ResolveColumn(const BoundColumnRefExpression *col_expr, const ExprInputColumn *&out_col) const
	{
		return ResolveInputColumn(col_expr->binding, inputs_, out_col);
	}

	StepOperand EmitCastStep(StepOperand src, NativeKernelId kid, const char *name, const LogicalType &dst_lt)
	{
		const uint16_t dst_slot = AllocScratchSlot();
		if (!ok_)
			return {};
		const BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
			kid, name, {src.type}, dst_lt);
		const uint16_t bidx = AddFuncBindingChecked(bf);
		if (!ok_)
			return {};
		StepOperand dst = MakeStepOperand(dst_slot, dst_lt);
		SerializedExprStep step{};
		step.kind = StepKind::CALL_SCALAR;
		step.func_binding_idx = bidx;
		step.out = dst;
		step.bind_data = bf.bind_data;
		std::vector<StepOperand> args{src};
		if (!EmitStep(step, &args))
			return {};
		ReleaseScratchOperand(src);
		return dst;
	}

	StepOperand CoerceOperandToTarget(StepOperand op, const LogicalType &target_lt)
	{
		if (!target_lt.IsValid())
			return op;

		const PhysicalType target_bank = target_lt.StoragePhysicalType();
		if (op.type.id == LogicalTypeId::BPCHAR &&
			op.BankType() == PhysicalType::INT8 &&
			target_bank == PhysicalType::STRING)
		{
			LogicalType str_bp = op.type;
			str_bp.flags &= ~kFlagBpcharSingleByte;
			op = EmitCastStep(op, NativeKernelId::kChar1ByteToStr, "char1_to_str", str_bp);
			if (!ok_)
				return {};
		}

		if (op.type.id == LogicalTypeId::DECIMAL && target_lt.id == LogicalTypeId::DECIMAL)
		{
			if (op.type.scale != target_lt.scale || op.BankType() != target_bank)
				return EmitCastStep(op, NativeKernelId::kCastDecToDec, "cast", target_lt);
			op.type = target_lt;
			return op;
		}

		if (op.type.id != target_lt.id)
		{
			if (op.type.IsIntegral() && target_lt.id == LogicalTypeId::DECIMAL)
				return EmitCastStep(op, NativeKernelId::kCastIntToDec, "cast", target_lt);
			if (op.type.IsIntegral() && target_lt.IsFloatingPoint())
				return EmitCastStep(op, NativeKernelId::kCastIntToFloat, "cast", target_lt);
			if (op.type.id == LogicalTypeId::DECIMAL && target_lt.IsFloatingPoint())
				return EmitCastStep(op, NativeKernelId::kCastDecToFloat, "cast", target_lt);
			if (op.type.IsFloatingPoint() && target_lt.id == LogicalTypeId::DECIMAL)
				return EmitCastStep(op, NativeKernelId::kCastFloatToDec, "cast", target_lt);
			if (op.type.IsFloatingPoint() && target_lt.IsFloatingPoint() &&
				op.BankType() != target_bank)
				return EmitCastStep(op, NativeKernelId::kCastFloatToFloat, "cast", target_lt);
			if (op.type.IsIntegral() && target_lt.IsIntegral() &&
				op.BankType() != target_bank)
				return EmitCastStep(op, NativeKernelId::kCastIntToInt, "cast", target_lt);
		}

		if (op.BankType() != target_bank)
		{
			const uint16_t s = AllocScratchSlot();
			if (!ok_)
				return {};
			StepOperand dst = MakeStepOperand(s, target_lt);
			SerializedExprStep cp{};
			cp.kind = StepKind::COPY_SLOT;
			cp.out = dst;
			std::vector<StepOperand> args{op};
			if (!EmitStep(cp, &args))
				return {};
			ReleaseScratchOperand(op);
			return dst;
		}
		return op;
	}

	bool CompileColumnRef(const BoundColumnRefExpression *col_expr, StepOperand &out)
	{
		const ExprInputColumn *src_col = nullptr;
		if (!ResolveColumn(col_expr, src_col) || src_col == nullptr)
			return false;
		LogicalType lt = src_col->type;
		if (col_expr->return_type.IsValid() &&
			col_expr->return_type.id == lt.id &&
			col_expr->return_type.StoragePhysicalType() == lt.StoragePhysicalType())
		{
			const uint16_t preserved_single_byte = lt.flags & kFlagBpcharSingleByte;
			lt.collation_tag = col_expr->return_type.collation_tag;
			lt.capabilities = col_expr->return_type.capabilities;
			lt.flags = static_cast<uint16_t>((col_expr->return_type.flags & ~kFlagBpcharSingleByte) |
											 preserved_single_byte);
		}
		const PhysicalType phys = src_col->storage_phys;
		if (phys == PhysicalType::STRING && lt.IsSingleByteChar())
			lt.flags &= ~kFlagBpcharSingleByte;

		if (phys != lt.StoragePhysicalType())
		{
			const uint16_t s = AllocScratchSlot();
			if (!ok_)
				return false;
			LogicalType src_lt = lt;
			switch (phys)
			{
				case PhysicalType::INT8:    src_lt = lt.IsSingleByteChar() ? LogicalType::SingleByteChar() : LogicalType::Tinyint(); break;
				case PhysicalType::INT16:   src_lt = LogicalType::Smallint(); break;
				case PhysicalType::INT32:   src_lt = LogicalType::Integer(); break;
				case PhysicalType::UINT32:  src_lt = LogicalType::UInteger(); break;
				case PhysicalType::INT64:   src_lt = (lt.id == LogicalTypeId::DECIMAL) ? LogicalType::Decimal(18, lt.scale) : LogicalType::Bigint(); break;
				case PhysicalType::INT128:  src_lt = (lt.id == LogicalTypeId::DECIMAL) ? LogicalType::Decimal(38, lt.scale) : LogicalType::Hugeint(); break;
				case PhysicalType::FLOAT32: src_lt = LogicalType::Real(); break;
				case PhysicalType::FLOAT64: src_lt = LogicalType::Double(); break;
				case PhysicalType::STRING:  src_lt = LogicalType::Varchar(); break;
				default: break;
			}
			StepOperand src = MakeStepOperand(src_col->chunk_slot, src_lt);
			StepOperand dst = MakeStepOperand(s, lt);
			SerializedExprStep cp{};
			cp.kind = StepKind::COPY_SLOT;
			cp.out = dst;
			std::vector<StepOperand> args{src};
			if (!EmitStep(cp, &args))
				return false;
			out = dst;
			return true;
		}

		out = MakeStepOperand(src_col->chunk_slot, lt);
		return true;
	}

	bool CompileConstant(const BoundConstantExpression *c, StepOperand &out)
	{
		LogicalType lt = NormalizeConstantType(c);
		PhysicalType bank = lt.StoragePhysicalType();
		const uint16_t slot = AllocScratchSlot();
		if (!ok_)
			return false;
		out = MakeStepOperand(slot, lt);

		SerializedExprStep step{};
		step.out = out;

		if (c->IsNull())
		{
			step.kind = StepKind::CONST_NULL;
			return EmitStep(step);
		}

		if (lt.id == LogicalTypeId::DECIMAL)
		{
			bool fits_i64 = false;
			int64_t s64 = 0;
			NumericWideInt wide{};
			if (!TryParseDecimalWideConstant(c, lt.scale, fits_i64, s64, wide))
				return false;
			if (bank == PhysicalType::INT64 && fits_i64)
			{
				step.kind = StepKind::CONST_INT64;
				step.imm_u64 = static_cast<uint64_t>(s64);
			}
			else
			{
				if (bank != PhysicalType::INT128)
				{
					lt.precision = 38;
					lt.physical_type = PhysicalType::INT128;
					out = MakeStepOperand(slot, lt);
					step.out = out;
				}
				step.kind = StepKind::CONST_INT128;
				step.const_len = static_cast<uint32_t>(sizeof(NumericWideInt));
				step.const_offset = program_.AppendConstBytes(&wide, sizeof(NumericWideInt));
			}
			return EmitStep(step);
		}

		switch (bank)
		{
			case PhysicalType::FLOAT32:
			{
				float f = 0.0f;
				if (c->val.HasFloat64())
				{
					f = static_cast<float>(c->val.GetFloat64());
				}
				else if (c->val.HasInt64())
				{
					f = static_cast<float>(c->val.GetInt64());
				}
				else
				{
					double parsed = 0.0;
					if (!TryParseFloatText(c->Text(), parsed))
						return false;
					f = static_cast<float>(parsed);
				}
				const uint32_t bits = std::bit_cast<uint32_t>(f);
				step.kind = StepKind::CONST_FLOAT32;
				step.imm_u64 = static_cast<uint64_t>(bits);
				return EmitStep(step);
			}
			case PhysicalType::FLOAT64:
			{
				double d = 0.0;
				if (c->val.HasFloat64())
				{
					d = c->val.GetFloat64();
				}
				else if (c->val.HasInt64())
				{
					d = static_cast<double>(c->val.GetInt64());
				}
				else if (!TryParseFloatText(c->Text(), d))
				{
					return false;
				}
				step.kind = StepKind::CONST_FLOAT64;
				step.imm_u64 = std::bit_cast<uint64_t>(d);
				return EmitStep(step);
			}
			case PhysicalType::STRING:
			{
				const std::string &bytes = c->val.HasRawBytes() ? c->val.GetRawBytes() : c->Text();
				step.kind = StepKind::CONST_BYTES;
				step.const_len = static_cast<uint32_t>(bytes.size());
				step.const_offset = program_.AppendConstBytes(bytes.data(), step.const_len);
				return EmitStep(step);
			}
			case PhysicalType::INT8:
			{
				uint8_t v = 0;
				if (c->val.HasInt64())
				{
					v = static_cast<uint8_t>(c->val.GetInt64());
				}
				else if (lt.id == LogicalTypeId::BPCHAR && lt.IsSingleByteChar())
				{
					const std::string &bytes = c->val.HasRawBytes() ? c->val.GetRawBytes() : c->Text();
					v = bytes.empty() ? static_cast<uint8_t>(' ') : static_cast<uint8_t>(bytes[0]);
				}
				else if (lt.id == LogicalTypeId::CHAR1)
				{
					const std::string &bytes = c->val.HasRawBytes() ? c->val.GetRawBytes() : c->Text();
					v = bytes.empty() ? uint8_t{0} : static_cast<uint8_t>(bytes[0]);
				}
				else if (lt.id == LogicalTypeId::BOOLEAN)
				{
					bool b = false;
					if (!TryParseBoolText(c->Text(), b))
						return false;
					v = b ? 1 : 0;
				}
				else
				{
					int64_t parsed = 0;
					if (!TryParseInt64Text(c->Text(), parsed))
						return false;
					v = static_cast<uint8_t>(parsed);
				}
				step.kind = StepKind::CONST_UINT8;
				step.imm_u64 = static_cast<uint64_t>(v);
				return EmitStep(step);
			}
			case PhysicalType::INT16:
			{
				int16_t v = 0;
				if (c->val.HasInt64())
				{
					v = static_cast<int16_t>(c->val.GetInt64());
				}
				else
				{
					int64_t parsed = 0;
					if (!TryParseInt64Text(c->Text(), parsed))
						return false;
					v = static_cast<int16_t>(parsed);
				}
				step.kind = StepKind::CONST_INT16;
				step.imm_u64 = static_cast<uint64_t>(static_cast<int64_t>(v));
				return EmitStep(step);
			}
			case PhysicalType::INT32:
			{
				int32_t v = 0;
				if (c->val.HasInt64())
				{
					v = static_cast<int32_t>(c->val.GetInt64());
				}
				else if (lt.id == LogicalTypeId::DATE)
				{
					if (!TryParseDateText(c->Text(), v))
						return false;
				}
				else
				{
					int64_t parsed = 0;
					if (!TryParseInt64Text(c->Text(), parsed))
						return false;
					v = static_cast<int32_t>(parsed);
				}
				step.kind = StepKind::CONST_INT32;
				step.imm_u64 = static_cast<uint64_t>(static_cast<int64_t>(v));
				return EmitStep(step);
			}
			case PhysicalType::UINT32:
			{
				uint32_t u = 0;
				if (c->val.HasInt64())
				{
					u = static_cast<uint32_t>(c->val.GetInt64());
				}
				else if (!TryParseUInt32Text(c->Text(), u))
				{
					return false;
				}
				step.kind = StepKind::CONST_UINT32;
				step.imm_u64 = static_cast<uint64_t>(u);
				return EmitStep(step);
			}
			case PhysicalType::INT64:
			{
				int64_t v = 0;
				if (c->val.HasInt64())
				{
					v = c->val.GetInt64();
				}
				else if (lt.id == LogicalTypeId::TIME)
				{
					if (!TryParseTimeText(c->Text(), v))
						return false;
				}
				else if (lt.id == LogicalTypeId::TIMESTAMP || lt.id == LogicalTypeId::TIMESTAMPTZ)
				{
					if (!TryParseTimestampText(c->Text(), v))
						return false;
				}
				else if (!TryParseInt64Text(c->Text(), v))
				{
					return false;
				}
				step.kind = StepKind::CONST_INT64;
				step.imm_u64 = static_cast<uint64_t>(v);
				return EmitStep(step);
			}
			case PhysicalType::INT128:
			{
				NumericWideInt wide{};
				if (c->val.HasInt128())
				{
					wide = c->val.GetInt128();
				}
				else if (c->val.HasInt64())
				{
					/* A DECIMAL constant keeps -Infinity / Infinity / NaN. */
					wide = (lt.id == LogicalTypeId::DECIMAL) ? DecimalWiden(c->val.GetInt64())
															 : WideIntFromInt64(c->val.GetInt64());
				}
				else
				{
					bool dummy_fits = false;
					int64_t dummy_i64 = 0;
					if (!TryParseDecimalWideConstant(c, 0, dummy_fits, dummy_i64, wide))
						return false;
				}
				step.kind = StepKind::CONST_INT128;
				step.const_len = static_cast<uint32_t>(sizeof(NumericWideInt));
				step.const_offset = program_.AppendConstBytes(&wide, sizeof(NumericWideInt));
				return EmitStep(step);
			}
			default:
				break;
		}
		return false;
	}

	static bool ExprSubtreeNeedsShortCircuit(const Expression *e) noexcept
	{
		if (e == nullptr)
			return false;
		switch (e->type)
		{
			case ExpressionType::BOUND_CONSTANT:
			case ExpressionType::BOUND_SQL_VALUE:
			case ExpressionType::BOUND_PARAM:
			case ExpressionType::BOUND_COLUMN_REF:
				return false;
			case ExpressionType::BOUND_CONJUNCTION:
			{
				const auto *c = static_cast<const BoundConjunctionExpression *>(e);
				for (const auto &ch : c->children)
				{
					if (ExprSubtreeNeedsShortCircuit(ch.get()))
						return true;
				}
				return false;
			}
			case ExpressionType::BOUND_CASE:
			{
				const auto *cs = static_cast<const BoundCaseExpression *>(e);
				for (const auto &chk : cs->case_checks)
				{
					if (ExprSubtreeNeedsShortCircuit(chk.when_expr.get()) ||
						ExprSubtreeNeedsShortCircuit(chk.then_expr.get()))
						return true;
				}
				return ExprSubtreeNeedsShortCircuit(cs->else_expr.get());
			}
			case ExpressionType::BOUND_CAST:
			{
				const auto *cast = static_cast<const BoundCastExpression *>(e);
				if (!cast->bound_fn.IsValid() ||
					cast->bound_fn.IsHost() ||
					cast->bound_fn.properties.can_throw_on_active_row)
					return true;
				return ExprSubtreeNeedsShortCircuit(cast->child.get());
			}
			case ExpressionType::BOUND_FUNCTION:
			{
				const auto *fn = static_cast<const BoundFunctionExpression *>(e);
				if (fn->bound_fn.IsValid())
				{
					if (fn->bound_fn.IsHost() ||
						fn->bound_fn.properties.can_throw_on_active_row)
						return true;
				}
				else
				{
					const bool safe_synth =
						IsSynthesizedComparisonName(fn->function_name) ||
						fn->function_name == "is_null" ||
						fn->function_name == "is_not_null";
					if (!safe_synth)
						return true;
				}
				for (const auto &ch : fn->children)
				{
					if (ExprSubtreeNeedsShortCircuit(ch.get()))
						return true;
				}
				return false;
			}
			default:
				return true;
		}
	}

	static bool MatchCmpEqNeConst(const Expression *e,
								  bool expect_ne,
								  const Expression *&out_lhs,
								  const BoundConstantExpression *&out_rhs)
	{
		if (e == nullptr || e->type != ExpressionType::BOUND_FUNCTION)
			return false;
		const auto *fn = static_cast<const BoundFunctionExpression *>(e);
		if (fn->children.size() != 2 || !fn->children[0] || !fn->children[1])
			return false;

		if (fn->bound_fn.IsValid())
		{
			if (!fn->bound_fn.IsNative())
				return false;
			if (fn->bound_fn.bind_data.AsCmpKind() != (expect_ne ? CmpKind::NE : CmpKind::EQ))
				return false;
			switch (fn->bound_fn.native_kernel_id)
			{
				case NativeKernelId::kCmpU8:
					if (fn->children[0]->return_type.id == LogicalTypeId::BOOLEAN ||
						fn->children[1]->return_type.id == LogicalTypeId::BOOLEAN)
						return false;
					break;
				case NativeKernelId::kCmpI16:
				case NativeKernelId::kCmpI32:
				case NativeKernelId::kCmpU32:
				case NativeKernelId::kCmpI64:
				case NativeKernelId::kCmpDec:
				case NativeKernelId::kCmpStrEqNe:
				case NativeKernelId::kCmpBytesEqNe:
					break;
				default:
					return false;
			}
		}
		else
		{
			if (expect_ne)
			{
				if (fn->function_name != "<>" && fn->function_name != "!=")
					return false;
			}
			else
			{
				if (fn->function_name != "=" && fn->function_name != "==")
					return false;
			}
		}

		if (fn->children[1]->type == ExpressionType::BOUND_CONSTANT &&
			fn->children[0]->type != ExpressionType::BOUND_CONSTANT)
		{
			out_lhs = fn->children[0].get();
			out_rhs = static_cast<const BoundConstantExpression *>(fn->children[1].get());
			return true;
		}
		if (fn->children[0]->type == ExpressionType::BOUND_CONSTANT &&
			fn->children[1]->type != ExpressionType::BOUND_CONSTANT)
		{
			out_lhs = fn->children[1].get();
			out_rhs = static_cast<const BoundConstantExpression *>(fn->children[0].get());
			return true;
		}
		return false;
	}

	bool ExtractInt64ConstForIn(const BoundConstantExpression *c, LogicalType lt, int64_t &out_v)
	{
		if (c->val.HasInt64())
		{
			out_v = c->val.GetInt64();
			return true;
		}
		switch (lt.StoragePhysicalType())
		{
			case PhysicalType::INT8:
				if (lt.id == LogicalTypeId::BPCHAR && lt.IsSingleByteChar())
				{
					const std::string &bytes = c->val.HasRawBytes() ? c->val.GetRawBytes() : c->Text();
					out_v = bytes.empty() ? static_cast<int64_t>(' ') : static_cast<int64_t>(static_cast<uint8_t>(bytes[0]));
					return true;
				}
				if (lt.id == LogicalTypeId::CHAR1)
				{
					const std::string &bytes = c->val.HasRawBytes() ? c->val.GetRawBytes() : c->Text();
					out_v = bytes.empty() ? 0 : static_cast<int64_t>(static_cast<uint8_t>(bytes[0]));
					return true;
				}
				return TryParseInt64Text(c->Text(), out_v);
			case PhysicalType::INT16:
			case PhysicalType::INT32:
				if (lt.id == LogicalTypeId::DATE)
				{
					int32_t d = 0;
					if (!TryParseDateText(c->Text(), d))
						return false;
					out_v = static_cast<int64_t>(d);
					return true;
				}
				return TryParseInt64Text(c->Text(), out_v);
			case PhysicalType::UINT32:
			{
				uint32_t u = 0;
				if (!TryParseUInt32Text(c->Text(), u))
					return false;
				out_v = static_cast<int64_t>(u);
				return true;
			}
			case PhysicalType::INT64:
				if (lt.id == LogicalTypeId::TIME)
					return TryParseTimeText(c->Text(), out_v);
				if (lt.id == LogicalTypeId::TIMESTAMP || lt.id == LogicalTypeId::TIMESTAMPTZ)
					return TryParseTimestampText(c->Text(), out_v);
				return TryParseInt64Text(c->Text(), out_v);
			default:
				return false;
		}
	}

	bool TryCompileInConstSet(const Expression *const *exprs,
							  size_t count,
							  bool is_not_in,
							  StepOperand &out)
	{
		using yaap::core::kernels::InConstHash64;
		using yaap::core::kernels::InConstHashBytes;
		using yaap::core::kernels::InConstHashWide128;
		using yaap::core::kernels::InConstRtrimmedLen;
		using yaap::core::kernels::InConstSetBytesSlot;
		using yaap::core::kernels::InConstSetElemKind;
		using yaap::core::kernels::InConstSetHeader;

		if (exprs == nullptr || count < 4)
			return false;

		const Expression *lhs0 = nullptr;
		const BoundConstantExpression *c0 = nullptr;
		if (!MatchCmpEqNeConst(exprs[0], is_not_in, lhs0, c0) || !IsSubtreeDeterministic(lhs0))
			return false;
		const uint64_t lhs0_hash = lhs0->Hash();

		std::vector<const BoundConstantExpression *> consts;
		consts.reserve(count);
		consts.push_back(c0);
		for (size_t i = 1; i < count; ++i)
		{
			const Expression *lhsi = nullptr;
			const BoundConstantExpression *ci = nullptr;
			if (!MatchCmpEqNeConst(exprs[i], is_not_in, lhsi, ci))
				return false;
			if (lhsi->Hash() != lhs0_hash || !lhs0->Equals(*lhsi))
				return false;
			consts.push_back(ci);
		}

		LogicalType lhs_lt = lhs0->return_type;
		if (!lhs_lt.IsValid() && !InferExprType(lhs0, inputs_, lhs_lt))
			return false;
		if (!lhs_lt.IsValid() ||
			lhs_lt.id == LogicalTypeId::BOOLEAN ||
			lhs_lt.IsFloatingPoint() ||
			lhs_lt.id == LogicalTypeId::UNTYPED_NULL)
			return false;
		if (lhs_lt.IsStringLike() && !lhs_lt.SupportsByteHashEq())
			return false;
		if ((lhs_lt.id == LogicalTypeId::UUID || lhs_lt.id == LogicalTypeId::VARBINARY ||
			 lhs_lt.id == LogicalTypeId::EXTERNAL) &&
			!lhs_lt.SupportsByteHashEq())
			return false;

		bool has_null = false;
		bool has_decimal_const = false;
		for (const BoundConstantExpression *ci : consts)
		{
			if (ci->IsNull())
			{
				has_null = true;
				continue;
			}
			const LogicalType ct = ci->return_type.IsValid() ? ci->return_type : ci->val.type();
			if (!ct.IsValid())
				return false;
			if (ct.id == LogicalTypeId::DECIMAL)
				has_decimal_const = true;
		}

		InConstSetElemKind elem_kind = InConstSetElemKind::INT64;
		uint8_t rtrim_spaces = 0;
		bool need_128 = false;
		int8_t common_scale = 0;
		bool promote_lhs_char1_to_str = false;

		std::vector<int64_t> i64_vals;
		std::vector<NumericWideInt> i128_vals;
		std::vector<std::string> str_vals;

		const PhysicalType lhs_bank = lhs_lt.StoragePhysicalType();
		if (lhs_bank == PhysicalType::STRING || lhs_lt.IsSingleByteChar())
		{
			if (!lhs_lt.SupportsByteHashEq())
				return false;
			elem_kind = InConstSetElemKind::BYTES;
			const bool trims = lhs_lt.TrimsTrailingSpaces();
			rtrim_spaces = trims ? 1 : 0;
			promote_lhs_char1_to_str = (lhs_lt.id == LogicalTypeId::BPCHAR && lhs_lt.IsSingleByteChar());
			const bool fixed_bytes_raw =
				(lhs_lt.id == LogicalTypeId::UUID || lhs_lt.id == LogicalTypeId::VARBINARY ||
				 (lhs_lt.id == LogicalTypeId::EXTERNAL && !lhs_lt.IsStringLike()));

			for (const BoundConstantExpression *ci : consts)
			{
				if (ci->IsNull())
					continue;
				const LogicalType ct = NormalizeConstantType(ci);
				if (fixed_bytes_raw)
				{
					if (ct.id != lhs_lt.id || !ci->val.HasRawBytes())
						return false;
				}
				else
				{
					if (!ct.IsStringLike() || !ct.SupportsByteHashEq() || ct.TrimsTrailingSpaces() != trims)
						return false;
				}
				const std::string &raw = ci->val.HasRawBytes() ? ci->val.GetRawBytes() : ci->Text();
				const uint32_t len = trims
					? InConstRtrimmedLen(raw.data(), static_cast<uint32_t>(raw.size()))
					: static_cast<uint32_t>(raw.size());
				str_vals.emplace_back(raw.data(), len);
			}
		}
		else if (lhs_lt.id == LogicalTypeId::DECIMAL || (has_decimal_const && lhs_lt.IsIntegral()))
		{
			if (lhs_lt.id != LogicalTypeId::DECIMAL && !lhs_lt.IsIntegral())
				return false;
			if (lhs_lt.id == LogicalTypeId::HUGEINT)
				return false;
			const int8_t lhs_scale = (lhs_lt.id == LogicalTypeId::DECIMAL) ? lhs_lt.scale : int8_t{0};
			common_scale = lhs_scale;
			if (common_scale < 0 || common_scale > 18)
				return false;

			auto is_const_dec_special = [](const BoundConstantExpression *ci, NumericWideInt &out_sp) -> bool {
				const LogicalType ct = ci->return_type.IsValid() ? ci->return_type : ci->val.type();
				if (ct.id != LogicalTypeId::DECIMAL)
					return false;
				if (ci->val.HasInt64() && IsDecimalSpecial(ci->val.GetInt64()))
				{
					out_sp = DecimalWiden(ci->val.GetInt64());
					return true;
				}
				if (ci->val.HasInt128() && IsDecimalSpecial(ci->val.GetInt128()))
				{
					out_sp = ci->val.GetInt128();
					return true;
				}
				return false;
			};

			for (const BoundConstantExpression *ci : consts)
			{
				if (ci->IsNull())
					continue;
				NumericWideInt sp{};
				if (is_const_dec_special(ci, sp))
					continue;
				const LogicalType ct = NormalizeConstantType(ci);
				if (ct.id == LogicalTypeId::DECIMAL)
				{
					if (ct.scale < 0 || ct.scale > 18)
						return false;
					if (ct.scale > common_scale)
						common_scale = ct.scale;
				}
				else if (!ct.IsIntegral() || ct.id == LogicalTypeId::HUGEINT)
				{
					return false;
				}
			}

			int lhs_int_digits = 0;
			if (lhs_lt.id == LogicalTypeId::DECIMAL)
			{
				const int eff_prec = (lhs_lt.precision > 0)
					? static_cast<int>(lhs_lt.precision)
					: ((lhs_bank == PhysicalType::INT128) ? 38 : 18);
				lhs_int_digits = std::max(0, eff_prec - static_cast<int>(lhs_scale));
			}
			else
			{
				switch (lhs_lt.id)
				{
					case LogicalTypeId::TINYINT:  lhs_int_digits = 3; break;
					case LogicalTypeId::SMALLINT: lhs_int_digits = 5; break;
					case LogicalTypeId::INTEGER:
					case LogicalTypeId::UINTEGER: lhs_int_digits = 10; break;
					case LogicalTypeId::BIGINT:   lhs_int_digits = 19; break;
					default:                      return false;
				}
			}
			const int needed_lhs_prec = lhs_int_digits + static_cast<int>(common_scale);
			if (common_scale > lhs_scale && needed_lhs_prec > 38)
				return false;

			need_128 = (lhs_lt.id == LogicalTypeId::DECIMAL && lhs_bank == PhysicalType::INT128) ||
					   (common_scale > 6) ||
					   (needed_lhs_prec > 18);

			std::vector<NumericWideInt> dec_wides;
			dec_wides.reserve(consts.size());
			for (const BoundConstantExpression *ci : consts)
			{
				if (ci->IsNull())
					continue;
				NumericWideInt sp{};
				if (is_const_dec_special(ci, sp))
				{
					dec_wides.push_back(sp);
					continue;
				}
				const LogicalType ct = NormalizeConstantType(ci);
				const int8_t c_scale = (ct.id == LogicalTypeId::DECIMAL) ? ct.scale : int8_t{0};
				NumericWideInt wide{};
				if (ct.id == LogicalTypeId::DECIMAL)
				{
					bool dummy_fits = false;
					int64_t dummy_i64 = 0;
					if (!TryParseDecimalWideConstant(ci, c_scale, dummy_fits, dummy_i64, wide))
						return false;
				}
				else
				{
					int64_t iv = 0;
					if (!ExtractInt64ConstForIn(ci, ct, iv))
						return false;
					wide = WideIntFromInt64(iv);
				}
				if (common_scale > c_scale)
				{
					const int delta = static_cast<int>(common_scale - c_scale);
					const NumericWideInt factor = Pow10WideSmall(delta);
					NumericWideInt scaled{};
					if (WideIntMulOverflow(wide, factor, &scaled))
						return false;
					wide = scaled;
				}
				if (!DecimalFitsBank128(wide))
					return false;
				if (!DecimalFitsBank64(wide))
					need_128 = true;
				dec_wides.push_back(wide);
			}

			if (need_128)
			{
				elem_kind = InConstSetElemKind::INT128;
				i128_vals = std::move(dec_wides);
			}
			else
			{
				elem_kind = InConstSetElemKind::INT64;
				i64_vals.reserve(dec_wides.size());
				for (NumericWideInt w : dec_wides)
				{
					if (IsDecimalSpecial(w))
					{
						switch (DecimalClassify(w))
						{
							case DecimalSpecial::kNegInf:
								i64_vals.push_back(kDecimal64NegInfinity);
								break;
							case DecimalSpecial::kPosInf:
								i64_vals.push_back(kDecimal64Infinity);
								break;
							default:
								i64_vals.push_back(kDecimal64NaN);
								break;
						}
					}
					else
					{
						i64_vals.push_back(static_cast<int64_t>(WideIntLow64(w)));
					}
				}
			}
		}
		else if (lhs_lt.IsSignedIntegral() || lhs_lt.id == LogicalTypeId::UINTEGER ||
				 lhs_lt.id == LogicalTypeId::DATE || lhs_lt.id == LogicalTypeId::TIME ||
				 lhs_lt.id == LogicalTypeId::TIMESTAMP || lhs_lt.id == LogicalTypeId::TIMESTAMPTZ)
		{
			elem_kind = InConstSetElemKind::INT64;
			i64_vals.reserve(consts.size());
			for (const BoundConstantExpression *ci : consts)
			{
				if (ci->IsNull())
					continue;
				const LogicalType ct = NormalizeConstantType(ci);
				if (lhs_lt.IsDateOrTimestamp())
				{
					if (ct.id != lhs_lt.id)
						return false;
				}
				else
				{
					if (!ct.IsIntegral() || ct.id == LogicalTypeId::HUGEINT)
						return false;
					if ((lhs_lt.id == LogicalTypeId::UINTEGER) != (ct.id == LogicalTypeId::UINTEGER))
						return false;
				}
				int64_t cv = 0;
				if (!ExtractInt64ConstForIn(ci, ct, cv))
					return false;
				i64_vals.push_back(cv);
			}
		}
		else
		{
			return false;
		}

		/* Build deduplicated open-addressed hash table in temporary byte buffer before emitting steps. */
		size_t raw_unique = 0;
		switch (elem_kind)
		{
			case InConstSetElemKind::INT64:  raw_unique = i64_vals.size(); break;
			case InConstSetElemKind::INT128: raw_unique = i128_vals.size(); break;
			case InConstSetElemKind::BYTES:  raw_unique = str_vals.size(); break;
		}

		uint32_t table_cap = 0;
		uint32_t table_mask = 0;
		uint32_t elem_count = 0;
		if (raw_unique > 0)
		{
			table_cap = 8u;
			while (static_cast<size_t>(table_cap) < raw_unique * 2u)
				table_cap <<= 1;
			table_mask = table_cap - 1u;
		}

		std::vector<uint8_t> occ(table_cap, 0);
		std::vector<int64_t> slots64(elem_kind == InConstSetElemKind::INT64 ? table_cap : 0, 0);
		std::vector<NumericWideInt> slots128(elem_kind == InConstSetElemKind::INT128 ? table_cap : 0);
		std::vector<InConstSetBytesSlot> slots_str(elem_kind == InConstSetElemKind::BYTES ? table_cap : 0);
		std::string str_blob;

		if (elem_kind == InConstSetElemKind::INT64)
		{
			for (int64_t v : i64_vals)
			{
				uint32_t s = static_cast<uint32_t>(InConstHash64(static_cast<uint64_t>(v))) & table_mask;
				while (occ[s] != 0 && slots64[s] != v)
					s = (s + 1u) & table_mask;
				if (occ[s] == 0)
				{
					occ[s] = 1;
					slots64[s] = v;
					++elem_count;
				}
			}
		}
		else if (elem_kind == InConstSetElemKind::INT128)
		{
			for (NumericWideInt v : i128_vals)
			{
				uint32_t s = static_cast<uint32_t>(InConstHashWide128(v)) & table_mask;
				while (occ[s] != 0 && slots128[s] != v)
					s = (s + 1u) & table_mask;
				if (occ[s] == 0)
				{
					occ[s] = 1;
					slots128[s] = v;
					++elem_count;
				}
			}
		}
		else
		{
			for (const std::string &sv : str_vals)
			{
				const uint32_t len = static_cast<uint32_t>(sv.size());
				const uint32_t h = InConstHashBytes(sv.data(), len);
				uint32_t s = h & table_mask;
				while (occ[s] != 0)
				{
					if (slots_str[s].hash == h && slots_str[s].byte_len == len &&
						(len == 0 || std::memcmp(str_blob.data() + slots_str[s].byte_off, sv.data(), len) == 0))
						break;
					s = (s + 1u) & table_mask;
				}
				if (occ[s] == 0)
				{
					occ[s] = 1;
					const uint32_t off = static_cast<uint32_t>(str_blob.size());
					if (len > 0)
						str_blob.append(sv.data(), len);
					slots_str[s] = InConstSetBytesSlot{h, off, len};
					++elem_count;
				}
			}
		}

		StepOperand lhs_op{};
		if (!CompileNode(lhs0, lhs_op) || !ok_)
			return false;

		if (promote_lhs_char1_to_str &&
			lhs_op.type.id == LogicalTypeId::BPCHAR &&
			lhs_op.BankType() == PhysicalType::INT8)
		{
			LogicalType str_bp = lhs_op.type;
			str_bp.flags &= ~kFlagBpcharSingleByte;
			lhs_op = EmitCastStep(lhs_op, NativeKernelId::kChar1ByteToStr, "char1_to_str", str_bp);
			if (!ok_)
				return false;
		}
		else if (elem_kind == InConstSetElemKind::INT128 &&
				 (lhs_op.type.id == LogicalTypeId::DECIMAL || has_decimal_const))
		{
			const LogicalType target_dec = LogicalType::Decimal(38, common_scale);
			if (lhs_op.type.id != LogicalTypeId::DECIMAL ||
				lhs_op.type.scale != common_scale ||
				lhs_op.BankType() != PhysicalType::INT128)
			{
				lhs_op = CoerceOperandToTarget(lhs_op, target_dec);
				if (!ok_)
					return false;
			}
		}
		else if (elem_kind == InConstSetElemKind::INT64 &&
				 (lhs_op.type.id == LogicalTypeId::DECIMAL || has_decimal_const))
		{
			const LogicalType target_dec = LogicalType::Decimal(18, common_scale);
			if (lhs_op.type.id != LogicalTypeId::DECIMAL || lhs_op.type.scale != common_scale)
			{
				lhs_op = CoerceOperandToTarget(lhs_op, target_dec);
				if (!ok_)
					return false;
			}
		}

		InConstSetHeader hdr{};
		hdr.table_mask = table_mask;
		hdr.table_cap = table_cap;
		hdr.elem_count = elem_count;
		hdr.elem_kind = static_cast<uint8_t>(elem_kind);
		hdr.is_not_in = is_not_in ? 1 : 0;
		hdr.has_null = has_null ? 1 : 0;
		hdr.rtrim_spaces = rtrim_spaces;

		const uint32_t const_off = program_.AppendConstBytes(&hdr, sizeof(hdr));
		if (table_cap > 0)
		{
			program_.AppendConstBytes(occ.data(), table_cap);
			if (elem_kind == InConstSetElemKind::INT64)
				program_.AppendConstBytes(slots64.data(), static_cast<uint32_t>(table_cap * sizeof(int64_t)));
			else if (elem_kind == InConstSetElemKind::INT128)
				program_.AppendConstBytes(slots128.data(), static_cast<uint32_t>(table_cap * sizeof(NumericWideInt)));
			else
			{
				program_.AppendConstBytes(slots_str.data(), static_cast<uint32_t>(table_cap * sizeof(InConstSetBytesSlot)));
				if (!str_blob.empty())
					program_.AppendConstBytes(str_blob.data(), static_cast<uint32_t>(str_blob.size()));
			}
		}
		const uint32_t const_len = static_cast<uint32_t>(program_.const_bytes.size()) - const_off;

		const uint16_t dst_slot = AllocScratchSlot();
		if (!ok_)
			return false;
		const BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kInConstSet, is_not_in ? "not_in_set" : "in_set",
			{lhs_op.type}, LogicalType::Boolean());
		const uint16_t bidx = AddFuncBindingChecked(bf);
		if (!ok_)
			return false;

		out = MakeStepOperand(dst_slot, LogicalType::Boolean());
		SerializedExprStep step{};
		step.kind = StepKind::CALL_SCALAR;
		step.func_binding_idx = bidx;
		step.out = out;
		step.const_offset = const_off;
		step.const_len = const_len;
		std::vector<StepOperand> args{lhs_op};
		if (!EmitStep(step, &args))
			return false;
		ReleaseScratchOperand(lhs_op);
		return true;
	}

	bool CompileConjunction(const BoundConjunctionExpression *conj, StepOperand &out)
	{
		if (conj->children.empty())
			return false;

		if (conj->conjunction_kind == ConjunctionKind::NOT)
		{
			if (conj->children.size() != 1)
				return false;
			StepOperand child_op{};
			if (!CompileNode(conj->children[0].get(), child_op) || !ok_)
				return false;
			const uint16_t dst_slot = AllocScratchSlot();
			if (!ok_)
				return false;
			const BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kBoolNot, "not", {LogicalType::Boolean()}, LogicalType::Boolean());
			const uint16_t bidx = AddFuncBindingChecked(bf);
			if (!ok_)
				return false;
			out = MakeStepOperand(dst_slot, LogicalType::Boolean());
			SerializedExprStep step{};
			step.kind = StepKind::CALL_SCALAR;
			step.func_binding_idx = bidx;
			step.out = out;
			std::vector<StepOperand> args{child_op};
			if (!EmitStep(step, &args))
				return false;
			ReleaseScratchOperand(child_op);
			return true;
		}

		const bool is_and = (conj->conjunction_kind == ConjunctionKind::AND);
		if (conj->children.size() == 1)
			return CompileNode(conj->children[0].get(), out) && ok_;

		if (conj->children.size() >= 4)
		{
			std::vector<const Expression *> raw_ptrs;
			raw_ptrs.reserve(conj->children.size());
			for (const auto &ch : conj->children)
				raw_ptrs.push_back(ch.get());
			const size_t ck_steps = program_.steps.size();
			const size_t ck_extra = program_.extra_args.size();
			const size_t ck_bytes = program_.const_bytes.size();
			const size_t ck_funcs = program_.func_bindings.size();
			const size_t ck_blob = program_.host_func_blob.size();
			const uint16_t ck_max_scratch = program_.max_scratch_slots;
			const std::vector<uint64_t> ck_words = free_scratch_words_;
			const std::vector<uint64_t> ck_pinned = pinned_cse_words_;
			const size_t ck_local_cse = local_cse_.size();
			if (TryCompileInConstSet(raw_ptrs.data(), raw_ptrs.size(), is_and, out) && ok_)
				return true;
			program_.steps.resize(ck_steps);
			program_.extra_args.resize(ck_extra);
			program_.const_bytes.resize(ck_bytes);
			program_.func_bindings.resize(ck_funcs);
			program_.host_func_blob.resize(ck_blob);
			program_.max_scratch_slots = ck_max_scratch;
			free_scratch_words_ = ck_words;
			pinned_cse_words_ = ck_pinned;
			local_cse_.resize(ck_local_cse);
			ok_ = true;
		}

		bool needs_short_circuit = false;
		for (size_t i = 1; i < conj->children.size(); ++i)
		{
			if (ExprSubtreeNeedsShortCircuit(conj->children[i].get()))
			{
				needs_short_circuit = true;
				break;
			}
		}

		if (needs_short_circuit)
		{
			const uint16_t bool_slot = AllocScratchSlot();
			if (!ok_)
				return false;
			StepOperand bool_out = MakeStepOperand(bool_slot, LogicalType::Boolean());

			SerializedExprStep begin_step{};
			begin_step.kind = StepKind::MASK_BOOL_BEGIN;
			begin_step.out = bool_out;
			begin_step.imm_u64 = is_and ? 0 : 1;
			if (!EmitStep(begin_step))
				return false;

			DepthBumpGuard depth_guard(mask_branch_depth_);
			std::vector<size_t> commits;
			commits.reserve(conj->children.size());
			for (size_t i = 0; i < conj->children.size(); ++i)
			{
				if (i == 1)
					depth_guard.Bump();
				StepOperand cand_op{};
				if (!CompileNode(conj->children[i].get(), cand_op) || !ok_)
					return false;

				const size_t ci = program_.steps.size();
				SerializedExprStep step{};
				step.kind = StepKind::MASK_BOOL_STEP;
				step.out = bool_out;
				step.out.flags = is_and ? 0 : 1;
				std::vector<StepOperand> args{cand_op};
				if (!EmitStep(step, &args))
					return false;
				ReleaseScratchOperand(cand_op);
				commits.push_back(ci);
			}

			const size_t end_idx = program_.steps.size();
			SerializedExprStep end_step{};
			end_step.kind = StepKind::MASK_CASE_END;
			end_step.out = bool_out;
			if (!EmitStep(end_step))
				return false;

			for (size_t ci : commits)
				program_.steps[ci].imm_u64 = static_cast<uint64_t>(end_idx - ci - 1);

			out = bool_out;
			return true;
		}

		const NativeKernelId kid = is_and ? NativeKernelId::kBoolAnd : NativeKernelId::kBoolOr;
		const char *fname = is_and ? "and" : "or";

		StepOperand cur{};
		if (!CompileNode(conj->children[0].get(), cur) || !ok_)
			return false;

		for (size_t i = 1; i < conj->children.size(); ++i)
		{
			StepOperand rhs{};
			if (!CompileNode(conj->children[i].get(), rhs) || !ok_)
				return false;
			const uint16_t dst_slot = AllocScratchSlot();
			if (!ok_)
				return false;
			const BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				kid, fname, {LogicalType::Boolean(), LogicalType::Boolean()}, LogicalType::Boolean());
			const uint16_t bidx = AddFuncBindingChecked(bf);
			if (!ok_)
				return false;
			StepOperand combined = MakeStepOperand(dst_slot, LogicalType::Boolean());
			SerializedExprStep step{};
			step.kind = StepKind::CALL_SCALAR;
			step.func_binding_idx = bidx;
			step.out = combined;
			std::vector<StepOperand> args{cur, rhs};
			if (!EmitStep(step, &args))
				return false;
			ReleaseScratchOperand(cur);
			ReleaseScratchOperand(rhs);
			cur = combined;
		}
		out = cur;
		return true;
	}

	bool CompileCase(const BoundCaseExpression *cs, StepOperand &out)
	{
		LogicalType out_lt = cs->return_type;
		if (!out_lt.IsValid() && !InferExprType(cs, inputs_, out_lt))
			return false;
		if (out_lt.id == LogicalTypeId::BPCHAR && out_lt.IsSingleByteChar())
			out_lt.flags &= ~kFlagBpcharSingleByte;

		const uint16_t case_slot = AllocScratchSlot();
		if (!ok_)
			return false;
		StepOperand case_out = MakeStepOperand(case_slot, out_lt);

		SerializedExprStep begin_step{};
		begin_step.kind = StepKind::MASK_CASE_BEGIN;
		begin_step.out = case_out;
		if (!EmitStep(begin_step))
			return false;

		DepthBumpGuard depth_guard(mask_branch_depth_);
		std::vector<size_t> branch_commits;
		for (const auto &chk : cs->case_checks)
		{
			StepOperand cond_op{};
			if (!CompileNode(chk.when_expr.get(), cond_op) || !ok_)
				return false;
			depth_guard.Bump();

			const size_t then_idx = program_.steps.size();
			SerializedExprStep then_step{};
			then_step.kind = StepKind::MASK_CASE_THEN;
			then_step.out = case_out;
			std::vector<StepOperand> cond_args{cond_op};
			if (!EmitStep(then_step, &cond_args))
				return false;
			ReleaseScratchOperand(cond_op);

			StepOperand val_op{};
			if (!CompileNode(chk.then_expr.get(), val_op) || !ok_)
				return false;
			val_op = CoerceOperandToTarget(val_op, out_lt);
			if (!ok_)
				return false;

			const size_t commit_idx = program_.steps.size();
			SerializedExprStep commit_step{};
			commit_step.kind = StepKind::MASK_CASE_COMMIT_BRANCH;
			commit_step.out = case_out;
			std::vector<StepOperand> val_args{val_op};
			if (!EmitStep(commit_step, &val_args))
				return false;
			ReleaseScratchOperand(val_op);

			program_.steps[then_idx].imm_u64 = static_cast<uint64_t>(commit_idx - then_idx);
			branch_commits.push_back(commit_idx);
		}
		if (cs->else_expr != nullptr)
		{
			StepOperand else_op{};
			if (!CompileNode(cs->else_expr.get(), else_op) || !ok_)
				return false;
			else_op = CoerceOperandToTarget(else_op, out_lt);
			if (!ok_)
				return false;

			SerializedExprStep cp{};
			cp.kind = StepKind::COPY_SLOT;
			cp.out = case_out;
			std::vector<StepOperand> else_args{else_op};
			if (!EmitStep(cp, &else_args))
				return false;
			ReleaseScratchOperand(else_op);
		}

		const size_t end_idx = program_.steps.size();
		SerializedExprStep end_step{};
		end_step.kind = StepKind::MASK_CASE_END;
		end_step.out = case_out;
		if (!EmitStep(end_step))
			return false;

		for (size_t ci : branch_commits)
			program_.steps[ci].imm_u64 = static_cast<uint64_t>(end_idx - ci - 1);

		out = case_out;
		return true;
	}

	bool CompileCoalesce(const BoundFunctionExpression *fn, StepOperand &out)
	{
		if (fn->children.empty())
			return false;
		LogicalType out_lt = fn->return_type;
		if (!out_lt.IsValid() && !InferExprType(fn, inputs_, out_lt))
			return false;
		if (out_lt.id == LogicalTypeId::BPCHAR && out_lt.IsSingleByteChar())
			out_lt.flags &= ~kFlagBpcharSingleByte;

		const uint16_t coal_slot = AllocScratchSlot();
		if (!ok_)
			return false;
		StepOperand coal_out = MakeStepOperand(coal_slot, out_lt);

		SerializedExprStep begin_step{};
		begin_step.kind = StepKind::MASK_CASE_BEGIN;
		begin_step.out = coal_out;
		if (!EmitStep(begin_step))
			return false;

		DepthBumpGuard depth_guard(mask_branch_depth_);
		std::vector<size_t> commits;
		commits.reserve(fn->children.size());
		for (size_t i = 0; i < fn->children.size(); ++i)
		{
			if (i == 1)
				depth_guard.Bump();
			StepOperand cand_op{};
			if (!CompileNode(fn->children[i].get(), cand_op) || !ok_)
				return false;
			cand_op = CoerceOperandToTarget(cand_op, out_lt);
			if (!ok_)
				return false;

			const size_t ci = program_.steps.size();
			SerializedExprStep commit_step{};
			commit_step.kind = StepKind::MASK_COALESCE_COMMIT;
			commit_step.out = coal_out;
			std::vector<StepOperand> cand_args{cand_op};
			if (!EmitStep(commit_step, &cand_args))
				return false;
			ReleaseScratchOperand(cand_op);
			commits.push_back(ci);
		}

		const size_t end_idx = program_.steps.size();
		SerializedExprStep end_step{};
		end_step.kind = StepKind::MASK_CASE_END;
		end_step.out = coal_out;
		if (!EmitStep(end_step))
			return false;

		for (size_t ci : commits)
			program_.steps[ci].imm_u64 = static_cast<uint64_t>(end_idx - ci - 1);

		out = coal_out;
		return true;
	}

	bool ResolveSynthesizedFunction(const BoundFunctionExpression *fn,
									std::vector<StepOperand> &child_ops,
									BoundFunction &out_bf,
									LogicalType &out_ret)
	{
		if (fn->function_name == "is_null" || fn->function_name == "is_not_null")
		{
			if (child_ops.size() != 1)
				return false;
			const bool is_null = (fn->function_name == "is_null");
			out_ret = LogicalType::Boolean();
			out_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				is_null ? NativeKernelId::kIsNull : NativeKernelId::kIsNotNull,
				fn->function_name,
				{child_ops[0].type},
				LogicalType::Boolean());
			return true;
		}
		if (fn->function_name == "prefix_slice" && child_ops.size() == 2)
		{
			if (child_ops[0].type.id == LogicalTypeId::BPCHAR &&
				child_ops[0].BankType() == PhysicalType::INT8)
			{
				LogicalType str_bp = child_ops[0].type;
				str_bp.flags &= ~kFlagBpcharSingleByte;
				child_ops[0] = EmitCastStep(
					child_ops[0], NativeKernelId::kChar1ByteToStr, "char1_to_str", str_bp);
				if (!ok_)
					return false;
			}
			out_ret = LogicalType::Varchar();
			out_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kStrPrefixSlice,
				"prefix_slice",
				{LogicalType::Varchar(), LogicalType::Integer()},
				LogicalType::Varchar());
			return true;
		}
		if (child_ops.size() == 2 &&
			(IsSynthesizedComparisonName(fn->function_name) || IsSynthesizedArithName(fn->function_name)))
		{
			const bool has_const =
				yaap::ExpressionIsUnwrappedConstant(fn->children[0].get()) ||
				yaap::ExpressionIsUnwrappedConstant(fn->children[1].get());
			yaap::SynthesizedBinaryBinding synth{};
			const bool resolved = IsSynthesizedComparisonName(fn->function_name)
				? yaap::TryResolveComparisonBinding(
					  fn->function_name, child_ops[0].type, child_ops[1].type, synth)
				: yaap::TryResolveBinaryArithBinding(
					  fn->function_name, child_ops[0].type, child_ops[1].type, has_const, synth);
			if (!resolved || !synth.bound_fn.IsValid())
				return false;
			if (synth.lhs_cast_kernel != NativeKernelId::kNone)
			{
				child_ops[0] = EmitCastStep(
					child_ops[0], synth.lhs_cast_kernel, "cast", synth.lhs_cast_type);
				if (!ok_)
					return false;
			}
			if (synth.rhs_cast_kernel != NativeKernelId::kNone)
			{
				child_ops[1] = EmitCastStep(
					child_ops[1], synth.rhs_cast_kernel, "cast", synth.rhs_cast_type);
				if (!ok_)
					return false;
			}
			out_bf = std::move(synth.bound_fn);
			out_ret = fn->return_type.IsValid() ? fn->return_type : synth.return_type;
			return true;
		}
		return false;
	}

	bool EmitScalarCall(const BoundFunction &bf,
						std::vector<StepOperand> &child_ops,
						LogicalType ret_lt,
						StepOperand &out)
	{
		BoundFunction effective_bf = bf;
		if (effective_bf.provider == FunctionProviderKind::NATIVE)
		{
			if (effective_bf.native_kernel_id == NativeKernelId::kCmpU8 && child_ops.size() == 2)
			{
				const bool has_string_bank_bpchar =
					(child_ops[0].type.id == LogicalTypeId::BPCHAR &&
					 child_ops[0].BankType() == PhysicalType::STRING) ||
					(child_ops[1].type.id == LogicalTypeId::BPCHAR &&
					 child_ops[1].BankType() == PhysicalType::STRING);
				if (has_string_bank_bpchar)
				{
					const CmpKind ck = (effective_bf.bind_data.AsCmpKind() == CmpKind::NE)
						? CmpKind::NE : CmpKind::EQ;
					effective_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
						NativeKernelId::kCmpStrEqNe,
						(ck == CmpKind::NE) ? "<>" : "=",
						{child_ops[0].type, child_ops[1].type},
						ret_lt,
						KernelBindData::Cmp(ck));
				}
			}
			if (effective_bf.native_kernel_id == NativeKernelId::kChar1ByteToStr &&
				child_ops.size() == 1 &&
				child_ops[0].BankType() == PhysicalType::STRING)
			{
				effective_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
					NativeKernelId::kCastReinterpret,
					"cast",
					{child_ops[0].type},
					ret_lt,
					KernelBindData::None());
			}
			const bool allow_single_byte_int8 =
				(effective_bf.native_kernel_id == NativeKernelId::kIsNull ||
				 effective_bf.native_kernel_id == NativeKernelId::kIsNotNull ||
				 effective_bf.native_kernel_id == NativeKernelId::kCmpU8 ||
				 effective_bf.native_kernel_id == NativeKernelId::kChar1ByteToStr);
			if (!allow_single_byte_int8)
			{
				for (size_t i = 0; i < child_ops.size(); ++i)
				{
					if (child_ops[i].type.id == LogicalTypeId::BPCHAR &&
						child_ops[i].BankType() == PhysicalType::INT8)
					{
						LogicalType str_bp = child_ops[i].type;
						str_bp.flags &= ~kFlagBpcharSingleByte;
						child_ops[i] = EmitCastStep(
							child_ops[i], NativeKernelId::kChar1ByteToStr, "char1_to_str", str_bp);
						if (!ok_)
							return false;
					}
				}
			}
			if (ret_lt.id == LogicalTypeId::BPCHAR && ret_lt.IsSingleByteChar())
				ret_lt.flags &= ~kFlagBpcharSingleByte;
			if (child_ops.size() == 1 &&
				child_ops[0].type.id == LogicalTypeId::DECIMAL &&
				ret_lt.id == LogicalTypeId::DECIMAL)
			{
				const NativeKernelId kid = effective_bf.native_kernel_id;
				if (kid == NativeKernelId::kNegDec || kid == NativeKernelId::kAbsDec)
				{
					ret_lt = child_ops[0].type;
				}
				else if ((kid == NativeKernelId::kFloorDec ||
						  kid == NativeKernelId::kCeilDec ||
						  kid == NativeKernelId::kRoundDec) &&
						 ret_lt.scale == 0 &&
						 child_ops[0].BankType() == PhysicalType::INT128 &&
						 ret_lt.StoragePhysicalType() != PhysicalType::INT128)
				{
					const uint16_t saved_flags = ret_lt.flags;
					ret_lt = LogicalType::Decimal(38, 0);
					ret_lt.flags |= saved_flags;
				}
			}
		}

		const uint16_t dst_slot = AllocScratchSlot();
		if (!ok_)
			return false;
		const uint16_t bidx = AddFuncBindingChecked(effective_bf);
		if (!ok_)
			return false;
		out = MakeStepOperand(dst_slot, ret_lt);
		SerializedExprStep step{};
		step.kind = StepKind::CALL_SCALAR;
		step.func_binding_idx = bidx;
		step.out = out;
		step.bind_data = effective_bf.bind_data;
		if (!EmitStep(step, &child_ops))
			return false;
		for (const auto &cop : child_ops)
			ReleaseScratchOperand(cop);
		return true;
	}

	bool CompileCast(const BoundCastExpression *cast, StepOperand &out)
	{
		if (cast == nullptr || cast->child == nullptr)
			return false;
		StepOperand child_op{};
		if (!CompileNode(cast->child.get(), child_op) || !ok_)
			return false;

		LogicalType ret_lt = cast->return_type;
		if (!ret_lt.IsValid() && !InferExprType(cast, inputs_, ret_lt))
			return false;

		if (cast->bound_fn.IsValid())
		{
			if (cast->bound_fn.IsNative() &&
			    cast->bound_fn.native_kernel_id == NativeKernelId::kCastReinterpret)
			{
				if (ret_lt.id == LogicalTypeId::BPCHAR && ret_lt.IsSingleByteChar() &&
					child_op.BankType() == PhysicalType::STRING)
					ret_lt.flags &= ~kFlagBpcharSingleByte;
				if (child_op.BankType() == ret_lt.StoragePhysicalType())
				{
					out = MakeStepOperand(child_op.slot, ret_lt);
					return true;
				}
			}
			if (cast->bound_fn.IsNative() &&
			    cast->bound_fn.native_kernel_id == NativeKernelId::kCopySlot)
			{
				const uint16_t s = AllocScratchSlot();
				if (!ok_)
					return false;
				out = MakeStepOperand(s, ret_lt);
				SerializedExprStep cp{};
				cp.kind = StepKind::COPY_SLOT;
				cp.out = out;
				std::vector<StepOperand> args{child_op};
				if (!EmitStep(cp, &args))
					return false;
				ReleaseScratchOperand(child_op);
				return true;
			}
			std::vector<StepOperand> child_ops{child_op};
			return EmitScalarCall(cast->bound_fn, child_ops, ret_lt, out);
		}
		if (ret_lt.id == LogicalTypeId::BPCHAR && ret_lt.IsSingleByteChar() &&
			child_op.BankType() == PhysicalType::STRING)
			ret_lt.flags &= ~kFlagBpcharSingleByte;
		out = CoerceOperandToTarget(child_op, ret_lt);
		return ok_;
	}

	bool CompileFunction(const BoundFunctionExpression *fn, StepOperand &out)
	{
		if (fn->function_name == "coalesce" ||
			(fn->bound_fn.IsNative() && fn->bound_fn.native_kernel_id == NativeKernelId::kCoalesce))
			return CompileCoalesce(fn, out);

		std::vector<StepOperand> child_ops;
		child_ops.reserve(fn->children.size());
		for (const auto &ch : fn->children)
		{
			StepOperand op{};
			if (!CompileNode(ch.get(), op) || !ok_)
				return false;
			child_ops.push_back(op);
		}

		BoundFunction bf = fn->bound_fn;
		LogicalType ret_lt = fn->return_type;
		if (!bf.IsValid())
		{
			if (!ResolveSynthesizedFunction(fn, child_ops, bf, ret_lt))
				return false;
		}
		if (!ret_lt.IsValid())
			return false;

		return EmitScalarCall(bf, child_ops, ret_lt, out);
	}

	bool CompileNode(const Expression *expr, StepOperand &out)
	{
		if (expr == nullptr)
			return false;
		uint64_t cse_hash = 0;
		bool check_cse = false;
		if (!cse_candidates_.empty() &&
			(expr->type == ExpressionType::BOUND_FUNCTION ||
			 expr->type == ExpressionType::BOUND_CAST ||
			 expr->type == ExpressionType::BOUND_CONJUNCTION))
		{
			check_cse = true;
			cse_hash = expr->Hash();
			for (const auto &entry : local_cse_)
			{
				if (entry.hash == cse_hash && entry.expr->Equals(*expr))
				{
					out = entry.op;
					return true;
				}
			}
		}
		bool compiled = false;
		switch (expr->type)
		{
			case ExpressionType::BOUND_COLUMN_REF:
				compiled = CompileColumnRef(static_cast<const BoundColumnRefExpression *>(expr), out);
				break;
			case ExpressionType::BOUND_CONSTANT:
				compiled = CompileConstant(static_cast<const BoundConstantExpression *>(expr), out);
				break;
			case ExpressionType::BOUND_SQL_VALUE:
			case ExpressionType::BOUND_PARAM:
				compiled = CompileRuntimeValueLeaf(expr, out);
				break;
			case ExpressionType::BOUND_CONJUNCTION:
				compiled = CompileConjunction(static_cast<const BoundConjunctionExpression *>(expr), out);
				break;
			case ExpressionType::BOUND_FUNCTION:
				compiled = CompileFunction(static_cast<const BoundFunctionExpression *>(expr), out);
				break;
			case ExpressionType::BOUND_CASE:
				compiled = CompileCase(static_cast<const BoundCaseExpression *>(expr), out);
				break;
			case ExpressionType::BOUND_CAST:
				compiled = CompileCast(static_cast<const BoundCastExpression *>(expr), out);
				break;
			default:
				return false;
		}
		if (compiled && ok_ && check_cse && mask_branch_depth_ == 0 &&
			IsExprScratchSlot(out.slot) &&
			IsCseCandidate(expr, cse_hash))
		{
			PinCseScratchSlot(out.slot);
			local_cse_.push_back(LocalCseEntry{expr, cse_hash, out});
		}
		return compiled;
	}

	ExprProgram &program_;
	uint16_t &next_output_slot_;
	const std::vector<ExprInputColumn> &inputs_;
	const std::vector<MaterializedExprSlot> *cache_;
	const RuntimeValueResolver *runtime_resolver_ = nullptr;
	const RuntimeParamBinder *runtime_param_binder_ = nullptr;
	std::vector<uint64_t> free_scratch_words_{~uint64_t{0}};
	std::vector<uint64_t> pinned_cse_words_{uint64_t{0}};
	uint32_t mask_branch_depth_ = 0;
	std::vector<CseCandidate> cse_candidates_;
	std::vector<LocalCseEntry> local_cse_;
	bool ok_ = true;

	bool CompileRuntimeValueLeaf(const Expression *expr, StepOperand &out);
};

bool
ExprCompiler::CompileRuntimeValueLeaf(const Expression *expr, StepOperand &out)
{
	if (expr != nullptr && expr->type == ExpressionType::BOUND_PARAM &&
		static_cast<const BoundParamExpression *>(expr)->IsSublink())
		return false;
	if (runtime_param_binder_ != nullptr && (*runtime_param_binder_))
	{
		uint32_t param_slot = 0;
		LogicalType lt = expr->return_type;
		if (!(*runtime_param_binder_)(*expr, param_slot, lt) || !lt.IsValid())
			return false;
		/* Normalize BPCHAR runtime parameters to STRING bank so multi-byte UTF-8
		 * values promote single-byte BPCHAR(1) column operands via kChar1ByteToStr. */
		if (lt.id == LogicalTypeId::BPCHAR && lt.IsSingleByteChar())
			lt.flags &= ~kFlagBpcharSingleByte;
		const uint16_t slot = AllocScratchSlot();
		if (!ok_)
			return false;
		out = MakeStepOperand(slot, lt);
		SerializedExprStep step{};
		step.kind = StepKind::LOAD_RUNTIME_PARAM;
		step.out = out;
		step.imm_u64 = static_cast<uint64_t>(param_slot);
		return EmitStep(step);
	}
	if (runtime_resolver_ == nullptr || !(*runtime_resolver_))
		return false;
	Value val;
	if (!(*runtime_resolver_)(*expr, val))
		return false;
	BoundConstantExpression resolved(std::move(val));
	if (expr->return_type.IsValid())
		resolved.return_type = expr->return_type;
	return CompileConstant(&resolved, out);
}

void
CollectFlattenedAndConjuncts(const Expression *expr, std::vector<const Expression *> &out)
{
	if (expr == nullptr)
		return;
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
		if (conj->conjunction_kind == ConjunctionKind::AND)
		{
			for (const auto &child : conj->children)
				CollectFlattenedAndConjuncts(child.get(), out);
			return;
		}
	}
	out.push_back(expr);
}

}  // namespace

LogicalType
NormalizeConstantType(const BoundConstantExpression *c) noexcept
{
	LogicalType lt = c->return_type.IsValid() ? c->return_type : c->val.type();
	if (!lt.IsValid())
	{
		if (c->val.HasFloat64())
			return LogicalType::Double();
		if (c->val.HasInt128())
			return LogicalType::Decimal(38, 2);
		if (c->val.HasInt64())
			return LogicalType::Bigint();
		return LogicalType::Varchar();
	}
	if (lt.id == LogicalTypeId::BPCHAR && lt.IsSingleByteChar() && !c->IsNull() && !c->val.HasInt64())
	{
		const std::string &bytes = c->val.HasRawBytes() ? c->val.GetRawBytes() : c->Text();
		if (bytes.size() != 1)
			lt.flags &= ~kFlagBpcharSingleByte;
	}
	return lt;
}

bool
InferExprType(const Expression *expr,
			  const std::vector<ExprInputColumn> &inputs,
			  LogicalType &out_type)
{
	if (expr == nullptr)
		return false;

	if (expr->type == ExpressionType::BOUND_COLUMN_REF)
	{
		const auto *col_expr = static_cast<const BoundColumnRefExpression *>(expr);
		const ExprInputColumn *src = nullptr;
		if (!ResolveInputColumn(col_expr->binding, inputs, src) || src == nullptr)
			return false;
		out_type = expr->return_type.IsValid() ? expr->return_type : src->type;
		if (src->storage_phys == PhysicalType::STRING && out_type.IsSingleByteChar())
			out_type.flags &= ~kFlagBpcharSingleByte;
		return out_type.IsValid();
	}

	if (expr->return_type.IsValid())
	{
		out_type = expr->return_type;
		if (out_type.id == LogicalTypeId::BPCHAR && out_type.IsSingleByteChar())
		{
			if (expr->type == ExpressionType::BOUND_CASE ||
				expr->type == ExpressionType::BOUND_PARAM ||
				expr->type == ExpressionType::BOUND_SQL_VALUE)
				out_type.flags &= ~kFlagBpcharSingleByte;
			else if (expr->type == ExpressionType::BOUND_CAST &&
					 static_cast<const BoundCastExpression *>(expr)->bound_fn.IsNative())
				out_type.flags &= ~kFlagBpcharSingleByte;
			else if (expr->type == ExpressionType::BOUND_FUNCTION)
			{
				const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
				if (fn->function_name == "coalesce" || fn->bound_fn.IsNative())
					out_type.flags &= ~kFlagBpcharSingleByte;
			}
		}
		return true;
	}

	if (expr->type == ExpressionType::BOUND_CONSTANT)
	{
		out_type = NormalizeConstantType(static_cast<const BoundConstantExpression *>(expr));
		return out_type.IsValid();
	}

	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		out_type = LogicalType::Boolean();
		return true;
	}

	if (expr->type == ExpressionType::BOUND_CASE)
	{
		const auto *cs = static_cast<const BoundCaseExpression *>(expr);
		for (const auto &chk : cs->case_checks)
		{
			if (InferExprType(chk.then_expr.get(), inputs, out_type))
			{
				if (out_type.id == LogicalTypeId::BPCHAR && out_type.IsSingleByteChar())
					out_type.flags &= ~kFlagBpcharSingleByte;
				return true;
			}
		}
		if (cs->else_expr != nullptr &&
			InferExprType(cs->else_expr.get(), inputs, out_type))
		{
			if (out_type.id == LogicalTypeId::BPCHAR && out_type.IsSingleByteChar())
				out_type.flags &= ~kFlagBpcharSingleByte;
			return true;
		}
		return false;
	}

	if (expr->type == ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const BoundCastExpression *>(expr);
		return cast->child != nullptr &&
			   InferExprType(cast->child.get(), inputs, out_type);
	}

	if (expr->type == ExpressionType::BOUND_FUNCTION)
	{
		const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
		if ((fn->bound_fn.IsNative() && IsNativeLikeKernel(fn->bound_fn.native_kernel_id)) ||
			IsSynthesizedComparisonName(fn->function_name) ||
			fn->function_name == "is_null" || fn->function_name == "is_not_null" ||
			fn->function_name == "like" || fn->function_name == "not_like" ||
			fn->function_name == "ilike" || fn->function_name == "not_ilike")
		{
			out_type = LogicalType::Boolean();
			return true;
		}
		if (fn->function_name == "prefix_slice")
		{
			out_type = LogicalType::Varchar();
			return true;
		}
		if (fn->function_name == "coalesce" && !fn->children.empty())
		{
			if (!InferExprType(fn->children[0].get(), inputs, out_type))
				return false;
			if (out_type.id == LogicalTypeId::BPCHAR && out_type.IsSingleByteChar())
				out_type.flags &= ~kFlagBpcharSingleByte;
			return true;
		}
		if (fn->children.size() == 2 && IsSynthesizedArithName(fn->function_name))
		{
			LogicalType lt{}, rt{};
			if (!InferExprType(fn->children[0].get(), inputs, lt) ||
				!InferExprType(fn->children[1].get(), inputs, rt))
				return false;
			const bool has_const =
				yaap::ExpressionIsUnwrappedConstant(fn->children[0].get()) ||
				yaap::ExpressionIsUnwrappedConstant(fn->children[1].get());
			yaap::SynthesizedBinaryBinding synth{};
			if (yaap::TryResolveBinaryArithBinding(fn->function_name, lt, rt, has_const, synth) &&
				synth.return_type.IsValid())
			{
				out_type = synth.return_type;
				return true;
			}
		}
	}
	return false;
}

bool
CompileExpr(const Expression *expr,
			ExprProgram &program,
			uint16_t &next_output_slot,
			const std::vector<ExprInputColumn> &inputs,
			const std::vector<MaterializedExprSlot> *cache,
			ExprCompileResult &out,
			bool force_new_output_slot,
			const RuntimeValueResolver *runtime_resolver,
			const RuntimeParamBinder *runtime_param_binder)
{
	ExprCompiler compiler(program, next_output_slot, inputs, cache, runtime_resolver, runtime_param_binder);
	return compiler.CompileRoot(expr, force_new_output_slot, out, false);
}

bool
CompileFilterProgram(const std::vector<Expression *> &filters,
					 const std::vector<ExprInputColumn> &inputs,
					 ExprProgram &out_program,
					 const RuntimeValueResolver *runtime_resolver,
					 const RuntimeParamBinder *runtime_param_binder)
{
	out_program = ExprProgram{};
	std::vector<const Expression *> conjuncts;
	for (const Expression *expr : filters)
	{
		if (expr == nullptr)
			return false;
		CollectFlattenedAndConjuncts(expr, conjuncts);
	}
	if (conjuncts.empty())
		return true;

	uint16_t next_output_slot = 0;
	ExprCompiler compiler(out_program, next_output_slot, inputs, nullptr, runtime_resolver, runtime_param_binder);
	for (size_t i = 0; i < conjuncts.size();)
	{
		ExprCompileResult res{};
		const size_t run_len = ExprCompiler::CountNotInRun(&conjuncts[i], conjuncts.size() - i);
		if (run_len >= 4 &&
			compiler.CompileInConstSetRoot(&conjuncts[i], run_len, true, res, true))
		{
			i += run_len;
			continue;
		}
		const Expression *conjunct = conjuncts[i++];
		if (!compiler.CompileRoot(conjunct, false, res, true))
		{
			out_program = ExprProgram{};
			return false;
		}
		const PhysicalType phys = CanonicalBankType(res.phys);
		if (phys != PhysicalType::INT8 &&
			phys != PhysicalType::INT16 &&
			phys != PhysicalType::INT32 &&
			phys != PhysicalType::UINT32 &&
			phys != PhysicalType::INT64)
		{
			out_program = ExprProgram{};
			return false;
		}
	}
	return true;
}

}  // namespace yaap::core
