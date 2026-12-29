#include "functions/kernels/cast_common.hpp"

#include <cctype>
#include <cerrno>
#include <cfloat>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace yaap::core::kernels {

using namespace detail;

namespace {

void
CastIntToStrFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);

	auto format_int = [&](int64_t raw, char (&buf)[32]) -> uint32_t {
		if (in_op.type.id == LogicalTypeId::UINTEGER)
		{
			auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), static_cast<uint32_t>(raw));
			(void) ec;
			return static_cast<uint32_t>(ptr - buf);
		}
		auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), raw);
		(void) ec;
		return static_cast<uint32_t>(ptr - buf);
	};

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		char buf[32];
		const uint32_t n = format_int(ReadLogicalSignedInt(arena, in_op, 0), buf);
		arena.SetStringConstant(step.out.slot, buf, n, false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const int64_t ic = (in_const && !ic_null) ? ReadLogicalSignedInt(arena, in_op, 0) : 0;
	EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);
	FlatStringWriter writer(arena, step.out.slot);

	const PhysicalType in_bank = in_op.BankType();
	const uint8_t *ip8 = (!in_const && in_bank == PhysicalType::INT8) ? arena.EnsureUInt8Slot(in_op.slot) : nullptr;
	const int16_t *ip16 = (!in_const && in_bank == PhysicalType::INT16) ? arena.EnsureInt16Slot(in_op.slot) : nullptr;
	const int32_t *ip32 = (!in_const && in_bank == PhysicalType::INT32) ? arena.EnsureInt32Slot(in_op.slot) : nullptr;
	const uint32_t *iu32 = (!in_const && in_bank == PhysicalType::UINT32) ? arena.EnsureUInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && in_bank == PhysicalType::INT64) ? arena.EnsureInt64Slot(in_op.slot) : nullptr;
	const bool is_tinyint = (in_op.type.id == LogicalTypeId::TINYINT);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		int64_t raw = ic;
		if (!in_const)
		{
			if (ip32 != nullptr) raw = static_cast<int64_t>(ip32[row]);
			else if (ip64 != nullptr) raw = ip64[row];
			else if (ip16 != nullptr) raw = static_cast<int64_t>(ip16[row]);
			else if (iu32 != nullptr) raw = static_cast<int64_t>(iu32[row]);
			else if (ip8 != nullptr) raw = is_tinyint ? static_cast<int64_t>(static_cast<int8_t>(ip8[row])) : static_cast<int64_t>(ip8[row]);
			else raw = ReadLogicalSignedInt(arena, in_op, row);
		}
		char buf[32];
		const uint32_t n = format_int(raw, buf);
		out_ptr[row] = writer.Store(buf, n);
		out_v->set_valid(row);
	});
}

void
CastDecToStrFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);
	const int scale = in_op.type.scale;

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const std::string s = FormatWideIntDecimal(ReadWideFromOperand(arena, in_op, 0), scale);
		arena.SetStringConstant(step.out.slot, s.data(), static_cast<uint32_t>(s.size()), false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);
	FlatStringWriter writer(arena, step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const std::string s = FormatWideIntDecimal(ReadWideFromOperand(arena, in_op, row), scale);
		out_ptr[row] = writer.Store(s.data(), static_cast<uint32_t>(s.size()));
		out_v->set_valid(row);
	});
}

inline uint32_t
FormatFloatPg(double d, bool is_real, char (&buf)[64]) noexcept
{
	uint64_t bits = 0;
	std::memcpy(&bits, &d, sizeof(bits));
	if ((bits & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL)
	{
		if ((bits & 0x000FFFFFFFFFFFFFULL) != 0)
		{
			std::memcpy(buf, "NaN", 3);
			return 3;
		}
		if ((bits >> 63) != 0)
		{
			std::memcpy(buf, "-Infinity", 9);
			return 9;
		}
		std::memcpy(buf, "Infinity", 8);
		return 8;
	}
	if ((bits & 0x7FFFFFFFFFFFFFFFULL) == 0)
		d = 0.0;
	const int n = std::snprintf(buf, sizeof(buf), is_real ? "%.7g" : "%.15g", d);
	return n > 0 ? static_cast<uint32_t>(n) : 0;
}

void
CastFloatToStrFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool is_real = (in_op.type.id == LogicalTypeId::REAL);
	const bool in_f32 = (in_op.BankType() == PhysicalType::FLOAT32);

	auto exec_typed = [&](const auto &in) {
		if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
		{
			if (in.is_const_null)
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			char buf[64];
			const uint32_t n = FormatFloatPg(static_cast<double>(in.const_val), is_real, buf);
			arena.SetStringConstant(step.out.slot, buf, n, false);
			return;
		}

		OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
		const auto *ip = in.data;
		const EvalValidityMask *in_v = in.validity;
		EvalStringRef *op_ptr = out.data;
		EvalValidityMask *ov = out.validity;
		FlatStringWriter writer(arena, step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in.is_const_null || (in.has_nulls && in_v->row_is_null(row)))
			{
				ov->set_null(row);
				return;
			}
			char buf[64];
			const double val = static_cast<double>(in.is_const ? in.const_val : ip[row]);
			const uint32_t n = FormatFloatPg(val, is_real, buf);
			op_ptr[row] = writer.Store(buf, n);
			ov->set_valid(row);
		});
	};

	if (in_f32)
		exec_typed(ExtractInputView<float>(arena, in_op, batch.physical_count));
	else
		exec_typed(ExtractInputView<double>(arena, in_op, batch.physical_count));
}

void
CastBoolToStrFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);
	const bool short_tf = step.bind_data.AsBoolShortTf();
	const char *true_s = short_tf ? "t" : "true";
	const uint32_t true_n = short_tf ? 1u : 4u;
	const char *false_s = short_tf ? "f" : "false";
	const uint32_t false_n = short_tf ? 1u : 5u;

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const bool b = (ReadIntFromOperandRow(arena, in_op, 0) != 0);
		arena.SetStringConstant(step.out.slot, b ? true_s : false_s, b ? true_n : false_n, false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const PhysicalType in_bank = in_op.BankType();
	const uint8_t *ip8 = (!in_const && in_bank == PhysicalType::INT8) ? arena.EnsureUInt8Slot(in_op.slot) : nullptr;
	const int32_t *ip32 = (!in_const && in_bank == PhysicalType::INT32) ? arena.EnsureInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && in_bank == PhysicalType::INT64) ? arena.EnsureInt64Slot(in_op.slot) : nullptr;
	const bool ic_val = (in_const && !ic_null) ? (ReadIntFromOperandRow(arena, in_op, 0) != 0) : false;
	EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		bool b = ic_val;
		if (!in_const)
		{
			if (ip8 != nullptr) b = (ip8[row] != 0);
			else if (ip32 != nullptr) b = (ip32[row] != 0);
			else if (ip64 != nullptr) b = (ip64[row] != 0);
			else b = (ReadIntFromOperandRow(arena, in_op, row) != 0);
		}
		out_ptr[row] = MakeInlineStringRef(b ? true_s : false_s, b ? true_n : false_n);
		out_v->set_valid(row);
	});
}

struct DateToTimestampOp {
	static constexpr int64_t kUsecPerDay = 86400000000LL;
	/* Match PostgreSQL date2timestamp_opt_overflow:
	 * [DATETIME_MIN_JULIAN - POSTGRES_EPOCH_JDATE, TIMESTAMP_END_JULIAN - POSTGRES_EPOCH_JDATE)
	 * = [-2451545, 106751983). Infinity sentinels map directly to timestamp +/-infinity. */
	static constexpr int32_t kPgTimestampMinDay = -2451545;
	static constexpr int32_t kPgTimestampEndDay = 106751983;
	static inline bool WillOverflow(int32_t d) noexcept
	{
		if (d == std::numeric_limits<int32_t>::min() || d == std::numeric_limits<int32_t>::max())
			return false;
		return d < kPgTimestampMinDay || d >= kPgTimestampEndDay;
	}
	static inline int64_t ApplyUnchecked(int32_t d) noexcept
	{
		if (d == std::numeric_limits<int32_t>::min())
			return std::numeric_limits<int64_t>::min();
		if (d == std::numeric_limits<int32_t>::max())
			return std::numeric_limits<int64_t>::max();
		return static_cast<int64_t>(d) * kUsecPerDay;
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "date out of range for timestamp");
	}
};

void
CastDateToTimestampFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (in_op.BankType() == PhysicalType::INT32 && step.out.BankType() == PhysicalType::INT64)
	{
		UnaryExecuteChecked<DateToTimestampOp, int32_t, int64_t>(ctx, batch, in_op, step.out);
		return;
	}
	EvalBatchArena &arena = *batch.arena;
	const InputView<int64_t> in = ExtractInputView<int64_t>(arena, in_op, batch.physical_count);
	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetInt64Constant(step.out.slot, 0, true);
			return;
		}
		const int32_t d = static_cast<int32_t>(in.const_val);
		if (DateToTimestampOp::WillOverflow(d))
			DateToTimestampOp::ThrowOverflow();
		arena.SetInt64Constant(step.out.slot, DateToTimestampOp::ApplyUnchecked(d), false);
		return;
	}
	OutputView<int64_t> out = PrepareOutputView<int64_t>(arena, step.out);
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in.validity->row_is_null(row)))
		{
			out.validity->set_null(row);
			return;
		}
		const int32_t d = static_cast<int32_t>(in.is_const ? in.const_val : in.data[row]);
		if (DateToTimestampOp::WillOverflow(d))
			DateToTimestampOp::ThrowOverflow();
		out.data[row] = DateToTimestampOp::ApplyUnchecked(d);
		out.validity->set_valid(row);
	});
}

struct TimestampToDateOp {
	static constexpr bool kCanThrow = false;
	static constexpr int64_t kUsecPerDay = 86400000000LL;
	static inline int32_t Apply(int64_t ts) noexcept
	{
		if (ts == std::numeric_limits<int64_t>::min())
			return std::numeric_limits<int32_t>::min();
		if (ts == std::numeric_limits<int64_t>::max())
			return std::numeric_limits<int32_t>::max();
		int64_t days = ts / kUsecPerDay;
		if (ts < 0 && (ts % kUsecPerDay) != 0)
			--days;
		return static_cast<int32_t>(days);
	}
};

void
CastTimestampToDateFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (step.out.BankType() == PhysicalType::INT32)
		UnaryExecute<TimestampToDateOp, int64_t, int32_t>(ctx, batch, in_op, step.out);
	else
		UnaryExecute<TimestampToDateOp, int64_t, int64_t>(ctx, batch, in_op, step.out);
}

inline bool
EqualsIgnoreCaseAscii(const char *p, size_t n, const char *lit) noexcept
{
	const size_t ln = std::strlen(lit);
	if (n != ln)
		return false;
	for (size_t i = 0; i < n; ++i)
	{
		unsigned char a = static_cast<unsigned char>(p[i]);
		if (a >= 'A' && a <= 'Z')
			a = static_cast<unsigned char>(a + ('a' - 'A'));
		if (a != static_cast<unsigned char>(lit[i]))
			return false;
	}
	return true;
}

inline bool
IsPrefixIgnoreCaseAscii(const char *p, size_t n, const char *lit, size_t min_len) noexcept
{
	const size_t ln = std::strlen(lit);
	if (n < min_len || n > ln)
		return false;
	for (size_t i = 0; i < n; ++i)
	{
		unsigned char a = static_cast<unsigned char>(p[i]);
		if (a >= 'A' && a <= 'Z')
			a = static_cast<unsigned char>(a + ('a' - 'A'));
		if (a != static_cast<unsigned char>(lit[i]))
			return false;
	}
	return true;
}

inline int64_t
ParseStringToTargetInt(const char *data, uint32_t len, LogicalTypeId dst_id)
{
	if (data == nullptr)
		data = "";
	size_t b = 0;
	size_t e = len;
	while (b < e && std::isspace(static_cast<unsigned char>(data[b])))
		++b;
	while (e > b && std::isspace(static_cast<unsigned char>(data[e - 1])))
		--e;
	const std::string raw(data, len);
	const char *const type_name = IntTargetTypeName(dst_id);
	if (b == e)
	{
		if (dst_id == LogicalTypeId::BOOLEAN)
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								"invalid input syntax for type boolean: \"" + raw + "\"");
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
							std::string("invalid input syntax for type ") + type_name +
								": \"" + raw + "\"");
	}

	if (dst_id == LogicalTypeId::BOOLEAN)
	{
		const size_t n = e - b;
		const char *p = data + b;
		if (IsPrefixIgnoreCaseAscii(p, n, "true", 1) ||
			IsPrefixIgnoreCaseAscii(p, n, "yes", 1) ||
			EqualsIgnoreCaseAscii(p, n, "on") ||
			(n == 1 && p[0] == '1'))
			return 1;
		if (IsPrefixIgnoreCaseAscii(p, n, "false", 1) ||
			IsPrefixIgnoreCaseAscii(p, n, "no", 1) ||
			IsPrefixIgnoreCaseAscii(p, n, "off", 2) ||
			(n == 1 && p[0] == '0'))
			return 0;
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
							"invalid input syntax for type boolean: \"" + std::string(p, n) + "\"");
	}

	if (dst_id == LogicalTypeId::UINTEGER)
	{
		/* Mirror PostgreSQL uint32in_subr() (oidin): base-0 strtoull with full
		 * trailing-junk check and 32-bit signed/unsigned range validation. */
		const std::string trimmed(data + b, e - b);
		errno = 0;
		char *endptr = nullptr;
		const unsigned long long cvt = std::strtoull(trimmed.c_str(), &endptr, 0);
		if ((errno != 0 && errno != ERANGE) || endptr == trimmed.c_str())
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								std::string("invalid input syntax for type ") + type_name +
									": \"" + raw + "\"");
		if (errno == ERANGE)
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
								"value \"" + raw + "\" is out of range for type " + type_name);
		if (endptr != trimmed.c_str() + trimmed.size())
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								std::string("invalid input syntax for type ") + type_name +
									": \"" + raw + "\"");
		const uint32_t uval = static_cast<uint32_t>(cvt);
		const unsigned long long unsigned_ext = static_cast<unsigned long long>(uval);
		const unsigned long long signed_ext =
			static_cast<unsigned long long>(static_cast<long long>(static_cast<int32_t>(uval)));
		if (cvt != unsigned_ext && cvt != signed_ext)
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
								"value \"" + raw + "\" is out of range for type " + type_name);
		return static_cast<int64_t>(uval);
	}

	bool neg = false;
	if (data[b] == '-')
	{
		neg = true;
		++b;
	}
	else if (data[b] == '+')
	{
		++b;
	}
	if (b == e)
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
							std::string("invalid input syntax for type ") + type_name +
								": \"" + raw + "\"");

	uint64_t base = 10;
	bool allow_leading_underscore = false;
	if (b + 1 < e && data[b] == '0')
	{
		const char prefix = data[b + 1];
		if (prefix == 'x' || prefix == 'X')
		{
			base = 16;
			allow_leading_underscore = true;
			b += 2;
		}
		else if (prefix == 'o' || prefix == 'O')
		{
			base = 8;
			allow_leading_underscore = true;
			b += 2;
		}
		else if (prefix == 'b' || prefix == 'B')
		{
			base = 2;
			allow_leading_underscore = true;
			b += 2;
		}
	}

	auto decode_digit = [&](unsigned char ch, uint64_t &digit) noexcept -> bool {
		if (base == 16)
		{
			if (ch >= '0' && ch <= '9') { digit = static_cast<uint64_t>(ch - '0'); return true; }
			if (ch >= 'a' && ch <= 'f') { digit = static_cast<uint64_t>(10 + (ch - 'a')); return true; }
			if (ch >= 'A' && ch <= 'F') { digit = static_cast<uint64_t>(10 + (ch - 'A')); return true; }
			return false;
		}
		if (base == 8)
		{
			if (ch >= '0' && ch <= '7') { digit = static_cast<uint64_t>(ch - '0'); return true; }
			return false;
		}
		if (base == 2)
		{
			if (ch == '0' || ch == '1') { digit = static_cast<uint64_t>(ch - '0'); return true; }
			return false;
		}
		if (ch >= '0' && ch <= '9') { digit = static_cast<uint64_t>(ch - '0'); return true; }
		return false;
	};

	uint64_t limit = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
	if (dst_id == LogicalTypeId::TINYINT)
		limit = neg ? 128ULL : 127ULL;
	else if (dst_id == LogicalTypeId::SMALLINT)
		limit = neg ? 32768ULL : 32767ULL;
	else if (dst_id == LogicalTypeId::INTEGER)
		limit = neg ? 2147483648ULL : 2147483647ULL;
	else
		limit = neg ? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
					: static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

	uint64_t mag = 0;
	bool saw_digit = false;
	bool prev_underscore_allowed = allow_leading_underscore;
	for (size_t i = b; i < e; ++i)
	{
		unsigned char ch = static_cast<unsigned char>(data[i]);
		if (ch == '_')
		{
			uint64_t next_digit = 0;
			if (!prev_underscore_allowed || (i + 1 >= e) ||
				!decode_digit(static_cast<unsigned char>(data[i + 1]), next_digit))
			{
				throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
									std::string("invalid input syntax for type ") + type_name +
										": \"" + raw + "\"");
			}
			prev_underscore_allowed = false;
			continue;
		}
		uint64_t digit = 0;
		if (!decode_digit(ch, digit))
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								std::string("invalid input syntax for type ") + type_name +
									": \"" + raw + "\"");
		saw_digit = true;
		prev_underscore_allowed = true;
		if (mag > (limit - digit) / base)
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
								"value \"" + raw + "\" is out of range for type " + type_name);
		mag = mag * base + digit;
	}
	if (!saw_digit)
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
							std::string("invalid input syntax for type ") + type_name +
								": \"" + raw + "\"");
	const int64_t parsed = neg
		? ((mag == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
			   ? std::numeric_limits<int64_t>::min()
			   : -static_cast<int64_t>(mag))
		: static_cast<int64_t>(mag);
	return NarrowOrConvertInt(parsed, LogicalTypeId::BIGINT, dst_id);
}

void
CastStrToIntFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
	{
		if (in.is_const_null)
		{
			EmitIntConstOperand(arena, step.out, 0, true);
			return;
		}
		const char *ptr = batch.GetStringPtr(in.const_val);
		EmitIntConstOperand(
			arena, step.out, ParseStringToTargetInt(ptr, in.const_val.len, step.out.type.id), false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	IntSlotWriter writer;
	writer.Init(arena, step.out);
	const EvalStringRef *ip = in.data;
	const EvalValidityMask *in_v = in.validity;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const EvalStringRef ref = in.is_const ? in.const_val : ip[row];
		const char *ptr = batch.GetStringPtr(ref);
		writer.Write(row, ParseStringToTargetInt(ptr, ref.len, step.out.type.id));
		out_v->set_valid(row);
	});
}

void
CastStrToDecFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);
	const int8_t to_scale = step.out.type.scale;
	const uint8_t typmod_prec = step.bind_data.AsNumericTypmodPrecision();
	const bool check_prec = (typmod_prec >= 1 && typmod_prec <= 38);
	const NumericWideInt prec_limit = check_prec ? Pow10WideInt(typmod_prec) : WideIntFromInt64(0);
	const PhysicalType out_bank = step.out.BankType();
	const bool out_is_128 = (out_bank == PhysicalType::INT128);

	auto parse_dec = [&](const char *ptr, uint32_t len) -> NumericWideInt {
		if (ptr == nullptr)
			ptr = "";
		/* PostgreSQL numeric_in reads NaN / Infinity (also "inf") in any case. */
		DecimalSpecial kind = DecimalSpecial::kNone;
		if (ParseDecimalSpecial(std::string(ptr, len), kind))
		{
			const NumericWideInt sp = DecimalSpecialValue(kind);
			CheckDecimalTypmodPrecision(sp, check_prec, prec_limit);
			return sp;
		}
		int8_t out_scale = 0;
		int64_t i64 = 0;
		NumericWideInt w = WideIntFromInt64(0);
		bool is_wide = false;
		bool overflow = false;
		if (!ParseDecimalStringScaled(std::string(ptr, len), to_scale, false,
									  out_scale, i64, w, is_wide, &overflow))
		{
			if (overflow)
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
									"value overflows numeric format");
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								"invalid input syntax for type numeric: \"" +
									std::string(ptr, len) + "\"");
		}
		const NumericWideInt result = is_wide ? w : WideIntFromInt64(i64);
		CheckDecimalFitsBank128(result);
		CheckDecimalTypmodPrecision(result, check_prec, prec_limit);
		return result;
	};

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetNullConstant(step.out.slot, out_bank);
			return;
		}
		const NumericWideInt w = parse_dec(batch.GetStringPtr(in.const_val), in.const_val.len);
		if (YAAP_UNLIKELY(IsDecimalSpecial(w)))
			NoteDecimalSpecialProduced(ctx);
		WriteDecResultChecked(arena, step.out, w, true);
		return;
	}

	arena.ClearConstant(step.out.slot);
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalStringRef *ip = in.data;
	const EvalValidityMask *in_v = in.validity;
	NumericWideInt *wdst = out_is_128 ? arena.EnsureInt128Slot(step.out.slot) : nullptr;
	int64_t *idst = out_is_128 ? nullptr : arena.EnsureInt64Slot(step.out.slot);
	bool saw_special = false;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const EvalStringRef ref = in.is_const ? in.const_val : ip[row];
		const NumericWideInt w = parse_dec(batch.GetStringPtr(ref), ref.len);
		if (out_is_128)
		{
			wdst[row] = w;
		}
		else if (YAAP_UNLIKELY(IsDecimalSpecial(w)))
		{
			/* The 64-bit bank has its own codes for -Infinity / Infinity / NaN. */
			idst[row] = DecimalNarrowTo64(w);
		}
		else
		{
			if (YAAP_UNLIKELY(!DecimalFitsBank64(w)))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric overflow for 64-bit decimal");
			idst[row] = static_cast<int64_t>(WideIntLow64(w));
		}
		saw_special |= IsDecimalSpecial(w);
		out_v->set_valid(row);
	});
	arena.SetDecimalMayHaveSpecial(step.out.slot, saw_special);
	if (saw_special)
		NoteDecimalSpecialProduced(ctx);
}

inline double
MakeDoubleFromBits(uint64_t bits) noexcept
{
	double d = 0.0;
	std::memcpy(&d, &bits, sizeof(d));
	return d;
}

inline double
ParseStringToFloat(const char *data, uint32_t len, bool to_real)
{
	if (data == nullptr)
		data = "";
	size_t b = 0;
	size_t e = len;
	while (b < e && std::isspace(static_cast<unsigned char>(data[b])))
		++b;
	while (e > b && std::isspace(static_cast<unsigned char>(data[e - 1])))
		--e;
	if (b == e)
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION, "invalid input syntax for float");

	const size_t n = e - b;
	const char *p = data + b;
	if (EqualsIgnoreCaseAscii(p, n, "nan") ||
		EqualsIgnoreCaseAscii(p, n, "+nan") ||
		EqualsIgnoreCaseAscii(p, n, "-nan"))
		return MakeDoubleFromBits(0x7FF8000000000000ULL);
	if (EqualsIgnoreCaseAscii(p, n, "inf") || EqualsIgnoreCaseAscii(p, n, "+inf") ||
		EqualsIgnoreCaseAscii(p, n, "infinity") || EqualsIgnoreCaseAscii(p, n, "+infinity"))
		return MakeDoubleFromBits(0x7FF0000000000000ULL);
	if (EqualsIgnoreCaseAscii(p, n, "-inf") || EqualsIgnoreCaseAscii(p, n, "-infinity"))
		return MakeDoubleFromBits(0xFFF0000000000000ULL);

	std::string tmp(p, n);
	errno = 0;
	char *endptr = nullptr;
	if (to_real)
	{
		const float val = std::strtof(tmp.c_str(), &endptr);
		if (endptr == tmp.c_str() || *endptr != '\0')
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								"invalid input syntax for type real: \"" + tmp + "\"");
		if (errno == ERANGE && (val == 0.0f || std::isinf(val)))
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
								"\"" + tmp + "\" is out of range for type real");
		return std::isnan(val) ? MakeDoubleFromBits(0x7FF8000000000000ULL)
							   : static_cast<double>(val);
	}
	const double val = std::strtod(tmp.c_str(), &endptr);
	if (endptr == tmp.c_str() || *endptr != '\0')
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
							"invalid input syntax for type double precision: \"" + tmp + "\"");
	if (errno == ERANGE && (val == 0.0 || std::isinf(val)))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
							"\"" + tmp + "\" is out of range for type double precision");
	return std::isnan(val) ? MakeDoubleFromBits(0x7FF8000000000000ULL) : val;
}

void
CastStrToFloatFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);
	const bool to_real = (step.out.type.id == LogicalTypeId::REAL);
	const bool out_f32 = (step.out.BankType() == PhysicalType::FLOAT32);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetNullConstant(step.out.slot, step.out.BankType());
			return;
		}
		const double v = ParseStringToFloat(batch.GetStringPtr(in.const_val), in.const_val.len, to_real);
		if (out_f32)
			arena.SetFloat32Constant(step.out.slot, static_cast<float>(v), false);
		else
			arena.SetDoubleConstant(step.out.slot, v, false);
		return;
	}

	auto exec_out = [&](auto out) {
		using OutT = std::decay_t<decltype(*out.data)>;
		const EvalStringRef *ip = in.data;
		const EvalValidityMask *in_v = in.validity;
		OutT *op_ptr = out.data;
		EvalValidityMask *ov = out.validity;

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in.is_const_null || (in.has_nulls && in_v->row_is_null(row)))
			{
				ov->set_null(row);
				return;
			}
			const EvalStringRef ref = in.is_const ? in.const_val : ip[row];
			op_ptr[row] = static_cast<OutT>(ParseStringToFloat(batch.GetStringPtr(ref), ref.len, to_real));
			ov->set_valid(row);
		});
	};

	if (out_f32)
		exec_out(PrepareOutputView<float>(arena, step.out));
	else
		exec_out(PrepareOutputView<double>(arena, step.out));
}

void
CastBpcharTrimFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const char *ptr = batch.GetStringPtr(in.const_val);
		const uint32_t tlen = TrimTrailingSpacesLen(ptr, in.const_val.len);
		arena.SetStringConstant(step.out.slot, ptr, tlen, false);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	const EvalStringRef *ip = in.data;
	const EvalValidityMask *in_v = in.validity;
	EvalStringRef *op_ptr = out.data;
	EvalValidityMask *ov = out.validity;
	FlatStringWriter writer(arena, step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_v->row_is_null(row)))
		{
			ov->set_null(row);
			return;
		}
		const EvalStringRef ref = in.is_const ? in.const_val : ip[row];
		const char *ptr = EvalStringDataPtr(ref, writer.ArenaBase());
		const uint32_t tlen = TrimTrailingSpacesLen(ptr, ref.len);
		op_ptr[row] = writer.Store(ptr, tlen);
		ov->set_valid(row);
	});
}

void
CastReinterpretFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const PhysicalType in_bank = in_op.BankType();
	const PhysicalType out_bank = step.out.BankType();
	const bool in_const = arena.IsConstant(in_op.slot);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (in_bank == out_bank)
		{
			arena.CopyConstantSlot(step.out.slot, in_op.slot);
			return;
		}
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetNullConstant(step.out.slot, out_bank);
			return;
		}
		switch (out_bank)
		{
			case PhysicalType::INT8:
			case PhysicalType::INT16:
			case PhysicalType::INT32:
			case PhysicalType::UINT32:
			case PhysicalType::INT64:
				EmitIntConstOperand(arena, step.out, ReadIntFromOperandRow(arena, in_op, 0), false);
				return;
			case PhysicalType::INT128:
				arena.SetInt128Constant(step.out.slot, ReadWideFromOperand(arena, in_op, 0), false);
				return;
			case PhysicalType::FLOAT32:
			{
				const float v = (in_bank == PhysicalType::FLOAT64)
					? static_cast<float>(arena.ConstantDouble(in_op.slot))
					: arena.ConstantFloat32(in_op.slot);
				arena.SetFloat32Constant(step.out.slot, v, false);
				return;
			}
			case PhysicalType::FLOAT64:
			{
				const double v = (in_bank == PhysicalType::FLOAT32)
					? static_cast<double>(arena.ConstantFloat32(in_op.slot))
					: arena.ConstantDouble(in_op.slot);
				arena.SetDoubleConstant(step.out.slot, v, false);
				return;
			}
			case PhysicalType::STRING:
				break;
			default:
				break;
		}
	}

	arena.ClearConstant(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);

	switch (out_bank)
	{
		case PhysicalType::INT8:
		case PhysicalType::INT16:
		case PhysicalType::INT32:
		case PhysicalType::UINT32:
		case PhysicalType::INT64:
		{
			IntSlotWriter writer;
			writer.Init(arena, step.out);
			const int64_t ic = (in_const && !ic_null) ? ReadIntFromOperandRow(arena, in_op, 0) : 0;
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (ic_null || (in_has && in_v->row_is_null(row)))
				{
					out_v->set_null(row);
					return;
				}
				writer.Write(row, in_const ? ic : ReadIntFromOperandRow(arena, in_op, row));
				out_v->set_valid(row);
			});
			if (step.out.type.id == LogicalTypeId::DECIMAL)
				arena.SetDecimalMayHaveSpecial(step.out.slot, arena.DecimalMayHaveSpecial(in_op.slot));
			return;
		}
		case PhysicalType::INT128:
		{
			NumericWideInt *op128 = arena.EnsureInt128Slot(step.out.slot);
			const NumericWideInt *ip128 = (!in_const && in_bank == PhysicalType::INT128)
				? arena.TryInt128Slot(in_op.slot) : nullptr;
			const NumericWideInt ic128 = (in_const && !ic_null)
				? ReadWideFromOperand(arena, in_op, 0) : WideIntFromInt64(0);
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (ic_null || (in_has && in_v->row_is_null(row)))
				{
					out_v->set_null(row);
					return;
				}
				op128[row] = in_const ? ic128 : (ip128 != nullptr ? ip128[row] : ReadWideFromOperand(arena, in_op, row));
				out_v->set_valid(row);
			});
			if (step.out.type.id == LogicalTypeId::DECIMAL)
				arena.SetDecimalMayHaveSpecial(step.out.slot, arena.DecimalMayHaveSpecial(in_op.slot));
			return;
		}
		case PhysicalType::FLOAT32:
		{
			float *op_f32 = arena.EnsureFloat32Slot(step.out.slot);
			const float *ip_f32 = (!in_const && in_bank == PhysicalType::FLOAT32)
				? arena.EnsureFloat32Slot(in_op.slot) : nullptr;
			const double *ip_f64 = (!in_const && in_bank == PhysicalType::FLOAT64)
				? arena.EnsureDoubleSlot(in_op.slot) : nullptr;
			const float ic_f32 = (in_const && !ic_null)
				? (in_bank == PhysicalType::FLOAT64 ? static_cast<float>(arena.ConstantDouble(in_op.slot))
													: arena.ConstantFloat32(in_op.slot))
				: 0.0f;
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (ic_null || (in_has && in_v->row_is_null(row)))
				{
					out_v->set_null(row);
					return;
				}
				op_f32[row] = in_const ? ic_f32 : (ip_f32 != nullptr ? ip_f32[row] : static_cast<float>(ip_f64[row]));
				out_v->set_valid(row);
			});
			return;
		}
		case PhysicalType::FLOAT64:
		{
			double *op_dbl = arena.EnsureDoubleSlot(step.out.slot);
			const double *ip_dbl = (!in_const && in_bank == PhysicalType::FLOAT64)
				? arena.EnsureDoubleSlot(in_op.slot) : nullptr;
			const float *ip_f32 = (!in_const && in_bank == PhysicalType::FLOAT32)
				? arena.EnsureFloat32Slot(in_op.slot) : nullptr;
			const double ic_dbl = (in_const && !ic_null)
				? (in_bank == PhysicalType::FLOAT32 ? static_cast<double>(arena.ConstantFloat32(in_op.slot))
													: arena.ConstantDouble(in_op.slot))
				: 0.0;
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (ic_null || (in_has && in_v->row_is_null(row)))
				{
					out_v->set_null(row);
					return;
				}
				op_dbl[row] = in_const ? ic_dbl : (ip_dbl != nullptr ? ip_dbl[row] : static_cast<double>(ip_f32[row]));
				out_v->set_valid(row);
			});
			return;
		}
		case PhysicalType::STRING:
		default:
		{
			EvalStringRef *op_str = arena.EnsureStringSlot(step.out.slot);
			const EvalStringRef *ip_str = !in_const ? arena.ReadFlatTypedSlot<EvalStringRef>(in_op.slot, batch.physical_count) : nullptr;
			const EvalStringRef ic_str = (in_const && !ic_null) ? arena.ConstantString(in_op.slot) : EvalStringRef{};
			FlatStringWriter writer(arena, step.out.slot);
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (ic_null || (in_has && in_v->row_is_null(row)))
				{
					out_v->set_null(row);
					return;
				}
				const EvalStringRef ref = in_const ? ic_str : ip_str[row];
				const char *ptr = EvalStringDataPtr(ref, writer.ArenaBase());
				op_str[row] = writer.Store(ptr, ref.len);
				out_v->set_valid(row);
			});
			return;
		}
	}
}

}  // namespace

void
RegisterCastKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kPureThrow{
		true, true, true, false, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};
	static constexpr FunctionProperties kPureNoThrow{
		true, true, false, true, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};

	detail::RegisterCastIntKernels(reg);
	detail::RegisterCastFloatKernels(reg);
	detail::RegisterCastDecimalKernels(reg);

	reg.RegisterKernel(NativeKernelId::kCastIntToStr, "cast.int_to_str", CastIntToStrFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastDecToStr, "cast.dec_to_str", CastDecToStrFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastFloatToStr, "cast.float_to_str", CastFloatToStrFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastBoolToStr, "cast.bool_to_str", CastBoolToStrFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastDateToTimestamp, "cast.date_to_timestamp", CastDateToTimestampFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastTimestampToDate, "cast.timestamp_to_date", CastTimestampToDateFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastStrToInt, "cast.str_to_int", CastStrToIntFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastStrToDec, "cast.str_to_dec", CastStrToDecFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastStrToFloat, "cast.str_to_float", CastStrToFloatFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastBpcharTrim, "cast.bpchar_trim", CastBpcharTrimFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastReinterpret, "cast.reinterpret", CastReinterpretFn, kPureNoThrow);
}

}  // namespace yaap::core::kernels
