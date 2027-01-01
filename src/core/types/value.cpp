#include "types/value.hpp"
#include "types/varnumeric_compare.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>

namespace yaap::core {

namespace {

inline void
HashCombineU64(uint64_t &h, uint64_t v) noexcept
{
	h ^= v;
	h *= 1099511628211ULL;
}

inline void
HashBytes(uint64_t &h, const std::string &s) noexcept
{
	HashCombineU64(h, static_cast<uint64_t>(s.size()));
	for (unsigned char c : s)
		HashCombineU64(h, static_cast<uint64_t>(c));
}

inline uint64_t
NormalizeDoubleBits(double d) noexcept
{
	if (std::isnan(d))
		return 0x7FF8000000000000ULL;
	/* Preserve the IEEE-754 sign bit of -0.0 vs +0.0: Value::Equals/Hash drive
	 * constant structural identity and CSE, and functions like atan2, 1/x, and
	 * float::text distinguish signed zeros. */
	uint64_t bits = 0;
	std::memcpy(&bits, &d, sizeof(bits));
	return bits;
}

}  // namespace

Value
Value::Null(LogicalType type)
{
	Value v;
	v.type_ = type;
	v.is_null_ = true;
	v.text_ = "NULL";
	return v;
}

Value
Value::Boolean(bool b, std::string text)
{
	Value v;
	v.type_ = LogicalType::Boolean();
	v.is_null_ = false;
	v.SetInt64(b ? 1 : 0);
	v.text_ = text.empty() ? (b ? "t" : "f") : std::move(text);
	return v;
}

Value
Value::Tinyint(int8_t val, std::string text)
{
	Value v;
	v.type_ = LogicalType::Tinyint();
	v.is_null_ = false;
	v.SetInt64(static_cast<int64_t>(val));
	v.text_ = text.empty() ? std::to_string(static_cast<int>(val)) : std::move(text);
	return v;
}

Value
Value::SingleByteChar(uint8_t val, std::string text)
{
	Value v;
	v.type_ = LogicalType::SingleByteChar();
	v.is_null_ = false;
	v.SetInt64(static_cast<int64_t>(val));
	if (!text.empty())
		v.text_ = std::move(text);
	else if (val == 0)
		v.text_.clear();
	else
		v.text_.assign(1, static_cast<char>(val));
	return v;
}

Value
Value::Smallint(int16_t val, std::string text)
{
	Value v;
	v.type_ = LogicalType::Smallint();
	v.is_null_ = false;
	v.SetInt64(static_cast<int64_t>(val));
	v.text_ = text.empty() ? std::to_string(val) : std::move(text);
	return v;
}

Value
Value::Integer(int32_t val, std::string text)
{
	Value v;
	v.type_ = LogicalType::Integer();
	v.is_null_ = false;
	v.SetInt64(static_cast<int64_t>(val));
	v.text_ = text.empty() ? std::to_string(val) : std::move(text);
	return v;
}

Value
Value::Bigint(int64_t val, std::string text)
{
	Value v;
	v.type_ = LogicalType::Bigint();
	v.is_null_ = false;
	v.SetInt64(val);
	v.text_ = text.empty() ? std::to_string(val) : std::move(text);
	return v;
}

Value
Value::UInteger(uint32_t val, std::string text)
{
	Value v;
	v.type_ = LogicalType::UInteger();
	v.is_null_ = false;
	v.SetInt64(static_cast<int64_t>(val));
	v.text_ = text.empty() ? std::to_string(val) : std::move(text);
	return v;
}

Value
Value::Hugeint(NumericWideInt val, std::string text)
{
	Value v;
	v.type_ = LogicalType::Hugeint();
	v.is_null_ = false;
	v.SetInt128(val);
	v.text_ = text.empty() ? FormatWideIntDecimal(val, 0) : std::move(text);
	return v;
}

Value
Value::Decimal(int64_t scaled, uint8_t precision, int8_t scale, std::string text)
{
	Value v;
	v.type_ = LogicalType::Decimal(precision, scale);
	v.is_null_ = false;
	v.SetInt64(scaled);
	/* DecimalWiden keeps the meaning of the 64-bit codes of -Infinity / Infinity / NaN. */
	v.text_ = text.empty() ? FormatWideIntDecimal(DecimalWiden(scaled), scale) : std::move(text);
	return v;
}

Value
Value::DecimalWide(NumericWideInt scaled, uint8_t precision, int8_t scale, std::string text)
{
	Value v;
	v.type_ = LogicalType::Decimal(precision, scale);
	v.is_null_ = false;
	v.SetInt128(scaled);
	v.text_ = text.empty() ? FormatWideIntDecimal(scaled, scale) : std::move(text);
	return v;
}

Value
Value::Float(float val, std::string text)
{
	Value v;
	v.type_ = LogicalType::Real();
	v.is_null_ = false;
	v.SetFloat64(static_cast<double>(val));
	if (text.empty())
	{
		std::ostringstream ss;
		ss << val;
		v.text_ = ss.str();
	}
	else
	{
		v.text_ = std::move(text);
	}
	return v;
}

Value
Value::Double(double val, std::string text)
{
	Value v;
	v.type_ = LogicalType::Double();
	v.is_null_ = false;
	v.SetFloat64(val);
	if (text.empty())
	{
		std::ostringstream ss;
		ss << val;
		v.text_ = ss.str();
	}
	else
	{
		v.text_ = std::move(text);
	}
	return v;
}

Value
Value::Date(int32_t days, std::string text)
{
	Value v;
	v.type_ = LogicalType::Date();
	v.is_null_ = false;
	v.SetInt64(static_cast<int64_t>(days));
	v.text_ = text.empty() ? std::to_string(days) : std::move(text);
	return v;
}

Value
Value::Time(int64_t us, std::string text)
{
	Value v;
	v.type_ = LogicalType::Time();
	v.is_null_ = false;
	v.SetInt64(us);
	v.text_ = text.empty() ? std::to_string(us) : std::move(text);
	return v;
}

Value
Value::Timestamp(int64_t us, std::string text)
{
	Value v;
	v.type_ = LogicalType::Timestamp();
	v.is_null_ = false;
	v.SetInt64(us);
	v.text_ = text.empty() ? std::to_string(us) : std::move(text);
	return v;
}

Value
Value::Timestamptz(int64_t us, std::string text)
{
	Value v;
	v.type_ = LogicalType::Timestamptz();
	v.is_null_ = false;
	v.SetInt64(us);
	v.text_ = text.empty() ? std::to_string(us) : std::move(text);
	return v;
}

Value
Value::Varchar(std::string bytes, LogicalType type)
{
	Value v;
	v.type_ = type;
	v.is_null_ = false;
	v.text_ = bytes;
	v.SetRawBytes(std::move(bytes));
	return v;
}

Value
Value::Varbinary(std::string bytes)
{
	Value v;
	v.type_ = LogicalType::Varbinary();
	v.is_null_ = false;
	v.text_ = bytes;
	v.SetRawBytes(std::move(bytes));
	return v;
}

Value
Value::FixedBytes(std::string bytes, LogicalType type)
{
	Value v;
	v.type_ = type;
	v.is_null_ = false;
	v.text_ = bytes;
	v.SetRawBytes(std::move(bytes));
	return v;
}

Value
Value::FromText(LogicalType type, std::string text, bool is_null)
{
	Value v;
	v.type_ = type;
	v.is_null_ = is_null;
	v.text_ = std::move(text);
	if (is_null || !type.IsValid())
		return v;

	auto trim_bounds = [](const std::string &s, size_t &b, size_t &e) noexcept {
		b = 0;
		e = s.size();
		while (b < e && std::isspace(static_cast<unsigned char>(s[b])))
			++b;
		while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])))
			--e;
	};
	auto eq_icase = [](const char *p, size_t n, const char *lit) noexcept {
		size_t i = 0;
		for (; i < n && lit[i] != '\0'; ++i)
		{
			if (std::tolower(static_cast<unsigned char>(p[i])) !=
				std::tolower(static_cast<unsigned char>(lit[i])))
				return false;
		}
		return i == n && lit[i] == '\0';
	};

	size_t b = 0;
	size_t e = 0;
	trim_bounds(v.text_, b, e);
	if (b == e)
		return v;
	const char *p = v.text_.data() + b;
	const size_t n = e - b;

	switch (type.id)
	{
		case LogicalTypeId::BOOLEAN:
		{
			if (eq_icase(p, n, "true") || eq_icase(p, n, "t") || (n == 1 && p[0] == '1'))
				v.SetInt64(1);
			else if (eq_icase(p, n, "false") || eq_icase(p, n, "f") || (n == 1 && p[0] == '0'))
				v.SetInt64(0);
			break;
		}
		case LogicalTypeId::TINYINT:
		case LogicalTypeId::SMALLINT:
		case LogicalTypeId::INTEGER:
		case LogicalTypeId::BIGINT:
		{
			const std::string sub(p, n);
			char *end = nullptr;
			errno = 0;
			const long long parsed = std::strtoll(sub.c_str(), &end, 10);
			if (errno == 0 && end != sub.c_str() && end != nullptr && *end == '\0')
			{
				bool in_range = true;
				if (type.id == LogicalTypeId::TINYINT)
					in_range = (parsed >= std::numeric_limits<int8_t>::min() &&
								parsed <= std::numeric_limits<int8_t>::max());
				else if (type.id == LogicalTypeId::SMALLINT)
					in_range = (parsed >= std::numeric_limits<int16_t>::min() &&
								parsed <= std::numeric_limits<int16_t>::max());
				else if (type.id == LogicalTypeId::INTEGER)
					in_range = (parsed >= std::numeric_limits<int32_t>::min() &&
								parsed <= std::numeric_limits<int32_t>::max());
				if (in_range)
					v.SetInt64(static_cast<int64_t>(parsed));
			}
			break;
		}
		case LogicalTypeId::UINTEGER:
		{
			if (p[0] != '-')
			{
				const std::string sub(p, n);
				char *end = nullptr;
				errno = 0;
				const unsigned long parsed = std::strtoul(sub.c_str(), &end, 10);
				if (errno == 0 && end != sub.c_str() && end != nullptr && *end == '\0' &&
					parsed <= std::numeric_limits<uint32_t>::max())
				{
					v.SetInt64(static_cast<int64_t>(static_cast<uint32_t>(parsed)));
				}
			}
			break;
		}
		case LogicalTypeId::REAL:
		case LogicalTypeId::DOUBLE:
		{
			double d = 0.0;
			bool ok = false;
			if (eq_icase(p, n, "nan") || eq_icase(p, n, "+nan") || eq_icase(p, n, "-nan"))
			{
				d = std::numeric_limits<double>::quiet_NaN();
				ok = true;
			}
			else if (eq_icase(p, n, "inf") || eq_icase(p, n, "+inf") ||
					 eq_icase(p, n, "infinity") || eq_icase(p, n, "+infinity"))
			{
				d = std::numeric_limits<double>::infinity();
				ok = true;
			}
			else if (eq_icase(p, n, "-inf") || eq_icase(p, n, "-infinity"))
			{
				d = -std::numeric_limits<double>::infinity();
				ok = true;
			}
			else
			{
				const std::string sub(p, n);
				char *end = nullptr;
				errno = 0;
				const double parsed = std::strtod(sub.c_str(), &end);
				if (errno == 0 && end != sub.c_str() && end != nullptr && *end == '\0')
				{
					d = parsed;
					ok = true;
				}
			}
			if (ok)
			{
				v.SetFloat64(type.id == LogicalTypeId::REAL
								 ? static_cast<double>(static_cast<float>(d))
								 : d);
			}
			break;
		}
		default:
			break;
	}
	return v;
}

Value
Value::Zero(LogicalType type)
{
	Value v;
	v.type_ = type;
	v.is_null_ = false;
	v.text_ = "0";
	const PhysicalType phys = type.StoragePhysicalType();
	if (phys == PhysicalType::INT128)
		v.SetInt128(WideIntFromInt64(0));
	else if (phys == PhysicalType::FLOAT32 || phys == PhysicalType::FLOAT64)
		v.SetFloat64(0.0);
	else
		v.SetInt64(0);
	return v;
}

bool
Value::Equals(const Value &other) const noexcept
{
	if (!type_.ExactEquals(other.type_) || is_null_ != other.is_null_)
		return false;
	if (is_null_)
		return true;
	if (type_.id == LogicalTypeId::DECIMAL &&
		(has_i128_ || has_i64_) && (other.has_i128_ || other.has_i64_))
	{
		const NumericWideInt lhs_w = has_i128_ ? i128_ : WideIntFromInt64(i64_);
		const NumericWideInt rhs_w = other.has_i128_ ? other.i128_ : WideIntFromInt64(other.i64_);
		return lhs_w == rhs_w;
	}
	if (has_i128_ != other.has_i128_ || has_i64_ != other.has_i64_ ||
		has_f64_ != other.has_f64_ || has_raw_bytes_ != other.has_raw_bytes_)
		return false;
	if (has_i128_ && i128_ != other.i128_)
		return false;
	if (has_i64_ && i64_ != other.i64_)
		return false;
	if (has_f64_ && NormalizeDoubleBits(f64_) != NormalizeDoubleBits(other.f64_))
		return false;
	if (has_raw_bytes_)
	{
		if (type_.id == LogicalTypeId::VARNUMERIC)
		{
			return CompareVarNumericBytes(
				raw_bytes_.data(), static_cast<uint32_t>(raw_bytes_.size()),
				other.raw_bytes_.data(), static_cast<uint32_t>(other.raw_bytes_.size())) == 0;
		}
		if (raw_bytes_ != other.raw_bytes_)
			return false;
	}
	if (!has_i128_ && !has_i64_ && !has_f64_ && !has_raw_bytes_)
		return text_ == other.text_;
	return true;
}

uint64_t
Value::Hash() const noexcept
{
	uint64_t h = 14695981039346656037ULL;
	HashCombineU64(h, static_cast<uint64_t>(type_.id));
	HashCombineU64(h, static_cast<uint64_t>(type_.physical_type));
	HashCombineU64(h, static_cast<uint64_t>(type_.precision));
	HashCombineU64(h, static_cast<uint64_t>(static_cast<uint8_t>(type_.scale)));
	HashCombineU64(h, static_cast<uint64_t>(type_.fixed_byte_len));
	HashCombineU64(h, static_cast<uint64_t>(type_.flags));
	HashCombineU64(h, static_cast<uint64_t>(type_.capabilities));
	HashCombineU64(h, static_cast<uint64_t>(type_.collation_tag));
	HashCombineU64(h, static_cast<uint64_t>(type_.ext_handle));
	HashCombineU64(h, static_cast<uint64_t>(is_null_ ? 1 : 0));
	if (is_null_)
		return h;
	if (type_.id == LogicalTypeId::DECIMAL && (has_i128_ || has_i64_))
	{
		const NumericWideInt w = has_i128_ ? i128_ : WideIntFromInt64(i64_);
		HashCombineU64(h, 0xDEC128U);
		HashCombineU64(h, WideIntLow64(w));
		HashCombineU64(h, static_cast<uint64_t>(WideIntHigh64(w)));
		return h;
	}
	if (has_i128_)
	{
		HashCombineU64(h, 0x128U);
		HashCombineU64(h, WideIntLow64(i128_));
		HashCombineU64(h, static_cast<uint64_t>(WideIntHigh64(i128_)));
	}
	else if (has_i64_)
	{
		HashCombineU64(h, 0x64U);
		HashCombineU64(h, static_cast<uint64_t>(i64_));
	}
	else if (has_f64_)
	{
		HashCombineU64(h, 0xF64U);
		HashCombineU64(h, NormalizeDoubleBits(f64_));
	}
	else if (has_raw_bytes_ && type_.id == LogicalTypeId::VARNUMERIC)
	{
		HashCombineU64(h, 0xDEC0U);
		HashCombineU64(h, HashVarNumericBytes(raw_bytes_.data(), static_cast<uint32_t>(raw_bytes_.size())));
	}
	else if (has_raw_bytes_)
	{
		HashCombineU64(h, 0xB17EU);
		HashBytes(h, raw_bytes_);
	}
	else
	{
		HashCombineU64(h, 0x7E87U);
		HashBytes(h, text_);
	}
	return h;
}

std::string
Value::ToString() const
{
	if (is_null_)
		return "NULL";
	if (!text_.empty())
		return text_;
	if (has_i128_)
		return FormatWideIntDecimal(i128_, type_.id == LogicalTypeId::DECIMAL ? type_.scale : 0);
	if (has_i64_)
	{
		if (type_.id == LogicalTypeId::DECIMAL)
			return FormatWideIntDecimal(DecimalWiden(i64_), type_.scale);
		return std::to_string(i64_);
	}
	if (has_f64_)
	{
		std::ostringstream ss;
		ss << f64_;
		return ss.str();
	}
	if (has_raw_bytes_)
		return raw_bytes_;
	return "";
}

}  // namespace yaap::core
