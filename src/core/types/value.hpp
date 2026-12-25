#pragma once

#include "types/decimal.hpp"
#include "types/logical_type.hpp"

#include <cstdint>
#include <string>
#include <utility>

namespace yaap::core {

class Value {
public:
	Value() = default;

	static Value Null(LogicalType type = LogicalType::UntypedNull());
	static Value Boolean(bool v, std::string text = {});
	static Value Tinyint(int8_t v, std::string text = {});
	static Value SingleByteChar(uint8_t v, std::string text = {});
	static Value Smallint(int16_t v, std::string text = {});
	static Value Integer(int32_t v, std::string text = {});
	static Value Bigint(int64_t v, std::string text = {});
	static Value UInteger(uint32_t v, std::string text = {});
	static Value Hugeint(NumericWideInt v, std::string text = {});
	static Value Decimal(int64_t scaled, uint8_t precision, int8_t scale, std::string text = {});
	static Value DecimalWide(NumericWideInt scaled, uint8_t precision, int8_t scale, std::string text = {});
	static Value Float(float v, std::string text = {});
	static Value Double(double v, std::string text = {});
	static Value Date(int32_t days, std::string text = {});
	static Value Time(int64_t us, std::string text = {});
	static Value Timestamp(int64_t us, std::string text = {});
	static Value Timestamptz(int64_t us, std::string text = {});
	static Value Varchar(std::string bytes, LogicalType type = LogicalType::Varchar());
	static Value Varbinary(std::string bytes);
	static Value FixedBytes(std::string bytes, LogicalType type);
	static Value FromText(LogicalType type, std::string text, bool is_null = false);
	static Value Zero(LogicalType type);

	const LogicalType &type() const noexcept { return type_; }
	void SetType(LogicalType t) noexcept { type_ = t; }

	bool IsNull() const noexcept { return is_null_; }
	void SetNull(bool n) noexcept { is_null_ = n; }

	const std::string &Text() const noexcept { return text_; }
	void SetText(std::string t) { text_ = std::move(t); }

	bool HasInt64() const noexcept { return has_i64_; }
	int64_t GetInt64() const noexcept { return i64_; }
	void SetInt64(int64_t v) noexcept
	{
		has_i64_ = true;
		i64_ = v;
	}

	bool HasInt128() const noexcept { return has_i128_; }
	NumericWideInt GetInt128() const noexcept { return i128_; }
	void SetInt128(NumericWideInt v) noexcept
	{
		has_i128_ = true;
		i128_ = v;
	}

	bool HasFloat64() const noexcept { return has_f64_; }
	double GetFloat64() const noexcept { return f64_; }
	void SetFloat64(double v) noexcept
	{
		has_f64_ = true;
		f64_ = v;
	}

	bool HasRawBytes() const noexcept { return has_raw_bytes_; }
	const std::string &GetRawBytes() const noexcept { return raw_bytes_; }
	void SetRawBytes(std::string bytes)
	{
		has_raw_bytes_ = true;
		raw_bytes_ = std::move(bytes);
	}

	bool Equals(const Value &other) const noexcept;
	uint64_t Hash() const noexcept;
	std::string ToString() const;

	bool operator==(const Value &other) const noexcept { return Equals(other); }
	bool operator!=(const Value &other) const noexcept { return !Equals(other); }

private:
	LogicalType type_ = LogicalType::Invalid();
	bool is_null_ = true;
	bool has_i64_ = false;
	bool has_i128_ = false;
	bool has_f64_ = false;
	bool has_raw_bytes_ = false;
	int64_t i64_ = 0;
	NumericWideInt i128_ = 0;
	double f64_ = 0.0;
	std::string raw_bytes_;
	std::string text_;
};

}  // namespace yaap::core
