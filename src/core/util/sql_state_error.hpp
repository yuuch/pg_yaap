#pragma once

/*
 * core/util/sql_state_error.hpp
 *
 * Host-independent 5-character ANSI SQLSTATE bit-packing and C++ exception
 * class shared across Core, Executor, and Host adapter boundaries.
 *
 * Bit layout matches standard 5x6-bit SQLSTATE encoding (`(ch - '0') & 0x3F`
 * in 6-bit little-endian lanes), verified via `static_assert` at the host
 * adapter boundary.
 */

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <exception>

namespace yaap::core {

inline constexpr int
PackSqlStateChar(char ch) noexcept
{
	return static_cast<int>((ch - '0') & 0x3F);
}

inline constexpr int
MakeSqlState(char c1, char c2, char c3, char c4, char c5) noexcept
{
	return PackSqlStateChar(c1) +
		(PackSqlStateChar(c2) << 6) +
		(PackSqlStateChar(c3) << 12) +
		(PackSqlStateChar(c4) << 18) +
		(PackSqlStateChar(c5) << 24);
}

namespace sql_state {

inline constexpr int kInternalError              = MakeSqlState('X', 'X', '0', '0', '0');
inline constexpr int kDataCorrupted              = MakeSqlState('X', 'X', '0', '0', '1');
inline constexpr int kFeatureNotSupported        = MakeSqlState('0', 'A', '0', '0', '0');
inline constexpr int kCardinalityViolation       = MakeSqlState('2', '1', '0', '0', '0');
inline constexpr int kNumericValueOutOfRange     = MakeSqlState('2', '2', '0', '0', '3');
inline constexpr int kDivisionByZero             = MakeSqlState('2', '2', '0', '1', '2');
inline constexpr int kInvalidArgumentForNtile    = MakeSqlState('2', '2', '0', '1', '4');
inline constexpr int kInvalidArgumentForNthValue = MakeSqlState('2', '2', '0', '1', '6');
inline constexpr int kInvalidParameterValue      = MakeSqlState('2', '2', '0', '2', '3');
inline constexpr int kInvalidRowCountInLimit     = MakeSqlState('2', '2', '0', '1', 'W');
inline constexpr int kInvalidRowCountInOffset    = MakeSqlState('2', '2', '0', '1', 'X');
inline constexpr int kInvalidEscapeSequence      = MakeSqlState('2', '2', '0', '2', '5');
inline constexpr int kInvalidTextRepresentation  = MakeSqlState('2', '2', 'P', '0', '2');
inline constexpr int kDiskFull                   = MakeSqlState('5', '3', '1', '0', '0');
inline constexpr int kOutOfMemory                = MakeSqlState('5', '3', '2', '0', '0');
inline constexpr int kConfigurationLimitExceeded = MakeSqlState('5', '3', '4', '0', '0');
inline constexpr int kProgramLimitExceeded       = MakeSqlState('5', '4', '0', '0', '0');
inline constexpr int kQueryCanceled              = MakeSqlState('5', '7', '0', '1', '4');
inline constexpr int kIoError                    = MakeSqlState('5', '8', '0', '3', '0');

}  // namespace sql_state

class HostSqlError : public std::exception {
public:
	HostSqlError(int sqlstate,
	             const char *msg,
	             const char *detail = nullptr,
	             const char *hint = nullptr) noexcept
		: sqlstate_(sqlstate != 0 ? sqlstate : sql_state::kInternalError)
	{
		if (msg != nullptr)
			std::snprintf(msg_, sizeof(msg_), "%s", msg);
		else
			msg_[0] = '\0';
		if (detail != nullptr)
			std::snprintf(detail_, sizeof(detail_), "%s", detail);
		else
			detail_[0] = '\0';
		if (hint != nullptr)
			std::snprintf(hint_, sizeof(hint_), "%s", hint);
		else
			hint_[0] = '\0';
	}

	virtual int sqlstate() const noexcept { return sqlstate_; }
	const char *what() const noexcept override { return msg_; }
	const char *detail() const noexcept { return detail_; }
	const char *hint() const noexcept { return hint_; }

private:
	int sqlstate_;
	char msg_[2048];
	char detail_[1024];
	char hint_[512];
};

}  // namespace yaap::core
