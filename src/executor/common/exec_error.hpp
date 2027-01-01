#pragma once

/*
 * executor/common/exec_error.hpp
 *
 * Host-independent C++ exception and 5-character ANSI SQLSTATE helpers for
 * executor runtime errors. Caught at the outer host boundary
 * (`InvokeWithCppToPgBridge`) after all C++ destructors have unwound.
 */

#include "util/sql_state_error.hpp"

#include <cstdarg>
#include <cstdio>

namespace pg_yaap {

using YaapExecError = ::yaap::core::HostSqlError;

inline constexpr int
MakeYaapSqlState(char c1, char c2, char c3, char c4, char c5) noexcept
{
	return ::yaap::core::MakeSqlState(c1, c2, c3, c4, c5);
}

namespace YaapSqlState = ::yaap::core::sql_state;

[[noreturn]] __attribute__((format(printf, 1, 2))) inline void
YaapThrowInternalError(const char *fmt, ...)
{
	char buf[2048];
	va_list ap;
	va_start(ap, fmt);
#ifdef vsnprintf
	vsnprintf(buf, sizeof(buf), fmt, ap);
#else
	std::vsnprintf(buf, sizeof(buf), fmt, ap);
#endif
	va_end(ap);
	throw YaapExecError(YaapSqlState::kInternalError, buf);
}

[[noreturn]] __attribute__((format(printf, 2, 3))) inline void
YaapThrowError(int sqlstate, const char *fmt, ...)
{
	char buf[2048];
	va_list ap;
	va_start(ap, fmt);
#ifdef vsnprintf
	vsnprintf(buf, sizeof(buf), fmt, ap);
#else
	std::vsnprintf(buf, sizeof(buf), fmt, ap);
#endif
	va_end(ap);
	throw YaapExecError(sqlstate, buf);
}

[[noreturn]] __attribute__((format(printf, 3, 4))) inline void
YaapThrowErrorHint(int sqlstate, const char *hint, const char *fmt, ...)
{
	char buf[2048];
	va_list ap;
	va_start(ap, fmt);
#ifdef vsnprintf
	vsnprintf(buf, sizeof(buf), fmt, ap);
#else
	std::vsnprintf(buf, sizeof(buf), fmt, ap);
#endif
	va_end(ap);
	throw YaapExecError(sqlstate, buf, nullptr, hint);
}

[[noreturn]] inline void
YaapThrowErrorWithDetail(int sqlstate, const char *msg, const char *detail)
{
	throw YaapExecError(sqlstate, msg, detail, nullptr);
}

/*
 * Exception-safe cleanup wrappers for standalone executor modules.
 * Because all host callbacks in ExecHostRuntimeOps translate host errors into
 * C++ exceptions, standard try/catch unwinds identically across standalone and
 * PostgreSQL execution modes.
 */
template <typename BodyFn, typename CleanupFn>
inline void
RunWithErrorCleanup(BodyFn &&body, CleanupFn &&on_error_cleanup)
{
	try
	{
		body();
	}
	catch (...)
	{
		try
		{
			on_error_cleanup();
		}
		catch (...)
		{
		}
		throw;
	}
}

template <typename Fn>
inline void
RunCleanupNoThrow(Fn &&fn) noexcept
{
	try
	{
		fn();
	}
	catch (...)
	{
	}
}

}  // namespace pg_yaap
