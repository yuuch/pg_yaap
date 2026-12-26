#pragma once

/*
 * postgres/compat/pg_cpp_guard.hpp
 *
 * Minimal C++ <-> PostgreSQL ereport/siglongjmp exception bridge and
 * palloc/pfree RAII pointer guard. Intentionally pulls in ONLY base
 * error/memory headers (no relcache, syscache, or planner list headers).
 * For catalog RAII wrappers (ScopedRelation, ScopedSysCacheTuple,
 * ScopedPgList), include postgres/compat/pg_catalog_raii.hpp inside
 * src/postgres/.
 */

#include "postgres/compat/pg_yaap_postgres.h"

extern "C" {
#include "utils/elog.h"
#include "utils/errcodes.h"
#include "utils/memutils.h"
#include "utils/palloc.h"
}

#include "eval/eval_batch.hpp"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace yaap::postgres {

/*
 * Wraps a PostgreSQL ErrorData captured from PG_CATCH() in TopMemoryContext so
 * C++ stack frames (std::unique_ptr, PgVector, RAII handles, etc.) unwind
 * cleanly before re-throwing to PostgreSQL.
 */
class PgKernelErrorException : public std::exception {
public:
	explicit PgKernelErrorException(ErrorData *top_mcxt_edata)
		: holder_(std::make_shared<Holder>(top_mcxt_edata))
	{
	}

	const char *what() const noexcept override
	{
		if (holder_ && holder_->edata != nullptr && holder_->edata->message != nullptr)
			return holder_->edata->message;
		return "PostgreSQL kernel error";
	}

	int sqlerrcode() const noexcept
	{
		if (holder_ && holder_->edata != nullptr && holder_->edata->sqlerrcode != 0)
			return holder_->edata->sqlerrcode;
		return ERRCODE_INTERNAL_ERROR;
	}

	ErrorData *Detach() noexcept
	{
		if (!holder_)
			return nullptr;
		ErrorData *ed = holder_->edata;
		holder_->edata = nullptr;
		return ed;
	}

private:
	struct Holder {
		ErrorData *edata = nullptr;
		explicit Holder(ErrorData *ed) noexcept : edata(ed) {}
		~Holder() noexcept
		{
			if (edata != nullptr)
			{
				ErrorData *ed = edata;
				edata = nullptr;
				MemoryContext volatile saved_mcxt = CurrentMemoryContext;
				PG_TRY();
				{
					FreeErrorData(ed);
				}
				PG_CATCH();
				{
					FlushErrorState();
					MemoryContextSwitchTo(saved_mcxt);
				}
				PG_END_TRY();
			}
		}
	};

	std::shared_ptr<Holder> holder_;
};

/*
 * Lightweight C++ exception for raising PostgreSQL errors from C++ frames
 * holding non-trivial destructors (AGENTS.md §7(a)). Caught by
 * InvokeWithCppToPgBridge AFTER all C++ locals have cleanly unwound.
 */
class YaapPgError : public std::exception {
public:
	YaapPgError(int sqlstate, const char *msg,
				const char *detail = nullptr,
				const char *hint = nullptr) noexcept
		: sqlstate_(sqlstate != 0 ? sqlstate : ERRCODE_INTERNAL_ERROR)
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

	int sqlstate() const noexcept { return sqlstate_; }
	const char *what() const noexcept override { return msg_; }
	const char *detail() const noexcept { return detail_; }
	const char *hint() const noexcept { return hint_; }

private:
	int sqlstate_;
	char msg_[2048];
	char detail_[1024];
	char hint_[512];
};

[[noreturn]] __attribute__((format(printf, 2, 3))) inline void
YaapThrowPgError(int sqlstate, const char *fmt, ...)
{
	char buf[2048];
	va_list ap;
	va_start(ap, fmt);
	std::vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	throw YaapPgError(sqlstate, buf);
}

[[noreturn]] __attribute__((format(printf, 3, 4))) inline void
YaapThrowPgErrorHint(int sqlstate, const char *hint, const char *fmt, ...)
{
	char buf[2048];
	va_list ap;
	va_start(ap, fmt);
	std::vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	throw YaapPgError(sqlstate, buf, nullptr, hint);
}

[[noreturn]] inline void
YaapThrowPgErrorWithDetail(int sqlstate, const char *msg, const char *detail)
{
	throw YaapPgError(sqlstate, msg, detail, nullptr);
}

#define YAAP_ERROR(...) \
	::yaap::postgres::YaapThrowPgError(ERRCODE_INTERNAL_ERROR, __VA_ARGS__)

#define YAAP_ERROR_CODE(sqlstate, ...) \
	::yaap::postgres::YaapThrowPgError((sqlstate), __VA_ARGS__)

#define YAAP_ERROR_CODE_HINT(sqlstate, hint, ...) \
	::yaap::postgres::YaapThrowPgErrorHint((sqlstate), (hint), __VA_ARGS__)

inline int
MapCoreErrorToPgSqlState(yaap::core::CoreErrorCode code) noexcept
{
	switch (code)
	{
		case yaap::core::CoreErrorCode::DIVISION_BY_ZERO:
			return ERRCODE_DIVISION_BY_ZERO;
		case yaap::core::CoreErrorCode::NUMERIC_OUT_OF_RANGE:
			return ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE;
		case yaap::core::CoreErrorCode::INVALID_TEXT_REPRESENTATION:
			return ERRCODE_INVALID_TEXT_REPRESENTATION;
		case yaap::core::CoreErrorCode::INVALID_ESCAPE_SEQUENCE:
			return ERRCODE_INVALID_ESCAPE_SEQUENCE;
		case yaap::core::CoreErrorCode::INVALID_ROW_COUNT_IN_LIMIT_CLAUSE:
			return ERRCODE_INVALID_ROW_COUNT_IN_LIMIT_CLAUSE;
		case yaap::core::CoreErrorCode::INVALID_ROW_COUNT_IN_RESULT_OFFSET_CLAUSE:
			return ERRCODE_INVALID_ROW_COUNT_IN_RESULT_OFFSET_CLAUSE;
		case yaap::core::CoreErrorCode::INTERNAL:
		default:
			return ERRCODE_INTERNAL_ERROR;
	}
}

/*
 * Transfers an ErrorData owned in TopMemoryContext into ErrorContext (freed
 * automatically on the outer FlushErrorState()), frees the TopMemoryContext
 * copy BEFORE siglongjmp, and calls ReThrowError().
 *
 * Must only be called after all C++ stack frames and catch blocks have unwound.
 */
[[noreturn]] inline void
ReThrowTopMemoryErrorData(ErrorData *top_edata)
{
	if (top_edata == nullptr)
	{
		ereport(ERROR,
				(errcode(ERRCODE_INTERNAL_ERROR),
				 errmsg("pg_yaap: missing captured PostgreSQL ErrorData")));
	}

	MemoryContext old_mcxt = MemoryContextSwitchTo(ErrorContext);

	auto *staged = static_cast<ErrorData *>(palloc(sizeof(ErrorData)));
	std::memcpy(staged, top_edata, sizeof(ErrorData));
	auto dup_if = [](const char *s) -> char * {
		return s != nullptr ? pstrdup(s) : nullptr;
	};
	staged->filename = dup_if(top_edata->filename);
	staged->funcname = dup_if(top_edata->funcname);
	staged->domain = dup_if(top_edata->domain);
	staged->context_domain = dup_if(top_edata->context_domain);
	staged->message = dup_if(top_edata->message);
	staged->detail = dup_if(top_edata->detail);
	staged->detail_log = dup_if(top_edata->detail_log);
	staged->hint = dup_if(top_edata->hint);
	staged->context = dup_if(top_edata->context);
	staged->backtrace = dup_if(top_edata->backtrace);
	staged->message_id = dup_if(top_edata->message_id);
	staged->schema_name = dup_if(top_edata->schema_name);
	staged->table_name = dup_if(top_edata->table_name);
	staged->column_name = dup_if(top_edata->column_name);
	staged->datatype_name = dup_if(top_edata->datatype_name);
	staged->constraint_name = dup_if(top_edata->constraint_name);
	staged->internalquery = dup_if(top_edata->internalquery);
	staged->assoc_context = ErrorContext;

	MemoryContextSwitchTo(old_mcxt);
	FreeErrorData(top_edata);
	ReThrowError(staged);
	pg_unreachable();
}

/*
 * Executes a PostgreSQL C API call inside an isolated PG_TRY() frame that has
 * zero non-trivial C++ objects on stack.
 */
template <typename Fn>
inline decltype(auto)
InvokePgKernelCall(Fn &&fn)
{
	using RetT = std::invoke_result_t<Fn &>;
	static_assert(std::is_void_v<RetT> || std::is_trivially_destructible_v<RetT>,
				  "InvokePgKernelCall return type must be void or trivially destructible");

	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	ErrorData *volatile captured_edata = nullptr;
	std::exception_ptr cpp_exc;

	if constexpr (std::is_void_v<RetT>)
	{
		PG_TRY();
		{
			try
			{
				fn();
			}
			catch (...)
			{
				cpp_exc = std::current_exception();
			}
		}
		PG_CATCH();
		{
			MemoryContextSwitchTo(TopMemoryContext);
			captured_edata = CopyErrorData();
			FlushErrorState();
			MemoryContextSwitchTo(saved_mcxt);
		}
		PG_END_TRY();

		if (captured_edata != nullptr)
			throw PgKernelErrorException(captured_edata);
		if (cpp_exc)
			std::rethrow_exception(cpp_exc);
		return;
	}
	else
	{
		std::remove_cv_t<RetT> result{};
		auto *volatile result_ptr = &result;
		PG_TRY();
		{
			try
			{
				*result_ptr = fn();
			}
			catch (...)
			{
				cpp_exc = std::current_exception();
			}
		}
		PG_CATCH();
		{
			MemoryContextSwitchTo(TopMemoryContext);
			captured_edata = CopyErrorData();
			FlushErrorState();
			MemoryContextSwitchTo(saved_mcxt);
		}
		PG_END_TRY();

		if (captured_edata != nullptr)
			throw PgKernelErrorException(captured_edata);
		if (cpp_exc)
			std::rethrow_exception(cpp_exc);
		return result;
	}
}

/*
 * Executes a PostgreSQL cleanup call inside an isolated PG_TRY() + try/catch
 * frame that NEVER throws C++ exceptions and NEVER lets PG ereport(ERROR)
 * longjmp out. Designed for C++ destructors (which are noexcept(true) in
 * C++17) and noexcept teardown paths.
 */
template <typename Fn>
inline void
InvokePgCleanupNoThrow(Fn &&fn) noexcept
{
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	PG_TRY();
	{
		try
		{
			fn();
		}
		catch (...)
		{
		}
	}
	PG_CATCH();
	{
		FlushErrorState();
		MemoryContextSwitchTo(saved_mcxt);
	}
	PG_END_TRY();
}

template <typename BodyFn, typename CleanupFn>
inline void
InvokePgTryWithCleanup(BodyFn &&body, CleanupFn &&on_error_cleanup)
{
	try
	{
		InvokePgKernelCall(std::forward<BodyFn>(body));
	}
	catch (...)
	{
		on_error_cleanup();
		throw;
	}
}

template <typename Fn>
inline decltype(auto)
InvokeWithCppToPgBridge(Fn &&fn)
{
	using RetT = std::invoke_result_t<Fn &>;
	static_assert(std::is_void_v<RetT> || std::is_trivially_destructible_v<RetT>,
				  "InvokeWithCppToPgBridge return type must be void or trivially destructible");

	ErrorData *rethrow_edata = nullptr;
	bool caught_cpp = false;
	int sqlstate = ERRCODE_INTERNAL_ERROR;
	char err_msg[2048];
	char err_detail[1024];
	char err_hint[512];
	err_msg[0] = '\0';
	err_detail[0] = '\0';
	err_hint[0] = '\0';

	auto emit_caught_pg_error = [&]() {
		if (err_detail[0] != '\0' && err_hint[0] != '\0')
			ereport(ERROR, (errcode(sqlstate), errmsg("%s", err_msg),
							errdetail("%s", err_detail), errhint("%s", err_hint)));
		else if (err_detail[0] != '\0')
			ereport(ERROR, (errcode(sqlstate), errmsg("%s", err_msg),
							errdetail("%s", err_detail)));
		else if (err_hint[0] != '\0')
			ereport(ERROR, (errcode(sqlstate), errmsg("%s", err_msg),
							errhint("%s", err_hint)));
		else
			ereport(ERROR, (errcode(sqlstate), errmsg("%s", err_msg)));
	};

	if constexpr (std::is_void_v<RetT>)
	{
		try
		{
			fn();
			return;
		}
		catch (PgKernelErrorException &e)
		{
			rethrow_edata = e.Detach();
			caught_cpp = true;
		}
		catch (const YaapPgError &e)
		{
			caught_cpp = true;
			sqlstate = e.sqlstate();
			std::snprintf(err_msg, sizeof(err_msg), "%s",
						  (e.what() != nullptr && e.what()[0] != '\0')
							  ? e.what()
							  : "pg_yaap: internal error");
			if (e.detail() != nullptr && e.detail()[0] != '\0')
				std::snprintf(err_detail, sizeof(err_detail), "%s", e.detail());
			if (e.hint() != nullptr && e.hint()[0] != '\0')
				std::snprintf(err_hint, sizeof(err_hint), "%s", e.hint());
		}
		catch (const yaap::core::CoreEvalError &e)
		{
			caught_cpp = true;
			sqlstate = (e.host_sqlstate() != 0)
				? e.host_sqlstate()
				: MapCoreErrorToPgSqlState(e.code());
			std::snprintf(err_msg, sizeof(err_msg), "%s",
						  (e.what() != nullptr && e.what()[0] != '\0')
							  ? e.what()
							  : "pg_yaap: expression evaluation error");
		}
		catch (const std::bad_alloc &)
		{
			caught_cpp = true;
			sqlstate = ERRCODE_OUT_OF_MEMORY;
			std::snprintf(err_msg, sizeof(err_msg), "pg_yaap: out of memory");
		}
		catch (const std::length_error &e)
		{
			caught_cpp = true;
			sqlstate = ERRCODE_PROGRAM_LIMIT_EXCEEDED;
			std::snprintf(err_msg, sizeof(err_msg), "%s",
						  (e.what() != nullptr && e.what()[0] != '\0')
							  ? e.what()
							  : "pg_yaap: program limit exceeded");
		}
		catch (const std::exception &e)
		{
			caught_cpp = true;
			sqlstate = ERRCODE_INTERNAL_ERROR;
			std::snprintf(err_msg, sizeof(err_msg), "%s",
						  (e.what() != nullptr && e.what()[0] != '\0')
							  ? e.what()
							  : "pg_yaap: internal C++ exception");
		}
		catch (...)
		{
			caught_cpp = true;
			sqlstate = ERRCODE_INTERNAL_ERROR;
			std::snprintf(err_msg, sizeof(err_msg), "pg_yaap: unexpected C++ exception");
		}

		if (rethrow_edata != nullptr)
			ReThrowTopMemoryErrorData(rethrow_edata);
		if (caught_cpp)
			emit_caught_pg_error();
		return;
	}
	else
	{
		std::remove_cv_t<RetT> result{};
		try
		{
			result = fn();
			return result;
		}
		catch (PgKernelErrorException &e)
		{
			rethrow_edata = e.Detach();
			caught_cpp = true;
		}
		catch (const YaapPgError &e)
		{
			caught_cpp = true;
			sqlstate = e.sqlstate();
			std::snprintf(err_msg, sizeof(err_msg), "%s",
						  (e.what() != nullptr && e.what()[0] != '\0')
							  ? e.what()
							  : "pg_yaap: internal error");
			if (e.detail() != nullptr && e.detail()[0] != '\0')
				std::snprintf(err_detail, sizeof(err_detail), "%s", e.detail());
			if (e.hint() != nullptr && e.hint()[0] != '\0')
				std::snprintf(err_hint, sizeof(err_hint), "%s", e.hint());
		}
		catch (const yaap::core::CoreEvalError &e)
		{
			caught_cpp = true;
			sqlstate = (e.host_sqlstate() != 0)
				? e.host_sqlstate()
				: MapCoreErrorToPgSqlState(e.code());
			std::snprintf(err_msg, sizeof(err_msg), "%s",
						  (e.what() != nullptr && e.what()[0] != '\0')
							  ? e.what()
							  : "pg_yaap: expression evaluation error");
		}
		catch (const std::bad_alloc &)
		{
			caught_cpp = true;
			sqlstate = ERRCODE_OUT_OF_MEMORY;
			std::snprintf(err_msg, sizeof(err_msg), "pg_yaap: out of memory");
		}
		catch (const std::length_error &e)
		{
			caught_cpp = true;
			sqlstate = ERRCODE_PROGRAM_LIMIT_EXCEEDED;
			std::snprintf(err_msg, sizeof(err_msg), "%s",
						  (e.what() != nullptr && e.what()[0] != '\0')
							  ? e.what()
							  : "pg_yaap: program limit exceeded");
		}
		catch (const std::exception &e)
		{
			caught_cpp = true;
			sqlstate = ERRCODE_INTERNAL_ERROR;
			std::snprintf(err_msg, sizeof(err_msg), "%s",
						  (e.what() != nullptr && e.what()[0] != '\0')
							  ? e.what()
							  : "pg_yaap: internal C++ exception");
		}
		catch (...)
		{
			caught_cpp = true;
			sqlstate = ERRCODE_INTERNAL_ERROR;
			std::snprintf(err_msg, sizeof(err_msg), "pg_yaap: unexpected C++ exception");
		}

		if (rethrow_edata != nullptr)
			ReThrowTopMemoryErrorData(rethrow_edata);
		if (caught_cpp)
			emit_caught_pg_error();
		return result;
	}
}

/* RAII guard for palloc'd / detoasted buffers that must be pfree'd unless aliased. */
template <typename T>
class ScopedPallocPtr {
public:
	ScopedPallocPtr() noexcept = default;
	explicit ScopedPallocPtr(T *ptr, const T *unowned_alias = nullptr) noexcept
		: ptr_(ptr), unowned_alias_(unowned_alias)
	{
	}

	ScopedPallocPtr(const ScopedPallocPtr &) = delete;
	ScopedPallocPtr &operator=(const ScopedPallocPtr &) = delete;

	ScopedPallocPtr(ScopedPallocPtr &&other) noexcept
		: ptr_(other.ptr_), unowned_alias_(other.unowned_alias_)
	{
		other.ptr_ = nullptr;
		other.unowned_alias_ = nullptr;
	}

	~ScopedPallocPtr() noexcept { Reset(); }

	T *get() const noexcept { return ptr_; }
	explicit operator bool() const noexcept { return ptr_ != nullptr; }

	void Reset() noexcept
	{
		if (ptr_ != nullptr && ptr_ != unowned_alias_)
		{
			T *p = ptr_;
			ptr_ = nullptr;
			unowned_alias_ = nullptr;
			InvokePgCleanupNoThrow([&]() { pfree(p); });
			return;
		}
		ptr_ = nullptr;
		unowned_alias_ = nullptr;
	}

private:
	T *ptr_ = nullptr;
	const T *unowned_alias_ = nullptr;
};

}  // namespace yaap::postgres
