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
#include "miscadmin.h"
#include "utils/elog.h"
#include "utils/errcodes.h"
#include "utils/memutils.h"
#include "utils/palloc.h"
}

#include "eval/eval_batch.hpp"
#include "util/sql_state_error.hpp"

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

static_assert(::yaap::core::sql_state::kInternalError == ERRCODE_INTERNAL_ERROR);
static_assert(::yaap::core::sql_state::kDataCorrupted == ERRCODE_DATA_CORRUPTED);
static_assert(::yaap::core::sql_state::kFeatureNotSupported == ERRCODE_FEATURE_NOT_SUPPORTED);
static_assert(::yaap::core::sql_state::kCardinalityViolation == ERRCODE_CARDINALITY_VIOLATION);
static_assert(::yaap::core::sql_state::kNumericValueOutOfRange == ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE);
static_assert(::yaap::core::sql_state::kDivisionByZero == ERRCODE_DIVISION_BY_ZERO);
static_assert(::yaap::core::sql_state::kInvalidArgumentForNtile == ERRCODE_INVALID_ARGUMENT_FOR_NTILE);
static_assert(::yaap::core::sql_state::kInvalidArgumentForNthValue == ERRCODE_INVALID_ARGUMENT_FOR_NTH_VALUE);
static_assert(::yaap::core::sql_state::kInvalidParameterValue == ERRCODE_INVALID_PARAMETER_VALUE);
static_assert(::yaap::core::sql_state::kInvalidRowCountInLimit == ERRCODE_INVALID_ROW_COUNT_IN_LIMIT_CLAUSE);
static_assert(::yaap::core::sql_state::kInvalidRowCountInOffset == ERRCODE_INVALID_ROW_COUNT_IN_RESULT_OFFSET_CLAUSE);
static_assert(::yaap::core::sql_state::kInvalidEscapeSequence == ERRCODE_INVALID_ESCAPE_SEQUENCE);
static_assert(::yaap::core::sql_state::kInvalidTextRepresentation == ERRCODE_INVALID_TEXT_REPRESENTATION);
static_assert(::yaap::core::sql_state::kDiskFull == ERRCODE_DISK_FULL);
static_assert(::yaap::core::sql_state::kOutOfMemory == ERRCODE_OUT_OF_MEMORY);
static_assert(::yaap::core::sql_state::kConfigurationLimitExceeded == ERRCODE_CONFIGURATION_LIMIT_EXCEEDED);
static_assert(::yaap::core::sql_state::kProgramLimitExceeded == ERRCODE_PROGRAM_LIMIT_EXCEEDED);
static_assert(::yaap::core::sql_state::kQueryCanceled == ERRCODE_QUERY_CANCELED);
static_assert(::yaap::core::sql_state::kIoError == ERRCODE_IO_ERROR);

/*
 * Captures the current PG error into a tiny dedicated child MemoryContext of
 * TopMemoryContext. Unlike CopyErrorData() directly into TopMemoryContext
 * (where FreeErrorData() intentionally leaves filename/funcname/domain/
 * context_domain/message_id unfreed), deleting this child context frees 100%
 * of CopyErrorData()'s allocations and reparenting it to ErrorContext before
 * ReThrowError() avoids fragile field-by-field ErrorData cloning.
 */
__attribute__((noinline)) inline ErrorData *
CaptureErrorDataInOwnContext() noexcept
{
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	uint32 volatile saved_holdoff = InterruptHoldoffCount;
	uint32 volatile saved_cancel_holdoff = QueryCancelHoldoffCount;
	MemoryContext volatile edata_mcxt = nullptr;
	ErrorData *volatile ed = nullptr;
	PG_TRY();
	{
		edata_mcxt = AllocSetContextCreate(
			TopMemoryContext,
			"pg_yaap captured ErrorData",
			ALLOCSET_SMALL_SIZES);
		MemoryContextSwitchTo(edata_mcxt);
		ed = CopyErrorData();
		if (ed != nullptr)
			ed->assoc_context = edata_mcxt;
		MemoryContextSwitchTo(saved_mcxt);
	}
	PG_CATCH();
	{
		ed = nullptr;
		FlushErrorState();
		MemoryContextSwitchTo(saved_mcxt);
		InterruptHoldoffCount = saved_holdoff;
		QueryCancelHoldoffCount = saved_cancel_holdoff;
		if (edata_mcxt != nullptr)
		{
			MemoryContext mcxt = edata_mcxt;
			edata_mcxt = nullptr;
			MemoryContextDelete(mcxt);
		}
	}
	PG_END_TRY();
	return ed;
}

inline void
FreeCapturedErrorData(ErrorData *ed) noexcept
{
	if (ed == nullptr)
		return;
	MemoryContext mcxt = GetMemoryChunkContext(ed);
	if (mcxt != nullptr && mcxt != TopMemoryContext && mcxt != ErrorContext)
		MemoryContextDelete(mcxt);
	else
		FreeErrorData(ed);
}

inline void
FreeCapturedErrorDataNoThrow(ErrorData *ed) noexcept
{
	if (ed == nullptr)
		return;
	ErrorData *volatile ed_vol = ed;
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	uint32 volatile saved_holdoff = InterruptHoldoffCount;
	uint32 volatile saved_cancel_holdoff = QueryCancelHoldoffCount;
	PG_TRY();
	{
		FreeCapturedErrorData(ed_vol);
	}
	PG_CATCH();
	{
		FlushErrorState();
		MemoryContextSwitchTo(saved_mcxt);
		InterruptHoldoffCount = saved_holdoff;
		QueryCancelHoldoffCount = saved_cancel_holdoff;
	}
	PG_END_TRY();
}

/*
 * Lightweight C++ exception for raising PostgreSQL errors from C++ frames
 * holding non-trivial destructors (AGENTS.md §7(a)). Shared across Core,
 * Executor (`pg_yaap::YaapExecError`), and Postgres glue, and caught by
 * InvokeWithCppToPgBridge AFTER all C++ locals have cleanly unwound.
 */
using YaapPgError = ::yaap::core::HostSqlError;

/*
 * Wraps a PostgreSQL ErrorData captured from PG_CATCH() in a dedicated child
 * context of TopMemoryContext so C++ stack frames unwind cleanly before
 * re-throwing to PostgreSQL. Derives from HostSqlError so standalone executor
 * catch/rethrow handlers treat host kernel errors and YaapExecError uniformly,
 * while InvokeWithCppToPgBridge catches PgKernelErrorException first to
 * rethrow the original ErrorData verbatim.
 */
class PgKernelErrorException : public ::yaap::core::HostSqlError {
public:
	explicit PgKernelErrorException(ErrorData *top_mcxt_edata)
		: ::yaap::core::HostSqlError(
			  (top_mcxt_edata != nullptr && top_mcxt_edata->sqlerrcode != 0)
				  ? top_mcxt_edata->sqlerrcode
				  : ERRCODE_INTERNAL_ERROR,
			  (top_mcxt_edata != nullptr && top_mcxt_edata->message != nullptr)
				  ? top_mcxt_edata->message
				  : "PostgreSQL kernel error")
	{
		if (top_mcxt_edata == nullptr)
			return;
		try
		{
			holder_ = std::make_shared<Holder>(top_mcxt_edata);
		}
		catch (const std::bad_alloc &)
		{
			const int code = (top_mcxt_edata->sqlerrcode != 0)
				? top_mcxt_edata->sqlerrcode
				: ERRCODE_OUT_OF_MEMORY;
			FreeCapturedErrorDataNoThrow(top_mcxt_edata);
			throw YaapPgError(code,
				"pg_yaap: out of memory while capturing PostgreSQL error");
		}
	}

	const char *what() const noexcept override
	{
		if (holder_ && holder_->edata != nullptr && holder_->edata->message != nullptr)
			return holder_->edata->message;
		return ::yaap::core::HostSqlError::what();
	}

	int sqlstate() const noexcept override
	{
		return sqlerrcode();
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
				FreeCapturedErrorDataNoThrow(ed);
			}
		}
	};

	std::shared_ptr<Holder> holder_;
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
 * Reparents the dedicated ErrorData child MemoryContext under ErrorContext
 * (automatically deleted when FlushErrorState() calls MemoryContextReset on
 * ErrorContext) and invokes ReThrowError().
 *
 * Must only be called after all C++ stack frames and catch blocks have unwound.
 */
[[noreturn]] inline void
ReThrowTopMemoryErrorData(ErrorData *top_edata,
                          int fallback_sqlstate = ERRCODE_OUT_OF_MEMORY)
{
	if (top_edata == nullptr)
	{
		ereport(ERROR,
				(errcode(fallback_sqlstate != 0 ? fallback_sqlstate : ERRCODE_OUT_OF_MEMORY),
				 errmsg("pg_yaap: out of memory while capturing PostgreSQL error")));
	}

	MemoryContext mcxt = GetMemoryChunkContext(top_edata);
	if (mcxt != nullptr && mcxt != TopMemoryContext && mcxt != ErrorContext)
		MemoryContextSetParent(mcxt, ErrorContext);
	ReThrowError(top_edata);
	pg_unreachable();
}

/*
 * Thread-local depth counter active while CurrentMemoryContext points at a
 * short-lived scratch context (e.g. per-row output encoding or per-call
 * PgScalarFunction evaluation). In USE_ASSERT_CHECKING builds, default
 * context captures in PgChunkAllocatorOps and PgMemoryContextAllocator assert
 * depth == 0 so long-lived containers cannot silently drift into transient
 * scratch contexts.
 */
inline int &
TransientScratchContextDepth() noexcept
{
	thread_local int depth = 0;
	return depth;
}

inline bool
InTransientScratchContext() noexcept
{
	return TransientScratchContextDepth() > 0;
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
	int volatile saved_scratch_depth = TransientScratchContextDepth();
	uint32 volatile saved_holdoff = InterruptHoldoffCount;
	uint32 volatile saved_cancel_holdoff = QueryCancelHoldoffCount;
	ErrorData *volatile captured_edata = nullptr;
	bool volatile caught_pg_error = false;
	int volatile fallback_sqlstate = ERRCODE_OUT_OF_MEMORY;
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
				MemoryContextSwitchTo(saved_mcxt);
				TransientScratchContextDepth() = saved_scratch_depth;
				cpp_exc = std::current_exception();
			}
		}
		PG_CATCH();
		{
			caught_pg_error = true;
			fallback_sqlstate = geterrcode();
			captured_edata = CaptureErrorDataInOwnContext();
			FlushErrorState();
			MemoryContextSwitchTo(saved_mcxt);
			TransientScratchContextDepth() = saved_scratch_depth;
			InterruptHoldoffCount = saved_holdoff;
			QueryCancelHoldoffCount = saved_cancel_holdoff;
		}
		PG_END_TRY();

		if (captured_edata != nullptr)
			throw PgKernelErrorException(captured_edata);
		if (caught_pg_error)
			throw YaapPgError(
				fallback_sqlstate != 0 ? fallback_sqlstate : ERRCODE_OUT_OF_MEMORY,
				"pg_yaap: out of memory while capturing PostgreSQL error");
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
				MemoryContextSwitchTo(saved_mcxt);
				TransientScratchContextDepth() = saved_scratch_depth;
				cpp_exc = std::current_exception();
			}
		}
		PG_CATCH();
		{
			caught_pg_error = true;
			fallback_sqlstate = geterrcode();
			captured_edata = CaptureErrorDataInOwnContext();
			FlushErrorState();
			MemoryContextSwitchTo(saved_mcxt);
			TransientScratchContextDepth() = saved_scratch_depth;
			InterruptHoldoffCount = saved_holdoff;
			QueryCancelHoldoffCount = saved_cancel_holdoff;
		}
		PG_END_TRY();

		if (captured_edata != nullptr)
			throw PgKernelErrorException(captured_edata);
		if (caught_pg_error)
			throw YaapPgError(
				fallback_sqlstate != 0 ? fallback_sqlstate : ERRCODE_OUT_OF_MEMORY,
				"pg_yaap: out of memory while capturing PostgreSQL error");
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
	int volatile saved_scratch_depth = TransientScratchContextDepth();
	uint32 volatile saved_holdoff = InterruptHoldoffCount;
	uint32 volatile saved_cancel_holdoff = QueryCancelHoldoffCount;
	PG_TRY();
	{
		try
		{
			fn();
		}
		catch (...)
		{
			MemoryContextSwitchTo(saved_mcxt);
			TransientScratchContextDepth() = saved_scratch_depth;
		}
	}
	PG_CATCH();
	{
		FlushErrorState();
		MemoryContextSwitchTo(saved_mcxt);
		TransientScratchContextDepth() = saved_scratch_depth;
		InterruptHoldoffCount = saved_holdoff;
		QueryCancelHoldoffCount = saved_cancel_holdoff;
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
		InvokePgCleanupNoThrow(std::forward<CleanupFn>(on_error_cleanup));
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

/*
 * RAII owner for a child PostgreSQL MemoryContext.
 *
 * Declare this member BEFORE any PgVector / CoreHostVector / DataChunk members
 * allocated inside the same context so C++ reverse-order destruction tears
 * down all containers before Reset() invokes MemoryContextDelete().
 */
class ScopedMemoryContext {
public:
	ScopedMemoryContext() noexcept = default;
	explicit ScopedMemoryContext(MemoryContext mcxt) noexcept : mcxt_(mcxt) {}

	ScopedMemoryContext(const ScopedMemoryContext &) = delete;
	ScopedMemoryContext &operator=(const ScopedMemoryContext &) = delete;

	ScopedMemoryContext(ScopedMemoryContext &&other) noexcept : mcxt_(other.mcxt_)
	{
		other.mcxt_ = nullptr;
	}

	ScopedMemoryContext &operator=(ScopedMemoryContext &&other) noexcept
	{
		if (this != &other)
		{
			Reset();
			mcxt_ = other.mcxt_;
			other.mcxt_ = nullptr;
		}
		return *this;
	}

	~ScopedMemoryContext() noexcept { Reset(); }

	template <std::size_t N>
	static ScopedMemoryContext Create(MemoryContext parent,
	                                  const char (&name)[N],
	                                  Size min_context_size,
	                                  Size init_block_size,
	                                  Size max_block_size)
	{
		MemoryContext p = (parent != nullptr) ? parent : CurrentMemoryContext;
		MemoryContext created = InvokePgKernelCall([&]() {
			return AllocSetContextCreateInternal(
				p, name, min_context_size, init_block_size, max_block_size);
		});
		return ScopedMemoryContext(created);
	}

	MemoryContext get() const noexcept { return mcxt_; }
	explicit operator bool() const noexcept { return mcxt_ != nullptr; }

	MemoryContext Release() noexcept
	{
		MemoryContext mc = mcxt_;
		mcxt_ = nullptr;
		return mc;
	}

	void Reset(MemoryContext fallback_if_current = nullptr) noexcept
	{
		if (mcxt_ == nullptr)
			return;
		MemoryContext mc = mcxt_;
		mcxt_ = nullptr;
		if (CurrentMemoryContext == mc)
		{
			MemoryContext target = (fallback_if_current != nullptr)
				? fallback_if_current
				: (mc->parent != nullptr ? mc->parent : TopMemoryContext);
			MemoryContextSwitchTo(target);
		}
		InvokePgCleanupNoThrow([mc]() { MemoryContextDelete(mc); });
	}

private:
	MemoryContext mcxt_ = nullptr;
};

/*
 * RAII guard for temporarily switching CurrentMemoryContext inside C++ frames.
 *
 * When `is_transient_scratch` is true, increments TransientScratchContextDepth()
 * for the duration of the scope so debug builds catch accidental implicit
 * default-context allocations into short-lived scratch contexts.
 */
class ScopedMemoryContextSwitch {
public:
	explicit ScopedMemoryContextSwitch(MemoryContext target,
	                                   bool is_transient_scratch = false) noexcept
		: prev_(MemoryContextSwitchTo(target)),
		  transient_(is_transient_scratch)
	{
		if (transient_)
			++TransientScratchContextDepth();
	}

	ScopedMemoryContextSwitch(const ScopedMemoryContextSwitch &) = delete;
	ScopedMemoryContextSwitch &operator=(const ScopedMemoryContextSwitch &) = delete;

	~ScopedMemoryContextSwitch() noexcept { Restore(); }

	void Restore() noexcept
	{
		if (!active_)
			return;
		active_ = false;
		if (transient_)
			--TransientScratchContextDepth();
		MemoryContextSwitchTo(prev_);
	}

	MemoryContext prev() const noexcept { return prev_; }

private:
	MemoryContext prev_;
	bool transient_ = false;
	bool active_ = true;
};

}  // namespace yaap::postgres
