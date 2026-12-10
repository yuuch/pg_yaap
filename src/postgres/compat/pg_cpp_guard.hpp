#pragma once

#include "postgres/compat/pg_yaap_postgres.h"

extern "C" {
#include "access/relation.h"
#include "nodes/pg_list.h"
#include "utils/elog.h"
#include "utils/memutils.h"
#include "utils/palloc.h"
#include "utils/rel.h"
#include "utils/syscache.h"
}

#include "expression/eval_batch.hpp"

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
 * C++ stack frames (std::unique_ptr, std::vector, ScopedRelation,
 * ScopedSysCacheTuple, etc.) unwind cleanly before re-throwing to PostgreSQL.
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
				FreeErrorData(edata);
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
	YaapPgError(int sqlstate, const char *msg) noexcept
		: sqlstate_(sqlstate != 0 ? sqlstate : ERRCODE_INTERNAL_ERROR)
	{
		if (msg != nullptr)
			std::snprintf(msg_, sizeof(msg_), "%s", msg);
		else
			msg_[0] = '\0';
	}

	int sqlstate() const noexcept { return sqlstate_; }
	const char *what() const noexcept override { return msg_; }

private:
	int sqlstate_;
	char msg_[512];
};

[[noreturn]] inline void pg_attribute_printf(2, 3)
YaapThrowPgError(int sqlstate, const char *fmt, ...)
{
	char buf[512];
	va_list ap;
	va_start(ap, fmt);
	std::vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	throw YaapPgError(sqlstate, buf);
}

#define YAAP_ERROR(...) \
	::yaap::postgres::YaapThrowPgError(ERRCODE_INTERNAL_ERROR, __VA_ARGS__)

#define YAAP_ERROR_CODE(sqlstate, ...) \
	::yaap::postgres::YaapThrowPgError((sqlstate), __VA_ARGS__)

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
		case yaap::core::CoreErrorCode::INTERNAL:
		default:
			return ERRCODE_INTERNAL_ERROR;
	}
}

/*
 * Transfers an ErrorData owned in TopMemoryContext into a temporary child of
 * ErrorContext (freed automatically on the outer FlushErrorState()), frees the
 * TopMemoryContext copy BEFORE siglongjmp, and calls ReThrowError().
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

	/* Stage directly in ErrorContext (reset on outer FlushErrorState()) to
	 * preserve ErrorContext's 8 KB OOM reserve without a child context header. */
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
 * zero non-trivial C++ objects on stack. Any PostgreSQL ereport(ERROR) is
 * captured into TopMemoryContext, ErrorContext is flushed, PG_exception_stack
 * is restored at PG_END_TRY(), and a C++ PgKernelErrorException is thrown so
 * surrounding C++ objects unwind cleanly.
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
		PG_TRY();
		{
			try
			{
				result = fn();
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
 * C++-to-PostgreSQL exception firewall for extern "C" boundaries and PG_TRY()
 * blocks. Catches any C++ exception, lets all C++ locals AND the catch clause
 * itself (__cxa_end_catch) finish unwinding completely, and only then raises
 * the corresponding PostgreSQL error via ReThrowError() or ereport(ERROR).
 */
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
	char err_msg[512];
	err_msg[0] = '\0';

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
			ereport(ERROR, (errcode(sqlstate), errmsg("%s", err_msg)));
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
			ereport(ERROR, (errcode(sqlstate), errmsg("%s", err_msg)));
		return result;
	}
}

/* RAII guard for relation_open()/relation_close() and RelationIdGetRelation()/RelationClose(). */
class ScopedRelation {
public:
	ScopedRelation() noexcept = default;

	static ScopedRelation Open(Oid relid, LOCKMODE lockmode)
	{
		Relation rel = InvokePgKernelCall([&]() { return relation_open(relid, lockmode); });
		return ScopedRelation(rel, lockmode, /*has_lock_mode=*/true);
	}

	/* Opens relid with lockmode and closes with NoLock so the lock is retained until EOX. */
	static ScopedRelation OpenRetainLock(Oid relid, LOCKMODE lockmode)
	{
		Relation rel = InvokePgKernelCall([&]() { return relation_open(relid, lockmode); });
		return ScopedRelation(rel, NoLock, /*has_lock_mode=*/true);
	}

	static ScopedRelation FromRelcache(Oid relid)
	{
		Relation rel = InvokePgKernelCall([&]() { return RelationIdGetRelation(relid); });
		return ScopedRelation(rel, NoLock, /*has_lock_mode=*/false);
	}

	ScopedRelation(const ScopedRelation &) = delete;
	ScopedRelation &operator=(const ScopedRelation &) = delete;

	ScopedRelation(ScopedRelation &&other) noexcept
		: rel_(other.rel_),
		  lockmode_(other.lockmode_),
		  has_lock_mode_(other.has_lock_mode_)
	{
		other.rel_ = nullptr;
	}

	ScopedRelation &operator=(ScopedRelation &&other) noexcept
	{
		if (this != &other)
		{
			Close();
			rel_ = other.rel_;
			lockmode_ = other.lockmode_;
			has_lock_mode_ = other.has_lock_mode_;
			other.rel_ = nullptr;
		}
		return *this;
	}

	~ScopedRelation() noexcept { Close(); }

	Relation get() const noexcept { return rel_; }
	explicit operator bool() const noexcept { return rel_ != nullptr; }

	void Close() noexcept
	{
		if (rel_ == nullptr)
			return;
		Relation r = rel_;
		const LOCKMODE lm = lockmode_;
		const bool has_lm = has_lock_mode_;
		rel_ = nullptr;
		if (has_lm)
			relation_close(r, lm);
		else
			RelationClose(r);
	}

private:
	ScopedRelation(Relation rel, LOCKMODE lockmode, bool has_lock_mode) noexcept
		: rel_(rel), lockmode_(lockmode), has_lock_mode_(has_lock_mode)
	{
	}

	Relation rel_ = nullptr;
	LOCKMODE lockmode_ = NoLock;
	bool has_lock_mode_ = false;
};

/* RAII guard for SearchSysCache*() / ReleaseSysCache(). */
class ScopedSysCacheTuple {
public:
	ScopedSysCacheTuple() noexcept = default;
	explicit ScopedSysCacheTuple(HeapTuple tup) noexcept : tup_(tup) {}

	static ScopedSysCacheTuple Search1(int cacheId, Datum key1)
	{
		return ScopedSysCacheTuple(
			InvokePgKernelCall([&]() { return SearchSysCache1(cacheId, key1); }));
	}

	static ScopedSysCacheTuple Search2(int cacheId, Datum key1, Datum key2)
	{
		return ScopedSysCacheTuple(
			InvokePgKernelCall([&]() { return SearchSysCache2(cacheId, key1, key2); }));
	}

	static ScopedSysCacheTuple Search3(int cacheId, Datum key1, Datum key2, Datum key3)
	{
		return ScopedSysCacheTuple(
			InvokePgKernelCall([&]() { return SearchSysCache3(cacheId, key1, key2, key3); }));
	}

	ScopedSysCacheTuple(const ScopedSysCacheTuple &) = delete;
	ScopedSysCacheTuple &operator=(const ScopedSysCacheTuple &) = delete;

	ScopedSysCacheTuple(ScopedSysCacheTuple &&other) noexcept : tup_(other.tup_)
	{
		other.tup_ = nullptr;
	}

	ScopedSysCacheTuple &operator=(ScopedSysCacheTuple &&other) noexcept
	{
		if (this != &other)
		{
			Reset();
			tup_ = other.tup_;
			other.tup_ = nullptr;
		}
		return *this;
	}

	~ScopedSysCacheTuple() noexcept { Reset(); }

	HeapTuple get() const noexcept { return tup_; }
	bool valid() const noexcept { return tup_ != nullptr; }
	explicit operator bool() const noexcept { return tup_ != nullptr; }

	void Reset() noexcept
	{
		if (tup_ != nullptr)
		{
			HeapTuple t = tup_;
			tup_ = nullptr;
			ReleaseSysCache(t);
		}
	}

private:
	HeapTuple tup_ = nullptr;
};

/* RAII guard for PostgreSQL List* cell spines returned by RelationGetIndexList() etc. */
class ScopedPgList {
public:
	ScopedPgList() noexcept = default;
	explicit ScopedPgList(List *list) noexcept : list_(list) {}

	ScopedPgList(const ScopedPgList &) = delete;
	ScopedPgList &operator=(const ScopedPgList &) = delete;

	ScopedPgList(ScopedPgList &&other) noexcept : list_(other.list_)
	{
		other.list_ = NIL;
	}

	ScopedPgList &operator=(ScopedPgList &&other) noexcept
	{
		if (this != &other)
		{
			Reset();
			list_ = other.list_;
			other.list_ = NIL;
		}
		return *this;
	}

	~ScopedPgList() noexcept { Reset(); }

	List *get() const noexcept { return list_; }

	void Reset() noexcept
	{
		if (list_ != NIL)
		{
			List *l = list_;
			list_ = NIL;
			list_free(l);
		}
	}

private:
	List *list_ = NIL;
};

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
			pfree(ptr_);
		ptr_ = nullptr;
		unowned_alias_ = nullptr;
	}

private:
	T *ptr_ = nullptr;
	const T *unowned_alias_ = nullptr;
};

}  // namespace yaap::postgres
