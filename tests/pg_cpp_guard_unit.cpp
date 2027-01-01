/*
 * tests/pg_cpp_guard_unit.cpp
 *
 * Dedicated PostgreSQL host-adapter unit tests for:
 *   1. postgres/compat/pg_cpp_guard.hpp: CaptureErrorDataInOwnContext,
 *      ReThrowTopMemoryErrorData, InvokePgKernelCall, and
 *      InvokePgCleanupNoThrow across simulated siglongjmp / OOM / LWLock
 *      InterruptHoldoffCount & CurrentMemoryContext restoration.
 *   2. runtime/runtime_dsm.hpp: compile-time noexcept contract on
 *      DestroyRuntimeDsm.
 *   3. runtime/execution_slots.hpp: ExecCtx task_index vs partial_slot_index
 *      separation over PipelineSharedControl.
 */

#include <cassert>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/pipeline_types.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/extension/pg_runtime_dsm.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"

using namespace pg_yaap::pipeline;

sigjmp_buf *PG_exception_stack = nullptr;
ErrorContextCallback *error_context_stack = nullptr;
MemoryContext CurrentMemoryContext = nullptr;
MemoryContext ErrorContext = nullptr;
MemoryContext TopMemoryContext = nullptr;
volatile uint32 InterruptHoldoffCount = 0;
volatile uint32 QueryCancelHoldoffCount = 0;

static MemoryContextData g_fake_top_mcxt{};
static MemoryContextData g_fake_error_mcxt{};
static MemoryContextData g_fake_edata_mcxt{};
static MemoryContext g_stub_deleted_mcxt = nullptr;
static MemoryContext g_stub_reparented_mcxt = nullptr;
static MemoryContext g_stub_reparented_parent = nullptr;
static MemoryContext g_stub_copy_seen_mcxt = nullptr;
static bool g_stub_copy_error_oom = false;
static int g_stub_elevel = 0;
static int g_stub_last_sqlstate = 0;
static int g_stub_flush_count = 0;
static ErrorData *g_stub_rethrown_edata = nullptr;

extern "C" {

MemoryContext AllocSetContextCreateInternal(MemoryContext, const char *, Size, Size, Size)
{
	return &g_fake_edata_mcxt;
}
#if PG_VERSION_NUM >= 160000
MemoryContext GetMemoryChunkContext(void *ptr)
{
	return ptr != nullptr ? &g_fake_edata_mcxt : nullptr;
}
#endif
void MemoryContextSetParent(MemoryContext context, MemoryContext new_parent)
{
	g_stub_reparented_mcxt = context;
	g_stub_reparented_parent = new_parent;
}
void MemoryContextDelete(MemoryContext context) { g_stub_deleted_mcxt = context; }
ErrorData *CopyErrorData(void)
{
	g_stub_copy_seen_mcxt = CurrentMemoryContext;
	if (g_stub_copy_error_oom)
	{
		g_stub_elevel = ERROR;
		g_stub_last_sqlstate = ERRCODE_OUT_OF_MEMORY;
		CurrentMemoryContext = ErrorContext;
		siglongjmp(*PG_exception_stack, 1);
	}
	ErrorData *ed = nullptr;
#if PG_VERSION_NUM >= 160000
	ed = static_cast<ErrorData *>(std::calloc(1, sizeof(ErrorData)));
#else
	g_fake_edata_mcxt.type = T_AllocSetContext;
	{
		char *raw = static_cast<char *>(std::calloc(1, MAXALIGN(sizeof(MemoryContext)) + sizeof(ErrorData)));
		if (raw != nullptr)
		{
			ed = reinterpret_cast<ErrorData *>(raw + MAXALIGN(sizeof(MemoryContext)));
			*(reinterpret_cast<MemoryContext *>(reinterpret_cast<char *>(ed) - sizeof(void *))) = &g_fake_edata_mcxt;
		}
	}
#endif
	if (ed != nullptr)
	{
		ed->elevel = ERROR;
		ed->sqlerrcode = g_stub_last_sqlstate != 0
			? g_stub_last_sqlstate
			: ERRCODE_DIVISION_BY_ZERO;
		ed->assoc_context = CurrentMemoryContext;
	}
	return ed;
}
int geterrcode(void) { return g_stub_last_sqlstate != 0 ? g_stub_last_sqlstate : ERRCODE_INTERNAL_ERROR; }
void FlushErrorState(void) { ++g_stub_flush_count; }
void FreeErrorData(ErrorData *edata)
{
	if (edata == nullptr)
		return;
#if PG_VERSION_NUM >= 160000
	std::free(edata);
#else
	std::free(reinterpret_cast<char *>(edata) - MAXALIGN(sizeof(MemoryContext)));
#endif
}
void ReThrowError(ErrorData *edata)
{
	g_stub_rethrown_edata = edata;
	g_stub_last_sqlstate = edata != nullptr ? edata->sqlerrcode : 0;
	CurrentMemoryContext = ErrorContext;
	if (PG_exception_stack != nullptr)
		siglongjmp(*PG_exception_stack, 1);
	std::abort();
}
void pg_re_throw(void)
{
	if (PG_exception_stack != nullptr)
		siglongjmp(*PG_exception_stack, 1);
	std::abort();
}
void *MemoryContextAlloc(MemoryContext, Size size) { return std::malloc(size ? size : 1); }
void *MemoryContextAllocExtended(MemoryContext, Size size, int flags)
{
	if (flags & MCXT_ALLOC_ZERO)
		return std::calloc(1, size ? size : 1);
	return std::malloc(size ? size : 1);
}
void pfree(void *ptr) { std::free(ptr); }

bool
errstart(int elevel, const char *domain)
{
	(void) domain;
	g_stub_elevel = elevel;
	if (elevel >= ERROR)
	{
		if (PG_exception_stack == nullptr)
			std::abort();
		return true;
	}
	return false;
}

bool
errstart_cold(int elevel, const char *domain)
{
	return errstart(elevel, domain);
}

void
errfinish(const char *filename, int lineno, const char *funcname)
{
	(void) filename;
	(void) lineno;
	(void) funcname;
	if (g_stub_elevel >= ERROR)
	{
		CurrentMemoryContext = ErrorContext;
		if (PG_exception_stack != nullptr)
			siglongjmp(*PG_exception_stack, 1);
		std::abort();
	}
}

int
errcode(int sqlerrcode)
{
	g_stub_last_sqlstate = sqlerrcode;
	return 0;
}

int
errmsg(const char *fmt, ...)
{
	(void) fmt;
	return 0;
}

int
errmsg_internal(const char *fmt, ...)
{
	(void) fmt;
	return 0;
}

#undef vsnprintf
#undef snprintf

int
pg_vsnprintf(char *str, size_t count, const char *fmt, va_list args)
{
	return ::vsnprintf(str, count, fmt, args);
}

int
pg_snprintf(char *str, size_t count, const char *fmt, ...)
{
	va_list args;
	va_start(args, fmt);
	const int n = ::vsnprintf(str, count, fmt, args);
	va_end(args);
	return n;
}

}  // extern "C"

namespace {

static void
TestExecutionSlotsSeparation()
{
	PipelineSharedControl ctl{};
	ctl.num_workers = 4;

	ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, &ctl};
	assert(ExecutionWorkerCount(leader_ctx) == 4u);
	assert(ExecutionWorkerSlot(leader_ctx) == 4u);
	assert(ExecutionTaskSlot(leader_ctx) == 4u);
	assert(ExecutionPartialSlot(leader_ctx) == 4u);

	ExecCtx worker_ctx{nullptr, nullptr, 2, &ctl};
	assert(ExecutionWorkerSlot(worker_ctx) == 2u);
	assert(ExecutionTaskSlot(worker_ctx) == 2u);
	assert(ExecutionPartialSlot(worker_ctx) == 2u);

	worker_ctx.task_index = 3u;
	worker_ctx.partial_slot_index = 1u;
	assert(ExecutionWorkerSlot(worker_ctx) == 2u);
	assert(ExecutionTaskSlot(worker_ctx) == 3u);
	assert(ExecutionPartialSlot(worker_ctx) == 1u);

	worker_ctx.task_index = 7u;
	worker_ctx.partial_slot_index = UINT32_MAX;
	assert(ExecutionTaskSlot(worker_ctx) == 7u);
	assert(ExecutionPartialSlot(worker_ctx) == 7u);
}

static void
TestErrorCaptureAndBridgeInvariants()
{
	static_assert(noexcept(pg_yaap::pipeline::DestroyRuntimeDsm(nullptr)),
	              "DestroyRuntimeDsm must be noexcept");

	MemoryContextData caller_mcxt{};
	TopMemoryContext = &g_fake_top_mcxt;
	ErrorContext = &g_fake_error_mcxt;

	CurrentMemoryContext = &caller_mcxt;
	g_stub_copy_error_oom = false;
	g_stub_copy_seen_mcxt = nullptr;
	g_stub_deleted_mcxt = nullptr;
	g_stub_last_sqlstate = ERRCODE_DIVISION_BY_ZERO;
	ErrorData *ed = yaap::postgres::CaptureErrorDataInOwnContext();
	assert(ed != nullptr);
	assert(ed->assoc_context == &g_fake_edata_mcxt);
	assert(g_stub_copy_seen_mcxt == &g_fake_edata_mcxt);
	assert(CurrentMemoryContext == &caller_mcxt);

	g_stub_reparented_mcxt = nullptr;
	g_stub_reparented_parent = nullptr;
	g_stub_rethrown_edata = nullptr;
	volatile bool caught_rethrow = false;
	PG_TRY();
	{
		yaap::postgres::ReThrowTopMemoryErrorData(ed);
	}
	PG_CATCH();
	{
		caught_rethrow = true;
	}
	PG_END_TRY();
	assert(caught_rethrow);
	assert(g_stub_reparented_mcxt == &g_fake_edata_mcxt);
	assert(g_stub_reparented_parent == ErrorContext);
	assert(g_stub_rethrown_edata == ed);
	assert(g_stub_last_sqlstate == ERRCODE_DIVISION_BY_ZERO);
	FreeErrorData(ed);

	CurrentMemoryContext = &caller_mcxt;
	g_stub_copy_error_oom = true;
	g_stub_deleted_mcxt = nullptr;
	const int flushes_before = g_stub_flush_count;
	ErrorData *oom_ed = yaap::postgres::CaptureErrorDataInOwnContext();
	assert(oom_ed == nullptr);
	assert(g_stub_deleted_mcxt == &g_fake_edata_mcxt);
	assert(g_stub_flush_count == flushes_before + 1);
	assert(CurrentMemoryContext == &caller_mcxt);
	g_stub_copy_error_oom = false;

	auto verify_null_rethrow_sqlstate = [](auto call_fn, int expected_sqlstate) {
		g_stub_last_sqlstate = 0;
		volatile bool caught = false;
		PG_TRY();
		{
			call_fn();
		}
		PG_CATCH();
		{
			caught = true;
		}
		PG_END_TRY();
		assert(caught);
		assert(g_stub_last_sqlstate == expected_sqlstate);
	};

	verify_null_rethrow_sqlstate(
		[]() { yaap::postgres::ReThrowTopMemoryErrorData(nullptr); },
		ERRCODE_OUT_OF_MEMORY);
	verify_null_rethrow_sqlstate(
		[]() { yaap::postgres::ReThrowTopMemoryErrorData(nullptr, 0); },
		ERRCODE_OUT_OF_MEMORY);
	verify_null_rethrow_sqlstate(
		[]() { yaap::postgres::ReThrowTopMemoryErrorData(nullptr, ERRCODE_QUERY_CANCELED); },
		ERRCODE_QUERY_CANCELED);

	CurrentMemoryContext = nullptr;
	ErrorContext = nullptr;
	TopMemoryContext = nullptr;
}

static void
TestPgCppGuardHoldoffAndContextRestore()
{
	MemoryContextData caller_mcxt{};
	MemoryContextData error_mcxt{};
	MemoryContext saved_mcxt = CurrentMemoryContext;
	MemoryContext saved_err_mcxt = ErrorContext;
	uint32 saved_holdoff = InterruptHoldoffCount;
	uint32 saved_cancel = QueryCancelHoldoffCount;

	CurrentMemoryContext = &caller_mcxt;
	ErrorContext = &error_mcxt;
	InterruptHoldoffCount = 2;
	QueryCancelHoldoffCount = 1;
	g_stub_last_sqlstate = ERRCODE_CONFIGURATION_LIMIT_EXCEEDED;

	bool saw_error_void = false;
	bool saw_holdoff_in_dtor = false;
	try
	{
		struct FakeLwLockGuard {
			bool *ok_out;
			~FakeLwLockGuard() noexcept
			{
				if (InterruptHoldoffCount == 2 && QueryCancelHoldoffCount == 1)
				{
					InterruptHoldoffCount = InterruptHoldoffCount - 1u;
					*ok_out = true;
				}
			}
		} guard{&saw_holdoff_in_dtor};
		yaap::postgres::InvokePgKernelCall([&]() {
			CurrentMemoryContext = ErrorContext;
			InterruptHoldoffCount = 0;
			QueryCancelHoldoffCount = 0;
			siglongjmp(*PG_exception_stack, 1);
		});
	}
	catch (const yaap::postgres::PgKernelErrorException &e)
	{
		saw_error_void = (e.sqlerrcode() == ERRCODE_CONFIGURATION_LIMIT_EXCEEDED);
	}
	assert(saw_error_void);
	assert(saw_holdoff_in_dtor);
	assert(InterruptHoldoffCount == 1);
	assert(QueryCancelHoldoffCount == 1);
	assert(CurrentMemoryContext == &caller_mcxt);

	InterruptHoldoffCount = 3;
	QueryCancelHoldoffCount = 2;
	bool saw_error_ret = false;
	try
	{
		(void) yaap::postgres::InvokePgKernelCall([&]() -> int {
			CurrentMemoryContext = ErrorContext;
			InterruptHoldoffCount = 0;
			QueryCancelHoldoffCount = 0;
			siglongjmp(*PG_exception_stack, 1);
			return 0;
		});
	}
	catch (const yaap::postgres::PgKernelErrorException &e)
	{
		saw_error_ret = (e.sqlerrcode() == ERRCODE_CONFIGURATION_LIMIT_EXCEEDED);
	}
	assert(saw_error_ret);
	assert(InterruptHoldoffCount == 3);
	assert(QueryCancelHoldoffCount == 2);
	assert(CurrentMemoryContext == &caller_mcxt);

	{
		MemoryContextData child_ctx{};
		bool caught_inner = false;
		try
		{
			yaap::postgres::InvokePgKernelCall([&]() {
				++yaap::postgres::TransientScratchContextDepth();
				MemoryContextSwitchTo(&child_ctx);
				throw std::runtime_error("cpp exc inside InvokePgKernelCall");
			});
		}
		catch (const std::runtime_error &)
		{
			caught_inner = true;
		}
		assert(caught_inner);
		assert(CurrentMemoryContext == &caller_mcxt);
		assert(!yaap::postgres::InTransientScratchContext());
	}

	yaap::postgres::InvokePgCleanupNoThrow([&]() {
		CurrentMemoryContext = ErrorContext;
		InterruptHoldoffCount = 0;
		QueryCancelHoldoffCount = 0;
		siglongjmp(*PG_exception_stack, 1);
	});
	assert(InterruptHoldoffCount == 3);
	assert(QueryCancelHoldoffCount == 2);
	assert(CurrentMemoryContext == &caller_mcxt);

	CurrentMemoryContext = saved_mcxt;
	ErrorContext = saved_err_mcxt;
	InterruptHoldoffCount = saved_holdoff;
	QueryCancelHoldoffCount = saved_cancel;
}

}  // namespace

int
main()
{
	TestExecutionSlotsSeparation();
	TestErrorCaptureAndBridgeInvariants();
	TestPgCppGuardHoldoffAndContextRestore();
	std::puts("pg_cpp_guard_unit: ALL TESTS PASSED");
	return 0;
}
