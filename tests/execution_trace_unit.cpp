#include "postgres/compat/pg_yaap_postgres.h"
/*
 * Unit tests for Execution Trace & Cross-Platform Profiling (BASIC + DETAIL):
 *   - Struct size/alignment contracts (64B YaapTraceEvent, cache-line header)
 *   - OFF / BASIC / DETAIL dual-pointer gating (WAIT_EVENT skipped in BASIC)
 *   - Monotonic wall + CLOCK_THREAD_CPUTIME_ID + getrusage export
 *   - Offline nested-wait exclusive attribution invariant
 *   - leader_participates dual-slot switch (tid=100/101 + deduplicated process_name)
 *   - Buffer full overflow accounting (dropped_count)
 *   - Abnormal worker exit preservation of published event prefix
 *   - Graceful OOM degradation
 */
extern "C" {
#include "postgres.h"
#include "storage/fd.h"
#include "utils/dsa.h"
#include "utils/memutils.h"
}

#include <cassert>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "postgres/compat/pg_yaap_guc.h"
#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/execution_trace.hpp"

/* ---- Minimal PostgreSQL backend stubs ---- */

sigjmp_buf *PG_exception_stack = nullptr;
ErrorContextCallback *error_context_stack = nullptr;
MemoryContext CurrentMemoryContext = nullptr;
MemoryContext ErrorContext = nullptr;
MemoryContext TopMemoryContext = nullptr;
volatile uint32 InterruptHoldoffCount = 0;
volatile uint32 QueryCancelHoldoffCount = 0;

extern "C" {

int   pg_yaap_trace_mode = YAAP_TRACE_OFF;
int   pg_yaap_trace_buffer_mb = 1;
char *pg_yaap_trace_output_dir = const_cast<char *>("");

void *palloc(Size size) { return std::malloc(size ? size : 1); }
void pfree(void *ptr) { std::free(ptr); }
void *MemoryContextAlloc(MemoryContext, Size size) { return std::malloc(size ? size : 1); }
void *MemoryContextAllocZero(MemoryContext, Size size) { return std::calloc(1, size ? size : 1); }
void *MemoryContextAllocExtended(MemoryContext, Size size, int flags)
{
	if (flags & MCXT_ALLOC_ZERO)
		return std::calloc(1, size ? size : 1);
	return std::malloc(size ? size : 1);
}
void *MemoryContextAllocAligned(MemoryContext, Size size, Size alignto, int flags)
{
	const size_t align = alignto < sizeof(void *) ? sizeof(void *) : alignto;
	const size_t rounded = ((size ? size : 1) + align - 1) & ~(align - 1);
	void *ptr = nullptr;
	if (posix_memalign(&ptr, align, rounded) != 0)
		return (flags & MCXT_ALLOC_NO_OOM) ? nullptr : (std::abort(), nullptr);
	if (flags & MCXT_ALLOC_ZERO)
		std::memset(ptr, 0, rounded);
	return ptr;
}
char *pstrdup(const char *in)
{
	const size_t n = std::strlen(in) + 1;
	char *out = static_cast<char *>(palloc(n));
	std::memcpy(out, in, n);
	return out;
}
MemoryContext
AllocSetContextCreateInternal(MemoryContext, const char *, Size, Size, Size)
{
	return nullptr;
}
#if PG_VERSION_NUM >= 160000
MemoryContext GetMemoryChunkContext(void *) { return nullptr; }
#endif
void MemoryContextSetParent(MemoryContext, MemoryContext) {}
void MemoryContextDelete(MemoryContext) {}
void FreeErrorData(ErrorData *edata) { std::free(edata); }
void ReThrowError(ErrorData *) { std::abort(); }
ErrorData *CopyErrorData(void) { return nullptr; }
int geterrcode(void) { return ERRCODE_INTERNAL_ERROR; }
int errcode(int) { return 0; }

struct FakeDsaHeader {
	pg_atomic_uint64 offset;
	size_t           capacity;
};

static char *g_dsa_base = nullptr;

dsa_pointer
dsa_allocate_extended(dsa_area *, size_t size, int flags)
{
	assert(g_dsa_base != nullptr);
	auto *hdr = reinterpret_cast<FakeDsaHeader *>(g_dsa_base);
	const size_t aligned = MAXALIGN(size ? size : 8);
	uint64_t cur = pg_atomic_read_u64(&hdr->offset);
	for (;;)
	{
		if (cur + aligned > hdr->capacity)
		{
			if (flags & DSA_ALLOC_NO_OOM)
				return InvalidDsaPointer;
			std::abort();
		}
		if (pg_yaap_atomic_compare_exchange_u64(&hdr->offset, &cur, cur + aligned))
			break;
	}
	if (flags & DSA_ALLOC_ZERO)
		std::memset(g_dsa_base + cur, 0, aligned);
	return static_cast<dsa_pointer>(cur);
}

void *
dsa_get_address(dsa_area *, dsa_pointer dp)
{
	if (!DsaPointerIsValid(dp))
		return nullptr;
	return g_dsa_base + dp;
}

static uint32_t g_dsa_free_calls = 0;

void
dsa_free(dsa_area *, dsa_pointer dp)
{
	assert(DsaPointerIsValid(dp));
	++g_dsa_free_calls;
}

bool superuser(void) { return true; }
Oid GetUserId(void) { return 10; }
bool has_privs_of_role(Oid, Oid) { return true; }
void FlushErrorState(void) {}

int
OpenTransientFilePerm(const char *fileName, int fileFlags, mode_t fileMode)
{
	return ::open(fileName, fileFlags, fileMode);
}

int
CloseTransientFile(int fd)
{
	return ::close(fd);
}

#if !defined(HAVE_STRLCPY) && !defined(strlcpy)
size_t
strlcpy(char *dst, const char *src, size_t siz)
{
	const size_t len = std::strlen(src);
	if (siz > 0)
	{
		const size_t copy = len >= siz ? siz - 1 : len;
		std::memcpy(dst, src, copy);
		dst[copy] = '\0';
	}
	return len;
}
#endif

#undef fprintf
#undef printf
#undef snprintf
#undef vsnprintf

int
pg_vsnprintf(char *str, size_t count, const char *fmt, va_list args)
{
	return ::vsnprintf(str, count, fmt, args);
}

int
pg_snprintf(char *str, size_t count, const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	int r = ::vsnprintf(str, count, fmt, ap);
	va_end(ap);
	return r;
}

void
#if PG_VERSION_NUM >= 160000
ExceptionalCondition(const char *cond, const char *file, int line)
#else
ExceptionalCondition(const char *cond, const char *errorType, const char *file, int line)
#endif
{
#if PG_VERSION_NUM < 160000
	(void) errorType;
#endif
	::fprintf(stderr, "ASSERT FAILED: %s at %s:%d\n", cond, file, line);
	std::abort();
}

void pg_re_throw(void) { std::abort(); }
bool errstart(int, const char *) { return false; }
bool errstart_cold(int, const char *) { return false; }
int errmsg_internal(const char *, ...) { return 0; }
int errmsg(const char *, ...) { return 0; }
int errdetail(const char *, ...) { return 0; }
int errhint(const char *, ...) { return 0; }
void errfinish(const char *, int, const char *) {}

}  /* extern "C" */

using namespace pg_yaap::pipeline;

namespace {

struct SharedTestRegion {
	void                  *mem = nullptr;
	size_t                 total_bytes = 0;
	PipelineSharedControl *control = nullptr;

	explicit SharedTestRegion(size_t dsa_bytes = 4 * 1024 * 1024)
	{
		total_bytes = MAXALIGN(sizeof(PipelineSharedControl)) + dsa_bytes;
		mem = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE,
		             MAP_SHARED | MAP_ANON, -1, 0);
		assert(mem != MAP_FAILED);
		char *ptr = static_cast<char *>(mem);
		control = new (ptr) PipelineSharedControl();
		control->leader_pid = ::getpid();
		control->num_pipelines = 2;
		control->plan_image_root = InvalidDsaPointer;
		control->plan_image_bytes = 0;
		control->plan_image_align_pad = 0;
		control->dsa_limit_bytes = dsa_bytes;
		pg_atomic_init_u32(&control->trace_mode, 0);
		control->trace_root = InvalidDsaPointer;

		g_dsa_base = ptr + MAXALIGN(sizeof(PipelineSharedControl));
		auto *hdr = reinterpret_cast<FakeDsaHeader *>(g_dsa_base);
		pg_atomic_init_u64(&hdr->offset, MAXALIGN(sizeof(FakeDsaHeader)));
		hdr->capacity = dsa_bytes;
	}

	~SharedTestRegion()
	{
		YaapTraceDetachProcess(false);
		g_dsa_base = nullptr;
		::munmap(mem, total_bytes);
	}
};

static std::string
ExportToString(PipelineSharedControl *control,
               bool query_succeeded,
               YaapTraceExportSummary *summary)
{
	char tmpl[] = "/tmp/yaap_trace_unit_XXXXXX";
	int fd = ::mkstemp(tmpl);
	assert(fd >= 0);
	dsa_area *fake_dsa = reinterpret_cast<dsa_area *>(0x1);
	const bool ok = YaapTraceWriteChromeJsonToFd(control, fake_dsa, query_succeeded, fd, summary);
	assert(ok);
	assert(::lseek(fd, 0, SEEK_SET) == 0);
	std::string content;
	char buf[4096];
	ssize_t n;
	while ((n = ::read(fd, buf, sizeof(buf))) > 0)
		content.append(buf, static_cast<size_t>(n));
	::close(fd);
	::unlink(tmpl);
	return content;
}

static void
TestDisabledFastPath()
{
	SharedTestRegion region;
	dsa_area *fake_dsa = reinterpret_cast<dsa_area *>(0x1);
	assert(!YaapTraceInitQueryWithConfig(region.control, fake_dsa, 2,
	                                     YaapTraceLevel::OFF, 64, 1024 * 1024));
	assert(!YaapTraceIsEnabled());
	assert(!YaapTraceIsDetailEnabled());
	assert(!DsaPointerIsValid(region.control->trace_root));
	YaapTraceInstant(YaapTraceEventType::WORKER_START);
	{
		YaapTraceScoped scope(YaapTraceEventType::QUERY_EXECUTE);
		(void) scope;
	}
	{
		YaapTraceWaitScope w = YaapTraceWaitBegin(
			YaapTraceCategory::IO, YaapTraceWaitKind::SPILL_WRITE, 4096);
		assert(!w.active);
		YaapTraceWaitEnd(&w);
	}
	assert(!YaapTraceIsEnabled());
}

static void
TestBasicVsDetailGating()
{
	/* BASIC mode: g_yaap_trace_local != nullptr, g_yaap_trace_detail_local == nullptr. */
	{
		SharedTestRegion region;
		dsa_area *fake_dsa = reinterpret_cast<dsa_area *>(0x1);
		assert(YaapTraceInitQueryWithConfig(region.control, fake_dsa, 1,
		                                    YaapTraceLevel::BASIC, 64, 1024 * 1024));
		assert(YaapTraceIsEnabled());
		assert(!YaapTraceIsDetailEnabled());

		YaapTraceSetCurrentTask(0, 7, 1);
		YaapTraceWaitScope w = YaapTraceWaitBegin(
			YaapTraceCategory::IO, YaapTraceWaitKind::SPILL_WRITE, 8192);
		assert(!w.active);
		YaapTraceWaitEnd(&w);
		YaapTraceClearCurrentTask();

		YaapTraceInstant(YaapTraceEventType::PIPELINE_READY, YaapTraceCategory::EXECUTION, 0);
		YaapTraceDetachProcess(false);

		YaapTraceExportSummary summary{};
		const std::string json = ExportToString(region.control, true, &summary);
		assert(summary.exported);
		assert(summary.trace_mode == YaapTraceLevel::BASIC);
		assert(summary.total_events == 1);
		assert(json.find("\"format_version\":2") != std::string::npos);
		assert(json.find("\"trace_mode\":\"basic\"") != std::string::npos);
		assert(json.find("Wait: Spill Write") == std::string::npos);
	}

	/* DETAIL mode: both pointers non-null; wait inherits current pipeline_id & task_id. */
	{
		SharedTestRegion region;
		dsa_area *fake_dsa = reinterpret_cast<dsa_area *>(0x1);
		assert(YaapTraceInitQueryWithConfig(region.control, fake_dsa, 1,
		                                    YaapTraceLevel::DETAIL, 64, 1024 * 1024));
		assert(YaapTraceIsEnabled());
		assert(YaapTraceIsDetailEnabled());

		YaapTraceSetCurrentTask(1, 42, 3);
		YaapTraceWaitScope w = YaapTraceWaitBegin(
			YaapTraceCategory::IO, YaapTraceWaitKind::SPILL_WRITE, 16384);
		assert(w.active);
		::usleep(500);
		YaapTraceWaitEnd(&w);
		YaapTraceClearCurrentTask();
		YaapTraceDetachProcess(false);

		YaapTraceExportSummary summary{};
		const std::string json = ExportToString(region.control, true, &summary);
		assert(summary.exported);
		assert(summary.trace_mode == YaapTraceLevel::DETAIL);
		assert(summary.total_events == 1);
		assert(json.find("\"trace_mode\":\"detail\"") != std::string::npos);
		assert(json.find("\"Wait: Spill Write\"") != std::string::npos);
		assert(json.find("\"wait_kind\":\"spill_write\"") != std::string::npos);
		assert(json.find("\"pipeline_id\":1") != std::string::npos);
		assert(json.find("\"task_id\":42") != std::string::npos);
		assert(json.find("\"bytes\":16384") != std::string::npos);
		assert(json.find("\"tts\":") != std::string::npos);
		assert(json.find("\"tdur\":") != std::string::npos);
	}
}

static void
TestOfflineNestedWaitExclusiveAttribution()
{
	/*
	 * Deterministic synthetic timeline on Worker 0 (Pipeline 0, Task 0):
	 *   Task:         wall=[1000, 11000] (dur=10000), cpu=[100, 3100] (dur=3000)
	 *                 => total off_cpu_budget = 7000
	 *   Outer wait:   MEMORY_EVICT wall=[2000, 8000] (dur=6000), cpu=[500, 1500] (dur=1000)
	 *   Inner wait:   SPILL_WRITE  wall=[3000, 7000] (dur=4000), cpu=[700, 1000] (dur=300)
	 *
	 * Expected exclusive attribution:
	 *   Inner (SPILL_WRITE):  excl_wall = 4000, excl_cpu = 300  => off_cpu = 3700
	 *   Outer (MEMORY_EVICT): excl_wall = 6000 - 4000 = 2000,
	 *                         excl_cpu  = 1000 - 300  = 700  => off_cpu = 1300
	 *   wait_cpu    = 300 + 700 = 1000
	 *   compute_cpu = 3000 - 1000 = 2000
	 *   unattributed_off_cpu = 7000 - (3700 + 1300) = 2000
	 *   Sum check: compute_cpu(2000) + wait_cpu(1000) + spill_write(3700)
	 *              + memory_evict(1300) + unattributed_off_cpu(2000) == 10000 == task_wall!
	 */
	SharedTestRegion region;
	dsa_area *fake_dsa = reinterpret_cast<dsa_area *>(0x1);
	assert(YaapTraceInitQueryWithConfig(region.control, fake_dsa, 1,
	                                    YaapTraceLevel::DETAIL, 64, 1024 * 1024));
	assert(YaapTraceAttachProcess(region.control, fake_dsa, 0, ::getpid()));

	const uint64_t base_wall = g_yaap_trace_local->origin_ns;
	const uint64_t base_cpu  = g_yaap_trace_local->cpu_origin_ns;

	auto tp = [&](uint64_t w_off, uint64_t c_off) {
		YaapTraceTimePoint p{};
		p.monotonic_ns = base_wall + w_off;
		p.cpu_ns       = base_cpu + c_off;
		p.cpu_valid    = true;
		return p;
	};

	/* Record inner wait, then outer wait, then task (mirrors real execution end order). */
	YaapTraceRecordDurationImpl(YaapTraceEventType::WAIT_EVENT,
	                            YaapTraceCategory::IO,
	                            0, 0,
	                            tp(3000, 700), tp(7000, 1000),
	                            65536, YaapTraceWaitKind::SPILL_WRITE);
	YaapTraceRecordDurationImpl(YaapTraceEventType::WAIT_EVENT,
	                            YaapTraceCategory::MEMORY,
	                            0, 0,
	                            tp(2000, 500), tp(8000, 1500),
	                            65536, YaapTraceWaitKind::MEMORY_EVICT);
	YaapTraceRecordDurationImpl(YaapTraceEventType::TASK_EXECUTE,
	                            YaapTraceCategory::EXECUTION,
	                            0, 0,
	                            tp(1000, 100), tp(11000, 3100),
	                            YaapTracePackTaskArg(0, static_cast<uint8_t>(EventAction::PIPELINE_RUN)));

	YaapTraceDetachProcess(false);

	YaapTraceExportSummary summary{};
	const std::string json = ExportToString(region.control, true, &summary);
	assert(summary.exported);
	assert(summary.total_events == 3);
	assert(json.find("\"task_wall_ns\":10000") != std::string::npos);
	assert(json.find("\"task_cpu_ns\":3000") != std::string::npos);
	assert(json.find("\"compute_cpu_ns\":2000") != std::string::npos);
	assert(json.find("\"wait_cpu_ns\":1000") != std::string::npos);
	assert(json.find("\"spill_write\":3700") != std::string::npos);
	assert(json.find("\"memory_evict\":1300") != std::string::npos);
	assert(json.find("\"unattributed_off_cpu_ns\":2000") != std::string::npos);

	/*
	 * Same-tick tie-breaker test (e.g. ARM64 41.67ns clock tick where outer
	 * MEMORY_EVICT and inner SPILL_WRITE share identical start_ns & duration_ns,
	 * plus nested vs top-level OUTPUT_EMIT CPU accounting):
	 *   Inner SPILL_WRITE recorded first (smaller event_idx), outer MEMORY_EVICT
	 *   recorded second (larger event_idx). Entire wait must attribute to inner
	 *   SPILL_WRITE (excl_wall=4000, off_cpu=3600) and 0 to outer MEMORY_EVICT!
	 */
	{
		SharedTestRegion tick_region;
		assert(YaapTraceInitQueryWithConfig(tick_region.control, fake_dsa, 1,
		                                    YaapTraceLevel::DETAIL, 64, 1024 * 1024));
		assert(YaapTraceAttachProcess(tick_region.control, fake_dsa, 0, ::getpid()));
		const uint64_t bw = g_yaap_trace_local->origin_ns;
		const uint64_t bc = g_yaap_trace_local->cpu_origin_ns;
		auto mk = [&](uint64_t w_off, uint64_t c_off) {
			YaapTraceTimePoint p{};
			p.monotonic_ns = bw + w_off;
			p.cpu_ns       = bc + c_off;
			p.cpu_valid    = true;
			return p;
		};
		/* Inner SPILL_WRITE ends first, outer MEMORY_EVICT ends second on same tick. */
		YaapTraceRecordDurationImpl(YaapTraceEventType::WAIT_EVENT,
		                            YaapTraceCategory::IO, 0, 0,
		                            mk(2000, 500), mk(6000, 900),
		                            4096, YaapTraceWaitKind::SPILL_WRITE);
		YaapTraceRecordDurationImpl(YaapTraceEventType::WAIT_EVENT,
		                            YaapTraceCategory::MEMORY, 0, 0,
		                            mk(2000, 500), mk(6000, 900),
		                            4096, YaapTraceWaitKind::MEMORY_EVICT);
		/* Nested OUTPUT_EMIT inside TASK_EXECUTE must NOT double-count query_cpu_ns. */
		YaapTraceRecordDurationImpl(YaapTraceEventType::OUTPUT_EMIT,
		                            YaapTraceCategory::EXECUTION, 0, 0,
		                            mk(6500, 1000), mk(7500, 1500), 0);
		YaapTraceRecordDurationImpl(YaapTraceEventType::TASK_EXECUTE,
		                            YaapTraceCategory::EXECUTION, 0, 0,
		                            mk(1000, 100), mk(8000, 2100),
		                            YaapTracePackTaskArg(0, static_cast<uint8_t>(EventAction::PIPELINE_RUN)));
		/* Top-level OUTPUT_EMIT outside TASK_EXECUTE MUST add 600ns to query_cpu_ns. */
		YaapTraceRecordDurationImpl(YaapTraceEventType::OUTPUT_EMIT,
		                            YaapTraceCategory::EXECUTION, 0, 0,
		                            mk(8500, 2200), mk(9500, 2800), 0);
		YaapTraceDetachProcess(false);

		YaapTraceExportSummary tick_summary{};
		const std::string tick_json = ExportToString(tick_region.control, true, &tick_summary);
		assert(tick_summary.exported);
		/* task_cpu = 2000, nested emit (500) ignored, top-level emit (600) added => 2600. */
		assert(tick_summary.query_cpu_ns == 2600);
		assert(tick_json.find("\"wait_off_cpu_by_kind_ns\":{\"spill_write\":3600}") != std::string::npos);
	}
}

static void
TestLeaderParticipatesDualSlot()
{
	SharedTestRegion region;
	dsa_area *fake_dsa = reinterpret_cast<dsa_area *>(0x1);
	assert(YaapTraceInitQueryWithConfig(region.control, fake_dsa, 1,
	                                    YaapTraceLevel::DETAIL, 64, 1024 * 1024));

	const pid_t self_pid = ::getpid();
	YaapTraceScope query_scope = YaapTraceBegin(YaapTraceEventType::QUERY_EXECUTE);

	/* Switch to Worker 0 slot (leader_participates) with the same OS PID. */
	assert(YaapTraceAttachProcess(region.control, fake_dsa, 0, self_pid));
	YaapTraceInstant(YaapTraceEventType::WORKER_START);
	{
		YaapTraceScoped task(YaapTraceEventType::TASK_EXECUTE, YaapTraceCategory::EXECUTION,
		                     0, 0, YaapTracePackTaskArg(0, static_cast<uint8_t>(EventAction::PIPELINE_RUN)));
		volatile uint64_t sink = 0;
		for (int i = 0; i < 100000; ++i)
			sink += static_cast<uint64_t>(i);
		(void) sink;
	}
	YaapTraceInstant(YaapTraceEventType::WORKER_EXIT, YaapTraceCategory::EXECUTION,
	                 YAAP_TRACE_INVALID_ID, YAAP_TRACE_INVALID_ID, 0);
	YaapTraceDetachProcess(false);

	/* Re-attach Leader Slot 0 and finish query. */
	assert(YaapTraceAttachProcess(region.control, fake_dsa, LEADER_WORKER_INDEX, self_pid));
	YaapTraceEnd(&query_scope);
	YaapTraceDetachProcess(false);

	/* Verify Slot 0 and Worker 0 share identical cpu_origin_ns on the same OS PID. */
	YaapTraceSharedHeader *shared = YaapTraceResolveSharedHeader(region.control, fake_dsa);
	assert(shared != nullptr);
	YaapTraceBufferHeader *slot0 = YaapTraceResolveBufferHeader(shared, fake_dsa, 0);
	YaapTraceBufferHeader *slot1 = YaapTraceResolveBufferHeader(shared, fake_dsa, 1);
	assert(slot0->cpu_origin_ns == slot1->cpu_origin_ns);

	YaapTraceExportSummary summary{};
	const std::string json = ExportToString(region.control, true, &summary);
	assert(summary.exported);
	assert(summary.complete);
	assert(summary.abnormal_processes == 0);
	assert(summary.total_events == 4);
	assert(json.find("\"YAAP Leader + Worker 0 (pid ") != std::string::npos);
	assert(json.find("\"Leader Query\"") != std::string::npos);
	assert(json.find("\"tid\":100") != std::string::npos);
	assert(json.find("\"rusage\":{") != std::string::npos);

	/* Simulate abort while attached to Worker 0: same OS PID must count as 1 abnormal process. */
	{
		SharedTestRegion ab_region;
		assert(YaapTraceInitQueryWithConfig(ab_region.control, fake_dsa, 1,
		                                    YaapTraceLevel::DETAIL, 64, 1024 * 1024));
		assert(YaapTraceAttachProcess(ab_region.control, fake_dsa, 0, self_pid));
		YaapTraceDetachProcess(true);
		YaapTraceExportSummary ab_summary{};
		const std::string ab_json = ExportToString(ab_region.control, false, &ab_summary);
		assert(ab_summary.exported);
		assert(!ab_summary.complete);
		assert(ab_summary.abnormal_processes == 1);
		assert(ab_json.find("\"abnormal_processes\":1") != std::string::npos);
	}
}

static void
TestNestedScopesAndOverflow()
{
	SharedTestRegion region;
	dsa_area *fake_dsa = reinterpret_cast<dsa_area *>(0x1);
	/* Tiny capacity of 4 events to deterministically exercise buffer overflow. */
	assert(YaapTraceInitQueryWithConfig(region.control, fake_dsa, 1,
	                                    YaapTraceLevel::BASIC, 4, 1024 * 1024));
	assert(YaapTraceIsEnabled());

	{
		YaapTraceScoped outer(YaapTraceEventType::QUERY_EXECUTE, YaapTraceCategory::EXECUTION);
		{
			YaapTraceScoped inner(YaapTraceEventType::OUTPUT_EMIT, YaapTraceCategory::EXECUTION);
			YaapTraceInstant(YaapTraceEventType::PIPELINE_READY, YaapTraceCategory::EXECUTION, 0);
			YaapTraceInstant(YaapTraceEventType::PIPELINE_SCHEDULE, YaapTraceCategory::SCHEDULER, 0,
			                 YAAP_TRACE_INVALID_ID, 2);
		}
		/* 3 events recorded so far; outer adds 4th. Now emit 2 more -> dropped! */
		YaapTraceInstant(YaapTraceEventType::PIPELINE_FINISH, YaapTraceCategory::EXECUTION, 0);
		YaapTraceInstant(YaapTraceEventType::EVENT_FINISH, YaapTraceCategory::SCHEDULER, 0, 2,
		                 YaapTracePackEventArg(static_cast<uint8_t>(EventAction::SINK_FINALIZE), 1));
	}
	YaapTraceDetachProcess(false);

	YaapTraceExportSummary summary{};
	const std::string json = ExportToString(region.control, true, &summary);
	assert(summary.exported);
	assert(summary.total_events == 4);
	assert(summary.dropped_events == 2);
	assert(!summary.complete);
	assert(json.find("\"dropped_events\":2") != std::string::npos);
	assert(json.find("\"complete\":false") != std::string::npos);
	assert(json.find("\"Pipeline 0 Ready\"") != std::string::npos);
}

static void
TestMultiprocessAndAbnormalWorkerExit()
{
	constexpr int kWorkers = 4;
	SharedTestRegion region;
	dsa_area *fake_dsa = reinterpret_cast<dsa_area *>(0x1);
	assert(YaapTraceInitQueryWithConfig(region.control, fake_dsa, kWorkers,
	                                    YaapTraceLevel::BASIC, 128, 4 * 1024 * 1024));

	const uint64_t t_before = YaapTraceNow();
	YaapTraceScope query_scope = YaapTraceBegin(YaapTraceEventType::QUERY_EXECUTE);

	pid_t kids[kWorkers];
	for (int w = 0; w < kWorkers; ++w)
	{
		kids[w] = ::fork();
		assert(kids[w] >= 0);
		if (kids[w] == 0)
		{
			assert(YaapTraceAttachProcess(region.control, fake_dsa, w, ::getpid()));
			YaapTraceInstant(YaapTraceEventType::WORKER_START);
			{
				YaapTraceScoped idle(YaapTraceEventType::WORKER_IDLE, YaapTraceCategory::SCHEDULER);
				::usleep(1000);
			}
			{
				YaapTraceScoped task(
					YaapTraceEventType::TASK_EXECUTE,
					YaapTraceCategory::EXECUTION,
					0, static_cast<uint32_t>(w),
					YaapTracePackTaskArg(0, static_cast<uint8_t>(EventAction::PIPELINE_RUN),
					                     YAAP_TRACE_INVALID_ID, YaapTraceTaskOutcome::OK));
				::usleep(1000);
			}
			if (w == kWorkers - 1)
			{
				/* Simulate abrupt crash without calling YaapTraceDetachProcess. */
				::_exit(1);
			}
			YaapTraceInstant(YaapTraceEventType::WORKER_EXIT, YaapTraceCategory::EXECUTION,
			                 YAAP_TRACE_INVALID_ID, YAAP_TRACE_INVALID_ID, 0);
			YaapTraceDetachProcess(false);
			::_exit(0);
		}
	}

	for (int w = 0; w < kWorkers; ++w)
	{
		int status = 0;
		assert(::waitpid(kids[w], &status, 0) == kids[w]);
		assert(WIFEXITED(status));
		if (w == kWorkers - 1)
			assert(WEXITSTATUS(status) == 1);
		else
			assert(WEXITSTATUS(status) == 0);
	}

	YaapTraceEnd(&query_scope);
	YaapTraceDetachProcess(false);
	const uint64_t t_after = YaapTraceNow();
	assert(t_after >= t_before);

	YaapTraceExportSummary summary{};
	const std::string json = ExportToString(region.control, true, &summary);
	/* Leader: 1 event. Workers 0..2: 4 events each (12). Worker 3 (abrupt): 3 published events. Total = 16. */
	assert(summary.total_events == 16);
	assert(summary.dropped_events == 0);
	assert(summary.abnormal_processes == 1);
	assert(!summary.complete);
	assert(json.find("\"YAAP Leader") != std::string::npos);
	assert(json.find("\"YAAP Worker 0") != std::string::npos);
	assert(json.find("\"YAAP Worker 3") != std::string::npos);
	assert(json.find("\"Pipeline 0 / RUN / Task 3\"") != std::string::npos);
	assert(json.find("\"Worker Idle\"") != std::string::npos);
}

static void
TestGracefulOomDegradation()
{
	/* 1. Tiny DSA area (256 bytes) rejected by budget check before allocation. */
	{
		SharedTestRegion region(256);
		dsa_area *fake_dsa = reinterpret_cast<dsa_area *>(0x1);
		assert(!YaapTraceInitQueryWithConfig(region.control, fake_dsa, 4,
		                                     YaapTraceLevel::DETAIL, 1024, 1024 * 1024));
		assert(!YaapTraceIsEnabled());
		assert(!YaapTraceIsDetailEnabled());
		assert(pg_atomic_read_u32(&region.control->trace_mode) == 0);
	}
	/* 2. Mid-init OOM on events_dp rolls back shared_dp and raw_headers_dp via dsa_free. */
	{
		SharedTestRegion region(64 * 1024);
		/* Inflate dsa_limit_bytes so budget check passes, then physical 64KB mmap OOMs on events_dp. */
		region.control->dsa_limit_bytes = 16 * 1024 * 1024;
		dsa_area *fake_dsa = reinterpret_cast<dsa_area *>(0x1);
		g_dsa_free_calls = 0;
		assert(!YaapTraceInitQueryWithConfig(region.control, fake_dsa, 2,
		                                     YaapTraceLevel::DETAIL, 2048, 16 * 1024 * 1024));
		assert(g_dsa_free_calls == 2);
		assert(!YaapTraceIsEnabled());
		assert(pg_atomic_read_u32(&region.control->trace_mode) == 0);
	}
}

}  /* namespace */

int
main()
{
	::alarm(30);
	TestDisabledFastPath();
	TestBasicVsDetailGating();
	TestOfflineNestedWaitExclusiveAttribution();
	TestLeaderParticipatesDualSlot();
	TestNestedScopesAndOverflow();
	TestMultiprocessAndAbnormalWorkerExit();
	TestGracefulOomDegradation();
	::printf("execution_trace_unit: all tests passed\n");
	return 0;
}
