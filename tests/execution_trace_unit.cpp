/*
 * Standalone PG-free unit tests for Execution Trace & Cross-Platform Profiling
 * (BASIC + DETAIL):
 *   - Struct size/alignment contracts (64B YaapTraceEvent, cache-line header)
 *   - OFF / BASIC / DETAIL dual-pointer gating (WAIT_EVENT skipped in BASIC)
 *   - Monotonic wall + CLOCK_THREAD_CPUTIME_ID + getrusage export
 *   - Offline nested-wait exclusive attribution invariant
 *   - leader_participates dual-slot switch (tid=100/101 + deduplicated process_name)
 *   - Buffer full overflow accounting (dropped_count)
 *   - Abnormal worker exit preservation of published event prefix
 *   - Graceful OOM degradation
 */

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "common/exec_host_runtime.hpp"
#include "common/exec_runtime_config.hpp"
#include "common/yaap_atomics.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/execution_trace.hpp"

using namespace pg_yaap;
using namespace pg_yaap::pipeline;

namespace {

struct FakeDsaHeader {
	YaapAtomicU64 offset;
	size_t        capacity;
};

static char    *g_dsa_base = nullptr;
static uint32_t g_dsa_free_calls = 0;

YaapShmemPtr
MockShmemAlloc(YaapShmemArea *, size_t size, uint32_t flags)
{
	assert(g_dsa_base != nullptr);
	auto *hdr = reinterpret_cast<FakeDsaHeader *>(g_dsa_base);
	const size_t aligned = YaapAlignToMax(size ? size : 8u);
	uint64_t cur = YaapAtomicRead(&hdr->offset);
	for (;;)
	{
		if (cur + aligned > hdr->capacity)
		{
			if ((flags & kShmemAllocNoOom) != 0)
				return kInvalidShmemPtr;
			std::abort();
		}
		if (YaapAtomicCompareExchange(&hdr->offset, &cur, cur + aligned))
			break;
	}
	if ((flags & kShmemAllocZero) != 0)
		std::memset(g_dsa_base + cur, 0, aligned);
	return static_cast<YaapShmemPtr>(cur);
}

void *
MockShmemGetAddress(YaapShmemArea *, YaapShmemPtr dp) noexcept
{
	if (!ShmemPtrIsValid(dp))
		return nullptr;
	return g_dsa_base + dp;
}

void
MockShmemFree(YaapShmemArea *, YaapShmemPtr dp) noexcept
{
	assert(ShmemPtrIsValid(dp));
	++g_dsa_free_calls;
}

struct SharedTestRegion {
	void                  *mem = nullptr;
	size_t                 total_bytes = 0;
	PipelineSharedControl *control = nullptr;

	explicit SharedTestRegion(size_t dsa_bytes = 4 * 1024 * 1024)
	{
		total_bytes = YaapAlignToMax(sizeof(PipelineSharedControl)) + dsa_bytes;
		mem = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE,
		             MAP_SHARED | MAP_ANON, -1, 0);
		assert(mem != MAP_FAILED);
		char *ptr = static_cast<char *>(mem);
		control = new (ptr) PipelineSharedControl();
		control->leader_pid = ::getpid();
		control->num_pipelines = 2;
		control->plan_image_root = kInvalidShmemPtr;
		control->plan_image_bytes = 0;
		control->plan_image_align_pad = 0;
		control->dsa_limit_bytes = dsa_bytes;
		YaapAtomicInit(&control->trace_mode, 0);
		control->trace_root = kInvalidShmemPtr;

		g_dsa_base = ptr + YaapAlignToMax(sizeof(PipelineSharedControl));
		auto *hdr = reinterpret_cast<FakeDsaHeader *>(g_dsa_base);
		YaapAtomicInit(&hdr->offset, YaapAlignToMax(sizeof(FakeDsaHeader)));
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
	YaapShmemArea *fake_dsa = reinterpret_cast<YaapShmemArea *>(0x1);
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
	YaapShmemArea *fake_dsa = reinterpret_cast<YaapShmemArea *>(0x1);
	assert(!YaapTraceInitQueryWithConfig(region.control, fake_dsa, 2,
	                                     YaapTraceLevel::OFF, 64, 1024 * 1024));
	assert(!YaapTraceIsEnabled());
	assert(!YaapTraceIsDetailEnabled());
	assert(!ShmemPtrIsValid(region.control->trace_root));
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
	{
		SharedTestRegion region;
		YaapShmemArea *fake_dsa = reinterpret_cast<YaapShmemArea *>(0x1);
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

	{
		SharedTestRegion region;
		YaapShmemArea *fake_dsa = reinterpret_cast<YaapShmemArea *>(0x1);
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
	SharedTestRegion region;
	YaapShmemArea *fake_dsa = reinterpret_cast<YaapShmemArea *>(0x1);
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
		YaapTraceRecordDurationImpl(YaapTraceEventType::WAIT_EVENT,
		                            YaapTraceCategory::IO, 0, 0,
		                            mk(2000, 500), mk(6000, 900),
		                            4096, YaapTraceWaitKind::SPILL_WRITE);
		YaapTraceRecordDurationImpl(YaapTraceEventType::WAIT_EVENT,
		                            YaapTraceCategory::MEMORY, 0, 0,
		                            mk(2000, 500), mk(6000, 900),
		                            4096, YaapTraceWaitKind::MEMORY_EVICT);
		YaapTraceRecordDurationImpl(YaapTraceEventType::OUTPUT_EMIT,
		                            YaapTraceCategory::EXECUTION, 0, 0,
		                            mk(6500, 1000), mk(7500, 1500), 0);
		YaapTraceRecordDurationImpl(YaapTraceEventType::TASK_EXECUTE,
		                            YaapTraceCategory::EXECUTION, 0, 0,
		                            mk(1000, 100), mk(8000, 2100),
		                            YaapTracePackTaskArg(0, static_cast<uint8_t>(EventAction::PIPELINE_RUN)));
		YaapTraceRecordDurationImpl(YaapTraceEventType::OUTPUT_EMIT,
		                            YaapTraceCategory::EXECUTION, 0, 0,
		                            mk(8500, 2200), mk(9500, 2800), 0);
		YaapTraceDetachProcess(false);

		YaapTraceExportSummary tick_summary{};
		const std::string tick_json = ExportToString(tick_region.control, true, &tick_summary);
		assert(tick_summary.exported);
		assert(tick_summary.query_cpu_ns == 2600);
		assert(tick_json.find("\"wait_off_cpu_by_kind_ns\":{\"spill_write\":3600}") != std::string::npos);
	}
}

static void
TestLeaderParticipatesDualSlot()
{
	SharedTestRegion region;
	YaapShmemArea *fake_dsa = reinterpret_cast<YaapShmemArea *>(0x1);
	assert(YaapTraceInitQueryWithConfig(region.control, fake_dsa, 1,
	                                    YaapTraceLevel::DETAIL, 64, 1024 * 1024));

	const pid_t self_pid = ::getpid();
	YaapTraceScope query_scope = YaapTraceBegin(YaapTraceEventType::QUERY_EXECUTE);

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

	assert(YaapTraceAttachProcess(region.control, fake_dsa, LEADER_WORKER_INDEX, self_pid));
	YaapTraceEnd(&query_scope);
	YaapTraceDetachProcess(false);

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
	YaapShmemArea *fake_dsa = reinterpret_cast<YaapShmemArea *>(0x1);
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
	YaapShmemArea *fake_dsa = reinterpret_cast<YaapShmemArea *>(0x1);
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
				::_exit(1);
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
	{
		SharedTestRegion region(256);
		YaapShmemArea *fake_dsa = reinterpret_cast<YaapShmemArea *>(0x1);
		assert(!YaapTraceInitQueryWithConfig(region.control, fake_dsa, 4,
		                                     YaapTraceLevel::DETAIL, 1024, 1024 * 1024));
		assert(!YaapTraceIsEnabled());
		assert(!YaapTraceIsDetailEnabled());
		assert(YaapAtomicRead(&region.control->trace_mode) == 0);
	}
	{
		SharedTestRegion region(64 * 1024);
		region.control->dsa_limit_bytes = 16 * 1024 * 1024;
		YaapShmemArea *fake_dsa = reinterpret_cast<YaapShmemArea *>(0x1);
		g_dsa_free_calls = 0;
		assert(!YaapTraceInitQueryWithConfig(region.control, fake_dsa, 2,
		                                     YaapTraceLevel::DETAIL, 2048, 16 * 1024 * 1024));
		assert(g_dsa_free_calls == 2);
		assert(!YaapTraceIsEnabled());
		assert(YaapAtomicRead(&region.control->trace_mode) == 0);
	}
}

}  /* namespace */

int
main()
{
	::alarm(30);
	ExecHostRuntimeOps ops{};
	ops.shmem_alloc = MockShmemAlloc;
	ops.shmem_get_address = MockShmemGetAddress;
	ops.shmem_free = MockShmemFree;
	ops.log_warning = [](const char *) noexcept {};
	ops.log_notice = [](const char *) noexcept {};
	RegisterExecHostRuntimeOps(ops);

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
