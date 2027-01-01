#include "runtime/execution_trace.hpp"

#include <algorithm>
#include <cstdint>
#include <sys/resource.h>

#include "common/exec_host_runtime.hpp"
#include "common/exec_runtime_config.hpp"
#include "common/yaap_atomics.hpp"
#include "runtime/dsm_control.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

/* Hard safety ceiling across all processes in one query (64 MB). */
static constexpr uint64_t kTraceHardMaxTotalBytes = UINT64_C(64) * 1024u * 1024u;

/* Monotonically increasing per-backend sequence for unique execution IDs. */
static uint64_t g_local_execution_seq = 0;

/* Static thread-local state storage (no heap allocation on attach/detach). */
static thread_local YaapTraceLocalState g_trace_local_storage{};

static inline constexpr uint64_t
AlignToCacheLine(uint64_t bytes) noexcept
{
	return (bytes + (kYaapCacheLineSize - 1u)) & ~uint64_t(kYaapCacheLineSize - 1u);
}

static inline uint32_t
SlotForWorker(int worker_index) noexcept
{
	return worker_index == LEADER_WORKER_INDEX
		? 0u
		: static_cast<uint32_t>(worker_index + 1);
}

static inline uint64_t
TimevalToNs(const struct timeval &tv) noexcept
{
	if (tv.tv_sec < 0 || tv.tv_usec < 0)
		return 0;
	return static_cast<uint64_t>(tv.tv_sec) * UINT64_C(1000000000) +
		static_cast<uint64_t>(tv.tv_usec) * UINT64_C(1000);
}

static inline uint64_t
SafeDeltaU64(uint64_t cur, uint64_t start) noexcept
{
	return cur >= start ? (cur - start) : 0u;
}

static void
CaptureRusageBaseline(YaapTraceLocalState *local) noexcept
{
	struct rusage ru{};
	if (getrusage(RUSAGE_SELF, &ru) == 0)
	{
		local->rusage_start_valid   = true;
		local->rusage_start_user_ns = TimevalToNs(ru.ru_utime);
		local->rusage_start_sys_ns  = TimevalToNs(ru.ru_stime);
		local->rusage_start_nvcsw   = ru.ru_nvcsw >= 0 ? static_cast<uint64_t>(ru.ru_nvcsw) : 0u;
		local->rusage_start_nivcsw  = ru.ru_nivcsw >= 0 ? static_cast<uint64_t>(ru.ru_nivcsw) : 0u;
		local->rusage_start_minflt  = ru.ru_minflt >= 0 ? static_cast<uint64_t>(ru.ru_minflt) : 0u;
		local->rusage_start_majflt  = ru.ru_majflt >= 0 ? static_cast<uint64_t>(ru.ru_majflt) : 0u;
	}
	else
	{
		local->rusage_start_valid = false;
	}
}

static void
FlushRusageDelta(YaapTraceLocalState *local) noexcept
{
	if (local == nullptr || local->header == nullptr || !local->rusage_start_valid)
		return;
	struct rusage ru{};
	if (getrusage(RUSAGE_SELF, &ru) != 0)
		return;
	const uint64_t cur_user = TimevalToNs(ru.ru_utime);
	const uint64_t cur_sys  = TimevalToNs(ru.ru_stime);
	const uint64_t cur_nvcsw  = ru.ru_nvcsw >= 0 ? static_cast<uint64_t>(ru.ru_nvcsw) : 0u;
	const uint64_t cur_nivcsw = ru.ru_nivcsw >= 0 ? static_cast<uint64_t>(ru.ru_nivcsw) : 0u;
	const uint64_t cur_minflt = ru.ru_minflt >= 0 ? static_cast<uint64_t>(ru.ru_minflt) : 0u;
	const uint64_t cur_majflt = ru.ru_majflt >= 0 ? static_cast<uint64_t>(ru.ru_majflt) : 0u;

	YaapTraceBufferHeader *hdr = local->header;
	hdr->rusage_user_ns            += SafeDeltaU64(cur_user, local->rusage_start_user_ns);
	hdr->rusage_sys_ns             += SafeDeltaU64(cur_sys, local->rusage_start_sys_ns);
	hdr->voluntary_ctxt_switches   += SafeDeltaU64(cur_nvcsw, local->rusage_start_nvcsw);
	hdr->involuntary_ctxt_switches += SafeDeltaU64(cur_nivcsw, local->rusage_start_nivcsw);
	hdr->minor_page_faults         += SafeDeltaU64(cur_minflt, local->rusage_start_minflt);
	hdr->major_page_faults         += SafeDeltaU64(cur_majflt, local->rusage_start_majflt);
	local->rusage_start_valid = false;
}

/*
 * Allocate a cache-line-aligned region inside shared memory without throwing on OOM.
 * Returns kInvalidShmemPtr if the allocation cannot be satisfied.
 */
static YaapShmemPtr
AlignedTraceDsaAllocNoOom(YaapShmemArea *dsa, size_t bytes, YaapShmemPtr *raw_out)
{
	if (raw_out != nullptr)
		*raw_out = kInvalidShmemPtr;
	if (bytes > SIZE_MAX - kYaapCacheLineSize)
		return kInvalidShmemPtr;
	const size_t padded = bytes + kYaapCacheLineSize;
	YaapShmemPtr raw = YaapShmemAlloc(dsa, padded, kShmemAllocZero | kShmemAllocNoOom);
	if (!ShmemPtrIsValid(raw))
		return kInvalidShmemPtr;
	if (raw_out != nullptr)
		*raw_out = raw;
	uintptr_t addr = reinterpret_cast<uintptr_t>(YaapShmemGetAddress(dsa, raw));
	uintptr_t delta = (-addr) & (kYaapCacheLineSize - 1u);
	return raw + static_cast<YaapShmemPtr>(delta);
}

static inline YaapTraceLevel
GucTraceModeToLevel(int guc_mode) noexcept
{
	switch (guc_mode)
	{
		case static_cast<int>(pg_yaap::ExecTraceMode::BASIC):  return YaapTraceLevel::BASIC;
		case static_cast<int>(pg_yaap::ExecTraceMode::DETAIL): return YaapTraceLevel::DETAIL;
		case static_cast<int>(pg_yaap::ExecTraceMode::OFF):
		default:                                               return YaapTraceLevel::OFF;
	}
}

}  /* namespace */

YaapTraceSharedHeader *
YaapTraceResolveSharedHeader(PipelineSharedControl *control, YaapShmemArea *dsa) noexcept
{
	if (control == nullptr || dsa == nullptr ||
		YaapAtomicRead(&control->trace_mode) == 0 ||
		!ShmemPtrIsValid(control->trace_root))
		return nullptr;
	return static_cast<YaapTraceSharedHeader *>(
		YaapShmemGetAddress(dsa, control->trace_root));
}

YaapTraceBufferHeader *
YaapTraceResolveBufferHeader(YaapTraceSharedHeader *shared, YaapShmemArea *dsa, uint32_t slot) noexcept
{
	char *base = static_cast<char *>(
		YaapShmemGetAddress(dsa, shared->headers_raw_dp != 0 ? shared->headers_raw_dp : shared->headers_dp));
	if (base == nullptr)
		return nullptr;
	base += shared->headers_align_pad;
	return reinterpret_cast<YaapTraceBufferHeader *>(
		base + static_cast<size_t>(slot) * shared->header_stride);
}

YaapTraceEvent *
YaapTraceResolveBufferEvents(YaapTraceSharedHeader *shared, YaapShmemArea *dsa, uint32_t slot) noexcept
{
	char *base = static_cast<char *>(
		YaapShmemGetAddress(dsa, shared->events_raw_dp != 0 ? shared->events_raw_dp : shared->events_dp));
	if (base == nullptr)
		return nullptr;
	base += shared->events_align_pad;
	return reinterpret_cast<YaapTraceEvent *>(
		base + static_cast<uint64_t>(slot) * shared->events_stride);
}

bool
YaapTraceInitQueryWithConfig(PipelineSharedControl *control,
                             YaapShmemArea *dsa,
                             uint32_t num_workers,
                             YaapTraceLevel mode,
                             uint32_t capacity_per_slot,
                             uint64_t max_total_bytes)
{
	g_yaap_trace_local = nullptr;
	g_yaap_trace_detail_local = nullptr;
	if (control == nullptr || dsa == nullptr)
		return false;

	control->trace_root = kInvalidShmemPtr;
	YaapAtomicWrite(&control->trace_mode, 0u);

	if (mode == YaapTraceLevel::OFF || capacity_per_slot == 0)
		return false;

	const uint32_t num_slots = num_workers + 1u;
	const uint32_t header_stride = static_cast<uint32_t>(AlignToCacheLine(sizeof(YaapTraceBufferHeader)));
	const uint64_t header_total_bytes = static_cast<uint64_t>(num_slots) * header_stride;
	const uint64_t overhead_bytes = sizeof(YaapTraceSharedHeader) + header_total_bytes +
		static_cast<uint64_t>(num_slots) * kYaapCacheLineSize + 2u * kYaapCacheLineSize;

	uint64_t effective_limit = std::min(max_total_bytes, kTraceHardMaxTotalBytes);
	if (control->dsa_limit_bytes > 0)
		effective_limit = std::min(effective_limit, control->dsa_limit_bytes / 2u);

	if (effective_limit <= overhead_bytes)
	{
		YaapLogWarningf("pg_yaap[trace] query DSA budget too small for trace buffers; trace disabled");
		return false;
	}

	const uint64_t avail_for_events = effective_limit - overhead_bytes;
	const uint64_t per_slot_budget = avail_for_events / num_slots;
	const uint32_t max_capacity = static_cast<uint32_t>(
		std::min<uint64_t>(per_slot_budget / sizeof(YaapTraceEvent), UINT32_MAX));
	if (max_capacity == 0)
	{
		YaapLogWarningf("pg_yaap[trace] insufficient memory for trace events; trace disabled");
		return false;
	}

	uint32_t actual_capacity = std::min(capacity_per_slot, max_capacity);
	if (actual_capacity < capacity_per_slot)
	{
		YaapLogWarningf(
			"pg_yaap[trace] clamped per-process trace capacity from %u to %u events to respect memory cap",
			capacity_per_slot, actual_capacity);
	}

	const uint64_t events_stride = AlignToCacheLine(
		static_cast<uint64_t>(actual_capacity) * sizeof(YaapTraceEvent));
	const uint64_t events_total_bytes = static_cast<uint64_t>(num_slots) * events_stride;

	if (header_total_bytes > SIZE_MAX - kYaapCacheLineSize ||
		events_total_bytes > SIZE_MAX - kYaapCacheLineSize)
	{
		YaapLogWarningf("pg_yaap[trace] trace buffer size exceeds addressable size; trace disabled");
		return false;
	}

	YaapShmemPtr shared_dp = YaapShmemAlloc(
		dsa, sizeof(YaapTraceSharedHeader), kShmemAllocZero | kShmemAllocNoOom);
	if (!ShmemPtrIsValid(shared_dp))
	{
		YaapLogWarningf("pg_yaap[trace] failed to allocate trace header in DSA; trace disabled");
		return false;
	}

	YaapShmemPtr raw_headers_dp = kInvalidShmemPtr;
	YaapShmemPtr headers_dp = AlignedTraceDsaAllocNoOom(
		dsa, static_cast<size_t>(header_total_bytes), &raw_headers_dp);
	if (!ShmemPtrIsValid(headers_dp))
	{
		YaapShmemFree(dsa, shared_dp);
		YaapLogWarningf("pg_yaap[trace] failed to allocate trace buffer headers in DSA; trace disabled");
		return false;
	}

	YaapShmemPtr raw_events_dp = kInvalidShmemPtr;
	YaapShmemPtr events_dp = AlignedTraceDsaAllocNoOom(
		dsa, static_cast<size_t>(events_total_bytes), &raw_events_dp);
	if (!ShmemPtrIsValid(events_dp))
	{
		YaapShmemFree(dsa, raw_headers_dp);
		YaapShmemFree(dsa, shared_dp);
		YaapLogWarningf(
			"pg_yaap[trace] failed to allocate trace event buffers (%llu bytes) in DSA; trace disabled",
			static_cast<unsigned long long>(events_total_bytes));
		return false;
	}

	auto *shared = static_cast<YaapTraceSharedHeader *>(YaapShmemGetAddress(dsa, shared_dp));
	shared->format_version    = YAAP_TRACE_FORMAT_VERSION;
	shared->trace_mode        = static_cast<uint32_t>(mode);
	shared->num_slots         = num_slots;
	shared->capacity_per_slot = actual_capacity;
	shared->reported          = 0;
	shared->leader_pid        = control->leader_pid;
	shared->execution_id      = (static_cast<uint64_t>(static_cast<uint32_t>(control->leader_pid)) << 32) |
		(++g_local_execution_seq & 0xFFFFFFFFu);
	shared->origin_ns         = YaapTraceNow();
	shared->header_stride     = header_stride;
	shared->events_stride     = events_stride;
	shared->headers_dp        = headers_dp;
	shared->events_dp         = events_dp;
	shared->headers_raw_dp    = raw_headers_dp;
	shared->events_raw_dp     = raw_events_dp;
	shared->headers_align_pad = static_cast<uint32_t>(headers_dp - raw_headers_dp);
	shared->events_align_pad  = static_cast<uint32_t>(events_dp - raw_events_dp);

	for (uint32_t slot = 0; slot < num_slots; ++slot)
	{
		YaapTraceBufferHeader *hdr = YaapTraceResolveBufferHeader(shared, dsa, slot);
		hdr->format_version            = YAAP_TRACE_FORMAT_VERSION;
		hdr->state                     = static_cast<uint32_t>(YaapTraceBufferState::UNUSED);
		hdr->execution_id              = shared->execution_id;
		hdr->worker_id                 = (slot == 0) ? LEADER_WORKER_INDEX : static_cast<int32_t>(slot - 1u);
		hdr->pid                       = 0;
		hdr->capacity                  = actual_capacity;
		hdr->cpu_clock_available       = 0;
		hdr->cpu_origin_ns             = 0;
		hdr->rusage_user_ns            = 0;
		hdr->rusage_sys_ns             = 0;
		hdr->voluntary_ctxt_switches   = 0;
		hdr->involuntary_ctxt_switches = 0;
		hdr->minor_page_faults         = 0;
		hdr->major_page_faults         = 0;
		hdr->cpu_origin_initialized    = 0;
		YaapAtomicInit(&hdr->event_count, 0);
		YaapAtomicInit(&hdr->dropped_count, 0);
	}

	control->trace_root = shared_dp;
	YaapWriteBarrier();
	YaapAtomicWrite(&control->trace_mode, static_cast<uint32_t>(mode));

	return YaapTraceAttachProcess(control, dsa, LEADER_WORKER_INDEX, control->leader_pid);
}

bool
YaapTraceInitQuery(PipelineSharedControl *control,
                   YaapShmemArea *dsa,
                   uint32_t num_workers)
{
	const YaapTraceLevel mode = GucTraceModeToLevel(static_cast<int>(pg_yaap::GetExecRuntimeConfig().trace_mode));
	if (mode == YaapTraceLevel::OFF)
	{
		g_yaap_trace_local = nullptr;
		g_yaap_trace_detail_local = nullptr;
		if (control != nullptr)
		{
			control->trace_root = kInvalidShmemPtr;
			YaapAtomicWrite(&control->trace_mode, 0u);
		}
		return false;
	}

	const uint64_t per_slot_mb = (mode == YaapTraceLevel::DETAIL) ? 4u : 1u;
	const uint64_t per_slot_bytes = per_slot_mb * 1024u * 1024u;
	const uint32_t capacity_per_slot =
		static_cast<uint32_t>(per_slot_bytes / sizeof(YaapTraceEvent));

	return YaapTraceInitQueryWithConfig(control, dsa, num_workers,
	                                    mode, capacity_per_slot,
	                                    kTraceHardMaxTotalBytes);
}

bool
YaapTraceAttachProcess(PipelineSharedControl *control,
                       YaapShmemArea *dsa,
                       int worker_index,
                       int pid) noexcept
{
	if (g_yaap_trace_local != nullptr)
		FlushRusageDelta(g_yaap_trace_local);

	g_yaap_trace_local = nullptr;
	g_yaap_trace_detail_local = nullptr;

	if (control == nullptr || dsa == nullptr)
		return false;
	const uint32_t raw_mode = YaapAtomicRead(&control->trace_mode);
	if (raw_mode == 0)
		return false;
	YaapReadBarrier();

	YaapTraceSharedHeader *shared = YaapTraceResolveSharedHeader(control, dsa);
	if (shared == nullptr || shared->format_version != YAAP_TRACE_FORMAT_VERSION)
		return false;

	const uint32_t slot = SlotForWorker(worker_index);
	if (slot >= shared->num_slots)
		return false;

	YaapTraceBufferHeader *hdr = YaapTraceResolveBufferHeader(shared, dsa, slot);
	YaapTraceEvent *events = YaapTraceResolveBufferEvents(shared, dsa, slot);
	if (hdr == nullptr || events == nullptr)
		return false;

	if (hdr->cpu_origin_initialized == 0)
	{
		bool reused_leader_origin = false;
		if (slot != 0 && pid == shared->leader_pid)
		{
			YaapTraceBufferHeader *slot0 = YaapTraceResolveBufferHeader(shared, dsa, 0);
			if (slot0 != nullptr && slot0->cpu_origin_initialized != 0)
			{
				hdr->cpu_origin_ns = slot0->cpu_origin_ns;
				hdr->cpu_clock_available = slot0->cpu_clock_available;
				hdr->cpu_origin_initialized = 1u;
				reused_leader_origin = true;
			}
		}
		if (!reused_leader_origin)
		{
			bool cpu_ok = false;
			const uint64_t cpu_now = YaapTraceThreadCpuNow(&cpu_ok);
			hdr->cpu_origin_ns = cpu_ok ? cpu_now : 0u;
			hdr->cpu_clock_available = cpu_ok ? 1u : 0u;
			hdr->cpu_origin_initialized = 1u;
		}
	}

	hdr->pid = pid;
	hdr->worker_id = worker_index;
	hdr->state = static_cast<uint32_t>(YaapTraceBufferState::ACTIVE);
	YaapWriteBarrier();

	const YaapTraceLevel mode = static_cast<YaapTraceLevel>(shared->trace_mode);

	g_trace_local_storage = YaapTraceLocalState{};
	g_trace_local_storage.header              = hdr;
	g_trace_local_storage.events              = events;
	g_trace_local_storage.origin_ns           = shared->origin_ns;
	g_trace_local_storage.cpu_origin_ns       = hdr->cpu_origin_ns;
	g_trace_local_storage.event_count         = YaapAtomicRead(&hdr->event_count);
	g_trace_local_storage.dropped_count       = YaapAtomicRead(&hdr->dropped_count);
	g_trace_local_storage.capacity            = hdr->capacity;
	g_trace_local_storage.mode                = mode;
	g_trace_local_storage.cpu_clock_available = (hdr->cpu_clock_available != 0);
	CaptureRusageBaseline(&g_trace_local_storage);

	g_yaap_trace_local = &g_trace_local_storage;
	g_yaap_trace_detail_local = (mode == YaapTraceLevel::DETAIL) ? &g_trace_local_storage : nullptr;
	return true;
}

void
YaapTraceDetachProcess(bool aborted) noexcept
{
	YaapTraceLocalState *local = g_yaap_trace_local;
	if (local == nullptr)
		return;
	if (local->header != nullptr)
	{
		FlushRusageDelta(local);
		YaapWriteBarrier();
		local->header->state = static_cast<uint32_t>(
			aborted ? YaapTraceBufferState::ABORTED : YaapTraceBufferState::FINALIZED);
		YaapWriteBarrier();
	}
	g_yaap_trace_local = nullptr;
	g_yaap_trace_detail_local = nullptr;
	g_trace_local_storage = YaapTraceLocalState{};
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
