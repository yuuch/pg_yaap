#include "runtime/execution_trace.hpp"

extern "C" {
#include "utils/elog.h"
}

#include "common/exec_runtime_config.hpp"

#include <algorithm>
#include <sys/resource.h>

#include "runtime/dsm_control.hpp"

namespace pg_yaap {
namespace pipeline {

YaapTraceLocalState *g_yaap_trace_local = nullptr;
YaapTraceLocalState *g_yaap_trace_detail_local = nullptr;

namespace {

/* Hard safety ceiling across all processes in one query (64 MB). */
static constexpr uint64_t kTraceHardMaxTotalBytes = UINT64CONST(64) * 1024u * 1024u;

/* Monotonically increasing per-backend sequence for unique execution IDs. */
static uint64_t g_local_execution_seq = 0;

/* Static process-local state storage (no heap allocation on attach/detach). */
static YaapTraceLocalState g_trace_local_storage{};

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
RelativeNs(uint64_t now_ns, uint64_t origin_ns) noexcept
{
	return now_ns >= origin_ns ? (now_ns - origin_ns) : 0u;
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
 * Allocate a cache-line-aligned region inside DSA without raising ERROR on OOM.
 * Returns InvalidDsaPointer if DSA cannot satisfy the allocation.
 */
static dsa_pointer
AlignedTraceDsaAllocNoOom(dsa_area *dsa, size_t bytes, dsa_pointer *raw_out)
{
	if (raw_out != nullptr)
		*raw_out = InvalidDsaPointer;
	if (bytes > SIZE_MAX - PG_CACHE_LINE_SIZE)
		return InvalidDsaPointer;
	const size_t padded = bytes + PG_CACHE_LINE_SIZE;
	dsa_pointer raw = dsa_allocate_extended(dsa, padded, DSA_ALLOC_ZERO | DSA_ALLOC_NO_OOM);
	if (!DsaPointerIsValid(raw))
		return InvalidDsaPointer;
	if (raw_out != nullptr)
		*raw_out = raw;
	uintptr_t addr = reinterpret_cast<uintptr_t>(dsa_get_address(dsa, raw));
	uintptr_t delta = (-addr) & (PG_CACHE_LINE_SIZE - 1u);
	return raw + static_cast<dsa_pointer>(delta);
}

static inline void
AppendEventLocal(YaapTraceLocalState *local, const YaapTraceEvent &ev) noexcept
{
	if (local->event_count < local->capacity)
	{
		local->events[local->event_count] = ev;
		/*
		 * Release barrier ensures the full 64B YaapTraceEvent payload is visible
		 * in shared memory BEFORE event_count increments. Even if a worker
		 * terminates abruptly, every event in [0, header->event_count) is intact.
		 */
		pg_write_barrier();
		++local->event_count;
		pg_atomic_write_u64(&local->header->event_count, local->event_count);
	}
	else
	{
		++local->dropped_count;
		pg_atomic_write_u64(&local->header->dropped_count, local->dropped_count);
	}
}

static inline YaapTraceLevel
GucTraceModeToLevel(int guc_mode) noexcept
{
	switch (guc_mode)
	{
		case static_cast<int>(pg_yaap::ExecTraceMode::BASIC):  return YaapTraceLevel::BASIC;
		case static_cast<int>(pg_yaap::ExecTraceMode::DETAIL): return YaapTraceLevel::DETAIL;
		case static_cast<int>(pg_yaap::ExecTraceMode::OFF):
		default:                return YaapTraceLevel::OFF;
	}
}

}  /* namespace */

YaapTraceSharedHeader *
YaapTraceResolveSharedHeader(PipelineSharedControl *control, dsa_area *dsa) noexcept
{
	if (control == nullptr || dsa == nullptr ||
		pg_atomic_read_u32(&control->trace_mode) == 0 ||
		!DsaPointerIsValid(control->trace_root))
		return nullptr;
	return static_cast<YaapTraceSharedHeader *>(
		dsa_get_address(dsa, control->trace_root));
}

YaapTraceBufferHeader *
YaapTraceResolveBufferHeader(YaapTraceSharedHeader *shared, dsa_area *dsa, uint32_t slot) noexcept
{
	char *base = static_cast<char *>(dsa_get_address(dsa, shared->headers_dp));
	return reinterpret_cast<YaapTraceBufferHeader *>(
		base + static_cast<size_t>(slot) * shared->header_stride);
}

YaapTraceEvent *
YaapTraceResolveBufferEvents(YaapTraceSharedHeader *shared, dsa_area *dsa, uint32_t slot) noexcept
{
	char *base = static_cast<char *>(dsa_get_address(dsa, shared->events_dp));
	return reinterpret_cast<YaapTraceEvent *>(
		base + static_cast<uint64_t>(slot) * shared->events_stride);
}

void
YaapTraceRecordInstantImpl(YaapTraceEventType event_type,
                           YaapTraceCategory category,
                           uint32_t pipeline_id,
                           uint32_t task_id,
                           uint64_t arg) noexcept
{
	YaapTraceLocalState *local = g_yaap_trace_local;
	if (unlikely(local == nullptr))
		return;
	const uint64_t now_ns = YaapTraceNow();
	YaapTraceEvent ev{};
	ev.timestamp_ns     = RelativeNs(now_ns, local->origin_ns);
	ev.duration_ns      = 0;
	ev.cpu_timestamp_ns = 0;
	ev.cpu_duration_ns  = 0;
	ev.arg              = arg;
	ev.event_type       = static_cast<uint32_t>(event_type);
	ev.category         = static_cast<uint32_t>(category);
	ev.pipeline_id      = pipeline_id;
	ev.task_id          = task_id;
	ev.wait_kind        = static_cast<uint32_t>(YaapTraceWaitKind::NONE);
	ev.flags            = 0;
	AppendEventLocal(local, ev);
}

void
YaapTraceRecordDurationImpl(YaapTraceEventType event_type,
                            YaapTraceCategory category,
                            uint32_t pipeline_id,
                            uint32_t task_id,
                            const YaapTraceTimePoint &begin_time,
                            const YaapTraceTimePoint &end_time,
                            uint64_t arg,
                            YaapTraceWaitKind wait_kind) noexcept
{
	YaapTraceLocalState *local = g_yaap_trace_local;
	if (unlikely(local == nullptr))
		return;
	const uint64_t rel_begin = RelativeNs(begin_time.monotonic_ns, local->origin_ns);
	const uint64_t rel_end   = RelativeNs(end_time.monotonic_ns, local->origin_ns);

	YaapTraceEvent ev{};
	ev.timestamp_ns = rel_begin;
	ev.duration_ns  = rel_end >= rel_begin ? (rel_end - rel_begin) : 0u;
	ev.arg          = arg;
	ev.event_type   = static_cast<uint32_t>(event_type);
	ev.category     = static_cast<uint32_t>(category);
	ev.pipeline_id  = pipeline_id;
	ev.task_id      = task_id;
	ev.wait_kind    = static_cast<uint32_t>(wait_kind);

	if (local->cpu_clock_available && begin_time.cpu_valid && end_time.cpu_valid)
	{
		const uint64_t rel_cpu_begin = RelativeNs(begin_time.cpu_ns, local->cpu_origin_ns);
		const uint64_t rel_cpu_end   = RelativeNs(end_time.cpu_ns, local->cpu_origin_ns);
		ev.cpu_timestamp_ns = rel_cpu_begin;
		ev.cpu_duration_ns  = rel_cpu_end >= rel_cpu_begin ? (rel_cpu_end - rel_cpu_begin) : 0u;
		ev.flags            = YAAP_TRACE_FLAG_HAS_CPU_TIME;
	}
	else
	{
		ev.cpu_timestamp_ns = 0;
		ev.cpu_duration_ns  = 0;
		ev.flags            = 0;
	}

	AppendEventLocal(local, ev);
}

void
YaapTraceRecordDurationWallImpl(YaapTraceEventType event_type,
                                YaapTraceCategory category,
                                uint32_t pipeline_id,
                                uint32_t task_id,
                                uint64_t begin_ns,
                                uint64_t end_ns,
                                uint64_t arg,
                                YaapTraceWaitKind wait_kind) noexcept
{
	YaapTraceTimePoint begin_tp{};
	begin_tp.monotonic_ns = begin_ns;
	begin_tp.cpu_valid = false;
	YaapTraceTimePoint end_tp{};
	end_tp.monotonic_ns = end_ns;
	end_tp.cpu_valid = false;
	YaapTraceRecordDurationImpl(event_type, category, pipeline_id, task_id,
	                            begin_tp, end_tp, arg, wait_kind);
}

bool
YaapTraceInitQueryWithConfig(PipelineSharedControl *control,
                             dsa_area *dsa,
                             uint32_t num_workers,
                             YaapTraceLevel mode,
                             uint32_t capacity_per_slot,
                             uint64_t max_total_bytes)
{
	g_yaap_trace_local = nullptr;
	g_yaap_trace_detail_local = nullptr;
	if (control == nullptr || dsa == nullptr)
		return false;

	control->trace_root = InvalidDsaPointer;
	pg_atomic_write_u32(&control->trace_mode, 0u);

	if (mode == YaapTraceLevel::OFF || capacity_per_slot == 0)
		return false;

	const uint32_t num_slots = num_workers + 1u;
	const uint32_t header_stride = static_cast<uint32_t>(CACHELINEALIGN(sizeof(YaapTraceBufferHeader)));
	const uint64_t header_total_bytes = static_cast<uint64_t>(num_slots) * header_stride;
	const uint64_t overhead_bytes = sizeof(YaapTraceSharedHeader) + header_total_bytes +
		static_cast<uint64_t>(num_slots) * PG_CACHE_LINE_SIZE + 2u * PG_CACHE_LINE_SIZE;

	uint64_t effective_limit = std::min(max_total_bytes, kTraceHardMaxTotalBytes);
	if (control->dsa_limit_bytes > 0)
		effective_limit = std::min(effective_limit, control->dsa_limit_bytes / 2u);

	if (effective_limit <= overhead_bytes)
	{
		elog(WARNING, "pg_yaap[trace] query DSA budget too small for trace buffers; trace disabled");
		return false;
	}

	const uint64_t avail_for_events = effective_limit - overhead_bytes;
	const uint64_t per_slot_budget = avail_for_events / num_slots;
	const uint32_t max_capacity = static_cast<uint32_t>(
		std::min<uint64_t>(per_slot_budget / sizeof(YaapTraceEvent), UINT32_MAX));
	if (max_capacity == 0)
	{
		elog(WARNING, "pg_yaap[trace] insufficient memory for trace events; trace disabled");
		return false;
	}

	uint32_t actual_capacity = std::min(capacity_per_slot, max_capacity);
	if (actual_capacity < capacity_per_slot)
	{
		elog(WARNING,
		     "pg_yaap[trace] clamped per-process trace capacity from %u to %u events to respect memory cap",
		     capacity_per_slot, actual_capacity);
	}

	const uint64_t events_stride = CACHELINEALIGN(
		static_cast<uint64_t>(actual_capacity) * sizeof(YaapTraceEvent));
	const uint64_t events_total_bytes = static_cast<uint64_t>(num_slots) * events_stride;

	if (header_total_bytes > SIZE_MAX - PG_CACHE_LINE_SIZE ||
		events_total_bytes > SIZE_MAX - PG_CACHE_LINE_SIZE)
	{
		elog(WARNING, "pg_yaap[trace] trace buffer size exceeds addressable size; trace disabled");
		return false;
	}

	dsa_pointer shared_dp = dsa_allocate_extended(dsa, sizeof(YaapTraceSharedHeader),
	                                              DSA_ALLOC_ZERO | DSA_ALLOC_NO_OOM);
	if (!DsaPointerIsValid(shared_dp))
	{
		elog(WARNING, "pg_yaap[trace] failed to allocate trace header in DSA; trace disabled");
		return false;
	}

	dsa_pointer raw_headers_dp = InvalidDsaPointer;
	dsa_pointer headers_dp = AlignedTraceDsaAllocNoOom(
		dsa, static_cast<size_t>(header_total_bytes), &raw_headers_dp);
	if (!DsaPointerIsValid(headers_dp))
	{
		dsa_free(dsa, shared_dp);
		elog(WARNING, "pg_yaap[trace] failed to allocate trace buffer headers in DSA; trace disabled");
		return false;
	}

	dsa_pointer raw_events_dp = InvalidDsaPointer;
	dsa_pointer events_dp = AlignedTraceDsaAllocNoOom(
		dsa, static_cast<size_t>(events_total_bytes), &raw_events_dp);
	if (!DsaPointerIsValid(events_dp))
	{
		dsa_free(dsa, raw_headers_dp);
		dsa_free(dsa, shared_dp);
		elog(WARNING, "pg_yaap[trace] failed to allocate trace event buffers (%llu bytes) in DSA; trace disabled",
		     static_cast<unsigned long long>(events_total_bytes));
		return false;
	}

	auto *shared = static_cast<YaapTraceSharedHeader *>(dsa_get_address(dsa, shared_dp));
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
		pg_atomic_init_u64(&hdr->event_count, 0);
		pg_atomic_init_u64(&hdr->dropped_count, 0);
	}

	control->trace_root = shared_dp;
	pg_write_barrier();
	pg_atomic_write_u32(&control->trace_mode, static_cast<uint32_t>(mode));

	return YaapTraceAttachProcess(control, dsa, LEADER_WORKER_INDEX, control->leader_pid);
}

bool
YaapTraceInitQuery(PipelineSharedControl *control,
                   dsa_area *dsa,
                   uint32_t num_workers)
{
	const YaapTraceLevel mode = GucTraceModeToLevel(static_cast<int>(pg_yaap::GetExecRuntimeConfig().trace_mode));
	if (mode == YaapTraceLevel::OFF)
	{
		g_yaap_trace_local = nullptr;
		g_yaap_trace_detail_local = nullptr;
		if (control != nullptr)
		{
			control->trace_root = InvalidDsaPointer;
			pg_atomic_write_u32(&control->trace_mode, 0u);
		}
		return false;
	}

	const uint64_t per_slot_bytes =
		static_cast<uint64_t>(std::max(1, pg_yaap::GetExecRuntimeConfig().trace_buffer_mb)) * 1024u * 1024u;
	const uint32_t capacity_per_slot =
		static_cast<uint32_t>(per_slot_bytes / sizeof(YaapTraceEvent));

	return YaapTraceInitQueryWithConfig(control, dsa, num_workers,
	                                    mode, capacity_per_slot,
	                                    kTraceHardMaxTotalBytes);
}

bool
YaapTraceAttachProcess(PipelineSharedControl *control,
                       dsa_area *dsa,
                       int worker_index,
                       int pid) noexcept
{
	/*
	 * If switching slots within the same OS process (leader_participates),
	 * flush the previous slot's rusage delta before switching, leaving the
	 * previous slot's state ACTIVE so it can be re-attached later.
	 */
	if (g_yaap_trace_local != nullptr)
		FlushRusageDelta(g_yaap_trace_local);

	g_yaap_trace_local = nullptr;
	g_yaap_trace_detail_local = nullptr;

	if (control == nullptr || dsa == nullptr)
		return false;
	const uint32_t raw_mode = pg_atomic_read_u32(&control->trace_mode);
	if (raw_mode == 0)
		return false;
	pg_read_barrier();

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
	pg_write_barrier();

	const YaapTraceLevel mode = static_cast<YaapTraceLevel>(shared->trace_mode);

	g_trace_local_storage = YaapTraceLocalState{};
	g_trace_local_storage.header              = hdr;
	g_trace_local_storage.events              = events;
	g_trace_local_storage.origin_ns           = shared->origin_ns;
	g_trace_local_storage.cpu_origin_ns       = hdr->cpu_origin_ns;
	g_trace_local_storage.event_count         = pg_atomic_read_u64(&hdr->event_count);
	g_trace_local_storage.dropped_count       = pg_atomic_read_u64(&hdr->dropped_count);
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
		pg_write_barrier();
		local->header->state = static_cast<uint32_t>(
			aborted ? YaapTraceBufferState::ABORTED : YaapTraceBufferState::FINALIZED);
		pg_write_barrier();
	}
	g_yaap_trace_local = nullptr;
	g_yaap_trace_detail_local = nullptr;
	g_trace_local_storage = YaapTraceLocalState{};
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
