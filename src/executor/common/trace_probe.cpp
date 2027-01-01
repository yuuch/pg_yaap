/*
 * executor/common/trace_probe.cpp
 *
 * Host-independent low-level ring-buffer event recording for common/trace_probe.hpp.
 */

#include "common/trace_probe.hpp"

namespace pg_yaap {
namespace pipeline {

thread_local YaapTraceLocalState *g_yaap_trace_local = nullptr;
thread_local YaapTraceLocalState *g_yaap_trace_detail_local = nullptr;

namespace {

inline uint64_t
RelativeNs(uint64_t now_ns, uint64_t origin_ns) noexcept
{
	return now_ns >= origin_ns ? (now_ns - origin_ns) : 0u;
}

inline void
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
		YaapWriteBarrier();
		++local->event_count;
		YaapAtomicWrite(&local->header->event_count, local->event_count);
	}
	else
	{
		++local->dropped_count;
		YaapAtomicWrite(&local->header->dropped_count, local->dropped_count);
	}
}

}  // namespace

void
YaapTraceRecordInstantImpl(YaapTraceEventType event_type,
                           YaapTraceCategory category,
                           uint32_t pipeline_id,
                           uint32_t task_id,
                           uint64_t arg) noexcept
{
	YaapTraceLocalState *local = g_yaap_trace_local;
	if (YAAP_UNLIKELY(local == nullptr))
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
	if (YAAP_UNLIKELY(local == nullptr))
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

}  // namespace pipeline
}  // namespace pg_yaap
